"""FastMCP / MCPServer tool definitions for obsidian-memory."""

from __future__ import annotations

import re
import sqlite3
from typing import Literal

from mcp.types import ToolAnnotations

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:  # mcp>=2.0 renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP

from obsidian_memory.config import Settings, load_settings
from obsidian_memory.embeddings import Embedder
from obsidian_memory.indexer import VaultIndexer
from obsidian_memory.locking import file_lock, vault_lock_path
from obsidian_memory.redactor import SecretBlockedError, assert_no_secrets_for_write, redact_text
from obsidian_memory.staging import (
    append_staging_entry,
    archive_staging_entries,
    list_staging_entries,
    record_consolidation_run,
)
from obsidian_memory.vault import (
    VaultAccessError,
    atomic_write_text,
    parse_frontmatter,
    resolve_vault_path,
)

_H2_RE = re.compile(r"^\s{0,3}##(?!#)(?:\s+(.*?))?\s*$")
_FENCE_OPEN_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
_FENCE_CLOSE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})\s*$")
_MAX_READ_BYTES = 1_048_576
_MAX_READ_CHARS = 50_000
_MAX_SEARCH_LIMIT = 50
_NON_CANONICAL_PREFIXES = ("memory/staging/", "memory/archive/")
_NON_CANONICAL_FILES = frozenset({"memory/vault index.md"})


def _clean_heading(raw_heading: str) -> str:
    """Strip optional trailing ATX closing hashes and whitespace."""
    return re.sub(r"\s+#+\s*$", "", raw_heading).strip()


def _normalize_section_name(section: str) -> str:
    """Normalize a requested section name for case-insensitive comparison."""
    return _clean_heading(re.sub(r"^#+\s*", "", section.strip())).casefold()


def _find_h2_section_span(body_lines: list[str], section: str) -> tuple[int, int] | None:
    """Find (start_line_idx, end_line_idx) for a ## section, ignoring fenced code blocks."""
    target_key = _normalize_section_name(section)
    if not target_key:
        return None

    fence_char: str | None = None
    fence_len = 0
    start_idx: int | None = None

    for idx, line in enumerate(body_lines):
        if fence_char is not None:
            close_match = _FENCE_CLOSE_RE.match(line)
            if close_match:
                marker = close_match.group(1)
                if marker[0] == fence_char and len(marker) >= fence_len:
                    fence_char = None
                    fence_len = 0
            continue

        open_match = _FENCE_OPEN_RE.match(line)
        if open_match:
            marker, info = open_match.group(1), open_match.group(2)
            if not (marker[0] == "`" and "`" in info):
                fence_char = marker[0]
                fence_len = len(marker)
                continue

        h2_match = _H2_RE.match(line)
        if not h2_match:
            continue

        heading_text = _clean_heading(h2_match.group(1) or "")
        if start_idx is None:
            if heading_text.casefold() == target_key:
                start_idx = idx
        else:
            return start_idx, idx

    if start_idx is None:
        return None
    return start_idx, len(body_lines)


def _split_frontmatter_prefix(raw: str) -> tuple[str, str]:
    """Return (frontmatter_prefix_including_delimiters, body) preserving frontmatter verbatim."""
    _, body = parse_frontmatter(raw)
    prefix_len = len(raw) - len(body)
    return raw[:prefix_len], body


def _truncate_read_output(text: str, max_chars: int = _MAX_READ_CHARS) -> str:
    """Truncate overly large note reads to protect context budgets."""
    if len(text) <= max_chars:
        return text
    suffix = "\n...[truncated; use section=... to read a specific ## section]"
    cutoff = max(0, max_chars - len(suffix))
    return text[:cutoff].rstrip() + suffix


class MemoryTools:
    """High-level implementation of the obsidian-memory MCP tool surface."""

    def __init__(self, settings: Settings, indexer: VaultIndexer) -> None:
        self.settings = settings
        self.indexer = indexer

    def _vault_unavailable_error(self) -> str | None:
        if self.settings.vault_root is None:
            return (
                "Obsidian vault path is not configured. "
                "Set OBSIDIAN_VAULT_PATH or run `python scripts/setup.py --vault <path>`."
            )
        if not self.settings.vault_root.exists() or not self.settings.vault_root.is_dir():
            return (
                f"Vault root is not accessible or not mounted: {self.settings.vault_root}"
            )
        return None

    def memory_search(
        self,
        query: str,
        domain: str | None = None,
        limit: int = 5,
        include_archived: bool = False,
    ) -> str:
        """Search indexed Obsidian memory notes using hybrid keyword and semantic search."""
        unavailable = self._vault_unavailable_error()
        if unavailable:
            return unavailable

        clamped_limit = min(limit, _MAX_SEARCH_LIMIT) if limit > 0 else limit
        try:
            hits = self.indexer.search(
                query=query,
                domain=domain,
                limit=clamped_limit,
                include_archived=include_archived,
            )
        except (OSError, VaultAccessError, ValueError, sqlite3.Error, RuntimeError) as exc:
            return f"Search error: {exc}"

        if not hits:
            domain_note = f" in domain {domain!r}" if domain else ""
            return f"No memory matches found for query {query!r}{domain_note}."

        lines = [f"Found {len(hits)} memory match(es) for {query!r}:", ""]
        for idx, hit in enumerate(hits, start=1):
            lines.append(f"### {idx}. {hit.rel_path} — {hit.heading}")
            lines.append(
                f"- Domain: `{hit.domain}` | Type: `{hit.note_type}` "
                f"| Updated: `{hit.updated}` | Score: `{hit.score:.4f}`"
            )
            lines.append("")
            lines.append(hit.text)
            lines.append("")
        return "\n".join(lines).rstrip()

    def memory_read(self, path: str, section: str | None = None) -> str:
        """Read a vault note (or a specific ## section) with automatic secret redaction."""
        unavailable = self._vault_unavailable_error()
        if unavailable:
            return unavailable
        assert self.settings.vault_root is not None

        try:
            target = resolve_vault_path(
                self.settings.vault_root, path, require_markdown=True
            )
        except VaultAccessError as exc:
            return f"Access denied: {exc}"

        if not target.is_file():
            return f"Note not found: {path}"

        try:
            size_bytes = target.stat().st_size
            if size_bytes > _MAX_READ_BYTES:
                return (
                    f"Read error for {path}: note exceeds maximum readable size "
                    f"({size_bytes} bytes > {_MAX_READ_BYTES} bytes)."
                )
            raw = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return f"Read error for {path}: {exc}"

        redacted, _ = redact_text(raw)
        if section is None or not section.strip():
            return _truncate_read_output(redacted)

        _, body = _split_frontmatter_prefix(redacted)
        body_lines = body.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        span = _find_h2_section_span(body_lines, section)
        if span is None:
            return f"Section {section!r} not found in {path}."

        start_idx, end_idx = span
        return _truncate_read_output("\n".join(body_lines[start_idx:end_idx]).strip())

    def memory_stage(
        self,
        fact: str,
        domain: str,
        kind: str = "fact",
        target_note: str | None = None,
        evidence: str | None = None,
    ) -> str:
        """Stage a fact/decision/preference into Memory/Staging and sync the index."""
        unavailable = self._vault_unavailable_error()
        if unavailable:
            return unavailable
        assert self.settings.vault_root is not None

        lock_file = vault_lock_path(self.settings.vault_root, self.settings.data_dir)
        try:
            entry = append_staging_entry(
                vault_root=self.settings.vault_root,
                fact=fact,
                domain=domain,
                kind=kind,
                target_note=target_note,
                evidence=evidence,
                lock_path=lock_file,
            )
            self.indexer.sync(full=False, update_vault_index=False)
        except SecretBlockedError as exc:
            return f"Blocked: {exc}"
        except (VaultAccessError, ValueError, OSError, TimeoutError, sqlite3.Error, RuntimeError) as exc:
            return f"Error staging entry: {exc}"

        return (
            f"Staged {entry.entry_id} in {entry.file_rel_path} "
            f"({entry.domain}/{entry.kind})."
        )

    def memory_write_canonical(
        self,
        path: str,
        content: str,
        mode: str = "overwrite",
        section: str | None = None,
    ) -> str:
        """Write or section-update a canonical note after secret and path checks."""
        unavailable = self._vault_unavailable_error()
        if unavailable:
            return unavailable
        assert self.settings.vault_root is not None

        try:
            target = resolve_vault_path(
                self.settings.vault_root, path, require_markdown=True
            )
        except VaultAccessError as exc:
            return f"Access denied: {exc}"

        rel_lower = target.relative_to(self.settings.vault_root.resolve()).as_posix().lower()
        if rel_lower.startswith(_NON_CANONICAL_PREFIXES) or rel_lower in _NON_CANONICAL_FILES:
            return (
                f"Access denied: {path!r} is a managed memory path and cannot be "
                "overwritten via memory_write_canonical."
            )

        try:
            assert_no_secrets_for_write(content)
        except SecretBlockedError as exc:
            return f"Blocked: {exc}"

        lock_file = vault_lock_path(self.settings.vault_root, self.settings.data_dir)
        try:
            with file_lock(lock_file):
                if mode == "overwrite":
                    final_text = content
                elif mode == "replace_section":
                    if section is None or not section.strip():
                        return "Error: 'section' is required when mode='replace_section'."
                    if not target.is_file():
                        return f"Note not found: {path}"
                    try:
                        existing = target.read_text(encoding="utf-8", errors="replace")
                    except OSError as exc:
                        return f"Read error for {path}: {exc}"

                    fm_prefix, body = _split_frontmatter_prefix(existing)
                    body_lines = body.replace("\r\n", "\n").replace("\r", "\n").split("\n")
                    span = _find_h2_section_span(body_lines, section)
                    if span is None:
                        return f"Section {section!r} not found in {path}."

                    start_idx, end_idx = span
                    new_body_norm = content.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
                    first_line = new_body_norm.split("\n", 1)[0] if new_body_norm else ""
                    first_h2 = _H2_RE.match(first_line)
                    if (
                        first_h2
                        and _clean_heading(first_h2.group(1) or "").casefold()
                        == _normalize_section_name(section)
                    ):
                        replacement_lines = new_body_norm.split("\n")
                    else:
                        replacement_lines = [body_lines[start_idx]]
                        if new_body_norm:
                            replacement_lines.extend(new_body_norm.split("\n"))

                    before = body_lines[:start_idx]
                    after = body_lines[end_idx:]
                    if after and replacement_lines and replacement_lines[-1] != "" and after[0] != "":
                        replacement_lines.append("")

                    rebuilt_body = "\n".join(before + replacement_lines + after).rstrip("\n") + "\n"
                    final_text = fm_prefix + rebuilt_body
                else:
                    return f"Error: unsupported write mode {mode!r}; expected 'overwrite' or 'replace_section'."

                try:
                    assert_no_secrets_for_write(final_text)
                except SecretBlockedError as exc:
                    return f"Blocked: {exc}"

                atomic_write_text(target, final_text)
            stats = self.indexer.sync(full=False, update_vault_index=True)
        except (OSError, TimeoutError, sqlite3.Error, RuntimeError) as exc:
            return f"Write error for {path}: {exc}"

        return (
            f"Updated {path} (mode={mode}); synced {stats.indexed_files} file(s), "
            f"{stats.total_chunks} total chunk(s)."
        )

    def memory_list_staging(self, include_processed: bool = False) -> str:
        """List pending (and optionally archived) staging entries."""
        unavailable = self._vault_unavailable_error()
        if unavailable:
            return unavailable
        assert self.settings.vault_root is not None

        try:
            entries = list_staging_entries(
                self.settings.vault_root, include_archived=include_processed
            )
        except OSError as exc:
            return f"Error listing staging entries: {exc}"

        if not entries:
            return (
                "No staging entries found."
                if include_processed
                else "No pending staging entries."
            )

        lines = [f"Found {len(entries)} staging entry/entries:", ""]
        for entry in entries:
            target = entry.target_note or "unassigned"
            safe_fact, _ = redact_text(entry.fact)
            line = (
                f"- `{entry.entry_id}` [{entry.file_rel_path}] "
                f"**{entry.domain}/{entry.kind}** ({target}, {entry.timestamp}): {safe_fact}"
            )
            if entry.evidence:
                safe_evidence, _ = redact_text(entry.evidence)
                line = f"{line} (Evidence: {safe_evidence})"
            lines.append(line)
        return "\n".join(lines)

    def memory_archive_staging(
        self,
        files: list[str] | None = None,
        entry_ids: list[str] | None = None,
    ) -> str:
        """Archive consolidated staging entries and sync the search index."""
        unavailable = self._vault_unavailable_error()
        if unavailable:
            return unavailable
        assert self.settings.vault_root is not None

        if files is None and entry_ids is None:
            return "Error: provide 'files' and/or 'entry_ids' to archive."

        lock_file = vault_lock_path(self.settings.vault_root, self.settings.data_dir)
        try:
            result = archive_staging_entries(
                self.settings.vault_root,
                files=files,
                entry_ids=entry_ids,
                lock_path=lock_file,
            )
            self.indexer.sync(full=False, update_vault_index=False)
        except (VaultAccessError, ValueError, OSError, TimeoutError, sqlite3.Error, RuntimeError) as exc:
            return f"Error archiving staging entries: {exc}"

        archived_files = ", ".join(result["archived_files"]) or "none"
        return (
            f"Archived {result['archived_count']} staging entry/entries "
            f"to [{archived_files}]; {result['remaining_pending']} pending remaining."
        )

    def memory_reindex(
        self, full: bool = False, record_consolidation: bool = False
    ) -> str:
        """Re-synchronize the vault index, rebuild Vault Index.md, and optionally record consolidation."""
        unavailable = self._vault_unavailable_error()
        if unavailable:
            return unavailable

        try:
            stats = self.indexer.sync(full=full, update_vault_index=True)
            consolidation_note = ""
            if record_consolidation:
                state = record_consolidation_run(self.settings.state_path)
                consolidation_note = (
                    f" Consolidation recorded at {state['last_consolidation_at']}."
                )
        except (VaultAccessError, OSError, TimeoutError, sqlite3.Error, RuntimeError) as exc:
            return f"Reindex error: {exc}"

        return (
            f"Reindex complete: indexed={stats.indexed_files}, "
            f"skipped={stats.skipped_files}, deleted={stats.deleted_files}, "
            f"total_chunks={stats.total_chunks}, redaction_alerts={stats.redaction_alerts}."
            f"{consolidation_note}"
        )


def create_server(
    settings: Settings | None = None, embedder: Embedder | None = None
) -> FastMCP:
    """Create and configure the ObsidianMemory FastMCP/MCPServer instance."""
    resolved_settings = settings if settings is not None else load_settings()
    indexer = VaultIndexer(settings=resolved_settings, embedder=embedder)
    tools = MemoryTools(settings=resolved_settings, indexer=indexer)

    mcp = FastMCP("ObsidianMemory")

    _read_only = ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )
    _append_only = ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    )
    _destructive = ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=False,
        openWorldHint=False,
    )
    _idempotent_maintenance = ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )

    @mcp.tool(annotations=_read_only)
    def memory_search(
        query: str,
        domain: str | None = None,
        limit: int = 5,
        include_archived: bool = False,
    ) -> str:
        """Search Obsidian memory notes using hybrid FTS5 keyword and vector semantic search."""
        return tools.memory_search(
            query=query,
            domain=domain,
            limit=limit,
            include_archived=include_archived,
        )

    @mcp.tool(annotations=_read_only)
    def memory_read(path: str, section: str | None = None) -> str:
        """Read a vault note or specific ## section with automatic secret redaction."""
        return tools.memory_read(path=path, section=section)

    @mcp.tool(annotations=_append_only)
    def memory_stage(
        fact: str,
        domain: str,
        kind: Literal["fact", "preference", "decision", "correction", "project"] = "fact",
        target_note: str | None = None,
        evidence: str | None = None,
    ) -> str:
        """Stage a new memory fact, preference, decision, correction, or project update."""
        return tools.memory_stage(
            fact=fact,
            domain=domain,
            kind=kind,
            target_note=target_note,
            evidence=evidence,
        )

    @mcp.tool(annotations=_destructive)
    def memory_write_canonical(
        path: str,
        content: str,
        mode: Literal["overwrite", "replace_section"] = "overwrite",
        section: str | None = None,
    ) -> str:
        """Write or section-replace a canonical vault note with secret blocking and index sync."""
        return tools.memory_write_canonical(
            path=path,
            content=content,
            mode=mode,
            section=section,
        )

    @mcp.tool(annotations=_read_only)
    def memory_list_staging(include_processed: bool = False) -> str:
        """List pending staging entries (or all staging entries when include_processed=True)."""
        return tools.memory_list_staging(include_processed=include_processed)

    @mcp.tool(annotations=_destructive)
    def memory_archive_staging(
        files: list[str] | None = None,
        entry_ids: list[str] | None = None,
    ) -> str:
        """Snapshot-safely archive processed staging entries into Memory/Archive/Staging/."""
        return tools.memory_archive_staging(files=files, entry_ids=entry_ids)

    @mcp.tool(annotations=_idempotent_maintenance)
    def memory_reindex(
        full: bool = False, record_consolidation: bool = False
    ) -> str:
        """Rebuild the hybrid search index and Vault Index.md, optionally recording consolidation."""
        return tools.memory_reindex(
            full=full, record_consolidation=record_consolidation
        )

    return mcp


def main() -> None:
    """CLI entrypoint for launching the stdio MCP server."""
    create_server().run(transport="stdio")


if __name__ == "__main__":
    main()
