"""Staging queue manager and consolidation state persistence."""

from __future__ import annotations

import json
import re
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from obsidian_memory.locking import file_lock, vault_lock_path
from obsidian_memory.redactor import assert_no_secrets_for_write
from obsidian_memory.vault import (
    VaultAccessError,
    atomic_write_text,
    iter_allowed_markdown_files,
    parse_frontmatter,
    render_frontmatter,
    resolve_vault_path,
)

VALID_STAGING_KINDS = frozenset(
    {"fact", "preference", "decision", "correction", "project"}
)

_MARKER_RE = re.compile(
    r"<!--\s*id:([^|\s>]+)\s*\|\s*ts:([^|]+?)\s*\|\s*domain:([^|]+?)\s*\|\s*kind:([^|]+?)\s*\|\s*target:(.*?)\s*-->\s*$"
)
_FALLBACK_BULLET_RE = re.compile(
    r"^-\s*\*\*[^*]+\*\*\s*\([^)]*\):\s*(.*)$"
)
_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2})-\d{2}")
_STAGING_HEADING_RE = re.compile(r"^#\s+Staging\b.*$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class StagingEntry:
    """A single staged memory entry parsed from or appended to a staging note."""

    entry_id: str
    file_rel_path: str
    timestamp: str
    domain: str
    kind: str
    target_note: str | None
    fact: str
    evidence: str | None


def _normalize_single_line(text: str) -> str:
    """Collapse line breaks and escape HTML comment delimiters."""
    collapsed = " ".join(text.splitlines()).strip()
    return collapsed.replace("<!--", "< !--").replace("-->", "-- >")


def _format_staging_line(entry: StagingEntry) -> str:
    """Format a StagingEntry as a self-contained bullet line with embedded marker."""
    target_display = entry.target_note if entry.target_note is not None else "unassigned"
    marker = (
        f"<!-- id:{entry.entry_id} | ts:{entry.timestamp} | domain:{entry.domain} "
        f"| kind:{entry.kind} | target:{entry.target_note or ''} -->"
    )
    body = f"- **{entry.domain}/{entry.kind}** ({target_display}): {entry.fact}"
    if entry.evidence is not None:
        body = f"{body} | Evidence: {entry.evidence}"
    return f"{body} {marker}"


def _parse_entry_line(line: str, file_rel_path: str) -> StagingEntry | None:
    """Parse a single markdown line into a StagingEntry using its trailing marker."""
    stripped = line.rstrip("\r\n")
    marker_start = stripped.rfind("<!-- id:")
    if marker_start == -1:
        return None
    marker_match = _MARKER_RE.fullmatch(stripped[marker_start:])
    if not marker_match:
        return None

    entry_id, ts, domain, kind, raw_target = (
        part.strip() for part in marker_match.groups()
    )
    target_note = raw_target or None

    body_part = stripped[:marker_start].strip()
    expected_prefix = f"- **{domain}/{kind}** ({target_note or 'unassigned'}): "
    if body_part.startswith(expected_prefix):
        rest = body_part[len(expected_prefix) :]
    else:
        fallback = _FALLBACK_BULLET_RE.match(body_part)
        rest = fallback.group(1) if fallback else body_part

    evidence: str | None = None
    if " | Evidence: " in rest:
        fact_part, evidence_part = rest.rsplit(" | Evidence: ", 1)
        fact = fact_part.strip()
        evidence = evidence_part.strip() or None
    else:
        fact = rest.strip()

    return StagingEntry(
        entry_id=entry_id,
        file_rel_path=file_rel_path,
        timestamp=ts,
        domain=domain,
        kind=kind,
        target_note=target_note,
        fact=fact,
        evidence=evidence,
    )


def _has_manual_user_content(kept_lines: list[str]) -> bool:
    """Return True if kept_lines contains user-authored text beyond staging boilerplate."""
    if not kept_lines:
        return False
    raw = "\n".join(kept_lines) + "\n"
    _, body = parse_frontmatter(raw)
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _STAGING_HEADING_RE.match(stripped):
            continue
        return True
    return False


def _iter_staging_files(
    vault_root: Path, subdir_rel: str, *, recursive: bool
) -> list[Path]:
    """Return allowed markdown files inside a vault staging subdirectory."""
    try:
        subdir_path = resolve_vault_path(vault_root, subdir_rel)
    except VaultAccessError:
        return []
    if not subdir_path.is_dir():
        return []

    resolved_root = vault_root.resolve()
    resolved_subdir = subdir_path.resolve()
    results: list[Path] = []
    for candidate in iter_allowed_markdown_files(resolved_subdir):
        if not recursive and candidate.parent != resolved_subdir:
            continue
        try:
            rel_posix = candidate.relative_to(resolved_root).as_posix()
            resolved = resolve_vault_path(vault_root, rel_posix)
        except (ValueError, VaultAccessError):
            continue
        results.append(resolved)
    return sorted(results)


def _append_lines_to_note(
    note_path: Path,
    lines: list[str],
    meta: dict[str, object],
    heading: str,
) -> None:
    """Append lines to an existing note or create it with frontmatter and heading."""
    joined = "\n".join(lines) + "\n"
    if note_path.exists():
        existing = note_path.read_text(encoding="utf-8", errors="replace")
        if existing.strip():
            prefix = existing if existing.endswith("\n") else (existing + "\n")
            atomic_write_text(note_path, prefix + joined)
            return

    content = render_frontmatter(meta, f"\n# {heading}\n\n{joined}")
    atomic_write_text(note_path, content)


def append_staging_entry(
    vault_root: Path,
    fact: str,
    domain: str,
    kind: str = "fact",
    target_note: str | None = None,
    evidence: str | None = None,
    *,
    lock_path: Path | None = None,
) -> StagingEntry:
    """Validate and append a staging entry to Memory/Staging/<YYYY-MM-DD>.md."""
    if not isinstance(kind, str) or kind not in VALID_STAGING_KINDS:
        valid_list = ", ".join(sorted(VALID_STAGING_KINDS))
        raise ValueError(f"Unknown staging kind {kind!r}; expected one of: {valid_list}")
    if not isinstance(fact, str) or not fact.strip():
        raise ValueError("Staging fact must be a non-empty string.")
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError("Staging domain must be a non-empty string.")

    assert_no_secrets_for_write(fact)
    assert_no_secrets_for_write(domain)
    if evidence is not None and evidence.strip():
        assert_no_secrets_for_write(evidence)

    clean_target: str | None = None
    if target_note is not None and target_note.strip():
        assert_no_secrets_for_write(target_note)
        candidate_target = target_note.strip().replace("\\", "/")
        if "|" in candidate_target:
            raise ValueError("Staging target_note must not contain '|'.")
        resolve_vault_path(vault_root, candidate_target)
        clean_target = _normalize_single_line(candidate_target)

    clean_domain = _normalize_single_line(domain).replace("|", "/")
    clean_fact = _normalize_single_line(fact).replace(" | Evidence: ", " / Evidence: ")
    clean_evidence = (
        _normalize_single_line(evidence).replace(" | Evidence: ", " / Evidence: ")
        if evidence is not None and evidence.strip()
        else None
    )

    now = datetime.now(timezone.utc)
    date_str = now.date().isoformat()
    entry_id = f"stg_{now.strftime('%Y%m%d')}_{now.strftime('%H%M%S')}_{secrets.token_hex(4)}"
    timestamp = now.isoformat()
    rel_path = f"Memory/Staging/{date_str}.md"
    staging_path = resolve_vault_path(vault_root, rel_path)

    entry = StagingEntry(
        entry_id=entry_id,
        file_rel_path=rel_path,
        timestamp=timestamp,
        domain=clean_domain,
        kind=kind,
        target_note=clean_target,
        fact=clean_fact,
        evidence=clean_evidence,
    )
    line = _format_staging_line(entry)
    effective_lock = lock_path or vault_lock_path(vault_root)
    with file_lock(effective_lock):
        _append_lines_to_note(
            note_path=staging_path,
            lines=[line],
            meta={
                "type": "staging",
                "domain": "memory",
                "status": "active",
                "updated": now.date(),
            },
            heading=f"Staging ({date_str})",
        )
    return entry


def list_staging_entries(
    vault_root: Path, include_archived: bool = False
) -> list[StagingEntry]:
    """List staging entries sorted chronologically, optionally including archived entries."""
    resolved_root = vault_root.resolve()
    files = _iter_staging_files(vault_root, "Memory/Staging", recursive=False)
    if include_archived:
        files.extend(
            _iter_staging_files(vault_root, "Memory/Archive/Staging", recursive=True)
        )

    entries: list[StagingEntry] = []
    for file_path in files:
        if not file_path.is_file():
            continue
        rel_path = file_path.relative_to(resolved_root).as_posix()
        try:
            raw = file_path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            continue
        for line in raw.splitlines():
            entry = _parse_entry_line(line, rel_path)
            if entry is not None:
                entries.append(entry)

    entries.sort(key=lambda e: (e.timestamp, e.entry_id, e.file_rel_path))
    return entries


def _resolve_staging_file(vault_root: Path, raw_file: str) -> Path:
    """Resolve a staging file path and ensure it resides under Memory/Staging/."""
    resolved_root = vault_root.resolve()
    resolved = resolve_vault_path(vault_root, raw_file)
    rel_posix = resolved.relative_to(resolved_root).as_posix()
    if not rel_posix.lower().startswith("memory/staging/"):
        if "/" not in raw_file and "\\" not in raw_file:
            resolved = resolve_vault_path(vault_root, f"Memory/Staging/{raw_file}")
            rel_posix = resolved.relative_to(resolved_root).as_posix()
        if not rel_posix.lower().startswith("memory/staging/"):
            raise VaultAccessError(
                f"Path is outside Memory/Staging/: {rel_posix}"
            )
    return resolved


def _archive_month_for_file(file_path: Path, first_entry: StagingEntry) -> str:
    """Determine YYYY-MM archive bucket from staging filename or entry timestamp."""
    match = _DATE_PREFIX_RE.match(file_path.stem)
    if match:
        return match.group(1)
    if len(first_entry.timestamp) >= 7 and re.match(
        r"^\d{4}-\d{2}$", first_entry.timestamp[:7]
    ):
        return first_entry.timestamp[:7]
    return datetime.now(timezone.utc).strftime("%Y-%m")


def archive_staging_entries(
    vault_root: Path,
    files: list[str] | None = None,
    entry_ids: list[str] | None = None,
    *,
    lock_path: Path | None = None,
) -> dict:
    """Snapshot-safely archive matching staging entries to Memory/Archive/Staging/<YYYY-MM>/."""
    resolved_root = vault_root.resolve()
    effective_lock = lock_path or vault_lock_path(vault_root)

    with file_lock(effective_lock):
        if files is not None:
            seen: set[Path] = set()
            candidate_files: list[Path] = []
            for raw_file in files:
                resolved = _resolve_staging_file(vault_root, raw_file)
                if resolved not in seen and resolved.is_file():
                    seen.add(resolved)
                    candidate_files.append(resolved)
        else:
            candidate_files = _iter_staging_files(
                vault_root, "Memory/Staging", recursive=False
            )

        target_ids: set[str] | None = set(entry_ids) if entry_ids is not None else None
        if (target_ids is not None and not target_ids) or (
            target_ids is None and files is None
        ):
            remaining = len(list_staging_entries(vault_root, include_archived=False))
            return {
                "archived_count": 0,
                "archived_files": [],
                "remaining_pending": remaining,
            }

        archived_count = 0
        archived_files: set[str] = set()
        today_utc = datetime.now(timezone.utc).date()

        for file_path in candidate_files:
            if not file_path.is_file():
                continue
            rel_path = file_path.relative_to(resolved_root).as_posix()
            raw = file_path.read_text(encoding="utf-8", errors="replace")

            matched_lines: list[str] = []
            matched_entries: list[StagingEntry] = []
            kept_lines: list[str] = []
            remaining_in_file = 0

            for line in raw.splitlines():
                entry = _parse_entry_line(line, rel_path)
                if entry is None:
                    kept_lines.append(line)
                    continue
                if target_ids is None or entry.entry_id in target_ids:
                    matched_lines.append(line)
                    matched_entries.append(entry)
                else:
                    kept_lines.append(line)
                    remaining_in_file += 1

            if not matched_lines:
                continue

            year_month = _archive_month_for_file(file_path, matched_entries[0])
            archive_rel = f"Memory/Archive/Staging/{year_month}/{file_path.name}"
            archive_path = resolve_vault_path(vault_root, archive_rel)

            _append_lines_to_note(
                note_path=archive_path,
                lines=matched_lines,
                meta={
                    "type": "archive",
                    "domain": "memory",
                    "status": "archived",
                    "updated": today_utc,
                },
                heading=f"Archived Staging ({year_month})",
            )

            if remaining_in_file == 0 and not _has_manual_user_content(kept_lines):
                file_path.unlink()
            else:
                updated_text = "\n".join(kept_lines).rstrip("\n") + "\n"
                atomic_write_text(file_path, updated_text)

            archived_count += len(matched_lines)
            archived_files.add(archive_rel)

        remaining_pending = len(list_staging_entries(vault_root, include_archived=False))
        return {
            "archived_count": archived_count,
            "archived_files": sorted(archived_files),
            "remaining_pending": remaining_pending,
        }


def read_state(state_path: Path) -> dict:
    """Read consolidation state JSON from state_path, returning {} if missing or invalid."""
    if not state_path.is_file():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def record_consolidation_run(
    state_path: Path, *, lock_path: Path | None = None
) -> dict:
    """Atomically record the current UTC timestamp as last_consolidation_at in state_path."""
    effective_lock = lock_path or (state_path.parent / ".state.lock")
    with file_lock(effective_lock):
        state = read_state(state_path)
        state["last_consolidation_at"] = datetime.now(timezone.utc).isoformat()
        atomic_write_text(
            state_path,
            json.dumps(state, indent=2) + "\n",
            preserve_mode=False,
        )
        return state
