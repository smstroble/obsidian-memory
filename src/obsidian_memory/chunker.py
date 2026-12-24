"""Heading-aware Markdown chunker and note metadata extractor."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from obsidian_memory.vault import parse_frontmatter

_ATX_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}(?:\s+(.*))?$")
_H2_RE = re.compile(r"^\s{0,3}##\s+(.+?)\s*$")
_H3_RE = re.compile(r"^\s{0,3}###\s+(.+?)\s*$")
_FENCE_OPEN_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
_FENCE_CLOSE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})\s*$")
_TABLE_SEP_RE = re.compile(r"^\|[\s:|-]+\|$")

_SUMMARY_MAX_CHARS = 140
_TABLE_MARGIN_CHARS = 150


@dataclass(frozen=True, slots=True)
class NoteMeta:
    """Normalized metadata for a Markdown note."""

    rel_path: str
    title: str
    note_type: str
    domain: str
    status: str
    summary: str
    tags: list[str]
    updated: str


@dataclass(frozen=True, slots=True)
class Chunk:
    """A single heading-aware text chunk belonging to a note."""

    rel_path: str
    heading: str
    chunk_index: int
    text: str
    meta: NoteMeta


def _clean_heading(raw_heading: str) -> str:
    """Strip optional trailing ATX closing hashes and whitespace."""
    return re.sub(r"\s+#+\s*$", "", raw_heading).strip()


def _infer_note_type(rel_lower: str) -> str:
    """Infer note_type from vault-relative path conventions."""
    if rel_lower.startswith("memory/staging/"):
        return "staging"
    if rel_lower.startswith("memory/archive/"):
        return "archive"
    if rel_lower == "memory/core profile.md":
        return "core_profile"
    if rel_lower == "memory/vault index.md":
        return "vault_index"
    if rel_lower == "memory/review queue.md":
        return "review_queue"
    return "canonical"


def _infer_domain(posix_path: PurePosixPath) -> str:
    """Infer domain from the lowercase top-level folder, or 'general' at root."""
    parts = [part for part in posix_path.parts if part not in ("", ".")]
    if len(parts) > 1:
        return parts[0].lower()
    return "general"


def _extract_fallback_summary(body: str) -> str:
    """Return the first non-empty non-heading line (or first ATX heading), trimmed to 140 chars."""
    first_heading: str | None = None
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        heading_match = _ATX_HEADING_RE.match(stripped)
        if heading_match:
            if first_heading is None:
                first_heading = _clean_heading(heading_match.group(1) or "")
            continue
        return stripped[:_SUMMARY_MAX_CHARS]
    return (first_heading or "")[:_SUMMARY_MAX_CHARS]


def _normalize_tags(raw_tags: Any) -> list[str]:
    """Normalize frontmatter tags (string, list, or missing) into unique lowercase strings."""
    items: list[Any]
    if isinstance(raw_tags, str):
        items = re.split(r"[,\s]+", raw_tags)
    elif isinstance(raw_tags, (list, tuple, set)):
        items = list(raw_tags)
    elif raw_tags is not None and not isinstance(raw_tags, bool):
        items = [raw_tags]
    else:
        items = []

    normalized: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item is None:
            continue
        tag = str(item).strip().lstrip("#").lower()
        if tag and tag not in seen:
            seen.add(tag)
            normalized.append(tag)
    return normalized


def _normalize_updated(raw_updated: Any, mtime_iso: str) -> str:
    """Convert frontmatter updated value (including PyYAML date/datetime) to string."""
    if isinstance(raw_updated, (datetime, date)):
        return raw_updated.isoformat()
    if raw_updated is not None:
        text = str(raw_updated).strip()
        if text:
            return text
    return mtime_iso


def _non_empty_str(value: Any) -> str | None:
    """Return stripped string if value is present and non-empty, else None."""
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text if text else None


def extract_note_meta(rel_path: str, raw: str, mtime_iso: str) -> tuple[NoteMeta, str]:
    """Parse frontmatter and extract normalized NoteMeta along with the Markdown body."""
    fm, body = parse_frontmatter(raw)

    posix_path = PurePosixPath(rel_path.replace("\\", "/"))
    rel_posix = posix_path.as_posix().lstrip("./")
    rel_lower = rel_posix.lower()

    title = Path(rel_path).stem
    note_type = _non_empty_str(fm.get("type")) or _infer_note_type(rel_lower)
    domain = _non_empty_str(fm.get("domain")) or _infer_domain(posix_path)
    default_status = "archived" if rel_lower.startswith("memory/archive/") else "active"
    status = _non_empty_str(fm.get("status")) or default_status
    summary = _non_empty_str(fm.get("summary")) or _extract_fallback_summary(body)
    tags = _normalize_tags(fm.get("tags"))
    updated = _normalize_updated(fm.get("updated"), mtime_iso)

    meta = NoteMeta(
        rel_path=rel_path,
        title=title,
        note_type=note_type,
        domain=domain,
        status=status,
        summary=summary,
        tags=tags,
        updated=updated,
    )
    return meta, body


def _match_fence_open(line: str) -> tuple[str, int] | None:
    """Return (fence_char, length) if line opens a CommonMark fenced code block."""
    match = _FENCE_OPEN_RE.match(line)
    if not match:
        return None
    marker, info = match.group(1), match.group(2)
    if marker[0] == "`" and "`" in info:
        return None
    return marker[0], len(marker)


def _is_fence_close(line: str, fence_char: str, fence_len: int) -> bool:
    """Return True if line closes the currently open fenced code block."""
    match = _FENCE_CLOSE_RE.match(line)
    if not match:
        return False
    marker = match.group(1)
    return marker[0] == fence_char and len(marker) >= fence_len


def _split_sections(body: str) -> list[tuple[str, bool, str]]:
    """Split normalized Markdown body into (heading, is_intro, section_text) tuples."""
    sections: list[tuple[str, bool, str]] = []
    h2: str | None = None
    h3: str | None = None
    current_heading = "Overview"
    current_is_intro = True
    current_lines: list[str] = []
    has_body_content = False

    fence_char: str | None = None
    fence_len = 0

    def flush() -> None:
        nonlocal current_lines, has_body_content
        if has_body_content:
            text = "\n".join(current_lines).strip()
            if text:
                sections.append((current_heading, current_is_intro, text))
        current_lines = []
        has_body_content = False

    for line in body.split("\n"):
        if fence_char is not None:
            current_lines.append(line)
            has_body_content = True
            if _is_fence_close(line, fence_char, fence_len):
                fence_char = None
                fence_len = 0
            continue

        opened = _match_fence_open(line)
        if opened is not None:
            fence_char, fence_len = opened
            current_lines.append(line)
            has_body_content = True
            continue

        h2_match = _H2_RE.match(line)
        if h2_match is not None:
            flush()
            h2 = _clean_heading(h2_match.group(1))
            h3 = None
            current_heading = h2
            current_is_intro = False
            current_lines = []
            continue

        h3_match = _H3_RE.match(line)
        if h3_match is not None:
            flush()
            h3 = _clean_heading(h3_match.group(1))
            current_heading = f"{h2} > {h3}" if h2 else h3
            current_is_intro = False
            current_lines = []
            continue

        current_lines.append(line)
        if line.strip():
            has_body_content = True

    flush()
    return sections


def _parse_blocks(section_text: str) -> list[tuple[str, str]]:
    """Split section text into atomic ('code' | 'table' | 'para', text) blocks."""
    blocks: list[tuple[str, str]] = []
    cur_kind: str | None = None
    cur_lines: list[str] = []
    fence_char: str | None = None
    fence_len = 0

    def flush_block() -> None:
        nonlocal cur_kind, cur_lines
        if cur_kind is not None and cur_lines:
            text = "\n".join(cur_lines).strip("\n")
            if text.strip():
                blocks.append((cur_kind, text))
        cur_kind = None
        cur_lines = []

    for line in section_text.split("\n"):
        if fence_char is not None:
            cur_lines.append(line)
            if _is_fence_close(line, fence_char, fence_len):
                fence_char = None
                fence_len = 0
                flush_block()
            continue

        opened = _match_fence_open(line)
        if opened is not None:
            flush_block()
            fence_char, fence_len = opened
            cur_kind = "code"
            cur_lines = [line]
            continue

        if not line.strip():
            flush_block()
            continue

        if line.lstrip().startswith("|"):
            if cur_kind != "table":
                flush_block()
                cur_kind = "table"
            cur_lines.append(line)
            continue

        if cur_kind != "para":
            flush_block()
            cur_kind = "para"
        cur_lines.append(line)

    flush_block()
    return blocks


def _split_long_line(line: str, limit: int) -> list[str]:
    """Split a single line exceeding limit on whitespace boundaries when possible."""
    if len(line) <= limit:
        return [line]

    parts: list[str] = []
    remaining = line
    while len(remaining) > limit:
        split_at = remaining.rfind(" ", 0, limit + 1)
        if split_at <= 0:
            split_at = limit
            parts.append(remaining[:split_at])
            remaining = remaining[split_at:]
        else:
            parts.append(remaining[:split_at].rstrip())
            remaining = remaining[split_at + 1 :].lstrip()
    if remaining:
        parts.append(remaining)
    return parts


def _split_oversized_text_block(block_text: str, limit: int) -> list[str]:
    """Split a single non-table block on line boundaries (and word boundaries if needed)."""
    pieces: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in block_text.split("\n"):
        for subline in _split_long_line(line, limit):
            added = len(subline) if not current else 1 + len(subline)
            if current and current_len + added > limit:
                pieces.append("\n".join(current))
                current = [subline]
                current_len = len(subline)
            else:
                current.append(subline)
                current_len += added

    if current:
        pieces.append("\n".join(current))
    return pieces


def _split_oversized_table(table_text: str, prefix_len: int, max_chars: int) -> list[str]:
    """Split an oversized Markdown table on row boundaries, preserving header rows."""
    rows = table_text.split("\n")
    has_header = len(rows) >= 2 and bool(_TABLE_SEP_RE.match(rows[1].strip()))
    header = rows[:2] if has_header else []
    data_rows = rows[2:] if has_header else rows

    if not data_rows:
        return [table_text]

    body_limit = max(max_chars - prefix_len - 1, 1)
    # Allow up to +150 margin if header + a single row exceeds max_chars.
    hard_limit = max(max_chars + _TABLE_MARGIN_CHARS - prefix_len - 1, body_limit)

    chunks: list[str] = []
    current = list(header)
    has_data = False

    for row in data_rows:
        candidate = current + [row]
        candidate_len = sum(len(r) for r in candidate) + max(len(candidate) - 1, 0)
        effective_limit = body_limit if has_data else hard_limit
        if has_data and candidate_len > effective_limit:
            chunks.append("\n".join(current))
            current = list(header) + [row]
            has_data = True
        else:
            current = candidate
            has_data = True

    if has_data:
        chunks.append("\n".join(current))
    return chunks


def _split_section_text(
    section_text: str, prefix: str, max_chars: int
) -> list[str]:
    """Split a section into chunk bodies fitting within max_chars (with table margin)."""
    if len(prefix) + 1 + len(section_text) <= max_chars:
        return [f"{prefix}\n{section_text}"]

    body_limit = max(max_chars - len(prefix) - 1, 1)
    blocks = _parse_blocks(section_text)

    body_chunks: list[str] = []
    current_blocks: list[str] = []
    current_len = 0

    def flush_current() -> None:
        nonlocal current_blocks, current_len
        if current_blocks:
            body_chunks.append("\n\n".join(current_blocks))
            current_blocks = []
            current_len = 0

    for kind, block_text in blocks:
        if len(block_text) > body_limit:
            flush_current()
            if kind == "table":
                body_chunks.extend(
                    _split_oversized_table(block_text, len(prefix), max_chars)
                )
            else:
                body_chunks.extend(_split_oversized_text_block(block_text, body_limit))
            continue

        added = len(block_text) if not current_blocks else 2 + len(block_text)
        if current_blocks and current_len + added > body_limit:
            flush_current()
            current_blocks = [block_text]
            current_len = len(block_text)
        else:
            current_blocks.append(block_text)
            current_len += added

    flush_current()
    return [f"{prefix}\n{body_part}" for body_part in body_chunks]


def chunk_markdown(
    rel_path: str,
    raw: str,
    mtime_iso: str,
    max_chars: int = 1600,
) -> tuple[NoteMeta, list[Chunk]]:
    """Extract NoteMeta and split a Markdown note into heading-aware Chunks."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    meta, body = extract_note_meta(rel_path, raw, mtime_iso)
    normalized_body = body.replace("\r\n", "\n").replace("\r", "\n")

    chunks: list[Chunk] = []
    chunk_index = 0
    for heading, is_intro, section_text in _split_sections(normalized_body):
        prefix = f"[{meta.title}]" if is_intro else f"[{meta.title} > {heading}]"
        for text in _split_section_text(section_text, prefix, max_chars):
            chunks.append(
                Chunk(
                    rel_path=rel_path,
                    heading=heading,
                    chunk_index=chunk_index,
                    text=text,
                    meta=meta,
                )
            )
            chunk_index += 1

    return meta, chunks
