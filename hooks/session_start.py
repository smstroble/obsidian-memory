"""Lightweight SessionStart hook for injecting Obsidian vault memory context."""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow running directly from the plugin repo even if not installed in editable mode.
_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = str(_PLUGIN_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from obsidian_memory.config import MAX_SESSION_CHARS, STALE_HOURS, load_settings
from obsidian_memory.redactor import redact_text
from obsidian_memory.staging import read_state
from obsidian_memory.vault import (
    VaultAccessError,
    iter_allowed_markdown_files,
    parse_frontmatter,
    resolve_vault_path,
)

_TRAILING_MARKER_RE = re.compile(r"\s*<!--.*?-->\s*$")
_UNCHECKED_ITEM_RE = re.compile(r"^\s*[-*]\s+\[ \]")
_TRUNCATION_SUFFIX = "\n...[truncated]"


def _read_stdin_safely() -> dict:
    """Read and parse hook stdin JSON without failing on empty or malformed input."""
    if sys.stdin is None or sys.stdin.isatty():
        return {}
    try:
        raw = sys.stdin.read()
    except OSError:
        return {}
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _read_note_body(vault_root: Path, rel_path: str) -> str:
    """Read a vault note, strip leading YAML frontmatter, and redact secrets."""
    try:
        note_path = resolve_vault_path(vault_root, rel_path)
        if not note_path.is_file():
            return ""
        raw = note_path.read_text(encoding="utf-8", errors="replace")
    except (VaultAccessError, OSError):
        return ""

    _, body = parse_frontmatter(raw)
    redacted, _ = redact_text(body)
    return redacted.strip()


def _read_pending_staging_bullets(
    vault_root: Path, limit: int = 8
) -> tuple[list[str], int]:
    """Return (latest_bullets, total_count) from Memory/Staging/*.md."""
    try:
        staging_dir = resolve_vault_path(vault_root, "Memory/Staging")
        if not staging_dir.is_dir():
            return [], 0
        resolved_staging = staging_dir.resolve()
        candidates = [
            path
            for path in iter_allowed_markdown_files(resolved_staging)
            if path.parent == resolved_staging
        ]
    except (VaultAccessError, OSError):
        return [], 0

    bullets: list[str] = []
    for file_path in candidates:
        try:
            raw = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        _, body = parse_frontmatter(raw)
        for line in body.splitlines():
            stripped = line.strip()
            if not stripped.startswith(("- ", "* ")):
                continue
            cleaned = _TRAILING_MARKER_RE.sub("", stripped).strip()
            if not cleaned:
                continue
            redacted, _ = redact_text(cleaned)
            bullets.append(redacted)

    total = len(bullets)
    return (bullets[-limit:] if limit > 0 else []), total


def _count_unchecked_review_items(vault_root: Path) -> int:
    """Count unchecked '- [ ]' checklist lines in Memory/Review Queue.md."""
    body = _read_note_body(vault_root, "Memory/Review Queue.md")
    if not body:
        return 0
    return sum(1 for line in body.splitlines() if _UNCHECKED_ITEM_RE.match(line))


def _parse_iso_utc(raw_ts: object) -> datetime | None:
    """Parse an ISO-8601 timestamp string into an aware UTC datetime."""
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        return None
    normalized = raw_ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _build_staleness_notice(
    state_path: Path, pending_count: int, stale_hours: int = STALE_HOURS
) -> str | None:
    """Return a 1-line staleness notice when pending items await overdue consolidation."""
    if pending_count <= 0:
        return None

    state = read_state(state_path)
    last_dt = _parse_iso_utc(state.get("last_consolidation_at"))
    if last_dt is None:
        return (
            f"Notice: {pending_count} pending staging item(s) and no recorded "
            f"consolidation yet; consider running memory-consolidation."
        )

    age_hours = (datetime.now(timezone.utc) - last_dt).total_seconds() / 3600.0
    if age_hours > stale_hours:
        return (
            f"Notice: {pending_count} pending staging item(s); last consolidation was "
            f"{int(age_hours)}h ago (>{stale_hours}h). Consider running memory-consolidation."
        )
    return None


def _truncate_block(text: str, max_chars: int) -> str:
    """Truncate text cleanly to max_chars, appending '\\n...[truncated]' when trimmed."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 0:
        return ""
    if max_chars <= len(_TRUNCATION_SUFFIX):
        return _TRUNCATION_SUFFIX[:max_chars]

    cutoff = max_chars - len(_TRUNCATION_SUFFIX)
    candidate = text[:cutoff]
    last_nl = candidate.rfind("\n")
    if last_nl >= cutoff // 2:
        candidate = candidate[:last_nl]
    return candidate.rstrip() + _TRUNCATION_SUFFIX


def _allocate_budgets(core_len: int, index_len: int, available: int) -> tuple[int, int]:
    """Allocate available character budget between Core Profile and Vault Index."""
    if available <= 0:
        return 0, 0
    if core_len + index_len <= available:
        return core_len, index_len
    if core_len == 0:
        return 0, min(index_len, available)
    if index_len == 0:
        return min(core_len, available), 0

    core_budget = min(core_len, max(int(available * 0.55), available - index_len))
    index_budget = min(index_len, available - core_budget)
    return core_budget, index_budget


def _render_context(
    alerts: list[str],
    core_profile: str,
    vault_index: str,
    staging_bullets: list[str],
    total_staging: int,
) -> str:
    """Render the <OBSIDIAN_MEMORY_CONTEXT> block from pre-sized sections."""
    sections: list[str] = [
        "<OBSIDIAN_MEMORY_CONTEXT>",
        "Obsidian vault memory snapshot (use memory_search/memory_read for full details).",
    ]
    if alerts:
        sections.append("\n".join(alerts))
    if core_profile:
        sections.append(f"## Core Profile\n{core_profile}")
    if vault_index:
        sections.append(f"## Vault Index\n{vault_index}")
    if staging_bullets:
        heading = f"## Pending Staging (latest {len(staging_bullets)} of {total_staging})"
        sections.append(f"{heading}\n" + "\n".join(staging_bullets))
    if not (alerts or core_profile or vault_index or staging_bullets):
        sections.append("Vault is mounted; no memory notes or pending items found yet.")
    sections.append("</OBSIDIAN_MEMORY_CONTEXT>")
    return "\n\n".join(sections)


def build_session_context(
    vault_root: Path,
    state_path: Path,
    *,
    max_session_chars: int = MAX_SESSION_CHARS,
    stale_hours: int = STALE_HOURS,
) -> str:
    """Build the <OBSIDIAN_MEMORY_CONTEXT> payload capped at max_session_chars."""
    core_profile = _read_note_body(vault_root, "Memory/Core Profile.md")
    vault_index = _read_note_body(vault_root, "Memory/Vault Index.md")
    staging_bullets, total_staging = _read_pending_staging_bullets(vault_root, limit=8)
    review_count = _count_unchecked_review_items(vault_root)
    staleness_notice = _build_staleness_notice(
        state_path, total_staging, stale_hours=stale_hours
    )

    alerts: list[str] = []
    if review_count > 0:
        alerts.append(
            f"Review Queue: {review_count} unchecked item(s) in Memory/Review Queue.md."
        )
    if staleness_notice:
        alerts.append(staleness_notice)

    rendered = _render_context(
        alerts=alerts,
        core_profile=core_profile,
        vault_index=vault_index,
        staging_bullets=staging_bullets,
        total_staging=total_staging,
    )
    if len(rendered) <= max_session_chars:
        return rendered

    # Reserve space for alerts + staging first so alerts are never dropped.
    core_placeholder = "X" if core_profile else ""
    index_placeholder = "X" if vault_index else ""
    overhead = len(
        _render_context(
            alerts=alerts,
            core_profile=core_placeholder,
            vault_index=index_placeholder,
            staging_bullets=staging_bullets,
            total_staging=total_staging,
        )
    ) - len(core_placeholder) - len(index_placeholder)

    available = max_session_chars - overhead
    if available < 0 and staging_bullets:
        # Trim staging bullets only if they alone exceed max_session_chars alongside alerts.
        while staging_bullets and available < 0:
            staging_bullets = staging_bullets[1:]
            overhead = len(
                _render_context(
                    alerts=alerts,
                    core_profile=core_placeholder,
                    vault_index=index_placeholder,
                    staging_bullets=staging_bullets,
                    total_staging=total_staging,
                )
            ) - len(core_placeholder) - len(index_placeholder)
            available = max_session_chars - overhead

    core_budget, index_budget = _allocate_budgets(
        len(core_profile), len(vault_index), max(0, available)
    )
    trimmed_core = _truncate_block(core_profile, core_budget) if core_profile else ""
    trimmed_index = _truncate_block(vault_index, index_budget) if vault_index else ""

    rendered = _render_context(
        alerts=alerts,
        core_profile=trimmed_core,
        vault_index=trimmed_index,
        staging_bullets=staging_bullets,
        total_staging=total_staging,
    )
    if len(rendered) <= max_session_chars:
        return rendered

    # Final safety guard in case dropping a section changed separator overhead.
    closing = "\n\n</OBSIDIAN_MEMORY_CONTEXT>"
    body_limit = max_session_chars - len(closing)
    body_only = rendered[: -len(closing)] if rendered.endswith(closing) else rendered
    return _truncate_block(body_only, max(0, body_limit)) + closing


def main() -> int:
    """SessionStart hook entrypoint."""
    _read_stdin_safely()
    settings = load_settings(plugin_root=_PLUGIN_ROOT)

    if settings.vault_root is None:
        print("{}")
        return 0

    try:
        vault_available = (
            settings.vault_root.exists() and settings.vault_root.is_dir()
        )
    except OSError:
        vault_available = False

    if not vault_available:
        print("{}")
        return 0

    context_str = build_session_context(
        settings.vault_root,
        settings.state_path,
        max_session_chars=settings.max_session_chars,
        stale_hours=settings.stale_hours,
    )
    output = {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": context_str,
                }
            }
        ]
    }
    print(json.dumps(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
