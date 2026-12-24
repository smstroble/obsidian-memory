"""Vault path guard, markdown discovery, frontmatter helpers, and atomic writes."""

from __future__ import annotations

import os
import re
import stat
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

EXCLUDED_SEGMENTS = frozenset({"restricted", ".obsidian", ".git", ".trash"})

_FRONTMATTER_RE = re.compile(
    r"\A---[ \t]*\r?\n(?:(.*?)\r?\n)?---[ \t]*(?:\r?\n|\Z)",
    re.DOTALL,
)


class VaultAccessError(Exception):
    """Raised when a path escapes the vault root or enters an excluded location."""


def _has_control_chars(value: str) -> bool:
    """Return True if value contains NUL or ASCII control characters."""
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _is_excluded_segment(segment: str) -> bool:
    """Return True if a single path segment is excluded by policy."""
    normalized = segment.rstrip(" .")
    if not normalized:
        return True
    return (
        segment.startswith(".")
        or normalized.startswith(".")
        or normalized.lower() in EXCLUDED_SEGMENTS
    )


def _has_excluded_part(parts: tuple[str, ...]) -> bool:
    """Return True if any path segment in parts is excluded."""
    return any(_is_excluded_segment(part) for part in parts)


def _assert_inside_allowed_vault(resolved_root: Path, resolved_target: Path) -> None:
    """Ensure resolved_target stays inside resolved_root and has no excluded segments."""
    try:
        rel_resolved = resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise VaultAccessError(
            f"Resolved path escapes vault root: {resolved_target}"
        ) from exc

    if not rel_resolved.parts:
        raise VaultAccessError("Path resolves to the vault root itself.")
    if _has_excluded_part(rel_resolved.parts):
        raise VaultAccessError(
            f"Path enters an excluded vault segment: {rel_resolved.as_posix()}"
        )


def resolve_vault_path(
    vault_root: Path,
    rel_path: str,
    *,
    require_markdown: bool = False,
) -> Path:
    """Resolve a vault-relative path, rejecting traversal, control chars, and excluded segments."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise VaultAccessError("Relative path must be a non-empty string.")
    if _has_control_chars(rel_path):
        raise VaultAccessError("Relative path must not contain control characters.")

    raw_path = Path(rel_path)
    if raw_path.is_absolute() or raw_path.drive:
        raise VaultAccessError(f"Absolute paths are not permitted: {rel_path!r}")
    if not raw_path.parts or raw_path.parts == (".",):
        raise VaultAccessError(f"Path must target an entry inside the vault: {rel_path!r}")
    if ".." in raw_path.parts:
        raise VaultAccessError(f"Path traversal ('..') is not permitted: {rel_path!r}")
    if _has_excluded_part(raw_path.parts):
        raise VaultAccessError(f"Path enters an excluded vault segment: {rel_path!r}")

    resolved_root = vault_root.resolve()
    try:
        resolved_target = (resolved_root / raw_path).resolve()
    except (OSError, ValueError) as exc:
        raise VaultAccessError(f"Invalid vault path {rel_path!r}: {exc}") from exc

    _assert_inside_allowed_vault(resolved_root, resolved_target)
    if require_markdown and resolved_target.suffix.lower() != ".md":
        raise VaultAccessError(
            f"Only Markdown (.md) notes are permitted: {rel_path!r}"
        )
    return resolved_target


def iter_allowed_markdown_files(vault_root: Path) -> list[Path]:
    """Return sorted resolved Paths to allowed markdown files under vault_root."""
    resolved_root = vault_root.resolve()
    if not resolved_root.is_dir():
        return []

    results: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        current_dir = Path(dirpath)
        # Prune excluded or symlinked directories in-place before descending.
        allowed_dirs: list[str] = []
        for dirname in sorted(dirnames):
            if _is_excluded_segment(dirname):
                continue
            subdir = current_dir / dirname
            if subdir.is_symlink():
                continue
            allowed_dirs.append(dirname)
        dirnames[:] = allowed_dirs

        for filename in sorted(filenames):
            if _is_excluded_segment(filename):
                continue
            candidate = current_dir / filename
            if candidate.suffix.lower() != ".md":
                continue
            resolved_file = candidate.resolve()
            try:
                _assert_inside_allowed_vault(resolved_root, resolved_file)
            except VaultAccessError:
                continue
            if resolved_file.is_file():
                results.append(resolved_file)

    return sorted(results)


def parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    """Parse leading YAML frontmatter, falling back to ({}, raw) on invalid input."""
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        return {}, raw

    yaml_block = match.group(1) or ""
    body = raw[match.end() :]
    try:
        loaded = yaml.safe_load(yaml_block)
    except yaml.YAMLError:
        return {}, raw

    if loaded is None:
        return {}, body
    if not isinstance(loaded, dict):
        return {}, raw
    return loaded, body


def render_frontmatter(meta: dict[str, Any], body: str) -> str:
    """Render metadata and markdown body into a frontmatter-prefixed document."""
    if not meta:
        return body
    dumped = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).rstrip("\n")
    return f"---\n{dumped}\n---\n{body}"


def atomic_write_text(
    path: Path,
    content: str,
    retries: int = 5,
    *,
    preserve_mode: bool = True,
) -> None:
    """Write UTF-8 text atomically via a temporary file with lock-retry backoff."""
    if retries < 1:
        raise ValueError("retries must be at least 1")

    existing_mode: int | None = None
    if preserve_mode and path.exists():
        try:
            existing_mode = stat.S_IMODE(path.stat().st_mode)
        except OSError:
            existing_mode = None

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())

        if existing_mode is not None:
            try:
                os.chmod(tmp_path, existing_mode)
            except OSError:
                pass

        for attempt in range(retries):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError:
                if attempt == retries - 1:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
