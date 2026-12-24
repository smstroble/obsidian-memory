#!/usr/bin/env python3
"""Cross-platform setup script for the obsidian-memory Antigravity plugin.

Uses only the Python standard library so it can run before creating `.venv`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import zoneinfo
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = Path.home() / ".gemini" / "antigravity" / "obsidian-memory"
DEFAULT_CONFIG_DIR = Path.home() / ".gemini" / "config"
_IANA_TZ_FALLBACK_RE = re.compile(
    r"^(?:UTC|Etc/[A-Za-z0-9_+-]+|[A-Za-z_]+(?:/[A-Za-z0-9_+-]+){1,2})$"
)


def validate_timezone(timezone_name: str) -> str:
    """Validate an IANA timezone name for CRON_TZ usage."""
    if not isinstance(timezone_name, str) or not timezone_name.strip():
        raise ValueError("Timezone must be a non-empty IANA timezone name (e.g. 'UTC' or 'America/Denver').")
    cleaned = timezone_name.strip()
    if any(ch.isspace() for ch in cleaned) or any(ord(ch) < 32 for ch in cleaned):
        raise ValueError(f"Invalid timezone {timezone_name!r}: must not contain whitespace or control characters.")

    available = zoneinfo.available_timezones()
    if available:
        try:
            zoneinfo.ZoneInfo(cleaned)
        except (zoneinfo.ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(
                f"Unknown IANA timezone {cleaned!r}; example valid values: 'UTC', 'America/Denver'."
            ) from exc
    elif not _IANA_TZ_FALLBACK_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid IANA timezone format {cleaned!r}; example valid values: 'UTC', 'America/Denver'."
        )
    return cleaned


def venv_python_path(plugin_root: Path, *, is_windows: bool | None = None) -> Path:
    """Return the OS-native Python interpreter path inside plugin_root/.venv."""
    win = (os.name == "nt") if is_windows is None else is_windows
    if win:
        return plugin_root / ".venv" / "Scripts" / "python.exe"
    return plugin_root / ".venv" / "bin" / "python"


def build_mcp_config(
    plugin_root: Path,
    vault_path: Path,
    data_dir: Path,
    *,
    is_windows: bool | None = None,
) -> dict:
    """Build an OS-native Antigravity mcp_config.json payload."""
    py_exe = venv_python_path(plugin_root, is_windows=is_windows)
    return {
        "mcpServers": {
            "obsidian-memory": {
                "command": py_exe.as_posix(),
                "args": ["-m", "obsidian_memory.mcp_server"],
                "env": {
                    "PYTHONPATH": (plugin_root / "src").as_posix(),
                    "OBSIDIAN_VAULT_PATH": str(vault_path),
                    "OBSIDIAN_MEMORY_DATA_DIR": str(data_dir),
                },
            }
        }
    }


def build_hooks_config(
    plugin_root: Path,
    *,
    is_windows: bool | None = None,
) -> dict:
    """Build an OS-native Antigravity hooks.json payload with safe shell quoting."""
    win = (os.name == "nt") if is_windows is None else is_windows
    if win:
        # Antigravity executes hooks with CWD set to the plugin root; a relative
        # Windows path avoids cmd.exe quoting and %VAR% expansion issues.
        command = r".\.venv\Scripts\python.exe .\hooks\session_start.py"
    else:
        py_exe = venv_python_path(plugin_root, is_windows=False)
        command = f"{shlex.quote(py_exe.as_posix())} ./hooks/session_start.py"
    return {
        "obsidian-memory-session-start": {
            "SessionStart": [
                {
                    "type": "command",
                    "command": command,
                    "timeout": 10,
                }
            ]
        }
    }


def build_automation_sidecar(
    plugin_root: Path,
    *,
    timezone_name: str = "UTC",
    hour: int = 2,
) -> dict:
    """Build a scheduled automation sidecar.json for nightly memory consolidation."""
    validated_tz = validate_timezone(timezone_name)
    skill_path = (
        plugin_root / "skills" / "memory-consolidation" / "SKILL.md"
    ).as_posix()
    return {
        "builtin": "schedule",
        "args": [
            f"CRON_TZ={validated_tz} 0 {hour} * * *",
            "agentapi",
            "new-conversation",
            "--",
            (
                f"Follow the memory-consolidation skill ({skill_path}) to process "
                "all pending staged learnings in Obsidian, update canonical notes "
                "safely, queue any proposed Memory/Core Profile.md updates, suspicious "
                "entries, or ambiguous contradictions to Memory/Review Queue.md for "
                "human review, archive processed entries, and run memory_reindex with "
                "record_consolidation=True."
            ),
        ],
        "restart_policy": "always",
        "display_name": "Nightly Memory Consolidation",
        "description": (
            f"Every night at {hour:02d}:00 ({validated_tz}), reconciles staged "
            "agent learnings into canonical Obsidian notes and refreshes the "
            "hybrid RAG index."
        ),
        "agent_permissions": {
            "access_grants": [
                f"read_file({skill_path})",
                "mcp(obsidian-memory_obsidian-memory/memory_list_staging)",
                "mcp(obsidian-memory_obsidian-memory/memory_read)",
                "mcp(obsidian-memory_obsidian-memory/memory_search)",
                "mcp(obsidian-memory_obsidian-memory/memory_write_canonical)",
                "mcp(obsidian-memory_obsidian-memory/memory_archive_staging)",
                "mcp(obsidian-memory_obsidian-memory/memory_reindex)",
            ]
        },
    }


def read_json(path: Path) -> dict:
    """Read a JSON object from path, returning {} if missing, unreadable, or non-dict."""
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def write_json(path: Path, payload: dict) -> None:
    """Atomically write a JSON object to path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, indent=2) + "\n"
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
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def merge_json_config(path: Path, updates: dict) -> dict:
    """Merge updates into an existing JSON config file, preserving unrelated keys."""
    merged = read_json(path)
    merged.update(updates)
    write_json(path, merged)
    return merged


def sync_local_data_dir_pointer(
    plugin_root: Path,
    data_dir: Path,
    *,
    default_data_dir: Path | None = None,
) -> Path | None:
    """Keep plugin_root/config.local.json pointing at a custom data_dir for SessionStart."""
    default_dir = (default_data_dir or DEFAULT_DATA_DIR).resolve()
    resolved_data = data_dir.resolve()
    local_cfg_path = plugin_root / "config.local.json"

    if resolved_data != default_dir:
        merge_json_config(local_cfg_path, {"data_dir": str(resolved_data)})
        return local_cfg_path

    if local_cfg_path.is_file():
        existing = read_json(local_cfg_path)
        if "data_dir" in existing:
            existing.pop("data_dir", None)
            if existing:
                write_json(local_cfg_path, existing)
            else:
                local_cfg_path.unlink()
    return None


def init_vault_templates(vault_root: Path, templates_dir: Path) -> list[Path]:
    """Copy starter Memory/ templates into vault_root without overwriting existing files."""
    created: list[Path] = []
    if not templates_dir.is_dir():
        return created
    for src in sorted(templates_dir.rglob("*.md")):
        rel = src.relative_to(templates_dir)
        dst = vault_root / rel
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        created.append(dst)
    return created


def _ensure_venv(plugin_root: Path, *, install_dev: bool = False) -> Path:
    py_exe = venv_python_path(plugin_root)
    if not py_exe.exists():
        print(f"Creating virtual environment at {plugin_root / '.venv'} ...")
        subprocess.run(
            [sys.executable, "-m", "venv", str(plugin_root / ".venv")],
            check=True,
        )
    target = ".[dev]" if install_dev else "."
    print(f"Installing obsidian-memory ({target}) into .venv ...")
    subprocess.run(
        [str(py_exe), "-m", "pip", "install", "--upgrade", "pip"],
        check=True,
    )
    subprocess.run(
        [str(py_exe), "-m", "pip", "install", "-e", target],
        cwd=str(plugin_root),
        check=True,
    )
    return py_exe


def _warm_index(py_exe: Path, plugin_root: Path, vault_path: Path, data_dir: Path) -> None:
    print("Running initial vault index & embedding model download ...")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(plugin_root / "src")
    env["OBSIDIAN_VAULT_PATH"] = str(vault_path)
    env["OBSIDIAN_MEMORY_DATA_DIR"] = str(data_dir)
    code = (
        "from obsidian_memory.config import load_settings; "
        "from obsidian_memory.indexer import VaultIndexer; "
        "stats = VaultIndexer(load_settings()).sync(full=False, update_vault_index=True); "
        "print(f'Indexed {stats.indexed_files} file(s), skipped {stats.skipped_files}, "
        "total chunks: {stats.total_chunks}, redaction alerts: {stats.redaction_alerts}')"
    )
    subprocess.run([str(py_exe), "-c", code], env=env, check=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Configure the obsidian-memory Antigravity plugin on Windows, macOS, or Linux."
    )
    parser.add_argument(
        "--vault",
        type=str,
        default=None,
        help="Path to your Obsidian vault directory (e.g. ~/Documents/ObsidianVault).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help=f"Directory for local SQLite index and ONNX model cache (default: {DEFAULT_DATA_DIR}).",
    )
    parser.add_argument(
        "--init-vault",
        action="store_true",
        help="Scaffold starter Memory/Core Profile.md and Memory/Review Queue.md if missing.",
    )
    parser.add_argument(
        "--install-automation",
        action="store_true",
        help="Write a disabled Nightly Memory Consolidation sidecar under ~/.gemini/config/sidecars/.",
    )
    parser.add_argument(
        "--timezone",
        type=str,
        default="UTC",
        help="IANA timezone for --install-automation (e.g. America/Denver, America/New_York). Default: UTC.",
    )
    parser.add_argument(
        "--hour",
        type=int,
        default=2,
        choices=range(24),
        metavar="0-23",
        help="Local hour (0-23) for nightly consolidation. Default: 2.",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Also install development dependencies (pytest).",
    )
    parser.add_argument(
        "--skip-venv",
        action="store_true",
        help="Skip creating .venv and installing Python dependencies.",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Skip the initial vault reindex and ONNX model warm-up.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if sys.version_info < (3, 11):  # noqa: UP036 — runtime guard for older system Python
        print("Error: obsidian-memory requires Python 3.11 or newer.", file=sys.stderr)
        return 1

    args = parse_args(argv)
    if args.install_automation:
        try:
            args.timezone = validate_timezone(args.timezone)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    plugin_root = REPO_ROOT.resolve()
    data_dir = (
        Path(args.data_dir).expanduser().resolve()
        if args.data_dir
        else DEFAULT_DATA_DIR.resolve()
    )

    raw_vault = args.vault or os.environ.get("OBSIDIAN_VAULT_PATH")
    if not raw_vault:
        existing_cfg = data_dir / "config.json"
        if existing_cfg.is_file():
            try:
                raw_vault = json.loads(existing_cfg.read_text(encoding="utf-8")).get("vault_path")
            except (OSError, json.JSONDecodeError):
                raw_vault = None

    if not raw_vault and sys.stdin.isatty():
        raw_vault = input("Enter the full path to your Obsidian vault: ").strip()

    if not raw_vault:
        print(
            "Error: --vault <path> is required (or set OBSIDIAN_VAULT_PATH).",
            file=sys.stderr,
        )
        return 1

    vault_path = Path(raw_vault).expanduser().resolve()
    if not vault_path.is_dir():
        print(f"Error: Vault directory does not exist: {vault_path}", file=sys.stderr)
        return 1

    py_exe = venv_python_path(plugin_root)
    if not args.skip_venv:
        py_exe = _ensure_venv(plugin_root, install_dev=args.dev)

    config_path = data_dir / "config.json"
    merge_json_config(config_path, {"vault_path": str(vault_path)})
    print(f"Wrote {config_path}")

    local_pointer = sync_local_data_dir_pointer(plugin_root, data_dir)
    if local_pointer is not None:
        print(f"Wrote {local_pointer} (SessionStart hook pointer for custom --data-dir)")

    mcp_path = plugin_root / "mcp_config.json"
    write_json(mcp_path, build_mcp_config(plugin_root, vault_path, data_dir))
    print(f"Wrote {mcp_path}")

    hooks_path = plugin_root / "hooks.json"
    write_json(hooks_path, build_hooks_config(plugin_root))
    print(f"Wrote {hooks_path}")

    if args.init_vault:
        created = init_vault_templates(vault_path, plugin_root / "templates" / "vault")
        if created:
            for item in created:
                print(f"Created vault template: {item}")
        else:
            print("Vault templates already present; no existing notes were overwritten.")

    if args.install_automation:
        sidecar_path = (
            DEFAULT_CONFIG_DIR
            / "sidecars"
            / "nightly-memory-consolidation"
            / "sidecar.json"
        )
        write_json(
            sidecar_path,
            build_automation_sidecar(
                plugin_root, timezone_name=args.timezone, hour=args.hour
            ),
        )
        print(f"Wrote disabled scheduled automation: {sidecar_path}")
        print("Enable 'Nightly Memory Consolidation' in Antigravity's Automations dashboard when ready.")

    if not args.skip_index and py_exe.exists():
        _warm_index(py_exe, plugin_root, vault_path, data_dir)

    expected_plugin_dir = (DEFAULT_CONFIG_DIR / "plugins" / "obsidian-memory").resolve()
    print("\nSetup complete!")
    if plugin_root != expected_plugin_dir:
        print(
            f"Note: This checkout is at {plugin_root}.\n"
            f"For automatic discovery by Antigravity, clone into {expected_plugin_dir} "
            f"or register {plugin_root.parent} in ~/.gemini/config/plugins.json."
        )
    else:
        print("Antigravity will automatically discover the obsidian-memory plugin on your next session.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
