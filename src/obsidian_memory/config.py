"""Configuration settings and cross-platform path resolution for obsidian-memory."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
MAX_SESSION_CHARS = 3600
STALE_HOURS = 48
CONFIG_FILENAME = "config.json"


def default_data_dir() -> Path:
    """Return the default cross-platform data directory outside the Obsidian vault."""
    return Path.home() / ".gemini" / "antigravity" / "obsidian-memory"


DEFAULT_DATA_DIR = default_data_dir()


@dataclass(frozen=True, slots=True)
class Settings:
    """Resolved filesystem paths and runtime tuning for the obsidian-memory plugin."""

    vault_root: Path | None
    data_dir: Path
    db_path: Path
    state_path: Path
    model_cache_dir: Path
    embedding_model: str = EMBEDDING_MODEL
    max_session_chars: int = MAX_SESSION_CHARS
    stale_hours: int = STALE_HOURS


def _read_config_file(path: Path) -> dict[str, Any]:
    """Read a JSON config file, returning {} if missing, unreadable, or malformed."""
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _non_empty_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _positive_int(value: Any, default: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return default


def load_settings(*, plugin_root: Path | None = None) -> Settings:
    """Load plugin settings from environment variables, config.json, or defaults.

    Resolution order:
    - explicit config file: OBSIDIAN_MEMORY_CONFIG
    - data_dir: OBSIDIAN_MEMORY_DATA_DIR -> PLUGIN_DATA -> config file ("data_dir") -> default_data_dir()
    - vault_root: OBSIDIAN_VAULT_PATH -> config file ("vault_path") -> None
    """
    explicit_cfg_env = _non_empty_str(os.environ.get("OBSIDIAN_MEMORY_CONFIG"))
    data_env = _non_empty_str(os.environ.get("OBSIDIAN_MEMORY_DATA_DIR"))
    plugin_data_env = _non_empty_str(os.environ.get("PLUGIN_DATA"))

    resolved_plugin_root = plugin_root
    if resolved_plugin_root is None:
        plugin_root_env = _non_empty_str(os.environ.get("PLUGIN_ROOT"))
        if plugin_root_env:
            resolved_plugin_root = Path(plugin_root_env).expanduser()

    local_cfg: dict[str, Any] = {}
    if (
        not explicit_cfg_env
        and not data_env
        and not plugin_data_env
        and resolved_plugin_root is not None
    ):
        local_cfg = _read_config_file(resolved_plugin_root / "config.local.json")

    local_data_dir = _non_empty_str(local_cfg.get("data_dir"))
    if data_env:
        data_dir = Path(data_env).expanduser()
    elif plugin_data_env:
        data_dir = Path(plugin_data_env).expanduser()
    elif local_data_dir:
        data_dir = Path(local_data_dir).expanduser()
    else:
        data_dir = default_data_dir()

    if explicit_cfg_env:
        file_cfg = _read_config_file(Path(explicit_cfg_env).expanduser())
    else:
        data_cfg = _read_config_file(data_dir / CONFIG_FILENAME)
        file_cfg = {**local_cfg, **data_cfg} if local_cfg else data_cfg

    if not data_env and not plugin_data_env:
        cfg_data_dir = _non_empty_str(file_cfg.get("data_dir"))
        if cfg_data_dir:
            redirected = Path(cfg_data_dir).expanduser()
            if redirected != data_dir:
                data_dir = redirected
                if not explicit_cfg_env:
                    extra_cfg = _read_config_file(data_dir / CONFIG_FILENAME)
                    file_cfg = {**file_cfg, **extra_cfg}

    vault_env = _non_empty_str(os.environ.get("OBSIDIAN_VAULT_PATH"))
    cfg_vault = _non_empty_str(file_cfg.get("vault_path"))
    raw_vault = vault_env or cfg_vault
    vault_root = Path(raw_vault).expanduser() if raw_vault else None

    embedding_model = _non_empty_str(file_cfg.get("embedding_model")) or EMBEDDING_MODEL
    max_session_chars = _positive_int(file_cfg.get("max_session_chars"), MAX_SESSION_CHARS)
    stale_hours = _positive_int(file_cfg.get("stale_hours"), STALE_HOURS)

    return Settings(
        vault_root=vault_root,
        data_dir=data_dir,
        db_path=data_dir / "index.db",
        state_path=data_dir / "state.json",
        model_cache_dir=data_dir / "models",
        embedding_model=embedding_model,
        max_session_chars=max_session_chars,
        stale_hours=stale_hours,
    )
