"""Tests for scripts/setup.py cross-platform config generation and vault templating."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SETUP_PATH = REPO_ROOT / "scripts" / "setup.py"


def _load_setup_module():
    spec = importlib.util.spec_from_file_location("obsidian_memory_setup", SETUP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_configs_for_unix_and_windows(tmp_path: Path) -> None:
    setup = _load_setup_module()
    plugin_root = tmp_path / "obsidian-memory"
    vault_path = tmp_path / "MyVault"
    data_dir = tmp_path / "data"

    unix_mcp = setup.build_mcp_config(plugin_root, vault_path, data_dir, is_windows=False)
    unix_server = unix_mcp["mcpServers"]["obsidian-memory"]
    assert unix_server["command"].endswith("/.venv/bin/python")
    assert unix_server["args"] == ["-m", "obsidian_memory.mcp_server"]
    assert unix_server["env"]["OBSIDIAN_VAULT_PATH"] == str(vault_path)
    assert unix_server["env"]["OBSIDIAN_MEMORY_DATA_DIR"] == str(data_dir)

    win_mcp = setup.build_mcp_config(plugin_root, vault_path, data_dir, is_windows=True)
    assert win_mcp["mcpServers"]["obsidian-memory"]["command"].endswith(
        "/.venv/Scripts/python.exe"
    )

    unix_hooks = setup.build_hooks_config(plugin_root, is_windows=False)
    cmd = unix_hooks["obsidian-memory-session-start"]["SessionStart"][0]["command"]
    assert "/.venv/bin/python" in cmd
    assert "./hooks/session_start.py" in cmd


def test_build_automation_sidecar_uses_skill_path_and_timezone(tmp_path: Path) -> None:
    setup = _load_setup_module()
    plugin_root = tmp_path / "obsidian-memory"

    sidecar = setup.build_automation_sidecar(
        plugin_root, timezone_name="America/New_York", hour=3
    )
    assert sidecar["builtin"] == "schedule"
    assert sidecar["args"][0] == "CRON_TZ=America/New_York 0 3 * * *"
    assert sidecar["restart_policy"] == "always"
    expected_skill = (
        plugin_root / "skills" / "memory-consolidation" / "SKILL.md"
    ).as_posix()
    assert f"read_file({expected_skill})" in sidecar["agent_permissions"]["access_grants"]


def test_init_vault_templates_does_not_overwrite_existing(tmp_path: Path) -> None:
    setup = _load_setup_module()
    templates_dir = tmp_path / "templates"
    (templates_dir / "Memory").mkdir(parents=True)
    (templates_dir / "Memory" / "Core Profile.md").write_text("# Template Profile\n", encoding="utf-8")
    (templates_dir / "Memory" / "Review Queue.md").write_text("# Template Queue\n", encoding="utf-8")

    vault_root = tmp_path / "vault"
    (vault_root / "Memory").mkdir(parents=True)
    (vault_root / "Memory" / "Core Profile.md").write_text("# My Custom Profile\n", encoding="utf-8")

    created = setup.init_vault_templates(vault_root, templates_dir)
    assert [p.name for p in created] == ["Review Queue.md"]
    assert (vault_root / "Memory" / "Core Profile.md").read_text(encoding="utf-8") == "# My Custom Profile\n"
    assert (vault_root / "Memory" / "Review Queue.md").read_text(encoding="utf-8") == "# Template Queue\n"


def test_setup_main_writes_configs_without_venv(tmp_path: Path, monkeypatch) -> None:
    setup = _load_setup_module()
    fake_repo = tmp_path / "repo"
    (fake_repo / "templates" / "vault" / "Memory").mkdir(parents=True)
    (fake_repo / "templates" / "vault" / "Memory" / "Core Profile.md").write_text(
        "# Core Profile\n", encoding="utf-8"
    )
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir()
    data_dir = tmp_path / "data"

    monkeypatch.setattr(setup, "REPO_ROOT", fake_repo)

    rc = setup.main(
        [
            "--vault",
            str(vault_dir),
            "--data-dir",
            str(data_dir),
            "--init-vault",
            "--skip-venv",
            "--skip-index",
        ]
    )
    assert rc == 0

    cfg = json.loads((data_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["vault_path"] == str(vault_dir.resolve())
    assert (fake_repo / "mcp_config.json").is_file()
    assert (fake_repo / "hooks.json").is_file()
    assert (vault_dir / "Memory" / "Core Profile.md").is_file()


def test_setup_preserves_custom_config_keys_and_syncs_local_pointer(
    tmp_path: Path, monkeypatch
) -> None:
    setup = _load_setup_module()
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir()
    default_data = tmp_path / "default_data"
    custom_data = tmp_path / "custom_data"
    custom_data.mkdir()

    # Pre-populate custom tuning keys in config.json
    (custom_data / "config.json").write_text(
        json.dumps(
            {
                "vault_path": "/stale/vault",
                "embedding_model": "custom/model-v1",
                "max_session_chars": 4800,
                "stale_hours": 12,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(setup, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(setup, "DEFAULT_DATA_DIR", default_data)

    # 1. Custom --data-dir merges config.json and writes config.local.json pointer
    rc = setup.main(
        [
            "--vault",
            str(vault_dir),
            "--data-dir",
            str(custom_data),
            "--skip-venv",
            "--skip-index",
        ]
    )
    assert rc == 0

    cfg = json.loads((custom_data / "config.json").read_text(encoding="utf-8"))
    assert cfg == {
        "vault_path": str(vault_dir.resolve()),
        "embedding_model": "custom/model-v1",
        "max_session_chars": 4800,
        "stale_hours": 12,
    }

    local_pointer = fake_repo / "config.local.json"
    assert local_pointer.is_file()
    assert json.loads(local_pointer.read_text(encoding="utf-8")) == {
        "data_dir": str(custom_data.resolve())
    }

    # 2. Switching back to default data dir clears stale config.local.json pointer
    rc2 = setup.main(
        [
            "--vault",
            str(vault_dir),
            "--skip-venv",
            "--skip-index",
        ]
    )
    assert rc2 == 0
    assert not local_pointer.exists()
    default_cfg = json.loads((default_data / "config.json").read_text(encoding="utf-8"))
    assert default_cfg["vault_path"] == str(vault_dir.resolve())


def test_hooks_config_quotes_shell_metacharacters_and_uses_safe_windows_command(
    tmp_path: Path,
) -> None:
    import shlex

    setup = _load_setup_module()
    tricky_root = tmp_path / "my $tricky `dir` name" / "obsidian-memory"

    unix_hooks = setup.build_hooks_config(tricky_root, is_windows=False)
    unix_cmd = unix_hooks["obsidian-memory-session-start"]["SessionStart"][0]["command"]
    tokens = shlex.split(unix_cmd)
    assert tokens == [(tricky_root / ".venv" / "bin" / "python").as_posix(), "./hooks/session_start.py"]

    win_hooks = setup.build_hooks_config(tricky_root, is_windows=True)
    win_cmd = win_hooks["obsidian-memory-session-start"]["SessionStart"][0]["command"]
    assert win_cmd == r".\.venv\Scripts\python.exe .\hooks\session_start.py"


def test_setup_validates_iana_timezone(tmp_path: Path, monkeypatch) -> None:
    import pytest

    setup = _load_setup_module()
    with pytest.raises(ValueError):
        setup.validate_timezone("Not/A_Real_Zone")
    with pytest.raises(ValueError):
        setup.validate_timezone("UTC 0 * * *")

    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir()
    monkeypatch.setattr(setup, "REPO_ROOT", fake_repo)

    rc = setup.main(
        [
            "--vault",
            str(vault_dir),
            "--skip-venv",
            "--skip-index",
            "--install-automation",
            "--timezone",
            "UTC; rm -rf /",
        ]
    )
    assert rc == 1

