"""Tests for config, vault path guard, frontmatter, atomic writes, and secret redactor."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from obsidian_memory import config, redactor, vault


def _can_create_symlink(tmp_path: Path) -> bool:
    """Return True if the current OS/user environment allows creating symlinks."""
    target = tmp_path / "_symlink_probe_target.txt"
    link = tmp_path / "_symlink_probe_link.txt"
    target.write_text("probe", encoding="utf-8")
    try:
        os.symlink(target, link)
        return True
    except OSError:
        return False
    finally:
        if link.exists() or link.is_symlink():
            link.unlink()
        if target.exists():
            target.unlink()


class TestConfig:
    def test_constants(self) -> None:
        assert config.EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
        assert config.MAX_SESSION_CHARS == 3600
        assert config.STALE_HOURS == 48

    def test_load_settings_defaults_without_config(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.delenv("OBSIDIAN_VAULT_PATH", raising=False)
        monkeypatch.delenv("OBSIDIAN_MEMORY_DATA_DIR", raising=False)
        monkeypatch.delenv("OBSIDIAN_MEMORY_CONFIG", raising=False)
        monkeypatch.delenv("PLUGIN_DATA", raising=False)
        monkeypatch.delenv("PLUGIN_ROOT", raising=False)
        fake_home = tmp_path / "home"
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

        settings = config.load_settings()

        assert isinstance(settings, config.Settings)
        assert settings.vault_root is None
        expected_data = fake_home / ".gemini" / "antigravity" / "obsidian-memory"
        assert settings.data_dir == expected_data
        assert settings.db_path == expected_data / "index.db"
        assert settings.state_path == expected_data / "state.json"
        assert settings.model_cache_dir == expected_data / "models"
        assert settings.embedding_model == config.EMBEDDING_MODEL
        assert settings.max_session_chars == config.MAX_SESSION_CHARS
        assert settings.stale_hours == config.STALE_HOURS

    def test_load_settings_from_config_file_and_plugin_data(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.delenv("OBSIDIAN_VAULT_PATH", raising=False)
        monkeypatch.delenv("OBSIDIAN_MEMORY_DATA_DIR", raising=False)
        monkeypatch.delenv("OBSIDIAN_MEMORY_CONFIG", raising=False)

        plugin_data = tmp_path / "plugin_data"
        plugin_data.mkdir()
        vault_dir = tmp_path / "MyVault"
        (plugin_data / "config.json").write_text(
            json.dumps(
                {
                    "vault_path": str(vault_dir),
                    "max_session_chars": 4000,
                    "stale_hours": 24,
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("PLUGIN_DATA", str(plugin_data))

        settings = config.load_settings()

        assert settings.vault_root == vault_dir
        assert settings.data_dir == plugin_data
        assert settings.max_session_chars == 4000
        assert settings.stale_hours == 24

    def test_load_settings_env_overrides_config_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        custom_vault = tmp_path / "vault_env"
        custom_data = tmp_path / "data_env"
        custom_data.mkdir()
        (custom_data / "config.json").write_text(
            json.dumps({"vault_path": str(tmp_path / "vault_file")}),
            encoding="utf-8",
        )
        monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(custom_vault))
        monkeypatch.setenv("OBSIDIAN_MEMORY_DATA_DIR", str(custom_data))

        settings = config.load_settings()

        assert settings.vault_root == custom_vault
        assert settings.data_dir == custom_data
        assert settings.db_path == custom_data / "index.db"
        assert settings.state_path == custom_data / "state.json"
        assert settings.model_cache_dir == custom_data / "models"

    def test_load_settings_follows_config_local_data_dir_pointer(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.delenv("OBSIDIAN_VAULT_PATH", raising=False)
        monkeypatch.delenv("OBSIDIAN_MEMORY_DATA_DIR", raising=False)
        monkeypatch.delenv("OBSIDIAN_MEMORY_CONFIG", raising=False)
        monkeypatch.delenv("PLUGIN_DATA", raising=False)
        monkeypatch.delenv("PLUGIN_ROOT", raising=False)

        fake_home = tmp_path / "home"
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

        # Populate a stale default config.json to prove config.local.json overrides it
        default_data = fake_home / ".gemini" / "antigravity" / "obsidian-memory"
        default_data.mkdir(parents=True)
        (default_data / "config.json").write_text(
            json.dumps({"vault_path": str(tmp_path / "old_vault")}),
            encoding="utf-8",
        )

        custom_data = tmp_path / "custom_data"
        custom_data.mkdir()
        custom_vault = tmp_path / "custom_vault"
        (custom_data / "config.json").write_text(
            json.dumps(
                {
                    "vault_path": str(custom_vault),
                    "max_session_chars": 4200,
                    "stale_hours": 12,
                }
            ),
            encoding="utf-8",
        )

        plugin_root = tmp_path / "plugin"
        plugin_root.mkdir()
        (plugin_root / "config.local.json").write_text(
            json.dumps({"data_dir": str(custom_data)}),
            encoding="utf-8",
        )

        settings = config.load_settings(plugin_root=plugin_root)
        assert settings.data_dir == custom_data
        assert settings.vault_root == custom_vault
        assert settings.state_path == custom_data / "state.json"
        assert settings.max_session_chars == 4200
        assert settings.stale_hours == 12

        # Explicit OBSIDIAN_MEMORY_DATA_DIR must stay isolated from config.local.json
        empty_data = tmp_path / "empty_data"
        empty_data.mkdir()
        monkeypatch.setenv("OBSIDIAN_MEMORY_DATA_DIR", str(empty_data))
        isolated = config.load_settings(plugin_root=plugin_root)
        assert isolated.data_dir == empty_data
        assert isolated.vault_root is None

    def test_load_settings_falls_back_when_plugin_data_dir_has_no_config(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.delenv("OBSIDIAN_VAULT_PATH", raising=False)
        monkeypatch.delenv("OBSIDIAN_MEMORY_DATA_DIR", raising=False)
        monkeypatch.delenv("OBSIDIAN_MEMORY_CONFIG", raising=False)
        monkeypatch.delenv("PLUGIN_ROOT", raising=False)

        fake_home = tmp_path / "home"
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

        # Setup wrote default config.json, while Antigravity injects an empty PLUGIN_DATA dir
        default_data = fake_home / ".gemini" / "antigravity" / "obsidian-memory"
        default_data.mkdir(parents=True)
        vault_dir = tmp_path / "ObsidianVault"
        (default_data / "config.json").write_text(
            json.dumps({"vault_path": str(vault_dir), "max_session_chars": 15}),
            encoding="utf-8",
        )

        empty_plugin_data = tmp_path / "empty_plugin_data"
        empty_plugin_data.mkdir()
        monkeypatch.setenv("PLUGIN_DATA", str(empty_plugin_data))

        settings = config.load_settings()
        assert settings.vault_root == vault_dir
        assert settings.data_dir == default_data
        assert settings.state_path == default_data / "state.json"
        # Tiny max_session_chars is clamped up to MIN_SESSION_CHARS
        assert settings.max_session_chars == config.MIN_SESSION_CHARS

        # Custom --data-dir via config.local.json also wins over empty PLUGIN_DATA
        custom_data = tmp_path / "custom_data"
        custom_data.mkdir()
        custom_vault = tmp_path / "CustomVault"
        (custom_data / "config.json").write_text(
            json.dumps({"vault_path": str(custom_vault)}),
            encoding="utf-8",
        )
        plugin_root = tmp_path / "plugin"
        plugin_root.mkdir()
        (plugin_root / "config.local.json").write_text(
            json.dumps({"data_dir": str(custom_data)}),
            encoding="utf-8",
        )
        settings_local = config.load_settings(plugin_root=plugin_root)
        assert settings_local.vault_root == custom_vault
        assert settings_local.data_dir == custom_data



class TestVaultPathGuard:
    def test_resolve_allowed_path(self, tmp_path: Path) -> None:
        vault_root = tmp_path / "vault"
        note = vault_root / "Engineering" / "Architecture.md"
        note.parent.mkdir(parents=True)
        note.write_text("# Architecture", encoding="utf-8")

        resolved = vault.resolve_vault_path(vault_root, "Engineering/Architecture.md")
        assert resolved == note.resolve()

    def test_resolve_allows_nonexistent_target_inside_vault(self, tmp_path: Path) -> None:
        vault_root = tmp_path / "vault"
        vault_root.mkdir()

        resolved = vault.resolve_vault_path(vault_root, "Projects/NewNote.md")
        assert resolved == (vault_root.resolve() / "Projects" / "NewNote.md")

    @pytest.mark.parametrize(
        "rel_path",
        [
            "Restricted/secrets.md",
            "restricted/secrets.md",
            "RESTRICTED/sub/secrets.md",
            "Restricted./secrets.md",
            "Restricted /secrets.md",
            "Notes/Restricted/inner.md",
            ".obsidian/app.json",
            ".OBSIDIAN/plugins/data.json",
            ".git/config",
            ".trash/old.md",
            ".hidden.md",
            "Notes/.hidden_dir/note.md",
            "Notes/.env",
            "../outside.md",
            "Notes/../../outside.md",
            "Notes/evil\x00.md",
            "Notes/evil\nline.md",
            "",
            ".",
        ],
    )
    def test_resolve_blocks_excluded_and_traversal_paths(
        self, tmp_path: Path, rel_path: str
    ) -> None:
        vault_root = tmp_path / "vault"
        vault_root.mkdir()

        with pytest.raises(vault.VaultAccessError):
            vault.resolve_vault_path(vault_root, rel_path)

    @pytest.mark.parametrize(
        "rel_path",
        [
            "Scripts/hook.js",
            "Scripts/run.sh",
            "Scripts/tool.py",
            "Data/secrets.json",
            "Notes/readme.txt",
            "Board.canvas",
            "NoExtension",
        ],
    )
    def test_resolve_require_markdown_blocks_non_md_extensions(
        self, tmp_path: Path, rel_path: str
    ) -> None:
        vault_root = tmp_path / "vault"
        vault_root.mkdir()

        with pytest.raises(vault.VaultAccessError):
            vault.resolve_vault_path(vault_root, rel_path, require_markdown=True)

    def test_resolve_blocks_absolute_path_outside_vault(self, tmp_path: Path) -> None:
        vault_root = tmp_path / "vault"
        vault_root.mkdir()
        outside = tmp_path / "outside.md"
        outside.write_text("nope", encoding="utf-8")

        with pytest.raises(vault.VaultAccessError):
            vault.resolve_vault_path(vault_root, str(outside))

    def test_resolve_blocks_symlink_into_restricted_or_outside(
        self, tmp_path: Path
    ) -> None:
        vault_root = tmp_path / "vault"
        restricted = vault_root / "Restricted"
        restricted.mkdir(parents=True)
        secret_note = restricted / "keys.md"
        secret_note.write_text("secret", encoding="utf-8")

        outside_note = tmp_path / "outside.md"
        outside_note.write_text("outside", encoding="utf-8")

        link_to_restricted = vault_root / "Notes" / "alias_restricted.md"
        link_to_restricted.parent.mkdir(parents=True)
        link_to_outside = vault_root / "Notes" / "alias_outside.md"

        if _can_create_symlink(tmp_path):
            os.symlink(secret_note, link_to_restricted)
            os.symlink(outside_note, link_to_outside)

            with pytest.raises(vault.VaultAccessError):
                vault.resolve_vault_path(vault_root, "Notes/alias_restricted.md")
            with pytest.raises(vault.VaultAccessError):
                vault.resolve_vault_path(vault_root, "Notes/alias_outside.md")
        else:
            # Fallback on Windows without Developer Mode: simulate symlink resolution
            link_to_restricted.write_text("placeholder", encoding="utf-8")
            orig_resolve = Path.resolve

            def fake_resolve(self: Path, strict: bool = False) -> Path:
                if self.name == "alias_restricted.md":
                    return orig_resolve(secret_note, strict=strict)
                return orig_resolve(self, strict=strict)

            with patch.object(Path, "resolve", fake_resolve):
                with pytest.raises(vault.VaultAccessError):
                    vault.resolve_vault_path(vault_root, "Notes/alias_restricted.md")

    def test_iter_allowed_markdown_files_filters_exclusions(
        self, tmp_path: Path
    ) -> None:
        vault_root = tmp_path / "vault"
        allowed_files = [
            vault_root / "Index.md",
            vault_root / "Engineering" / "Cluster.md",
            vault_root / "Projects" / "Sub" / "Design.md",
        ]
        blocked_files = [
            vault_root / "Restricted" / "creds.md",
            vault_root / "restricted" / "more.md",
            vault_root / ".obsidian" / "workspace.md",
            vault_root / ".git" / "COMMIT_EDITMSG.md",
            vault_root / ".trash" / "deleted.md",
            vault_root / ".hidden" / "secret.md",
            vault_root / "Engineering" / ".dotfile.md",
            vault_root / "Engineering" / "diagram.png",
        ]

        for path in allowed_files + blocked_files:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# content", encoding="utf-8")

        if _can_create_symlink(tmp_path):
            link = vault_root / "Engineering" / "linked_restricted.md"
            os.symlink(vault_root / "Restricted" / "creds.md", link)

        found = vault.iter_allowed_markdown_files(vault_root)
        assert sorted(found) == sorted(p.resolve() for p in allowed_files)


class TestFrontmatterAndAtomicWrite:
    def test_parse_frontmatter_valid(self) -> None:
        raw = "---\ntitle: Cluster Host\ntags:\n  - infra\n  - kubernetes\n---\n# Body\nContent here.\n"
        meta, body = vault.parse_frontmatter(raw)

        assert meta == {"title": "Cluster Host", "tags": ["infra", "kubernetes"]}
        assert body == "# Body\nContent here.\n"

    def test_parse_frontmatter_without_frontmatter(self) -> None:
        raw = "# Plain Note\nJust text.\n"
        meta, body = vault.parse_frontmatter(raw)

        assert meta == {}
        assert body == raw

    def test_parse_frontmatter_malformed_yaml_falls_back(self) -> None:
        raw = "---\ntitle: [unterminated\n---\nBody text\n"
        meta, body = vault.parse_frontmatter(raw)

        assert meta == {}
        assert body == raw

    def test_parse_frontmatter_non_mapping_falls_back(self) -> None:
        raw = "---\n- item1\n- item2\n---\nBody text\n"
        meta, body = vault.parse_frontmatter(raw)

        assert meta == {}
        assert body == raw

    def test_parse_frontmatter_crlf_and_empty_block(self) -> None:
        raw_crlf = "---\r\ntitle: CRLF Note\r\n---\r\nBody\r\n"
        meta, body = vault.parse_frontmatter(raw_crlf)
        assert meta == {"title": "CRLF Note"}
        assert body == "Body\r\n"

        raw_empty = "---\n---\nBody only\n"
        meta_empty, body_empty = vault.parse_frontmatter(raw_empty)
        assert meta_empty == {}
        assert body_empty == "Body only\n"

    def test_render_frontmatter_round_trip(self) -> None:
        meta = {"title": "Gateway Setup", "tags": ["network", "routing"]}
        body = "# Gateway\nIP: 192.0.2.1\n"

        rendered = vault.render_frontmatter(meta, body)
        parsed_meta, parsed_body = vault.parse_frontmatter(rendered)

        assert rendered.startswith("---\n")
        assert parsed_meta == meta
        assert parsed_body == body

    def test_render_frontmatter_empty_meta(self) -> None:
        body = "# No Frontmatter\nHello.\n"
        assert vault.render_frontmatter({}, body) == body

    def test_atomic_write_text_writes_and_overwrites(self, tmp_path: Path) -> None:
        target = tmp_path / "nested" / "note.md"
        vault.atomic_write_text(target, "first version")
        assert target.read_text(encoding="utf-8") == "first version"

        vault.atomic_write_text(target, "second version")
        assert target.read_text(encoding="utf-8") == "second version"
        # No leftover temporary files
        assert [p.name for p in target.parent.iterdir()] == ["note.md"]

    def test_atomic_write_text_retries_on_permission_error(self, tmp_path: Path) -> None:
        target = tmp_path / "locked.md"
        attempts = {"count": 0}
        orig_replace = os.replace

        def flaky_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise PermissionError("simulated file lock")
            orig_replace(src, dst)

        with patch("obsidian_memory.vault.os.replace", side_effect=flaky_replace):
            with patch("obsidian_memory.vault.time.sleep"):
                vault.atomic_write_text(target, "recovered", retries=5)

        assert attempts["count"] == 3
        assert target.read_text(encoding="utf-8") == "recovered"


class TestSecretRedactor:
    def test_redacts_pem_private_keys(self) -> None:
        text = (
            "TLS cert config:\n"
            "-----BEGIN RSA PRIVATE KEY-----\n"
            "MIIEowIBAAKCAQEAv7FakeKeyMaterialLineOne1234567890\n"
            "MIIEowIBAAKCAQEAv7FakeKeyMaterialLineTwo1234567890\n"
            "-----END RSA PRIVATE KEY-----\n"
            "After key.\n"
        )
        redacted, findings = redactor.redact_text(text)

        assert "MIIEowIBAAKCAQEA" not in redacted
        assert "After key." in redacted
        assert len(findings) >= 1
        assert any(f.kind == "pem_private_key" for f in findings)
        assert all(isinstance(f, redactor.RedactionFinding) for f in findings)

        with pytest.raises(redactor.SecretBlockedError):
            redactor.assert_no_secrets_for_write(text)

    def test_redacts_cli_token_flag(self) -> None:
        jwt_like = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        text = f"Run: tunnel-cli run --token {jwt_like}\n"

        redacted, findings = redactor.redact_text(text)

        assert jwt_like not in redacted
        assert "--token [REDACTED:" in redacted
        assert len(findings) >= 1

        with pytest.raises(redactor.SecretBlockedError):
            redactor.assert_no_secrets_for_write(text)

    def test_redacts_bearer_token(self) -> None:
        secret = "sk_live_supersecret_token_9876543210"
        text = f"Authorization: Bearer {secret}\n"

        redacted, findings = redactor.redact_text(text)

        assert secret not in redacted
        assert "Bearer [REDACTED:" in redacted
        assert len(findings) == 1
        assert findings[0].line_number == 1

        with pytest.raises(redactor.SecretBlockedError):
            redactor.assert_no_secrets_for_write(text)

    def test_redacts_standalone_jwt(self) -> None:
        jwt_tok = "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ0ZXN0LWF1dGgifQ.dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
        text = f"Decoded payload came from:\n{jwt_tok}\n"

        redacted, findings = redactor.redact_text(text)

        assert jwt_tok not in redacted
        assert any(f.kind == "jwt" and f.line_number == 2 for f in findings)

        with pytest.raises(redactor.SecretBlockedError):
            redactor.assert_no_secrets_for_write(text)

    @pytest.mark.parametrize(
        "line",
        [
            "Token: abcd1234efgh5678",
            "password: my_super_long_password_123",
            "api_key: gh_pat_1234567890abcdef",
            'secret_key = "very_secret_signing_value"',
        ],
    )
    def test_redacts_explicit_secret_assignments(self, line: str) -> None:
        redacted, findings = redactor.redact_text(line)

        assert redacted != line
        assert "[REDACTED:" in redacted
        assert len(findings) == 1

        with pytest.raises(redactor.SecretBlockedError):
            redactor.assert_no_secrets_for_write(line)

    def test_preserves_technical_specs_with_zero_false_positives(self) -> None:
        tech_note = (
            "# Network Topology\n"
            "- Public IP: 203.0.113.42\n"
            "- Gateway MAC: 02:00:5e:10:00:01\n"
            "- Node ID / Fingerprint: 0123456789abcdef0123456789abcdef\n"
            "- Mesh IP: 100.64.0.42\n"
            "- RBAC Group: platform_admins\n"
            "- Short placeholder password: changeme\n"
            "- Docs note: Store api_key in Restricted/vault-secrets.md\n"
        )

        redacted, findings = redactor.redact_text(tech_note)

        assert findings == []
        assert redacted == tech_note
        redactor.assert_no_secrets_for_write(tech_note)

    def test_redact_preserves_line_numbers_after_pem_and_is_idempotent(self) -> None:
        jwt_tok = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        text = (
            "line 1\n"
            "-----BEGIN PRIVATE KEY-----\n"
            "line3secretmaterial\n"
            "line4secretmaterial\n"
            "-----END PRIVATE KEY-----\n"
            f"Authorization: Bearer {jwt_tok}\n"
        )

        redacted, findings = redactor.redact_text(text)

        assert len(findings) == 2
        assert findings[0].kind == "pem_private_key"
        assert findings[0].line_number == 2
        assert findings[1].kind == "bearer_token"
        assert findings[1].line_number == 6

        redacted_twice, second_findings = redactor.redact_text(redacted)
        assert redacted_twice == redacted
        assert second_findings == []

    @pytest.mark.parametrize(
        ("sample", "secret_fragment"),
        [
            ("OPENAI_API_KEY=sk-proj-1234567890abcdef1234", "sk-proj-1234567890abcdef1234"),
            ("ANTHROPIC_API_KEY=sk-ant-api03-1234567890abcdef", "sk-ant-api03-1234567890abcdef"),
            ("GITHUB_TOKEN=ghp_1234567890abcdef1234567890", "ghp_1234567890abcdef1234567890"),
            ("AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "wJalrXUtnFEMI"),
            ("DATABASE_PASSWORD=super_secret_db_password_99", "super_secret_db_password_99"),
            ("CLOUDFLARE_API_TOKEN=cf_live_token_abcdef123456789", "cf_live_token_abcdef123456789"),
            ("- **API Key:** `sk_live_1234567890abcdef`", "sk_live_1234567890abcdef"),
            ("- **Password**: mySuperSecretPass123", "mySuperSecretPass123"),
            ("password: hunter2", "hunter2"),
            ("api_key: [REDACTED_actually_a_real_secret_123456", "actually_a_real_secret_123456"),
            ("postgres://admin:SuperSecret1234@db.internal:5432/prod", "SuperSecret1234"),
            ("Authorization: Basic dXNlcjpzdXBlcnNlY3JldA==", "dXNlcjpzdXBlcnNlY3JldA=="),
            ("curl -u deploy:MySecretPass99 https://api.example.com", "MySecretPass99"),
            ("cli --api-key super_secret_cli_key_99", "super_secret_cli_key_99"),
            ("Standalone AWS key AKIAIOSFODNN7EXAMPLE in text", "AKIAIOSFODNN7EXAMPLE"),
            ("Standalone GitHub token ghp_1234567890abcdef1234567890abcd", "ghp_1234567890abcdef1234567890abcd"),
            ("Standalone Slack token xoxb-123456789012-abcdefghij", "xoxb-123456789012-abcdefghij"),
        ],
    )
    def test_redacts_env_vars_markdown_provider_tokens_and_bypass_attempts(
        self, sample: str, secret_fragment: str
    ) -> None:
        redacted, findings = redactor.redact_text(sample)
        assert findings, f"Expected secret detection for: {sample}"
        assert secret_fragment not in redacted
        assert "[REDACTED:" in redacted
        # Preview must never leak raw secret characters
        for finding in findings:
            assert secret_fragment[:4] not in finding.preview

        # Redaction must remain idempotent
        redacted_twice, second_findings = redactor.redact_text(redacted)
        assert redacted_twice == redacted
        assert second_findings == []

        with pytest.raises(redactor.SecretBlockedError):
            redactor.assert_no_secrets_for_write(sample)

    def test_redacts_pgp_and_unclosed_pem_private_keys(self) -> None:
        pgp = (
            "-----BEGIN PGP PRIVATE KEY BLOCK-----\n"
            "lQOYBGFakePGPKeyMaterialLineOne1234567890abcdef\n"
            "-----END PGP PRIVATE KEY BLOCK-----\n"
        )
        unclosed = (
            "-----BEGIN OPENSSH PRIVATE KEY-----\n"
            "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMw==\n"
        )
        for sample in (pgp, unclosed):
            redacted, findings = redactor.redact_text(sample)
            assert len(findings) == 1
            assert findings[0].kind == "pem_private_key"
            assert "[REDACTED:pem_private_key]" in redacted
            assert "FakePGP" not in redacted
            assert "b3BlbnNza" not in redacted
            with pytest.raises(redactor.SecretBlockedError):
                redactor.assert_no_secrets_for_write(sample)

