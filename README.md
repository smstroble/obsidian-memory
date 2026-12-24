<p align="center">
  <img src="assets/logo.png" alt="obsidian-memory logo" width="140" />
</p>

<h1 align="center">obsidian-memory</h1>

<p align="center">
  A local-first, human-editable persistent memory subsystem for <strong>Antigravity</strong>, backed by your <strong>Obsidian vault</strong>.
</p>

Instead of hiding agent memory inside opaque databases or cloud stores, `obsidian-memory` uses plain Markdown notes in your Obsidian vault as the source of truth—paired with a fast local hybrid search index (SQLite FTS5 + ONNX embeddings), a lightweight `SessionStart` context hook, automatic secret redaction, and safe nightly consolidation.

## Why Obsidian as Agent Memory?

- **Human-readable & editable:** Every memory is a normal Markdown file you can browse, link, edit, and version in Obsidian. Direct edits you make in Obsidian are picked up automatically via incremental mtime/SHA-256 sync.
- **100% local hybrid RAG:** Combines SQLite FTS5 (BM25) keyword search with local ONNX vector embeddings (`BAAI/bge-small-en-v1.5` via `fastembed`), fused with Reciprocal Rank Fusion (RRF) and a `1.15x` boost for canonical/reference notes. Zero external API calls or cloud vector DBs.
- **Fast session startup:** The `SessionStart` hook never imports NumPy, ONNX, or SQLite—it reads only plain Markdown/JSON files in milliseconds and injects a budget-capped (`<= 3,600` chars) `<OBSIDIAN_MEMORY_CONTEXT>` snapshot.
- **Safe writes & conflict protection:** Live chats stage new learnings into append-only `Memory/Staging/<YYYY-MM-DD>.md` files instead of mutating canonical notes unprompted. Ambiguous contradictions go into `Memory/Review Queue.md` for human review.
- **Defense-in-depth secret safety:** Any `Restricted/` folder (case-insensitive), dotfiles/dotdirs (`.obsidian/`, `.git/`, `.trash/`), path traversal, and symlinks escaping the vault are hard-blocked. Secret material (PEM private keys, JWTs, Bearer tokens, CLI `--token`, `api_key`/`password`/`secret_key` assignments) is blocked on write and redacted on read/index.

---

## Architecture

```mermaid
flowchart LR
    subgraph Vault["Obsidian Vault (Markdown Source of Truth)"]
        CP["Memory/Core Profile.md\n(<= 500 words)"]
        VI["Memory/Vault Index.md\n(auto-generated map)"]
        ST["Memory/Staging/YYYY-MM-DD.md\n(append-only staging)"]
        RQ["Memory/Review Queue.md\n(conflicts & alerts)"]
        CN["Canonical & Reference Notes\n(<Domain>/<Topic>.md)"]
        RS["Restricted/ (Hard Blocked)"]
    end

    subgraph Plugin["obsidian-memory Plugin"]
        HOOK["SessionStart Hook\n(pure stdlib + PyYAML)"]
        MCP["FastMCP Server\n(7 memory_* tools)"]
        IDX["Local Hybrid Index\nSQLite FTS5 + fastembed ONNX\n(~/.gemini/antigravity/obsidian-memory/)"]
        SKILL["memory-consolidation Skill\n(on-demand or nightly sidecar)"]
    end

    CP & VI & ST & RQ --> HOOK
    HOOK -->|"<OBSIDIAN_MEMORY_CONTEXT>"| Agent
    Agent <-->|"search / read / stage"| MCP
    MCP <--> IDX
    MCP <--> Vault
    SKILL -->|"merge, archive snapshot IDs, reindex"| MCP
```

### The 4-Step Memory Loop

1. **Session Start (`hooks/session_start.py`):** Injects `Memory/Core Profile.md`, `Memory/Vault Index.md`, the latest 8 pending staging items, and any Review Queue / overdue consolidation notices—strictly capped at `3,600` characters.
2. **Live Recall (`memory_search` & `memory_read`):** Always-on rules (`rules/AGENTS.md`) instruct the agent to verify documented facts before proposing changes. `memory_search` incrementally syncs direct Obsidian edits and runs hybrid BM25 + semantic search.
3. **Silent Staging (`memory_stage`):** When you share a durable preference, decision, project update, or correction, the agent silently appends a timestamped, ID-tagged entry to `Memory/Staging/<YYYY-MM-DD>.md` so it is immediately searchable without altering canonical notes mid-conversation.
4. **Consolidation (`skills/memory-consolidation/SKILL.md`):** On demand or via an optional nightly scheduled automation, the agent snapshots pending `stg_*` IDs, merges clean additions into canonical notes, queues ambiguous contradictions in `Memory/Review Queue.md`, refreshes `Memory/Core Profile.md`, archives only the snapshotted IDs into `Memory/Archive/Staging/<YYYY-MM>/`, and runs `memory_reindex`.

---

## Quick Start (macOS, Linux, Windows)

### Prerequisites
- Python **3.11+**
- An Obsidian vault folder on disk
- Antigravity installed

### 1. Clone into your Antigravity plugins directory

```bash
# macOS / Linux
git clone https://github.com/wester911/obsidian-memory.git ~/.gemini/config/plugins/obsidian-memory
cd ~/.gemini/config/plugins/obsidian-memory
```

```powershell
# Windows (PowerShell)
git clone https://github.com/wester911/obsidian-memory.git "$env:USERPROFILE\.gemini\config\plugins\obsidian-memory"
Set-Location "$env:USERPROFILE\.gemini\config\plugins\obsidian-memory"
```

### 2. Run the cross-platform setup script

`scripts/setup.py` uses only the Python standard library to create `.venv`, install dependencies, generate OS-native `mcp_config.json` and `hooks.json` (gitignored so future `git pull`s never conflict), write your local `config.json`, scaffold starter `Memory/` notes, and run the initial index + ONNX model download:

```bash
# macOS / Linux
python3 scripts/setup.py --vault "/path/to/your/Obsidian Vault" --init-vault
```

```powershell
# Windows (PowerShell)
python scripts/setup.py --vault "C:\Path\To\Your\Obsidian Vault" --init-vault
```

> **Tip:** The SQLite index (`index.db`), consolidation state (`state.json`), and ONNX model cache (`models/`) are stored **outside** your vault at `~/.gemini/antigravity/obsidian-memory/` by default so cloud-synced vaults (iCloud, Google Drive, OneDrive, Obsidian Sync) never suffer SQLite lock corruption or sync bloat. Override with `--data-dir` or `OBSIDIAN_MEMORY_DATA_DIR`.

### 3. Customize your Core Profile

Edit `Memory/Core Profile.md` in Obsidian with concise, high-signal facts you want available in every session (keep it under ~500 words).

Start a new Antigravity conversation—you should immediately see your `<OBSIDIAN_MEMORY_CONTEXT>` injected at session start and all 7 `memory_*` tools available!

---

## Optional: Nightly Memory Consolidation Automation

You can run consolidation manually anytime by asking Antigravity *"Run memory consolidation"*, or install a scheduled Antigravity automation:

```bash
python3 scripts/setup.py \
  --vault "/path/to/your/Obsidian Vault" \
  --skip-venv --skip-index \
  --install-automation \
  --timezone "America/Denver" \
  --hour 2
```

This writes `~/.gemini/config/sidecars/nightly-memory-consolidation/sidecar.json` in a **disabled** state with least-privilege permissions scoped strictly to `SKILL.md` and the `obsidian-memory` MCP tools. Open Antigravity's **Automations** dashboard to review and enable **Nightly Memory Consolidation**.

---

## MCP Tool Reference

| Tool | Description |
| :--- | :--- |
| `memory_search(query, domain=None, limit=5, include_archived=False)` | Incremental sync + hybrid FTS5 BM25 & ONNX vector search fused with RRF. |
| `memory_read(path, section=None)` | Read a vault note or a single `##` section (fence-aware, case-insensitive) with automatic secret redaction. |
| `memory_stage(fact, domain, kind="fact", target_note=None, evidence=None)` | Append a validated, secret-checked learning (`fact`, `preference`, `decision`, `correction`, `project`) to `Memory/Staging/<YYYY-MM-DD>.md` and sync the index. |
| `memory_write_canonical(path, content, mode="overwrite", section=None)` | Atomically write or `replace_section` a canonical note after path & secret checks, then refresh the index and `Memory/Vault Index.md`. |
| `memory_list_staging(include_processed=False)` | List pending (or all) `stg_*` entries chronologically. |
| `memory_archive_staging(files=None, entry_ids=None)` | Snapshot-safely move consolidated entries to `Memory/Archive/Staging/<YYYY-MM>/` without touching concurrently staged entries. |
| `memory_reindex(full=False, record_consolidation=False)` | Sync/rebuild SQLite FTS5 + embeddings, regenerate `Memory/Vault Index.md`, and optionally record `last_consolidation_at` in `state.json`. |

---

## Vault Conventions & Frontmatter

You do **not** need frontmatter on every note—plain Markdown notes work out of the box (domain is inferred from the top-level folder, summary from the first body line). Adding optional YAML frontmatter unlocks richer indexing:

```yaml
---
type: canonical      # canonical | reference | staging | archive | core_profile | vault_index | review_queue
domain: engineering  # used for domain filtering & Vault Index grouping
status: active       # active | draft | archived | superseded
summary: One-line summary shown in Memory/Vault Index.md
updated: 2026-12-24
tags: [architecture, kubernetes]
---
```

- **Reference note rollup (`type: reference`):** Large folders of reference docs (e.g., per-service specs or API catalogs) receive the same `1.15x` search boost as canonical notes while rolling up into a single folder summary line in `Memory/Vault Index.md` so they don't crowd the `SessionStart` budget.
- **Excluded paths:** `Restricted/` (at any depth, case-insensitive) and any dotfile/dotdir (`.obsidian/`, `.git/`, `.trash/`, `.env`) are never read, indexed, or written.

---

## Configuration Reference

Settings are loaded in the following precedence order:

1. **Environment variables:**
   - `OBSIDIAN_VAULT_PATH` — path to your Obsidian vault
   - `OBSIDIAN_MEMORY_DATA_DIR` (or `PLUGIN_DATA`) — path for `index.db`, `state.json`, `models/`, and `config.json`
   - `OBSIDIAN_MEMORY_CONFIG` — optional explicit path to a JSON config file
2. **JSON config file** (`~/.gemini/antigravity/obsidian-memory/config.json` or `<plugin_root>/config.local.json`):

```json
{
  "vault_path": "/path/to/your/Obsidian Vault",
  "embedding_model": "BAAI/bge-small-en-v1.5",
  "max_session_chars": 3600,
  "stale_hours": 48
}
```

---

## Customizing Rules for Your Workflow

`rules/AGENTS.md` ships with generic behavioral rules. If you want to tailor which domains trigger recall or staging (for example, specific team services, repositories, or personal categories), edit `rules/AGENTS.md` locally or add a personal rule in `~/.gemini/config/rules/`.

---

## Development & Testing

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -q
```

Tests verify:
- Cross-platform config resolution and `scripts/setup.py` generation
- Vault path guards, symlink/traversal blocking, frontmatter round-trips, and atomic writes with lock retry
- Secret detection, redaction idempotency, line-number preservation, and zero false positives on IPs/MACs/hashes
- Heading-aware chunking across nested headings, fenced code blocks, and oversized tables
- Incremental SQLite FTS5 + vector RRF search, canonical/reference boost, and Vault Index generation
- Snapshot-safe concurrent staging archival and all 7 FastMCP tools
- `SessionStart` character budgeting, alert preservation, offline fail-open behavior, and strict zero-ML-import startup latency

## License

[MIT](LICENSE)
