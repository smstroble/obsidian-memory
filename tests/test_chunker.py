"""Tests for heading-aware Markdown chunker and note metadata extraction."""

from __future__ import annotations

from datetime import date

import pytest

from obsidian_memory import chunker


class TestExtractNoteMeta:
    def test_extract_meta_from_frontmatter_and_fallback_for_plain_note(self) -> None:
        raw_fm = (
            "---\n"
            "type: runbook\n"
            "domain: engineering\n"
            "status: draft\n"
            "summary: How to recover the staging cluster after a failover.\n"
            "tags:\n"
            "  - kubernetes\n"
            "  - '#Runbook'\n"
            "updated: 2026-04-15\n"
            "---\n"
            "# Cluster Recovery\n\n"
            "Step 1: verify quorum.\n"
        )
        meta, body = chunker.extract_note_meta(
            "Engineering/Cluster Recovery.md",
            raw_fm,
            mtime_iso="2026-01-01T00:00:00Z",
        )

        assert isinstance(meta, chunker.NoteMeta)
        assert meta.rel_path == "Engineering/Cluster Recovery.md"
        assert meta.title == "Cluster Recovery"
        assert meta.note_type == "runbook"
        assert meta.domain == "engineering"
        assert meta.status == "draft"
        assert meta.summary == "How to recover the staging cluster after a failover."
        assert meta.tags == ["kubernetes", "runbook"]
        assert meta.updated == "2026-04-15"
        assert body.startswith("# Cluster Recovery")

        # Plain hand-written note without YAML frontmatter
        long_line = "A" * 180
        raw_plain = f"# Daily Scratchpad\n\n{long_line}\nMore details.\n"
        plain_meta, plain_body = chunker.extract_note_meta(
            "Notes/Scratch.md",
            raw_plain,
            mtime_iso="2026-05-01T12:30:00Z",
        )

        assert plain_meta.title == "Scratch"
        assert plain_meta.note_type == "canonical"
        assert plain_meta.domain == "notes"
        assert plain_meta.status == "active"
        assert plain_meta.summary == "A" * 140
        assert len(plain_meta.summary) == 140
        assert plain_meta.tags == []
        assert plain_meta.updated == "2026-05-01T12:30:00Z"
        assert plain_body == raw_plain

    @pytest.mark.parametrize(
        ("rel_path", "expected_type", "expected_domain", "expected_status"),
        [
            ("Memory/Staging/candidate.md", "staging", "memory", "active"),
            ("Memory/Archive/old-decision.md", "archive", "memory", "archived"),
            ("Memory/Core Profile.md", "core_profile", "memory", "active"),
            ("Memory/Vault Index.md", "vault_index", "memory", "active"),
            ("Memory/Review Queue.md", "review_queue", "memory", "active"),
            ("RootNote.md", "canonical", "general", "active"),
        ],
    )
    def test_extract_meta_path_defaults(
        self,
        rel_path: str,
        expected_type: str,
        expected_domain: str,
        expected_status: str,
    ) -> None:
        raw = "# Heading Only\n"
        meta, _ = chunker.extract_note_meta(rel_path, raw, mtime_iso="2026-05-02T00:00:00Z")

        assert meta.note_type == expected_type
        assert meta.domain == expected_domain
        assert meta.status == expected_status
        assert meta.summary == "Heading Only"

    def test_extract_meta_normalizes_string_tags_and_date_objects(self) -> None:
        raw = (
            "---\n"
            "tags: '#network, Firewall, network'\n"
            f"updated: {date(2026, 6, 1).isoformat()}\n"
            "---\n"
            "Body line.\n"
        )
        meta, _ = chunker.extract_note_meta("Root.md", raw, mtime_iso="2026-01-01T00:00:00Z")

        assert meta.tags == ["network", "firewall"]
        assert meta.updated == "2026-06-01"


class TestChunkMarkdown:
    def test_chunk_markdown_splits_headings_with_breadcrumbs_and_preserves_tables(self) -> None:
        raw = (
            "---\n"
            "domain: engineering\n"
            "---\n"
            "# Gateway Setup\n\n"
            "Primary gateway overview.\n\n"
            "## Firewall\n"
            "Default deny on ingress.\n\n"
            "### Zones\n"
            "Zone matrix:\n\n"
            "| Zone | Subnet | Policy |\n"
            "| --- | --- | --- |\n"
            "| Corp | 198.51.100.0/24 | Allow |\n"
            "| Sandbox | 203.0.113.0/24 | Isolated |\n\n"
            "## DNS\n"
            "CoreDNS handles local resolution.\n"
        )

        meta, chunks = chunker.chunk_markdown(
            "Engineering/Gateway.md",
            raw,
            mtime_iso="2026-05-01T00:00:00Z",
            max_chars=1600,
        )

        assert meta.title == "Gateway"
        assert len(chunks) == 4
        assert [c.chunk_index for c in chunks] == [0, 1, 2, 3]
        assert [c.heading for c in chunks] == [
            "Overview",
            "Firewall",
            "Firewall > Zones",
            "DNS",
        ]
        assert chunks[0].text.startswith("[Gateway]\n")
        assert "Primary gateway overview." in chunks[0].text
        assert chunks[1].text.startswith("[Gateway > Firewall]\n")
        assert chunks[2].text.startswith("[Gateway > Firewall > Zones]\n")
        assert (
            "| Zone | Subnet | Policy |\n"
            "| --- | --- | --- |\n"
            "| Corp | 198.51.100.0/24 | Allow |\n"
            "| Sandbox | 203.0.113.0/24 | Isolated |"
        ) in chunks[2].text
        assert chunks[3].text.startswith("[Gateway > DNS]\n")
        assert all(c.meta == meta and c.rel_path == "Engineering/Gateway.md" for c in chunks)

    def test_chunk_markdown_ignores_headings_inside_fenced_code_blocks(self) -> None:
        raw = (
            "## Scripts\n"
            "Sample shell script:\n\n"
            "```bash\n"
            "# Not a heading\n"
            "## Also not a heading\n"
            "### Still inside fence\n"
            "echo 'hello'\n"
            "```\n\n"
            "~~~markdown\n"
            "## Tilde fence heading\n"
            "~~~\n\n"
            "## Real Next Section\n"
            "Actual content.\n"
        )

        _, chunks = chunker.chunk_markdown(
            "Dev/Notes.md",
            raw,
            mtime_iso="2026-05-01T00:00:00Z",
        )

        assert [c.heading for c in chunks] == ["Scripts", "Real Next Section"]
        assert "## Also not a heading" in chunks[0].text
        assert "## Tilde fence heading" in chunks[0].text
        assert chunks[1].text.startswith("[Notes > Real Next Section]\n")

    def test_chunk_markdown_splits_oversized_section_on_paragraphs(self) -> None:
        p1 = "Paragraph one. " + ("alpha " * 30).strip()
        p2 = "Paragraph two. " + ("beta " * 30).strip()
        p3 = "Paragraph three. " + ("gamma " * 30).strip()
        raw = f"## Long Section\n{p1}\n\n{p2}\n\n{p3}\n"

        _, chunks = chunker.chunk_markdown(
            "Docs/Guide.md",
            raw,
            mtime_iso="2026-05-01T00:00:00Z",
            max_chars=300,
        )

        assert len(chunks) >= 3
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
        assert all(c.heading == "Long Section" for c in chunks)
        assert all(c.text.startswith("[Guide > Long Section]\n") for c in chunks)
        assert all(len(c.text) <= 300 for c in chunks)
        combined = "\n".join(c.text for c in chunks)
        assert "Paragraph one." in combined
        assert "Paragraph two." in combined
        assert "Paragraph three." in combined

    def test_chunk_markdown_splits_oversized_table_on_row_boundaries_preserving_header(self) -> None:
        rows = "\n".join(
            f"| host-{i:02d} | 192.0.2.{i} | service-node-description-{i:02d} |"
            for i in range(1, 15)
        )
        raw = (
            "## Inventory\n"
            "| Host | IP | Role |\n"
            "| --- | --- | --- |\n"
            f"{rows}\n"
        )

        _, chunks = chunker.chunk_markdown(
            "Infra/Hosts.md",
            raw,
            mtime_iso="2026-05-01T00:00:00Z",
            max_chars=260,
        )

        assert len(chunks) >= 2
        for chunk in chunks:
            assert chunk.heading == "Inventory"
            assert len(chunk.text) <= 260 + 150
            assert "| Host | IP | Role |" in chunk.text
            assert "| --- | --- | --- |" in chunk.text

    def test_chunk_markdown_skips_empty_parent_h2_before_h3_and_handles_empty_note(self) -> None:
        raw = "## Parent\n\n### Child\nChild details.\n"
        _, chunks = chunker.chunk_markdown(
            "Topic.md",
            raw,
            mtime_iso="2026-05-01T00:00:00Z",
        )
        assert len(chunks) == 1
        assert chunks[0].heading == "Parent > Child"
        assert chunks[0].text.startswith("[Topic > Parent > Child]\n")

        _, empty_chunks = chunker.chunk_markdown(
            "Empty.md",
            "---\ntags: []\n---\n   \n",
            mtime_iso="2026-05-01T00:00:00Z",
        )
        assert empty_chunks == []

    def test_chunk_markdown_keeps_small_table_and_code_block_intact_across_splits(self) -> None:
        intro_para = "Intro paragraph. " + ("word " * 35).strip()
        table = (
            "| Key | Value |\n"
            "| --- | --- |\n"
            "| shard | 10 |\n"
            "| mtu | 1500 |"
        )
        code = "```python\nx = 1\n\ny = 2\n```"
        raw = f"## Details\n{intro_para}\n\n{table}\n\n{code}\n"

        _, chunks = chunker.chunk_markdown(
            "Net/Config.md",
            raw,
            mtime_iso="2026-05-01T00:00:00Z",
            max_chars=240,
        )

        assert len(chunks) == 2
        assert "Intro paragraph." in chunks[0].text
        assert table in chunks[1].text
        assert code in chunks[1].text
        assert all(len(c.text) <= 240 for c in chunks)

    def test_h1_closes_prior_h2_section_and_fallback_summary_skips_fences_and_comments(
        self,
    ) -> None:
        raw = (
            "---\n"
            "domain: Engineering\n"
            "status: ACTIVE\n"
            "---\n"
            "# Intro\n\n"
            "<!-- comment line 1\n"
            "comment line 2 -->\n"
            "```python\n"
            "print('not a summary')\n"
            "```\n\n"
            "Actual prose summary line.\n\n"
            "## Old Section\n"
            "Details under H2.\n\n"
            "# Second Chapter\n"
            "Details under new H1.\n"
        )
        meta, chunks = chunker.chunk_markdown(
            "Engineering\\Note.md",
            raw,
            mtime_iso="2026-12-24",
        )
        assert meta.title == "Note"
        assert meta.domain == "engineering"
        assert meta.status == "active"
        assert meta.summary == "Actual prose summary line."
        assert [c.heading for c in chunks] == ["Overview", "Old Section", "Second Chapter"]
        assert "Details under new H1." not in chunks[1].text
        assert "Details under new H1." in chunks[2].text

    def test_extremely_wide_single_table_row_splits_safely(self) -> None:
        giant_row = "| " + ("cellword " * 400).strip() + " |"
        raw = f"## Wide\n| Col |\n| --- |\n{giant_row}\n"
        _, chunks = chunker.chunk_markdown("Infra/HugeTable.md", raw, mtime_iso="2026-12-24")
        assert len(chunks) >= 2
        assert all(len(c.text) <= 2400 for c in chunks)

