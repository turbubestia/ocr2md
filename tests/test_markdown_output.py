"""Unit tests for Markdown output assembly (R3, R5, R6)."""

from __future__ import annotations

from pathlib import Path

from ocr2md.markdown_output import MarkdownOutput, derive_output_path


def test_output_path_derivation():
    assert derive_output_path(Path("dir/scan.png")) == Path("dir/scan.md")
    assert derive_output_path(Path("report.PDF")) == Path("report.md")
    assert derive_output_path(Path("a.b.jpeg")) == Path("a.b.md")


def test_run_start_truncates_pre_existing_output(tmp_path):
    output = tmp_path / "scan.md"
    output.write_text("OLD CONTENT THAT MUST DISAPPEAR", encoding="utf-8")

    with MarkdownOutput(output) as writer:
        writer.append_page("# Fresh")

    assert output.read_text(encoding="utf-8") == "# Fresh"


def test_pages_are_separated_by_rule(tmp_path):
    output_path = tmp_path / "doc.md"

    with MarkdownOutput(output_path) as writer:
        writer.append_page("# One")
        writer.append_page("# Two")
        writer.append_page("# Three")

    assert output_path.read_text(encoding="utf-8") == "# One\n\n---\n\n# Two\n\n---\n\n# Three"


def test_pages_are_flushed_incrementally_so_partial_output_survives(tmp_path):
    output_path = tmp_path / "doc.md"

    writer = MarkdownOutput(output_path)
    writer.append_page("# One")
    # Simulate an abort mid-run: no close(), page 1 must already be on disk.
    assert output_path.read_text(encoding="utf-8") == "# One"
    writer.close()

    # A fresh run truncates again (R6).
    with MarkdownOutput(output_path) as writer:
        writer.append_page("# New run")
    assert output_path.read_text(encoding="utf-8") == "# New run"


def test_empty_page_text_still_keeps_separator_structure(tmp_path):
    output_path = tmp_path / "doc.md"

    with MarkdownOutput(output_path) as writer:
        writer.append_page("")
        writer.append_page("# Two")

    assert output_path.read_text(encoding="utf-8") == "\n\n---\n\n# Two"