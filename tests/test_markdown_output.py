"""Unit tests for Markdown output assembly (R3, R5, R6)."""

from __future__ import annotations

from pathlib import Path

from ocr2md.markdown_output import MarkdownOutput, derive_output_path


def test_output_path_derivation():
    assert derive_output_path(Path("dir/scan.png")) == Path("dir/scan - ocr.md")
    assert derive_output_path(Path("report.PDF")) == Path("report - ocr.md")
    assert derive_output_path(Path("a.b.jpeg")) == Path("a.b - ocr.md")


def test_output_path_derivation_with_suffix():
    assert (
        derive_output_path(Path("dir/my document.pdf"), "pages 1-3")
        == Path("dir/my document - pages 1-3 - ocr.md")
    )
    assert derive_output_path(Path("doc.pdf"), "") == Path("doc - ocr.md")


def test_front_matter_is_written_before_first_page(tmp_path):
    from datetime import datetime

    from ocr2md.markdown_output import render_front_matter

    output_path = tmp_path / "doc - ocr.md"
    front_matter = render_front_matter(
        "doc.pdf", "LightOnOCR-3-0.8B", datetime(2026, 12, 12, 21, 30, 0)
    )

    with MarkdownOutput(output_path, front_matter) as writer:
        writer.append_page("# One")

    assert output_path.read_text(encoding="utf-8") == (
        "---\n"
        "source: doc.pdf\n"
        "model: LightOnOCR-3-0.8B\n"
        "converted: 2026-12-12T21:30:00\n"
        "---\n\n"
        "# One"
    )


def test_front_matter_records_page_selection(tmp_path):
    from datetime import datetime

    from ocr2md.markdown_output import MarkdownOutput, render_front_matter

    output_path = tmp_path / "doc - ocr.md"
    front_matter = render_front_matter(
        "doc.pdf",
        "LightOnOCR-3-0.8B",
        datetime(2026, 12, 12, 21, 30, 0),
        pages="1,3,7-10",
    )

    with MarkdownOutput(output_path, front_matter) as writer:
        writer.append_page("# One")

    assert output_path.read_text(encoding="utf-8") == (
        "---\n"
        "source: doc.pdf\n"
        "pages: 1,3,7-10\n"
        "model: LightOnOCR-3-0.8B\n"
        "converted: 2026-12-12T21:30:00\n"
        "---\n\n"
        "# One"
    )


def test_front_matter_records_grounding_after_pages(tmp_path):
    from datetime import datetime

    from ocr2md.markdown_output import MarkdownOutput, render_front_matter

    output_path = tmp_path / "doc - ocr.md"
    front_matter = render_front_matter(
        "doc.pdf",
        "LightOnOCR-3-0.8B",
        datetime(2026, 12, 12, 21, 30, 0),
        pages="1,3,7-10",
        grounding=True,
    )

    with MarkdownOutput(output_path, front_matter) as writer:
        writer.append_page("# One")

    assert output_path.read_text(encoding="utf-8") == (
        "---\n"
        "source: doc.pdf\n"
        "pages: 1,3,7-10\n"
        "grounding: true\n"
        "model: LightOnOCR-3-0.8B\n"
        "converted: 2026-12-12T21:30:00\n"
        "---\n\n"
        "# One"
    )


def test_first_processed_append_truncates_pre_existing_output(tmp_path):
    output = tmp_path / "scan.md"
    output.write_text("OLD CONTENT THAT MUST DISAPPEAR", encoding="utf-8")

    writer = MarkdownOutput(output)
    assert output.read_text(encoding="utf-8") == "OLD CONTENT THAT MUST DISAPPEAR"
    writer.append_page("# Fresh")
    writer.close()

    assert output.read_text(encoding="utf-8") == "# Fresh"


def test_failed_pages_before_first_processed_are_written_in_order(tmp_path):
    output_path = tmp_path / "doc.md"

    with MarkdownOutput(output_path, pdf_output=True) as writer:
        writer.append_pdf_page(1, "Failed to process page 1: boom", processed=False)
        writer.append_pdf_page(2, "Failed to process page 2: boom", processed=False)
        writer.append_pdf_page(3, "# Three")

    assert output_path.read_text(encoding="utf-8").endswith(
        'Failed to process page 1: boom\n\n<div class="page-break">page 2</div>\n\n'
        'Failed to process page 2: boom\n\n<div class="page-break">page 3</div>\n\n# Three'
    )


def test_only_failed_pages_create_no_file(tmp_path):
    output_path = tmp_path / "doc.md"

    with MarkdownOutput(output_path, pdf_output=True) as writer:
        writer.append_pdf_page(1, "Failed to process page 1: boom", processed=False)
        writer.append_pdf_page(2, "Failed to process page 2: boom", processed=False)

    assert not output_path.exists()


def test_failed_generic_page_before_processed_keeps_separator(tmp_path):
    output_path = tmp_path / "doc.md"

    with MarkdownOutput(output_path) as writer:
        writer.append_page("Failed to process page 1: boom", processed=False)
        writer.append_page("# Two")

    assert output_path.read_text(encoding="utf-8") == (
        "Failed to process page 1: boom\n\n---\n\n# Two"
    )


def test_pages_are_separated_by_rule(tmp_path):
    output_path = tmp_path / "doc.md"

    with MarkdownOutput(output_path) as writer:
        writer.append_page("# One")
        writer.append_page("# Two")
        writer.append_page("# Three")

    assert output_path.read_text(encoding="utf-8") == "# One\n\n---\n\n# Two\n\n---\n\n# Three"


def test_pdf_pages_use_numbered_markers_and_preserve_text(tmp_path):
    from datetime import datetime

    from ocr2md.markdown_output import PDF_PAGE_BREAK_STYLE, render_front_matter

    output_path = tmp_path / "doc.md"
    front_matter = render_front_matter(
        "doc.pdf", "model", datetime(2026, 12, 12, 21, 30, 0)
    )

    with MarkdownOutput(output_path, front_matter, pdf_output=True) as writer:
        writer.append_pdf_page(1, "# One")
        writer.append_pdf_page(2, "Recognized text\n---\ncontinued")
        writer.append_pdf_page(5, "# Five")

    content = output_path.read_text(encoding="utf-8")
    assert content.startswith(front_matter + PDF_PAGE_BREAK_STYLE)
    assert content.count("<style>") == 1
    assert content.count('<div class="page-break">') == 2
    assert (
        '# One\n\n<div class="page-break">page 2</div>\n\n'
        'Recognized text\n---\ncontinued'
        in content
    )
    assert (
        'continued\n\n<div class="page-break">page 5</div>\n\n# Five' in content
    )


def test_pdf_page_marker_is_written_without_recognized_text(tmp_path):
    output_path = tmp_path / "doc.md"

    with MarkdownOutput(output_path, pdf_output=True) as writer:
        writer.append_pdf_page(1, "# One")
        writer.append_pdf_page(2, "")

    content = output_path.read_text(encoding="utf-8")
    assert content.endswith("# One\n\n<div class=\"page-break\">page 2</div>\n\n")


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