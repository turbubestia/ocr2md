"""Unit tests for grounding figure extraction (B3-B8, B11)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from ocr2md.grounding import FigureExtractor


def make_raster(size=(1000, 1000), color=(200, 30, 30)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def load(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def test_extracts_image_and_rewrites_with_description(tmp_path):
    extractor = FigureExtractor(tmp_path / "report.pdf")

    result = extractor.process_page(
        "# Title\n\n![image](80,285,460,545)\nA solar-powered factory.\n\nBody text.",
        make_raster(),
    )

    assert result.warnings == ()
    assert result.text == (
        "# Title\n\n![A solar-powered factory.](report/figure-1.png)\n\nBody text."
    )
    figure = load(tmp_path / "report" / "figure-1.png")
    assert figure.size == (380, 260)


def test_suffix_renames_figure_folder(tmp_path):
    extractor = FigureExtractor(tmp_path / "my document.pdf", suffix="pages 1-3")

    result = extractor.process_page(
        "![image](80,285,460,545)\nA solar-powered factory.", make_raster()
    )

    assert result.text == (
        "![A solar-powered factory.](my%20document%20-%20pages%201-3/figure-1.png)"
    )
    assert load(tmp_path / "my document - pages 1-3" / "figure-1.png").size == (380, 260)
    assert not (tmp_path / "my document").exists()


def test_link_destination_escapes_spaces_and_parentheses(tmp_path):
    extractor = FigureExtractor(tmp_path / "my (draft) doc.pdf", suffix="v 2")

    result = extractor.process_page(
        "![chart](0,0,100,100)\n![image](0,0,100,100)\nAlt.", make_raster()
    )

    escaped = r"my%20\(draft\)%20doc%20-%20v%202"
    assert result.text == (
        f"![]({escaped}/figure-1.png)\n![Alt.]({escaped}/figure-2.png)"
    )
    assert (tmp_path / "my (draft) doc - v 2" / "figure-1.png").exists()
    assert (tmp_path / "my (draft) doc - v 2" / "figure-2.png").exists()


def test_coordinate_mapping_uses_floor_and_ceil(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    extractor.process_page("![image](15,15,985,985)\nAlt.", make_raster(size=(100, 100)))

    # floor(1.5) = 1, ceil(98.5) = 99 -> 98 px (rounding would give 96).
    assert load(tmp_path / "doc" / "figure-1.png").size == (98, 98)


def test_full_range_box_crops_whole_raster(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    extractor.process_page("![image](0,0,1000,1000)\nAlt.", make_raster(size=(64, 48)))

    assert load(tmp_path / "doc" / "figure-1.png").size == (64, 48)


def test_numbering_continues_across_pages(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    extractor.process_page("![image](0,0,100,100)\nOne.", make_raster())
    extractor.process_page("![image](0,0,100,100)\nTwo.", make_raster())

    assert (tmp_path / "doc" / "figure-1.png").exists()
    assert (tmp_path / "doc" / "figure-2.png").exists()


@pytest.mark.parametrize(
    "coords",
    [
        "20,10,20,30",  # degenerate width
        "10,30,20,30",  # degenerate height
        "-5,10,20,30",  # below range
        "10,10,20,1001",  # above range
        "10,10,20",  # wrong arity
        "a,b,c,d",  # non-integer
        "10,10,20,30,40",  # too many values
    ],
)
def test_invalid_box_warns_keeps_placeholder_and_consumes_number(tmp_path, coords):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        f"![image]({coords})\n![image](0,0,100,100)\nGood.", make_raster()
    )

    assert len(result.warnings) == 1
    assert f"![image]({coords})" in result.text
    assert "![Good.](doc/figure-2.png)" in result.text
    assert not (tmp_path / "doc" / "figure-1.png").exists()
    assert (tmp_path / "doc" / "figure-2.png").exists()


def test_whitespace_around_numbers_is_tolerated(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page("![image]( 0 , 0 , 100 , 100 )\nAlt.", make_raster())

    assert result.warnings == ()
    assert "![Alt.](doc/figure-1.png)" in result.text


def test_chart_extracts_figure_and_drops_table(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        "![chart](101,84,818,270) <table>\n"
        "  <thead>\n"
        "    <tr><th>RLC entry (1,1)</th></tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr><td>-10⁻¹</td></tr>\n"
        "  </tbody>\n"
        "</table>\n\nBody text.",
        make_raster(),
    )

    assert result.warnings == ()
    assert result.text == "![](doc/figure-1.png)\n\nBody text."
    assert load(tmp_path / "doc" / "figure-1.png").size == (717, 186)


def test_chart_drops_single_line_table(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        "![chart](0,0,100,100) <table><tr><td>1</td></tr></table>\nBody text.",
        make_raster(),
    )

    assert result.text == "![](doc/figure-1.png)\nBody text."


def test_chart_keeps_text_before_table(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        "![chart](0,0,100,100) Fig. 2: Voltage vs. time. <table>\n"
        "<tr><td>1</td></tr>\n</table>\nBody text.",
        make_raster(),
    )

    assert result.text == (
        "![](doc/figure-1.png)\nFig. 2: Voltage vs. time.\nBody text."
    )


def test_chart_keeps_non_table_remainder(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        "![chart](0,0,100,100) A caption, not a table.\nBody text.",
        make_raster(),
    )

    assert result.text == (
        "![](doc/figure-1.png)\nA caption, not a table.\nBody text."
    )


def test_chart_keeps_unclosed_table(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        "![chart](0,0,100,100) <table>\n<tr><td>1</td></tr>\nBody text.",
        make_raster(),
    )

    assert result.text == (
        "![](doc/figure-1.png)\n<table>\n<tr><td>1</td></tr>\nBody text."
    )


def test_chart_table_matching_is_case_insensitive(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        "![chart](0,0,100,100) <TABLE>\n<tr><td>1</td></tr>\n</TABLE>\nBody text.",
        make_raster(),
    )

    assert result.text == "![](doc/figure-1.png)\nBody text."


def test_chart_keeps_second_table_after_first_close(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        "![chart](0,0,100,100) <table>\n<tr><td>1</td></tr>\n</table>\n"
        "<table><tr><td>2</td></tr></table>",
        make_raster(),
    )

    assert result.text == (
        "![](doc/figure-1.png)\n<table><tr><td>2</td></tr></table>"
    )


def test_chart_keep_labels_keeps_table(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf", keep_labels=True)

    result = extractor.process_page(
        "![chart](0,0,100,100) <table>\n<tr><td>1</td></tr>\n</table>",
        make_raster(),
    )

    assert result.text == (
        "![](doc/figure-1.png)\n<table>\n<tr><td>1</td></tr>\n</table>"
    )


def test_chart_shares_numbering_with_images(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    extractor.process_page(
        "![image](0,0,100,100) First.\n\n![chart](0,0,100,100) <table></table>",
        make_raster(),
    )

    assert (tmp_path / "doc" / "figure-1.png").exists()
    assert (tmp_path / "doc" / "figure-2.png").exists()


def test_chart_with_empty_remainder_drops_following_table(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        "![chart](0,0,100,100)\n<table></table>", make_raster()
    )

    assert result.text == "![](doc/figure-1.png)"


def test_chart_with_empty_remainder_drops_multiline_following_table(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        "![chart](0,0,100,100)\n<table>\n<tr><td>1</td></tr>\n</table>\nBody text.",
        make_raster(),
    )

    assert result.text == "![](doc/figure-1.png)\nBody text."


def test_chart_with_empty_remainder_keeps_unclosed_following_table(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        "![chart](0,0,100,100)\n<table>\n<tr><td>1</td></tr>",
        make_raster(),
    )

    assert result.text == "![](doc/figure-1.png)\n<table>\n<tr><td>1</td></tr>"


def test_chart_invalid_box_warns_and_keeps_placeholder(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        "![chart](20,10,20,30) <table></table>", make_raster()
    )

    assert len(result.warnings) == 1
    assert "![chart](20,10,20,30) <table></table>" in result.text
    assert not (tmp_path / "doc").exists()


def test_chart_plus_continuation_is_not_extracted(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf", keep_labels=True)

    result = extractor.process_page(
        "![chart+](0,0,100,100) Continuation.", make_raster()
    )

    assert result.text == "![chart+](0,0,100,100) Continuation."
    assert not (tmp_path / "doc").exists()


def test_non_image_labels_and_continuations_are_verbatim(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf", keep_labels=True)
    text = (
        "![title](80,70,920,140)\n# Company report 2025\n\n"
        "![table](540,285,920,545)\n<table></table>\n\n"
        "![image+](0,0,100,100)\nContinuation.\n\n"
        "![image](0,0,100,100)\nReal figure."
    )

    result = extractor.process_page(text, make_raster())

    assert result.warnings == ()
    assert "![title](80,70,920,140)" in result.text
    assert "![table](540,285,920,545)" in result.text
    assert "![image+](0,0,100,100)" in result.text
    assert "![Real figure.](doc/figure-1.png)" in result.text
    assert not (tmp_path / "doc" / "figure-2.png").exists()


def test_embedded_placeholder_is_not_recognized(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        "Some text ![image](0,0,100,100)\nAlt.", make_raster()
    )

    assert result.text == "Some text ![image](0,0,100,100)\nAlt."
    assert not (tmp_path / "doc").exists()


def test_same_line_remainder_becomes_alt_text(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        "![image](239,237,741,263) Block diagram showing input u(t).\n\nBody text.",
        make_raster(),
    )

    assert result.warnings == ()
    assert result.text == (
        "![Block diagram showing input u(t).](doc/figure-1.png)\n\nBody text."
    )
    assert (tmp_path / "doc" / "figure-1.png").exists()


def test_same_line_remainder_takes_precedence_over_next_line(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        "![image](0,0,100,100) Same-line alt.\nNext line stays.", make_raster()
    )

    assert result.text == "![Same-line alt.](doc/figure-1.png)\nNext line stays."


def test_label_matching_is_case_sensitive(tmp_path):
    # "Image" is not the "image" label: no figure is extracted in either mode.
    stripped = FigureExtractor(tmp_path / "doc.pdf").process_page(
        "![Image](0,0,100,100)\nAlt.", make_raster()
    )
    assert stripped.text == "Alt."
    kept = FigureExtractor(tmp_path / "doc.pdf", keep_labels=True).process_page(
        "![Image](0,0,100,100)\nAlt.", make_raster()
    )
    assert kept.text == "![Image](0,0,100,100)\nAlt."
    assert not (tmp_path / "doc").exists()


def test_alt_text_empty_when_placeholder_is_last_line(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page("![image](0,0,100,100)", make_raster())

    assert result.text == "![](doc/figure-1.png)"


def test_alt_text_empty_and_blank_line_retained(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page("![image](0,0,100,100)\n\nBody.", make_raster())

    assert result.text == "![](doc/figure-1.png)\n\nBody."


def test_alt_text_empty_when_next_line_is_placeholder(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf", keep_labels=True)

    result = extractor.process_page(
        "![image](0,0,100,100)\n![caption](0,0,50,50)\nA caption.",
        make_raster(),
    )

    assert result.text == "![](doc/figure-1.png)\n![caption](0,0,50,50)\nA caption."


def test_no_image_placeholders_creates_no_folder(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page("![text](0,0,100,100)\nHello.", make_raster())

    assert result.text == "Hello."
    assert not (tmp_path / "doc").exists()


def test_existing_figure_is_overwritten(tmp_path):
    folder = tmp_path / "doc"
    folder.mkdir()
    stale = folder / "figure-1.png"
    Image.new("RGB", (1, 1), (0, 0, 0)).save(stale, format="PNG")

    FigureExtractor(tmp_path / "doc.pdf").process_page(
        "![image](0,0,100,100)\nAlt.", make_raster()
    )

    assert load(stale).size == (100, 100)


def test_strip_mode_removes_label_prefixes_and_drops_empty_lines(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        "![title](217,118,714,159) arXiv:2003.08711v2 [math.DS] 22 Sep 2020\n\n"
        "![text](218,190,506,203) D.S. Karachalios\n\n"
        "![list](234,407,762,692)\n- Section 2 contains...\n\n"
        "![image](0,0,100,100) A figure.\n\n"
        "![caption](218,272,557,283) Fig. 1 Mathematical formalism.",
        make_raster(),
    )

    assert result.warnings == ()
    assert result.text == (
        "arXiv:2003.08711v2 [math.DS] 22 Sep 2020\n\n"
        "D.S. Karachalios\n\n"
        "- Section 2 contains...\n\n"
        "![A figure.](doc/figure-1.png)\n\n"
        "Fig. 1 Mathematical formalism."
    )
    assert "![list]" not in result.text


def test_keep_labels_mode_preserves_all_placeholders(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf", keep_labels=True)

    result = extractor.process_page(
        "![title](217,118,714,159) arXiv:2003.08711v2\n\n"
        "![list](234,407,762,692)\n- Section 2 contains...\n\n"
        "![image](0,0,100,100) A figure.",
        make_raster(),
    )

    assert result.text == (
        "![title](217,118,714,159) arXiv:2003.08711v2\n\n"
        "![list](234,407,762,692)\n- Section 2 contains...\n\n"
        "![A figure.](doc/figure-1.png)"
    )


def test_strip_mode_strips_image_plus_continuations(tmp_path):
    extractor = FigureExtractor(tmp_path / "doc.pdf")

    result = extractor.process_page(
        "![image+](0,0,100,100) Continuation text.", make_raster()
    )

    assert result.text == "Continuation text."
    assert not (tmp_path / "doc").exists()


def test_write_failure_warns_and_keeps_placeholder(tmp_path, monkeypatch):
    extractor = FigureExtractor(tmp_path / "doc.pdf")
    monkeypatch.setattr(
        Path, "mkdir", lambda self, *args, **kwargs: (_ for _ in ()).throw(OSError("denied"))
    )

    result = extractor.process_page("![image](0,0,100,100)\nAlt.", make_raster())

    assert len(result.warnings) == 1
    assert "![image](0,0,100,100)" in result.text
    assert "Alt." in result.text
