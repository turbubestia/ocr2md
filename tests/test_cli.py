"""End-to-end CLI tests (R1–R8) with the OCR server mocked at HTTP level."""

from __future__ import annotations

import base64
import io
import json
import re
import threading
import time
from pathlib import Path

import httpx2
import pytest
import pypdfium2
from PIL import Image

from conftest import (
    chat_completion,
    image_dimensions,
    install_mock_server,
    make_pdf,
    make_pdf_corpus,
    request_body,
    sequence_handler,
)
from ocr2md.cli import main
from ocr2md.ocr_client import OCRClient
from ocr2md.pdf_source import PdfSource, RasterError

PROGRESS_PATTERN = re.compile(r".+ \[[-#]+\] \d+/\d+")


def make_png(path, mode="RGB", size=(64, 64), color=(200, 30, 30)):
    image = Image.new(mode, size, color)
    image.save(path, format="PNG")
    return path


def run(main_args):
    return main([str(arg) for arg in main_args])


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    """Keep tests off the real ~/.config/ocr2md/settings.json."""
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path / "home")


@pytest.fixture(autouse=True)
def no_retry_sleep(monkeypatch):
    """Skip the real 5-second retry waits in CLI tests."""
    original_init = OCRClient.__init__

    def init_without_sleep(self, *args, **kwargs):
        kwargs.setdefault("sleep", lambda _seconds: None)
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(OCRClient, "__init__", init_without_sleep)


@pytest.fixture(autouse=True)
def default_suffix_answer(monkeypatch):
    """Answer the --pages suffix prompt with an empty (no-suffix) answer."""
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))


def settings_file(tmp_path):
    return tmp_path / "home" / ".config" / "ocr2md" / "settings.json"


# --- R1: single-file CLI contract -------------------------------------------------


def test_no_arguments_is_usage_error(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main([])
    assert exc_info.value.code != 0
    assert "usage" in capsys.readouterr().err


def test_too_many_arguments_is_usage_error(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["a.png", "b.png"])
    assert exc_info.value.code != 0
    assert "usage" in capsys.readouterr().err


def test_version_flag_prints_version_and_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    assert "ocr2md" in capsys.readouterr().out


def test_nonexistent_file(capsys, tmp_path):
    exit_code = run([tmp_path / "missing.pdf"])
    assert exit_code != 0
    assert "file not found" in capsys.readouterr().err


def test_unsupported_extension(capsys, tmp_path):
    stray = tmp_path / "notes.txt"
    stray.write_text("hello")
    exit_code = run([stray])
    assert exit_code != 0
    assert "unsupported file type" in capsys.readouterr().err


def test_no_extension(capsys, tmp_path):
    stray = tmp_path / "README"
    stray.write_text("hello")
    exit_code = run([stray])
    assert exit_code != 0
    assert "unsupported file type" in capsys.readouterr().err


# --- R2: extension classification -------------------------------------------------


@pytest.mark.parametrize("name", ["scan.jpg", "scan.jpeg", "scan.PNG", "Scan.JpEg"])
def test_image_extensions_case_insensitive(monkeypatch, tmp_path, name):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Image"))
    source = make_png(tmp_path / name)

    assert run([source]) == 0
    assert (tmp_path / (source.stem + " - ocr.md")).read_text(
        encoding="utf-8"
    ).endswith("# Image")


def test_pdf_extension_case_insensitive(monkeypatch, tmp_path):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Pdf"))
    pdf_path = tmp_path / "DOC.Pdf"
    make_pdf(pdf_path, [(612, 792)])

    assert run([pdf_path]) == 0
    assert (tmp_path / "DOC - ocr.md").read_text(encoding="utf-8").endswith("# Pdf")


# --- R3: output location and overwrite --------------------------------------------


def test_output_is_written_beside_input_and_overwrites(monkeypatch, tmp_path):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Fresh"))
    nested = tmp_path / "sub"
    nested.mkdir()
    source = make_png(nested / "scan.png")
    output = nested / "scan - ocr.md"
    output.write_text("STALE", encoding="utf-8")

    assert run([source]) == 0
    assert output.read_text(encoding="utf-8").endswith("# Fresh")


# --- R4: image conversion ---------------------------------------------------------


def test_image_request_carries_only_image_to_fixed_server(monkeypatch, tmp_path):
    captured = install_mock_server(monkeypatch, lambda req: chat_completion("# Title"))
    source = make_png(tmp_path / "scan.png")

    assert run(["--no-bbox", source]) == 0

    request = captured[0]
    assert str(request.url).startswith("http://127.0.0.1:8080")
    body = request_body(request)
    assert body["model"] == "LightOnOCR-3-0.8B"
    assert [part["type"] for part in body["messages"][0]["content"]] == ["image_url"]


def test_image_empty_response_warns_but_succeeds_with_empty_md(monkeypatch, tmp_path, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion(""))
    source = make_png(tmp_path / "scan.png")

    assert run([source]) == 0

    output = tmp_path / "scan - ocr.md"
    assert output.exists()
    content = output.read_text(encoding="utf-8")
    assert content.endswith("---\n\n")
    assert "<style>" not in content
    assert '<div class="page-break">' not in content
    captured = capsys.readouterr()
    assert "warning" in captured.err
    assert captured.out == (
        "OCR server: http://127.0.0.1:8080\nOCR model: LightOnOCR-3-0.8B\n"
    )


def test_image_alpha_channel_is_composited_to_rgb(monkeypatch, tmp_path):
    captured = install_mock_server(monkeypatch, lambda req: chat_completion("# Alpha"))
    source = make_png(tmp_path / "alpha.png", mode="RGBA", color=(255, 0, 0, 0))

    assert run([source]) == 0

    body = request_body(captured[0])
    url = body["messages"][0]["content"][0]["image_url"]["url"]
    raster = base64.b64decode(url.split(",", 1)[1])
    with Image.open(io.BytesIO(raster)) as image:
        assert image.mode == "RGB"
        assert image.getpixel((0, 0)) == (255, 255, 255)


# --- R7: unreachable server / API failure -----------------------------------------


def test_unreachable_server_names_base_url_and_exits_nonzero(monkeypatch, tmp_path, capsys):
    def handler(request):
        raise httpx2.ConnectError("Connection refused")

    install_mock_server(monkeypatch, handler)
    source = make_png(tmp_path / "scan.png")

    assert run([source]) != 0
    captured = capsys.readouterr()
    assert "http://127.0.0.1:8080" in captured.err
    assert "OCR server: http://127.0.0.1:8080" in captured.out


# --- R5/R6/R8: PDF conversion, partial output, progress ---------------------------


def test_pdf_converts_pages_in_order_with_markers_and_progress(monkeypatch, tmp_path, capsys):
    # Distinct page sizes route responses per page deterministically.
    texts = {(1275, 1651): "# One", (834, 625): "# Two", (625, 834): "# Three"}
    install_mock_server(
        monkeypatch, lambda req: chat_completion(texts[image_dimensions(req)])
    )
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792), (400, 300), (300, 400)])

    assert run([pdf_path]) == 0

    output = tmp_path / "doc - ocr.md"
    content = output.read_text(encoding="utf-8")
    assert content.endswith(
        '# One\n\n<div class="page-break">page 2</div>\n\n'
        '# Two\n\n<div class="page-break">page 3</div>\n\n# Three'
    )
    assert content.startswith("---\n")
    assert content.count("<style>") == 1
    assert "source: doc.pdf" in content
    assert "model: LightOnOCR-3-0.8B" in content
    assert "converted: " in content

    captured = capsys.readouterr()
    assert captured.out == (
        "OCR server: http://127.0.0.1:8080\nOCR model: LightOnOCR-3-0.8B\n"
    )
    assert PROGRESS_PATTERN.search(captured.err), captured.err
    assert re.search(r"\b3/3\b", captured.err)


def test_pdf_mid_run_api_error_writes_error_line_and_continues(monkeypatch, tmp_path, capsys):
    def handler(request):
        if image_dimensions(request) == (834, 625):  # page 2
            raise httpx2.ConnectError("Connection refused")
        return chat_completion("# One" if image_dimensions(request) == (1275, 1651) else "# Three")

    captured = install_mock_server(monkeypatch, handler)
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792), (400, 300), (300, 400)])

    assert run([pdf_path]) == 0  # partial, not failed: pages 1 and 3 processed

    assert len(captured) == 3  # every page attempted despite the page-2 abort
    content = (tmp_path / "doc - ocr.md").read_text(encoding="utf-8")
    assert content.startswith("---\n")
    assert '# One\n\n<div class="page-break">page 2</div>\n\n' in content
    assert "Failed to process page 2: cannot reach the OCR server" in content
    assert content.endswith('<div class="page-break">page 3</div>\n\n# Three')
    assert "http://127.0.0.1:8080" in capsys.readouterr().err


def test_pdf_raster_failure_warns_skips_and_continues(monkeypatch, tmp_path, capsys):
    texts = {(1275, 1651): "# One", (625, 834): "# Three"}
    install_mock_server(
        monkeypatch, lambda req: chat_completion(texts[image_dimensions(req)])
    )
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792), (400, 300), (300, 400)])

    real_render = PdfSource.render_page

    def flaky_render(self, index):
        if index == 1:
            raise RasterError("page 2: synthetic raster failure")
        return real_render(self, index)

    monkeypatch.setattr(PdfSource, "render_page", flaky_render)

    assert run([pdf_path]) == 0

    assert (tmp_path / "doc - ocr.md").read_text(encoding="utf-8").endswith(
        '# One\n\n<div class="page-break">page 2</div>\n\n'
        'Failed to process page 2: page 2: synthetic raster failure\n\n'
        '<div class="page-break">page 3</div>\n\n# Three'
    )
    captured = capsys.readouterr()
    assert "page 2" in captured.err
    assert "synthetic raster failure" in captured.err
    assert captured.out == (
        "OCR server: http://127.0.0.1:8080\nOCR model: LightOnOCR-3-0.8B\n"
    )


def test_pdf_empty_page_response_warns_and_continues(monkeypatch, tmp_path, capsys):
    texts = {(1275, 1651): "# One", (834, 625): "", (625, 834): "# Three"}
    install_mock_server(
        monkeypatch, lambda req: chat_completion(texts[image_dimensions(req)])
    )
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792), (400, 300), (300, 400)])

    assert run([pdf_path]) == 0

    assert (tmp_path / "doc - ocr.md").read_text(encoding="utf-8").endswith(
        '# One\n\n<div class="page-break">page 2</div>\n\n\n\n'
        '<div class="page-break">page 3</div>\n\n# Three'
    )
    assert "page 2" in capsys.readouterr().err


# --- R7: encrypted and zero-page PDFs ----------------------------------------------


def test_encrypted_pdf_fails_without_output(monkeypatch, tmp_path, capsys):
    def raiser(*args, **kwargs):
        raise pypdfium2.PdfiumError(
            "Failed to load document (PDFium: Incorrect password error).",
            err_code=4,
        )

    monkeypatch.setattr(pypdfium2, "PdfDocument", raiser)
    pdf_path = tmp_path / "locked.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 fake encrypted content")

    assert run([pdf_path]) != 0
    assert "encrypted" in capsys.readouterr().err
    assert not (tmp_path / "locked - ocr.md").exists()


def test_zero_page_pdf_fails_without_output(tmp_path, capsys):
    pdf_path = tmp_path / "empty.pdf"
    make_pdf(pdf_path, [])

    assert run([pdf_path]) != 0
    assert "no pages" in capsys.readouterr().err
    assert not (tmp_path / "empty - ocr.md").exists()


# --- --pages: page selection ----------------------------------------------------------


def test_pages_subset_converts_only_selected_pages(monkeypatch, tmp_path, capsys):
    texts = {(1275, 1651): "# One", (625, 834): "# Three"}
    captured = install_mock_server(
        monkeypatch, lambda req: chat_completion(texts[image_dimensions(req)])
    )
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792), (400, 300), (300, 400)])

    assert run(["--pages", "1,3", pdf_path]) == 0

    assert len(captured) == 2  # page 2 never requested
    content = (tmp_path / "doc - ocr.md").read_text(encoding="utf-8")
    assert content.endswith(
        '# One\n\n<div class="page-break">page 3</div>\n\n# Three'
    )
    assert "pages: 1,3" in content
    assert re.search(r"\b2/2\b", capsys.readouterr().err)


def test_pages_range_converts_only_range(monkeypatch, tmp_path):
    texts = {(834, 625): "# Two", (625, 834): "# Three"}
    captured = install_mock_server(
        monkeypatch, lambda req: chat_completion(texts[image_dimensions(req)])
    )
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792), (400, 300), (300, 400), (200, 200)])

    assert run(["--pages", "2-3", pdf_path]) == 0

    assert len(captured) == 2
    assert (tmp_path / "doc - ocr.md").read_text(encoding="utf-8").endswith(
        '# Two\n\n<div class="page-break">page 3</div>\n\n# Three'
    )


def test_pages_unsorted_input_converts_in_document_order(monkeypatch, tmp_path):
    texts = {(1275, 1651): "# One", (625, 834): "# Three"}
    install_mock_server(
        monkeypatch, lambda req: chat_completion(texts[image_dimensions(req)])
    )
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792), (400, 300), (300, 400)])

    assert run(["--pages", "3,1", pdf_path]) == 0

    assert (tmp_path / "doc - ocr.md").read_text(encoding="utf-8").endswith(
        '# One\n\n<div class="page-break">page 3</div>\n\n# Three'
    )


def test_pages_front_matter_records_canonical_selection(monkeypatch, tmp_path):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 5)

    assert run(["--pages", "3,1-2", pdf_path]) == 0

    assert "pages: 1-3" in (tmp_path / "doc - ocr.md").read_text(encoding="utf-8")


def test_pages_pattern_discovering_single_pdf_converts(monkeypatch, tmp_path):
    install_mock_server(monkeypatch, lambda req: chat_completion("# One"))
    make_pdf(tmp_path / "only.pdf", [(612, 792)] * 2)

    assert run(["--pages", "1", str(tmp_path / "only*.pdf")]) == 0

    assert (tmp_path / "only - ocr.md").read_text(encoding="utf-8").endswith("# One")


@pytest.mark.parametrize("spec", ["", "a", "0", "10-7", "7-", "-10", "1,,2"])
def test_pages_invalid_syntax_rejected_without_conversion(spec, tmp_path, capsys):
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 3)

    exit_code = run(["--pages", spec, pdf_path])

    assert exit_code != 0
    assert capsys.readouterr().out == ""
    assert not (tmp_path / "doc - ocr.md").exists()


def test_pages_out_of_range_aborts_without_output(monkeypatch, tmp_path, capsys):
    captured = install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 3)

    exit_code = run(["--pages", "1,4", pdf_path])

    assert exit_code != 0
    assert "page 4" in capsys.readouterr().err
    assert capsys.readouterr().out == ""
    assert captured == []  # no OCR request issued
    assert not (tmp_path / "doc - ocr.md").exists()


def test_pages_out_of_range_leaves_pre_existing_output_untouched(tmp_path):
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 3)
    output = tmp_path / "doc - ocr.md"
    output.write_text("STALE", encoding="utf-8")

    assert run(["--pages", "99", pdf_path]) != 0

    assert output.read_text(encoding="utf-8") == "STALE"


def test_pages_rejected_for_multiple_files(monkeypatch, tmp_path, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    make_pdf_corpus(tmp_path, ["doc-a", "doc-b"])

    exit_code = run(["--pages", "1", str(tmp_path / "doc-*.pdf")])

    assert exit_code != 0
    assert "--pages" in capsys.readouterr().err
    assert not (tmp_path / "doc-a - ocr.md").exists()
    assert not (tmp_path / "doc-b - ocr.md").exists()


def test_pages_rejected_for_image(tmp_path, capsys):
    source = make_png(tmp_path / "scan.png")

    exit_code = run(["--pages", "1", source])

    assert exit_code != 0
    assert "--pages" in capsys.readouterr().err
    assert not (tmp_path / "scan - ocr.md").exists()


def test_pages_missing_file_reports_file_not_found(tmp_path, capsys):
    exit_code = run(["--pages", "1", tmp_path / "missing.pdf"])

    assert exit_code != 0
    assert "file not found" in capsys.readouterr().err


# --- -s/--suffix and --no-suffix ---------------------------------------------------


def test_suffix_renames_output_and_figure_folder(monkeypatch, tmp_path):
    install_mock_server(
        monkeypatch, lambda req: chat_completion("![image](0,0,100,100)\nAlt.")
    )
    pdf_path = tmp_path / "my document.pdf"
    make_pdf(pdf_path, [(612, 792)] * 3)

    assert run(["--bbox", "--pages", "2", "-s", "pages 2", pdf_path]) == 0

    content = (tmp_path / "my document - pages 2 - ocr.md").read_text(
        encoding="utf-8"
    )
    assert "pages: 2" in content
    assert "![Alt.](my%20document%20-%20pages%202/figure-1.png)" in content
    assert (tmp_path / "my document - pages 2" / "figure-1.png").exists()
    assert not (tmp_path / "my document - ocr.md").exists()
    assert not (tmp_path / "my document").exists()


def test_suffix_without_pages_renames_output(monkeypatch, tmp_path):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    source = make_png(tmp_path / "scan.png")

    assert run(["--suffix", "v2", source]) == 0

    assert (tmp_path / "scan - v2 - ocr.md").read_text(encoding="utf-8").endswith(
        "# Doc"
    )
    assert not (tmp_path / "scan - ocr.md").exists()


def test_suffix_applies_to_every_file_in_pattern(monkeypatch, tmp_path):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    make_pdf_corpus(tmp_path, ["doc-a", "doc-b"])

    assert run(["-s", "batch", str(tmp_path / "doc-*.pdf")]) == 0

    for stem in ["doc-a", "doc-b"]:
        assert (tmp_path / f"{stem} - batch - ocr.md").exists()
        assert not (tmp_path / f"{stem} - ocr.md").exists()


def test_no_suffix_with_pages_uses_default_name(monkeypatch, tmp_path, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 3)

    assert run(["--pages", "1", "--no-suffix", pdf_path]) == 0

    assert (tmp_path / "doc - ocr.md").read_text(encoding="utf-8").endswith("# Doc")
    assert "Output suffix" not in capsys.readouterr().err


def test_pages_prompts_for_suffix(monkeypatch, tmp_path, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 3)
    monkeypatch.setattr("sys.stdin", io.StringIO("pages 1-2\n"))

    assert run(["--pages", "1-2", pdf_path]) == 0

    assert (tmp_path / "doc - pages 1-2 - ocr.md").read_text(
        encoding="utf-8"
    ).endswith("# Doc")
    assert not (tmp_path / "doc - ocr.md").exists()
    assert "Output suffix" in capsys.readouterr().err


def test_pages_prompt_empty_answer_uses_default_name(monkeypatch, tmp_path):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 3)
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))

    assert run(["--pages", "1", pdf_path]) == 0

    assert (tmp_path / "doc - ocr.md").read_text(encoding="utf-8").endswith("# Doc")


def test_pages_prompt_eof_aborts_without_conversion(monkeypatch, tmp_path, capsys):
    captured = install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 3)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))

    exit_code = run(["--pages", "1", pdf_path])

    assert exit_code != 0
    assert "--no-suffix" in capsys.readouterr().err
    assert captured == []
    assert not (tmp_path / "doc - ocr.md").exists()


def test_suffix_and_no_suffix_are_mutually_exclusive(tmp_path, capsys):
    source = make_png(tmp_path / "scan.png")

    with pytest.raises(SystemExit) as exc_info:
        run(["-s", "v2", "--no-suffix", source])

    assert exc_info.value.code != 0
    assert "not allowed with argument" in capsys.readouterr().err


def test_suffix_without_pages_does_not_prompt(monkeypatch, tmp_path, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    source = make_png(tmp_path / "scan.png")
    monkeypatch.setattr("sys.stdin", io.StringIO(""))

    assert run(["-s", "v2", source]) == 0

    assert "Output suffix" not in capsys.readouterr().err


# --- M1/M2: -j flag and pattern mode --------------------------------------------------


def test_jobs_below_one_is_rejected(capsys, tmp_path):
    source = make_png(tmp_path / "scan.png")

    exit_code = run(["-j", "0", source])

    assert exit_code != 0
    assert "-j/--jobs must be at least 1" in capsys.readouterr().err


def test_jobs_non_integer_is_usage_error(capsys, tmp_path):
    source = make_png(tmp_path / "scan.png")

    with pytest.raises(SystemExit) as exc_info:
        main(["-j", "abc", str(source)])

    assert exc_info.value.code != 0


def test_pattern_converts_all_matches(monkeypatch, tmp_path, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    make_pdf_corpus(tmp_path, ["doc-a", "doc-b", "doc-c"])

    exit_code = run([str(tmp_path / "doc-*.pdf")])

    assert exit_code == 0
    for stem in ["doc-a", "doc-b", "doc-c"]:
        assert (tmp_path / f"{stem} - ocr.md").read_text(
            encoding="utf-8"
        ).endswith("# Doc")
    captured = capsys.readouterr()
    assert captured.out == (
        "OCR server: http://127.0.0.1:8080\nOCR model: LightOnOCR-3-0.8B\n"
    )
    assert "summary:" not in captured.err  # clean run stays silent (M8)


def test_pattern_matching_single_file_still_converts(monkeypatch, tmp_path, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion("# One"))
    make_pdf(tmp_path / "only.pdf", [(612, 792)])

    exit_code = run([str(tmp_path / "only*.pdf")])

    assert exit_code == 0
    assert (tmp_path / "only - ocr.md").read_text(encoding="utf-8").endswith("# One")


def test_pattern_with_directory_prefix_only_matches_that_directory(
    monkeypatch, tmp_path, capsys
):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Sub"))
    sub = tmp_path / "sub"
    sub.mkdir()
    make_pdf(sub / "doc-a.pdf", [(612, 792)])
    make_pdf(tmp_path / "doc-b.pdf", [(612, 792)])  # must not match

    exit_code = run([str(sub / "doc*.pdf")])

    assert exit_code == 0
    assert (sub / "doc-a - ocr.md").read_text(encoding="utf-8").endswith("# Sub")
    assert not (tmp_path / "doc-b - ocr.md").exists()


def test_pattern_ignores_unsupported_extensions(monkeypatch, tmp_path, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    make_pdf(tmp_path / "doc-a.pdf", [(612, 792)])
    (tmp_path / "notes.txt").write_text("ignored")

    exit_code = run([str(tmp_path / "*")])

    assert exit_code == 0
    assert (tmp_path / "doc-a - ocr.md").exists()


def test_zero_matches_is_error_without_output(tmp_path, capsys):
    make_png(tmp_path / "scan.png")

    exit_code = run([str(tmp_path / "nomatch*.pdf")])

    assert exit_code != 0
    assert "no files match pattern" in capsys.readouterr().err
    assert not (tmp_path / "scan - ocr.md").exists()


def test_jobs_flag_functional(monkeypatch, tmp_path, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    for stem in ["doc-a", "doc-b", "doc-c", "doc-d"]:
        make_png(tmp_path / f"{stem}.png")

    exit_code = run(["-j", "2", str(tmp_path / "doc-*.png")])

    assert exit_code == 0
    for stem in ["doc-a", "doc-b", "doc-c", "doc-d"]:
        assert (tmp_path / f"{stem} - ocr.md").exists()


def test_jobs_bounds_concurrent_pages_within_one_document(monkeypatch, tmp_path):
    lock = threading.Lock()
    state = {"in_flight": 0, "max_in_flight": 0}

    def handler(request):
        with lock:
            state["in_flight"] += 1
            state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
        time.sleep(0.05)
        with lock:
            state["in_flight"] -= 1
        return chat_completion("# Page")

    install_mock_server(monkeypatch, handler)
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 10)

    assert run(["-j", "4", pdf_path]) == 0

    assert state["max_in_flight"] == 4  # pages, not documents, fill the pool


def test_jobs_one_serializes_pages(monkeypatch, tmp_path):
    lock = threading.Lock()
    state = {"in_flight": 0, "max_in_flight": 0}

    def handler(request):
        with lock:
            state["in_flight"] += 1
            state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
        time.sleep(0.02)
        with lock:
            state["in_flight"] -= 1
        return chat_completion("# Page")

    install_mock_server(monkeypatch, handler)
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 4)

    assert run(["-j", "1", pdf_path]) == 0

    assert state["max_in_flight"] == 1


def test_short_documents_do_not_starve_the_pool(monkeypatch, tmp_path):
    lock = threading.Lock()
    state = {"in_flight": 0, "max_in_flight": 0}

    def handler(request):
        with lock:
            state["in_flight"] += 1
            state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
        time.sleep(0.05)
        with lock:
            state["in_flight"] -= 1
        return chat_completion("# Page")

    install_mock_server(monkeypatch, handler)
    for stem in ["doc-a", "doc-b", "doc-c"]:
        make_pdf(tmp_path / f"{stem}.pdf", [(612, 792)])
    make_pdf(tmp_path / "doc-d.pdf", [(612, 792)] * 10)

    assert run(["-j", "4", str(tmp_path / "doc-*.pdf")]) == 0

    assert state["max_in_flight"] == 4


def test_out_of_order_completion_still_writes_pages_in_order(monkeypatch, tmp_path):
    # Page 1 is slow, page 2 fast: completion order must not leak into output.
    def handler(request):
        if image_dimensions(request) == (1275, 1651):
            time.sleep(0.15)
            return chat_completion("# One")
        return chat_completion("# Two")

    install_mock_server(monkeypatch, handler)
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792), (400, 300)])

    assert run(["-j", "2", pdf_path]) == 0

    assert (tmp_path / "doc - ocr.md").read_text(encoding="utf-8").endswith(
        '# One\n\n<div class="page-break">page 2</div>\n\n# Two'
    )


def test_all_pages_aborting_fails_document_without_output(monkeypatch, tmp_path, capsys):
    def handler(request):
        raise httpx2.ConnectError("Connection refused")

    install_mock_server(monkeypatch, handler)
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 3)
    output = tmp_path / "doc - ocr.md"
    output.write_text("STALE", encoding="utf-8")

    assert run([pdf_path]) != 0

    assert output.read_text(encoding="utf-8") == "STALE"
    assert "doc.pdf" in capsys.readouterr().err


def test_all_pages_raster_failing_fails_document_without_output(monkeypatch, tmp_path):
    def broken_render(self, index):
        raise RasterError(f"page {index + 1}: synthetic raster failure")

    monkeypatch.setattr(PdfSource, "render_page", broken_render)
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 2)

    assert run([pdf_path]) != 0

    assert not (tmp_path / "doc - ocr.md").exists()


def test_image_abort_creates_no_output(monkeypatch, tmp_path):
    def handler(request):
        raise httpx2.ConnectError("Connection refused")

    install_mock_server(monkeypatch, handler)
    source = make_png(tmp_path / "scan.png")

    assert run([source]) != 0

    assert not (tmp_path / "scan - ocr.md").exists()


# --- M5: failure isolation -------------------------------------------------------------


def test_one_document_fails_others_continue(monkeypatch, tmp_path, capsys):
    # Distinguishable image sizes route responses per document deterministically.
    make_png(tmp_path / "scan-a.png", size=(64, 64))
    make_png(tmp_path / "scan-b.png", size=(32, 32))

    def handler(request):
        if image_dimensions(request) == (32, 32):
            raise httpx2.ConnectError("Connection refused")
        return chat_completion("# A")

    install_mock_server(monkeypatch, handler)

    exit_code = run([str(tmp_path / "scan-*.png")])

    # The failed document is isolated; the healthy one completes (M5).
    assert exit_code != 0
    assert (tmp_path / "scan-a - ocr.md").read_text(encoding="utf-8").endswith("# A")
    assert not (tmp_path / "scan-b - ocr.md").exists()  # output only created on success
    captured = capsys.readouterr()
    assert captured.out == (
        "OCR server: http://127.0.0.1:8080\nOCR model: LightOnOCR-3-0.8B\n"
    )
    assert "scan-b.png" in captured.err
    assert "http://127.0.0.1:8080" in captured.err


def test_failed_pdf_keeps_partial_pages_while_sibling_completes(
    monkeypatch, tmp_path, capsys
):
    # doc-a fails at page 2 (400x300); doc-b is healthy (200x200).
    make_pdf(tmp_path / "doc-a.pdf", [(612, 792), (400, 300), (300, 400)])
    make_pdf(tmp_path / "doc-b.pdf", [(200, 200)] * 2)

    def handler(request):
        dimensions = image_dimensions(request)
        if dimensions == (834, 625):
            raise httpx2.ConnectError("Connection refused")
        if dimensions == (1275, 1651):
            return chat_completion("# A1")
        if dimensions == (625, 834):
            return chat_completion("# A3")
        return chat_completion("# B")

    install_mock_server(monkeypatch, handler)

    exit_code = run([str(tmp_path / "doc-*.pdf")])

    assert exit_code == 0  # doc-a is partial, not failed
    # The failed page keeps its marker and error line; later pages continue.
    content_a = (tmp_path / "doc-a - ocr.md").read_text(encoding="utf-8")
    assert '# A1\n\n<div class="page-break">page 2</div>\n\n' in content_a
    assert "Failed to process page 2: cannot reach the OCR server" in content_a
    assert content_a.endswith('<div class="page-break">page 3</div>\n\n# A3')
    assert (tmp_path / "doc-b - ocr.md").read_text(encoding="utf-8").endswith(
        '# B\n\n<div class="page-break">page 2</div>\n\n# B'
    )
    captured = capsys.readouterr()
    assert captured.out == (
        "OCR server: http://127.0.0.1:8080\nOCR model: LightOnOCR-3-0.8B\n"
    )
    assert "doc-a.pdf" in captured.err
    assert "http://127.0.0.1:8080" in captured.err


def test_server_down_fails_every_document(monkeypatch, tmp_path, capsys):
    def handler(request):
        raise httpx2.ConnectError("Connection refused")

    install_mock_server(monkeypatch, handler)
    make_png(tmp_path / "scan-a.png")
    make_png(tmp_path / "scan-b.png")

    exit_code = run([str(tmp_path / "scan-*.png")])

    assert exit_code != 0
    captured = capsys.readouterr()
    assert captured.out == (
        "OCR server: http://127.0.0.1:8080\nOCR model: LightOnOCR-3-0.8B\n"
    )
    # Each document is recorded individually in the summary (M5).
    assert "scan-a.png" in captured.err
    assert "scan-b.png" in captured.err


# --- M6/M8: unified display and end-of-run summary --------------------------------------


def test_plain_single_file_uses_unified_display(monkeypatch, tmp_path, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion(""))
    source = make_png(tmp_path / "scan.png")

    exit_code = run([source])

    assert exit_code == 0  # empty response is a warning, not a failure (M9)
    captured = capsys.readouterr()
    assert re.search(r"scan \[[-#]+\] 1/1", captured.err)  # image = one page (M6)
    assert "summary:" in captured.err  # deferred, not inline (M8)


def test_pattern_labels_use_path_as_matched(tmp_path, monkeypatch, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion(""))
    make_png(tmp_path / "doc-a.png")
    monkeypatch.chdir(tmp_path)

    exit_code = run(["doc-*.png"])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert re.search(r"doc-a \[[-#]+\] 1/1", captured.err)
    assert "summary:" in captured.err
    assert "doc-a.png:" in captured.err  # relative path as matched, untruncated
    assert "1 document(s): 0 ok, 1 partial, 0 failed; 1 warning(s)" in captured.err


def test_clean_run_prints_no_summary(monkeypatch, tmp_path, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    source = make_png(tmp_path / "scan.png")

    assert run([source]) == 0

    captured = capsys.readouterr()
    assert "summary:" not in captured.err
    assert captured.out == (
        "OCR server: http://127.0.0.1:8080\nOCR model: LightOnOCR-3-0.8B\n"
    )


# --- M10: model contract under parallel load ---------------------------------------------


def test_request_shape_holds_under_parallel_load(monkeypatch, tmp_path, capsys):
    captured = install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    make_pdf_corpus(tmp_path, ["doc-a", "doc-b"], pages=2)

    exit_code = run(["--no-bbox", str(tmp_path / "doc-*.pdf")])

    assert exit_code == 0
    assert len(captured) == 4  # 2 documents x 2 pages
    for request in captured:
        assert str(request.url).startswith("http://127.0.0.1:8080")
        body = request_body(request)
        assert body["model"] == "LightOnOCR-3-0.8B"
        assert (
            [part["type"] for part in body["messages"][0]["content"]] == ["image_url"]
        )


# --- Model configuration: flags, settings file, banner ---------------------------


def test_flags_drive_request_front_matter_banner_and_save(
    monkeypatch, tmp_path, capsys
):
    captured = install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    source = make_png(tmp_path / "scan.png")

    exit_code = run(
        [
            "--model-url",
            "http://192.168.1.147:8080",
            "--model-name",
            "LightOnOCR-3-0.8B",
            source,
        ]
    )

    assert exit_code == 0
    assert str(captured[0].url).startswith("http://192.168.1.147:8080")
    assert request_body(captured[0])["model"] == "LightOnOCR-3-0.8B"
    output = (tmp_path / (source.stem + " - ocr.md")).read_text(encoding="utf-8")
    assert "model: LightOnOCR-3-0.8B" in output
    assert capsys.readouterr().out == (
        "OCR server: http://192.168.1.147:8080\nOCR model: LightOnOCR-3-0.8B\n"
    )
    assert json.loads(settings_file(tmp_path).read_text(encoding="utf-8")) == {
        "model_url": "http://192.168.1.147:8080",
        "model_name": "LightOnOCR-3-0.8B",
        "parallel": 1,
    }


def test_custom_model_name_in_front_matter(monkeypatch, tmp_path):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    source = make_png(tmp_path / "scan.png")

    assert run(["--model-name", "Custom-1.0", source]) == 0

    output = (tmp_path / (source.stem + " - ocr.md")).read_text(encoding="utf-8")
    assert "model: Custom-1.0" in output


def test_saved_settings_are_reused_without_flags(monkeypatch, tmp_path, capsys):
    captured = install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    settings = settings_file(tmp_path)
    settings.parent.mkdir(parents=True)
    settings.write_text(
        json.dumps(
            {"model_url": "http://192.168.1.147:8080", "model_name": "Saved-2.0"}
        ),
        encoding="utf-8",
    )
    source = make_png(tmp_path / "scan.png")

    assert run([source]) == 0

    assert str(captured[0].url).startswith("http://192.168.1.147:8080")
    assert request_body(captured[0])["model"] == "Saved-2.0"
    assert capsys.readouterr().out == (
        "OCR server: http://192.168.1.147:8080\nOCR model: Saved-2.0\n"
    )


def test_single_flag_merges_saved_other_field(monkeypatch, tmp_path):
    captured = install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    settings = settings_file(tmp_path)
    settings.parent.mkdir(parents=True)
    settings.write_text(
        json.dumps({"model_url": "http://192.168.1.147:8080"}), encoding="utf-8"
    )
    source = make_png(tmp_path / "scan.png")

    assert run(["--model-name", "Flag-1.0", source]) == 0

    assert str(captured[0].url).startswith("http://192.168.1.147:8080")
    assert request_body(captured[0])["model"] == "Flag-1.0"
    assert json.loads(settings.read_text(encoding="utf-8")) == {
        "model_url": "http://192.168.1.147:8080",
        "model_name": "Flag-1.0",
        "parallel": 1,
    }


def test_flagless_run_does_not_create_settings_file(monkeypatch, tmp_path):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    source = make_png(tmp_path / "scan.png")

    assert run([source]) == 0

    assert not settings_file(tmp_path).exists()


def test_jobs_flag_saves_parallel_setting(monkeypatch, tmp_path):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    source = make_png(tmp_path / "scan.png")

    assert run(["-j", "2", source]) == 0

    assert json.loads(settings_file(tmp_path).read_text(encoding="utf-8")) == {
        "model_url": "http://127.0.0.1:8080",
        "model_name": "LightOnOCR-3-0.8B",
        "parallel": 2,
    }


def test_saved_parallel_bounds_concurrency_without_flag(monkeypatch, tmp_path):
    lock = threading.Lock()
    state = {"in_flight": 0, "max_in_flight": 0}

    def handler(request):
        with lock:
            state["in_flight"] += 1
            state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
        time.sleep(0.05)
        with lock:
            state["in_flight"] -= 1
        return chat_completion("# Page")

    install_mock_server(monkeypatch, handler)
    settings = settings_file(tmp_path)
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"parallel": 2}), encoding="utf-8")
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 6)

    assert run([pdf_path]) == 0

    assert state["max_in_flight"] == 2


def test_jobs_flag_overrides_saved_parallel(monkeypatch, tmp_path):
    lock = threading.Lock()
    state = {"in_flight": 0, "max_in_flight": 0}

    def handler(request):
        with lock:
            state["in_flight"] += 1
            state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
        time.sleep(0.05)
        with lock:
            state["in_flight"] -= 1
        return chat_completion("# Page")

    install_mock_server(monkeypatch, handler)
    settings = settings_file(tmp_path)
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"parallel": 1}), encoding="utf-8")
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 6)

    assert run(["-j", "3", pdf_path]) == 0

    assert state["max_in_flight"] == 3
    assert json.loads(settings.read_text(encoding="utf-8"))["parallel"] == 3


def test_wrong_typed_saved_parallel_aborts(monkeypatch, tmp_path, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    settings = settings_file(tmp_path)
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"parallel": "2"}), encoding="utf-8")
    source = make_png(tmp_path / "scan.png")

    exit_code = run([source])

    assert exit_code != 0
    assert "parallel" in capsys.readouterr().err
    assert not (tmp_path / (source.stem + " - ocr.md")).exists()


def test_jobs_flag_repairs_wrong_typed_saved_parallel(monkeypatch, tmp_path):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    settings = settings_file(tmp_path)
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"parallel": "2"}), encoding="utf-8")
    source = make_png(tmp_path / "scan.png")

    assert run(["-j", "2", source]) == 0

    assert json.loads(settings.read_text(encoding="utf-8"))["parallel"] == 2


def test_flag_with_missing_file_does_not_save(monkeypatch, tmp_path, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))

    exit_code = run(["--model-name", "Flag-1.0", tmp_path / "missing.pdf"])

    assert exit_code != 0
    assert "file not found" in capsys.readouterr().err
    assert not settings_file(tmp_path).exists()


def test_invalid_flag_value_beats_missing_file(monkeypatch, tmp_path, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))

    exit_code = run(["--model-url", "ftp://host", tmp_path / "missing.pdf"])

    assert exit_code != 0
    assert "invalid model URL" in capsys.readouterr().err
    assert not settings_file(tmp_path).exists()


def test_malformed_settings_aborts_before_conversion(monkeypatch, tmp_path, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    settings = settings_file(tmp_path)
    settings.parent.mkdir(parents=True)
    settings.write_text("{not json", encoding="utf-8")
    source = make_png(tmp_path / "scan.png")

    exit_code = run([source])

    assert exit_code != 0
    assert str(settings) in capsys.readouterr().err
    assert not (tmp_path / (source.stem + " - ocr.md")).exists()


def test_flag_repairs_wrong_typed_stored_value(monkeypatch, tmp_path):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    settings = settings_file(tmp_path)
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"model_url": 8080}), encoding="utf-8")
    source = make_png(tmp_path / "scan.png")

    assert run(["--model-url", "http://192.168.1.147:8080", source]) == 0

    assert json.loads(settings.read_text(encoding="utf-8"))["model_url"] == (
        "http://192.168.1.147:8080"
    )


def test_unreachable_server_names_custom_url(monkeypatch, tmp_path, capsys):
    def handler(request):
        raise httpx2.ConnectError("Connection refused")

    install_mock_server(monkeypatch, handler)
    source = make_png(tmp_path / "scan.png")

    assert run(["--model-url", "http://192.168.1.147:8080", source]) != 0

    assert "http://192.168.1.147:8080" in capsys.readouterr().err


def test_mode_name_is_not_a_flag(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--mode-name", "LightOnOCR-3-0.8B", "scan.png"])
    assert exc_info.value.code != 0
    assert "unrecognized arguments" in capsys.readouterr().err


# --- Truncation: finish_reason "length" warns instead of silently cutting off ---


def test_truncated_image_response_warns_and_marks_partial(
    monkeypatch, tmp_path, capsys
):
    captured_requests = install_mock_server(
        monkeypatch, lambda req: chat_completion("# Cut off", finish_reason="length")
    )
    source = make_png(tmp_path / "scan.png")

    assert run([source]) == 0

    captured = capsys.readouterr()
    assert "truncated" in captured.err
    assert "after 3 attempts" in captured.err
    assert "1 document(s): 0 ok, 1 partial, 0 failed" in captured.err
    assert len(captured_requests) == 3
    assert (tmp_path / (source.stem + " - ocr.md")).read_text(
        encoding="utf-8"
    ).endswith("# Cut off")


def test_truncated_pdf_page_warns_and_marks_partial(monkeypatch, tmp_path, capsys):
    captured_requests = install_mock_server(
        monkeypatch, lambda req: chat_completion("# Cut off", finish_reason="length")
    )
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)])

    assert run([pdf_path]) == 0

    captured = capsys.readouterr()
    assert "page 1: OCR response truncated" in captured.err
    assert "after 3 attempts" in captured.err
    assert "1 document(s): 0 ok, 1 partial, 0 failed" in captured.err
    assert len(captured_requests) == 3


def test_truncated_then_success_notes_retry_and_stays_ok(
    monkeypatch, tmp_path, capsys
):
    captured_requests = install_mock_server(
        monkeypatch,
        sequence_handler(
            [
                chat_completion("# Cut off", finish_reason="length"),
                chat_completion("# Complete"),
            ]
        ),
    )
    source = make_png(tmp_path / "scan.png")

    assert run([source]) == 0

    captured = capsys.readouterr()
    assert "note: scan.png: OCR response truncated; succeeded on attempt 2" in (
        captured.err
    )
    assert "truncated (generation limit reached)" not in captured.err
    assert "1 document(s): 1 ok, 0 partial, 0 failed; 0 warning(s)" in captured.err
    assert len(captured_requests) == 2
    assert (tmp_path / (source.stem + " - ocr.md")).read_text(
        encoding="utf-8"
    ).endswith("# Complete")


def test_truncated_then_empty_warns_and_notes(monkeypatch, tmp_path, capsys):
    install_mock_server(
        monkeypatch,
        sequence_handler(
            [
                chat_completion("# Cut off", finish_reason="length"),
                chat_completion(""),
            ]
        ),
    )
    source = make_png(tmp_path / "scan.png")

    assert run([source]) == 0

    captured = capsys.readouterr()
    assert "warning: scan.png: empty OCR response" in captured.err
    assert "note: scan.png: OCR response truncated; empty response on attempt 2" in (
        captured.err
    )
    assert "1 document(s): 0 ok, 1 partial, 0 failed; 1 warning(s)" in captured.err


# --- bbox: grounding prompt and figure extraction (B1-B11) -------------------------
# Grounding is on by default (strip mode); --bbox states it explicitly,
# --bbox-keep keeps the labels, and --no-bbox disables grounding entirely.


def test_bbox_image_extracts_figure_and_rewrites_markdown(monkeypatch, tmp_path, capsys):
    captured = install_mock_server(
        monkeypatch,
        lambda req: chat_completion(
            "![title](80,70,920,140)\n# Report\n\n"
            "![image](0,0,500,500)\nA solar-powered factory.\n\nBody text."
        ),
    )
    source = make_png(tmp_path / "scan.png", size=(100, 100))

    assert run(["--bbox-keep", source]) == 0

    content = (tmp_path / "scan - ocr.md").read_text(encoding="utf-8")
    assert "grounding: true" in content
    assert "![title](80,70,920,140)" in content  # non-image labels stay verbatim
    assert "![A solar-powered factory.](scan/figure-1.png)" in content
    assert "A solar-powered factory.\n" not in content  # description consumed as alt
    with Image.open(tmp_path / "scan" / "figure-1.png") as figure:
        assert figure.size == (50, 50)
    body = request_body(captured[0])
    assert [part["type"] for part in body["messages"][0]["content"]] == [
        "image_url",
        "text",
    ]
    assert body["messages"][0]["content"][1] == {"type": "text", "text": "grounding"}
    assert "summary:" not in capsys.readouterr().err


def test_bbox_same_line_description_becomes_alt_text(monkeypatch, tmp_path):
    install_mock_server(
        monkeypatch,
        lambda req: chat_completion(
            "![image](239,237,741,263) Block diagram showing input u(t).\n\n"
            "![caption](218,272,557,283) Fig. 1 Mathematical formalism."
        ),
    )
    source = make_png(tmp_path / "scan.png", size=(1000, 1000))

    assert run(["--bbox", source]) == 0

    content = (tmp_path / "scan - ocr.md").read_text(encoding="utf-8")
    assert "![Block diagram showing input u(t).](scan/figure-1.png)" in content
    assert "Fig. 1 Mathematical formalism." in content  # caption label stripped
    assert "![caption]" not in content
    with Image.open(tmp_path / "scan" / "figure-1.png") as figure:
        assert figure.size == (502, 26)


def test_bbox_pdf_numbers_figures_across_pages(monkeypatch, tmp_path):
    texts = {
        (1275, 1651): "![image](0,0,100,100)\nFirst.",
        (834, 625): "![image](0,0,100,100)\nSecond.\n\n![image](0,0,100,100)\nThird.",
    }
    install_mock_server(
        monkeypatch, lambda req: chat_completion(texts[image_dimensions(req)])
    )
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792), (400, 300)])

    assert run(["--bbox", pdf_path]) == 0

    content = (tmp_path / "doc - ocr.md").read_text(encoding="utf-8")
    assert "![First.](doc/figure-1.png)" in content
    assert "![Second.](doc/figure-2.png)" in content
    assert "![Third.](doc/figure-3.png)" in content
    for number in (1, 2, 3):
        assert (tmp_path / "doc" / f"figure-{number}.png").exists()


def test_bbox_figures_numbered_in_document_order_despite_completion_order(
    monkeypatch, tmp_path
):
    # Page 1 is slow, page 2 fast: figure numbers must follow document order.
    def handler(request):
        if image_dimensions(request) == (1275, 1651):
            time.sleep(0.15)
            return chat_completion("![image](0,0,100,100)\nFirst.")
        return chat_completion("![image](0,0,100,100)\nSecond.")

    install_mock_server(monkeypatch, handler)
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792), (400, 300)])

    assert run(["--bbox", "-j", "2", pdf_path]) == 0

    content = (tmp_path / "doc - ocr.md").read_text(encoding="utf-8")
    assert "![First.](doc/figure-1.png)" in content
    assert "![Second.](doc/figure-2.png)" in content


def test_bbox_invalid_box_warns_and_keeps_placeholder(monkeypatch, tmp_path, capsys):
    install_mock_server(
        monkeypatch,
        lambda req: chat_completion("![image](20,10,20,30)\nDegenerate."),
    )
    source = make_png(tmp_path / "scan.png")

    assert run(["--bbox", source]) == 0

    content = (tmp_path / "scan - ocr.md").read_text(encoding="utf-8")
    assert "![image](20,10,20,30)" in content
    assert "Degenerate." in content
    assert not (tmp_path / "scan").exists()
    captured = capsys.readouterr()
    assert "scan.png: invalid bounding box" in captured.err
    assert "1 document(s): 0 ok, 1 partial, 0 failed" in captured.err


def test_bbox_without_image_placeholders_creates_no_folder(monkeypatch, tmp_path):
    install_mock_server(
        monkeypatch, lambda req: chat_completion("![text](0,0,100,100)\nHello.")
    )
    source = make_png(tmp_path / "scan.png")

    assert run(["--bbox", source]) == 0

    assert "grounding: true" in (tmp_path / "scan - ocr.md").read_text(
        encoding="utf-8"
    )
    assert not (tmp_path / "scan").exists()


def test_bbox_with_pages_records_front_matter_and_extracts(monkeypatch, tmp_path):
    install_mock_server(
        monkeypatch, lambda req: chat_completion("![image](0,0,100,100)\nAlt.")
    )
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 3)

    assert run(["--bbox", "--pages", "2", pdf_path]) == 0

    content = (tmp_path / "doc - ocr.md").read_text(encoding="utf-8")
    assert "pages: 2\ngrounding: true\nmodel:" in content
    assert "![Alt.](doc/figure-1.png)" in content
    assert (tmp_path / "doc" / "figure-1.png").exists()


def test_bbox_abort_keeps_figures_already_written(monkeypatch, tmp_path):
    def handler(request):
        if image_dimensions(request) == (834, 625):  # page 2 aborts
            raise httpx2.ConnectError("Connection refused")
        return chat_completion("![image](0,0,100,100)\nFirst.")

    install_mock_server(monkeypatch, handler)
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792), (400, 300)])

    assert run(["--bbox", pdf_path]) == 0  # partial: page 1 processed

    assert (tmp_path / "doc" / "figure-1.png").exists()
    content = (tmp_path / "doc - ocr.md").read_text(encoding="utf-8")
    assert "![First.](doc/figure-1.png)" in content
    assert "Failed to process page 2: cannot reach the OCR server" in content


def test_bbox_truncated_response_still_extracts_complete_placeholder(
    monkeypatch, tmp_path, capsys
):
    install_mock_server(
        monkeypatch,
        lambda req: chat_completion(
            "![image](0,0,100,100)\nAlt.", finish_reason="length"
        ),
    )
    source = make_png(tmp_path / "scan.png")

    assert run(["--bbox", source]) == 0

    assert (tmp_path / "scan" / "figure-1.png").exists()
    assert "![Alt.](scan/figure-1.png)" in (tmp_path / "scan - ocr.md").read_text(
        encoding="utf-8"
    )
    assert "truncated" in capsys.readouterr().err


def test_bbox_truncated_then_success_retries(monkeypatch, tmp_path, capsys):
    captured_requests = install_mock_server(
        monkeypatch,
        sequence_handler(
            [
                chat_completion(
                    "![image](0,0,100,100)\nAlt.", finish_reason="length"
                ),
                chat_completion("![image](0,0,100,100)\nAlt."),
            ]
        ),
    )
    source = make_png(tmp_path / "scan.png")

    assert run(["--bbox", source]) == 0

    assert (tmp_path / "scan" / "figure-1.png").exists()
    assert "![Alt.](scan/figure-1.png)" in (tmp_path / "scan - ocr.md").read_text(
        encoding="utf-8"
    )
    captured = capsys.readouterr()
    assert "note: scan.png: OCR response truncated; succeeded on attempt 2" in (
        captured.err
    )
    assert len(captured_requests) == 2


def test_bbox_chart_extracts_figure_and_drops_table(monkeypatch, tmp_path):
    install_mock_server(
        monkeypatch,
        lambda req: chat_completion(
            "![chart](101,84,818,270) <table>\n"
            "  <thead>\n"
            "    <tr><th>RLC entry (1,1)</th></tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr><td>-10⁻¹</td></tr>\n"
            "  </tbody>\n"
            "</table>"
        ),
    )
    source = make_png(tmp_path / "scan.png", size=(1000, 1000))

    assert run(["--bbox", source]) == 0

    content = (tmp_path / "scan - ocr.md").read_text(encoding="utf-8")
    assert "![](scan/figure-1.png)" in content
    assert "<table>" not in content
    assert "<td>-10⁻¹</td>" not in content
    assert "![chart]" not in content
    with Image.open(tmp_path / "scan" / "figure-1.png") as figure:
        assert figure.size == (717, 186)


def test_bbox_keep_chart_keeps_table(monkeypatch, tmp_path):
    install_mock_server(
        monkeypatch,
        lambda req: chat_completion(
            "![chart](101,84,818,270) <table>\n"
            "  <tbody>\n"
            "    <tr><td>-10⁻¹</td></tr>\n"
            "  </tbody>\n"
            "</table>"
        ),
    )
    source = make_png(tmp_path / "scan.png", size=(1000, 1000))

    assert run(["--bbox-keep", source]) == 0

    content = (tmp_path / "scan - ocr.md").read_text(encoding="utf-8")
    assert "![](scan/figure-1.png)" in content
    assert "<table>" in content
    assert "<td>-10⁻¹</td>" in content


def test_bbox_strips_other_labels_by_default(monkeypatch, tmp_path):
    install_mock_server(
        monkeypatch,
        lambda req: chat_completion(
            "![title](217,118,714,159) arXiv:2003.08711v2 [math.DS] 22 Sep 2020\n\n"
            "![text](218,190,506,203) D.S. Karachalios\n\n"
            "![list](234,407,762,692)\n- Section 2 contains...\n\n"
            "![image](0,0,100,100) A figure."
        ),
    )
    source = make_png(tmp_path / "scan.png")

    assert run(["--bbox", source]) == 0

    content = (tmp_path / "scan - ocr.md").read_text(encoding="utf-8")
    assert "arXiv:2003.08711v2 [math.DS] 22 Sep 2020" in content
    assert "D.S. Karachalios" in content
    assert "- Section 2 contains..." in content
    assert "![A figure.](scan/figure-1.png)" in content
    assert "![" not in content.replace("![A figure.](scan/figure-1.png)", "")


def test_bbox_keep_preserves_all_labels(monkeypatch, tmp_path):
    install_mock_server(
        monkeypatch,
        lambda req: chat_completion(
            "![title](217,118,714,159) arXiv:2003.08711v2\n\n"
            "![image](0,0,100,100) A figure."
        ),
    )
    source = make_png(tmp_path / "scan.png")

    assert run(["--bbox-keep", source]) == 0

    content = (tmp_path / "scan - ocr.md").read_text(encoding="utf-8")
    assert "![title](217,118,714,159) arXiv:2003.08711v2" in content
    assert "![A figure.](scan/figure-1.png)" in content
    assert (tmp_path / "scan" / "figure-1.png").exists()


def test_bbox_and_bbox_keep_are_mutually_exclusive(tmp_path, capsys):
    source = make_png(tmp_path / "scan.png")

    with pytest.raises(SystemExit) as exc_info:
        main(["--bbox", "--bbox-keep", str(source)])

    assert exc_info.value.code != 0
    assert "not allowed with argument" in capsys.readouterr().err
    assert not (tmp_path / "scan - ocr.md").exists()


def test_bbox_flags_are_mutually_exclusive(tmp_path, capsys):
    source = make_png(tmp_path / "scan.png")

    for flags in (["--bbox", "--no-bbox"], ["--bbox-keep", "--no-bbox"]):
        with pytest.raises(SystemExit) as exc_info:
            main([*flags, str(source)])

        assert exc_info.value.code != 0
        assert "not allowed with argument" in capsys.readouterr().err
    assert not (tmp_path / "scan - ocr.md").exists()


def test_bbox_is_on_by_default(monkeypatch, tmp_path):
    captured = install_mock_server(
        monkeypatch,
        lambda req: chat_completion(
            "![title](80,70,920,140)\n# Report\n\n"
            "![image](0,0,500,500)\nA solar-powered factory.\n\nBody text."
        ),
    )
    source = make_png(tmp_path / "scan.png", size=(100, 100))

    assert run([source]) == 0

    content = (tmp_path / "scan - ocr.md").read_text(encoding="utf-8")
    assert "grounding: true" in content
    assert "![title](80,70,920,140)" not in content  # labels stripped by default
    assert "# Report" in content
    assert "![A solar-powered factory.](scan/figure-1.png)" in content
    assert (tmp_path / "scan" / "figure-1.png").exists()
    body = request_body(captured[0])
    assert body["messages"][0]["content"][1] == {"type": "text", "text": "grounding"}


def test_no_bbox_disables_grounding(monkeypatch, tmp_path):
    captured = install_mock_server(
        monkeypatch,
        lambda req: chat_completion(
            "![image](0,0,500,500)\nA solar-powered factory."
        ),
    )
    source = make_png(tmp_path / "scan.png", size=(100, 100))

    assert run(["--no-bbox", source]) == 0

    content = (tmp_path / "scan - ocr.md").read_text(encoding="utf-8")
    assert "grounding: true" not in content
    assert "![image](0,0,500,500)\nA solar-powered factory." in content
    assert not (tmp_path / "scan").exists()
    body = request_body(captured[0])
    assert [part["type"] for part in body["messages"][0]["content"]] == [
        "image_url"
    ]


def test_bbox_is_not_persisted_in_settings(monkeypatch, tmp_path):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Doc"))
    source = make_png(tmp_path / "scan.png")

    assert run([source]) == 0

    assert not settings_file(tmp_path).exists()