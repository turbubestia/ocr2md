"""End-to-end CLI tests (R1–R8) with the OCR server mocked at HTTP level."""

from __future__ import annotations

import base64
import io
import re

import httpx2
import pytest
import pypdfium2
from PIL import Image

from conftest import chat_completion, install_mock_server, make_pdf, request_body
from ocr2md.cli import main
from ocr2md.pdf_source import PdfSource, RasterError

PROGRESS_PATTERN = re.compile(r"page \[[-#]+\] \d+/\d+")


def make_png(path, mode="RGB", size=(64, 64), color=(200, 30, 30)):
    image = Image.new(mode, size, color)
    image.save(path, format="PNG")
    return path


def run(main_args):
    return main([str(arg) for arg in main_args])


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
    assert (tmp_path / (source.stem + ".md")).read_text(encoding="utf-8") == "# Image"


def test_pdf_extension_case_insensitive(monkeypatch, tmp_path):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Pdf"))
    pdf_path = tmp_path / "DOC.Pdf"
    make_pdf(pdf_path, [(612, 792)])

    assert run([pdf_path]) == 0
    assert (tmp_path / "DOC.md").read_text(encoding="utf-8") == "# Pdf"


# --- R3: output location and overwrite --------------------------------------------


def test_output_is_written_beside_input_and_overwrites(monkeypatch, tmp_path):
    install_mock_server(monkeypatch, lambda req: chat_completion("# Fresh"))
    nested = tmp_path / "sub"
    nested.mkdir()
    source = make_png(nested / "scan.png")
    output = nested / "scan.md"
    output.write_text("STALE", encoding="utf-8")

    assert run([source]) == 0
    assert output.read_text(encoding="utf-8") == "# Fresh"


# --- R4: image conversion ---------------------------------------------------------


def test_image_request_carries_only_image_to_fixed_server(monkeypatch, tmp_path):
    captured = install_mock_server(monkeypatch, lambda req: chat_completion("# Title"))
    source = make_png(tmp_path / "scan.png")

    assert run([source]) == 0

    request = captured[0]
    assert str(request.url).startswith("http://127.0.0.1:8080")
    body = request_body(request)
    assert body["model"] == "LightOnOCR-3-0.8B"
    assert [part["type"] for part in body["messages"][0]["content"]] == ["image_url"]


def test_image_empty_response_warns_but_succeeds_with_empty_md(monkeypatch, tmp_path, capsys):
    install_mock_server(monkeypatch, lambda req: chat_completion(""))
    source = make_png(tmp_path / "scan.png")

    assert run([source]) == 0

    output = tmp_path / "scan.md"
    assert output.exists()
    assert output.read_text(encoding="utf-8") == ""
    captured = capsys.readouterr()
    assert "warning" in captured.err
    assert captured.out == ""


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
    assert captured.out == ""


# --- R5/R6/R8: PDF conversion, partial output, progress ---------------------------


def test_pdf_converts_pages_in_order_with_separators_and_progress(monkeypatch, tmp_path, capsys):
    texts = iter(["# One", "# Two", "# Three"])
    install_mock_server(monkeypatch, lambda req: chat_completion(next(texts)))
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 3)

    assert run([pdf_path]) == 0

    output = tmp_path / "doc.md"
    assert output.read_text(encoding="utf-8") == "# One\n\n---\n\n# Two\n\n---\n\n# Three"

    captured = capsys.readouterr()
    assert captured.out == ""
    assert PROGRESS_PATTERN.search(captured.err), captured.err
    assert re.search(r"\b3/3\b", captured.err)


def test_pdf_mid_run_api_error_aborts_but_keeps_completed_pages(monkeypatch, tmp_path, capsys):
    call_count = {"n": 0}

    def handler(request):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return chat_completion("# One")
        raise httpx2.ConnectError("Connection refused")

    install_mock_server(monkeypatch, handler)
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 3)

    assert run([pdf_path]) != 0

    # Page 1 survived the abort; page 3 was never requested (R6, R7).
    assert (tmp_path / "doc.md").read_text(encoding="utf-8") == "# One"
    assert call_count["n"] == 2
    assert "http://127.0.0.1:8080" in capsys.readouterr().err


def test_pdf_raster_failure_warns_skips_and_continues(monkeypatch, tmp_path, capsys):
    texts = iter(["# One", "# Three"])
    install_mock_server(monkeypatch, lambda req: chat_completion(next(texts)))
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 3)

    real_render = PdfSource.render_page

    def flaky_render(self, index):
        if index == 1:
            raise RasterError("page 2: synthetic raster failure")
        return real_render(self, index)

    monkeypatch.setattr(PdfSource, "render_page", flaky_render)

    assert run([pdf_path]) == 0

    assert (tmp_path / "doc.md").read_text(encoding="utf-8") == "# One\n\n---\n\n# Three"
    captured = capsys.readouterr()
    assert "page 2" in captured.err
    assert "rasterization failed" in captured.err
    assert captured.out == ""


def test_pdf_empty_page_response_warns_and_continues(monkeypatch, tmp_path, capsys):
    texts = iter(["# One", "", "# Three"])
    install_mock_server(monkeypatch, lambda req: chat_completion(next(texts)))
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 3)

    assert run([pdf_path]) == 0

    assert (tmp_path / "doc.md").read_text(encoding="utf-8") == "# One\n\n---\n\n\n\n---\n\n# Three"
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
    assert not (tmp_path / "locked.md").exists()


def test_zero_page_pdf_fails_without_output(tmp_path, capsys):
    pdf_path = tmp_path / "empty.pdf"
    make_pdf(pdf_path, [])

    assert run([pdf_path]) != 0
    assert "no pages" in capsys.readouterr().err
    assert not (tmp_path / "empty.md").exists()