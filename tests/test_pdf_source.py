"""Unit tests for the PDF source layer (R5, R7) and image normalization."""

from __future__ import annotations

import io
import threading
import time

import pypdfium2
import pytest
from PIL import Image

from conftest import make_pdf
from ocr2md.pdf_source import (
    MAX_PIXELS,
    ImageError,
    PdfSource,
    PdfSourceError,
    RasterError,
    normalize_image_to_png,
)


def test_page_count_and_render_at_150_dpi(tmp_path):
    pdf_path = tmp_path / "doc.pdf"
    make_pdf(pdf_path, [(612, 792)] * 3)

    source = PdfSource(pdf_path)
    try:
        assert source.page_count == 3
        raster = source.render_page(0)
        with Image.open(io.BytesIO(raster)) as image:
            # 612x792 pt at 150 DPI = 1275x1651 px, under the cap → untouched.
            assert image.size == (1275, 1651)
            assert image.mode == "RGB"
    finally:
        source.close()


def test_oversized_page_is_downscaled_to_4mp_cap(tmp_path):
    pdf_path = tmp_path / "huge.pdf"
    # 4000x4000 pt = 8333x8333 px at 150 DPI (~69 MP) → must be downscaled.
    make_pdf(pdf_path, [(4000, 4000)])

    source = PdfSource(pdf_path)
    try:
        raster = source.render_page(0)
    finally:
        source.close()

    with Image.open(io.BytesIO(raster)) as image:
        assert image.size[0] * image.size[1] <= MAX_PIXELS
        # Aspect ratio preserved near the cap.
        assert abs(image.size[0] - image.size[1]) <= 2
        assert image.size[0] > 1900  # close to sqrt(4 MP), not further reduced


def test_zero_page_pdf_is_fatal_without_document(tmp_path):
    pdf_path = tmp_path / "empty.pdf"
    make_pdf(pdf_path, [])

    with pytest.raises(PdfSourceError) as exc_info:
        PdfSource(pdf_path)
    assert "no pages" in str(exc_info.value)


@pytest.mark.parametrize("err_code", [4, 5])
def test_encrypted_pdf_is_fatal(tmp_path, monkeypatch, err_code):
    def raiser(*args, **kwargs):
        raise pypdfium2.PdfiumError(
            "Failed to load document (PDFium: Incorrect password error).",
            err_code=err_code,
        )

    monkeypatch.setattr(pypdfium2, "PdfDocument", raiser)
    pdf_path = tmp_path / "locked.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 fake encrypted content")

    with pytest.raises(PdfSourceError) as exc_info:
        PdfSource(pdf_path)
    assert "encrypted" in str(exc_info.value)


def test_normalize_composites_alpha_to_rgb():
    source = Image.new("RGBA", (16, 16), (255, 0, 0, 0))  # fully transparent
    buffer = io.BytesIO()
    source.save(buffer, format="PNG")

    raster = normalize_image_to_png(buffer.getvalue())

    with Image.open(io.BytesIO(raster)) as image:
        assert image.mode == "RGB"
        # Transparent pixels composite onto white.
        assert image.getpixel((0, 0)) == (255, 255, 255)


def test_normalize_keeps_opaque_images():
    source = Image.new("RGB", (8, 8), (10, 20, 30))
    buffer = io.BytesIO()
    source.save(buffer, format="PNG")

    raster = normalize_image_to_png(buffer.getvalue())

    with Image.open(io.BytesIO(raster)) as image:
        assert image.mode == "RGB"
        assert image.getpixel((0, 0)) == (10, 20, 30)


def test_normalize_rejects_garbage():
    with pytest.raises(ImageError):
        normalize_image_to_png(b"this is not an image")


def test_render_page_never_overlaps_across_threads(tmp_path, monkeypatch):
    # pdfium is not thread-safe: concurrent native calls kill the process with
    # an access violation. The module lock must serialize rasterization, so the
    # native call is never entered by two threads at once. (The crash itself
    # cannot be asserted in-process — it kills the test runner — so the tests
    # assert the invariant that prevents it.)
    paths = []
    for index in range(4):
        path = tmp_path / f"doc-{index}.pdf"
        make_pdf(path, [(612, 792)])
        paths.append(path)

    state = {"active": 0, "peak": 0}
    state_lock = threading.Lock()
    real_render = pypdfium2.PdfPage.render

    def counting_render(self, *args, **kwargs):
        with state_lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        try:
            time.sleep(0.02)  # hold the section open so overlap is observable
            return real_render(self, *args, **kwargs)
        finally:
            with state_lock:
                state["active"] -= 1

    monkeypatch.setattr(pypdfium2.PdfPage, "render", counting_render)

    failures = []

    def convert(path):
        try:
            source = PdfSource(path)
            try:
                source.render_page(0)
            finally:
                source.close()
        except Exception as exc:
            failures.append(exc)

    threads = [threading.Thread(target=convert, args=(path,)) for path in paths]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert failures == []
    assert state["peak"] == 1


def test_normalize_image_never_overlaps_across_threads(monkeypatch):
    # Pillow's lazy plugin init (preinit) shares unsynchronized global state;
    # native image work must be serialized the same way as pdfium raster work.
    source = Image.new("RGB", (8, 8), (10, 20, 30))
    buffer = io.BytesIO()
    source.save(buffer, format="PNG")
    data = buffer.getvalue()

    state = {"active": 0, "peak": 0}
    state_lock = threading.Lock()
    real_save = Image.Image.save

    def counting_save(self, *args, **kwargs):
        with state_lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        try:
            time.sleep(0.02)
            return real_save(self, *args, **kwargs)
        finally:
            with state_lock:
                state["active"] -= 1

    monkeypatch.setattr(Image.Image, "save", counting_save)

    failures = []

    def normalize():
        try:
            normalize_image_to_png(data)
        except Exception as exc:
            failures.append(exc)

    threads = [threading.Thread(target=normalize) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert failures == []
    assert state["peak"] == 1