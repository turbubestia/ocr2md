"""Unit tests for the PDF source layer (R5, R7) and image normalization."""

from __future__ import annotations

import io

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