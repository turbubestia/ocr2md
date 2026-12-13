"""PDF rasterization via pdfium (R5) and image normalization helpers.

Rendering targets 150 DPI with a 4-megapixel cap per page image; oversized
renders are downscaled to fit. Per-page rasterization failures raise
``RasterError`` (recoverable: the caller warns and skips), while document-level
problems raise ``PdfSourceError`` (fatal: encrypted, zero pages, unreadable).

Thread safety: pdfium and Pillow's lazy plugin initialization are not
thread-safe — concurrent native calls corrupt memory and kill the process with
no Python traceback — so ``_NATIVE_LOCK`` serializes every native raster
operation. OCR requests (pure Python) stay parallel.
"""

from __future__ import annotations

import io
import math
import threading
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, UnidentifiedImageError

RENDER_DPI = 150
MAX_PIXELS = 4_000_000
_POINTS_PER_INCH = 72.0

# pdfium load-error codes for encrypted / unsupported-security documents.
_ERR_PASSWORD = 4
_ERR_SECURITY = 5

# Process-wide serialization of native raster work: two threads inside pdfium
# (or inside Pillow's unsynchronized lazy plugin init) corrupt memory and the
# process dies with an access violation. The public entry points below hold
# this lock; internal helpers (_render_within_cap, _fit_within_cap,
# _composite_on_white) run under the caller's lock.
_NATIVE_LOCK = threading.RLock()


class PdfSourceError(RuntimeError):
    """Fatal PDF-level error: abort the run before any output is produced."""


class RasterError(RuntimeError):
    """Per-page rasterization failure; recoverable (warn + skip, R7)."""


class ImageError(RuntimeError):
    """Standalone image could not be decoded or normalized."""


def normalize_image_to_png(data: bytes) -> bytes:
    """Decode image file bytes and return an RGB PNG raster.

    Alpha channels are composited onto white so the model always receives an
    opaque RGB image (edge case: PNG with alpha).
    """
    with _NATIVE_LOCK:
        try:
            with Image.open(io.BytesIO(data)) as image:
                rgb = _composite_on_white(image)
                buffer = io.BytesIO()
                rgb.save(buffer, format="PNG")
                return buffer.getvalue()
        except UnidentifiedImageError as exc:
            raise ImageError(f"unrecognized image data: {exc}") from exc
        except OSError as exc:
            raise ImageError(f"cannot decode image: {exc}") from exc


def _composite_on_white(image: Image.Image) -> Image.Image:
    has_alpha = image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    )
    if has_alpha:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def _open_error(exc: pdfium.PdfiumError) -> PdfSourceError:
    if exc.err_code in (_ERR_PASSWORD, _ERR_SECURITY):
        return PdfSourceError(
            "PDF is encrypted or password-protected; cannot convert"
        )
    # pdfium loads the document but reports fewer than one page only when the
    # document is valid yet empty (load itself succeeded: err_code 0).
    if exc.err_code == 0:
        return PdfSourceError("PDF contains no pages")
    return PdfSourceError(f"cannot open PDF: {exc}")


class PdfSource:
    """Opens a PDF and renders its pages to RGB PNG rasters (R5)."""

    def __init__(self, path: Path) -> None:
        with _NATIVE_LOCK:
            try:
                self._document = pdfium.PdfDocument(str(path))
            except pdfium.PdfiumError as exc:
                raise _open_error(exc) from exc
            self._page_count = len(self._document)

    @property
    def page_count(self) -> int:
        return self._page_count

    def render_page(self, index: int) -> bytes:
        """Render the 0-based page index to PNG bytes.

        Raises :class:`RasterError` on failure — recoverable per page (R7).
        """
        with _NATIVE_LOCK:
            try:
                page = self._document[index]
                try:
                    bitmap = self._render_within_cap(page)
                    try:
                        image = bitmap.to_pil()
                    finally:
                        bitmap.close()
                finally:
                    page.close()
            except pdfium.PdfiumError as exc:
                raise RasterError(f"page {index + 1}: {exc}") from exc

            image = _fit_within_cap(image)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            return buffer.getvalue()

    def close(self) -> None:
        with _NATIVE_LOCK:
            self._document.close()

    def _render_within_cap(self, page: pdfium.PdfPage) -> pdfium.PdfBitmap:
        # Compute the scale from the page size in points *before* rendering so
        # an oversized page never allocates a multi-hundred-megapixel buffer.
        width_pt, height_pt = page.get_size()
        scale = RENDER_DPI / _POINTS_PER_INCH
        pixels = width_pt * scale * height_pt * scale
        if pixels > MAX_PIXELS:
            scale *= math.sqrt(MAX_PIXELS / pixels)
        return page.render(scale=scale)


def _fit_within_cap(image: Image.Image) -> Image.Image:
    """Safety net: enforce the 4 MP cap even after rounding drift."""
    width, height = image.size
    if width * height <= MAX_PIXELS:
        return image
    factor = math.sqrt(MAX_PIXELS / (width * height))
    size = (max(1, int(width * factor)), max(1, int(height * factor)))
    return image.resize(size, Image.Resampling.LANCZOS)