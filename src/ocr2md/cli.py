"""CLI entry point: single-file PDF/image to Markdown conversion (R1, R2, R9).

All error and warning messages go to stderr; stdout stays clean (R1, R8).
"""

from __future__ import annotations

import argparse
import sys
from importlib.metadata import version as package_version
from pathlib import Path

from .markdown_output import MarkdownOutput, derive_output_path
from .ocr_client import OCRClient, OCRAbortError, PageStatus
from .pdf_source import ImageError, PdfSource, PdfSourceError, RasterError, normalize_image_to_png
from .progress import ProgressBar, warn

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})
PDF_EXTENSION = ".pdf"


def _fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ocr2md",
        description="Convert a PDF or image file to Markdown using a local OCR server.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {package_version('ocr2md')}",
    )
    parser.add_argument("file", type=Path, help="PDF or image file to convert")
    args = parser.parse_args(argv)

    path: Path = args.file
    if not path.exists():
        _fail(f"file not found: {path}")
        return 1
    if not path.is_file():
        _fail(f"not a file: {path}")
        return 1

    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return _convert_image(path, OCRClient())
    if suffix == PDF_EXTENSION:
        return _convert_pdf(path, OCRClient())
    _fail(f"unsupported file type: {suffix or '(no extension)'}")
    return 1


def _convert_image(path: Path, client: OCRClient) -> int:
    try:
        raster = normalize_image_to_png(path.read_bytes())
    except (ImageError, OSError) as exc:
        _fail(str(exc))
        return 1

    try:
        result = client.ocr_image(page=path.name, image_png=raster)
    except OCRAbortError as exc:
        _fail(str(exc))
        return 1

    # The output is only created once the OCR outcome is known, so a fatal
    # failure leaves any pre-existing output file untouched.
    with MarkdownOutput(derive_output_path(path)) as output:
        if result.status is PageStatus.EMPTY:
            warn(f"empty OCR response for {path.name}")
        output.append_page(result.text)
    return 0


def _convert_pdf(path: Path, client: OCRClient) -> int:
    try:
        source = PdfSource(path)
    except PdfSourceError as exc:
        _fail(str(exc))
        return 1

    output_path = derive_output_path(path)
    bar = ProgressBar(source.page_count)
    try:
        with MarkdownOutput(output_path) as output:
            for index in range(source.page_count):
                page_no = index + 1
                try:
                    raster = source.render_page(index)
                except RasterError as exc:
                    bar.warn(f"page {page_no}: rasterization failed, skipping ({exc})")
                    bar.update(page_no)
                    continue

                try:
                    result = client.ocr_image(page=str(page_no), image_png=raster)
                except OCRAbortError as exc:
                    _fail(str(exc))
                    # Pages already appended stay on disk (R6); abort the run.
                    return 1

                if result.status is PageStatus.EMPTY:
                    bar.warn(f"page {page_no}: empty OCR response")
                output.append_page(result.text)
                bar.update(page_no)
    finally:
        source.close()
        bar.finish()
    return 0