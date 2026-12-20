"""CLI entry point: PDF/image to Markdown conversion for a single file or a
wildcard pattern (M1-M9), with an optional --pages selection for a single PDF.

Conversion never prints: warnings and failures are deferred to the end-of-run
summary (M8). All diagnostics go to stderr; stdout stays clean.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from importlib.metadata import version as package_version
from pathlib import Path

from .display import DisplayCoordinator
from .dispatch import run_documents
from .grounding import FigureExtractor
from .expand import (
    IMAGE_EXTENSIONS,
    PDF_EXTENSION,
    SUPPORTED_EXTENSIONS,
    expand_candidates,
    is_pattern,
)
from .markdown_output import MarkdownOutput, derive_output_path, render_front_matter
from .ocr_client import OCRClient, OCRAbortError, PageStatus
from .page_selection import PageSelection, PageSelectionError, parse_page_selection
from .settings import ModelConfig, SettingsError, resolve_config, save_config
from .pdf_source import (
    ImageError,
    PdfSource,
    PdfSourceError,
    RasterError,
    normalize_image_to_png,
)
from .report import DocumentOutcome, DocumentStatus, exit_code_for, render_summary

DEFAULT_JOBS = 4


def _fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ocr2md",
        description="Convert PDF and image files to Markdown using a local OCR server.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {package_version('ocr2md')}",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=DEFAULT_JOBS,
        metavar="N",
        help="maximum number of documents converted concurrently (default: %(default)s)",
    )
    parser.add_argument(
        "--pages",
        metavar="SPEC",
        default=None,
        help=(
            "convert only the given pages of a single PDF, as a comma-separated "
            "list of page numbers and ranges, e.g. '1,2,3,7-10,15'"
        ),
    )
    bbox_group = parser.add_mutually_exclusive_group()
    bbox_group.add_argument(
        "--bbox",
        action="store_true",
        help=(
            "use the grounding prompt, extract image regions as PNG figures "
            "beside the Markdown output, and strip all other grounding labels"
        ),
    )
    bbox_group.add_argument(
        "--bbox-keep",
        action="store_true",
        help=(
            "use the grounding prompt and extract image regions as PNG "
            "figures beside the Markdown output, keeping all grounding labels"
        ),
    )
    parser.add_argument(
        "--model-url",
        metavar="URL",
        default=None,
        help=(
            "base URL of the OCR server (default: saved setting, or "
            "http://127.0.0.1:8080)"
        ),
    )
    parser.add_argument(
        "--model-name",
        metavar="NAME",
        default=None,
        help=(
            "model name served by the OCR server (default: saved setting, or "
            "LightOnOCR-3-0.8B)"
        ),
    )
    parser.add_argument(
        "file",
        help="PDF or image file, or a wildcard pattern such as doc-pages*.pdf",
    )
    args = parser.parse_args(argv)

    if args.jobs < 1:
        _fail("jobs must be at least 1")
        return 1

    page_selection: PageSelection | None = None
    if args.pages is not None:
        try:
            page_selection = parse_page_selection(args.pages)
        except PageSelectionError as exc:
            _fail(str(exc))
            return 1

    try:
        config = resolve_config(args.model_url, args.model_name)
    except SettingsError as exc:
        _fail(str(exc))
        return 1

    # Pattern mode activates only when wildcard characters are present (M1);
    # plain paths keep the unchanged single-file validation and error messages.
    argument: str = args.file
    if is_pattern(argument):
        candidates = expand_candidates(argument)
        if not candidates:
            _fail(f"no files match pattern: {argument}")
            return 1
    else:
        path = Path(argument)
        if not path.exists():
            _fail(f"file not found: {path}")
            return 1
        if not path.is_file():
            _fail(f"not a file: {path}")
            return 1
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            _fail(f"unsupported file type: {suffix or '(no extension)'}")
            return 1
        candidates = [path]

    if page_selection is not None:
        # --pages only makes sense for a single PDF: a pattern discovering
        # exactly one PDF is fine, anything else is rejected before dispatch.
        if len(candidates) != 1 or candidates[0].suffix.lower() != PDF_EXTENSION:
            _fail("--pages only applies to a single PDF file")
            return 1
        # Bounds are checked before dispatch so an out-of-range page aborts
        # the whole run (decision 1) instead of becoming a per-document
        # failure inside the isolation model. The document is opened solely
        # to learn its page count; _convert_pdf re-opens it as usual.
        try:
            source = PdfSource(candidates[0])
        except PdfSourceError as exc:
            _fail(str(exc))
            return 1
        try:
            page_selection.resolve(source.page_count)
        except PageSelectionError as exc:
            _fail(str(exc))
            return 1
        finally:
            source.close()

    if args.model_url is not None or args.model_name is not None:
        try:
            save_config(config)
        except SettingsError as exc:
            _fail(str(exc))
            return 1

    print(f"OCR server: {config.base_url}")
    print(f"OCR model: {config.model_name}")

    display = DisplayCoordinator()
    client = OCRClient(config.base_url, config.model_name)
    try:
        outcomes = run_documents(
            candidates,
            lambda path: _convert_document(
                path,
                client,
                display,
                page_selection,
                config.model_name,
                args.bbox or args.bbox_keep,
                args.bbox_keep,
            ),
            args.jobs,
        )
    finally:
        display.finish_run()

    summary = render_summary(outcomes)
    if summary is not None:
        print(summary, file=sys.stderr)
    return exit_code_for(outcomes)


def _convert_document(
    path: Path,
    client: OCRClient,
    display: DisplayCoordinator,
    page_selection: PageSelection | None = None,
    model_name: str = "",
    bbox: bool = False,
    keep_labels: bool = False,
) -> DocumentOutcome:
    """Convert one document; never prints, returns the outcome (M5, M8)."""
    suffix = path.suffix.lower()
    if suffix == PDF_EXTENSION:
        return _convert_pdf(
            path, client, display, page_selection, model_name, bbox, keep_labels
        )
    if suffix in IMAGE_EXTENSIONS:
        return _convert_image(path, client, display, model_name, bbox, keep_labels)
    # Unreachable through the CLI (plain paths validate, patterns filter),
    # but the isolation guarantee stays total.
    return DocumentOutcome(
        label=str(path),
        status=DocumentStatus.FAILED,
        failure=f"unsupported file type: {suffix or '(no extension)'}",
    )


def _convert_image(
    path: Path,
    client: OCRClient,
    display: DisplayCoordinator,
    model_name: str,
    bbox: bool = False,
    keep_labels: bool = False,
) -> DocumentOutcome:
    label = str(path)
    try:
        raster = normalize_image_to_png(path.read_bytes())
    except (ImageError, OSError) as exc:
        return DocumentOutcome(label=label, status=DocumentStatus.FAILED, failure=str(exc))

    # An image counts as a single page (M6). The output file is only created
    # once the OCR outcome is known, so a fatal failure leaves any pre-existing
    # output file untouched (kickoff R6 semantics, per document).
    display.start(path, 1)
    try:
        try:
            result = client.ocr_image(
                page=path.name, image_png=raster, grounding=bbox
            )
        except OCRAbortError as exc:
            return DocumentOutcome(
                label=label, status=DocumentStatus.FAILED, failure=str(exc)
            )

        warnings: list[str] = []
        front_matter = render_front_matter(
            path.name, model_name, datetime.now(), grounding=bbox
        )
        text = result.text
        if bbox:
            processed = FigureExtractor(
                path, keep_labels=keep_labels
            ).process_page(text, raster)
            text = processed.text
            warnings.extend(
                f"{path.name}: {warning}" for warning in processed.warnings
            )
        with MarkdownOutput(derive_output_path(path), front_matter) as output:
            if result.status is PageStatus.EMPTY:
                warnings.append(f"empty OCR response for {path.name}")
            elif result.status is PageStatus.TRUNCATED:
                warnings.append(
                    f"OCR response truncated for {path.name} "
                    f"(generation limit reached)"
                )
            output.append_page(text)
        display.tick(path)
        status = DocumentStatus.PARTIAL if warnings else DocumentStatus.OK
        return DocumentOutcome(label=label, status=status, warnings=tuple(warnings))
    finally:
        display.finish(path)


def _convert_pdf(
    path: Path,
    client: OCRClient,
    display: DisplayCoordinator,
    page_selection: PageSelection | None = None,
    model_name: str = "",
    bbox: bool = False,
    keep_labels: bool = False,
) -> DocumentOutcome:
    label = str(path)
    try:
        source = PdfSource(path)
    except PdfSourceError as exc:
        # Open failure (corrupt, encrypted, zero-page): the document fails
        # before any output file is touched (M4).
        return DocumentOutcome(label=label, status=DocumentStatus.FAILED, failure=str(exc))

    # Bounds were already validated pre-flight; resolve again here so the
    # iteration list is derived from the freshly opened document.
    selected = (
        tuple(range(1, source.page_count + 1))
        if page_selection is None
        else page_selection.resolve(source.page_count)
    )
    output_path = derive_output_path(path)
    warnings: list[str] = []
    failure: str | None = None
    display.start(path, len(selected))
    front_matter = render_front_matter(
        path.name,
        model_name,
        datetime.now(),
        pages=page_selection.to_spec() if page_selection is not None else None,
        grounding=bbox,
    )
    extractor = FigureExtractor(path, keep_labels=keep_labels) if bbox else None
    try:
        with MarkdownOutput(output_path, front_matter, pdf_output=True) as output:
            for page_no in selected:
                index = page_no - 1
                try:
                    raster = source.render_page(index)
                except RasterError as exc:
                    output.append_pdf_page(page_no, "")
                    warnings.append(
                        f"page {page_no}: rasterization failed, skipping ({exc})"
                    )
                    display.tick(path)
                    continue

                try:
                    result = client.ocr_image(
                        page=str(page_no), image_png=raster, grounding=bbox
                    )
                except OCRAbortError as exc:
                    # Document-level abort: pages already appended stay on disk
                    # (kickoff R6, per document); the rest of the run continues
                    # (M5).
                    output.append_pdf_page(page_no, "")
                    failure = str(exc)
                    break

                text = result.text
                if extractor is not None:
                    processed = extractor.process_page(text, raster)
                    text = processed.text
                    warnings.extend(
                        f"page {page_no}: {warning}"
                        for warning in processed.warnings
                    )
                if result.status is PageStatus.EMPTY:
                    warnings.append(f"page {page_no}: empty OCR response")
                elif result.status is PageStatus.TRUNCATED:
                    warnings.append(
                        f"page {page_no}: OCR response truncated "
                        f"(generation limit reached)"
                    )
                output.append_pdf_page(page_no, text)
                display.tick(path)
    finally:
        source.close()
        display.finish(path)

    if failure is not None:
        return DocumentOutcome(
            label=label,
            status=DocumentStatus.FAILED,
            failure=failure,
            warnings=tuple(warnings),
        )
    status = DocumentStatus.PARTIAL if warnings else DocumentStatus.OK
    return DocumentOutcome(label=label, status=status, warnings=tuple(warnings))