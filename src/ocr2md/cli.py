"""CLI entry point: PDF/image to Markdown conversion for a single file or a
wildcard pattern (M1-M9), with an optional --pages selection for a single PDF.

Conversion never prints: warnings and failures are deferred to the end-of-run
summary (M8). All diagnostics go to stderr; stdout stays clean.

Pages are converted by a single global pool bounded by --jobs (P1, P2);
assembly writes each document's pages in document order regardless of
completion order (P3).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version as package_version
from pathlib import Path

from .display import DisplayCoordinator
from .dispatch import PageFailure, PageResult as DispatchPageResult, run_plans
from .grounding import FigureExtractor
from .expand import (
    IMAGE_EXTENSIONS,
    PDF_EXTENSION,
    SUPPORTED_EXTENSIONS,
    expand_candidates,
    is_pattern,
)
from .markdown_output import MarkdownOutput, derive_output_path, render_front_matter
from .ocr_client import OCRClient, PageResult, PageStatus
from .page_selection import PageSelection, PageSelectionError, parse_page_selection
from .settings import (
    DEFAULT_PARALLEL,
    SettingsError,
    resolve_config,
    save_config,
)
from .pdf_source import PdfSource, PdfSourceError, normalize_image_to_png
from .report import DocumentOutcome, DocumentStatus, exit_code_for, render_summary


def _fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)


def _prompt_suffix() -> str | None:
    """Ask for an output suffix for a ``--pages`` run; ``None`` aborts.

    The prompt goes to stderr so stdout stays clean. An empty answer is a
    deliberate choice of no suffix. EOF (stdin closed or not a terminal)
    aborts instead of silently defaulting, so scripted runs must pass
    ``-s`` or ``--no-suffix`` explicitly.
    """
    print("Output suffix (leave empty for none): ", file=sys.stderr, end="", flush=True)
    line = sys.stdin.readline()
    if line == "":
        _fail(
            "--pages without -s/--suffix requires an interactive suffix "
            "prompt; pass -s TEXT or --no-suffix to run non-interactively"
        )
        return None
    return line.strip()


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
        default=None,
        metavar="N",
        help=(
            "maximum number of pages converted concurrently "
            f"(default: saved setting, or {DEFAULT_PARALLEL})"
        ),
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
    suffix_group = parser.add_mutually_exclusive_group()
    suffix_group.add_argument(
        "-s",
        "--suffix",
        metavar="TEXT",
        default=None,
        help=(
            "insert TEXT into the output name, e.g. 'doc - pages 1-3 - ocr.md' "
            "with figures in 'doc - pages 1-3/'; when --pages is given without "
            "-s/--suffix or --no-suffix, you are asked for it interactively"
        ),
    )
    suffix_group.add_argument(
        "--no-suffix",
        action="store_true",
        help="use the default output name even with --pages (skip the prompt)",
    )
    bbox_group = parser.add_mutually_exclusive_group()
    bbox_group.add_argument(
        "--bbox",
        action="store_true",
        help=(
            "use the grounding prompt, extract image and chart regions as PNG "
            "figures beside the Markdown output, and strip all other grounding "
            "labels (default)"
        ),
    )
    bbox_group.add_argument(
        "--bbox-keep",
        action="store_true",
        help=(
            "use the grounding prompt and extract image and chart regions as "
            "PNG figures beside the Markdown output, keeping all grounding "
            "labels"
        ),
    )
    bbox_group.add_argument(
        "--no-bbox",
        action="store_true",
        help=(
            "disable grounding: use the plain OCR prompt and write the "
            "response verbatim, without extracting figures"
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

    page_selection: PageSelection | None = None
    if args.pages is not None:
        try:
            page_selection = parse_page_selection(args.pages)
        except PageSelectionError as exc:
            _fail(str(exc))
            return 1

    try:
        config = resolve_config(args.model_url, args.model_name, args.jobs)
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
        # to learn its page count; planning re-opens it as usual.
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

    if (
        args.model_url is not None
        or args.model_name is not None
        or args.jobs is not None
    ):
        try:
            save_config(config)
        except SettingsError as exc:
            _fail(str(exc))
            return 1

    if args.suffix is not None:
        suffix = args.suffix
    elif args.no_suffix:
        suffix = ""
    elif page_selection is not None:
        suffix = _prompt_suffix()
        if suffix is None:
            return 1
    else:
        suffix = ""

    print(f"OCR server: {config.base_url}")
    print(f"OCR model: {config.model_name}")

    display = DisplayCoordinator()
    client = OCRClient(config.base_url, config.model_name)
    try:
        outcomes = _run(
            candidates,
            client,
            display,
            page_selection,
            config.model_name,
            not args.no_bbox,
            args.bbox_keep,
            config.parallel,
            suffix,
        )
    finally:
        display.finish_run()

    summary = render_summary(outcomes)
    if summary is not None:
        print(summary, file=sys.stderr)
    return exit_code_for(outcomes)


@dataclass(frozen=True)
class _PagePayload:
    """A page task's result: the OCR outcome plus the raster when grounding."""

    result: PageResult
    raster: bytes | None


@dataclass
class _Plan:
    """One candidate's page list, or a pre-computed failure outcome."""

    path: Path
    pages: list[int]
    outcome: DocumentOutcome | None = None


def _run(
    candidates: list[Path],
    client: OCRClient,
    display: DisplayCoordinator,
    page_selection: PageSelection | None,
    model_name: str,
    bbox: bool,
    keep_labels: bool,
    jobs: int,
    suffix: str = "",
) -> list[DocumentOutcome]:
    plans = [_plan(candidate, page_selection, display) for candidate in candidates]
    assemblers = [
        _Assembler(
            plan, display, model_name, page_selection, bbox, keep_labels, suffix
        )
        for plan in plans
    ]
    positions = [0] * len(plans)

    def consume(plan_index: int, result: DispatchPageResult[_PagePayload]) -> None:
        plan = plans[plan_index]
        page_no = plan.pages[positions[plan_index]]
        positions[plan_index] += 1
        assemblers[plan_index].consume(page_no, result)

    run_plans(
        [
            [_page_task(plan, page_no, client, bbox) for page_no in plan.pages]
            for plan in plans
        ],
        jobs,
        consume,
    )
    return [
        plan.outcome if plan.outcome is not None else assembler.finish()
        for plan, assembler in zip(plans, assemblers)
    ]


def _plan(
    path: Path,
    page_selection: PageSelection | None,
    display: DisplayCoordinator,
) -> _Plan:
    suffix = path.suffix.lower()
    if suffix == PDF_EXTENSION:
        try:
            source = PdfSource(path)
        except PdfSourceError as exc:
            # Open failure (corrupt, encrypted, zero-page): the document
            # fails before any output file is touched (M4).
            return _Plan(
                path,
                [],
                DocumentOutcome(
                    label=str(path), status=DocumentStatus.FAILED, failure=str(exc)
                ),
            )
        try:
            selected = (
                tuple(range(1, source.page_count + 1))
                if page_selection is None
                else page_selection.resolve(source.page_count)
            )
        except PageSelectionError as exc:
            return _Plan(
                path,
                [],
                DocumentOutcome(
                    label=str(path), status=DocumentStatus.FAILED, failure=str(exc)
                ),
            )
        finally:
            source.close()
        display.start(path, len(selected))
        return _Plan(path, list(selected))
    if suffix in IMAGE_EXTENSIONS:
        # An image counts as a single page (M6).
        display.start(path, 1)
        return _Plan(path, [1])
    # Unreachable through the CLI (plain paths validate, patterns filter),
    # but the isolation guarantee stays total.
    return _Plan(
        path,
        [],
        DocumentOutcome(
            label=str(path),
            status=DocumentStatus.FAILED,
            failure=f"unsupported file type: {suffix or '(no extension)'}",
        ),
    )


def _page_task(plan: _Plan, page_no: int, client: OCRClient, grounding: bool):
    """Build a page task: render + OCR only; no grounding, no writing."""
    path = plan.path
    if path.suffix.lower() == PDF_EXTENSION:

        def task() -> _PagePayload:
            source = PdfSource(path)
            try:
                raster = source.render_page(page_no - 1)
            finally:
                source.close()
            result = client.ocr_image(
                page=str(page_no), image_png=raster, grounding=grounding
            )
            return _PagePayload(result, raster if grounding else None)

        return task

    def task() -> _PagePayload:
        raster = normalize_image_to_png(path.read_bytes())
        result = client.ocr_image(
            page=path.name, image_png=raster, grounding=grounding
        )
        return _PagePayload(result, raster if grounding else None)

    return task


class _Assembler:
    """Writes one document's pages in document order as results arrive."""

    def __init__(
        self,
        plan: _Plan,
        display: DisplayCoordinator,
        model_name: str,
        page_selection: PageSelection | None,
        bbox: bool,
        keep_labels: bool,
        suffix: str = "",
    ) -> None:
        self._path = plan.path
        self._is_pdf = plan.path.suffix.lower() == PDF_EXTENSION
        self._suffix = suffix
        self._display = display
        self._warnings: list[str] = []
        self._notes: list[str] = []
        self._processed = 0
        self._output: MarkdownOutput | None = None
        self._extractor = (
            FigureExtractor(plan.path, suffix=suffix, keep_labels=keep_labels)
            if bbox
            else None
        )
        self._front_matter = render_front_matter(
            plan.path.name,
            model_name,
            datetime.now(),
            pages=(
                page_selection.to_spec()
                if self._is_pdf and page_selection is not None
                else None
            ),
            grounding=bbox,
        )

    def consume(
        self, page_no: int, result: DispatchPageResult[_PagePayload]
    ) -> None:
        if isinstance(result, PageFailure):
            self._warnings.append(self._label(page_no, result.diagnostic))
            self._write(
                page_no,
                f"Failed to process page {page_no}: {result.diagnostic}",
                processed=False,
            )
            return
        payload = result.value
        self._processed += 1
        text = payload.result.text
        if self._extractor is not None:
            processed = self._extractor.process_page(text, payload.raster)
            text = processed.text
            self._warnings.extend(
                self._label(page_no, warning) for warning in processed.warnings
            )
        if payload.result.status is PageStatus.TRUNCATED:
            self._warnings.append(
                self._label(
                    page_no,
                    "OCR response truncated (generation limit reached) "
                    f"after {payload.result.attempts} attempts",
                )
            )
        else:
            if payload.result.attempts > 1:
                detail = (
                    "succeeded"
                    if payload.result.status is PageStatus.SUCCESS
                    else "empty response"
                )
                self._notes.append(
                    self._label(
                        page_no,
                        f"OCR response truncated; {detail} on "
                        f"attempt {payload.result.attempts}",
                    )
                )
            if payload.result.status is PageStatus.EMPTY:
                self._warnings.append(self._label(page_no, "empty OCR response"))
        self._write(page_no, text, processed=True)

    def _label(self, page_no: int, message: str) -> str:
        # PDFs warn by page number; standalone images by file name (M6).
        return (
            f"page {page_no}: {message}"
            if self._is_pdf
            else f"{self._path.name}: {message}"
        )

    def finish(self) -> DocumentOutcome:
        if self._output is not None:
            self._output.close()
        self._display.finish(self._path)
        if self._processed == 0:
            return DocumentOutcome(
                label=str(self._path),
                status=DocumentStatus.FAILED,
                failure=self._warnings[0] if self._warnings else "no pages processed",
                warnings=tuple(self._warnings),
                notes=tuple(self._notes),
            )
        status = DocumentStatus.PARTIAL if self._warnings else DocumentStatus.OK
        return DocumentOutcome(
            label=str(self._path),
            status=status,
            warnings=tuple(self._warnings),
            notes=tuple(self._notes),
        )

    def _write(self, page_no: int, text: str, *, processed: bool) -> None:
        if self._output is None:
            self._output = MarkdownOutput(
                derive_output_path(self._path, self._suffix),
                self._front_matter,
                pdf_output=self._is_pdf,
            )
        if self._is_pdf:
            self._output.append_pdf_page(page_no, text, processed=processed)
        else:
            self._output.append_page(text, processed=processed)
        self._display.tick(self._path)
