"""Markdown output assembly (R3, R5, R6).

Derives the output path from the input and creates the output lazily on the
first processed page, so a document with no processed page leaves any
pre-existing output untouched. PDF output uses numbered HTML page-break
markers; generic page appends retain the ``---`` separator. Appends are
flushed as they happen, so pages already written remain on disk if a later
page fails.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

PAGE_SEPARATOR = "\n\n---\n\n"
OUTPUT_SUFFIX = " - ocr.md"
PDF_PAGE_BREAK_STYLE = """<style>
  .page-break {
    display: flex;
    align-items: center;
    text-align: center;
    color: #888;
    font-size: 0.85em;
    margin: 2em 0;
    page-break-before: always;
    break-before: page;
  }
  .page-break::before,
  .page-break::after {
    content: "";
    flex: 1;
    border-bottom: 1px solid #ccc;
  }
  .page-break::before { margin-right: 1em; }
  .page-break::after { margin-left: 1em; }
</style>

"""


def derive_output_path(input_path: Path, suffix: str = "") -> Path:
    """Same folder, same base name, `` - ocr.md`` suffix (R3).

    A non-empty ``suffix`` is inserted between the base name and the
    `` - ocr.md`` marker, e.g. ``doc - pages 1-3 - ocr.md``.
    """
    base = input_path.stem + (f" - {suffix}" if suffix else "")
    return input_path.with_name(base + OUTPUT_SUFFIX)


def render_front_matter(
    source_name: str,
    model: str,
    converted_at: datetime,
    pages: str | None = None,
    grounding: bool = False,
) -> str:
    """YAML front matter recording the source file name, model, and time.

    When ``pages`` is given, a ``pages:`` line records the canonical page
    selection, distinguishing a partial conversion from a full-document one.
    When ``grounding`` is set, a ``grounding: true`` line records that the
    conversion used the grounding prompt (B9).
    """
    lines = [
        "---",
        f"source: {source_name}",
    ]
    if pages is not None:
        lines.append(f"pages: {pages}")
    if grounding:
        lines.append("grounding: true")
    lines.extend(
        [
            f"model: {model}",
            f"converted: {converted_at.isoformat(timespec='seconds')}",
            "---",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


class MarkdownOutput:
    """Incrementally-written Markdown output for one conversion run.

    The file is created lazily on the first processed page: failed pages
    arriving before it are buffered in memory and written in order once the
    file opens. A writer that only receives failed pages never creates the
    file, leaving any pre-existing output untouched.
    """

    def __init__(
        self, path: Path, front_matter: str = "", *, pdf_output: bool = False
    ) -> None:
        self._path = path
        self._pdf_output = pdf_output
        self._front_matter = front_matter
        self._handle: object | None = None
        self._pending: list[tuple[int | None, str]] = []
        self._pages_written = 0

    @property
    def path(self) -> Path:
        return self._path

    def append_page(self, text: str, *, processed: bool = True) -> None:
        """Append one page's text, then flush it to disk (R6).

        ``processed`` marks a page that produced an OCR result; failed pages
        are buffered until the first processed page opens the file.
        """
        if not processed and self._handle is None:
            self._pending.append((None, text))
            return
        self._open()
        if self._pages_written:
            self._handle.write(PAGE_SEPARATOR)
        self._handle.write(text)
        self._flush()
        self._pages_written += 1

    def append_pdf_page(
        self, page_number: int, text: str, *, processed: bool = True
    ) -> None:
        """Append PDF page text, retaining its source page number on failure."""
        if not self._pdf_output:
            raise RuntimeError("PDF page output requires pdf_output=True")
        if page_number < 1:
            raise ValueError("page_number must be at least 1")
        if not processed and self._handle is None:
            self._pending.append((page_number, text))
            return
        self._open()
        if page_number > 1:
            self._handle.write(
                f'\n\n<div class="page-break">page {page_number}</div>\n\n'
            )
        self._handle.write(text)
        self._flush()

    def _open(self) -> None:
        if self._handle is not None:
            return
        # Opening in "w" truncates any pre-existing output (R6).
        self._handle = self._path.open("w", encoding="utf-8", newline="\n")
        if self._front_matter:
            self._handle.write(self._front_matter)
        if self._pdf_output:
            self._handle.write(PDF_PAGE_BREAK_STYLE)
        pending, self._pending = self._pending, []
        for page_number, text in pending:
            if page_number is None:
                if self._pages_written:
                    self._handle.write(PAGE_SEPARATOR)
                self._handle.write(text)
                self._pages_written += 1
            else:
                if page_number > 1:
                    self._handle.write(
                        f'\n\n<div class="page-break">page {page_number}</div>\n\n'
                    )
                self._handle.write(text)
        self._flush()

    def _flush(self) -> None:
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> MarkdownOutput:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()