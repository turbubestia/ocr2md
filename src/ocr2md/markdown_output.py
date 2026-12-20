"""Markdown output assembly (R3, R5, R6).

Derives the output path from the input, truncates the output at run start, and
appends each completed page's text with a ``---`` separator between consecutive
pages. Appends are flushed as they happen, so pages already written remain on
disk if a later page aborts the run.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

PAGE_SEPARATOR = "\n\n---\n\n"
OUTPUT_SUFFIX = " - ocr.md"


def derive_output_path(input_path: Path) -> Path:
    """Same folder, same base name, `` - ocr.md`` suffix (R3)."""
    return input_path.with_name(input_path.stem + OUTPUT_SUFFIX)


def render_front_matter(
    source_name: str,
    model: str,
    converted_at: datetime,
    pages: str | None = None,
) -> str:
    """YAML front matter recording the source file name, model, and time.

    When ``pages`` is given, a ``pages:`` line records the canonical page
    selection, distinguishing a partial conversion from a full-document one.
    """
    lines = [
        "---",
        f"source: {source_name}",
    ]
    if pages is not None:
        lines.append(f"pages: {pages}")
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
    """Incrementally-written Markdown output for one conversion run."""

    def __init__(self, path: Path, front_matter: str = "") -> None:
        self._path = path
        # Opening in "w" truncates any pre-existing output unconditionally (R6).
        self._handle = path.open("w", encoding="utf-8", newline="\n")
        if front_matter:
            self._handle.write(front_matter)
        self._pages_written = 0

    @property
    def path(self) -> Path:
        return self._path

    def append_page(self, text: str) -> None:
        """Append one completed page's text, then flush it to disk (R6)."""
        if self._pages_written:
            self._handle.write(PAGE_SEPARATOR)
        self._handle.write(text)
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._pages_written += 1

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> MarkdownOutput:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()