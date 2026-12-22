"""Grounding-mode figure extraction (B3-B8, B11).

Grounding responses prefix each block with a placeholder such as
``![image](80,285,460,545)`` giving its label and bounding box in page
coordinates normalized to 0-1000, followed on the same line by the block's
content. ``image`` and ``chart`` placeholders are extracted: the region is
cropped from the raster sent to the server and saved as a PNG in a
stem-named folder beside the output, and the placeholder is rewritten as an
image link. For ``image`` the same-line content (or, when empty, the
following line) becomes the alt text; for ``chart`` the alt text is empty
and, unless ``keep_labels`` is set, a complete ``<table>…</table>`` span
belonging to the chart is dropped (an unclosed table is kept for
debugging). With ``keep_labels`` the other labels (including
``image+``/``chart+`` continuations) pass through verbatim; without it
their placeholder prefix is stripped, keeping the content, and lines with
no content are dropped.

Pillow's lazy plugin initialization is not thread-safe (see pdf_source.py),
so decoding and cropping run under the shared native lock.
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .pdf_source import _NATIVE_LOCK

_PLACEHOLDER_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]*)\)(.*)$")
_COORD_MAX = 1000
_FIGURE_LABELS = frozenset({"image", "chart"})


@dataclass(frozen=True)
class _Placeholder:
    label: str
    raw_coords: str
    remainder: str


@dataclass(frozen=True)
class GroundingResult:
    """Rewritten page text plus the warnings raised while processing it."""

    text: str
    warnings: tuple[str, ...]


class FigureExtractor:
    """Extracts ``image`` and ``chart`` figures from one document's responses.

    Numbering starts at 1 and continues across pages in document order; a
    number is consumed even when a box is invalid or a write fails, so
    numbering may contain gaps.
    """

    def __init__(
        self, input_path: Path, *, suffix: str = "", keep_labels: bool = False
    ) -> None:
        folder_name = input_path.stem + (f" - {suffix}" if suffix else "")
        self._folder = input_path.with_name(folder_name)
        self._link_prefix = _escape_link_destination(folder_name) + "/"
        self._keep_labels = keep_labels
        self._next_number = 1

    def process_page(self, text: str, raster_png: bytes) -> GroundingResult:
        lines = text.split("\n")
        output: list[str] = []
        warnings: list[str] = []
        image: Image.Image | None = None
        index = 0
        while index < len(lines):
            placeholder = _parse_placeholder(lines[index])
            if placeholder is None:
                output.append(lines[index])
                index += 1
                continue
            if placeholder.label not in _FIGURE_LABELS:
                if self._keep_labels or placeholder.remainder.strip():
                    output.append(
                        lines[index]
                        if self._keep_labels
                        else placeholder.remainder.strip()
                    )
                index += 1
                continue
            number = self._next_number
            self._next_number += 1
            box = _parse_box(placeholder.raw_coords)
            if box is None:
                warnings.append(
                    f"invalid bounding box {placeholder.raw_coords!r} "
                    f"for {placeholder.label} placeholder, skipping figure {number}"
                )
                output.append(lines[index])
                index += 1
                continue
            if image is None:
                try:
                    with _NATIVE_LOCK, Image.open(io.BytesIO(raster_png)) as source:
                        image = source.convert("RGB")
                except Exception as exc:
                    warnings.append(
                        f"cannot decode raster for figure {number}: {exc}"
                    )
                    output.append(lines[index])
                    index += 1
                    continue
            try:
                self._write_figure(image, box, number)
            except OSError as exc:
                warnings.append(
                    f"cannot write figure {number}: {exc}"
                )
                output.append(lines[index])
                index += 1
                continue
            if placeholder.label == "chart":
                output.append(f"![]({self._link_prefix}figure-{number}.png)")
                if self._keep_labels:
                    if placeholder.remainder.strip():
                        output.append(placeholder.remainder.strip())
                    index += 1
                else:
                    index = _drop_chart_table(lines, index, placeholder.remainder, output)
            else:
                alt, consumed = _take_alt_text(lines, index, placeholder.remainder)
                output.append(f"![{alt}]({self._link_prefix}figure-{number}.png)")
                index += 2 if consumed else 1
        return GroundingResult(text="\n".join(output), warnings=tuple(warnings))

    def _write_figure(
        self, image: Image.Image, box: tuple[int, int, int, int], number: int
    ) -> None:
        width, height = image.size
        left = max(0, math.floor(box[0] / _COORD_MAX * width))
        top = max(0, math.floor(box[1] / _COORD_MAX * height))
        right = min(width, math.ceil(box[2] / _COORD_MAX * width))
        bottom = min(height, math.ceil(box[3] / _COORD_MAX * height))
        with _NATIVE_LOCK:
            self._folder.mkdir(parents=True, exist_ok=True)
            image.crop((left, top, right, bottom)).save(
                self._folder / f"figure-{number}.png", format="PNG"
            )


def _escape_link_destination(name: str) -> str:
    """Escape a folder name for use inside a Markdown link destination.

    Backslashes and parentheses are backslash-escaped, and spaces are
    percent-encoded as ``%20``: a raw space terminates the destination in
    most renderers, so ``my document - pages 1-3`` must be written as
    ``my%20document%20-%20pages%201-3`` for the link to resolve.
    """
    escaped = name.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return escaped.replace(" ", "%20")


def _parse_placeholder(line: str) -> _Placeholder | None:
    match = _PLACEHOLDER_RE.match(line.strip())
    if match is None:
        return None
    return _Placeholder(
        label=match.group(1), raw_coords=match.group(2), remainder=match.group(3)
    )


def _parse_box(raw_coords: str) -> tuple[int, int, int, int] | None:
    parts = raw_coords.split(",")
    if len(parts) != 4:
        return None
    try:
        x1, y1, x2, y2 = (int(part.strip()) for part in parts)
    except ValueError:
        return None
    if any(value < 0 or value > _COORD_MAX for value in (x1, y1, x2, y2)):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


_TABLE_OPEN_RE = re.compile(r"<table\b", re.IGNORECASE)
_TABLE_CLOSE_RE = re.compile(r"</table\s*>", re.IGNORECASE)


def _drop_chart_table(
    lines: list[str], index: int, remainder: str, output: list[str]
) -> int:
    """Drop a complete ``<table>…</table>`` span belonging to a chart.

    The span starts at the first ``<table`` in the placeholder's remainder
    or, when the remainder is blank, on a following line, and ends at the
    first ``</table>`` at or after it. Text preceding ``<table`` on the
    opening line is kept. Returns the next unconsumed line index. When no
    complete span exists (no opening, or no closing), the remainder is kept
    and following lines flow through the main loop unchanged.
    """
    if remainder.strip():
        opening = _TABLE_OPEN_RE.search(remainder)
        if opening is None:
            output.append(remainder.strip())
            return index + 1
        if _TABLE_CLOSE_RE.search(remainder, opening.end()):
            prefix = remainder[: opening.start()].strip()
            if prefix:
                output.append(prefix)
            return index + 1
        end = _consume_table_lines(lines, index + 1)
        if end is not None:
            prefix = remainder[: opening.start()].strip()
            if prefix:
                output.append(prefix)
            return end
        output.append(remainder.strip())
        return index + 1
    if index + 1 >= len(lines):
        return index + 1
    following = lines[index + 1]
    opening = _TABLE_OPEN_RE.search(following)
    if opening is None:
        return index + 1
    if _TABLE_CLOSE_RE.search(following, opening.end()):
        return index + 2
    end = _consume_table_lines(lines, index + 2)
    # Unclosed: return index + 1 so the main loop emits the table lines.
    return end if end is not None else index + 1


def _consume_table_lines(lines: list[str], index: int) -> int | None:
    """Advance past lines until one contains ``</table>``.

    Returns the next unconsumed index, or ``None`` when no closing tag
    appears (the table is unclosed and must be kept for debugging).
    """
    while index < len(lines):
        if _TABLE_CLOSE_RE.search(lines[index]):
            return index + 1
        index += 1
    return None


def _take_alt_text(
    lines: list[str], index: int, remainder: str
) -> tuple[str, bool]:
    """Return (alt text, whether the next line was consumed).

    The same-line remainder is the alt text when non-blank; otherwise the
    following line is used when it is non-blank and not itself a placeholder.
    """
    if remainder.strip():
        return remainder.strip(), False
    if index + 1 >= len(lines):
        return "", False
    following = lines[index + 1]
    if not following.strip() or _parse_placeholder(following) is not None:
        return "", False
    return following.strip(), True
