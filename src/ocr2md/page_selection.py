"""Page-selection parsing and validation for PDF conversions.

Pure domain logic: no I/O, no pdfium, no argparse. Syntax validation happens
at parse time; bounds validation happens separately, once a document's page
count is known. Selections are stored as merged intervals (sorted, overlapping
and adjacent ranges coalesced) so bounds can be checked on endpoints before
any range is expanded into individual pages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_DIGITS = re.compile(r"[0-9]+")
# Any number with more digits than this exceeds any realistic page count, so
# it is kept as a sentinel that bounds validation will reject rather than
# risking Python's int-string conversion limit on absurd inputs.
_MAX_DIGITS = 18
_HUGE = 10**_MAX_DIGITS


class PageSelectionError(ValueError):
    """Invalid page selection: bad syntax, or a page beyond the document."""


@dataclass(frozen=True)
class PageSelection:
    """A parsed page selection as merged 1-based intervals."""

    intervals: tuple[tuple[int, int], ...]

    def resolve(self, page_count: int) -> tuple[int, ...]:
        """Expand to sorted, deduplicated 1-based page numbers.

        Raises :class:`PageSelectionError` naming the first page beyond
        ``page_count``.
        """
        for start, end in self.intervals:
            if end > page_count:
                offending = max(start, page_count + 1)
                raise PageSelectionError(
                    f"page {offending} is out of range: "
                    f"document has {page_count} page(s)"
                )
        return tuple(
            page for start, end in self.intervals for page in range(start, end + 1)
        )

    def to_spec(self) -> str:
        """Canonical print-dialog form: sorted, deduplicated, runs compressed."""
        parts = []
        for start, end in self.intervals:
            parts.append(str(start) if start == end else f"{start}-{end}")
        return ",".join(parts)

    def __str__(self) -> str:
        return self.to_spec()


def parse_page_selection(spec: str) -> PageSelection:
    """Parse a print-dialog style spec such as ``1,2,3,7-10,15``.

    Whitespace around commas and dashes is tolerated, as are leading zeros
    and single-page ranges. Empty specs, empty tokens, non-numeric tokens,
    zero or negative pages, reversed ranges, and open-ended ranges are
    rejected.
    """
    if not spec.strip():
        raise PageSelectionError("page selection must not be empty")
    intervals: list[tuple[int, int]] = []
    for raw_token in spec.split(","):
        token = raw_token.strip()
        if not token:
            raise PageSelectionError(
                f"invalid page selection {spec!r}: empty entry"
            )
        parts = token.split("-")
        if len(parts) == 1:
            start = end = _parse_number(parts[0].strip(), token)
        elif len(parts) == 2:
            start = _parse_number(parts[0].strip(), token)
            end = _parse_number(parts[1].strip(), token)
            if start > end:
                raise PageSelectionError(
                    f"invalid page selection {spec!r}: "
                    f"range {token!r} is reversed"
                )
        else:
            raise PageSelectionError(
                f"invalid page selection {spec!r}: malformed entry {token!r}"
            )
        intervals.append((start, end))
    return PageSelection(intervals=tuple(_merge(intervals)))


def _parse_number(text: str, token: str) -> int:
    if not _DIGITS.fullmatch(text):
        raise PageSelectionError(
            f"invalid page selection: malformed entry {token!r}"
        )
    value = _HUGE if len(text) > _MAX_DIGITS else int(text)
    if value < 1:
        raise PageSelectionError(
            f"invalid page selection: page numbers start at 1, got {token!r}"
        )
    return value


def _merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged
