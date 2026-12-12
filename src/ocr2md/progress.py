"""Stderr progress reporting for PDF conversion (R8).

The progress bar is a fixed-width in-place line ``page [bar] N/N`` written to
stderr and updated once per page (no idle spinning). Warnings print to stderr
without corrupting the bar. Nothing here ever touches stdout.
"""

from __future__ import annotations

import sys
from typing import TextIO

BAR_WIDTH = 30


def warn(message: str) -> None:
    """Print a warning to stderr (stdout stays clean)."""
    print(f"warning: {message}", file=sys.stderr)


class ProgressBar:
    """``page [bar] N/N`` progress line on stderr, updated per page."""

    def __init__(self, total: int, stream: TextIO | None = None) -> None:
        self._total = total
        self._stream = stream if stream is not None else sys.stderr
        self._done = 0
        self._is_tty = bool(getattr(self._stream, "isatty", lambda: False)())
        self._rendered = False

    def update(self, done: int) -> None:
        self._done = done
        self._render()

    def warn(self, message: str) -> None:
        """Print a warning on its own line, then redraw the bar below it."""
        if self._rendered:
            self._stream.write("\r")
        print(f"warning: {message}", file=self._stream)
        if self._rendered:
            self._render()

    def finish(self) -> None:
        """End the in-place line so later output starts on a fresh line."""
        if self._rendered and self._is_tty:
            self._stream.write("\n")
        self._rendered = False

    def _render(self) -> None:
        filled = (
            round(BAR_WIDTH * self._done / self._total)
            if self._total
            else BAR_WIDTH
        )
        bar = "#" * filled + "-" * (BAR_WIDTH - filled)
        line = f"page [{bar}] {self._done}/{self._total}"
        if self._is_tty:
            # In-place redraw; the caller ends the line with finish().
            self._stream.write("\r" + line)
        else:
            # Piped/redirected stderr: one line per update keeps logs sane.
            self._stream.write(line + "\n")
        self._stream.flush()
        self._rendered = True