"""Multi-document progress display and name truncation (M6, M7).

One line per in-flight document — ``<name> [<bar>] N/M`` — on stderr, updated
in place. A single coordinator object serializes every stream write so worker
threads can never interleave output. Warnings are never printed here: they
are deferred to the end-of-run summary (M8). stdout is never touched.
"""

from __future__ import annotations

import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

BAR_WIDTH = 30
NAME_LIMIT = 30

# ANSI helpers for the in-place block redraw (TTY mode only).
_MOVE_UP = "\x1b[{rows}A"
_CLEAR_DOWN = "\x1b[0J"


def truncate_name(stem: str) -> str:
    """Cap a display name at 30 characters by middle elision (M7).

    Stems of at most 30 characters are unchanged; longer stems become the
    first 14 characters, ``...``, and the last 13 characters (exactly 30).
    """
    if len(stem) <= NAME_LIMIT:
        return stem
    return f"{stem[:14]}...{stem[-13:]}"


@dataclass
class _DocumentLine:
    name: str
    total: int
    done: int = 0
    finished: bool = False


class DisplayCoordinator:
    """Renders one progress line per in-flight document (M6).

    ``start`` registers a document, ``tick`` advances one page, ``finish``
    marks a document done (its line is retired when the next document starts),
    and ``finish_run`` ends the display block. All methods are safe to call
    from worker threads: the coordinator owns the stream exclusively and
    writes each render as a single write call.
    """

    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream = stream if stream is not None else sys.stderr
        self._is_tty = bool(getattr(self._stream, "isatty", lambda: False)())
        self._lock = threading.Lock()
        self._lines: dict[Path, _DocumentLine] = {}
        self._height = 0  # lines written by the last render (TTY block size)
        self._rendered = False

    def start(self, document: Path, total_pages: int) -> None:
        with self._lock:
            # Retire finished documents when a new one starts (M6).
            for path in [p for p, line in self._lines.items() if line.finished]:
                del self._lines[path]
            self._lines[document] = _DocumentLine(
                name=truncate_name(document.stem), total=total_pages
            )
            if self._is_tty:
                self._render()

    def tick(self, document: Path) -> None:
        with self._lock:
            line = self._lines.get(document)
            if line is None:
                return
            line.done = min(line.done + 1, line.total)
            if self._is_tty:
                self._render()
            else:
                # Piped/redirected stderr: one line per update keeps logs sane.
                self._stream.write(self._format(line) + "\n")
                self._stream.flush()

    def finish(self, document: Path) -> None:
        with self._lock:
            line = self._lines.get(document)
            if line is not None:
                line.finished = True

    def finish_run(self) -> None:
        with self._lock:
            if self._is_tty and self._rendered:
                self._stream.write("\n")
                self._stream.flush()
            self._rendered = False
            self._height = 0

    def _format(self, line: _DocumentLine) -> str:
        filled = (
            round(BAR_WIDTH * line.done / line.total) if line.total else BAR_WIDTH
        )
        bar = "#" * filled + "-" * (BAR_WIDTH - filled)
        return f"{line.name} [{bar}] {line.done}/{line.total}"

    def _render(self) -> None:
        """Rewrite the whole block in one write (single-writer serialization)."""
        if self._rendered and self._is_tty:
            prefix = ""
            if self._height > 1:
                prefix += _MOVE_UP.format(rows=self._height - 1)
            prefix += "\r" + _CLEAR_DOWN
        else:
            prefix = ""
        block = prefix + "\n".join(self._format(line) for line in self._lines.values())
        self._height = len(self._lines)
        self._stream.write(block)
        self._stream.flush()
        self._rendered = True