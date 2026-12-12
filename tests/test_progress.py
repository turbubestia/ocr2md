"""Unit tests for stderr progress reporting (R8)."""

from __future__ import annotations

import re

from ocr2md.progress import BAR_WIDTH, ProgressBar

BAR_PATTERN = re.compile(rf"^page \[[-#]{{{BAR_WIDTH}}}\] (\d+)/(\d+)$")


class TtyStream:
    """Minimal text stream that claims to be a terminal."""

    def __init__(self) -> None:
        self.chunks: list[str] = []

    def isatty(self) -> bool:
        return True

    def write(self, text: str) -> int:
        self.chunks.append(text)
        return len(text)

    def flush(self) -> None:
        pass

    @property
    def text(self) -> str:
        return "".join(self.chunks)


def test_pipe_mode_renders_full_bar_line_per_update(capsys):
    import sys

    bar = ProgressBar(3, stream=sys.stderr)
    bar.update(1)
    bar.update(3)
    bar.finish()

    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 2
    match = BAR_PATTERN.match(lines[0])
    assert match and match.groups() == ("1", "3")
    match = BAR_PATTERN.match(lines[1])
    assert match and match.groups() == ("3", "3")


def test_completed_bar_is_all_segments_filled(capsys):
    import sys

    bar = ProgressBar(2, stream=sys.stderr)
    bar.update(2)

    expected = f"page [{'#' * BAR_WIDTH}] 2/2"
    assert capsys.readouterr().err.strip() == expected


def test_tty_mode_redraws_in_place_and_finishes_with_newline():
    stream = TtyStream()
    bar = ProgressBar(2, stream=stream)
    bar.update(1)
    bar.update(2)
    bar.finish()

    assert "\r" in stream.text
    assert stream.text.count("page [") == 2
    assert stream.text.endswith("\n")
    # Each redraw is a fixed-width segment bar.
    for match in re.finditer(r"page \[([-#]+)\]", stream.text):
        assert len(match.group(1)) == BAR_WIDTH


def test_warning_does_not_corrupt_the_bar():
    import sys

    stream = TtyStream()
    bar = ProgressBar(3, stream=stream)
    bar.update(1)
    bar.warn("page 2: empty OCR response")
    bar.update(2)
    bar.finish()

    text = stream.text
    assert "warning: page 2: empty OCR response" in text
    # The bar is redrawn after the warning line.
    warning_at = text.index("warning:")
    assert text.count("page [") == 3
    assert text.rindex("page [") > warning_at