"""Unit tests for the multi-document display and name truncation (M6, M7)."""

from __future__ import annotations

from ocr2md.display import BAR_WIDTH, DisplayCoordinator, truncate_name


class FakeStream:
    """Text stream that records writes; TTY behavior is configurable."""

    def __init__(self, tty: bool):
        self._tty = tty
        self.chunks: list[str] = []

    def isatty(self) -> bool:
        return self._tty

    def write(self, text: str) -> int:
        self.chunks.append(text)
        return len(text)

    def flush(self) -> None:
        pass

    @property
    def text(self) -> str:
        return "".join(self.chunks)

    @property
    def last(self) -> str:
        return self.chunks[-1] if self.chunks else ""


def bar(filled: int) -> str:
    return "#" * filled + "-" * (BAR_WIDTH - filled)


# --- M7: truncation -----------------------------------------------------------------


def test_short_stem_unchanged():
    assert truncate_name("report") == "report"


def test_stem_of_exactly_30_characters_unchanged():
    stem = "a" * 30

    assert truncate_name(stem) == stem


def test_stem_of_31_characters_is_elided_to_exactly_30():
    stem = "a" * 14 + "MIDL" + "b" * 13
    assert len(stem) == 31

    truncated = truncate_name(stem)

    assert truncated == "a" * 14 + "..." + "b" * 13
    assert len(truncated) == 30


def test_user_example():
    assert (
        truncate_name("some long document name to convert")
        == "some long docu...me to convert"
    )


# --- M6: coordinator, piped (non-TTY) mode -------------------------------------------


def test_pipe_mode_writes_one_line_per_tick(tmp_path):
    stream = FakeStream(tty=False)
    display = DisplayCoordinator(stream=stream)
    doc = tmp_path / "doc.pdf"

    display.start(doc, 2)
    display.tick(doc)
    display.tick(doc)
    display.finish(doc)
    display.finish_run()

    assert stream.chunks == [
        f"doc [{bar(15)}] 1/2\n",
        f"doc [{bar(30)}] 2/2\n",
    ]


def test_pipe_mode_image_counts_one_page(tmp_path):
    stream = FakeStream(tty=False)
    display = DisplayCoordinator(stream=stream)
    img = tmp_path / "scan.png"

    display.start(img, 1)
    display.tick(img)
    display.finish_run()

    assert stream.chunks == [f"scan [{bar(30)}] 1/1\n"]


def test_pipe_mode_start_and_finish_are_silent(tmp_path):
    stream = FakeStream(tty=False)
    display = DisplayCoordinator(stream=stream)
    doc = tmp_path / "doc.pdf"

    display.start(doc, 1)
    display.finish(doc)

    assert stream.chunks == []


def test_tick_for_unknown_document_is_ignored(tmp_path):
    stream = FakeStream(tty=False)
    display = DisplayCoordinator(stream=stream)

    display.tick(tmp_path / "ghost.pdf")

    assert stream.chunks == []


# --- M6: coordinator, TTY mode ---------------------------------------------------------


def test_tty_mode_shows_one_line_per_in_flight_document(tmp_path):
    stream = FakeStream(tty=True)
    display = DisplayCoordinator(stream=stream)
    docs = [tmp_path / f"doc-{letter}.pdf" for letter in "abc"]

    for doc in docs:
        display.start(doc, 2)
        display.tick(doc)

    # All three in-flight documents are visible in the latest render, and each
    # event produced exactly one write (single-writer serialization).
    for doc in docs:
        assert f"{doc.stem} [{bar(15)}] 1/2" in stream.last
    assert len(stream.chunks) == 6


def test_tty_mode_retires_finished_documents_on_next_start(tmp_path):
    stream = FakeStream(tty=True)
    display = DisplayCoordinator(stream=stream)
    doc_a = tmp_path / "doc-a.pdf"
    doc_b = tmp_path / "doc-b.pdf"

    display.start(doc_a, 1)
    display.tick(doc_a)
    display.finish(doc_a)
    display.start(doc_b, 1)

    assert "doc-a" not in stream.last
    assert f"doc-b [{bar(0)}] 0/1" in stream.last


def test_tty_mode_renders_current_state_and_ends_with_newline(tmp_path):
    stream = FakeStream(tty=True)
    display = DisplayCoordinator(stream=stream)
    doc = tmp_path / "doc.pdf"

    display.start(doc, 3)
    display.tick(doc)
    display.tick(doc)
    render = stream.last
    display.finish_run()

    assert f"doc [{bar(20)}] 2/3" in render
    assert stream.text.endswith("\n")


def test_tty_mode_finish_run_without_render_writes_nothing():
    stream = FakeStream(tty=True)
    display = DisplayCoordinator(stream=stream)

    display.finish_run()

    assert stream.chunks == []