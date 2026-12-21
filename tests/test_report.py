"""Unit tests for the outcome model and summary rendering (M8, M9)."""

from __future__ import annotations

from ocr2md.report import (
    DocumentOutcome,
    DocumentStatus,
    exit_code_for,
    render_summary,
)


def test_clean_run_renders_nothing():
    outcomes = [
        DocumentOutcome("a.pdf", DocumentStatus.OK),
        DocumentOutcome("b.pdf", DocumentStatus.OK),
    ]

    assert render_summary(outcomes) is None


def test_warning_document_lists_warnings_under_label():
    outcomes = [
        DocumentOutcome(
            "doc-a.pdf",
            DocumentStatus.PARTIAL,
            warnings=("page 3: empty OCR response",),
        )
    ]

    summary = render_summary(outcomes)

    assert summary is not None
    assert "summary:" in summary
    assert "doc-a.pdf:" in summary
    assert "  warning: page 3: empty OCR response" in summary
    assert "1 document(s): 0 ok, 1 partial, 0 failed; 1 warning(s)" in summary


def test_failed_document_without_warnings_uses_inline_form():
    outcomes = [DocumentOutcome("doc-b.pdf", DocumentStatus.FAILED, failure="boom")]

    summary = render_summary(outcomes)

    assert summary is not None
    assert "doc-b.pdf: failed — boom" in summary


def test_failed_document_with_warnings_lists_both():
    outcomes = [
        DocumentOutcome(
            "doc-b.pdf",
            DocumentStatus.FAILED,
            warnings=("page 1: empty OCR response",),
            failure="boom",
        )
    ]

    summary = render_summary(outcomes)

    assert summary is not None
    assert "doc-b.pdf:" in summary
    assert "  warning: page 1: empty OCR response" in summary
    assert "  failed — boom" in summary


def test_documents_are_ordered_by_label():
    outcomes = [
        DocumentOutcome("doc-c.pdf", DocumentStatus.FAILED, failure="x"),
        DocumentOutcome("doc-a.pdf", DocumentStatus.PARTIAL, warnings=("w",)),
    ]

    summary = render_summary(outcomes)

    assert summary is not None
    assert summary.index("doc-a.pdf:") < summary.index("doc-c.pdf:")


def test_count_line_totals():
    outcomes = [
        DocumentOutcome("a.pdf", DocumentStatus.OK),
        DocumentOutcome("b.pdf", DocumentStatus.OK),
        DocumentOutcome(
            "c.pdf", DocumentStatus.PARTIAL, warnings=("w1", "w2")
        ),
        DocumentOutcome("d.pdf", DocumentStatus.FAILED, failure="boom"),
    ]

    summary = render_summary(outcomes)

    assert summary is not None
    assert "4 document(s): 2 ok, 1 partial, 1 failed; 2 warning(s)" in summary


def test_notes_only_run_still_renders_summary():
    outcomes = [
        DocumentOutcome(
            "doc-a.pdf",
            DocumentStatus.OK,
            notes=("page 1: OCR response truncated; succeeded on attempt 2",),
        )
    ]

    summary = render_summary(outcomes)

    assert summary is not None
    assert "doc-a.pdf:" in summary
    assert "  note: page 1: OCR response truncated; succeeded on attempt 2" in summary
    assert "1 document(s): 1 ok, 0 partial, 0 failed; 0 warning(s)" in summary


def test_notes_do_not_change_count_line_or_exit_code():
    outcomes = [
        DocumentOutcome(
            "a.pdf",
            DocumentStatus.OK,
            notes=("page 1: OCR response truncated; succeeded on attempt 2",),
        ),
        DocumentOutcome(
            "b.pdf", DocumentStatus.PARTIAL, warnings=("page 1: empty OCR response",)
        ),
    ]

    summary = render_summary(outcomes)

    assert summary is not None
    assert "2 document(s): 1 ok, 1 partial, 0 failed; 1 warning(s)" in summary
    assert exit_code_for(outcomes) == 0


def test_notes_render_alongside_warnings():
    outcomes = [
        DocumentOutcome(
            "doc-a.pdf",
            DocumentStatus.PARTIAL,
            warnings=("page 2: empty OCR response",),
            notes=("page 1: OCR response truncated; succeeded on attempt 2",),
        )
    ]

    summary = render_summary(outcomes)

    assert summary is not None
    assert "  warning: page 2: empty OCR response" in summary
    assert "  note: page 1: OCR response truncated; succeeded on attempt 2" in summary
    assert "1 document(s): 0 ok, 1 partial, 0 failed; 1 warning(s)" in summary


def test_exit_code_zero_when_only_warnings():
    outcomes = [
        DocumentOutcome("a.pdf", DocumentStatus.OK),
        DocumentOutcome("b.pdf", DocumentStatus.PARTIAL, warnings=("w",)),
    ]

    assert exit_code_for(outcomes) == 0


def test_exit_code_nonzero_on_any_failure():
    outcomes = [
        DocumentOutcome("a.pdf", DocumentStatus.OK),
        DocumentOutcome("b.pdf", DocumentStatus.FAILED, failure="x"),
    ]

    assert exit_code_for(outcomes) == 1