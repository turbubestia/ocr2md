"""Unit tests for the bounded parallel orchestrator (M3, M5)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from ocr2md.dispatch import run_documents
from ocr2md.report import DocumentOutcome, DocumentStatus


def ok_outcome(path: Path) -> DocumentOutcome:
    return DocumentOutcome(label=str(path), status=DocumentStatus.OK)


def test_concurrency_never_exceeds_jobs(tmp_path):
    candidates = [tmp_path / f"doc-{i}.pdf" for i in range(6)]
    lock = threading.Lock()
    state = {"in_flight": 0, "max_in_flight": 0}

    def convert(path):
        with lock:
            state["in_flight"] += 1
            state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
        time.sleep(0.05)
        with lock:
            state["in_flight"] -= 1
        return ok_outcome(path)

    outcomes = run_documents(candidates, convert, jobs=2)

    assert state["max_in_flight"] <= 2
    assert state["max_in_flight"] >= 2  # the pool really converts in parallel
    assert len(outcomes) == 6


def test_jobs_one_serializes(tmp_path):
    candidates = [tmp_path / f"doc-{i}.pdf" for i in range(3)]
    lock = threading.Lock()
    state = {"in_flight": 0, "max_in_flight": 0}

    def convert(path):
        with lock:
            state["in_flight"] += 1
            state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
        time.sleep(0.02)
        with lock:
            state["in_flight"] -= 1
        return ok_outcome(path)

    outcomes = run_documents(candidates, convert, jobs=1)

    assert state["max_in_flight"] == 1
    assert len(outcomes) == 3


def test_outcomes_return_in_submission_order(tmp_path):
    candidates = [tmp_path / f"doc-{letter}.pdf" for letter in "cab"]

    outcomes = run_documents(candidates, ok_outcome, jobs=3)

    assert [outcome.label for outcome in outcomes] == [
        str(candidate) for candidate in candidates
    ]


def test_escaped_exception_becomes_failed_outcome_and_queue_survives(tmp_path):
    candidates = [tmp_path / name for name in ["a.pdf", "b.pdf", "c.pdf"]]
    lock = threading.Lock()
    attempted: list[str] = []

    def convert(path):
        with lock:
            attempted.append(path.name)
        if path.name == "b.pdf":
            raise RuntimeError("boom")
        return ok_outcome(path)

    outcomes = run_documents(candidates, convert, jobs=3)

    # The queue was not aborted: every candidate was attempted (M5).
    assert sorted(attempted) == ["a.pdf", "b.pdf", "c.pdf"]
    by_label = {outcome.label: outcome for outcome in outcomes}
    assert by_label[str(candidates[0])].status is DocumentStatus.OK
    assert by_label[str(candidates[2])].status is DocumentStatus.OK
    failed = by_label[str(candidates[1])]
    assert failed.status is DocumentStatus.FAILED
    assert "boom" in (failed.failure or "")


def test_empty_candidate_list_returns_no_outcomes(tmp_path):
    outcomes = run_documents([], ok_outcome, jobs=4)

    assert outcomes == []