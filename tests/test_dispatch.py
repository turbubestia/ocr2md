"""Unit tests for the bounded parallel page orchestrator (P1, P2, P11)."""

from __future__ import annotations

import threading
import time

from ocr2md.dispatch import PageFailure, PageSuccess, run_plans


def test_concurrency_never_exceeds_jobs():
    lock = threading.Lock()
    state = {"in_flight": 0, "max_in_flight": 0}

    def task():
        with lock:
            state["in_flight"] += 1
            state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
        time.sleep(0.05)
        with lock:
            state["in_flight"] -= 1
        return "done"

    consumed = []
    run_plans([[task] * 6], jobs=2, consume=lambda i, r: consumed.append(r))

    assert state["max_in_flight"] <= 2
    assert state["max_in_flight"] >= 2  # the pool really runs in parallel
    assert consumed == [PageSuccess("done")] * 6


def test_jobs_one_serializes():
    lock = threading.Lock()
    state = {"in_flight": 0, "max_in_flight": 0}

    def task():
        with lock:
            state["in_flight"] += 1
            state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
        time.sleep(0.02)
        with lock:
            state["in_flight"] -= 1
        return "done"

    run_plans([[task] * 3], jobs=1, consume=lambda i, r: None)

    assert state["max_in_flight"] == 1


def test_short_documents_do_not_starve_pool():
    # 1/1/1/10 pages with jobs=4: the pool must reach 4 in flight.
    lock = threading.Lock()
    state = {"in_flight": 0, "max_in_flight": 0}

    def task():
        with lock:
            state["in_flight"] += 1
            state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
        time.sleep(0.05)
        with lock:
            state["in_flight"] -= 1
        return "done"

    plans = [[task], [task], [task], [task] * 10]
    run_plans(plans, jobs=4, consume=lambda i, r: None)

    assert state["max_in_flight"] == 4


def test_consumption_is_in_document_order_despite_completion_order():
    def slow():
        time.sleep(0.1)
        return "first"

    def fast():
        return "second"

    consumed = []
    run_plans([[slow, fast]], jobs=2, consume=lambda i, r: consumed.append(r.value))

    assert consumed == ["first", "second"]


def test_consumption_groups_by_plan_in_candidate_order():
    consumed = []
    run_plans(
        [[lambda: "a1", lambda: "a2"], [lambda: "b1"]],
        jobs=2,
        consume=lambda i, r: consumed.append((i, r.value)),
    )

    assert consumed == [(0, "a1"), (0, "a2"), (1, "b1")]


def test_escaped_exception_becomes_page_failure_and_queue_survives():
    def boom():
        raise RuntimeError("boom")

    consumed = []
    run_plans(
        [[lambda: "ok", boom, lambda: "also ok"]],
        jobs=3,
        consume=lambda i, r: consumed.append(r),
    )

    assert consumed[0] == PageSuccess("ok")
    assert isinstance(consumed[1], PageFailure)
    assert "boom" in consumed[1].diagnostic
    assert consumed[2] == PageSuccess("also ok")


def test_empty_plans_consume_nothing():
    consumed = []
    run_plans([], jobs=4, consume=lambda i, r: consumed.append(r))
    run_plans([[], []], jobs=4, consume=lambda i, r: consumed.append(r))

    assert consumed == []
