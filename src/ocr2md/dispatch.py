"""Bounded parallel orchestration over pages (P1, P2, P11).

All page tasks of all documents are submitted up front to a single thread
pool of at most ``jobs`` workers, so the pool stays saturated regardless of
how pages are distributed across documents. Results are consumed per
document in page order while the pool is still running. A page task that
raises an unexpected exception becomes a page failure and never aborts the
remaining queue.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class PageSuccess(Generic[T]):
    """A page task completed; ``value`` is its payload."""

    value: T


@dataclass(frozen=True)
class PageFailure:
    """A page task failed; ``diagnostic`` describes why."""

    diagnostic: str


PageResult = PageSuccess[T] | PageFailure
PageTask = Callable[[], T]
Consumer = Callable[[int, PageResult[T]], None]


def run_plans(
    plans: Sequence[Sequence[PageTask[T]]], jobs: int, consume: Consumer[T]
) -> None:
    """Run every page task in ``plans`` with at most ``jobs`` concurrent tasks.

    ``jobs`` must be ≥ 1 (the CLI validates). All tasks are submitted up
    front in plan order; ``consume`` is then invoked per document in page
    order as each result becomes ready, so consumers see pages in document
    order even when tasks complete out of order.
    """
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures_per_plan = [
            [pool.submit(_run_one, task) for task in plan] for plan in plans
        ]
        for plan_index, futures in enumerate(futures_per_plan):
            for future in futures:
                consume(plan_index, future.result())


def _run_one(task: PageTask[T]) -> PageResult[T]:
    try:
        return PageSuccess(task())
    except Exception as exc:  # an escaped failure must not kill the queue
        return PageFailure(str(exc) or repr(exc))
