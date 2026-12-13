"""Bounded parallel orchestration over documents (M3, M5).

Submits candidates in order to a thread pool of at most ``jobs`` workers, so
never more than ``jobs`` documents convert at the same time. A converter that
raises an unexpected exception still yields a failed outcome and never aborts
the remaining queue (M5 isolation guarantee at the runner level).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .report import DocumentOutcome, DocumentStatus

Converter = Callable[[Path], DocumentOutcome]


def run_documents(
    candidates: Sequence[Path], convert: Converter, jobs: int
) -> list[DocumentOutcome]:
    """Convert ``candidates`` with at most ``jobs`` concurrent conversions.

    ``jobs`` must be ≥ 1 (the CLI validates). Outcomes are returned in
    submission order; completion order inside the pool is non-deterministic by
    design and the summary sorts by label regardless (M8).
    """
    outcomes: list[DocumentOutcome] = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [
            pool.submit(_convert_one, candidate, convert) for candidate in candidates
        ]
        for future in futures:
            outcomes.append(future.result())
    return outcomes


def _convert_one(candidate: Path, convert: Converter) -> DocumentOutcome:
    try:
        return convert(candidate)
    except Exception as exc:  # an escaped failure must not kill the queue (M5)
        return DocumentOutcome(
            label=str(candidate),
            status=DocumentStatus.FAILED,
            failure=str(exc) or repr(exc),
        )