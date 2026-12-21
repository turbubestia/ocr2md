"""Per-document outcome model and end-of-run summary rendering (M8, M9).

Conversion never prints warnings or propagates exit codes directly: each
document produces a :class:`DocumentOutcome`, and the run aggregates outcomes
into a single summary printed once at the end — or nothing at all when every
document is clean.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum


class DocumentStatus(Enum):
    """Outcome class of one document conversion."""

    OK = "ok"
    PARTIAL = "partial"  # completed, but with warnings
    FAILED = "failed"


@dataclass(frozen=True)
class DocumentOutcome:
    """Result of converting one document, decoupling conversion from display.

    ``label`` identifies the document in the summary: the full path as
    matched/as provided (M8), never truncated.
    """

    label: str
    status: DocumentStatus
    warnings: tuple[str, ...] = ()
    failure: str | None = None
    # Informational findings (e.g. a retry that eventually succeeded):
    # reported in the summary but never affect status, exit code, or the
    # warning count.
    notes: tuple[str, ...] = ()


def render_summary(outcomes: Sequence[DocumentOutcome]) -> str | None:
    """Build the end-of-run summary text, or None when there is nothing to report.

    Documents with findings are grouped per document, ordered by label for
    determinism; a final count line states the ok/partial/failed totals and
    the total warning count (M8).
    """
    findings = [
        outcome
        for outcome in outcomes
        if outcome.status is not DocumentStatus.OK or outcome.notes
    ]
    if not findings:
        return None

    lines = ["summary:"]
    for outcome in sorted(findings, key=lambda item: item.label):
        if outcome.failure and not outcome.warnings and not outcome.notes:
            lines.append(f"{outcome.label}: failed — {outcome.failure}")
        else:
            lines.append(f"{outcome.label}:")
            lines.extend(f"  warning: {warning}" for warning in outcome.warnings)
            lines.extend(f"  note: {note}" for note in outcome.notes)
            if outcome.failure:
                lines.append(f"  failed — {outcome.failure}")

    ok = sum(1 for outcome in outcomes if outcome.status is DocumentStatus.OK)
    partial = sum(
        1 for outcome in outcomes if outcome.status is DocumentStatus.PARTIAL
    )
    failed = sum(1 for outcome in outcomes if outcome.status is DocumentStatus.FAILED)
    total_warnings = sum(len(outcome.warnings) for outcome in outcomes)
    lines.append(
        f"{len(outcomes)} document(s): {ok} ok, {partial} partial, {failed} failed; "
        f"{total_warnings} warning(s)"
    )
    return "\n".join(lines)


def exit_code_for(outcomes: Sequence[DocumentOutcome]) -> int:
    """0 when every document converted (warnings/partial are not failures), else 1 (M9)."""
    return 1 if any(outcome.status is DocumentStatus.FAILED for outcome in outcomes) else 0