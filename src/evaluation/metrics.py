"""Small deterministic metrics helpers for manifest-based pair evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


Pair = tuple[str, str]


def canonical_pair(first: str, second: str) -> Pair:
    if first == second:
        raise ValueError("A relationship pair must contain two different files.")
    return tuple(sorted((first, second), key=str.casefold))  # type: ignore[return-value]


@dataclass(frozen=True)
class BinaryMetrics:
    """Confusion counts and derived pair-classification metrics."""

    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int
    precision: float | None
    recall: float | None
    f1: float | None
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    candidate_count: int


def calculate_binary_metrics(
    ground_truth: Iterable[Pair],
    predictions: Iterable[Pair],
    candidates: Iterable[Pair],
) -> BinaryMetrics:
    """Calculate pair-level metrics; confusion matrix rows=true, cols=predicted."""
    universe = set(candidates)
    truth = set(ground_truth)
    predicted = set(predictions)
    outside_truth = truth - universe
    if outside_truth:
        raise ValueError(f"Ground-truth pairs fall outside candidate universe: {sorted(outside_truth)}")
    predicted &= universe
    tp = len(truth & predicted)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    tn = len(universe) - tp - fp - fn
    # For a supported positive class with no predicted positives, report
    # precision as zero (the common zero_division=0 convention) rather than
    # hiding the detector's complete miss behind an undefined value.
    precision = tp / (tp + fp) if tp + fp else (0.0 if tp + fn else None)
    recall = tp / (tp + fn) if tp + fn else None
    if precision is not None and recall is not None:
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
    else:
        f1 = None
    return BinaryMetrics(
        true_positive=tp,
        false_positive=fp,
        false_negative=fn,
        true_negative=tn,
        precision=precision,
        recall=recall,
        f1=f1,
        confusion_matrix=((tn, fp), (fn, tp)),
        candidate_count=len(universe),
    )
