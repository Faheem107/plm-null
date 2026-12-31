"""Scoring, and the paired bootstrap used for the difference between models.

Scores are computed on pooled out-of-fold predictions rather than averaged
across folds. Averaging per-fold AUROC is the more common habit, but with
grouped folds the folds can be very different sizes, and a mean over folds
then weights a fold of 8 sequences the same as a fold of 400.
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence, Tuple

import numpy as np
from scipy import stats
from sklearn import metrics as skm

__all__ = ["TASKS", "infer_task", "score", "paired_bootstrap"]


def _auroc(y, p):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(skm.roc_auc_score(y, p))


def _average_precision(y, p):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(skm.average_precision_score(y, p))


def _spearman(y, p):
    if np.std(p) == 0 or np.std(y) == 0:
        return float("nan")
    return float(stats.spearmanr(y, p).statistic)


def _pearson(y, p):
    if np.std(p) == 0 or np.std(y) == 0:
        return float("nan")
    return float(stats.pearsonr(y, p).statistic)


def _r2(y, p):
    return float(skm.r2_score(y, p))


#: Task name to (default metric, all available metrics).
TASKS: Dict[str, Tuple[str, Dict[str, Callable]]] = {
    "binary": (
        "auroc",
        {"auroc": _auroc, "average_precision": _average_precision},
    ),
    "regression": (
        "spearman",
        {"spearman": _spearman, "pearson": _pearson, "r2": _r2},
    ),
}


def infer_task(y: Sequence[float]) -> str:
    """Guess binary classification or regression from the labels.

    Only two distinct values counts as binary. Anything else is treated as
    regression, including an integer-valued ordinal target, because Spearman
    is a reasonable thing to report for one and forcing it into a classifier
    would not be.
    """
    arr = np.asarray(y)
    uniq = np.unique(arr[~np.isnan(arr)]) if arr.dtype.kind == "f" else np.unique(arr)
    return "binary" if len(uniq) == 2 else "regression"


def score(
    y: Sequence[float], pred: Sequence[float], task: str, metric: str | None = None
) -> float:
    """Score predictions, with the task's default metric unless told otherwise."""
    if task not in TASKS:
        raise KeyError(f"unknown task {task!r}; available: {sorted(TASKS)}")
    default, available = TASKS[task]
    name = metric or default
    if name not in available:
        raise KeyError(
            f"metric {name!r} is not defined for task {task!r}; "
            f"available: {sorted(available)}"
        )
    return available[name](np.asarray(y, dtype=float), np.asarray(pred, dtype=float))


def paired_bootstrap(
    y: Sequence[float],
    pred_a: Sequence[float],
    pred_b: Sequence[float],
    groups: Sequence[int],
    task: str,
    metric: str | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, float]:
    """Confidence interval on score(a) minus score(b), resampling clusters.

    Paired, because the two models are scored on the same resampled
    sequences; the question is whether one beats the other, not how each
    behaves on its own.

    Clusters are the resampling unit, not sequences. Resampling sequences
    would treat 30 near-identical homologs as 30 independent observations and
    give an interval several times too narrow.
    """
    y = np.asarray(y, dtype=float)
    pred_a = np.asarray(pred_a, dtype=float)
    pred_b = np.asarray(pred_b, dtype=float)
    groups = np.asarray(groups)

    observed = score(y, pred_a, task, metric) - score(y, pred_b, task, metric)

    uniq = np.unique(groups)
    members = {int(g): np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)

    deltas = []
    for _ in range(n_boot):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[int(g)] for g in drawn])
        try:
            d = score(y[idx], pred_a[idx], task, metric) - score(
                y[idx], pred_b[idx], task, metric
            )
        except ValueError:
            continue
        if not np.isnan(d):
            deltas.append(d)

    if not deltas:
        return {
            "delta": observed,
            "lo": float("nan"),
            "hi": float("nan"),
            "n_boot_used": 0,
        }

    arr = np.array(deltas)
    lo, hi = np.quantile(arr, [alpha / 2, 1 - alpha / 2])
    return {
        "delta": observed,
        "lo": float(lo),
        "hi": float(hi),
        "n_boot_used": int(arr.size),
    }
