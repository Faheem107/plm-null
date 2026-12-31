"""Scoring, and the paired bootstrap used for the difference between models.

Every score here is computed inside one fold and then combined across folds
as a mean weighted by the size of the test fold. Two other arrangements were
tried first and both are wrong for this package:

* A plain unweighted mean over folds. Grouped folds are often very uneven,
  because one large protein family cannot be divided, and an unweighted mean
  then gives a fold of eight the same say as a fold of four hundred.

* Pooling every out-of-fold prediction and scoring once. This is the common
  habit and it quietly manufactures signal. Each fold's model is calibrated
  to its own training set, so the predictions carry an offset that says which
  fold a sequence was in, and fold membership is correlated with the label by
  chance. The intercept-only baseline is the clearest case: it knows nothing,
  yet pooled scoring gave it AUROC 0.29 on one of the test datasets here,
  purely from differences in base rate between folds.

Weighting by fold size gets what pooling was wanted for, without that.
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence, Tuple

import numpy as np
from scipy import stats
from sklearn import metrics as skm

__all__ = [
    "TASKS",
    "infer_task",
    "score",
    "fold_scores",
    "weighted_fold_score",
    "paired_bootstrap",
]


def _auroc(y, p):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(skm.roc_auc_score(y, p))


def _average_precision(y, p):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(skm.average_precision_score(y, p))


def _is_constant(a):
    # Counting distinct values rather than testing the standard deviation
    # against zero. An intercept-only model produces values that differ in
    # the last bit or two, so the standard deviation comes out around 1e-17
    # instead of 0 and a test for equality lets it through.
    return np.unique(np.asarray(a)).size < 2


def _spearman(y, p):
    if _is_constant(p) or _is_constant(y):
        return float("nan")
    return float(stats.spearmanr(y, p).statistic)


def _pearson(y, p):
    if _is_constant(p) or _is_constant(y):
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


def fold_scores(
    y: Sequence[float],
    pred: Sequence[float],
    fold_id: Sequence[int],
    task: str,
    metric: str | None = None,
) -> Dict[int, Tuple[float, int]]:
    """Score every fold on its own. Returns fold id to (score, test size).

    A fold that cannot be scored gets NaN rather than being dropped here, so
    that the caller can tell the difference between "no folds" and "no fold
    could be scored". The usual reason for the second is a test fold holding
    only one class, where AUROC is undefined.
    """
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    fold_id = np.asarray(fold_id)

    out: Dict[int, Tuple[float, int]] = {}
    for f in np.unique(fold_id):
        mask = (fold_id == f) & ~np.isnan(pred)
        n = int(mask.sum())
        if n < 2:
            out[int(f)] = (float("nan"), n)
            continue
        out[int(f)] = (score(y[mask], pred[mask], task, metric), n)
    return out


def weighted_fold_score(
    y: Sequence[float],
    pred: Sequence[float],
    fold_id: Sequence[int],
    task: str,
    metric: str | None = None,
) -> float:
    """Score each fold separately, then average weighted by test fold size.

    A fold that cannot be scored is dropped. If no fold can be scored the
    result is NaN rather than an arbitrary number. That happens, for example,
    when you hold out one organism at a time and the label is a property of
    the organism: every test fold then holds a single class. The answer is to
    hold out several groups at once so that both classes are present, not to
    paper over the NaN.

    Rows with a NaN prediction are ignored, which is how sequences that never
    got an out-of-fold prediction are excluded.
    """
    scores = fold_scores(y, pred, fold_id, task, metric)
    total = 0.0
    total_weight = 0.0
    for value, n in scores.values():
        if np.isnan(value):
            continue
        total += n * value
        total_weight += n
    if total_weight == 0.0:
        return float("nan")
    return total / total_weight


def paired_bootstrap(
    y: Sequence[float],
    pred_a: Sequence[float],
    pred_b: Sequence[float],
    groups: Sequence[int],
    task: str,
    metric: str | None = None,
    fold_id: Sequence[int] | None = None,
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

    `fold_id` is optional only so that the function can be used on a single
    set of predictions. When it is given, each resample is scored the same
    way the headline table is, fold by fold.
    """
    y = np.asarray(y, dtype=float)
    pred_a = np.asarray(pred_a, dtype=float)
    pred_b = np.asarray(pred_b, dtype=float)
    groups = np.asarray(groups)
    folds = (
        np.zeros(len(y), dtype=int) if fold_id is None else np.asarray(fold_id)
    )

    def gap(idx):
        return weighted_fold_score(
            y[idx], pred_a[idx], folds[idx], task, metric
        ) - weighted_fold_score(y[idx], pred_b[idx], folds[idx], task, metric)

    all_rows = np.arange(len(y))
    observed = gap(all_rows)

    uniq = np.unique(groups)
    members = {int(g): np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)

    deltas = []
    for _ in range(n_boot):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[int(g)] for g in drawn])
        d = gap(idx)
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
