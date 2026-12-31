"""The one function most people will call.

`audit` takes sequences, labels and (optionally) your embeddings, and answers
two questions in one table:

1. How much does each feature set score under folds that keep homologs
   together?
2. How much higher would that score have looked under a random split?

Everything else in the package is in service of those two numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .baselines import build_baselines
from .cluster import greedy_cluster
from .metrics import fold_scores, infer_task, paired_bootstrap, weighted_fold_score
from .splits import Fold, fold_report, grouped_folds, random_folds

__all__ = ["AuditResult", "audit", "out_of_fold_predictions"]


def _make_model(task: str, n_features: int, seed: int):
    """A deliberately plain linear model, regularised for wide inputs.

    The baselines and the embeddings must be given the same model, otherwise
    the comparison measures the model rather than the features. A linear
    model on top of frozen embeddings is also the standard probing setup, so
    this matches how embeddings are usually evaluated in the first place.
    """
    if task == "binary":
        head = LogisticRegression(
            C=1.0, max_iter=2000, solver="lbfgs", random_state=seed
        )
    else:
        head = Ridge(alpha=1.0, random_state=seed)
    return Pipeline(
        [("scale", StandardScaler(with_mean=True, with_std=True)), ("head", head)]
    )


def out_of_fold_predictions(
    X: np.ndarray, y: np.ndarray, folds: Sequence[Fold], task: str, seed: int = 0
):
    """Prediction for every row, made by a model that never saw that row.

    A fold whose training side has only one class is skipped for
    classification, and those rows are left as NaN rather than filled with a
    guess. `audit` drops NaN rows before scoring and reports how many.

    Returns
    -------
    (pred, fold_id)
        `pred` holds one prediction per row, NaN where none was made.
        `fold_id` says which test fold each row belonged to, -1 for rows in
        no fold. Scoring needs it, because predictions from different folds
        come from differently calibrated models and must not be pooled.
    """
    pred = np.full(len(y), np.nan, dtype=float)
    fold_id = np.full(len(y), -1, dtype=int)
    for f, (train, test) in enumerate(folds):
        fold_id[test] = f
        y_train = y[train]
        if task == "binary" and len(np.unique(y_train)) < 2:
            continue
        model = _make_model(task, X.shape[1], seed)
        Xtr = X[train]
        # A constant column has zero variance; StandardScaler leaves it at
        # zero, which is what we want for the intercept-only rung.
        model.fit(Xtr, y_train)
        if task == "binary":
            pred[test] = model.predict_proba(X[test])[:, 1]
        else:
            pred[test] = model.predict(X[test])
    return pred, fold_id


@dataclass
class AuditResult:
    """What `audit` returns.

    Attributes
    ----------
    table
        One row per feature set. Columns: ``n_features``, ``grouped`` (the
        honest score), ``random`` (the score a random split would have
        reported) and ``leakage`` (the difference between them).
    comparisons
        One row per baseline, comparing the supplied embedding against it
        under the grouped split, with a bootstrap interval on the difference.
        Empty if no embedding was supplied.
    clusters
        Cluster label per sequence.
    task
        ``"binary"`` or ``"regression"``.
    metric
        Name of the metric in ``table``.
    folds
        Summary of the grouped split, from `fold_report`.
    n_unscored
        Sequences left without an out-of-fold prediction, per feature set.
    """

    table: pd.DataFrame
    comparisons: pd.DataFrame
    clusters: np.ndarray
    task: str
    metric: str
    folds: Dict[str, object] = field(default_factory=dict)
    n_unscored: Dict[str, int] = field(default_factory=dict)
    n_scored_folds: Dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        """A short printable verdict, for a terminal or a notebook."""
        lines = [
            f"task: {self.task}   metric: {self.metric}",
            f"sequences: {len(self.clusters)}   "
            f"clusters: {len(np.unique(self.clusters))}   "
            f"folds: {self.folds.get('n_folds')}",
            "",
            self.table.to_string(float_format=lambda v: f"{v: .3f}"),
        ]
        if not self.comparisons.empty:
            lines += ["", "embedding minus each baseline, grouped split:", ""]
            lines.append(
                self.comparisons.to_string(float_format=lambda v: f"{v: .3f}")
            )
            worst = self.comparisons["lo"].min()
            if worst <= 0:
                beaten = self.comparisons["lo"].idxmin()
                lines += [
                    "",
                    f"The interval against '{beaten}' includes zero. On this "
                    "data the embedding is not shown to beat that baseline.",
                ]
        if self.folds.get("shared_clusters"):
            lines += ["", "WARNING: the grouped split shares clusters, which is a bug."]
        if self.n_scored_folds and max(self.n_scored_folds.values()) == 0:
            lines += [
                "",
                "No fold could be scored. Every test fold holds a single "
                "class, so there is nothing for AUROC to rank. This happens "
                "when the grouping and the label are the same thing, for "
                "instance one organism per fold with a label that belongs to "
                "the organism. Put several groups in each fold instead, so "
                "that both classes appear in the test side.",
            ]
        return "\n".join(lines)


def audit(
    sequences: Sequence[str],
    y: Sequence[float],
    embeddings: Optional[np.ndarray] = None,
    *,
    clusters: Optional[Sequence[int]] = None,
    baselines: Optional[Sequence[str]] = None,
    extra_features: Optional[Mapping[str, np.ndarray]] = None,
    task: Optional[str] = None,
    metric: Optional[str] = None,
    threshold: float = 0.5,
    k: int = 3,
    n_splits: int = 5,
    n_boot: int = 2000,
    seed: int = 0,
) -> AuditResult:
    """Compare an embedding against trivial baselines, without leaking homologs.

    Parameters
    ----------
    sequences
        Amino acid sequences.
    y
        Label per sequence. Two distinct values are treated as binary
        classification, anything else as regression, unless `task` says
        otherwise.
    embeddings
        Optional array of shape (len(sequences), d), one pooled vector per
        sequence, from whatever model you are evaluating. The package does
        not compute these; it has no opinion on which model you use and no
        deep learning dependency.
    clusters
        Precomputed cluster labels, for instance from MMseqs2. If omitted,
        they are computed with `greedy_cluster`.
    baselines
        Which rungs of the ladder to run. Defaults to all five.
    extra_features
        Any other named feature matrices to put in the same table, for
        example a second embedding to compare against the first.
    threshold, k
        Passed to `greedy_cluster` when `clusters` is not supplied.
    n_splits, seed
        Cross-validation settings.
    n_boot
        Bootstrap resamples for the comparison intervals. Set to 0 to skip.

    Returns
    -------
    AuditResult
    """
    sequences = list(sequences)
    y = np.asarray(y, dtype=float)
    if len(sequences) != len(y):
        raise ValueError(
            f"got {len(sequences)} sequences but {len(y)} labels"
        )
    if len(sequences) < 4:
        raise ValueError("need at least 4 sequences to cross-validate")

    task = task or infer_task(y)
    metric_name = metric or ("auroc" if task == "binary" else "spearman")

    labels = (
        np.asarray(clusters)
        if clusters is not None
        else greedy_cluster(sequences, threshold=threshold, k=k)
    )
    if len(labels) != len(sequences):
        raise ValueError("clusters must have one label per sequence")

    feature_sets: Dict[str, np.ndarray] = dict(
        build_baselines(sequences, names=baselines)
    )
    if extra_features:
        for name, arr in extra_features.items():
            arr = np.asarray(arr, dtype=float)
            if arr.shape[0] != len(sequences):
                raise ValueError(f"extra feature {name!r} has the wrong row count")
            feature_sets[name] = arr
    baseline_names = list(feature_sets)

    if embeddings is not None:
        emb = np.asarray(embeddings, dtype=float)
        if emb.ndim != 2 or emb.shape[0] != len(sequences):
            raise ValueError(
                f"embeddings must have shape ({len(sequences)}, d), got {emb.shape}"
            )
        feature_sets["embedding"] = emb

    g_folds = grouped_folds(labels, n_splits=n_splits, seed=seed)
    r_folds = random_folds(len(sequences), n_splits=n_splits, seed=seed)

    rows = []
    grouped_pred: Dict[str, np.ndarray] = {}
    unscored: Dict[str, int] = {}
    scored_folds: Dict[str, int] = {}
    g_fold_id = np.full(len(y), -1, dtype=int)

    for name, X in feature_sets.items():
        pg, g_fold_id = out_of_fold_predictions(X, y, g_folds, task, seed)
        pr, r_fold_id = out_of_fold_predictions(X, y, r_folds, task, seed)
        grouped_pred[name] = pg
        unscored[name] = int(np.isnan(pg).sum())
        per_fold = fold_scores(y, pg, g_fold_id, task, metric_name)
        scored_folds[name] = sum(
            1 for value, _ in per_fold.values() if not np.isnan(value)
        )
        sg = weighted_fold_score(y, pg, g_fold_id, task, metric_name)
        sr = weighted_fold_score(y, pr, r_fold_id, task, metric_name)
        rows.append(
            {
                "features": name,
                "n_features": int(X.shape[1]),
                "grouped": sg,
                "random": sr,
                "leakage": sr - sg,
            }
        )

    table = pd.DataFrame(rows).set_index("features")

    comparisons = pd.DataFrame()
    if embeddings is not None and n_boot > 0:
        emb_pred = grouped_pred["embedding"]
        comp_rows = []
        for name in baseline_names:
            base_pred = grouped_pred[name]
            ok = ~np.isnan(emb_pred) & ~np.isnan(base_pred)
            if ok.sum() < 4:
                continue
            out = paired_bootstrap(
                y[ok],
                emb_pred[ok],
                base_pred[ok],
                labels[ok],
                task,
                metric_name,
                fold_id=g_fold_id[ok],
                n_boot=n_boot,
                seed=seed,
            )
            out["baseline"] = name
            comp_rows.append(out)
        if comp_rows:
            comparisons = pd.DataFrame(comp_rows).set_index("baseline")[
                ["delta", "lo", "hi", "n_boot_used"]
            ]

    return AuditResult(
        table=table,
        comparisons=comparisons,
        clusters=labels,
        task=task,
        metric=metric_name,
        folds=fold_report(g_folds, labels),
        n_unscored=unscored,
        n_scored_folds=scored_folds,
    )
