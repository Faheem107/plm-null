"""Null models and homology-aware splits for protein property prediction.

Typical use::

    from plmnull import audit

    result = audit(sequences, labels, embeddings=my_esm_vectors)
    print(result.summary())
"""

from .audit import AuditResult, audit, out_of_fold_predictions
from .baselines import BASELINES, build_baselines
from .cluster import cluster_sizes, clusters_from_mapping, greedy_cluster
from .metrics import infer_task, paired_bootstrap, score, weighted_fold_score
from .splits import fold_report, grouped_folds, random_folds

__version__ = "0.3.0"

__all__ = [
    "audit",
    "AuditResult",
    "out_of_fold_predictions",
    "greedy_cluster",
    "clusters_from_mapping",
    "cluster_sizes",
    "grouped_folds",
    "random_folds",
    "fold_report",
    "build_baselines",
    "BASELINES",
    "score",
    "infer_task",
    "paired_bootstrap",
    "weighted_fold_score",
    "__version__",
]
