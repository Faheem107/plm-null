"""Cross-validation folds that keep a cluster whole.

Two split generators live here and they exist to be compared with each other:

* `grouped_folds` never puts two members of a cluster on opposite sides of a
  split, so a test sequence has no close relative in training.
* `random_folds` ignores clusters entirely.

Reporting a score under both is the cheapest honest thing a protein property
paper can do. The gap between them is the part of the score that came from
homology rather than from the model.
"""

from __future__ import annotations

from typing import Iterator, List, Sequence, Tuple

import numpy as np

__all__ = ["grouped_folds", "random_folds", "fold_report"]

Fold = Tuple[np.ndarray, np.ndarray]


def _as_labels(clusters: Sequence[int]) -> np.ndarray:
    arr = np.asarray(clusters)
    if arr.ndim != 1:
        raise ValueError("clusters must be one dimensional")
    return arr


def _balanced_assignment(sizes: List[Tuple[int, int]], n_splits: int) -> dict:
    """Assign clusters to folds, largest cluster to the emptiest fold.

    This is the greedy number-partitioning heuristic. It will not find the
    optimal balance, but with many small clusters it gets close, and it is
    stable, which matters more here than optimality.

    The sort is by size alone. Python's sort is stable, so clusters of equal
    size keep the order they arrive in, which is the caller's shuffled order.
    Adding the label as a tiebreak here would silently cancel the seed
    whenever the clusters are all the same size.
    """
    load = [0] * n_splits
    assignment = {}
    for label, size in sorted(sizes, key=lambda kv: -kv[1]):
        target = int(np.argmin(load))
        assignment[label] = target
        load[target] += size
    return assignment


def grouped_folds(
    clusters: Sequence[int], n_splits: int = 5, seed: int = 0
) -> List[Fold]:
    """K folds in which every cluster sits entirely inside one test fold.

    Parameters
    ----------
    clusters
        Integer cluster label per sequence, as returned by `greedy_cluster`.
    n_splits
        Number of folds. If there are fewer clusters than folds, you get as
        many folds as there are clusters, with a warning-free silent
        reduction; a fold with no test members would not be usable anyway.
    seed
        Shuffles the clusters before the greedy assignment, so that two
        clusters of equal size do not always land the same way.

    Returns
    -------
    list of (train_index, test_index)
    """
    labels = _as_labels(clusters)
    if labels.size == 0:
        return []
    uniq, counts = np.unique(labels, return_counts=True)
    n_splits = max(1, min(n_splits, len(uniq)))

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    sizes = [(int(uniq[i]), int(counts[i])) for i in perm]

    assignment = _balanced_assignment(sizes, n_splits)
    fold_of = np.array([assignment[int(c)] for c in labels])

    folds: List[Fold] = []
    for f in range(n_splits):
        test = np.flatnonzero(fold_of == f)
        train = np.flatnonzero(fold_of != f)
        if test.size == 0 or train.size == 0:
            continue
        folds.append((train, test))
    return folds


def random_folds(n: int, n_splits: int = 5, seed: int = 0) -> List[Fold]:
    """Plain shuffled K folds, ignoring any clustering.

    Present so that the inflation from homology leakage can be measured rather
    than argued about.
    """
    if n <= 1:
        return []
    n_splits = max(2, min(n_splits, n))
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    chunks = np.array_split(order, n_splits)
    folds: List[Fold] = []
    for f in range(n_splits):
        test = np.sort(chunks[f])
        train = np.sort(np.concatenate([chunks[g] for g in range(n_splits) if g != f]))
        if test.size == 0 or train.size == 0:
            continue
        folds.append((train, test))
    return folds


def fold_report(folds: Sequence[Fold], clusters: Sequence[int]) -> dict:
    """Summarise a set of folds, including whether any cluster is split.

    `shared_clusters` is the number of clusters that appear in both the train
    and the test side of at least one fold. For `grouped_folds` it is zero by
    construction, and the test asserts that; for `random_folds` it is the
    thing being measured.
    """
    labels = _as_labels(clusters)
    shared = set()
    test_sizes = []
    for train, test in folds:
        test_sizes.append(int(test.size))
        overlap = set(labels[train].tolist()) & set(labels[test].tolist())
        shared |= overlap
    return {
        "n_folds": len(folds),
        "test_sizes": test_sizes,
        "smallest_test_fold": min(test_sizes) if test_sizes else 0,
        "largest_test_fold": max(test_sizes) if test_sizes else 0,
        "shared_clusters": len(shared),
    }


def iter_folds(folds: Sequence[Fold]) -> Iterator[Fold]:
    """Iterate folds, for symmetry with the scikit-learn splitter protocol."""
    yield from folds
