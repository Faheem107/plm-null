import numpy as np
import pytest

from plmnull.cluster import greedy_cluster
from plmnull.splits import fold_report, grouped_folds, random_folds


def make_clusters(n_clusters=10, per_cluster=5):
    return np.repeat(np.arange(n_clusters), per_cluster)


def test_grouped_folds_never_split_a_cluster():
    clusters = make_clusters()
    folds = grouped_folds(clusters, n_splits=5)
    assert fold_report(folds, clusters)["shared_clusters"] == 0


def test_grouped_folds_cover_every_index_exactly_once_as_test():
    clusters = make_clusters(12, 3)
    folds = grouped_folds(clusters, n_splits=4)
    seen = np.concatenate([test for _, test in folds])
    assert np.array_equal(np.sort(seen), np.arange(len(clusters)))


def test_grouped_train_and_test_are_disjoint():
    clusters = make_clusters()
    for train, test in grouped_folds(clusters, n_splits=5):
        assert set(train.tolist()).isdisjoint(test.tolist())
        assert train.size + test.size == len(clusters)


def test_grouped_folds_are_roughly_balanced_when_clusters_are_even():
    clusters = make_clusters(20, 5)
    report = fold_report(grouped_folds(clusters, n_splits=5), clusters)
    assert report["largest_test_fold"] - report["smallest_test_fold"] <= 5


def test_one_dominant_cluster_makes_folds_uneven_and_that_is_visible():
    # 80 of 100 sequences in one cluster. No grouped split can be balanced,
    # and the report should let the user see that rather than hide it.
    clusters = np.array([0] * 80 + list(range(1, 21)))
    report = fold_report(grouped_folds(clusters, n_splits=5), clusters)
    assert report["shared_clusters"] == 0
    assert report["largest_test_fold"] >= 80


def test_random_folds_do_split_clusters():
    clusters = make_clusters(10, 10)
    folds = random_folds(len(clusters), n_splits=5, seed=1)
    assert fold_report(folds, clusters)["shared_clusters"] > 0


def test_random_folds_cover_every_index_once():
    folds = random_folds(37, n_splits=5, seed=3)
    seen = np.concatenate([test for _, test in folds])
    assert np.array_equal(np.sort(seen), np.arange(37))


def test_fold_count_is_capped_by_the_number_of_clusters():
    clusters = np.array([0, 0, 1, 1, 2, 2])
    assert len(grouped_folds(clusters, n_splits=10)) == 3


def test_seed_changes_the_assignment_but_not_the_guarantee():
    clusters = make_clusters(9, 4)
    a = grouped_folds(clusters, n_splits=3, seed=0)
    b = grouped_folds(clusters, n_splits=3, seed=7)
    assert fold_report(a, clusters)["shared_clusters"] == 0
    assert fold_report(b, clusters)["shared_clusters"] == 0
    same = all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))
    assert not same


def test_splits_are_reproducible_for_a_fixed_seed():
    clusters = make_clusters(9, 4)
    a = grouped_folds(clusters, n_splits=3, seed=5)
    b = grouped_folds(clusters, n_splits=3, seed=5)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))


def test_empty_and_tiny_inputs_do_not_raise():
    assert grouped_folds([], n_splits=5) == []
    assert random_folds(0) == []
    assert random_folds(1) == []


def test_clusters_must_be_one_dimensional():
    with pytest.raises(ValueError):
        grouped_folds(np.zeros((4, 2), dtype=int))


def test_end_to_end_with_real_clustering():
    # Four families of near-duplicates. A grouped split must keep each family
    # on one side; a random split almost certainly will not.
    families = [
        "ACDEFGHIKLMNPQRSTVWY",
        "WYTVSRQPNMLKIHGFEDCA",
        "GGGGSSSSGGGGSSSSGGGG",
        "MMMMKKKKMMMMKKKKMMMM",
    ]
    seqs = []
    for fam in families:
        for i in range(6):
            seqs.append(fam[:-1] + "ACDEFG"[i])
    clusters = greedy_cluster(seqs, threshold=0.6)
    assert len(set(clusters.tolist())) == 4
    folds = grouped_folds(clusters, n_splits=4)
    assert fold_report(folds, clusters)["shared_clusters"] == 0
