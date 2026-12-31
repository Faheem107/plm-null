import numpy as np
import pytest

from plmnull.cluster import (
    cluster_sizes,
    clusters_from_mapping,
    containment,
    greedy_cluster,
    kmer_set,
)


def test_kmer_set_counts_distinct_windows():
    assert kmer_set("AAAA", k=3) == {"AAA"}
    assert kmer_set("ACDEF", k=3) == {"ACD", "CDE", "DEF"}


def test_kmer_set_handles_sequences_shorter_than_k():
    assert kmer_set("AC", k=3) == {"AC"}
    assert kmer_set("", k=3) == frozenset()


def test_kmer_set_is_case_insensitive():
    assert kmer_set("acdef") == kmer_set("ACDEF")


def test_containment_is_one_for_a_contained_sequence():
    short = kmer_set("ACDEFGHIK")
    long = kmer_set("MMMMACDEFGHIKMMMM")
    assert containment(short, long) == pytest.approx(1.0)
    # And it is symmetric, because the denominator is the smaller set.
    assert containment(long, short) == pytest.approx(1.0)


def test_containment_of_disjoint_sequences_is_zero():
    assert containment(kmer_set("AAAAAA"), kmer_set("WWWWWW")) == 0.0
    assert containment(frozenset(), kmer_set("ACDEF")) == 0.0


def test_identical_sequences_land_in_one_cluster():
    seqs = ["ACDEFGHIKLMNPQ"] * 4
    labels = greedy_cluster(seqs)
    assert len(set(labels.tolist())) == 1


def test_unrelated_sequences_stay_apart():
    seqs = [
        "ACDEFGHIKLMNPQRSTVWY" * 2,
        "WYTSRQPNMLKIHGFEDCA" * 2,
        "GGGGGGSSSSSSGGGGGGSS",
    ]
    labels = greedy_cluster(seqs, threshold=0.5)
    assert len(set(labels.tolist())) == 3


def test_a_domain_clusters_with_the_protein_containing_it():
    domain = "ACDEFGHIKLMNPQRSTVWYACDEFGHIK"
    full = "MMMMMMMMMM" + domain + "WWWWWWWWWW"
    labels = greedy_cluster([domain, full], threshold=0.6)
    assert labels[0] == labels[1]


def test_threshold_of_one_only_merges_near_duplicates():
    seqs = ["ACDEFGHIKLMNPQRSTVWY", "ACDEFGHIKLMNPQRSTVWY", "ACDEFGHIKLMNPQRSTVWE"]
    labels = greedy_cluster(seqs, threshold=1.0)
    assert labels[0] == labels[1]
    assert labels[2] != labels[0]


def test_labels_are_ordered_by_cluster_size():
    seqs = ["WWWWWWWWWWWWWWWW"] + ["ACDEFGHIKLMNPQRS"] * 3
    labels = greedy_cluster(seqs)
    sizes = cluster_sizes(labels)
    assert sizes[0] == 3
    assert labels[0] != labels[1]


def test_clustering_does_not_depend_on_input_order():
    seqs = [
        "ACDEFGHIKLMNPQRSTVWY",
        "WYTSRQPNMLKIHGFEDCAV",
        "ACDEFGHIKLMNPQRSTVWY",
        "GGGGSSSSGGGGSSSSGGGG",
    ]
    order = [2, 0, 3, 1]
    first = greedy_cluster(seqs)
    second = greedy_cluster([seqs[i] for i in order])
    # Same partition, even though the labels may be numbered differently.
    def partition(labels, idx):
        groups = {}
        for position, label in zip(idx, labels.tolist()):
            groups.setdefault(label, set()).add(position)
        return {frozenset(v) for v in groups.values()}

    assert partition(first, range(len(seqs))) == partition(second, order)


def test_empty_input_returns_empty_labels():
    assert greedy_cluster([]).shape == (0,)


def test_bad_threshold_is_rejected():
    with pytest.raises(ValueError):
        greedy_cluster(["ACDEF"], threshold=0.0)
    with pytest.raises(ValueError):
        greedy_cluster(["ACDEF"], threshold=1.5)


def test_external_mapping_is_renumbered_by_size():
    ids = ["a", "b", "c", "d"]
    mapping = {"a": "clusterX", "b": "clusterY", "c": "clusterY", "d": "clusterY"}
    labels = clusters_from_mapping(ids, mapping)
    assert labels[1] == labels[2] == labels[3] == 0
    assert labels[0] == 1


def test_external_mapping_complains_about_missing_ids():
    with pytest.raises(KeyError):
        clusters_from_mapping(["a", "b"], {"a": 1})


def test_cluster_sizes_sums_to_the_number_of_sequences():
    labels = greedy_cluster(["ACDEFGHIKL" * 2, "ACDEFGHIKL" * 2, "WWWWYYYYWW"])
    assert sum(cluster_sizes(labels).values()) == 3
    assert isinstance(labels, np.ndarray)
