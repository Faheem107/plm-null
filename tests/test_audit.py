"""Behavioural tests for the audit.

These are the tests that matter. Each one builds a dataset where the right
answer is known by construction, and checks that the audit reports it.
"""

import numpy as np
import pandas as pd
import pytest

from plmnull import audit

AAS = "ACDEFGHIKLMNPQRSTVWY"


def mutate(seq, n, rng):
    s = list(seq)
    for pos in rng.choice(len(s), size=n, replace=False):
        s[pos] = AAS[rng.integers(len(AAS))]
    return "".join(s)


def family_dataset(n_families=40, per_family=5, length=120, n_mut=4, seed=0):
    """Families of near-duplicates, with a label fixed at the family level."""
    rng = np.random.default_rng(seed)
    seqs, fams = [], []
    for f in range(n_families):
        parent = "".join(AAS[i] for i in rng.integers(0, len(AAS), length))
        for _ in range(per_family):
            seqs.append(mutate(parent, n_mut, rng))
            fams.append(f)
    return seqs, np.array(fams)


def test_a_composition_driven_label_is_caught_by_the_composition_baseline():
    rng = np.random.default_rng(1)
    seqs = []
    for _ in range(200):
        n_k = rng.integers(0, 30)
        rest = "".join(AAS[i] for i in rng.integers(0, len(AAS), 100 - n_k))
        seqs.append("K" * n_k + rest)
    y = np.array([s.count("K") for s in seqs])
    y = (y > np.median(y)).astype(int)

    result = audit(seqs, y, n_boot=0)
    assert result.task == "binary"
    assert result.table.loc["composition", "grouped"] > 0.9
    # And knowing only the length tells you nothing, because every sequence
    # here is the same length.
    assert result.table.loc["length", "grouped"] == pytest.approx(0.5, abs=0.1)


def test_a_random_split_inflates_a_family_level_label():
    # The label is a coin flip per family and has nothing to do with the
    # protein. A grouped split should see chance. A random split lets the
    # model recognise the family from its composition and look good.
    seqs, fams = family_dataset(seed=2)
    rng = np.random.default_rng(3)
    family_label = rng.integers(0, 2, fams.max() + 1)
    y = family_label[fams]

    result = audit(seqs, y, clusters=fams, n_boot=0)
    grouped = result.table.loc["composition", "grouped"]
    random = result.table.loc["composition", "random"]

    assert grouped == pytest.approx(0.5, abs=0.15)
    assert random > 0.85
    assert result.table.loc["composition", "leakage"] > 0.3


def test_an_informative_embedding_beats_the_baselines_with_a_clean_interval():
    seqs, fams = family_dataset(n_families=50, seed=4)
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, len(seqs))
    # An embedding that genuinely carries the label, independent of family.
    emb = np.column_stack(
        [y + rng.normal(0, 0.5, len(y)), rng.normal(0, 1, len(y))]
    )

    result = audit(seqs, y, embeddings=emb, clusters=fams, n_boot=400, seed=6)
    assert result.table.loc["embedding", "grouped"] > 0.85
    assert (result.comparisons["lo"] > 0).all()


def test_an_uninformative_embedding_does_not_beat_the_baselines():
    seqs, fams = family_dataset(n_families=40, seed=7)
    rng = np.random.default_rng(8)
    y = rng.integers(0, 2, len(seqs))
    emb = rng.normal(0, 1, (len(seqs), 16))

    result = audit(seqs, y, embeddings=emb, clusters=fams, n_boot=400, seed=9)
    # The interval against at least one baseline must include zero, which is
    # what the summary warns about.
    assert (result.comparisons["lo"] <= 0).any()
    assert "not shown to beat" in result.summary()


def test_regression_is_detected_and_scored_with_spearman():
    rng = np.random.default_rng(10)
    seqs = ["".join(AAS[i] for i in rng.integers(0, 20, 80)) for _ in range(150)]
    y = np.array([s.count("W") + rng.normal(0, 0.5) for s in seqs], dtype=float)

    result = audit(seqs, y, n_boot=0)
    assert result.task == "regression"
    assert result.metric == "spearman"
    assert result.table.loc["composition", "grouped"] > 0.7


def test_the_grouped_split_really_is_grouped():
    seqs, fams = family_dataset(n_families=20, seed=11)
    y = np.random.default_rng(12).integers(0, 2, len(seqs))
    result = audit(seqs, y, clusters=fams, n_boot=0)
    assert result.folds["shared_clusters"] == 0


def test_clusters_are_computed_when_not_supplied():
    seqs, fams = family_dataset(n_families=15, per_family=4, seed=13)
    y = np.random.default_rng(14).integers(0, 2, len(seqs))
    result = audit(seqs, y, n_boot=0)
    # The clustering should recover roughly the families it was given.
    assert 10 <= len(np.unique(result.clusters)) <= 20


def test_extra_features_appear_in_the_table():
    seqs, fams = family_dataset(n_families=12, seed=15)
    rng = np.random.default_rng(16)
    y = rng.integers(0, 2, len(seqs))
    extra = {"my_descriptor": rng.normal(size=(len(seqs), 3))}
    result = audit(seqs, y, clusters=fams, extra_features=extra, n_boot=0)
    assert "my_descriptor" in result.table.index


def test_baselines_can_be_restricted():
    seqs, fams = family_dataset(n_families=12, seed=17)
    y = np.random.default_rng(18).integers(0, 2, len(seqs))
    result = audit(seqs, y, clusters=fams, baselines=["constant", "composition"], n_boot=0)
    assert set(result.table.index) == {"constant", "composition"}


def test_the_constant_baseline_is_at_chance():
    seqs, fams = family_dataset(n_families=12, seed=19)
    y = np.random.default_rng(20).integers(0, 2, len(seqs))
    result = audit(seqs, y, clusters=fams, n_boot=0)
    assert result.table.loc["constant", "grouped"] == pytest.approx(0.5, abs=0.01)


def test_shape_and_length_mismatches_are_rejected():
    seqs = ["ACDEF"] * 10
    y = np.zeros(10)
    with pytest.raises(ValueError):
        audit(seqs, np.zeros(9))
    with pytest.raises(ValueError):
        audit(seqs, y, embeddings=np.zeros((9, 4)))
    with pytest.raises(ValueError):
        audit(seqs, y, clusters=np.zeros(3))
    with pytest.raises(ValueError):
        audit(["ACDEF", "GHIKL"], np.zeros(2))


def test_result_summary_is_printable():
    seqs, fams = family_dataset(n_families=12, seed=21)
    y = np.random.default_rng(22).integers(0, 2, len(seqs))
    text = audit(seqs, y, clusters=fams, n_boot=0).summary()
    assert "task: binary" in text
    assert "grouped" in text
    assert isinstance(text, str)


def test_table_columns_are_stable():
    seqs, fams = family_dataset(n_families=12, seed=23)
    y = np.random.default_rng(24).integers(0, 2, len(seqs))
    result = audit(seqs, y, clusters=fams, n_boot=0)
    assert list(result.table.columns) == [
        "n_features",
        "grouped",
        "random",
        "leakage",
    ]
    assert isinstance(result.table, pd.DataFrame)


def test_a_group_level_label_cannot_be_scored_one_group_per_fold():
    # This is the trap the benchmark fell into. The label belongs to the
    # group, so holding out one group at a time gives every test fold a
    # single class and AUROC has nothing to rank. The right answer is NaN
    # and an explanation, not a number.
    seqs, fams = family_dataset(n_families=8, per_family=10, seed=30)
    y = (fams >= 4).astype(int)  # label is a property of the family
    result = audit(seqs, y, clusters=fams, n_splits=8, n_boot=0)
    assert np.isnan(result.table.loc["composition", "grouped"])
    assert all(v == 0 for v in result.n_scored_folds.values())
    assert "single class" in result.summary()


def test_pairing_groups_into_folds_makes_it_scorable_again():
    # Same data, but each fold holds two families, one of each label.
    seqs, fams = family_dataset(n_families=8, per_family=10, seed=30)
    y = (fams >= 4).astype(int)
    paired = np.where(fams < 4, fams, fams - 4)  # 0..3, each with both labels
    result = audit(seqs, y, clusters=paired, n_splits=4, n_boot=0)
    assert not np.isnan(result.table.loc["composition", "grouped"])
    assert all(v > 0 for v in result.n_scored_folds.values())
