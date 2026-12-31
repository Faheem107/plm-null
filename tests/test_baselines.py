import numpy as np
import pytest

from plmnull.baselines import (
    AMINO_ACIDS,
    build_baselines,
    composition_features,
    constant_features,
    dipeptide_features,
    length_features,
    reduced_dipeptide_features,
)


def test_constant_features_have_one_column_of_ones():
    x = constant_features(["AAA", "CCC"])
    assert x.shape == (2, 1)
    assert np.all(x == 1.0)


def test_length_features_track_length():
    x = length_features(["A" * 10, "A" * 100])
    assert x[0, 0] == 10
    assert x[1, 0] == 100
    assert x[1, 1] > x[0, 1]


def test_length_ignores_non_letters():
    assert length_features(["AC-DE*"])[0, 0] == 4


def test_composition_rows_sum_to_one():
    x = composition_features(["ACDEFGHIKLMNPQRSTVWY", "AAAACCCC", "MKV"])
    assert np.allclose(x.sum(axis=1), 1.0)


def test_composition_is_a_frequency_not_a_count():
    short = composition_features(["AC"])
    long = composition_features(["ACACACACAC"])
    assert np.allclose(short, long)


def test_composition_puts_each_residue_in_the_right_column():
    x = composition_features(["WWWW"])
    assert x[0, AMINO_ACIDS.index("W")] == pytest.approx(1.0)
    assert x.sum() == pytest.approx(1.0)


def test_composition_ignores_non_standard_residues():
    # X and B are not among the 20, so the row is all alanine.
    x = composition_features(["AXBA"])
    assert x[0, AMINO_ACIDS.index("A")] == pytest.approx(1.0)


def test_empty_sequence_gives_an_all_zero_composition_row():
    x = composition_features([""])
    assert x.shape == (1, 20)
    assert np.all(x == 0.0)


def test_dipeptide_has_four_hundred_columns_and_sums_to_one():
    x = dipeptide_features(["ACDEFGHIKLMNPQRSTVWY"])
    assert x.shape == (1, 400)
    assert x.sum() == pytest.approx(1.0)


def test_dipeptide_is_ordered():
    ac = dipeptide_features(["ACAC"])
    ca = dipeptide_features(["CACA"])
    assert not np.allclose(ac, ca)


def test_dipeptide_of_a_single_residue_is_all_zero():
    assert dipeptide_features(["A"]).sum() == 0.0


def test_reduced_dipeptide_has_forty_nine_columns():
    x = reduced_dipeptide_features(["ACDEFGHIKLMNPQRSTVWY"])
    assert x.shape == (1, 49)
    assert x.sum() == pytest.approx(1.0)


def test_reduced_alphabet_merges_similar_residues():
    # L, V, I and M are one group, so these two are identical after reduction.
    a = reduced_dipeptide_features(["LLLL"])
    b = reduced_dipeptide_features(["VVVV"])
    assert np.allclose(a, b)
    # But a different group is not merged with them.
    c = reduced_dipeptide_features(["KKKK"])
    assert not np.allclose(a, c)


def test_build_baselines_returns_every_rung_by_default():
    out = build_baselines(["ACDEF", "GHIKL"])
    assert set(out) == {
        "constant",
        "length",
        "composition",
        "reduced_dipeptide",
        "dipeptide",
    }
    assert all(v.shape[0] == 2 for v in out.values())


def test_build_baselines_can_be_restricted():
    out = build_baselines(["ACDEF"], names=["length", "composition"])
    assert set(out) == {"length", "composition"}


def test_unknown_baseline_name_is_an_error():
    with pytest.raises(KeyError):
        build_baselines(["ACDEF"], names=["composition", "esm2"])
