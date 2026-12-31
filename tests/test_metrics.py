import numpy as np
import pytest

from plmnull.metrics import infer_task, paired_bootstrap, score


def test_two_valued_labels_are_binary():
    assert infer_task([0, 1, 1, 0]) == "binary"
    assert infer_task([3.0, 7.0, 3.0]) == "binary"


def test_many_valued_labels_are_regression():
    assert infer_task([0.1, 0.5, 0.9, 1.3]) == "regression"
    assert infer_task([1, 2, 3, 4, 5]) == "regression"


def test_perfect_ranking_scores_one():
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.8, 0.9]
    assert score(y, p, "binary") == pytest.approx(1.0)


def test_reversed_ranking_scores_zero():
    y = [0, 0, 1, 1]
    p = [0.9, 0.8, 0.2, 0.1]
    assert score(y, p, "binary") == pytest.approx(0.0)


def test_constant_prediction_is_chance():
    y = [0, 1, 0, 1]
    assert score(y, [0.5] * 4, "binary") == pytest.approx(0.5)


def test_single_class_gives_nan_rather_than_raising():
    assert np.isnan(score([1, 1, 1], [0.1, 0.5, 0.9], "binary"))


def test_regression_metrics_agree_on_a_monotone_relationship():
    y = np.arange(20, dtype=float)
    p = y ** 2
    assert score(y, p, "regression", "spearman") == pytest.approx(1.0)
    assert score(y, p, "regression", "pearson") < 1.0


def test_constant_regression_prediction_gives_nan_correlation():
    assert np.isnan(score(np.arange(10.0), np.ones(10), "regression"))


def test_unknown_task_and_metric_are_errors():
    with pytest.raises(KeyError):
        score([0, 1], [0.1, 0.9], "ranking")
    with pytest.raises(KeyError):
        score([0, 1], [0.1, 0.9], "binary", "spearman")


def test_bootstrap_interval_brackets_the_observed_difference():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    good = y + rng.normal(0, 0.4, 300)
    bad = rng.normal(0, 1, 300)
    groups = np.repeat(np.arange(60), 5)
    out = paired_bootstrap(y, good, bad, groups, "binary", n_boot=400, seed=1)
    assert out["delta"] > 0
    assert out["lo"] <= out["delta"] <= out["hi"]
    assert out["lo"] > 0  # the better model is clearly better


def test_bootstrap_interval_covers_zero_for_two_equivalent_models():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 200)
    a = y + rng.normal(0, 1.0, 200)
    b = y + rng.normal(0, 1.0, 200)
    groups = np.repeat(np.arange(40), 5)
    out = paired_bootstrap(y, a, b, groups, "binary", n_boot=400, seed=3)
    assert out["lo"] < 0 < out["hi"]


def test_clustered_resampling_gives_a_wider_interval_than_pretending_independence():
    # 20 clusters of 10 near-identical members. Treating the 200 rows as
    # independent understates the uncertainty; that is the whole reason the
    # bootstrap resamples clusters.
    rng = np.random.default_rng(4)
    cluster_signal = rng.normal(0, 1, 20)
    y = np.repeat((cluster_signal > 0).astype(int), 10)
    a = np.repeat(cluster_signal, 10) + rng.normal(0, 0.3, 200)
    b = rng.normal(0, 1, 200)
    clustered = paired_bootstrap(
        y, a, b, np.repeat(np.arange(20), 10), "binary", n_boot=500, seed=5
    )
    independent = paired_bootstrap(
        y, a, b, np.arange(200), "binary", n_boot=500, seed=5
    )
    assert (clustered["hi"] - clustered["lo"]) > (
        independent["hi"] - independent["lo"]
    )


def test_bootstrap_is_reproducible():
    rng = np.random.default_rng(6)
    y = rng.integers(0, 2, 100)
    a, b = rng.normal(size=100), rng.normal(size=100)
    g = np.repeat(np.arange(20), 5)
    first = paired_bootstrap(y, a, b, g, "binary", n_boot=200, seed=9)
    second = paired_bootstrap(y, a, b, g, "binary", n_boot=200, seed=9)
    assert first == second
