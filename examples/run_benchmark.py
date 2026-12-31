#!/usr/bin/env python3
"""Reproduce the benchmark reported in the README.

    python examples/run_benchmark.py

Reads `data/`, writes `results/`. Takes a couple of minutes on a laptop and
needs no GPU and no network.

Three ways of splitting the same 6400 proteins are compared:

random
    Shuffled 5-fold. What most papers report.
homology
    5-fold on k-mer containment clusters, so a sequence and its close
    relatives stay on the same side. What a careful paper reports.
organism
    Leave one organism out, 16 folds. The label in this dataset is a
    property of the organism, not of the individual protein, so this is the
    only split that asks the question the task claims to ask: does this work
    on a species you have never seen?
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from plmnull import audit, greedy_cluster  # noqa: E402
from plmnull.baselines import build_baselines  # noqa: E402
from plmnull.cli import read_fasta  # noqa: E402
from plmnull.cluster import cluster_sizes  # noqa: E402
from plmnull.metrics import weighted_fold_score  # noqa: E402
from plmnull.splits import grouped_folds  # noqa: E402
from plmnull.audit import out_of_fold_predictions  # noqa: E402

DATA = ROOT / "data"
RESULTS = ROOT / "results"
BASELINES = ["constant", "length", "composition", "reduced_dipeptide", "dipeptide"]
SEED = 0


def load():
    ids, seqs = read_fasta(DATA / "proteins.fasta")
    labels = pd.read_csv(DATA / "labels.csv").set_index("accession")
    meta = pd.read_csv(DATA / "metadata.csv").set_index("accession")
    y = labels.loc[ids, "label"].to_numpy(dtype=float)
    organism = meta.loc[ids, "short"].to_numpy()
    domain = meta.loc[ids, "domain"].to_numpy()
    return ids, seqs, y, organism, domain


def score_under(groups, seqs, y, n_splits, label):
    """Weighted-fold AUROC for every baseline under one grouping."""
    features = build_baselines(seqs, names=BASELINES)
    folds = grouped_folds(groups, n_splits=n_splits, seed=SEED)
    out = {}
    for name, X in features.items():
        pred, fold_id = out_of_fold_predictions(X, y, folds, "binary", SEED)
        out[name] = weighted_fold_score(y, pred, fold_id, "binary", "auroc")
    print(f"  {label}: {len(folds)} folds", file=sys.stderr)
    return out


def threshold_sweep(seqs):
    rows = []
    for k, threshold in [(3, 0.4), (3, 0.5), (4, 0.5), (5, 0.5), (5, 0.7), (5, 0.9)]:
        labels = greedy_cluster(seqs, threshold=threshold, k=k)
        sizes = cluster_sizes(labels)
        rows.append(
            {
                "k": k,
                "threshold": threshold,
                "clusters": len(sizes),
                "largest": next(iter(sizes.values())),
                "singletons": sum(1 for v in sizes.values() if v == 1),
                "pct_singleton": 100 * sum(1 for v in sizes.values() if v == 1) / len(seqs),
            }
        )
        print(f"  k={k} t={threshold}: {len(sizes)} clusters", file=sys.stderr)
    return pd.DataFrame(rows)


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    ids, seqs, y, organism, domain = load()
    print(
        f"{len(seqs)} proteins, {int(y.sum())} thermophile, "
        f"{len(np.unique(organism))} organisms",
        file=sys.stderr,
    )

    print("clustering sweep", file=sys.stderr)
    sweep = threshold_sweep(seqs)
    sweep.to_csv(RESULTS / "clustering_sweep.csv", index=False)

    clusters = greedy_cluster(seqs, threshold=0.5, k=5)
    org_id = pd.factorize(organism)[0]

    print("scoring", file=sys.stderr)
    regimes = {
        "random": score_under(np.arange(len(seqs)), seqs, y, 5, "random"),
        "homology": score_under(clusters, seqs, y, 5, "homology"),
        "organism": score_under(org_id, seqs, y, 16, "organism"),
    }
    table = pd.DataFrame(regimes).loc[BASELINES]
    table["drop_random_to_organism"] = table["random"] - table["organism"]
    table.index.name = "features"
    table.to_csv(RESULTS / "benchmark.csv")

    # Per-organism breakdown for the composition baseline, so the reader can
    # see which species the model fails on rather than only the average.
    X = build_baselines(seqs, names=["composition"])["composition"]
    folds = grouped_folds(org_id, n_splits=16, seed=SEED)
    pred, fold_id = out_of_fold_predictions(X, y, folds, "binary", SEED)
    rows = []
    for name in np.unique(organism):
        mask = organism == name
        rows.append(
            {
                "organism": name,
                "label": int(y[mask][0]),
                "n": int(mask.sum()),
                "mean_score": float(np.nanmean(pred[mask])),
                "domain": domain[mask][0],
            }
        )
    per_org = pd.DataFrame(rows).sort_values("mean_score", ascending=False)
    per_org.to_csv(RESULTS / "per_organism.csv", index=False)

    print("\n" + table.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\n" + per_org.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    try:
        make_figure(table, per_org)
    except ImportError:
        print("\nmatplotlib not installed, skipping the figure", file=sys.stderr)
    return 0


def make_figure(table, per_org):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    width = 0.26
    x = np.arange(len(table))
    for i, (regime, colour) in enumerate(
        [("random", "#b8c6d1"), ("homology", "#6d93b0"), ("organism", "#1b4f77")]
    ):
        ax.bar(x + (i - 1) * width, table[regime], width, label=regime, color=colour)
    ax.axhline(0.5, color="#555", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(table.index, rotation=20, ha="right")
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Same features, three ways of splitting")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    colours = ["#1b4f77" if v == 1 else "#c06a3a" for v in per_org["label"]]
    ax.barh(per_org["organism"], per_org["mean_score"], color=colours)
    ax.axvline(0.5, color="#555", lw=0.8, ls="--")
    ax.set_xlabel("mean predicted P(thermophile), organism held out")
    ax.set_title("Where the composition model fails")
    ax.invert_yaxis()
    ax.tick_params(labelsize=8)

    fig.tight_layout()
    fig.savefig(RESULTS / "benchmark.png", dpi=160)
    print(f"\nwrote {RESULTS / 'benchmark.png'}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
