"""Command line entry point.

    plm-null audit --fasta seqs.fasta --labels labels.csv --embeddings emb.npy

The embeddings file is a .npy array whose rows are in the same order as the
FASTA. Producing it is your job and depends on which model you are testing;
``examples/embed_with_esm.py`` shows one way.
"""

from __future__ import annotations

import argparse
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .audit import audit
from .cluster import cluster_sizes, greedy_cluster


def read_fasta(path: str) -> Tuple[List[str], List[str]]:
    """Minimal FASTA reader. Returns (ids, sequences).

    Deliberately not using Biopython, so that the package installs with four
    well-known dependencies and nothing else.
    """
    ids: List[str] = []
    seqs: List[str] = []
    current: List[str] = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if ids:
                    seqs.append("".join(current))
                ids.append(line[1:].split()[0] if len(line) > 1 else f"seq{len(ids)}")
                current = []
            else:
                current.append(line)
    if ids:
        seqs.append("".join(current))
    if not ids:
        raise ValueError(f"no sequences found in {path}")
    return ids, seqs


def read_labels(path: str, ids: List[str]) -> np.ndarray:
    """Read a two-column CSV of id,label and order it to match the FASTA."""
    frame = pd.read_csv(path)
    if frame.shape[1] < 2:
        raise ValueError("labels file needs at least two columns: id and label")
    id_col, label_col = frame.columns[0], frame.columns[1]
    lookup: Dict[str, float] = dict(
        zip(frame[id_col].astype(str), frame[label_col].astype(float))
    )
    missing = [i for i in ids if i not in lookup]
    if missing:
        raise KeyError(
            f"{len(missing)} sequence id(s) have no label, "
            f"first few: {missing[:5]}"
        )
    return np.array([lookup[i] for i in ids], dtype=float)


def _cmd_audit(args: argparse.Namespace) -> int:
    ids, seqs = read_fasta(args.fasta)
    y = read_labels(args.labels, ids)

    embeddings = None
    if args.embeddings:
        embeddings = np.load(args.embeddings)
        if embeddings.shape[0] != len(seqs):
            print(
                f"embeddings have {embeddings.shape[0]} rows but the FASTA has "
                f"{len(seqs)} sequences",
                file=sys.stderr,
            )
            return 2

    result = audit(
        seqs,
        y,
        embeddings=embeddings,
        threshold=args.threshold,
        k=args.k,
        n_splits=args.folds,
        n_boot=args.bootstrap,
        metric=args.metric,
        seed=args.seed,
    )
    print(result.summary())

    if args.out:
        result.table.to_csv(args.out)
        print(f"\nwrote {args.out}")
    return 0


def _cmd_cluster(args: argparse.Namespace) -> int:
    ids, seqs = read_fasta(args.fasta)
    labels = greedy_cluster(seqs, threshold=args.threshold, k=args.k)
    sizes = cluster_sizes(labels)
    print(f"{len(seqs)} sequences in {len(sizes)} clusters")
    largest = next(iter(sizes.values())) if sizes else 0
    print(f"largest cluster holds {largest} ({largest / len(seqs):.1%})")
    singletons = sum(1 for v in sizes.values() if v == 1)
    print(f"{singletons} singleton cluster(s)")
    if args.out:
        pd.DataFrame({"id": ids, "cluster": labels}).to_csv(args.out, index=False)
        print(f"wrote {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plm-null",
        description=(
            "Check a protein property model against trivial baselines, "
            "under splits that do not leak homologs."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--fasta", required=True, help="input sequences")
    common.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="k-mer containment needed to join a cluster (default 0.5)",
    )
    common.add_argument("--k", type=int, default=3, help="k-mer length (default 3)")
    common.add_argument("--out", help="write a CSV here as well as printing")

    a = sub.add_parser("audit", parents=[common], help="run the full audit")
    a.add_argument("--labels", required=True, help="CSV of id,label")
    a.add_argument("--embeddings", help="npy array, one row per sequence")
    a.add_argument("--folds", type=int, default=5)
    a.add_argument("--bootstrap", type=int, default=2000, help="0 to skip intervals")
    a.add_argument("--metric", default=None, help="auroc, average_precision, spearman")
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(func=_cmd_audit)

    c = sub.add_parser(
        "cluster", parents=[common], help="cluster only, and report the sizes"
    )
    c.set_defaults(func=_cmd_cluster)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
