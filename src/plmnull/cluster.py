"""Greedy sequence clustering without an external alignment tool.

The point of clustering here is narrow: group sequences that are similar
enough that putting one in train and another in test would leak the answer.
For that purpose an alignment-free proxy is adequate and it keeps the package
installable with pip alone.

The proxy is k-mer containment,

    sim(a, b) = |K(a) & K(b)| / min(|K(a)|, |K(b)|)

where K(s) is the set of distinct k-mers in s. Containment rather than
Jaccard, because a short domain fully contained in a long multi-domain
protein is exactly the case we want to catch, and Jaccard would score it low.

Containment is a proxy, not a sequence identity. A threshold of 0.5 here is
not the same thing as 50% identity from an alignment, and the two should not
be reported interchangeably. If you have MMseqs2 or CD-HIT clusters already,
pass them straight to the split functions instead; see `clusters_from_mapping`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Sequence

import numpy as np

__all__ = [
    "kmer_set",
    "containment",
    "greedy_cluster",
    "clusters_from_mapping",
    "cluster_sizes",
]


def kmer_set(seq: str, k: int = 3) -> frozenset:
    """Distinct k-mers of a sequence, upper-cased.

    Sequences shorter than k yield the whole sequence as a single token, so
    that very short peptides still cluster with their duplicates rather than
    each becoming a singleton.
    """
    s = seq.upper().strip()
    if not s:
        return frozenset()
    if len(s) < k:
        return frozenset({s})
    return frozenset(s[i : i + k] for i in range(len(s) - k + 1))


def containment(a: frozenset, b: frozenset) -> float:
    """Overlap of two k-mer sets, normalised by the smaller of the two."""
    if not a or not b:
        return 0.0
    denom = min(len(a), len(b))
    return len(a & b) / denom


def greedy_cluster(
    sequences: Sequence[str],
    threshold: float = 0.5,
    k: int = 3,
    max_candidates: int = 200,
) -> np.ndarray:
    """Cluster sequences greedily, longest first.

    This follows the shape of CD-HIT: sort by descending length, and let each
    sequence either join the first representative it is similar enough to, or
    become a representative itself. The result depends on the ordering, which
    is why the ordering is fixed and deterministic (length, then the original
    index to break ties) rather than left to the input order.

    Parameters
    ----------
    sequences
        Amino acid sequences. Case and surrounding whitespace are ignored.
    threshold
        Minimum k-mer containment with a representative for a sequence to join
        its cluster. Higher values give more, smaller clusters.
    k
        k-mer length. 3 is a reasonable default for amino acids; 4 or 5 is
        stricter and faster on large sets, but misses remote similarity.
    max_candidates
        Cap on how many representatives are scored for one sequence. Candidates
        are ranked by how many k-mers they share, so the cap removes a long
        tail of representatives that share one or two k-mers by chance and
        could not clear any sensible threshold. Raise it if you are using a
        very low threshold.

    Returns
    -------
    numpy.ndarray
        Integer cluster label per input sequence, in the input order. Labels
        are renumbered so that cluster 0 is the largest, which makes a
        printed label distribution easy to read.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    if k < 1:
        raise ValueError("k must be at least 1")

    n = len(sequences)
    if n == 0:
        return np.zeros(0, dtype=int)

    sets = [kmer_set(s, k) for s in sequences]
    order = sorted(range(n), key=lambda i: (-len(sets[i]), i))

    # kmer -> representative ids that contain it
    index: Dict[str, List[int]] = defaultdict(list)
    rep_of: Dict[int, int] = {}  # representative id -> its own index
    labels = np.full(n, -1, dtype=int)
    reps: List[int] = []

    for i in order:
        ks = sets[i]
        if not ks:
            labels[i] = len(reps)
            reps.append(i)
            rep_of[i] = labels[i]
            continue

        shared: Dict[int, int] = defaultdict(int)
        for km in ks:
            for r in index.get(km, ()):
                shared[r] += 1

        if shared:
            ranked = sorted(shared.items(), key=lambda kv: -kv[1])[:max_candidates]
            best_rep, best_sim = -1, 0.0
            for r, count in ranked:
                # The shared count is itself the numerator of the containment,
                # so this skips representatives that cannot clear the
                # threshold without paying for the set intersection.
                if count < threshold * min(len(ks), len(sets[r])):
                    continue
                sim = containment(ks, sets[r])
                if sim > best_sim:
                    best_rep, best_sim = r, sim
                if best_sim >= 1.0:
                    break
            if best_rep >= 0 and best_sim >= threshold:
                labels[i] = rep_of[best_rep]
                continue

        labels[i] = len(reps)
        reps.append(i)
        rep_of[i] = labels[i]
        for km in ks:
            index[km].append(i)

    return _relabel_by_size(labels)


def _relabel_by_size(labels: np.ndarray) -> np.ndarray:
    """Renumber labels so 0 is the largest cluster, ties broken by first use."""
    uniq, counts = np.unique(labels, return_counts=True)
    size = {int(u): int(c) for u, c in zip(uniq, counts)}
    first_seen: Dict[int, int] = {}
    for position, value in enumerate(labels.tolist()):
        first_seen.setdefault(int(value), position)
    order = sorted(size, key=lambda u: (-size[u], first_seen[u]))
    remap = {old: new for new, old in enumerate(order)}
    return np.array([remap[int(x)] for x in labels], dtype=int)


def clusters_from_mapping(
    ids: Sequence[str], mapping: Dict[str, object]
) -> np.ndarray:
    """Turn an external clustering into integer labels in the order of `ids`.

    Use this when you already have MMseqs2, CD-HIT or UniRef clusters. Any
    hashable value works as a cluster key; the function only renumbers.

    Raises
    ------
    KeyError
        If an id is missing from the mapping. Silently dropping sequences here
        would quietly weaken the split, so it is an error instead.
    """
    missing = [i for i in ids if i not in mapping]
    if missing:
        raise KeyError(
            f"{len(missing)} id(s) missing from the cluster mapping, "
            f"first few: {missing[:5]}"
        )
    keys = [mapping[i] for i in ids]
    seen: Dict[object, int] = {}
    out = []
    for key in keys:
        if key not in seen:
            seen[key] = len(seen)
        out.append(seen[key])
    return _relabel_by_size(np.array(out, dtype=int))


def cluster_sizes(labels: Iterable[int]) -> Dict[int, int]:
    """Cluster label to member count, largest first."""
    arr = np.asarray(list(labels))
    uniq, counts = np.unique(arr, return_counts=True)
    pairs = sorted(zip(uniq.tolist(), counts.tolist()), key=lambda kv: -kv[1])
    return {int(u): int(c) for u, c in pairs}
