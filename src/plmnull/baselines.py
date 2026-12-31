"""The ladder of null models.

Each featuriser turns a list of sequences into a dense array. They are
deliberately dull. The question they answer is not "what is the best model"
but "how much of the reported score survives if the model is told almost
nothing about the protein".

The rungs, in order of how much they know:

===================  =====  =====================================================
Featuriser           Dims   What it knows
===================  =====  =====================================================
Constant             1      Nothing. Gives the majority class or the mean.
Length               2      How long the protein is.
Composition          20     How often each amino acid occurs.
Dipeptide            400    How often each ordered pair occurs.
ReducedDipeptide     49     The same, over 7 physicochemical groups.
===================  =====  =====================================================

Length is on the ladder because it is the most common silent confounder in
protein datasets: thermostable proteins are shorter on average, secreted
proteins differ in length from cytosolic ones, and any dataset assembled from
two sources usually differs in length between them.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

__all__ = [
    "AMINO_ACIDS",
    "REDUCED_ALPHABET",
    "constant_features",
    "length_features",
    "composition_features",
    "dipeptide_features",
    "reduced_dipeptide_features",
    "BASELINES",
    "build_baselines",
]

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

#: Murphy, Wallqvist and Levy (2000), the 7 group reduction. Cysteine is kept
#: on its own because disulfides make it behave unlike the other small ones.
REDUCED_ALPHABET: Dict[str, str] = {}
for _group, _members in {
    "A": "AGST",       # small
    "C": "C",          # cysteine
    "D": "DENQ",       # acidic and amide
    "K": "KRH",        # basic
    "L": "LVIM",       # aliphatic
    "F": "FYW",        # aromatic
    "P": "P",          # proline
}.items():
    for _aa in _members:
        REDUCED_ALPHABET[_aa] = _group


def _clean(seq: str) -> str:
    return "".join(c for c in seq.upper() if c.isalpha())


def constant_features(sequences: Sequence[str]) -> np.ndarray:
    """A single column of ones. The intercept-only model."""
    return np.ones((len(sequences), 1), dtype=float)


def length_features(sequences: Sequence[str]) -> np.ndarray:
    """Length and log length.

    Both, because a linear model on length alone cannot express a saturating
    relationship, and most length effects in protein data saturate.
    """
    lengths = np.array([len(_clean(s)) for s in sequences], dtype=float)
    return np.column_stack([lengths, np.log1p(lengths)])


def composition_features(sequences: Sequence[str]) -> np.ndarray:
    """Frequency of each of the 20 standard amino acids.

    Frequencies rather than counts, so that this rung is not a disguised
    copy of the length rung. Non-standard residues (X, B, Z, U, O) are
    ignored in the numerator and the denominator.
    """
    index = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
    out = np.zeros((len(sequences), len(AMINO_ACIDS)), dtype=float)
    for row, seq in enumerate(sequences):
        counts = np.zeros(len(AMINO_ACIDS), dtype=float)
        for ch in _clean(seq):
            j = index.get(ch)
            if j is not None:
                counts[j] += 1.0
        total = counts.sum()
        if total > 0:
            out[row] = counts / total
    return out


def _pair_features(sequences: Sequence[str], alphabet: str, mapping=None) -> np.ndarray:
    index = {a: i for i, a in enumerate(alphabet)}
    size = len(alphabet)
    out = np.zeros((len(sequences), size * size), dtype=float)
    for row, seq in enumerate(sequences):
        clean = _clean(seq)
        if mapping is not None:
            clean = "".join(mapping.get(c, "") for c in clean)
        total = 0.0
        for a, b in zip(clean, clean[1:]):
            i, j = index.get(a), index.get(b)
            if i is not None and j is not None:
                out[row, i * size + j] += 1.0
                total += 1.0
        if total > 0:
            out[row] /= total
    return out


def dipeptide_features(sequences: Sequence[str]) -> np.ndarray:
    """Frequency of each of the 400 ordered amino acid pairs."""
    return _pair_features(sequences, AMINO_ACIDS)


def reduced_dipeptide_features(sequences: Sequence[str]) -> np.ndarray:
    """Dipeptide frequencies over 7 physicochemical groups, so 49 columns.

    Useful when the dataset is small enough that 400 columns would overfit
    but single-residue composition is clearly not enough.
    """
    groups = "ACDKLFP"
    return _pair_features(sequences, groups, mapping=REDUCED_ALPHABET)


#: Name to featuriser, in increasing order of what the model is told.
BASELINES = {
    "constant": constant_features,
    "length": length_features,
    "composition": composition_features,
    "reduced_dipeptide": reduced_dipeptide_features,
    "dipeptide": dipeptide_features,
}


def build_baselines(
    sequences: Sequence[str], names: Sequence[str] | None = None
) -> Dict[str, np.ndarray]:
    """Compute several baseline feature matrices at once.

    Parameters
    ----------
    sequences
        Amino acid sequences.
    names
        Which rungs to build. Defaults to all of them. An unknown name is an
        error rather than a silent skip.
    """
    chosen: List[str] = list(names) if names is not None else list(BASELINES)
    unknown = [n for n in chosen if n not in BASELINES]
    if unknown:
        raise KeyError(
            f"unknown baseline(s) {unknown}; available: {sorted(BASELINES)}"
        )
    return {name: BASELINES[name](sequences) for name in chosen}
