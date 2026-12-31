# plm-null

**How much does a protein language model actually add over counting amino acids?**

A small Python package for answering that question honestly, and a worked
example on 6400 real proteins.

The short version of what I found: on a standard thermostability task, just
counting amino acids gets AUROC **0.90** on the hardest split I could
construct. A single number, the fraction of residues in the set IVYWREL,
gets **0.82** with no model fitted at all. If an embedding model reports 0.93
on a task like this, the interesting figure is not 0.93, it is the 0.03.

```bash
pip install -e .
python examples/run_benchmark.py     # reproduces everything below, ~2 minutes, no GPU
```

![benchmark](results/benchmark.png)

---

## Why I wrote it

I kept reading protein property prediction papers that reported a number for
a large pretrained model and no number for anything simple. Two things are
usually left unchecked:

1. **Homology leakage.** Random splits put a protein in test and its close
   relative in train, so part of the score is memorisation.
2. **Trivial baselines.** Amino acid composition is a 20 number summary that
   you can compute in one line, and on a lot of tasks it is most of the way
   there.

Neither point is mine. Both are well known and both keep going unreported,
I think partly because checking them is more fiddly than it sounds. This
package makes the check take three lines.

```python
from plmnull import audit

result = audit(sequences, labels, embeddings=my_vectors)
print(result.summary())
```

It computes clusters, builds splits that respect them, fits the same linear
model on each rung of a baseline ladder and on your embedding, and reports
the difference with a confidence interval. It has no deep learning
dependency and no opinion about which model you are testing. You bring the
embedding, it brings the scepticism.

---

## The task

6400 proteins from 16 species, half of which grow at 68 C or above and half
at 38 C or below. Predict which, from sequence. Everything is reviewed
Swiss-Prot, 400 proteins per species so that no one proteome dominates, and
archaea appear on both sides so the task is not secretly "tell archaea from
bacteria". Full description in [`data/README.md`](data/README.md), and
[`data/fetch_dataset.py`](data/fetch_dataset.py) rebuilds it from UniProt.

This is a real task, not a toy. It is also an easy one, which is the point:
if the baselines are strong here, a paper reporting a large model on this
kind of data owes the reader a baseline column.

---

## Results

Same features, same model, three ways of splitting the data. AUROC, scored
within each fold and averaged weighted by fold size.

| Features | dims | random | homology | organism pairs |
|---|---:|---:|---:|---:|
| constant (intercept only) | 1 | 0.500 | 0.500 | 0.500 |
| length | 2 | 0.552 | 0.551 | 0.552 |
| **composition** | **20** | **0.920** | **0.919** | **0.900** |
| reduced dipeptide | 49 | 0.846 | 0.844 | 0.829 |
| dipeptide | 400 | 0.940 | 0.930 | 0.911 |

And with no model fitted at all, just the fraction of the sequence made of a
given residue set, scored directly:

| Residues | AUROC |
|---|---:|
| IVYWREL | 0.820 |
| charged, DEKR | 0.734 |
| K | 0.695 |
| E | 0.692 |
| I | 0.601 |
| Q | 0.241 |

IVYWREL is the set reported by Zeldovich, Berezovsky and Shakhnovich (2007)
to track growth temperature. I did not expect a single unfitted fraction to
reach 0.82. Glutamine at 0.241 is the same signal upside down: Q is rare in
thermophiles, which is usually explained by it deamidating when hot.

### Three things I got wrong

**I expected homology leakage to be the big effect here. It is not.** The gap
between random and homology-aware splits is 0.001 for composition and 0.010
for dipeptides. The reason is visible in the clustering: at k=5 and a
containment threshold of 0.5, 5651 of the 6400 sequences are in a cluster of
one. These are 16 distantly related proteomes with 400 proteins sampled from
each, so there is little close homology to leak in the first place. On a
dataset built from one protein family, I would expect the opposite. The
honest conclusion is that leakage is dataset specific and has to be measured
rather than assumed, which is an argument for the tool but not the argument
I started with.

**My first split design produced no number at all.** I held out one organism
per fold, which seemed like the strictest possible test. Every cell came back
NaN. A single organism's proteins all carry the same label, so each test fold
had one class and AUROC had nothing to rank. The fix is to hold out one hot
and one cold organism together, 8 folds instead of 16. The package now says
this out loud instead of printing NaN, and there is a test for it.

**Pooling out-of-fold predictions invented signal.** My first scorer pooled
every out-of-fold prediction and scored once. The intercept-only baseline,
which knows literally nothing, came out at AUROC 0.29 on random labels. Each
fold's model is calibrated to its own training set's base rate, so a pooled
prediction quietly encodes which fold a sequence was in, and fold membership
correlates with the label by chance. Scoring inside each fold and weighting
by fold size fixes it, and the constant baseline now reads exactly 0.500,
which is how I know it is right.

### Where the model fails

The right panel of the figure is the mean predicted probability per species
with that species held out.

The three archaeal mesophiles (MMARI 0.50, MACET 0.37, MMAZE 0.35) all score
higher than every bacterial mesophile (0.10 to 0.23). The model has picked up
something archaeal and is reading part of it as heat. *Saccharolobus
solfataricus* at 0.57 is the weakest thermophile, and it is an acidophile as
well as a thermophile, so its composition is under a second pressure.

So even the 0.90 is generous. A harder version of this benchmark would
balance archaea and bacteria exactly and hold out whole domains, and I would
expect composition to fall further. I have not built that.

---

## What is in the package

| Module | What it does |
|---|---|
| `cluster` | Greedy clustering by k-mer containment, CD-HIT in shape but pure Python. Accepts external MMseqs2 or CD-HIT clusters instead. |
| `splits` | Folds that keep a cluster whole, plus plain random folds for comparison. |
| `baselines` | The ladder: constant, length, composition, reduced dipeptide, dipeptide. |
| `metrics` | Per-fold scoring, size weighting, and a bootstrap that resamples clusters rather than sequences. |
| `audit` | Ties it together and returns a table. |
| `cli` | `plm-null audit` and `plm-null cluster`. |

```bash
plm-null cluster --fasta data/proteins.fasta --k 5
plm-null audit --fasta data/proteins.fasta --labels data/labels.csv \
                --embeddings my_embeddings.npy
```

### Two details that matter

**Containment, not Jaccard.** Similarity is the shared k-mer count over the
*smaller* set. A 100 residue domain sitting inside a 900 residue protein
scores 1.0, which is the leak worth catching. Jaccard would score it 0.11 and
let it through.

**The bootstrap resamples clusters.** Resampling sequences would treat 30
near-identical homologs as 30 independent observations and give an interval
several times too narrow. There is a test asserting the clustered interval is
wider than the naive one.

### What this is not

The k-mer containment threshold is **not** a sequence identity. A threshold
of 0.5 is not "50% identity" and the two should not be reported
interchangeably. If you need real identities, run MMseqs2 and hand the
clusters in:

```python
audit(sequences, labels, clusters=my_mmseqs_labels)
```

---

## Limitations

- The clustering is alignment-free, so it will miss remote homology that an
  alignment would catch. It is a floor on leakage detection, not a ceiling.
- One probing model, a regularised linear head on standardised features. A
  stronger head might change the ranking, though it would help the embedding
  and the baselines alike.
- The benchmark is one task. Composition being strong on thermostability says
  nothing about how it does on binding or localisation.
- 16 species is not many, and they are not a random sample of life.
- I have not run an actual protein language model through this. The package
  takes embeddings as a `.npy` array and I tested it with synthetic
  embeddings whose informativeness I controlled. Someone with a GPU and half
  an hour could fill in the column I cannot.

---

## Tests

```bash
pytest -q        # 73 tests
```

Most of them build a dataset where the answer is known by construction and
check the audit reports it: a label driven purely by composition, a label
assigned at the family level that should score at chance under a grouped
split, an embedding that genuinely carries the label, and one that does not.

## Install

```bash
git clone https://github.com/Faheem107/plm-null
cd plm-null
pip install -e ".[dev]"
```

Needs numpy, scipy, scikit-learn and pandas. Matplotlib only for the figure.

## Reference

Zeldovich KB, Berezovsky IN, Shakhnovich EI (2007). Protein and DNA sequence
determinants of thermophilic adaptation. *PLoS Computational Biology* 3(1):e5.

Sequence data from UniProtKB, CC BY 4.0.

## Licence

MIT.
