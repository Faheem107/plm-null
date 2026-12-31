# The dataset

6400 proteins, half from organisms that grow hot and half from organisms that
grow at ordinary temperatures. The task is to predict which, from sequence
alone.

## Files

| File | What it is |
|---|---|
| `organisms.csv` | The 16 species, their taxon ids, optimal growth temperatures and labels. This is the input to the builder, and the only file that was curated by hand. |
| `proteins.fasta` | 6400 sequences, named by UniProt accession. |
| `labels.csv` | `accession,label`, 1 for thermophile. |
| `metadata.csv` | Organism, taxon id, domain, growth temperature and length for each accession. |
| `release.txt` | When the data was pulled and with what settings. |
| `fetch_dataset.py` | Rebuilds all of the above from UniProt. |

## How it was put together

Reviewed (Swiss-Prot) entries only, so the sequences are curated rather than
predicted from a genome assembly. Within each organism, entries are sorted by
accession and the first 400 that pass the filters are kept, so rebuilding
gives the same set for a given UniProt release.

Filters: length between 60 and 1000, and no non-standard residues. The second
one matters more than it looks. If an `X` is left in, the composition
baseline can pick up on which organisms have more poorly resolved entries,
which has nothing to do with temperature.

## Two choices worth explaining

**Archaea on both sides.** Five of the eight thermophiles are archaea, and
three of the eight mesophiles are too. Without archaeal mesophiles the task
collapses into telling archaea from bacteria, which is an easier and
different question. It is not perfectly balanced, and that is a real
limitation.

**Equal numbers per organism.** Escherichia coli has 23,293 reviewed entries
and Methanosarcina mazei has 509. Taking everything would make the mesophile
class mostly E. coli, and a model that learned to recognise E. coli would
score well without learning anything about temperature.

## Optimal growth temperatures

The values in `organisms.csv` are the commonly quoted optimum for each type
strain. They are approximate, and different sources disagree by a few degrees.
That is tolerable here because they are only used to sort organisms into two
groups with a wide gap between them: everything labelled thermophile grows at
68 C or above, everything labelled mesophile at 38 C or below. Nothing sits
near a boundary, so a few degrees of error changes no label.

If you want a graded target rather than a binary one, `metadata.csv` carries
the temperature per protein and the package will treat it as regression.

## Licence

UniProtKB is distributed under CC BY 4.0, and so are the derived files here.
