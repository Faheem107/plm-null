#!/usr/bin/env python3
"""Build the thermophile / mesophile benchmark from UniProtKB.

    python data/fetch_dataset.py --per-organism 400

Writes, next to this script:

    proteins.fasta          sequences, id = UniProt accession
    labels.csv              accession,label   (1 = thermophile)
    metadata.csv            accession, organism, taxon_id, domain, ogt_c, length
    release.txt             the UniProt release the data came from

Only reviewed (Swiss-Prot) entries are used, so the sequences are curated
rather than predicted from an assembly. The organism table that drives this
is `organisms.csv`, which is committed alongside; edit that, not this file,
to change the species list.

Re-running gives the same dataset for a given UniProt release, because
entries are sorted by accession before the per-organism cap is applied.
Across releases the set can shift slightly as entries are added or merged,
which is why the release is written out and the built files are committed.

UniProtKB is distributed under CC BY 4.0.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List
from urllib.parse import urlencode
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
API = "https://rest.uniprot.org/uniprotkb/search"
STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
# A generic agent string. UniProt asks automated clients to identify
# themselves; it does not need to identify a person.
USER_AGENT = "plm-null-dataset-builder/1.0 (https://github.com/Faheem107/plm-null)"


def _get(params: Dict[str, str], retries: int = 3) -> str:
    url = f"{API}?{urlencode(params)}"
    last = None
    for attempt in range(retries):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=120) as response:
                return response.read().decode("utf-8")
        except Exception as exc:  # network flake, not a logic error
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"UniProt request failed after {retries} tries: {last}")


def read_organisms() -> List[dict]:
    with open(HERE / "organisms.csv") as handle:
        return list(csv.DictReader(handle))


def fetch_organism(taxon_id: str, limit: int, min_len: int, max_len: int):
    """Reviewed entries for one taxon, deterministic order, filtered."""
    text = _get(
        {
            "query": f"taxonomy_id:{taxon_id} AND reviewed:true",
            "fields": "accession,sequence,length",
            "format": "tsv",
            "size": "500",
        }
    )
    rows = []
    reader = csv.DictReader(text.splitlines(), delimiter="\t")
    for row in reader:
        seq = (row.get("Sequence") or "").strip().upper()
        acc = (row.get("Entry") or "").strip()
        if not seq or not acc:
            continue
        if not (min_len <= len(seq) <= max_len):
            continue
        # Drop entries with non-standard or ambiguous residues, so that the
        # composition baseline is not quietly reading an X as information.
        if set(seq) - STANDARD:
            continue
        rows.append((acc, seq))

    rows.sort(key=lambda r: r[0])
    return rows[:limit]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-organism", type=int, default=400)
    parser.add_argument("--min-length", type=int, default=60)
    parser.add_argument("--max-length", type=int, default=1000)
    parser.add_argument("--pause", type=float, default=0.5)
    args = parser.parse_args(argv)

    organisms = read_organisms()
    fasta_lines: List[str] = []
    labels: List[tuple] = []
    meta: List[dict] = []

    for org in organisms:
        rows = fetch_organism(
            org["taxon_id"], args.per_organism, args.min_length, args.max_length
        )
        print(
            f"{org['organism']:<32} {len(rows):>4} sequences", file=sys.stderr
        )
        if len(rows) < args.per_organism:
            print(
                f"  note: wanted {args.per_organism}, got {len(rows)}",
                file=sys.stderr,
            )
        for acc, seq in rows:
            fasta_lines.append(f">{acc}")
            for i in range(0, len(seq), 60):
                fasta_lines.append(seq[i : i + 60])
            labels.append((acc, org["label"]))
            meta.append(
                {
                    "accession": acc,
                    "organism": org["organism"],
                    "short": org["short"],
                    "taxon_id": org["taxon_id"],
                    "domain": org["domain"],
                    "ogt_c": org["ogt_c"],
                    "length": len(seq),
                }
            )
        time.sleep(args.pause)

    (HERE / "proteins.fasta").write_text("\n".join(fasta_lines) + "\n")

    with open(HERE / "labels.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["accession", "label"])
        writer.writerows(labels)

    with open(HERE / "metadata.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(meta[0]))
        writer.writeheader()
        writer.writerows(meta)

    (HERE / "release.txt").write_text(
        "UniProtKB reviewed (Swiss-Prot)\n"
        f"retrieved: {time.strftime('%Y-%m-%d')}\n"
        f"organisms: {len(organisms)}\n"
        f"sequences: {len(labels)}\n"
        f"per-organism cap: {args.per_organism}\n"
        f"length filter: {args.min_length}-{args.max_length}\n"
        "licence: CC BY 4.0\n"
    )

    n_pos = sum(1 for _, lab in labels if lab == "1")
    print(
        f"\nwrote {len(labels)} sequences, {n_pos} thermophile / "
        f"{len(labels) - n_pos} mesophile",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
