import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from splitting import (
    DATE_PATTERN,
    MIN_GENOME_LENGTH,
    SEED,
    load_metadata,
    scan_fasta,
    write_filtered_fasta,
)

BASE_URL = "https://data.nextstrain.org/files/ncov/open/100k"
FILES = ("metadata.tsv.xz", "sequences.fasta.xz")
YEARS = range(2020, 2026)


def download(raw_dir):
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = raw_dir / name
        if not dest.exists():
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(f"{BASE_URL}/{name}", dest)
    return [raw_dir / name for name in FILES]


def pick_clades(df, n_clades, per_clade):
    """Largest clade per year (by its modal year), first `n_clades` years that can fill `per_clade`."""
    counts = df.groupby(["Nextstrain_clade", "year"]).size().unstack(fill_value=0)
    modal_year = counts.idxmax(axis=1)
    totals = counts.sum(axis=1)
    picked = []
    for year in YEARS:
        candidates = totals[(modal_year == year) & (totals >= per_clade)]
        if len(candidates):
            picked.append(candidates.idxmax())
        if len(picked) == n_clades:
            break
    return picked


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/open100k"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/sample"))
    parser.add_argument("--clades", type=int, default=5)
    parser.add_argument("--per-clade", type=int, default=20)
    args = parser.parse_args()

    metadata_path, fasta_path = download(args.raw_dir)

    df = load_metadata(metadata_path)
    df = df[df["date"].str.fullmatch(DATE_PATTERN, na=False)]
    df["year"] = df["date"].str[:4].astype(int)
    df = df[df["year"].isin(YEARS)]
    print(f"{len(df):,} QC-good dated rows")

    print("scanning fasta ...")
    stats = scan_fasta(fasta_path, df["strain"].tolist())
    df = df.merge(stats, on="strain", how="inner")
    df = df[df["seq_length"] >= MIN_GENOME_LENGTH]
    print(f"{len(df):,} full-length genomes")

    clades = pick_clades(df, args.clades, args.per_clade)
    if len(clades) < args.clades:
        raise RuntimeError(f"only {len(clades)} clades qualify: {clades}")

    rng = np.random.default_rng(SEED)
    parts = []
    for clade in clades:
        rows = df[df["Nextstrain_clade"] == clade]
        parts.append(rows.iloc[np.sort(rng.choice(len(rows), args.per_clade, replace=False))])
    sample = pd.concat(parts).rename(columns={"Nextstrain_clade": "clade"})[
        ["strain", "clade", "date", "seq_length", "n_ambiguous"]
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sample.to_csv(args.out_dir / "manifest.csv", index=False)
    n_written, n_missing = write_filtered_fasta(fasta_path, args.out_dir / "sequences.fasta.zst", sample["strain"])
    if n_written != len(sample) or n_missing:
        raise RuntimeError(f"fasta mismatch: wrote {n_written}, missing {n_missing}")
    print(sample.groupby("clade").agg(n=("strain", "size"), first=("date", "min"), last=("date", "max")))
