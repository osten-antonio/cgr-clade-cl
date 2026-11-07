import argparse
import lzma
from collections import defaultdict
from io import TextIOWrapper
from pathlib import Path

import numpy as np
import pandas as pd
import zstandard as zstd
from Bio import SeqIO
from sklearn.model_selection import train_test_split

SEED = 5
MIN_YEAR = 2020
MAX_YEAR = 2026
MIN_GENOME_LENGTH = 25_000
VAL_FRAC = 0.15
TEST_FRAC = 0.15
TRAIN_CAP = 5_000
MERGE_THRESHOLD_FRAC = 0.05
MIN_PER_CLADE = 6  # ADASYN n_neighbors (5) + 1
BALANCE_COLUMN = "region"

SIG_COLUMNS = ["deletions", "insertions", "substitutions", "aaSubstitutions"]
METADATA_COLUMNS = [
    "strain",
    "date",
    BALANCE_COLUMN,
    "Nextstrain_clade",
    "QC_overall_status",
    *SIG_COLUMNS,
]
OUTPUT_COLUMNS = [
    "phase",
    "split",
    "strain",
    "Nextstrain_clade",
    "date",
    BALANCE_COLUMN,
    "seq_length",
    "n_ambiguous",
]

# Sequences are uppercased before counting, so ACGTU covers the full valid
# alphabet; anything that survives the translate is ambiguous (N, IUPAC
# codes, gaps, junk). N counts as ambiguous because k-mer windows break on it.
DEL_CHARS = b"ACGTU"
DATE_PATTERN = r"\d{4}(?:-\d{2}(?:-\d{2})?)?"


def load_metadata(path):
    """Load metadata, keep QC-good rows, drop duplicate strains/genomes."""
    df = pd.read_csv(
        path,
        sep="\t",
        dtype=str,
        compression="infer",
        usecols=METADATA_COLUMNS,
    )
    # 'good' QC already covers missing_data, mixed sites, frameshifts,
    # stop-codon checks (Nextclade).
    df = df[df["QC_overall_status"] == "good"]
    df = df.drop_duplicates(subset=SIG_COLUMNS, keep="first")
    return df.drop_duplicates(subset=["strain"], keep="first").drop(columns=SIG_COLUMNS)


def open_fasta_text(path):
    """Open a FASTA as a text stream for SeqIO, transparently un-zst'ing."""
    if Path(path).suffix == ".xz":
        return lzma.open(path, "rt", encoding="utf-8", errors="ignore")
    if Path(path).suffix == ".zst":
        reader = zstd.ZstdDecompressor().stream_reader(Path(path).open("rb"))
        return TextIOWrapper(reader, encoding="utf-8", errors="ignore")
    return Path(path).open("r", encoding="utf-8", errors="ignore")


def scan_fasta(path, strains):
    """First FASTA pass: per-strain (seq_length, n_ambiguous) stats.

    n_ambiguous counts bases outside ACGTU (N included); the encoder later
    derives exact valid k-mer counts from it. Only the first occurrence of
    each strain is used.
    """
    idx = {s: i for i, s in enumerate(strains)}
    seq_length = np.full(len(idx), -1, dtype=np.int64)
    n_ambiguous = np.full(len(idx), -1, dtype=np.int64)
    seen = np.zeros(len(idx), dtype=bool)

    with open_fasta_text(path) as src:
        for record in SeqIO.parse(src, "fasta"):
            i = idx.get(record.id)
            if i is None or seen[i]:
                continue
            seen[i] = True
            body = str(record.seq).upper().encode("ascii", "replace")
            seq_length[i] = len(body)
            n_ambiguous[i] = len(body.translate(None, delete=DEL_CHARS))

    return pd.DataFrame(
        {
            "strain": np.asarray(strains, dtype=object)[seen],
            "seq_length": seq_length[seen],
            "n_ambiguous": n_ambiguous[seen],
        }
    )


def write_filtered_fasta(in_path, out_path, strains):
    """Second FASTA pass: copy manifest strains only, uppercased, into .zst.

    Returns (n_written, n_missing). n_missing > 0 means some manifest strains
    were not in the source FASTA at all (they were already invisible to the
    inner join in the stats pass, so this should be empty).
    """
    wanted = set(strains)
    found = set()
    missing = set(wanted)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def records():
        with open_fasta_text(in_path) as src:
            for record in SeqIO.parse(src, "fasta"):
                if record.id not in wanted or record.id in found:
                    continue
                found.add(record.id)
                missing.discard(record.id)
                record.seq = record.seq.upper()
                yield record

    arg = (out_path).open("wb")
    try:
        with zstd.ZstdCompressor().stream_writer(arg) as compressed:
            dst = TextIOWrapper(compressed, encoding="utf-8")
            n_written = SeqIO.write(records(), dst, "fasta")
            dst.close()
    finally:
        arg.close()
    return n_written, len(missing)


def balanced_subsample(positions, strata, cap, rng):
    """Pick `cap` of `positions`, spread evenly over `strata` (regions).

    augur-filter style subsample: each region first donates a share of the
    budget, leftovers are filled randomly from regions with surplus, so the
    capped clade stays region-representative.
    """
    by_stratum = defaultdict(list)
    for p in positions:
        by_stratum[strata[p]].append(p)
    for bucket in by_stratum.values():
        rng.shuffle(bucket)
    buckets = list(by_stratum.values())

    share = max(1, -(-cap // len(buckets)))  # ceil(cap / #regions)
    picked = [p for bucket in buckets for p in bucket[:share]]
    if len(picked) < cap:
        surplus = [p for bucket in buckets for p in bucket[share:]]
        if surplus:
            rng.shuffle(surplus)
            picked.extend(surplus[: cap - len(picked)])
    return np.sort(np.asarray(picked, dtype=np.int64))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata.tsv.zst"))
    parser.add_argument("--fasta", type=Path, default=Path("data/sequences.fasta.zst"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/stages"))
    parser.add_argument("--fasta-out",type=Path, default=Path("data/stages/sequences.fasta.zst"))
    args = parser.parse_args()
    fasta_out = args.fasta_out or args.out_dir / "sequences.fasta.zst"

    # preprocess
    print("loading metadata ...")
    df = load_metadata(args.metadata)
    print(f"  {len(df):,} rows after QC + dedup")

    print("scanning fasta")
    stats = scan_fasta(args.fasta, df["strain"].tolist())
    df = df.merge(stats, on="strain", how="inner")  # need a matched sequence
    df = df[df["seq_length"] >= MIN_GENOME_LENGTH]
    print(f"  {len(df):,} rows matched to full-length genomes (>= {MIN_GENOME_LENGTH:,} bp)")

    # drop undateable rows and assign a phase (year) to each row
    df = df[df["date"].str.fullmatch(DATE_PATTERN, na=False)]
    df["phase"] = df["date"].str[:4]
    df = df[df["phase"].astype(int).between(MIN_YEAR, MAX_YEAR)]
    df[BALANCE_COLUMN] = df[BALANCE_COLUMN].fillna("")

    # bucket into yearly phases
    counts = df["phase"].value_counts()
    core = [s for y in map(str, range(MIN_YEAR, MAX_YEAR)) if (s := counts.get(y, 0)) > 0]
    mean_core = float(np.mean(core)) if core else 0.0
    if mean_core and counts.get(str(MAX_YEAR), 0) < MERGE_THRESHOLD_FRAC * mean_core:
        df.loc[df["phase"] == str(MAX_YEAR), "phase"] = str(MAX_YEAR - 1)
        print(
            f"  merged partial {MAX_YEAR} window into {MAX_YEAR - 1} "
            f"({counts[str(MAX_YEAR)]:,} < {MERGE_THRESHOLD_FRAC:.0%} of mean stage size {mean_core:,.0f})"
        )
    phase_order = sorted(df["phase"].unique(), key=lambda p: int(str(p)[:4]))

    # Stage-clades that can never meet the ADASYN minimum are dropped first.
    size = df.groupby(["phase", "Nextstrain_clade"], observed=True)["strain"].transform("size")
    n_small_pairs = df[size < MIN_PER_CLADE].groupby(["phase", "Nextstrain_clade"], observed=True).ngroups
    df = df[size >= MIN_PER_CLADE]
    print(f"  dropped {n_small_pairs:,} stage-clades below {MIN_PER_CLADE} real sequences")

    # split 7.5:1.5:1.5, downsample only train
    df = df.reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    summary_rows = []
    manifest_strains = set()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for phase in phase_order:
        sub = df.loc[df["phase"] == phase].reset_index(drop=True)
        labels = sub["Nextstrain_clade"].to_numpy()
        train_pos, hold_pos = train_test_split(
            np.arange(len(sub)),
            test_size=VAL_FRAC + TEST_FRAC,
            stratify=labels,
            random_state=SEED,
        )
        val_pos, test_pos = train_test_split(
            hold_pos,
            test_size=TEST_FRAC / (VAL_FRAC + TEST_FRAC),
            stratify=labels[hold_pos],
            random_state=SEED,
        )

        # Stratification may still leave a train clade below the ADASYN
        # minimum (e.g. 7 rows -> 5/1/1); drop such stage-clades
        train = sub.iloc[train_pos]
        vc = train["Nextstrain_clade"].value_counts()
        small_clades = vc[vc < MIN_PER_CLADE].index
        if len(small_clades):
            train = train[~train["Nextstrain_clade"].isin(small_clades)]
            val_pos = val_pos[~np.isin(labels[val_pos], small_clades)]
            test_pos = test_pos[~np.isin(labels[test_pos], small_clades)]
            n_small_pairs += len(small_clades)
        train = train.reset_index(drop=True)

        # Train-only 5,000/clade cap, balanced across regions.
        clade_vals = train["Nextstrain_clade"].to_numpy()
        region_vals = train[BALANCE_COLUMN].to_numpy()
        keep = []
        for clade in pd.unique(clade_vals):
            positions = np.flatnonzero(clade_vals == clade)
            if len(positions) > TRAIN_CAP:
                positions = balanced_subsample(positions, region_vals, TRAIN_CAP, rng)
            keep.append(positions)
        train = train.iloc[np.sort(np.concatenate(keep))]

        # One manifest per phase x split; every strain must land in the
        # filtered FASTA, so accumulate them for the write pass.
        for split, part in (
            ("train", train),
            ("val", sub.iloc[val_pos]),
            ("test", sub.iloc[test_pos]),
        ):
            part = part.assign(split=split, phase=phase)[OUTPUT_COLUMNS]
            part.to_csv(out_dir / f"{phase}_{split}.csv.zst", index=False, compression="zstd")
            manifest_strains.update(part["strain"])
            summary_rows.append(
                {
                    "phase": phase,
                    "split": split,
                    "sequences": len(part),
                    "clades": part["Nextstrain_clade"].nunique(),
                }
            )
        print(f"  phase {phase}: {len(train):,} train / {len(val_pos):,} val / {len(test_pos):,} test")

    # filtered FASTA of exactly the manifest strains
    print(f"writing filtered fasta to {fasta_out} ...")
    n_written, n_missing = write_filtered_fasta(args.fasta, fasta_out, manifest_strains)
    print(f"  wrote {n_written:,} sequences; {n_missing:,} manifest strains not in source fasta")
    if n_written != len(manifest_strains):
        raise RuntimeError(
            f"fasta write mismatch: wrote {n_written:,}, manifest has {len(manifest_strains):,}"
        )

    print("\nsplit summary")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nmanifests written to {out_dir}")
