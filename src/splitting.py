import lzma
from collections import defaultdict
from io import TextIOWrapper
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import zstandard as zstd
from Bio import SeqIO
from sklearn.model_selection import train_test_split

from config import SEED
from data import K, kmer_windows

MIN_YEAR = 2020
MAX_YEAR = 2026
MIN_GENOME_LENGTH = 25_000
VAL_FRAC = 0.15
TEST_FRAC = 0.15
TRAIN_CAP = 5_000
VAL_TEST_CAP = 1_000
MERGE_THRESHOLD_FRAC = 0.05
# Stratified 15/15 split needs >= 2 members per clade for the train/hold cut and
# >= 2 inside the hold-out for the val/test cut; sklearn's rounding makes 4 the
# smallest size that satisfies both (3 leaves only 1 row in the hold-out).
MIN_SPLITTABLE = 4
BALANCE_COLUMN = "region"

# Near-duplicate dedup. Whole-genome k-mer count vectors are compared by
# cosine; for a SARS-CoV-2 genome at k=6 the squared norm is ~3e5, so one SNP
# shifts cosine by ~2e-5. 0.9999 therefore marks genomes within ~5
# substitutions (amplicon/sequencing duplicates and trivial variants) while
# real lineage diversity stays above the threshold.
NEAR_DUP_COSINE = 0.9999
CLUSTER_BATCH = 8192
REPS_CHUNK = 32768
CPU_CLUSTER_LIMIT = 100_000
SKETCH_DTYPE = np.uint16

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


def scan_fasta(path, strains, sketch_path):
    """First FASTA pass: per-strain (seq_length, n_ambiguous) stats + sketches.

    n_ambiguous counts bases outside ACGTU (N included); the encoder later
    derives exact valid k-mer counts from it. Only the first occurrence of
    each strain is used. An exact uint16 k-mer count vector per strain is
    written to a .npy memmap, row-aligned with the `strains` argument and
    exposed as the integer `sketch_row` column (the near-duplicate dedup
    reads it instead of re-parsing the FASTA).
    """
    idx = {s: i for i, s in enumerate(strains)}
    seq_length = np.full(len(idx), -1, dtype=np.int64)
    n_ambiguous = np.full(len(idx), -1, dtype=np.int64)
    seen = np.zeros(len(idx), dtype=bool)
    sketches = np.lib.format.open_memmap(
        sketch_path, mode="w+", dtype=SKETCH_DTYPE, shape=(len(idx), 4**K)
    )

    with open_fasta_text(path) as src:
        for record in SeqIO.parse(src, "fasta"):
            i = idx.get(record.id)
            if i is None or seen[i]:
                continue
            seen[i] = True
            seq_text = str(record.seq).upper()
            body = seq_text.encode("ascii", "replace")
            seq_length[i] = len(body)
            n_ambiguous[i] = len(body.translate(None, delete=DEL_CHARS))
            codes, _ = kmer_windows(seq_text, K)
            sketches[i] = np.bincount(codes, minlength=4**K)

    return pd.DataFrame(
        {
            "strain": np.asarray(strains, dtype=object)[seen],
            "seq_length": seq_length[seen],
            "n_ambiguous": n_ambiguous[seen],
            "sketch_row": np.flatnonzero(seen),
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
    # ceil-share donation can overshoot by up to #regions - 1 rows (e.g.
    # 334 x 3 regions vs a cap of 1000); trim the tail of the last regions.
    return np.sort(np.asarray(picked[:cap], dtype=np.int64))


def cap_per_clade(part, cap, rng):
    clade_vals = part["Nextstrain_clade"].to_numpy()
    region_vals = part[BALANCE_COLUMN].to_numpy()
    keep = []
    for clade in pd.unique(clade_vals):
        positions = np.flatnonzero(clade_vals == clade)
        if len(positions) > cap:
            positions = balanced_subsample(positions, region_vals, cap, rng)
        keep.append(positions)
    return part.iloc[np.sort(np.concatenate(keep))] if keep else part


def cluster_sketches(rows, sketch_path, threshold=NEAR_DUP_COSINE):
    """Greedy star-clustering of k-mer count sketches into near-duplicate groups.

    Sketches are L2-normalised count vectors; a genome joins the cluster of
    the most similar representative seen so far (cosine >= threshold) or
    becomes a new representative. Rows are visited in manifest order, so
    clusters are deterministic. 
    
    Returns (cluster, n_rep) where cluster[i] is the cluster id of rows[i]
    """
    sketches = np.load(sketch_path, mmap_mode="r")
    n = len(rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and n > CPU_CLUSTER_LIMIT:
        raise SystemExit(
            f"near-duplicate clustering of {n:,} sketches needs a GPU "
            f"(more than {CPU_CLUSTER_LIMIT:,} rows is impractical on CPU)"
        )
    reps_parts: list = []  # fp16 rep chunks on CPU, appended per batch
    rep_bases: list = []  # global rep id of the first row of each part
    cluster = np.empty(n, dtype=np.int64)
    n_rep = 0

    # One batch at a time: compare the batch to every rep found so far,
    # assign matches to that rep's cluster, promote unmatched rows to reps.
    for start in range(0, n, CLUSTER_BATCH):
        # Batch of query sketches, normalised to unit length for cosine similarity.
        X = np.asarray(sketches[rows[start : start + CLUSTER_BATCH]], dtype=np.float32)
        # L2-normalise to unit length for cosine similarity
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        # Batch to GPU
        q = torch.from_numpy(X).to(device)
        if n_rep:
            # Which exmplar is its best match? arg[i] = global rep id of the best match for q[i].
            arg = torch.zeros(len(q), dtype=torch.long, device=device)
            # Per-genome best cosine similarity to any rep so far; if below threshold it is a new rep.
            best = torch.full((len(q),), -1.0, device=device)

            for pi, base in enumerate(rep_bases): # loop over the rep parts, each of which is a chunk of the reps found so far
                part = reps_parts[pi]
                for c0 in range(0, part.shape[0], REPS_CHUNK): # slice into GPU-sized chunks to avoid OOM
                    chunk = part[c0 : c0 + REPS_CHUNK].to(device).float() # CPU half -> GPU float32
                    chunk /= chunk.norm(dim=1, keepdim=True).clamp_min(1e-12) # Renormalize
                    sims = q @ chunk.T  # unit rows: dot = cosine
                    b, a = sims.max(dim=1) # best cosine per genome and best chunk row
                    better = b > best
                    best = torch.where(better, b, best)
                    arg = torch.where(better, a + base + c0, arg)  # global rep id
            is_new = best < threshold
        else:
            best = None
            is_new = torch.ones(len(q), dtype=torch.bool, device=device)

        # Rows inside the same batch never see each other's global reps, so
        # near-duplicates within a batch are grouped among themselves in visit
        # order (pointer jumping resolves short duplicate chains to a root).
        new_local = torch.nonzero(is_new, as_tuple=False).flatten()
        roots = new_local

        # If there are multiple new rows, find the best match among themselves and
        # point each row to its best earlier sibling (or itself if none). Then
        # chase the pointers until fixed point to collapse short chains to a root.
        if len(new_local) > 1:
            S = q[new_local] @ q[new_local].T
            best_intra, arg_intra = torch.tril(S, diagonal=-1).max(dim=1)
            matched = best_intra >= threshold
            # Point each row to its best match among the rows that came before it.
            ptr = torch.where(matched, arg_intra, torch.arange(len(new_local), device=device))
            # every row points at its best earlier sibling; chase the pointers
            # until fixed point so i->j->k collapses onto the root k
            for _ in range(64):
                jumped = ptr[ptr]
                if bool((jumped == ptr).all()):
                    break
                ptr = jumped
            roots = new_local[torch.unique(ptr)]

        # Assign cluster ids: new roots get new ids, other rows point to their root's id, and old reps keep their existing ids.
        ids = torch.empty(len(q), dtype=torch.long, device=device)
        ids[new_local] = n_rep + ptr if len(new_local) > 1 else n_rep
        if best is not None:
            ids[~is_new] = arg[~is_new]
        cluster[start : start + len(q)] = ids.cpu().numpy()
        # only group roots are promoted; members reuse the root's id
        if len(roots):
            reps_parts.append(q[roots].half().cpu())
            rep_bases.append(n_rep)
            n_rep += len(roots)
    # intra-batch roots leave gaps in the id space; relabel densely
    _, cluster = np.unique(cluster, return_inverse=True)
    return cluster, n_rep


def split_stages(metadata, fasta, out_dir, max_per_clade=None, max_val_test=None):
    """Write {phase}_{split}.csv.zst manifests and a filtered FASTA; return [(phase, split), ...] in order.

    Near-duplicate genomes (k-mer cosine >= NEAR_DUP_COSINE, i.e. within a few
    substitutions) are removed per phase before splitting: one representative
    per greedy cluster survives, and the representatives are pairwise below
    the threshold by construction, so no val/test genome can have a
    near-identical twin anywhere in the split. 
    
    The survivors then go through the ordinary stratified 70/15/15 split with 
    caps and the tiny-holdout guard; under the per-clade caps the removed redundancy 
    was never used.

    max_per_clade additionally caps every split per clade (small runs only).
    max_val_test additionally caps every val/test split per clade (small runs only).
    """
    train_cap = TRAIN_CAP if max_per_clade is None else min(TRAIN_CAP, max_per_clade)
    val_test_cap = VAL_TEST_CAP if max_val_test is None else min(VAL_TEST_CAP, max_val_test)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fasta_out = out_dir / "sequences.fasta.zst"
    sketch_path = out_dir / "dedup_sketches.npy"

    print("loading metadata ...")
    df = load_metadata(metadata)
    print(f"  {len(df):,} rows after QC + dedup")

    print("scanning fasta (stats + k-mer sketches) ...")
    stats = scan_fasta(fasta, df["strain"].tolist(), sketch_path)
    df = df.merge(stats, on="strain", how="inner")
    df = df[df["seq_length"] >= MIN_GENOME_LENGTH]
    df["sketch_row"] = df["sketch_row"].astype(np.int64)
    print(f"  {len(df):,} rows matched to full-length genomes (>= {MIN_GENOME_LENGTH:,} bp)")

    df = df[df["date"].str.fullmatch(DATE_PATTERN, na=False)]
    df["phase"] = df["date"].str[:4]
    df = df[df["phase"].astype(int).between(MIN_YEAR, MAX_YEAR)]
    df[BALANCE_COLUMN] = df[BALANCE_COLUMN].fillna("")

    counts = df["phase"].value_counts()
    core = [s for y in map(str, range(MIN_YEAR, MAX_YEAR)) if (s := counts.get(y, 0)) > 0]
    mean_core = float(np.mean(core)) if core else 0.0
    if mean_core and counts.get(str(MAX_YEAR), 0) < MERGE_THRESHOLD_FRAC * mean_core:
        df.loc[df["phase"] == str(MAX_YEAR), "phase"] = str(MAX_YEAR - 1)
        print(
            f"  merged partial {MAX_YEAR} window into {MAX_YEAR - 1} "
            f"({counts.get(str(MAX_YEAR), 0):,} < {MERGE_THRESHOLD_FRAC:.0%} of mean stage size {mean_core:,.0f})"
        )
    phase_order = sorted(df["phase"].unique(), key=int)

    # Clades too small for a 3-way split are dropped before clustering.
    size = df.groupby(["phase", "Nextstrain_clade"], observed=True)["strain"].transform("size")
    n_tiny = df[size < MIN_SPLITTABLE].groupby(["phase", "Nextstrain_clade"], observed=True).ngroups
    df = df[size >= MIN_SPLITTABLE]
    print(f"  dropped {n_tiny:,} phase-clades with < {MIN_SPLITTABLE} sequences (cannot be split 3-way)")

    df = df.reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    summary_rows = []
    manifest_strains = set()
    keys = []
    n_undersized = 0
    for phase in phase_order:
        sub = df.loc[df["phase"] == phase].reset_index(drop=True)

        cluster, n_clusters = cluster_sketches(sub["sketch_row"].to_numpy(), sketch_path)
        keep_idx = np.unique(cluster, return_index=True)[1]  # first row of each cluster
        n_removed = len(sub) - len(keep_idx)
        print(
            f"  {phase}: {len(sub):,} genomes -> {n_clusters:,} distinct "
            f"({n_removed:,} near-duplicates removed)"
        )
        sub = sub.iloc[keep_idx].reset_index(drop=True)

        # Ordinary stratified 15/15 split; if any clade has < 2 hold-out rows,
        # drop it and retry.
        while True:
            labels = sub["Nextstrain_clade"].to_numpy()
            train_pos, hold_pos = train_test_split(
                np.arange(len(sub)),
                test_size=VAL_FRAC + TEST_FRAC,
                stratify=labels,
                random_state=SEED,
            )
            hold_counts = pd.Series(labels[hold_pos]).value_counts()
            small = hold_counts[hold_counts < 2].index
            if len(small) == 0:
                break
            n_undersized += len(small)
            sub = sub[~sub["Nextstrain_clade"].isin(small)].reset_index(drop=True)
        val_pos, test_pos = train_test_split(
            hold_pos,
            test_size=TEST_FRAC / (VAL_FRAC + TEST_FRAC),
            stratify=labels[hold_pos],
            random_state=SEED,
        )

        parts = {
            "train": cap_per_clade(sub.iloc[np.sort(train_pos)], train_cap, rng),
            "val": cap_per_clade(sub.iloc[np.sort(val_pos)], val_test_cap, rng),
            "test": cap_per_clade(sub.iloc[np.sort(test_pos)], val_test_cap, rng),
        }

        for split, part in parts.items():
            part = part.assign(split=split, phase=phase)[OUTPUT_COLUMNS]
            part.to_csv(out_dir / f"{phase}_{split}.csv.zst", index=False, compression="zstd")
            manifest_strains.update(part["strain"])
            keys.append((phase, split))
            summary_rows.append(
                {"phase": phase, "split": split, "sequences": len(part), "clades": part["Nextstrain_clade"].nunique()}
            )

    if n_undersized:
        print(f"  dropped {n_undersized:,} phase-clades with < 2 hold-out rows during splitting")

    # The sketch cache (~8 KB/genome) is regenerable deterministically.
    sketch_path.unlink(missing_ok=True)

    print(f"writing filtered fasta to {fasta_out} ...")
    n_written, n_missing = write_filtered_fasta(fasta, fasta_out, manifest_strains)
    if n_written != len(manifest_strains) or n_missing:
        raise RuntimeError(f"fasta write mismatch: wrote {n_written:,}, manifest has {len(manifest_strains):,}")

    print(pd.DataFrame(summary_rows).to_string(index=False))
    return keys

