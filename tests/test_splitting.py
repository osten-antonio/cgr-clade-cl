import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import splitting
from splitting import METADATA_COLUMNS, split_stages

GENOME_LEN = 25_020  # >= MIN_GENOME_LENGTH, every window valid


def _compose(rng, freq):
    return "".join(rng.choice(list("ACGT"), size=GENOME_LEN, p=freq))


# composition centres differ per clade, slots are spaced by 0.02, T is the
# remainder so every slot stays a valid positive frequency
SLOTS = [0.30 + 0.02 * i for i in range(14)]
FREQS = {
    "cladeA": {a: [a, 0.09, 0.09, 0.82 - a] for a in SLOTS},
    "cladeB": {a: [0.12, a, 0.12, 0.76 - a] for a in SLOTS},
}


def _mutate(seq, position):
    swap = {"A": "T", "T": "A", "C": "G", "G": "C"}
    i = position % len(seq)
    return seq[:i] + swap[seq[i]] + seq[i + 1 :]


def build_pool(rng):
    """Two clades x (10 distinct singletons + 1 exact-duplicate pair + 1 one-SNP pair).

    Each genome gets its own composition slot, so unrelated genomes sit far
    below NEAR_DUP_COSINE while duplicates and single-SNP pairs sit above it.
    """
    rows = []
    records = {}
    n_sig = 0
    for clade in ("cladeA", "cladeB"):
        for i, a in enumerate(SLOTS):
            seq = _compose(rng, FREQS[clade][a])
            pair = []
            if i == 10:  # exact duplicate pair
                pair = [(f"{clade}_dup1", seq), (f"{clade}_dup2", seq)]
            elif i == 11:  # single-SNP pair
                pair = [(f"{clade}_snp1", seq), (f"{clade}_snp2", _mutate(seq, 1_000))]
            else:
                pair = [(f"{clade}_single{i}", seq)]
            for name, s in pair:
                records[name] = s
                rows.append(
                    {
                        "strain": name,
                        "date": "2021-03-15",
                        "region": ["Africa", "Asia", "Europe"][len(rows) % 3],
                        "Nextstrain_clade": clade,
                        "QC_overall_status": "good",
                        "deletions": "-",
                        "insertions": "-",
                        "substitutions": f"S{n_sig}A",
                        "aaSubstitutions": f"S{n_sig}A",
                    }
                )
                n_sig += 1
    return pd.DataFrame(rows, columns=METADATA_COLUMNS), records


def write_inputs(tmp_path, meta, records):
    meta_path = tmp_path / "metadata.tsv"
    meta.to_csv(meta_path, sep="\t", index=False)
    fasta_path = tmp_path / "sequences.fasta"
    with fasta_path.open("w") as dst:
        for name, seq in records.items():
            dst.write(f">{name}\n{seq}\n")
    return meta_path, fasta_path


def read_split(out_dir, phase, split):
    return pd.read_csv(out_dir / f"{phase}_{split}.csv.zst")


def test_cluster_sketches(tmp_path):
    sketches = np.zeros((4, 64), dtype=np.uint16)
    sketches[0, :8] = 10
    sketches[1, :8] = 10  # exact duplicate of row 0
    sketches[2, 32:] = 10  # disjoint support
    sketches[3, 32:] = 10  # exact duplicate of row 2
    path = tmp_path / "sketches.npy"
    np.save(path, sketches)

    cluster, n_clusters = splitting.cluster_sketches(np.arange(4), path)
    assert n_clusters == 2
    assert cluster[0] == cluster[1]
    assert cluster[2] == cluster[3]
    assert cluster[0] != cluster[2]


def test_split_stages_near_duplicate_clusters(tmp_path):
    rng = np.random.default_rng(7)
    meta, records = build_pool(rng)
    meta_path, fasta_path = write_inputs(tmp_path, meta, records)

    keys = split_stages(meta_path, fasta_path, tmp_path / "stages")

    assert keys == [("2021", s) for s in ("train", "val", "test")]
    parts = {s: read_split(tmp_path / "stages", "2021", s) for s in ("train", "val", "test")}

    # every clade survives the tiny-holdout guard in all three splits
    for clade in ("cladeA", "cladeB"):
        for part in parts.values():
            assert clade in part["Nextstrain_clade"].values

    # near-duplicates are removed, keeping one representative per group
    split_of = {row.strain: row.split for part in parts.values() for row in part.itertuples()}
    assert len(split_of) == len(meta) - 4  # dup2 and snp2 of both clades removed
    for clade in ("cladeA", "cladeB"):
        assert f"{clade}_dup1" in split_of and f"{clade}_dup2" not in split_of
        assert f"{clade}_snp1" in split_of and f"{clade}_snp2" not in split_of
        assert len({row.strain for part in parts.values() for row in part.itertuples()}) == len(split_of)

    # hold-out proportions stay close to 15/15 per clade
    for clade in ("cladeA", "cladeB"):
        counts = {
            s: (parts[s]["Nextstrain_clade"] == clade).sum() for s in ("train", "val", "test")
        }
        total = sum(counts.values())
        assert counts["val"] / total == pytest.approx(0.15, abs=0.12)
        assert counts["test"] / total == pytest.approx(0.15, abs=0.12)
