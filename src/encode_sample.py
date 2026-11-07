import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO

from encoding import CHANNELS, K, fcgr, pfcgr
from splitting import open_fasta_text


def load_sequences(fasta_path, strains):
    wanted = set(strains)
    seqs = {}
    with open_fasta_text(fasta_path) as fh:
        for record in SeqIO.parse(fh, "fasta"):
            if record.id in wanted and record.id not in seqs:
                seqs[record.id] = str(record.seq).upper()
    return [seqs[s] for s in strains]


def load_encodings(sample_dir):
    """Manifest labels plus memory-mapped fcgr/pfcgr arrays, row i = manifest row i."""
    manifest = pd.read_csv(sample_dir / "manifest.csv")
    return {
        "strain": manifest["strain"].to_numpy(dtype=str),
        "clade": manifest["clade"].to_numpy(dtype=str),
        "fcgr": np.load(sample_dir / "fcgr.npy", mmap_mode="r"),
        "pfcgr": np.load(sample_dir / "pfcgr.npy", mmap_mode="r"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-dir", type=Path, default=Path("data/sample"))
    parser.add_argument("--estimator", choices=["population", "sample"], default="population")
    args = parser.parse_args()

    manifest = pd.read_csv(args.sample_dir / "manifest.csv")
    seqs = load_sequences(args.sample_dir / "sequences.fasta.zst", manifest["strain"].tolist())
    side = 2**K

    fcgr_out = np.lib.format.open_memmap(
        args.sample_dir / "fcgr.npy", mode="w+", dtype=np.float32, shape=(len(seqs), 1, side, side)
    )
    pfcgr_out = np.lib.format.open_memmap(
        args.sample_dir / "pfcgr.npy", mode="w+", dtype=np.float32, shape=(len(seqs), len(CHANNELS), side, side)
    )
    for i, seq in enumerate(seqs):
        fcgr_out[i, 0] = fcgr(seq, K)
        pfcgr_out[i] = pfcgr(seq, K, args.estimator)
    fcgr_out.flush()
    pfcgr_out.flush()
    print(f"wrote {args.sample_dir}/fcgr.npy {fcgr_out.shape} and pfcgr.npy {pfcgr_out.shape} ({args.estimator})")
