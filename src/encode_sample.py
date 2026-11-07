import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO

from encoding import K, fcgr, pfcgr
from splitting import open_fasta_text


def load_sequences(fasta_path, strains):
    wanted = set(strains)
    seqs = {}
    with open_fasta_text(fasta_path) as fh:
        for record in SeqIO.parse(fh, "fasta"):
            if record.id in wanted and record.id not in seqs:
                seqs[record.id] = str(record.seq).upper()
    return [seqs[s] for s in strains]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-dir", type=Path, default=Path("data/sample"))
    parser.add_argument("--estimator", choices=["population", "sample"], default="population")
    args = parser.parse_args()

    manifest = pd.read_csv(args.sample_dir / "manifest.csv")
    seqs = load_sequences(args.sample_dir / "sequences.fasta.zst", manifest["strain"].tolist())

    fcgr_imgs = np.stack([fcgr(s, K) for s in seqs])[:, None]
    pfcgr_imgs = np.stack([pfcgr(s, K, args.estimator) for s in seqs])

    out = args.sample_dir / "encodings.npz"
    np.savez_compressed(
        out,
        strain=manifest["strain"].to_numpy(dtype=str),
        clade=manifest["clade"].to_numpy(dtype=str),
        fcgr=fcgr_imgs,
        pfcgr=pfcgr_imgs,
        estimator=args.estimator,
    )
    print(f"wrote {out}: fcgr {fcgr_imgs.shape}, pfcgr {pfcgr_imgs.shape}")
