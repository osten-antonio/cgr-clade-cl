import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COUNT, MEAN, STD = 0, 1, 2
CHUNK = 1024


def relative(images, seq_length):
    """Counts -> share of valid k-mers; mean/std channels (PFCGR only) -> fraction of genome length."""
    out = np.asarray(images, dtype=np.float64).copy()
    valid = out[:, COUNT].sum(axis=(1, 2))
    out[:, COUNT] /= np.maximum(valid, 1)[:, None, None]
    if out.shape[1] > 1:
        length = np.asarray(seq_length, dtype=np.float64)[:, None, None, None]
        out[:, [MEAN, STD]] /= length
    return out.astype(np.float32)


def fit(images, seq_length):
    """One mean and std per channel over every cell of every image, accumulated in chunks."""
    n_channels = images.shape[1]
    total = np.zeros(n_channels)
    total_sq = np.zeros(n_channels)
    cells = 0
    for start in range(0, len(images), CHUNK):
        rel = relative(images[start : start + CHUNK], seq_length[start : start + CHUNK]).astype(np.float64)
        total += rel.sum(axis=(0, 2, 3))
        total_sq += (rel**2).sum(axis=(0, 2, 3))
        cells += rel.shape[0] * rel.shape[2] * rel.shape[3]
    mean = total / cells
    std = np.sqrt(np.maximum(total_sq / cells - mean**2, 0))
    return {"mean": mean.tolist(), "std": np.where(std > 0, std, 1.0).tolist()}


def transform(images, seq_length, stats, out_path):
    mean = np.asarray(stats["mean"], dtype=np.float32)[None, :, None, None]
    std = np.asarray(stats["std"], dtype=np.float32)[None, :, None, None]
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=images.shape)
    for start in range(0, len(images), CHUNK):
        stop = start + CHUNK
        out[start:stop] = (relative(images[start:stop], seq_length[start:stop]) - mean) / std
    out.flush()
    return out


def save_stats(stats, path):
    path.write_text(json.dumps(stats, indent=2))


def load_stats(path):
    return json.loads(path.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-dir", type=Path, default=Path("data/sample"))
    parser.add_argument("--apply-dirs", type=Path, nargs="*", default=None)
    args = parser.parse_args()
    apply_dirs = args.apply_dirs or [args.fit_dir]

    for name in ("fcgr", "pfcgr"):
        fit_images = np.load(args.fit_dir / f"{name}.npy", mmap_mode="r")
        fit_lengths = pd.read_csv(args.fit_dir / "manifest.csv")["seq_length"].to_numpy()
        stats = fit(fit_images, fit_lengths)
        save_stats(stats, args.fit_dir / f"{name}_scaler.json")
        print(f"{name}: fitted on {args.fit_dir} ({len(fit_images)} genomes)")
        print(f"  mean {np.round(stats['mean'], 4).tolist()}")
        print(f"  std  {np.round(stats['std'], 4).tolist()}")

        for target in apply_dirs:
            images = np.load(target / f"{name}.npy", mmap_mode="r")
            lengths = pd.read_csv(target / "manifest.csv")["seq_length"].to_numpy()
            out = transform(images, lengths, stats, target / f"{name}_scaled.npy")
            print(f"  wrote {target / f'{name}_scaled.npy'} {out.shape}")
