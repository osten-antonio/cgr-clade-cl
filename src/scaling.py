import json
from pathlib import Path

import numpy as np

from encode import ENCODINGS, array_path, load_manifest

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


def scale_stages(stage_dir, raw_dir, scaled_dir, keys):
    """Fit on the first key (first phase's train split), freeze, and apply to every phase/split."""
    scaled_dir = Path(scaled_dir)
    scaled_dir.mkdir(parents=True, exist_ok=True)
    fit_key = keys[0]
    lengths = {key: load_manifest(stage_dir, key)["seq_length"].to_numpy() for key in keys}
    for name in ENCODINGS:
        stats = fit(np.load(array_path(raw_dir, fit_key, name), mmap_mode="r"), lengths[fit_key])
        stats["fitted_on"] = "_".join(fit_key)
        save_stats(stats, scaled_dir / f"{name}_scaler.json")
        print(f"  {name}: fitted on {stats['fitted_on']}, mean {np.round(stats['mean'], 4).tolist()}")
        for key in keys:
            raw = np.load(array_path(raw_dir, key, name), mmap_mode="r")
            transform(raw, lengths[key], stats, array_path(scaled_dir, key, name))
    print(f"  scaled {len(keys)} phase/split arrays into {scaled_dir}")
