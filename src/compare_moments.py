import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from encode_sample import load_sequences
from encoding import K, positional_moments

BUCKETS = [(2, 2), (3, 3), (4, 4), (5, 10), (11, 30), (31, np.inf)]
STATS = {"std": 2, "skewness": 3, "kurtosis": 4}


def bucket_label(lo, hi):
    if lo == hi:
        return f"n={lo}"
    return f"n>{lo - 1}" if np.isinf(hi) else f"n={lo}-{hi}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-dir", type=Path, default=Path("data/sample"))
    parser.add_argument("--fig", type=Path, default=Path("docs/images/encodings/moments_comparison.png"))
    args = parser.parse_args()

    manifest = pd.read_csv(args.sample_dir / "manifest.csv")
    seqs = load_sequences(args.sample_dir / "sequences.fasta.zst", manifest["strain"].tolist())
    pop = np.stack([positional_moments(s, K, "population") for s in seqs])
    smp = np.stack([positional_moments(s, K, "sample") for s in seqs])
    n = pop[:, 0].ravel()

    print(f"cells per bucket over {len(seqs)} genomes x {4**K} k-mers")
    for lo, hi in BUCKETS:
        print(f"  {bucket_label(lo, hi):>7}: {((n >= lo) & (n <= hi)).mean():6.1%}")

    rows = []
    for ch, (name, min_n) in enumerate(STATS.items(), start=2):
        p, s = pop[:, ch].ravel(), smp[:, ch].ravel()
        for lo, hi in BUCKETS:
            mask = (n >= max(lo, min_n)) & (n <= hi)
            if not mask.any():
                continue
            for est, v in (("population", p[mask]), ("sample", s[mask])):
                a = np.abs(v)
                rows.append(
                    {
                        "stat": name,
                        "bucket": bucket_label(lo, hi),
                        "estimator": est,
                        "cells": mask.sum(),
                        "median|v|": np.median(a),
                        "p99|v|": np.percentile(a, 99),
                        "max|v|": a.max(),
                    }
                )
        valid = n >= min_n
        rho = stats.spearmanr(p[valid], s[valid]).statistic
        print(f"{name}: Spearman(population, sample) over n>={min_n} cells = {rho:.4f}")

    table = pd.DataFrame(rows)
    with pd.option_context("display.float_format", "{:.4g}".format, "display.width", 140):
        print(table.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (ch, (name, min_n)) in zip(axes, enumerate(STATS.items(), start=2)):
        valid = n >= min_n
        ax.scatter(pop[:, ch].ravel()[valid], smp[:, ch].ravel()[valid], s=2, alpha=0.2, c=np.log(n[valid]), cmap="viridis")
        lim = np.abs(pop[:, ch].ravel()[valid]).max()
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
        ax.set(title=name, xlabel="population", ylabel="sample (bias-corrected)")
    fig.suptitle("PFCGR positional moments: population vs bias-corrected (colour = log n)")
    fig.tight_layout()
    args.fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig, dpi=120)
    print(f"saved {args.fig}")
