import os
import re
from pathlib import Path

# Browser notebooks set this to inline, pls change it to Agg for file output
# Or set it back to inline later if needed in notebook
os.environ.pop("MPLBACKEND", None)  

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from encode import load_arrays, load_manifest  # noqa: E402
from data import CHANNELS  # noqa: E402

CMAP = "YlOrRd"
PANELS = ("FCGR", *(f"PFCGR {c}" for c in CHANNELS))


def minmax(img):
    lo, hi = img.min(), img.max()
    return np.zeros_like(img) if hi == lo else (img - lo) / (hi - lo)


def safe_name(text):
    return re.sub(r"[^A-Za-z0-9.-]+", "_", text).strip("_")


def overview(clades, fcgr_imgs, pfcgr_imgs, path, title):
    """Clade-mean FCGR + PFCGR channels, one row per clade, per-panel min-max (PFCGR paper Fig. 3 style)."""
    names = list(dict.fromkeys(clades))
    fig, axes = plt.subplots(len(names), len(PANELS), figsize=(2.2 * len(PANELS), 2.3 * len(names)), squeeze=False)
    for row, clade in enumerate(names):
        mask = clades == clade
        imgs = [fcgr_imgs[mask].mean(0)[0], *pfcgr_imgs[mask].mean(0)]
        for col, panel in enumerate(PANELS):
            ax = axes[row, col]
            ax.imshow(minmax(imgs[col]), cmap=CMAP)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(panel, fontsize=9)
        axes[row, 0].set_ylabel(f"{clade}\n(n={mask.sum()})", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def export_genome_images(strains, clades, fcgr_imgs, pfcgr_imgs, out_dir):
    """Bare 64x64 PNG per genome and channel, grouped in one folder per clade."""
    for strain, clade, f, p in zip(strains, clades, fcgr_imgs, pfcgr_imgs):
        folder = Path(out_dir) / safe_name(clade)
        folder.mkdir(parents=True, exist_ok=True)
        stem = safe_name(strain)
        plt.imsave(folder / f"{stem}_fcgr.png", minmax(f[0]), cmap=CMAP, vmin=0, vmax=1)
        for channel, img in zip(CHANNELS, p):
            plt.imsave(folder / f"{stem}_pfcgr_{channel}.png", minmax(img), cmap=CMAP, vmin=0, vmax=1)


def plot_stages(stage_dir, raw_dir, keys, out_dir):
    """Overview + per-genome PNGs from the raw (unscaled) encodings of every phase/split."""
    for key in keys:
        manifest = load_manifest(stage_dir, key)
        arrays = load_arrays(raw_dir, key)
        clades = manifest["Nextstrain_clade"].to_numpy(dtype=str)
        target = Path(out_dir) / "_".join(key)
        target.mkdir(parents=True, exist_ok=True)
        overview(clades, arrays["fcgr"], arrays["pfcgr"], target / "overview.png", f"{key[0]} {key[1]}: clade means")
        export_genome_images(manifest["strain"].to_numpy(dtype=str), clades, arrays["fcgr"], arrays["pfcgr"], target)
    print(f"  plots written to {out_dir}")
