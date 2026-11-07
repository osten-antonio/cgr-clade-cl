import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from encode_sample import load_encodings
from encoding import CHANNELS

PANELS = ("FCGR", *(f"PFCGR {c}" for c in CHANNELS))


def minmax(img):
    lo, hi = img.min(), img.max()
    return np.zeros_like(img) if hi == lo else (img - lo) / (hi - lo)


def panels(fcgr_img, pfcgr_img):
    return [fcgr_img[0], *pfcgr_img]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-dir", type=Path, default=Path("data/sample"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/images/encodings"))
    args = parser.parse_args()

    data = load_encodings(args.sample_dir)
    clades = list(dict.fromkeys(data["clade"]))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    overview, axes = plt.subplots(len(clades), len(PANELS), figsize=(2.2 * len(PANELS), 2.3 * len(clades)), squeeze=False)
    for row, clade in enumerate(clades):
        mask = data["clade"] == clade
        idx = np.flatnonzero(mask)[0]
        mean_imgs = panels(data["fcgr"][mask].mean(0), data["pfcgr"][mask].mean(0))
        one_imgs = panels(data["fcgr"][idx], data["pfcgr"][idx])

        fig, ax = plt.subplots(2, len(PANELS), figsize=(2.2 * len(PANELS), 4.8))
        for r, (imgs, label) in enumerate(((one_imgs, data["strain"][idx]), (mean_imgs, f"mean of {mask.sum()}"))):
            for col, title in enumerate(PANELS):
                ax[r, col].imshow(minmax(imgs[col]), cmap="YlOrRd")
                ax[r, col].set_title(title if r == 0 else "", fontsize=9)
                ax[r, col].axis("off")
            ax[r, 0].text(-8, 32, label, rotation=90, va="center", ha="right", fontsize=7)
        fig.suptitle(f"Clade {clade} (per-panel min-max)")
        fig.tight_layout()
        fig.savefig(args.out_dir / f"clade_{clade.replace('/', '_').replace(' ', '_')}.png", dpi=120)
        plt.close(fig)

        for col, title in enumerate(PANELS):
            axes[row, col].imshow(minmax(mean_imgs[col]), cmap="YlOrRd")
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(title, fontsize=9)
        axes[row, 0].set_ylabel(clade, fontsize=9)

    overview.suptitle("Clade-mean FCGR and PFCGR channels (k=6, per-panel min-max)")
    overview.tight_layout()
    overview.savefig(args.out_dir / "overview.png", dpi=120)
    print(f"saved {len(clades)} clade figures and overview to {args.out_dir}")
