import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt

from encode_sample import load_encodings
from encoding import CHANNELS
from plot_sample import minmax

CMAP = "YlOrRd"


def safe_name(text):
    return re.sub(r"[^A-Za-z0-9.-]+", "_", text).strip("_")


def save(img, path):
    plt.imsave(path, minmax(img), cmap=CMAP, vmin=0, vmax=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-dir", type=Path, default=Path("data/sample"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/images/encodings"))
    args = parser.parse_args()

    data = load_encodings(args.sample_dir)
    n_files = 0
    for strain, clade, fcgr_img, pfcgr_img in zip(data["strain"], data["clade"], data["fcgr"], data["pfcgr"]):
        folder = args.out_dir / safe_name(clade)
        folder.mkdir(parents=True, exist_ok=True)
        stem = safe_name(strain)
        save(fcgr_img[0], folder / f"{stem}_fcgr.png")
        for channel, img in zip(CHANNELS, pfcgr_img):
            save(img, folder / f"{stem}_pfcgr_{channel}.png")
        n_files += 1 + len(CHANNELS)
    print(f"wrote {n_files} images for {len(data['strain'])} genomes to {args.out_dir}")
