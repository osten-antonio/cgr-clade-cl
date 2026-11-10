from pathlib import Path

import numpy as np
import torch

SCALED_DIR = Path(__file__).resolve().parents[2] / "data" / "encoded" / "scaled"


def demo_batch(n=8):
    """First n genomes of the first phase's scaled train FCGR and PFCGR arrays (run main.py first)."""
    fcgr_path = min(SCALED_DIR.glob("*_train_fcgr.npy"), default=None)
    if fcgr_path is None:
        raise SystemExit(f"no scaled arrays in {SCALED_DIR}; run main.py first")
    pfcgr_path = fcgr_path.with_name(fcgr_path.name.replace("_fcgr.npy", "_pfcgr.npy"))
    load = lambda p: torch.from_numpy(np.array(np.load(p, mmap_mode="r")[:n]))  # noqa: E731
    return load(fcgr_path), load(pfcgr_path)
