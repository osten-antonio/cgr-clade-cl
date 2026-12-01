"""Memmap-backed data loading for training and hyperparameter optimisation.

Layout:
    data/encoded/scaled/{phase}_{split}_{fcgr,pfcgr}.npy   (N, C, 64, 64) float32
    data/stages/{phase}_{split}.csv.zst                    manifest, row i <-> array row i
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

SPLITS = ("train", "val", "test")
ENCODINGS = {"fcgr": 1, "pfcgr": 5}
MIN_PER_CLADE = 15  # minimum train sequences for a clade to be trainable in a stage:
# keeps all 61 clades in the global label space (every clade exceeds this in some
# phase) while excluding clades whose per-clade metrics would be dominated by noise


def scaled_dir(data_dir):
    return Path(data_dir) / "encoded" / "scaled"


def stage_dir(data_dir):
    return Path(data_dir) / "stages"


def phases(data_dir):
    """Phases with a train manifest, ascending."""
    found = {p.name.split("_", 1)[0] for p in stage_dir(data_dir).glob("*_train.csv.zst")}
    return sorted(found, key=int)


def load_manifest(data_dir, phase, split):
    return pd.read_csv(stage_dir(data_dir) / f"{phase}_{split}.csv.zst")


class ScaledStage:
    """One {phase}_{split}_{encoding} memmap array plus its manifest clades (aligned rows)."""

    def __init__(self, phase, split, encoding, array, clades):
        self.phase, self.split, self.encoding = phase, split, encoding
        self.array, self.clades = array, clades

    def __len__(self):
        return len(self.clades)

    @classmethod
    def load(cls, data_dir, phase, split, encoding):
        data_dir = Path(data_dir)
        if encoding not in ENCODINGS:
            raise ValueError(f"encoding must be one of {tuple(ENCODINGS)}")
        array = np.load(scaled_dir(data_dir) / f"{phase}_{split}_{encoding}.npy", mmap_mode="r")
        clades = load_manifest(data_dir, phase, split)["Nextstrain_clade"].to_numpy()
        if len(clades) != len(array):
            raise RuntimeError(
                f"{phase}_{split}_{encoding}: {len(clades):,} manifest rows but array has {len(array):,}"
            )
        return cls(phase, split, encoding, array, clades)


def label_index(data_dir, phase_list, min_per_clade=MIN_PER_CLADE):
    """Sorted clade -> row index over the given phases' train manifests (global label space).

    A clade is only kept if it has at least MIN_PER_CLADE training sequences in
    some phase (the stage it can actually be trained on); loading then drops its
    rows from every split. `min_per_clade=None` disables the rule.
    """
    clades = set()
    for phase in phase_list:
        counts = load_manifest(data_dir, phase, "train")["Nextstrain_clade"].value_counts()
        if min_per_clade is not None:
            counts = counts[counts >= min_per_clade]
        clades.update(counts.index)
    return {clade: i for i, clade in enumerate(sorted(clades))}


def cb_weights(counts, beta):
    """Class-balanced weights (1 - beta) / (1 - beta**n_c), mean-normalised (Cui et al., 2019).

    beta = 0 degenerates to unweighted cross-entropy. Feed the result to
    nn.CrossEntropyLoss(weight=...); `counts` should be class_counts() of the
    training set the loss will see.
    """
    n = np.asarray(counts, dtype=np.float64)
    present = n > 0  # absent classes (old clades in a fine-tuning stage) never appear as targets: weight 0
    weights = np.zeros_like(n)
    weights[present] = (1 - beta) / ((1 - beta ** n[present]) / (1 - beta))
    return weights / weights[present].mean()


def stratified_rows(labels, frac=1.0, per_clade=None, seed=0, min_per_clade=2):
    """Indices into `labels` keeping frac of every clade (preserves imbalance) or at most
    `per_clade` (class cap); clades below `min_per_clade` keep everything."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    keep = []
    for clade in np.unique(labels):
        pos = np.flatnonzero(labels == clade)
        n = len(pos)
        if per_clade is not None and n > per_clade:
            pos = rng.choice(pos, per_clade, replace=False)
        elif frac < 1 and n > min_per_clade:
            pos = rng.choice(pos, max(min_per_clade, round(n * frac)), replace=False)
        keep.append(pos)
    return np.sort(np.concatenate(keep))


class CladeDataset(Dataset):
    """Memmap-backed (image, clade-index) dataset.

    Rows whose clade is outside `labels` are dropped (logged via `n_dropped`),
    and `frac`/`per_clade` subsample the kept rows stratified by clade. Index i
    refers to the *kept* rows; `rows` holds the original array positions.
    """

    def __init__(self, stage, labels, frac=1.0, per_clade=None, seed=0):
        self.stage = stage
        known = np.isin(stage.clades, list(labels))
        self.rows = np.flatnonzero(known)
        self.n_dropped = len(stage) - len(self.rows)
        clades = stage.clades[self.rows]
        self.y = np.asarray([labels[c] for c in clades], dtype=np.int64)
        keep = stratified_rows(self.y, frac, per_clade, seed)
        self.rows, self.y = self.rows[keep], self.y[keep]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = torch.from_numpy(np.array(self.stage.array[self.rows[i]]))
        return x, int(self.y[i])

    def counts(self, num_classes):
        return np.bincount(self.y, minlength=num_classes)


def load_stage(data_dir, phase, split, encoding, labels, **kwargs):
    """Convenience: ScaledStage.load -> CladeDataset against a global label space."""
    return CladeDataset(ScaledStage.load(data_dir, phase, split, encoding), labels, **kwargs)


def class_counts(datasets, num_classes):
    """Training-set counts over one or more datasets, for loss weighting."""
    total = np.zeros(num_classes, dtype=np.int64)
    for d in datasets if isinstance(datasets, (list, tuple)) else (datasets,):
        total += d.counts(num_classes)
    return total


def make_loader(dataset, batch_size, shuffle=False, workers=4, seed=0, persistent=False):
    """DataLoader with a fixed shuffle order per seed; pin_memory when CUDA is up."""
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent and workers > 0,
        generator=generator,
    )


class TensorBatchLoader:
    """Minimal batch iterator over preloaded tensors (compatible with evaluate/predict/StageTracker)."""

    def __init__(self, x, y, batch_size):
        self.x, self.y, self.batch_size = x, y, batch_size

    def __iter__(self):
        for i in range(0, len(self.y), self.batch_size):
            yield self.x[i : i + self.batch_size], self.y[i : i + self.batch_size]


def to_tensors(ds, device="cpu"):
    """Materialize a CladeDataset's memmapped rows and labels into contiguous tensors."""
    x = torch.from_numpy(np.ascontiguousarray(ds.stage.array[ds.rows])).to(device)
    y = torch.from_numpy(np.ascontiguousarray(ds.y)).long().to(device)
    return x, y


def joint_dataset(data_dir, encoding, split, labels, phase_list=None, **kwargs):
    """All phases (default) of one encoding as a single ConcatDataset, for joint training."""
    from torch.utils.data import ConcatDataset

    phase_list = phase_list or phases(data_dir)
    parts = [load_stage(data_dir, p, split, encoding, labels, **kwargs) for p in phase_list]
    return ConcatDataset(parts), parts
