"""CB-loss parameter tuning on the 2020 stage only.

Grid-searches the beta of the class-balanced loss (effective number of 
samples, Cui et al. 2019

Training is stabilised (cosine LR decay, gradient-norm clipping) and each
grid point is scored by the mean val macro-F1 of the last LAST_K epochs, so
the ranking reflects the end state rather than noise spikes.

Also serves as a sanity check for the data before further more expensive
experiments are ran.

Usage:
    uv run python src/tuning/cb_tune.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from data.dataset import cb_weights, class_counts, label_index, load_stage, make_loader
from splitting import SEED
from tuning.toy_model import ToyCNN

PHASE = "2020"
ENCODINGS = ("fcgr", "pfcgr")

BETAS = (0.0, 0.9, 0.99, 0.999, 0.9999)  # 0 = unweighted cross-entropy baseline
EPOCHS = 15
LAST_K = 3  # score = mean val macro-F1 of the last K epochs: after LR decay the
# end state is what would be deployed, and max-over-epochs rewards lucky noise spikes

BATCH_SIZE = 256
LR = 3e-4

# per-clade train fraction (preserves the imbalance ratio); small enough
# that val macro-F1 sits below ceiling, so the beta grid can actually discriminate
SUBSET_FRAC = 0.1  
WORKERS = 4
OUT = Path("meta/cb_tune.json")


def evaluate(model, loader, device):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(model(x.to(device)).argmax(1).cpu())
            targets.append(y)
    return f1_score(torch.cat(targets).numpy(), torch.cat(preds).numpy(), average="macro", zero_division=0)


def train_eval(train_ds, val_ds, num_clades, beta, device):
    """Train one grid point; return the mean val macro-F1 of the last LAST_K epochs."""
    torch.manual_seed(SEED)

    model = ToyCNN(num_clades=num_clades, in_ch=train_ds.stage.array.shape[1]).to(device)
    weights = torch.as_tensor(cb_weights(class_counts(train_ds, num_clades), beta), dtype=torch.float32)
    loss = nn.CrossEntropyLoss(weight=weights).to(device)
    train_loader = make_loader(train_ds, BATCH_SIZE, shuffle=True, workers=WORKERS, seed=SEED)
    val_loader = make_loader(val_ds, BATCH_SIZE, workers=WORKERS)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    f1s = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        seen = 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss(logits, y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            seen += len(y)
        scheduler.step()
        f1 = evaluate(model, val_loader, device)
        f1s.append(f1)
        print(f"    epoch {epoch}/{EPOCHS} trained on {seen:,} images, val macro-F1 {f1:.4f}", flush=True)

    return float(np.mean(f1s[-LAST_K:]))


def tune_encoding(name, data_dir, device):
    print(f"[{name}] loading {PHASE} stage ...", flush=True)
    labels = label_index(data_dir, [PHASE])  # MIN_PER_CLADE rule applied by src/data
    unfiltered = label_index(data_dir, [PHASE], min_per_clade=None)
    dropped = sorted(set(unfiltered) - set(labels))
    print(f"  dropped {len(dropped)} clades below the minimum train count: {', '.join(dropped) or '-'}", flush=True)
    train_ds = load_stage(data_dir, PHASE, "train", name, labels, frac=SUBSET_FRAC, seed=SEED)
    val_ds = load_stage(data_dir, PHASE, "val", name, labels, seed=SEED)
    if train_ds.n_dropped or val_ds.n_dropped:
        print(f"  dropped {train_ds.n_dropped:,} train / {val_ds.n_dropped:,} val rows with clades unseen in train")
    counts = class_counts(train_ds, len(labels))
    print(
        f"  {len(train_ds):,} train / {len(val_ds):,} val, {len(labels)} clades, "
        f"imbalance ratio {counts.max() / counts.min():.1f}",
        flush=True,
    )

    results = []
    for beta in BETAS:
        f1 = train_eval(train_ds, val_ds, len(labels), beta, device)
        results.append({"beta": beta, "val_macro_f1": f1})
        print(f"  beta={beta:<6} last-{LAST_K}-epoch val macro-F1 {f1:.4f}", flush=True)

    best = max(results, key=lambda r: (r["val_macro_f1"], -r["beta"]))
    print(f"[{name}] chosen: beta={best['beta']} (val macro-F1 {best['val_macro_f1']:.4f})", flush=True)
    return {
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_clades": len(labels),
        "clade_counts": {str(c): int(n) for c, n in zip(sorted(labels), counts)},
        "grid": results,
        "chosen": best,
    }


def run(data_dir=Path("data"), out=OUT):
    """Grid-search CB-loss parameters per encoding on the 2020 stage; returns the report dict."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}, grid: beta {BETAS}, {EPOCHS} epochs", flush=True)
    report = {"phase": PHASE, "epochs": EPOCHS, "last_k": LAST_K, "subset_frac": SUBSET_FRAC}
    for name in ENCODINGS:
        report[name] = tune_encoding(name, data_dir, device)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}", flush=True)
    for name in ENCODINGS:
        best = report[name]["chosen"]
        print(f"{name}: CB beta = {best['beta']}", flush=True)
    return report


if __name__ == "__main__":
    run()
