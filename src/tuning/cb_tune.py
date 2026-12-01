"""CB-loss parameter tuning on the 2020 stage only.

Grid-searches the beta of the class-balanced loss (effective number of
samples, Cui et al. 2019)

Each grid point is replicated across several seeds; ranking uses the mean
val macro-F1.

Training is stabilised (cosine LR decay, gradient-norm clipping) and each
run is scored by the mean val macro-F1 of the last `CB.last_k` epochs, so the
ranking reflects the end state rather than noise spikes.

Also serves as a sanity check for the data before further more expensive
experiments are ran.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from config import CB, SEED
from data import TensorBatchLoader, cb_weights, class_counts, label_index, load_stage, to_tensors
from monitor import evaluate, predict
from tuning.toy_model import TOY_MODELS


def _resolve_hparams(model_name, epochs, lr, batch_size):
    """Resolve model-specific defaults when training hyperparameters are omitted."""
    defaults = (30, 1e-3, 64) if model_name == "vit" else (CB.epochs, CB.lr, CB.batch_size)
    return (
        defaults[0] if epochs is None else epochs,
        defaults[1] if lr is None else lr,
        defaults[2] if batch_size is None else batch_size,
    )


def train_eval(
    train_ds, val_ds, num_clades, beta, seed, model_name="cnn", epochs=None, lr=None, batch_size=None, counts=None
):
    """Train one seed of one grid point; return (mean val macro-F1 of last K epochs, per-clade F1)."""
    epochs, lr, batch_size = _resolve_hparams(model_name, epochs, lr, batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if isinstance(train_ds, tuple):
        x_tr, y_tr = train_ds
        if counts is None:
            counts = np.bincount(y_tr.detach().cpu().numpy(), minlength=num_clades)
    else:
        counts = class_counts(train_ds, num_clades) if counts is None else counts
        x_tr, y_tr = to_tensors(train_ds, device)
    x_va, y_va = val_ds if isinstance(val_ds, tuple) else to_tensors(val_ds, device)

    model = TOY_MODELS[model_name](num_clades=num_clades, in_ch=x_tr.shape[1]).to(device)
    weights = torch.as_tensor(cb_weights(counts, beta), dtype=torch.float32)
    loss = nn.CrossEntropyLoss(weight=weights).to(device)
    val_loader = TensorBatchLoader(x_va, y_va.cpu(), max(batch_size, CB.batch_size))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    f1s = []

    n_tr = len(y_tr)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss(model(x_tr[idx]), y_tr[idx]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        f1 = evaluate(model, val_loader)
        f1s.append(f1)
        print(f"    epoch {epoch}/{epochs} trained on {n_tr:,} images, val macro-F1 {f1:.4f}", flush=True)

    targets, preds = predict(model, val_loader)
    per_clade = f1_score(targets, preds, average=None, zero_division=0)
    return float(np.mean(f1s[-CB.last_k:])), per_clade


def tune_encoding(
    name, data_dir, model_name="cnn", epochs=None, lr=None, batch_size=None, subset_frac=CB.subset_frac
):
    print(f"[{name}] loading {CB.phase} stage ...", flush=True)
    labels = label_index(data_dir, [CB.phase])  # MIN_PER_CLADE rule applied by src/data
    unfiltered = label_index(data_dir, [CB.phase], min_per_clade=None)
    dropped = sorted(set(unfiltered) - set(labels))
    print(f"  dropped {len(dropped)} clades below the minimum train count: {', '.join(dropped) or '-'}", flush=True)
    train_ds = load_stage(data_dir, CB.phase, "train", name, labels, frac=subset_frac, seed=SEED)
    val_ds = load_stage(data_dir, CB.phase, "val", name, labels, seed=SEED)
    if train_ds.n_dropped or val_ds.n_dropped:
        print(f"  dropped {train_ds.n_dropped:,} train / {val_ds.n_dropped:,} val rows with clades unseen in train")
    counts = class_counts(train_ds, len(labels))
    print(
        f"  {len(train_ds):,} train / {len(val_ds):,} val, {len(labels)} clades, "
        f"imbalance ratio {counts.max() / counts.min():.1f}",
        flush=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tensors = to_tensors(train_ds, device)
    val_tensors = to_tensors(val_ds, device)
    n_train, n_val = len(train_ds), len(val_ds)
    del train_ds, val_ds

    results = []
    for beta in CB.betas:
        f1s, per_clade_runs = [], []
        for seed in CB.seeds:
            f1, per_clade = train_eval(
                train_tensors,
                val_tensors,
                len(labels),
                beta,
                seed,
                model_name=model_name,
                epochs=epochs,
                lr=lr,
                batch_size=batch_size,
                counts=counts,
            )
            f1s.append(f1)
            per_clade_runs.append(per_clade)
            print(f"    seed={seed} val macro-F1 {f1:.4f}", flush=True)
        mean, std = float(np.mean(f1s)), float(np.std(f1s))
        per_clade_mean = {str(c): round(float(np.mean([pc[i] for pc in per_clade_runs])), 4) for i, c in enumerate(sorted(labels))}
        results.append({"beta": beta, "seed_f1s": [round(f, 4) for f in f1s], "mean": mean, "std": std, "per_clade_f1": per_clade_mean})
        print(f"  beta={beta:<6} last-{CB.last_k}-epoch val macro-F1 {mean:.4f} +/- {std:.4f} (seeds {[round(f, 3) for f in f1s]})", flush=True)

    del train_tensors, val_tensors
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best = max(results, key=lambda r: (r["mean"], -r["beta"]))
    print(f"[{name}] chosen: beta={best['beta']} (val macro-F1 {best['mean']:.4f} +/- {best['std']:.4f} over {len(CB.seeds)} seeds)", flush=True)
    return {
        "n_train": n_train,
        "n_val": n_val,
        "n_clades": len(labels),
        "clade_counts": {str(c): int(n) for c, n in zip(sorted(labels), counts)},
        "seeds": list(CB.seeds),
        "grid": results,
        "chosen": {"beta": best["beta"], "val_macro_f1": best["mean"], "std": best["std"]},
    }


def run(data_dir=Path("data"), out=None, model="cnn", epochs=None, lr=None, batch_size=None, subset_frac=CB.subset_frac):
    """Grid-search CB-loss parameters per encoding on the 2020 stage; returns the report dict."""
    epochs, lr, batch_size = _resolve_hparams(model, epochs, lr, batch_size)
    if out is None:
        out = CB.out if model == "cnn" else CB.out.with_stem(f"{CB.out.stem}_{model}")
    else:
        out = Path(out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"device: {device}, model: {model}, grid: beta {CB.betas}, seeds {CB.seeds}, "
        f"{epochs} epochs, lr={lr}, batch_size={batch_size}, subset_frac={subset_frac}",
        flush=True,
    )
    report = {
        "model": model, "phase": CB.phase, "epochs": epochs, "last_k": CB.last_k,
        "lr": lr, "batch_size": batch_size, "subset_frac": subset_frac, "seeds": list(CB.seeds),
    }
    for name in CB.encodings:
        report[name] = tune_encoding(
            name, data_dir, model_name=model, epochs=epochs, lr=lr, batch_size=batch_size, subset_frac=subset_frac
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}", flush=True)
    for name in CB.encodings:
        best = report[name]["chosen"]
        print(f"{name}: CB beta = {best['beta']} (mean val macro-F1 {best['val_macro_f1']:.4f} +/- {best['std']:.4f})", flush=True)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description="CB-loss beta grid search on the 2020 stage")
    parser.add_argument("--model", choices=tuple(TOY_MODELS), default="cnn")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--subset-frac", type=float, default=CB.subset_frac)
    return parser.parse_args()


if __name__ == "__main__":
    run(**vars(parse_args()))
