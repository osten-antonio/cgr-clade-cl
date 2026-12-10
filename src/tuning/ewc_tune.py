"""EWC lambda grid search across continual phases using ToyCNN.

Trains phase 0 once per seed, computes its diagonal Fisher Information Matrix,
then branches from that checkpoint across all candidate `ewc_lambda` values
through the remaining phases. Ranks candidates by final average incremental
macro-F1 (mean across seeds) and writes a JSON report (meta/ewc_tune.json).
"""

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from config import EWC_TUNE, SEED
from data import TensorBatchLoader, cb_weights, class_counts, load_stage, phases, to_tensors
from monitor import StageTracker
from training.common import chosen_beta, load_grown
from training.continual import arrival_labels, make_ewc_loss, update_fisher
from tuning.toy_model import TOY_MODELS


def _compute_fisher_tensors(model, x_tr, y_tr, batch_size, seed=SEED):
    """Diagonal empirical Fisher Information Matrix over device-resident tensors."""
    was_training = model.training
    model.eval()
    device = x_tr.device
    fisher = {n: torch.zeros_like(p, device="cpu") for n, p in model.named_parameters() if p.requires_grad}
    total = len(y_tr)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    perm = torch.randperm(total, generator=gen, device=device)
    for i in range(0, total, batch_size):
        idx = perm[i : i + batch_size]
        xb, yb = x_tr[idx], y_tr[idx]
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(xb)
        loss = F.cross_entropy(logits.float(), yb, reduction="sum")
        loss.backward()
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                fisher[n] += p.grad.detach().cpu() ** 2
    model.train(was_training)
    denom = max(total, 1)
    return {n: t / denom for n, t in fisher.items()}


def _train_phase(
    model,
    x_tr,
    y_tr,
    counts,
    beta,
    *,
    epochs,
    batch_size,
    lr,
    device,
    extra_loss_fn=None,
):
    """Train `model` for `epochs` on device-resident `(x_tr, y_tr)` with CB CE + optional penalty."""
    weights = torch.as_tensor(cb_weights(counts, beta), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    n_tr = len(y_tr)

    for _ in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = criterion(model(x_tr[idx]), y_tr[idx])
            if extra_loss_fn is not None:
                loss = loss + extra_loss_fn(model)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()


def _load_val_tensors(data_dir, encoding, phase_list, labels_per_phase, val_frac, seed):
    """Load each phase's val split once in global label space, then filter views per phase."""
    all_labels = labels_per_phase[-1]
    val_by_stage = {
        p: to_tensors(load_stage(data_dir, p, "val", encoding, all_labels, frac=val_frac, seed=seed))
        for p in phase_list
    }
    val_by_phase = []
    for t in range(len(phase_list)):
        n_seen = len(labels_per_phase[t])
        val_t = {}
        for p in phase_list[: t + 1]:
            xp, yp = val_by_stage[p]
            mask = yp < n_seen
            val_t[p] = (xp, yp) if bool(mask.all()) else (xp[mask], yp[mask])
        val_by_phase.append(val_t)
    return val_by_phase


def _load_train_tensors(data_dir, encoding, phase_list, labels_per_phase, subset_frac, seed):
    """Preload train tensors + class counts per phase for one seed."""
    train_by_phase = []
    for t, phase in enumerate(phase_list):
        labels = labels_per_phase[t]
        ds = load_stage(data_dir, phase, "train", encoding, labels, frac=subset_frac, seed=seed)
        counts = class_counts(ds, len(labels))
        train_by_phase.append((*to_tensors(ds), counts))
    return train_by_phase


def _eval_phase(tracker, model, phase, val_tensors, labels, new_clades, batch_size, device):
    """Score `model` on all val splits up to `phase` and return the StageTracker summary."""
    loaders = {p: TensorBatchLoader(x, y, batch_size) for p, (x, y) in val_tensors.items()}
    tracker.labels = labels
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return tracker.update(model, phase, loaders, seen=set(labels.values()), new={labels[c] for c in new_clades})


def _resolve_hparams(model, epochs, lr, batch_size):
    """Resolve model-specific defaults when training hyperparameters are omitted."""
    defaults = (15, 1e-3, 64) if model == "vit" else (EWC_TUNE.epochs, EWC_TUNE.lr, EWC_TUNE.batch_size)
    return (
        defaults[0] if epochs is None else epochs,
        defaults[1] if lr is None else lr,
        defaults[2] if batch_size is None else batch_size,
    )


def tune_encoding(
    encoding,
    data_dir,
    *,
    model="cnn",
    lambdas=EWC_TUNE.lambdas,
    gamma=EWC_TUNE.gamma,
    seeds=EWC_TUNE.seeds,
    epochs=None,
    batch_size=None,
    lr=None,
    subset_frac=EWC_TUNE.subset_frac,
    val_frac=0.25,
    workers=EWC_TUNE.workers,
    device=None,
):
    """Sweep `lambdas` across all phases for one encoding; return the encoding summary dict."""
    epochs, lr, batch_size = _resolve_hparams(model, epochs, lr, batch_size)
    eval_batch_size = max(batch_size, 1024)
    phase0_epochs = max(epochs, 30) if model == "vit" and epochs > 1 else epochs
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cls = TOY_MODELS[model]
    phase_list = phases(data_dir)
    if len(phase_list) < 2:
        raise ValueError(f"need at least 2 phases for EWC tuning, found {phase_list}")
    labels_per_phase = arrival_labels(data_dir, phase_list)
    beta = chosen_beta(encoding)
    in_ch = 5 if encoding == "pfcgr" else 1

    print(
        f"[{encoding}] model={model}, phases={phase_list}, beta={beta}, lambdas={list(lambdas)}, seeds={list(seeds)}",
        flush=True,
    )
    val_by_phase = _load_val_tensors(data_dir, encoding, phase_list, labels_per_phase, val_frac, SEED)
    by_lambda = {lam: [] for lam in lambdas}

    for seed in seeds:
        train_by_phase = _load_train_tensors(
            data_dir, encoding, phase_list, labels_per_phase, subset_frac, seed
        )
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        # Phase 0 is shared across all lambdas for this seed
        labels0 = labels_per_phase[0]
        x0, y0, counts0 = train_by_phase[0]
        x0_dev, y0_dev = x0.to(device), y0.to(device)
        m0 = model_cls(num_clades=len(labels0), in_ch=in_ch).to(device)
        _train_phase(
            m0, x0_dev, y0_dev, counts0, beta,
            epochs=phase0_epochs, batch_size=batch_size, lr=lr, device=device,
        )
        base_tracker = StageTracker()
        _eval_phase(base_tracker, m0, phase_list[0], val_by_phase[0], labels0, set(labels0), eval_batch_size, device)
        base_state = {k: v.detach().cpu().clone() for k, v in m0.state_dict().items()}
        base_fisher = _compute_fisher_tensors(m0, x0_dev, y0_dev, batch_size, seed=seed)
        base_star = {n: p.detach().cpu().clone() for n, p in m0.named_parameters() if p.requires_grad}
        del m0, x0_dev, y0_dev

        for lam in lambdas:
            state = base_state
            fisher = base_fisher
            star = base_star
            tracker = copy.deepcopy(base_tracker)
            stage = None

            for t in range(1, len(phase_list)):
                phase = phase_list[t]
                labels = labels_per_phase[t]
                new_clades = set(labels) - set(labels_per_phase[t - 1])
                xt, yt, countst = train_by_phase[t]
                xt_dev, yt_dev = xt.to(device), yt.to(device)

                torch.manual_seed(seed + t)
                torch.cuda.manual_seed_all(seed + t)
                phase_model = model_cls(num_clades=len(labels), in_ch=in_ch).to(device)
                load_grown(phase_model, state)
                penalty = make_ewc_loss(fisher, star, lam, device) if lam > 0 else None
                _train_phase(
                    phase_model, xt_dev, yt_dev, countst, beta,
                    epochs=epochs, batch_size=batch_size, lr=lr, device=device,
                    extra_loss_fn=penalty,
                )
                stage = _eval_phase(tracker, phase_model, phase, val_by_phase[t], labels, new_clades, eval_batch_size, device)

                if t < len(phase_list) - 1:
                    new_fisher = _compute_fisher_tensors(phase_model, xt_dev, yt_dev, batch_size, seed=seed + t)
                    fisher = update_fisher(fisher, new_fisher, gamma=gamma)
                    star = {n: p.detach().cpu().clone() for n, p in phase_model.named_parameters() if p.requires_grad}
                state = {k: v.detach().cpu().clone() for k, v in phase_model.state_dict().items()}
                del phase_model, xt_dev, yt_dev

            by_lambda[lam].append(stage)
            print(
                f"  [{encoding}] seed={seed} lambda={lam:<7} -> "
                f"inc-F1 {stage['average_incremental_accuracy']:.4f}, "
                f"forgetting {stage['forgetting']:.4f}, plasticity {stage['plasticity']:.4f}",
                flush=True,
            )
        del train_by_phase

    del val_by_phase
    if device.type == "cuda":
        torch.cuda.empty_cache()

    grid = []
    for lam in lambdas:
        runs = by_lambda[lam]
        inc = [r["average_incremental_accuracy"] for r in runs]
        forg = [r["forgetting"] for r in runs]
        plast = [r["plasticity"] for r in runs]
        stab = [r["stability"] for r in runs]
        entry = {
            "ewc_lambda": lam,
            "seed_inc_f1": [round(v, 4) for v in inc],
            "mean_inc_f1": float(np.mean(inc)),
            "std_inc_f1": float(np.std(inc)),
            "mean_forgetting": float(np.mean(forg)),
            "mean_plasticity": float(np.mean(plast)),
            "mean_stability": float(np.mean(stab)),
        }
        grid.append(entry)
        print(
            f"[{encoding}] lambda={lam:<7} inc-F1 {entry['mean_inc_f1']:.4f} +/- {entry['std_inc_f1']:.4f} "
            f"(forgetting {entry['mean_forgetting']:.4f}, plasticity {entry['mean_plasticity']:.4f})",
            flush=True,
        )

    best = max(grid, key=lambda r: (r["mean_inc_f1"], -r["ewc_lambda"]))
    print(
        f"[{encoding}] chosen: ewc_lambda={best['ewc_lambda']} "
        f"(inc-F1 {best['mean_inc_f1']:.4f} +/- {best['std_inc_f1']:.4f})",
        flush=True,
    )
    return {
        "beta": beta,
        "phases": list(phase_list),
        "seeds": list(seeds),
        "grid": grid,
        "chosen": {
            "ewc_lambda": best["ewc_lambda"],
            "mean_inc_f1": best["mean_inc_f1"],
            "std_inc_f1": best["std_inc_f1"],
        },
    }


def run(
    data_dir=Path("data"),
    out=None,
    model="cnn",
    encodings=EWC_TUNE.encodings,
    lambdas=EWC_TUNE.lambdas,
    gamma=EWC_TUNE.gamma,
    seeds=EWC_TUNE.seeds,
    epochs=None,
    batch_size=None,
    lr=None,
    subset_frac=EWC_TUNE.subset_frac,
    val_frac=0.25,
    workers=EWC_TUNE.workers,
):
    """Grid-search EWC lambda per encoding with a toy model; returns and saves the report dict."""
    epochs, lr, batch_size = _resolve_hparams(model, epochs, lr, batch_size)
    if out is None:
        out = EWC_TUNE.out if model == "cnn" else EWC_TUNE.out.with_stem(f"{EWC_TUNE.out.stem}_{model}")
    else:
        out = Path(out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"device: {device}, model={model}, lambdas={list(lambdas)}, gamma={gamma}, "
        f"seeds={list(seeds)}, {epochs} epochs/phase, lr={lr}, batch_size={batch_size}, val_frac={val_frac}",
        flush=True,
    )
    report = {
        "model": model,
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "gamma": gamma,
        "subset_frac": subset_frac,
        "val_frac": val_frac,
        "seeds": list(seeds),
        "lambdas": list(lambdas),
    }
    for enc in encodings:
        report[enc] = tune_encoding(
            enc,
            Path(data_dir),
            model=model,
            lambdas=lambdas,
            gamma=gamma,
            seeds=seeds,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            subset_frac=subset_frac,
            val_frac=val_frac,
            workers=workers,
            device=device,
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}", flush=True)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description="EWC lambda grid search using a toy model")
    parser.add_argument("--model", choices=tuple(TOY_MODELS), default="cnn")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--encodings", nargs="+", default=list(EWC_TUNE.encodings))
    parser.add_argument("--lambdas", nargs="+", type=float, default=list(EWC_TUNE.lambdas))
    parser.add_argument("--gamma", type=float, default=EWC_TUNE.gamma)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(EWC_TUNE.seeds))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--subset-frac", type=float, default=EWC_TUNE.subset_frac)
    parser.add_argument("--val-frac", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=EWC_TUNE.workers)
    return parser.parse_args()


if __name__ == "__main__":
    run(**vars(parse_args()))
