"""LwF lambda grid search across continual phases using ToyCNN / ToyViT.

Trains phase 0 once per seed, then branches from that checkpoint across all
candidate `lwf_lambda` values through the remaining phases. Ranks candidates by
final average incremental macro-F1 (mean across seeds) and writes a JSON report
(meta/lwf_tune.json).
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

from config import LWF_TUNE, SEED
from data import cb_weights, phases
from monitor import StageTracker
from training.common import chosen_beta, load_grown
from training.continual import arrival_labels
from tuning.ewc_tune import _eval_phase, _load_train_tensors, _load_val_tensors
from tuning.toy_model import TOY_MODELS


def _predict_logits(model, x_tr, batch_size, device):
    """Run deterministic eval-mode inference over `x_tr`, returning float32 logits on `device`."""
    was_training = model.training
    model.eval()
    chunks = []
    try:
        with torch.no_grad():
            for i in range(0, len(x_tr), batch_size):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(x_tr[i : i + batch_size])
                chunks.append(logits.float())
    finally:
        model.train(was_training)
    return torch.cat(chunks, dim=0) if chunks else torch.empty(0, 0, device=device)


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
    teacher_logits=None,
    lwf_lambda=0.0,
    lwf_temp=2.0,
):
    """Train `model` for `epochs` on device-resident `(x_tr, y_tr)` with CB CE + optional LwF KD."""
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
                logits = model(x_tr[idx])
                loss = criterion(logits, y_tr[idx])
            if teacher_logits is not None and lwf_lambda > 0:
                n_old = teacher_logits.shape[1]
                log_p = F.log_softmax(logits[:, :n_old].float() / lwf_temp, dim=1)
                q = F.softmax(teacher_logits[idx].float() / lwf_temp, dim=1)
                kd = F.kl_div(log_p, q, reduction="batchmean") * (lwf_temp ** 2)
                loss = loss + lwf_lambda * kd
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()


def _resolve_hparams(model, epochs, lr, batch_size):
    """Resolve model-specific defaults when training hyperparameters are omitted."""
    defaults = (15, 1e-3, 64) if model == "vit" else (LWF_TUNE.epochs, LWF_TUNE.lr, LWF_TUNE.batch_size)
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
    lambdas=LWF_TUNE.lambdas,
    temp=LWF_TUNE.temp,
    seeds=LWF_TUNE.seeds,
    epochs=None,
    batch_size=None,
    lr=None,
    subset_frac=LWF_TUNE.subset_frac,
    val_frac=0.25,
    workers=LWF_TUNE.workers,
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
        raise ValueError(f"need at least 2 phases for LwF tuning, found {phase_list}")
    labels_per_phase = arrival_labels(data_dir, phase_list)
    beta = chosen_beta(encoding)
    in_ch = 5 if encoding == "pfcgr" else 1

    print(
        f"[{encoding}] model={model}, phases={phase_list}, beta={beta}, temp={temp}, "
        f"lambdas={list(lambdas)}, seeds={list(seeds)}",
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
        del m0, x0_dev, y0_dev

        for lam in lambdas:
            state = base_state
            tracker = copy.deepcopy(base_tracker)
            stage = None

            for t in range(1, len(phase_list)):
                phase = phase_list[t]
                labels = labels_per_phase[t]
                new_clades = set(labels) - set(labels_per_phase[t - 1])
                xt, yt, countst = train_by_phase[t]
                xt_dev, yt_dev = xt.to(device), yt.to(device)

                if lam > 0:
                    teacher = model_cls(num_clades=len(labels_per_phase[t - 1]), in_ch=in_ch).to(device)
                    teacher.load_state_dict(state)
                    teacher_logits = _predict_logits(teacher, xt_dev, eval_batch_size, device)
                    del teacher
                else:
                    teacher_logits = None

                torch.manual_seed(seed + t)
                torch.cuda.manual_seed_all(seed + t)
                phase_model = model_cls(num_clades=len(labels), in_ch=in_ch).to(device)
                load_grown(phase_model, state)
                _train_phase(
                    phase_model, xt_dev, yt_dev, countst, beta,
                    epochs=epochs, batch_size=batch_size, lr=lr, device=device,
                    teacher_logits=teacher_logits, lwf_lambda=lam, lwf_temp=temp,
                )
                stage = _eval_phase(tracker, phase_model, phase, val_by_phase[t], labels, new_clades, eval_batch_size, device)
                state = {k: v.detach().cpu().clone() for k, v in phase_model.state_dict().items()}
                del phase_model, xt_dev, yt_dev, teacher_logits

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
            "lwf_lambda": lam,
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

    best = max(grid, key=lambda r: (r["mean_inc_f1"], -r["lwf_lambda"]))
    print(
        f"[{encoding}] chosen: lwf_lambda={best['lwf_lambda']} "
        f"(inc-F1 {best['mean_inc_f1']:.4f} +/- {best['std_inc_f1']:.4f})",
        flush=True,
    )
    return {
        "beta": beta,
        "temp": temp,
        "phases": list(phase_list),
        "seeds": list(seeds),
        "grid": grid,
        "chosen": {
            "lwf_lambda": best["lwf_lambda"],
            "mean_inc_f1": best["mean_inc_f1"],
            "std_inc_f1": best["std_inc_f1"],
        },
    }


def run(
    data_dir=Path("data"),
    out=None,
    model="cnn",
    encodings=LWF_TUNE.encodings,
    lambdas=LWF_TUNE.lambdas,
    temp=LWF_TUNE.temp,
    seeds=LWF_TUNE.seeds,
    epochs=None,
    batch_size=None,
    lr=None,
    subset_frac=LWF_TUNE.subset_frac,
    val_frac=0.25,
    workers=LWF_TUNE.workers,
):
    """Grid-search LwF lambda per encoding with a toy model; returns and saves the report dict."""
    epochs, lr, batch_size = _resolve_hparams(model, epochs, lr, batch_size)
    if out is None:
        out = LWF_TUNE.out if model == "cnn" else LWF_TUNE.out.with_stem(f"{LWF_TUNE.out.stem}_{model}")
    else:
        out = Path(out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"device: {device}, model={model}, lambdas={list(lambdas)}, temp={temp}, "
        f"seeds={list(seeds)}, {epochs} epochs/phase, lr={lr}, batch_size={batch_size}, val_frac={val_frac}",
        flush=True,
    )
    report = {
        "model": model,
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "temp": temp,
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
            temp=temp,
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
    parser = argparse.ArgumentParser(description="LwF lambda grid search using a toy model")
    parser.add_argument("--model", choices=tuple(TOY_MODELS), default="cnn")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--encodings", nargs="+", default=list(LWF_TUNE.encodings))
    parser.add_argument("--lambdas", nargs="+", type=float, default=list(LWF_TUNE.lambdas))
    parser.add_argument("--temp", type=float, default=LWF_TUNE.temp)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(LWF_TUNE.seeds))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--subset-frac", type=float, default=LWF_TUNE.subset_frac)
    parser.add_argument("--val-frac", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=LWF_TUNE.workers)
    return parser.parse_args()


if __name__ == "__main__":
    run(**vars(parse_args()))
