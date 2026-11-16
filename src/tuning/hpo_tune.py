"""
Bayesian hyperparameter optimisation (Optuna TPE) per architecture x encoding.
"""

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hf_ckpt
import optuna
import numpy as np
import torch
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.storages import RDBStorage, RetryHeartbeatStaleTrialCallback, fail_stale_trials
from optuna.storages._rdb.models import TrialModel
from optuna.storages._rdb.storage import _create_scoped_session
from sqlalchemy import orm
from sklearn.metrics import f1_score
from torch import nn

from data.dataset import cb_weights, class_counts, label_index, load_stage, make_loader
from model import CoAtNet0, ConvNeXtT, ResNet50, SwinT, ViTS
from splitting import SEED

PHASE = "2020"
ENCODINGS = ("fcgr", "pfcgr")

MODELS = {
    "resnet50": ResNet50,
    "coatnet0": CoAtNet0,
    "swint": SwinT,
    "vits": ViTS,
    "convnextt": ConvNeXtT,
}

N_TRIALS = 30
EPOCHS = 50
# score = mean val macro-F1 of the last K epochs, prevents noise
LAST_K = 3  
SUBSET_FRAC = 1
WORKERS = 4
SEEDS = (SEED,) # one fixed seed per trial so trials differ only by their HPs

HEARTBEAT_INTERVAL = 60  # seconds between storage heartbeats
GRACE_PERIOD = 720 # a RUNNING trial silent this long is considered dead (crash/kill)
MAX_RETRY = 3 # crashed trials are re-queued this many times
CKPT_EVERY = 5 # epochs between HF checkpoint uploads (also on the last epoch)

STUDY_DB = Path("meta/hpo/hpo.db")
OUT_DIR = Path("meta")


def storage_url_str(storage_url=None):
    """The resolved storage URL for display/reporting (does not touch the DB)."""
    if not storage_url:
        return f"sqlite:///{STUDY_DB}"
    if storage_url.startswith(("postgres://", "postgresql://")):
        return storage_url.replace("postgres://", "postgresql+psycopg2://", 1).replace(
            "postgresql://", "postgresql+psycopg2://", 1
        )
    return storage_url


def build_storage(storage_url=None):
    """RDB storage (local SQLite or Neon Postgres) with heartbeats for crash recovery."""
    return RDBStorage(
        storage_url_str(storage_url),
        heartbeat_interval=HEARTBEAT_INTERVAL,
        grace_period=GRACE_PERIOD,
        heartbeat_stale_trial_callback=RetryHeartbeatStaleTrialCallback(max_retry=MAX_RETRY),
    )


def fail_orphaned_trials(study):
    """FAIL + re-queue RUNNING trials orphaned by an interrupted run.

    fail_stale_trials covers trials whose heartbeats went silent mid-training;
    a trial with zero heartbeats (killed before its first beat) is re-queued
    here. Live trials always beat the moment they start, so zero heartbeats is
    unambiguous.
    """
    fail_stale_trials(study)
    storage = study._storage
    backend = getattr(storage, "_backend", storage)  # RDBStorage behind _CachedStorage
    with _create_scoped_session(backend.scoped_session) as session:
        dead_ids = [
            trial.trial_id
            for trial in (
                session.query(TrialModel)
                .options(orm.selectinload(TrialModel.heartbeats))
                .filter(TrialModel.state == optuna.trial.TrialState.RUNNING)
                .filter(TrialModel.study_id == study._study_id)
                .all()
            )
            if len(trial.heartbeats) == 0
        ]
    for trial_id in dead_ids:
        trial = storage.get_trial(trial_id)
        storage.set_trial_state_values(trial_id, state=optuna.trial.TrialState.FAIL)
        study.add_trial(
            optuna.trial.create_trial(
                state=optuna.trial.TrialState.WAITING, params=trial.params, distributions=trial.distributions
            )
        )
        print(f"  re-queued orphaned trial {trial.number} (no heartbeat since {trial.datetime_start})", flush=True)


def chosen_beta(encoding):
    """CB beta frozen by the cb step (meta/cb_tune.json), or 0 for plain CE."""
    path = Path("meta/cb_tune.json")
    if path.exists():
        report = json.loads(path.read_text())
        if encoding in report:
            return report[encoding]["chosen"]["beta"]
    return 0.0


def predict(model, loader):
    model.eval()
    device = next(model.parameters()).device
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(model(x.to(device)).argmax(1).cpu())
            targets.append(y)
    return torch.cat(targets).numpy(), torch.cat(preds).numpy()


def evaluate(model, loader):
    targets, preds = predict(model, loader)
    return f1_score(targets, preds, average="macro", zero_division=0)


def train_eval(model_name, encoding, train_ds, val_ds, num_clades, beta, hp, seed, trial, hf_repo=None, ckpt_every=CKPT_EVERY, ckpt_dir=None):
    """Train one trial's config; per-epoch pruning; returns (per-epoch val macro-F1s, model)."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    positional = encoding == "pfcgr"
    model = MODELS[model_name](num_classes=num_clades, positional=positional).to(device)
    weights = torch.as_tensor(cb_weights(class_counts(train_ds, num_clades), beta), dtype=torch.float32)
    loss = nn.CrossEntropyLoss(weight=weights).to(device)
    train_loader = make_loader(train_ds, hp["batch_size"], shuffle=True, workers=WORKERS, seed=seed)
    val_loader = make_loader(val_ds, hp["batch_size"], workers=WORKERS)

    lr, wd = hp["lr"], hp["weight_decay"]
    if hp["optimizer"] == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=0.9)
    elif hp["optimizer"] == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        if hp["scheduler"] == "cosine"
        else None
    )
    f1s, start_epoch = [], 1

    if hf_repo:
        try:
            ckpt = hf_ckpt.load(hf_repo, f"hpo/{model_name}_{encoding}/resume.pt", local_dir=ckpt_dir)
        except Exception as e:
            ckpt = None
            print(f"  warning: HF checkpoint download failed ({e}); starting fresh", flush=True)
        identity = (ckpt["model"], ckpt["encoding"], ckpt["hp"], ckpt["seed"], ckpt["num_classes"]) if ckpt else None
        if identity == (model_name, encoding, hp, seed, num_clades):
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            if scheduler is not None and ckpt["scheduler_state"] is not None:
                scheduler.load_state_dict(ckpt["scheduler_state"])
            start_epoch = ckpt["epoch"] + 1
            f1s = list(ckpt["f1s"])
            print(f"  resumed trial from HF checkpoint at epoch {ckpt['epoch']}", flush=True)
        elif ckpt:
            print("  HF checkpoint is from a different trial config, starting fresh", flush=True)

    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss(model(x), y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        f1 = evaluate(model, val_loader)
        f1s.append(f1)
        trial.report(float(np.mean(f1s[-LAST_K:])), epoch)
        if trial.should_prune():
            raise optuna.TrialPruned(f"pruned at epoch {epoch}/{EPOCHS} (val macro-F1 {f1:.4f})")
        if hf_repo and (epoch % ckpt_every == 0 or epoch == EPOCHS):
            hf_ckpt.save(
                hf_repo,
                f"hpo/{model_name}_{encoding}/resume.pt",
                {
                    "model": model_name, "encoding": encoding, "phase": PHASE, "seed": seed,
                    "num_classes": num_clades, "hp": hp, "epoch": epoch, "f1s": f1s,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict() if scheduler else None,
                },
                local_dir=ckpt_dir,
            )

    return f1s, model


def tune_pair(model_name, encoding, data_dir, n_trials, storage_url=None, out_dir=OUT_DIR, hf_repo=None, ckpt_every=CKPT_EVERY):
    """Run (or resume) one (model, encoding) study; returns the winner's value and params."""
    print(f"[{model_name}/{encoding}] loading {PHASE} stage ...", flush=True)
    beta = chosen_beta(encoding)
    print(f"  CB beta {beta} (from meta/cb_tune.json)" if beta else "  unweighted cross-entropy", flush=True)
    labels = label_index(data_dir, [PHASE])
    train_ds = load_stage(data_dir, PHASE, "train", encoding, labels, frac=SUBSET_FRAC, seed=SEED)
    val_ds = load_stage(data_dir, PHASE, "val", encoding, labels, seed=SEED)
    print(f"  {len(train_ds):,} train / {len(val_ds):,} val, {len(labels)} clades", flush=True)

    best_holder = {}
    ckpt_dir = Path(out_dir) / "ckpts"

    def objective(trial):
        # study.optimize calls objective(trial); the rest (model, datasets,
        # beta, best_holder, hf_repo) is bound by closure
        hp = {
            "lr": trial.suggest_float("lr", 1e-5, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", (64, 128, 256, 512)),
            "optimizer": trial.suggest_categorical("optimizer", ("adam", "adamw", "sgd")),
            "scheduler": trial.suggest_categorical("scheduler", ("cosine", "none")),
        }
        f1s, model = train_eval(
            model_name, encoding, train_ds, val_ds, len(labels), beta, hp, SEEDS[0], trial, hf_repo, ckpt_every, ckpt_dir
        )
        value = float(np.mean(f1s[-LAST_K:]))
        if value > best_holder.get("value", -1.0):
            best_holder["value"] = value
            best_holder["params"] = trial.params
            best_holder["state_dict"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if hf_repo:
                hf_ckpt.save(
                    hf_repo,
                    f"hpo/{model_name}_{encoding}/best.pt",
                    {
                        "model": model_name, "encoding": encoding, "phase": PHASE,
                        "num_classes": len(labels), "positional": encoding == "pfcgr",
                        "params": trial.params, "val_macro_f1": value,
                        "state_dict": best_holder["state_dict"],
                    },
                    local_dir=ckpt_dir,
                )
        return value

    if hf_repo and not os.environ.get("HF_TOKEN"):
        print("  warning: HF checkpointing enabled but HF_TOKEN is not set; uploads will fail", flush=True)

    study = optuna.create_study(
        study_name=f"{model_name}_{encoding}_{PHASE}",
        storage=build_storage(storage_url),
        sampler=TPESampler(seed=SEED),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=3),
        direction="maximize",
        load_if_exists=True,
    )
    fail_orphaned_trials(study)
    usable = [
        t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    ]
    remaining = max(0, n_trials - len(usable))
    print(
        f"  resuming: {len(usable)} usable / {len(study.trials)} total trials in the storage, running {remaining} more",
        flush=True,
    )
    if remaining:
        study.optimize(
            objective,
            n_trials=remaining,
            gc_after_trial=True,
            callbacks=[lambda *_: torch.cuda.empty_cache()],
        )

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise RuntimeError(
            f"{model_name}/{encoding}: no completed trials in the storage; "
            "raise --trials or rerun with less aggressive pruning"
        )
    best = study.best_trial
    print(
        f"[{model_name}/{encoding}] best: {best.value:.4f} val macro-F1 with {best.params}",
        flush=True,
    )
    # new trials ran -> save the tracked best state dict; a pure resume only
    # references the checkpoint the original run already wrote
    ckpt = out_dir / "weights" / f"{model_name}_{encoding}.pt"
    if best_holder.get("state_dict") is not None:
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model_name,
                "encoding": encoding,
                "phase": PHASE,
                "num_classes": len(labels),
                "positional": encoding == "pfcgr",
                "params": best.params,
                "val_macro_f1": best.value,
                "state_dict": best_holder["state_dict"],
            },
            ckpt,
        )
        print(f"  best weights -> {ckpt}", flush=True)
    if not ckpt.exists():
        ckpt = None
    return {
        "value": best.value,
        "params": best.params,
    }


def run(data_dir=Path("data"), models=None, encodings=None, trials=N_TRIALS, storage_url=None, out_dir=OUT_DIR, hf_repo=None, ckpt_every=CKPT_EVERY):
    """Bayesian HPO per model x encoding; resumes from the shared storage.

    Writes meta/hpo_{model}.json (winning value + params, after each encoding
    finishes so a crash keeps what is already recorded). With hf_repo (arg or
    HF_REPO_ID env), trial weights are checkpointed to the HF Hub every
    CKPT_EVERY epochs and resumed from there on restart.
    """
    hf_repo = hf_ckpt.resolve(hf_repo)
    if hf_repo:
        hf_ckpt.ensure_repo(hf_repo)
    model_names = tuple(MODELS) if models is None else tuple(models)
    encoding_names = ENCODINGS if encodings is None else tuple(encodings)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    url = storage_url_str(storage_url)
    print(
        f"device: {device}, models {model_names}, encodings {encoding_names}, "
        f"TPE sampler, {trials} trials x {EPOCHS} epochs, subset frac {SUBSET_FRAC}, "
        f"storage {url}" + (f", HF checkpoints {hf_repo}" if hf_repo else ""),
        flush=True,
    )
    reports = {}
    for model_name in model_names:
        model_report = {}
        for encoding in encoding_names:
            model_report[encoding] = tune_pair(
                model_name, encoding, data_dir, trials, storage_url, out_dir, hf_repo, ckpt_every
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"hpo_{model_name}.json"
            path.write_text(json.dumps(model_report, indent=2))
            if hf_repo:
                hf_ckpt.save_json(hf_repo, f"hpo_param/hpo_{model_name}.json", model_report)
        reports[model_name] = model_report
        print(f"wrote {path}", flush=True)
    for model_name, model_report in reports.items():
        for encoding, best in model_report.items():
            print(f"{model_name}/{encoding}: {best['value']:.4f} val macro-F1 with {best['params']}", flush=True)
    return reports


def parse_args():
    parser = argparse.ArgumentParser(description="Optuna Bayesian HPO per architecture x encoding")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=None, help="architectures to tune (default: all)")
    parser.add_argument("--encodings", nargs="+", choices=ENCODINGS, default=None, help="encodings to tune (default: both)")
    parser.add_argument("--trials", type=int, default=N_TRIALS, help="trials per (model, encoding) pair")
    parser.add_argument(
        "--storage-url",
        default=None,
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="directory for the per-model hpo_{model}.json reports")
    parser.add_argument(
        "--hf-repo",
        default=None,
        help="HF model repo (e.g. <user>/fcgr-ckpt) for mid-trial weight checkpoints; "
        "auth via HF_TOKEN, also settable through HF_REPO_ID (default: disabled)",
    )
    parser.add_argument("--ckpt-every", type=int, default=CKPT_EVERY, help="epochs between HF checkpoint uploads")
    parser.add_argument("--reset", action="store_true", help="delete the local study database and start fresh (does not reset a Neon storage)")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    if args.reset and STUDY_DB.exists():
        STUDY_DB.unlink()
    run(args.data_dir, args.models, args.encodings, args.trials, args.storage_url, args.out_dir, args.hf_repo, args.ckpt_every)