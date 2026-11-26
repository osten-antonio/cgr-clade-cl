"""Continual training through the yearly phases (§4.6).

One model is carried from phase to phase; its classifier head grows for clades that
enter at each phase. Two independent strategies:

    finetune  train on the current phase only (lower bound)
    replay    current phase + a class-balanced random buffer of real earlier images

After every phase the model is scored on the test splits of all phases so far,
restricted to the clades seen so far (StageTracker: average incremental macro-F1,
forgetting, plasticity, stability, per-clade recall).
"""

import argparse
import copy
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlflow
import numpy as np
import torch
from mlflow.tracking import MlflowClient
from torch.utils.data import ConcatDataset

import hf_ckpt
from config import CONTINUAL, ENCODINGS
from data import joint_dataset, label_index, load_stage, make_loader, phases
from monitor import tracking
from monitor.metrics import StageTracker
from training.common import MODELS, train_eval
from training.joint import chosen_beta, device_for, load_hpo

STRATEGIES = ("finetune", "replay")


def arrival_labels(data_dir, phase_list):
    """Clade -> index per phase, numbered in order of first appearance so old indices never move."""
    labels, per_phase = {}, []
    for t in range(len(phase_list)):
        for clade in sorted(set(label_index(data_dir, phase_list[: t + 1])) - set(labels)):
            labels[clade] = len(labels)
        per_phase.append(dict(labels))
    return per_phase


def subset(ds, idx):
    """Copy of a CladeDataset keeping positions `idx` of its rows (no image copies)."""
    out = copy.copy(ds)
    out.rows, out.y = ds.rows[idx], ds.y[idx]
    return out


def update_buffer(buffer, train_ds, size, num_seen, rng, seen):
    """Class-balanced random buffer: per clade, a uniform sample of every train image seen so far.

    Every seen clade gets size // num_seen slots (iCaRL budget; the remainder and slots of clades
    with fewer images stay empty). The old buffer is a uniform sample of a clade's `seen[clade]`
    earlier images, so a hypergeometric draw decides how many slots go to old vs. new images,
    which keeps the result uniform over all phases (reservoir sampling, Chaudhry et al. 2019).
    `seen` (clade index -> earlier train images) is updated in place.
    """
    per_clade = size // num_seen
    keep_old, keep_new = [[] for _ in buffer], []
    for clade in np.unique(np.concatenate([s.y for s in [*buffer, train_ds]])):
        old = [(k, i) for k, s in enumerate(buffer) for i in np.flatnonzero(s.y == clade)]
        new = np.flatnonzero(train_ds.y == clade)
        prev = seen.get(clade, 0)
        n = min(per_clade, prev + len(new))
        n_old = int(rng.hypergeometric(prev, len(new), n)) if n else 0
        assert n_old <= len(old), "old buffer smaller than its share"  # holds because per_clade never grows
        for j in rng.choice(len(old), n_old, replace=False):
            k, i = old[j]
            keep_old[k].append(i)
        keep_new.extend(rng.choice(new, n - n_old, replace=False))
        seen[clade] = prev + len(new)
    pairs = [*zip(buffer, keep_old), (train_ds, keep_new)]
    return [subset(s, np.sort(np.asarray(ix, dtype=np.int64))) for s, ix in pairs if ix]


def _mlflow_run(client, experiment_id, job, run_id):
    """Reuse the run of an interrupted job when the server still has it, else start a new one."""
    if client is None:
        return None
    if run_id:
        try:
            client.get_run(run_id)
            return run_id
        except Exception as e:  # noqa: BLE001  (any server/lookup failure: just start a new run)
            print(f"  MLflow run {run_id} not found ({e}); starting a new run", flush=True)
    run = client.create_run(
        experiment_id,
        run_name=f"{job['strategy']}_{job['model']}_{job['encoding']}",
        tags={"model": job["model"], "encoding": job["encoding"], "strategy": job["strategy"], "dataset": "continual"},
    )
    params = {
        "strategy": job["strategy"], "model": job["model"], "encoding": job["encoding"],
        "epochs_per_phase": job["epochs"], "buffer_size": job["buffer_size"], "seed": job["seed"],
        "beta": job["beta"], "subset_frac": job["subset_frac"], "phases": ",".join(job["phases"]),
        **{f"hp.{key}": value for key, value in job["hp"].items()},
    }
    for key, value in params.items():
        client.log_param(run.info.run_id, key, value)
    return run.info.run_id


def run_job(job, client=None, experiment_id=None):
    """Carry one model through every phase with one strategy; returns the report dict."""
    strategy, model_name, encoding = job["strategy"], job["model"], job["encoding"]
    data_dir, phase_list, epochs = job["data_dir"], job["phases"], job["epochs"]
    hp, workers = job["hp"], job["workers"]
    tag = f"{strategy}/{model_name}/{encoding}"
    prefix = f"continual/{strategy}/{model_name}_{encoding}"
    labels_per_phase = arrival_labels(data_dir, phase_list)
    identity = (
        strategy, model_name, encoding, hp, job["seed"], epochs, job["buffer_size"],
        job["beta"], job["subset_frac"], tuple(phase_list),
    )

    tracker, history, done, state, run_id = StageTracker(), [], -1, None, None
    saved = hf_ckpt.load(job["hf_repo"], f"{prefix}/stage.pt", local_dir=job["ckpt_dir"])
    if saved and saved["identity"] == identity:
        done, state, history, run_id = saved["stage"], saved["model_state"], saved["history"], saved["run_id"]
        tracker.updates, tracker.best_macro_f1 = saved["updates"], saved["best"]
        print(f"[{tag}] resuming after phase {phase_list[done]}", flush=True)
    run_id = _mlflow_run(client, experiment_id, job, run_id)

    rng = np.random.default_rng(job["seed"])
    buffer, seen = [], {}
    for t, phase in enumerate(phase_list):
        labels = labels_per_phase[t]
        new = set(labels) - set(labels_per_phase[t - 1] if t else ())
        train_t = load_stage(data_dir, phase, "train", encoding, labels, frac=job["subset_frac"], seed=job["seed"])
        if t <= done:  # finished before a restart: only replay the (deterministic) buffer sampling
            if strategy == "replay":
                buffer = update_buffer(buffer, train_t, job["buffer_size"], len(labels), rng, seen)
            continue

        parts = [train_t, *buffer]
        val_ds, _ = joint_dataset(data_dir, encoding, "val", labels, phase_list=phase_list[: t + 1])
        print(
            f"[{tag}] phase {phase}: {len(labels)} clades ({len(new)} new), "
            f"{len(train_t):,} train + {sum(map(len, buffer)):,} replay images",
            flush=True,
        )

        def report(epoch, metrics, t=t):
            if client is not None:
                step = t * epochs + epoch
                client.log_metric(run_id, "train.loss", metrics["loss"], step=step)
                client.log_metric(run_id, "val.macro_f1", metrics["f1"], step=step)
                client.log_metric(run_id, "lr", metrics["lr"], step=step)

        f1s, model = train_eval(
            model_name, encoding, ConcatDataset(parts), parts, val_ds, len(labels), job["beta"], hp,
            seed=job["seed"], epochs=epochs, last_k=job["last_k"], workers=workers, device=job["device"],
            ckpt_every=job["ckpt_every"], resume_path=f"{prefix}/resume.pt", hf_repo=job["hf_repo"],
            ckpt_dir=job["ckpt_dir"], identity_extra=identity[:1] + (phase,) + identity[5:],
            report=report, init_state=state,
        )

        loaders = {
            p: make_loader(load_stage(data_dir, p, "test", encoding, labels), hp["batch_size"], workers=workers)
            for p in phase_list[: t + 1]
        }
        tracker.labels = labels
        stage = tracker.update(model, phase, loaders, seen=set(labels.values()), new={labels[c] for c in new})
        history.append({"phase": phase, "num_classes": len(labels), "new_clades": sorted(new), "val_macro_f1": f1s})
        print(
            f"[{tag}] after {phase}: incremental macro-F1 {stage['average_incremental_accuracy']:.4f}, "
            f"forgetting {stage['forgetting']:.4f}, plasticity {stage['plasticity']:.4f}, "
            f"stability {stage['stability']:.4f}",
            flush=True,
        )
        if client is not None:
            step = (t + 1) * epochs
            for key in ("average_incremental_accuracy", "forgetting", "plasticity", "stability"):
                client.log_metric(run_id, f"stage.{key}", stage[key], step=step)
            for p, m in stage["per_stage"].items():
                client.log_metric(run_id, f"test.{p}.macro_f1", m["macro_f1"], step=step)

        if strategy == "replay":
            buffer = update_buffer(buffer, train_t, job["buffer_size"], len(labels), rng, seen)
        state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        del model  # free GPU memory before the next phase builds its model
        hf_ckpt.save(
            job["hf_repo"], f"{prefix}/stage.pt",
            {
                "identity": identity, "stage": t, "model_state": state, "history": history,
                "updates": tracker.updates, "best": tracker.best_macro_f1, "run_id": run_id,
            },
            local_dir=job["ckpt_dir"],
        )

    weights = Path(job["weights_dir"]) / f"continual_{strategy}_{model_name}_{encoding}.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model_name, "encoding": encoding, "strategy": strategy, "phases": list(phase_list),
            "labels": labels_per_phase[-1], "positional": encoding == "pfcgr", "state_dict": state,
        },
        weights,
    )
    result = {
        "strategy": strategy, "model": model_name, "encoding": encoding, "params": hp, "beta": job["beta"],
        "epochs_per_phase": epochs, "buffer_size": job["buffer_size"] if strategy == "replay" else 0,
        "seed": job["seed"], "phases": list(phase_list), "labels": labels_per_phase[-1],
        "history": history, "stages": tracker.updates, "weights": str(weights),
    }
    path = Path(job["reports_dir"]) / f"continual_{strategy}_{model_name}_{encoding}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    if job["hf_repo"]:
        hf_ckpt.save_json(job["hf_repo"], f"continual/{path.name}", result)
    if client is not None:
        client.log_dict(run_id, result, "report.json")
        client.set_terminated(run_id)
    print(f"[{tag}] wrote {path}", flush=True)
    return result


def run(
    strategies=CONTINUAL.strategies,
    models=None,
    encodings=None,
    data_dir=Path("data"),
    epochs=CONTINUAL.epochs,
    last_k=CONTINUAL.last_k,
    buffer_size=CONTINUAL.buffer_size,
    subset_frac=CONTINUAL.subset_frac,
    seed=CONTINUAL.seed,
    workers=CONTINUAL.workers,
    ckpt_every=CONTINUAL.ckpt_every,
    devices=None,
    hf_repo=None,
    mlflow_uri=None,
    mlflow_artifact_root=None,
    experiment=CONTINUAL.mlflow_experiment,
    hpo_dir=CONTINUAL.hpo_dir,
    reports_dir=CONTINUAL.reports_dir,
    weights_dir=CONTINUAL.weights_dir,
    ckpt_dir=CONTINUAL.ckpt_dir,
):
    """Run every strategy x model x encoding as an independent job, one after another."""
    phase_list = phases(data_dir)
    if not phase_list:
        raise FileNotFoundError(f"no phase manifests in {Path(data_dir) / 'stages'}; run the split step first")
    model_names = (
        tuple(m for m in MODELS if (Path(hpo_dir) / f"hpo_{m}.json").exists()) if models is None else tuple(models)
    )
    encoding_names = tuple(ENCODINGS) if encodings is None else tuple(encodings)

    hf_repo = hf_ckpt.resolve(hf_repo)
    if hf_repo:
        hf_ckpt.ensure_repo(hf_repo)
        if not os.environ.get("HF_TOKEN"):
            print("  warning: HF checkpointing enabled but HF_TOKEN is not set; uploads will fail", flush=True)
    try:
        uri = tracking.configure(mlflow_uri, experiment=experiment, artifact_location=mlflow_artifact_root)
        experiment_id = mlflow.get_experiment_by_name(experiment).experiment_id
        client = MlflowClient()
    except Exception as e:
        print(f"  warning: MLflow disabled ({e}); set --mlflow-uri or MLFLOW_TRACKING_URI", flush=True)
        uri, experiment_id, client = None, None, None
    if torch.cuda.is_available() and devices is None:
        devices = tuple(range(torch.cuda.device_count()))
    device = device_for(devices)
    print(
        f"device: {device}, strategies {list(strategies)}, models {list(model_names)}, "
        f"encodings {list(encoding_names)}, phases {phase_list}, {epochs} epochs/phase, MLflow {uri}",
        flush=True,
    )

    results = []
    for strategy in strategies:
        for model_name in model_names:
            hpo = load_hpo(model_name, hpo_dir)
            for encoding in encoding_names:
                job = {
                    "strategy": strategy, "model": model_name, "encoding": encoding,
                    "hp": hpo[encoding]["params"], "beta": chosen_beta(encoding),
                    "data_dir": Path(data_dir), "phases": tuple(phase_list), "epochs": int(epochs),
                    "last_k": max(1, int(last_k)), "buffer_size": int(buffer_size),
                    "subset_frac": float(subset_frac), "seed": int(seed), "workers": int(workers),
                    "ckpt_every": max(1, int(ckpt_every)), "device": device, "hf_repo": hf_repo,
                    "reports_dir": Path(reports_dir), "weights_dir": Path(weights_dir), "ckpt_dir": Path(ckpt_dir),
                }
                results.append(run_job(job, client, experiment_id))
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Continual training (fine-tuning / replay) with the winning HPO configs")
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(CONTINUAL.strategies))
    parser.add_argument("--models", nargs="+", choices=MODELS, help="architectures (default: every hpo_{model}.json)")
    parser.add_argument("--encodings", nargs="+", choices=ENCODINGS, help="encodings to train (default: both)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--hpo-dir", type=Path, default=CONTINUAL.hpo_dir, help="directory with hpo_{model}.json")
    parser.add_argument("--reports-dir", type=Path, default=CONTINUAL.reports_dir)
    parser.add_argument("--weights-dir", type=Path, default=CONTINUAL.weights_dir)
    parser.add_argument("--ckpt-dir", type=Path, default=CONTINUAL.ckpt_dir, help="local mirror of HF checkpoints")
    parser.add_argument("--epochs", type=int, default=CONTINUAL.epochs, help="epochs per phase")
    parser.add_argument("--buffer-size", type=int, default=CONTINUAL.buffer_size, help="replay images in total")
    parser.add_argument("--subset-frac", type=float, default=CONTINUAL.subset_frac)
    parser.add_argument("--seed", type=int, default=CONTINUAL.seed)
    parser.add_argument("--workers", type=int, default=CONTINUAL.workers, help="DataLoader workers")
    parser.add_argument("--ckpt-every", type=int, default=CONTINUAL.ckpt_every, help="epochs between checkpoints")
    parser.add_argument("--devices", nargs="+", type=int, help="CUDA device ids; the first is used")
    parser.add_argument("--hf-repo", help="HF model repo for checkpoints (HF_TOKEN / HF_REPO_ID; default: disabled)")
    parser.add_argument("--mlflow-uri", help="MLflow tracking URI (default: MLFLOW_TRACKING_URI, DB_URL, or local)")
    parser.add_argument("--mlflow-artifact-root", help="artifact root for a new experiment, e.g. s3://bucket/prefix")
    parser.add_argument("--experiment", default=CONTINUAL.mlflow_experiment, help="MLflow experiment name")
    return parser.parse_args()


run_continual_training = run

if __name__ == "__main__":
    run(**vars(parse_args()))
