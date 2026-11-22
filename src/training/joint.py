"""Joint training on all phases at once, using the winning HPO configs."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlflow
import numpy as np
import torch
from mlflow.tracking import MlflowClient

import hf_ckpt
from config import CB, ENCODINGS, JOINT, SEED
from data import joint_dataset, label_index, make_loader, phases
from monitor import tracking
from monitor.metrics import classification_metrics, predict
from training.common import MODELS, Trainer


def chosen_beta(encoding):
    """CB beta frozen by the cb step (CB.out), or 0 for plain CE."""
    path = CB.out
    if path.exists():
        report = json.loads(path.read_text())
        if encoding in report:
            return report[encoding]["chosen"]["beta"]
    return 0.0


def load_hpo(model_name, hpo_dir=JOINT.hpo_dir):
    """Winning params/value for one architecture from meta/hpo_{model}.json."""
    path = Path(hpo_dir) / f"hpo_{model_name}.json"
    report = json.loads(path.read_text())
    if not isinstance(report, dict):
        raise TypeError(f"{path}: expected a JSON object keyed by encoding")
    return report


def device_for(devices):
    """First visible CUDA device, or CPU."""
    return torch.device(f"cuda:{devices[0]}") if devices else torch.device("cpu")


def evaluate_split(model, job, parts):
    """Per-phase and overall classification metrics over already-loaded stage datasets."""
    per_phase, all_targets, all_preds = {}, [], []
    for part in parts:
        loader = make_loader(part, job["hp"]["batch_size"], workers=job["workers"])
        targets, preds = predict(model, loader)
        per_phase[part.stage.phase] = classification_metrics(targets, preds, job["labels"])
        all_targets.append(targets)
        all_preds.append(preds)
    overall = classification_metrics(np.concatenate(all_targets), np.concatenate(all_preds), job["labels"])
    return per_phase, overall


def _params(job):
    return {
        "model": job["model"],
        "encoding": job["encoding"],
        "phases": ",".join(job["phases"]),
        "epochs": job["epochs"],
        "seed": job["seed"],
        "beta": job["beta"],
        "subset_frac": job["subset_frac"],
        "hpo_value": job["hpo_value"],
        **{f"hp.{key}": value for key, value in job["hp"].items()},
    }


def _log(client, run_id, metrics, step):
    if client is None:
        return
    for key, value in metrics.items():
        client.log_metric(run_id, key, value, step=step)


def finalize_model(job, trainer, data, client):
    """Evaluate, save weights/checkpoints and log the final report for one model."""
    model_name, encoding = job["model"], job["encoding"]
    _, _, val_ds, val_parts, test_parts = data
    value = float(np.mean(trainer.f1s[-job["last_k"]:]))
    val_per_phase, val = evaluate_split(trainer.model, job, val_parts)
    test_per_phase, test = evaluate_split(trainer.model, job, test_parts)

    weights = Path(job["weights_dir"]) / f"joint_{model_name}_{encoding}.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {key: value.detach().cpu().clone() for key, value in trainer.model.state_dict().items()}
    torch.save(
        {
            "model": model_name, "encoding": encoding, "phases": list(job["phases"]),
            "num_classes": len(job["labels"]), "positional": encoding == "pfcgr",
            "params": job["hp"], "hpo_value": job["hpo_value"], "beta": job["beta"],
            "val_macro_f1": value, "state_dict": state_dict,
        },
        weights,
    )
    hf_ckpt.save(
        job["hf_repo"],
        f"joint/{model_name}_{encoding}/best.pt",
        {
            "model": model_name, "encoding": encoding, "phases": list(job["phases"]),
            "num_classes": len(job["labels"]), "hp": job["hp"], "beta": job["beta"],
            "val_macro_f1": value, "state_dict": state_dict,
        },
        local_dir=job["ckpt_dir"],
    )

    report = {
        "model": model_name,
        "encoding": encoding,
        "params": job["hp"],
        "hpo_value": job["hpo_value"],
        "beta": job["beta"],
        "epochs": job["epochs"],
        "seed": job["seed"],
        "num_classes": len(job["labels"]),
        "phases": list(job["phases"]),
        "n_train": int(job.get("n_train", 0)),
        "n_val": len(val_ds),
        "val_macro_f1": value,
        "history": [float(f1) for f1 in trainer.f1s],
        "val": {"overall": val, "per_phase": val_per_phase},
        "test": {"overall": test, "per_phase": test_per_phase},
        "weights": str(weights),
    }
    if client is not None and job.get("run_id"):
        client.log_dict(job["run_id"], report, "report.json")
        _log(
            client, job["run_id"],
            {
                "val.macro_f1": val["macro_f1"],
                "test.macro_f1": test["macro_f1"],
                "test.balanced_accuracy": test["balanced_accuracy"],
                **{f"test.{phase}.macro_f1": m["macro_f1"] for phase, m in test_per_phase.items()},
            },
            step=job["epochs"],
        )
    print(
        f"[{model_name}/{encoding}] val macro-F1 {value:.4f}, test macro-F1 {test['macro_f1']:.4f}; "
        f"weights -> {weights}",
        flush=True,
    )
    return report


def write_reports(results, reports_dir, hf_repo):
    """Write one meta/joint/joint_{model}.json per architecture."""
    reports = {}
    for result in results:
        reports.setdefault(result["model"], {})[result["encoding"]] = result
    reports_dir = Path(reports_dir)
    for model_name, model_report in reports.items():
        path = reports_dir / f"joint_{model_name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(model_report, indent=2))
        if hf_repo:
            hf_ckpt.save_json(hf_repo, f"joint/joint_{model_name}.json", model_report)
        print(f"wrote {path}", flush=True)
    return reports


def run(
    models=None,
    encodings=None,
    data_dir=Path("data"),
    epochs=JOINT.epochs,
    last_k=JOINT.last_k,
    subset_frac=JOINT.subset_frac,
    seed=SEED,
    workers=JOINT.workers,
    ckpt_every=JOINT.ckpt_every,
    devices=None,
    hf_repo=None,
    mlflow_uri=None,
    mlflow_artifact_root=None,
    experiment=JOINT.mlflow_experiment,
    hpo_dir=JOINT.hpo_dir,
    reports_dir=JOINT.reports_dir,
    weights_dir=JOINT.weights_dir,
    ckpt_dir=JOINT.ckpt_dir,
):
    """Train all selected architectures, one encoding at a time.

    For one encoding, all of its models stay loaded and share a single outer
    epoch loop, so every model logs its metrics at the same step=epoch in its
    own MLflow run. After that encoding finishes, its trainers are freed and
    the next encoding is loaded.
    """
    phase_list = phases(data_dir)
    if not phase_list:
        raise FileNotFoundError(f"no phase manifests in {Path(data_dir) / 'stages'}; run the split step first")
    labels = label_index(data_dir, phase_list)
    if not labels:
        raise RuntimeError(f"no trainable clades across phases {phase_list}")

    model_names = (
        tuple(m for m in MODELS if (Path(hpo_dir) / f"hpo_{m}.json").exists())
        if models is None
        else tuple(models)
    )
    encoding_names = tuple(ENCODINGS) if encodings is None else tuple(encodings)
    jobs = []
    for model_name in model_names:
        hpo = load_hpo(model_name, hpo_dir)
        for encoding in encoding_names:
            jobs.append(
                {
                    "model": model_name,
                    "encoding": encoding,
                    "hp": hpo[encoding]["params"],
                    "hpo_value": hpo[encoding]["value"],
                    "beta": chosen_beta(encoding),
                }
            )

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

    for job in jobs:
        job.update(
            {
                "device": device,
                "phases": tuple(phase_list),
                "labels": labels,
                "data_dir": Path(data_dir),
                "epochs": int(epochs),
                "last_k": max(1, int(last_k)),
                "subset_frac": float(subset_frac),
                "seed": int(seed),
                "workers": int(workers),
                "ckpt_every": max(1, int(ckpt_every)),
                "hf_repo": hf_repo,
                "mlflow_uri": uri,
                "experiment_id": experiment_id,
                "weights_dir": Path(weights_dir),
                "ckpt_dir": Path(ckpt_dir),
                "run_id": None,
            }
        )
    print(
        f"device: {device}, {len(jobs)} jobs, one encoding at a time, {epochs} epochs, "
        f"phases {list(phase_list)}, MLflow {uri}" + (f", HF checkpoints {hf_repo}" if hf_repo else ""),
        flush=True,
    )

    results = []
    for encoding in encoding_names:
        group = [job for job in jobs if job["encoding"] == encoding]
        if not group:
            continue
        train_ds, train_parts = joint_dataset(
            data_dir, encoding, "train", labels, phase_list=phase_list,
            frac=subset_frac, seed=seed,
        )
        val_ds, val_parts = joint_dataset(data_dir, encoding, "val", labels, phase_list=phase_list)
        _, test_parts = joint_dataset(data_dir, encoding, "test", labels, phase_list=phase_list)
        data = (train_ds, train_parts, val_ds, val_parts, test_parts)
        n_train = len(train_ds)
        print(
            f"[{encoding}] loaded {n_train:,} train / {len(val_ds):,} val images "
            f"from {len(phase_list)} phases; training {len(group)} model(s) together",
            flush=True,
        )

        pairs = []
        for job in group:
            if client is not None:
                run_info = client.create_run(
                    experiment_id,
                    run_name=f"{job['model']}_{encoding}",
                    tags={
                        "model": job["model"], "encoding": encoding, "dataset": "joint",
                        "phases": ",".join(job["phases"]),
                    },
                )
                job["run_id"] = run_info.info.run_id
                for key, value in _params(job).items():
                    client.log_param(job["run_id"], key, value)
            trainer = Trainer(
                job["model"], encoding, train_ds, train_parts, val_ds, len(labels), job["beta"], job["hp"],
                seed=job["seed"], epochs=job["epochs"], last_k=job["last_k"],
                workers=job["workers"], device=device, ckpt_every=job["ckpt_every"],
                resume_path=f"joint/{job['model']}_{encoding}/resume.pt",
                hf_repo=hf_repo, ckpt_dir=job["ckpt_dir"], checkpoint=True,
                identity_extra=(tuple(job["phases"]), job["epochs"], job["subset_frac"], job["beta"]),
            )
            pairs.append((job, trainer))

        # One epoch loop for all models of this encoding.
        for epoch in range(1, job["epochs"] + 1):
            for job, trainer in pairs:
                if epoch < trainer.start_epoch:
                    continue
                total_loss, seen = 0.0, 0
                for x, y in trainer.train_loader:
                    total_loss += trainer.step(x, y) * len(y)
                    seen += len(y)
                if trainer.scheduler is not None:
                    trainer.scheduler.step()
                trainer.f1s.append(trainer.evaluate())
                metrics = trainer.epoch_metrics(total_loss / max(seen, 1))
                _log(
                    client, job["run_id"],
                    {
                        "train.loss": metrics["loss"],
                        "val.macro_f1": metrics["f1"],
                        "score": metrics["score"],
                        "lr": metrics["lr"],
                    },
                    step=epoch,
                )
                print(
                    f"  [{job['model']}/{encoding}] epoch {epoch}/{job['epochs']}: "
                    f"loss {metrics['loss']:.4f}, val macro-F1 {metrics['f1']:.4f}, "
                    f"score {metrics['score']:.4f}",
                    flush=True,
                )
                if epoch % job["ckpt_every"] == 0 or epoch == job["epochs"]:
                    trainer.save(epoch)

        for job, trainer in pairs:
            job["n_train"] = n_train
            results.append(finalize_model(job, trainer, data, client))
            if client is not None and job["run_id"]:
                client.set_terminated(job["run_id"])
        del pairs, train_ds, train_parts, val_ds, val_parts, test_parts
        if device.type == "cuda":
            torch.cuda.empty_cache()

    reports = write_reports(results, reports_dir, hf_repo)
    for model_name, model_report in reports.items():
        for encoding, result in model_report.items():
            print(
                f"{model_name}/{encoding}: {result['val_macro_f1']:.4f} val macro-F1 "
                f"({result['hpo_value']:.4f} during HPO)",
                flush=True,
            )
    return reports


def parse_args():
    parser = argparse.ArgumentParser(
        description="Joint training on all phases with the winning HPO configs"
    )
    parser.add_argument("--models", nargs="+", choices=MODELS, help="architectures (default: every hpo_{model}.json)")
    parser.add_argument("--encodings", nargs="+", choices=ENCODINGS, help="encodings to train (default: both)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--hpo-dir", type=Path, default=JOINT.hpo_dir, help="directory with hpo_{model}.json")
    parser.add_argument("--reports-dir", type=Path, default=JOINT.reports_dir)
    parser.add_argument("--weights-dir", type=Path, default=JOINT.weights_dir)
    parser.add_argument("--ckpt-dir", type=Path, default=JOINT.ckpt_dir, help="local mirror of HF checkpoints")
    parser.add_argument("--epochs", type=int, default=JOINT.epochs)
    parser.add_argument("--last-k", type=int, default=JOINT.last_k)
    parser.add_argument("--subset-frac", type=float, default=JOINT.subset_frac)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=JOINT.workers, help="DataLoader workers")
    parser.add_argument("--ckpt-every", type=int, default=JOINT.ckpt_every, help="epochs between HF checkpoints")
    parser.add_argument("--devices", nargs="+", type=int, help="CUDA device ids; the first is used (default: first visible GPU)")
    parser.add_argument("--hf-repo", help="HF model repo for checkpoints (HF_TOKEN / HF_REPO_ID; default: disabled)")
    parser.add_argument("--mlflow-uri", help="MLflow tracking URI (default: MLFLOW_TRACKING_URI, DB_URL, or local)")
    parser.add_argument(
        "--mlflow-artifact-root",
        help="artifact root for a new experiment, e.g. s3://bucket/prefix (default: MLFLOW_ARTIFACT_ROOT)",
    )
    parser.add_argument("--experiment", default=JOINT.mlflow_experiment, help="MLflow experiment name")
    return parser.parse_args()


run_joint_training = run

if __name__ == "__main__":
    run(**vars(parse_args()))
