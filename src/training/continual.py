"""Continual training through the yearly phases (§4.6).

Like joint training, the models of one encoding stay resident together and share a
single epoch loop per phase; only the classifier head is rebuilt between phases.
Four continual strategies:

    finetune  train on the current phase only (lower bound)
    replay    current phase + a class-balanced random buffer of real earlier images
    ewc       current phase + Online Elastic Weight Consolidation penalty on past weights
    lwf       current phase + Learning without Forgetting distillation on old-class logits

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
import torch.nn.functional as F
from mlflow.tracking import MlflowClient
from torch.utils.data import ConcatDataset

import hf_ckpt
from config import CONTINUAL, ENCODINGS
from data import joint_dataset, label_index, load_stage, make_loader, phases
from monitor import StageTracker, evaluate, tracking
from training import common

STRATEGIES = ("finetune", "replay", "ewc", "lwf")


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


def compute_fisher(model, dataset, batch_size, workers, device, seed=0):
    """Diagonal empirical Fisher Information Matrix on `dataset` using unweighted log-likelihood gradients.

    Uses `reduction="sum"` over shuffled mini-batches (and divides by total samples) so the
    estimate's scale stays independent of `batch_size` at convergence rather than shrinking
    by `1 / batch_size`.
    """
    was_training = model.training
    model.eval()
    fisher = {n: torch.zeros_like(p, device="cpu") for n, p in model.named_parameters() if p.requires_grad}
    total = 0
    for x, y in make_loader(dataset, batch_size, shuffle=True, workers=workers, seed=seed):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y, reduction="sum")
        loss.backward()
        total += len(y)
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                fisher[n] += p.grad.detach().cpu() ** 2
    model.train(was_training)
    denom = max(total, 1)
    return {n: t / denom for n, t in fisher.items()}


def update_fisher(old_fisher, new_fisher, gamma=1.0):
    """Accumulate Online EWC Fisher across phases, zero-padding grown classifier head rows."""
    if old_fisher is None:
        return new_fisher
    merged = {}
    for n, new_t in new_fisher.items():
        old_t = old_fisher[n]
        if old_t.shape != new_t.shape:
            if old_t.shape[1:] != new_t.shape[1:] or old_t.shape[0] > new_t.shape[0]:
                raise ValueError(f"{n}: cannot merge Fisher {tuple(old_t.shape)} into {tuple(new_t.shape)}")
            padded = torch.zeros_like(new_t)
            padded[: old_t.shape[0]].copy_(old_t)
            old_t = padded
        merged[n] = gamma * old_t + new_t
    return merged


def make_ewc_loss(fisher, star, ewc_lambda, device):
    """Build an EWC quadratic penalty closure anchored at `star` (handles grown head rows)."""
    fisher_dev = {n: t.to(device) for n, t in fisher.items()}
    star_dev = {n: t.to(device) for n, t in star.items()}

    def penalty(model):
        total = torch.zeros((), device=device)
        for n, p in model.named_parameters():
            if not p.requires_grad or n not in fisher_dev:
                continue
            f, s = fisher_dev[n], star_dev[n]
            cur = p if p.shape == f.shape else p[: f.shape[0]]
            total = total + (f * (cur - s).pow(2)).sum()
        return 0.5 * ewc_lambda * total

    return penalty


def make_lwf_loss(
    model_name, encoding, teacher_state, n_old, lwf_lambda, lwf_temp, device, cb_sample_weights=None
):
    """Build an LwF distillation closure anchored on the frozen previous-phase model."""
    teacher = common.MODELS[model_name](
        num_classes=n_old, positional=encoding == "pfcgr"
    ).to(device)
    teacher.load_state_dict(teacher_state)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    sample_w = (
        torch.as_tensor(cb_sample_weights, dtype=torch.float32, device=device)
        if cb_sample_weights is not None
        else None
    )

    def distill(logits, x, y):
        with torch.no_grad():
            teacher_logits = teacher(x)
        student_old = logits[:, :n_old]
        log_p = F.log_softmax(student_old / lwf_temp, dim=1)
        q = F.softmax(teacher_logits / lwf_temp, dim=1)
        if sample_w is None:
            kd = F.kl_div(log_p, q, reduction="batchmean") * (lwf_temp ** 2)
        else:
            per_sample = F.kl_div(log_p, q, reduction="none").sum(dim=1) * (lwf_temp ** 2)
            w = sample_w[y]
            kd = (per_sample * w).sum() / w.sum().clamp_min(1e-12)
        return lwf_lambda * kd

    return distill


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
        "ewc_lambda": job["ewc_lambda"], "ewc_gamma": job["ewc_gamma"],
        "lwf_lambda": job["lwf_lambda"], "lwf_temp": job["lwf_temp"],
        "beta": job["beta"], "subset_frac": job["subset_frac"], "phases": ",".join(job["phases"]),
        **{f"hp.{key}": value for key, value in job["hp"].items()},
    }
    for key, value in params.items():
        client.log_param(run.info.run_id, key, value)
    return run.info.run_id


def prepare_job(job, client, experiment_id, labels_per_phase=None):
    """Load one job's HPO weights and resume state, then open its MLflow run."""
    strategy, model_name, encoding = job["strategy"], job["model"], job["encoding"]
    data_dir, phase_list, epochs = job["data_dir"], job["phases"], job["epochs"]
    tag = f"{strategy}/{model_name}/{encoding}"
    prefix = f"continual/{strategy}/{model_name}_{encoding}"
    labels_per_phase = labels_per_phase or arrival_labels(data_dir, phase_list)
    hpo_ckpt = None
    if job.get("init_from_hpo", True):
        hpo_ckpt = common.load_hpo_weights(
            model_name, encoding, job["hf_repo"], job["ckpt_dir"], job["weights_dir"]
        )
    init_kind = "hpo" if hpo_ckpt is not None else "scratch"
    hpo_value = float(hpo_ckpt["val_macro_f1"]) if hpo_ckpt and "val_macro_f1" in hpo_ckpt else None
    identity = (
        strategy, model_name, encoding, job["hp"], job["seed"], epochs, job["buffer_size"],
        job["ewc_lambda"], job["ewc_gamma"], job["lwf_lambda"], job["lwf_temp"],
        job["beta"], job["subset_frac"], tuple(phase_list), init_kind, hpo_value,
    )

    tracker, history, done, state, run_id = StageTracker(), [], -1, None, None
    ewc_fisher, ewc_star = None, None
    saved = hf_ckpt.load(job["hf_repo"], f"{prefix}/stage.pt", local_dir=job["ckpt_dir"])
    if saved and saved["identity"] == identity:
        done, state, history, run_id = saved["stage"], saved["model_state"], saved["history"], saved["run_id"]
        ewc_fisher, ewc_star = saved.get("ewc_fisher"), saved.get("ewc_star")
        tracker.updates, tracker.best_macro_f1 = saved["updates"], saved["best"]
        print(f"[{tag}] resuming after phase {phase_list[done]}", flush=True)
    run_id = _mlflow_run(client, experiment_id, job, run_id)
    return {
        "job": job, "tag": tag, "prefix": prefix, "labels_per_phase": labels_per_phase,
        "hpo_ckpt": hpo_ckpt, "identity": identity, "tracker": tracker, "history": history,
        "done": done, "state": state, "run_id": run_id,
        "rng": np.random.default_rng(job["seed"]), "buffer": [], "seen": {},
        "ewc_fisher": ewc_fisher, "ewc_star": ewc_star,
    }


def finalize_job(ctx, labels_per_phase):
    """Write the final weights and report for one job of a completed group."""
    job, prefix = ctx["job"], ctx["prefix"]
    strategy, model_name, encoding = job["strategy"], job["model"], job["encoding"]
    final = {
        "model": model_name, "encoding": encoding, "strategy": strategy, "phases": list(job["phases"]),
        "labels": labels_per_phase[-1], "positional": encoding == "pfcgr", "state_dict": ctx["state"],
    }
    if job["hf_repo"]:  # upload the final model; keep no local copy
        hf_ckpt.save(job["hf_repo"], f"{prefix}/final.pt", final)
        weights = f"{job['hf_repo']}/{prefix}/final.pt"
    else:
        path = Path(job["weights_dir"]) / f"continual_{strategy}_{model_name}_{encoding}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(final, path)
        weights = str(path)
    result = {
        "strategy": strategy, "model": model_name, "encoding": encoding, "params": job["hp"], "beta": job["beta"],
        "epochs_per_phase": job["epochs"], "buffer_size": job["buffer_size"] if strategy == "replay" else 0,
        "ewc_lambda": job["ewc_lambda"] if strategy == "ewc" else 0.0,
        "ewc_gamma": job["ewc_gamma"] if strategy == "ewc" else 1.0,
        "lwf_lambda": job["lwf_lambda"] if strategy == "lwf" else 0.0,
        "lwf_temp": job["lwf_temp"] if strategy == "lwf" else 2.0,
        "seed": job["seed"], "phases": list(job["phases"]), "labels": labels_per_phase[-1],
        "history": ctx["history"], "stages": ctx["tracker"].updates, "weights": weights,
    }
    path = Path(job["reports_dir"]) / f"continual_{strategy}_{model_name}_{encoding}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    if job["hf_repo"]:
        hf_ckpt.save_json(job["hf_repo"], f"continual/{path.name}", result)
    if ctx["run_id"] is not None:
        client = ctx.get("client")
        if client is not None:
            client.log_dict(ctx["run_id"], result, "report.json")
            client.set_terminated(ctx["run_id"])
    print(f"[{ctx['tag']}] wrote {path}", flush=True)
    return result


def run_group(group, client=None, experiment_id=None):
    """Carry all models of one strategy x encoding through every phase together.

    Like joint training, the models of one encoding stay resident and share a single
    epoch loop per phase; only the classifier head is rebuilt between phases.
    """
    job0 = group[0]
    strategy, encoding = job0["strategy"], job0["encoding"]
    data_dir, phase_list, epochs = job0["data_dir"], job0["phases"], job0["epochs"]
    labels_per_phase = arrival_labels(data_dir, phase_list)
    contexts = [prepare_job(job, client, experiment_id, labels_per_phase) for job in group]
    for ctx in contexts:
        ctx["client"] = client

    for t, phase in enumerate(phase_list):
        labels = labels_per_phase[t]
        new = set(labels) - set(labels_per_phase[t - 1] if t else ())
        # the label space and the phase data are model-independent: load them once
        train_t = load_stage(data_dir, phase, "train", encoding, labels, frac=job0["subset_frac"], seed=job0["seed"])
        val_ds, _ = joint_dataset(data_dir, encoding, "val", labels, phase_list=phase_list[: t + 1])
        test_ds = {p: load_stage(data_dir, p, "test", encoding, labels) for p in phase_list[: t + 1]}

        active = []
        for ctx in contexts:
            job = ctx["job"]
            if t <= ctx["done"]:  # finished before a restart: only replay the (deterministic) buffer sampling
                if strategy == "replay":
                    ctx["buffer"] = update_buffer(
                        ctx["buffer"], train_t, job["buffer_size"], len(labels), ctx["rng"], ctx["seen"]
                    )
                continue
            active.append(ctx)
            print(
                f"[{ctx['tag']}] phase {phase}: {len(labels)} clades ({len(new)} new), "
                f"{len(train_t):,} train + {sum(map(len, ctx['buffer'])):,} replay images",
                flush=True,
            )

        for ctx in active:
            job, hp, workers = ctx["job"], ctx["job"]["hp"], ctx["job"]["workers"]
            f1s, model, trainer, report = None, None, None, None
            if t == 0 and ctx["state"] is None and ctx["hpo_ckpt"] is not None:
                model = common.MODELS[job["model"]](
                    num_classes=len(labels), positional=encoding == "pfcgr"
                ).to(job["device"])
                try:
                    model.load_state_dict(ctx["hpo_ckpt"]["state_dict"])
                except RuntimeError as e:
                    print(
                        f"  warning: HPO weights for {job['model']}/{encoding} do not fit {phase} ({e}); "
                        "training it from scratch",
                        flush=True,
                    )
                    del model
                    model = None
                else:
                    f1s = [evaluate(model, make_loader(val_ds, hp["batch_size"], workers=workers))]
                    print(
                        f"[{ctx['tag']}] phase {phase}: initialised from HPO best "
                        f"(val macro-F1 {f1s[-1]:.4f}); no training",
                        flush=True,
                    )
                    if client is not None:
                        client.log_metric(ctx["run_id"], "val.macro_f1", f1s[-1], step=t * epochs)
            if model is None:
                def report(epoch, metrics, ctx=ctx, t=t, epochs=epochs):
                    if client is not None:
                        step = t * epochs + epoch
                        client.log_metric(ctx["run_id"], "train.loss", metrics["loss"], step=step)
                        client.log_metric(ctx["run_id"], "val.macro_f1", metrics["f1"], step=step)
                        client.log_metric(ctx["run_id"], "lr", metrics["lr"], step=step)

                parts = [train_t, *ctx["buffer"]]
                extra_loss_fn = (
                    make_ewc_loss(ctx["ewc_fisher"], ctx["ewc_star"], job["ewc_lambda"], job["device"])
                    if strategy == "ewc" and ctx["ewc_fisher"] is not None
                    else None
                )
                batch_loss_fn = (
                    make_lwf_loss(
                        job["model"], encoding, ctx["state"], len(labels_per_phase[t - 1]),
                        job["lwf_lambda"], job["lwf_temp"], job["device"],
                    )
                    if strategy == "lwf" and t > 0 and ctx["state"] is not None
                    else None
                )
                trainer = common.Trainer(
                    job["model"], encoding, ConcatDataset(parts), parts, val_ds, len(labels), job["beta"], hp,
                    seed=job["seed"], epochs=epochs, last_k=job["last_k"], workers=workers, device=job["device"],
                    ckpt_every=job["ckpt_every"], resume_path=f"{ctx['prefix']}/resume.pt",
                    hf_repo=job["hf_repo"], ckpt_dir=job["ckpt_dir"],
                    identity_extra=ctx["identity"][:1] + (phase,) + ctx["identity"][5:],
                    init_state=ctx["state"],
                    extra_loss_fn=extra_loss_fn,
                    batch_loss_fn=batch_loss_fn,
                )
                model = trainer.model
                f1s = trainer.f1s
            ctx.update(model=model, trainer=trainer, f1s=f1s, report=report)

        # one epoch loop for every model in this group (as in joint training)
        for epoch in range(1, epochs + 1):
            for ctx in active:
                trainer, job = ctx["trainer"], ctx["job"]
                if trainer is None or epoch < trainer.start_epoch:
                    continue
                total_loss, seen_images = 0.0, 0
                for x, y in trainer.train_loader:
                    total_loss += trainer.step(x, y) * len(y)
                    seen_images += len(y)
                if trainer.scheduler is not None:
                    trainer.scheduler.step()
                trainer.f1s.append(trainer.evaluate())
                metrics = trainer.epoch_metrics(total_loss / max(seen_images, 1))
                ctx["report"](epoch, metrics)
                print(
                    f"  [{ctx['tag']}] epoch {epoch}/{epochs}: train loss {metrics['loss']:.4f}, "
                    f"val macro-F1 {metrics['f1']:.4f}, score {metrics['score']:.4f}",
                    flush=True,
                )
                if epoch % job["ckpt_every"] == 0 or epoch == epochs:
                    trainer.save(epoch)

        for ctx in active:
            job, hp = ctx["job"], ctx["job"]["hp"]
            model, f1s = ctx["model"], ctx["f1s"]
            loaders = {p: make_loader(test_ds[p], hp["batch_size"], workers=job["workers"]) for p in phase_list[: t + 1]}
            tracker = ctx["tracker"]
            tracker.labels = labels
            stage = tracker.update(model, phase, loaders, seen=set(labels.values()), new={labels[c] for c in new})
            ctx["history"].append({"phase": phase, "num_classes": len(labels), "new_clades": sorted(new), "val_macro_f1": f1s})
            print(
                f"[{ctx['tag']}] after {phase}: incremental macro-F1 {stage['average_incremental_accuracy']:.4f}, "
                f"forgetting {stage['forgetting']:.4f}, plasticity {stage['plasticity']:.4f}, "
                f"stability {stage['stability']:.4f}",
                flush=True,
            )
            if client is not None:
                step = (t + 1) * epochs
                for key in ("average_incremental_accuracy", "forgetting", "plasticity", "stability"):
                    client.log_metric(ctx["run_id"], f"stage.{key}", stage[key], step=step)
                for p, m in stage["per_stage"].items():
                    client.log_metric(ctx["run_id"], f"test.{p}.macro_f1", m["macro_f1"], step=step)
            if strategy == "replay":
                ctx["buffer"] = update_buffer(
                    ctx["buffer"], train_t, job["buffer_size"], len(labels), ctx["rng"], ctx["seen"]
                )
            elif strategy == "ewc":
                new_fisher = compute_fisher(
                    model, train_t, hp["batch_size"], job["workers"], job["device"], seed=job["seed"] + t
                )
                ctx["ewc_fisher"] = update_fisher(ctx["ewc_fisher"], new_fisher, gamma=job["ewc_gamma"])
                ctx["ewc_star"] = {
                    n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad
                }
            ctx["state"] = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            del model, loaders
            ctx["model"] = None
            ctx["trainer"] = None
            hf_ckpt.save(
                job["hf_repo"], f"{ctx['prefix']}/stage.pt",
                {
                    "identity": ctx["identity"], "stage": t, "model_state": ctx["state"],
                    "history": ctx["history"], "updates": tracker.updates,
                    "best": tracker.best_macro_f1, "run_id": ctx["run_id"],
                    "ewc_fisher": ctx["ewc_fisher"], "ewc_star": ctx["ewc_star"],
                },
                local_dir=job["ckpt_dir"],
            )
            if job["hf_repo"]:  # per-year weights live on the Hub only (no local copy)
                hf_ckpt.save(
                    job["hf_repo"], f"{ctx['prefix']}/{phase}.pt",
                    {
                        "model": job["model"], "encoding": encoding, "strategy": strategy, "phase": phase,
                        "num_classes": len(labels), "labels": labels, "positional": encoding == "pfcgr",
                        "params": hp, "beta": job["beta"], "seed": job["seed"],
                        "val_macro_f1": f1s[-1], "state_dict": ctx["state"],
                    },
                )
        del train_t, val_ds, test_ds

    return [finalize_job(ctx, labels_per_phase) for ctx in contexts]


def run_job(job, client=None, experiment_id=None):
    """Backward-compatible single-job entry point: one model through every phase."""
    return run_group([job], client, experiment_id)[0]


def run(
    strategies=CONTINUAL.strategies,
    models=None,
    encodings=None,
    data_dir=Path("data"),
    epochs=CONTINUAL.epochs,
    last_k=CONTINUAL.last_k,
    buffer_size=CONTINUAL.buffer_size,
    ewc_lambda=CONTINUAL.ewc_lambda,
    ewc_gamma=CONTINUAL.ewc_gamma,
    lwf_lambda=CONTINUAL.lwf_lambda,
    lwf_temp=CONTINUAL.lwf_temp,
    subset_frac=CONTINUAL.subset_frac,
    seed=CONTINUAL.seed,
    workers=CONTINUAL.workers,
    ckpt_every=CONTINUAL.ckpt_every,
    init_from_hpo=CONTINUAL.init_from_hpo,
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
    """Run the 5 models of one encoding together per strategy, one encoding at a time."""
    phase_list = phases(data_dir)
    if not phase_list:
        raise FileNotFoundError(f"no phase manifests in {Path(data_dir) / 'stages'}; run the split step first")
    model_names = (
        tuple(m for m in common.MODELS if (Path(hpo_dir) / f"hpo_{m}.json").exists()) if models is None else tuple(models)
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
    device = common.device_for(devices)

    hpo_by_model = {model_name: common.load_hpo(model_name, hpo_dir) for model_name in model_names}
    jobs = []
    for strategy in strategies:
        for model_name in model_names:
            hpo = hpo_by_model[model_name]
            for encoding in encoding_names:
                jobs.append(
                    {
                        "strategy": strategy, "model": model_name, "encoding": encoding,
                        "hp": hpo[encoding]["params"], "beta": common.chosen_beta(encoding),
                        "data_dir": Path(data_dir), "phases": tuple(phase_list), "epochs": int(epochs),
                        "last_k": max(1, int(last_k)), "buffer_size": int(buffer_size),
                        "ewc_lambda": float(ewc_lambda), "ewc_gamma": float(ewc_gamma),
                        "lwf_lambda": float(lwf_lambda), "lwf_temp": float(lwf_temp),
                        "subset_frac": float(subset_frac), "seed": int(seed), "workers": int(workers),
                        "ckpt_every": max(1, int(ckpt_every)), "device": device, "hf_repo": hf_repo,
                        "init_from_hpo": bool(init_from_hpo),
                        "reports_dir": Path(reports_dir), "weights_dir": Path(weights_dir),
                        "ckpt_dir": Path(ckpt_dir),
                    }
                )
    print(
        f"device: {device}, strategies {list(strategies)}, models {list(model_names)}, "
        f"encodings {list(encoding_names)}, phases {phase_list}, {epochs} epochs/phase, "
        f"{len(model_names)} models per encoding share one epoch loop, "
        f"2020 init {'from HPO best (HF)' if init_from_hpo else 'from scratch'}",
        flush=True,
    )

    by_key = {}
    for strategy in strategies:
        for encoding in encoding_names:
            group = [j for j in jobs if j["strategy"] == strategy and j["encoding"] == encoding]
            if not group:
                continue
            for result in run_group(group, client, experiment_id):
                by_key[(result["strategy"], result["model"], result["encoding"])] = result
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return [
        by_key[(strategy, model_name, encoding)]
        for strategy in strategies
        for model_name in model_names
        for encoding in encoding_names
    ]


def parse_args():
    parser = argparse.ArgumentParser(description="Continual training (fine-tuning / replay / EWC / LwF) with the winning HPO configs")
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(CONTINUAL.strategies))
    parser.add_argument("--models", nargs="+", choices=common.MODELS, help="architectures (default: every hpo_{model}.json)")
    parser.add_argument("--encodings", nargs="+", choices=ENCODINGS, help="encodings to train (default: both)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--hpo-dir", type=Path, default=CONTINUAL.hpo_dir, help="directory with hpo_{model}.json")
    parser.add_argument("--reports-dir", type=Path, default=CONTINUAL.reports_dir)
    parser.add_argument("--weights-dir", type=Path, default=CONTINUAL.weights_dir)
    parser.add_argument("--ckpt-dir", type=Path, default=CONTINUAL.ckpt_dir, help="local mirror of HF checkpoints")
    parser.add_argument("--epochs", type=int, default=CONTINUAL.epochs, help="epochs per phase")
    parser.add_argument("--buffer-size", type=int, default=CONTINUAL.buffer_size, help="replay images in total")
    parser.add_argument("--ewc-lambda", type=float, default=CONTINUAL.ewc_lambda, help="EWC regularization strength")
    parser.add_argument("--ewc-gamma", type=float, default=CONTINUAL.ewc_gamma, help="Online EWC Fisher decay factor")
    parser.add_argument("--lwf-lambda", type=float, default=CONTINUAL.lwf_lambda, help="LwF distillation loss weight")
    parser.add_argument("--lwf-temp", type=float, default=CONTINUAL.lwf_temp, help="LwF distillation softmax temperature")
    parser.add_argument("--subset-frac", type=float, default=CONTINUAL.subset_frac)
    parser.add_argument("--seed", type=int, default=CONTINUAL.seed)
    parser.add_argument("--workers", type=int, default=CONTINUAL.workers, help="DataLoader workers")
    parser.add_argument("--ckpt-every", type=int, default=CONTINUAL.ckpt_every, help="epochs between checkpoints")
    parser.add_argument(
        "--init-from-hpo",
        action=argparse.BooleanOptionalAction,
        default=CONTINUAL.init_from_hpo,
        help="start phase 2020 from the HPO-winning weights on the Hub instead of retraining it",
    )
    parser.add_argument("--devices", nargs="+", type=int, help="CUDA device ids; the first is used")
    parser.add_argument("--hf-repo", help="HF model repo for checkpoints (HF_TOKEN / HF_REPO_ID; default: disabled)")
    parser.add_argument("--mlflow-uri", help="MLflow tracking URI (default: MLFLOW_TRACKING_URI, DB_URL, or local)")
    parser.add_argument("--mlflow-artifact-root", help="artifact root for a new experiment, e.g. s3://bucket/prefix")
    parser.add_argument("--experiment", default=CONTINUAL.mlflow_experiment, help="MLflow experiment name")
    return parser.parse_args()


run_continual_training = run

if __name__ == "__main__":
    run(**vars(parse_args()))
