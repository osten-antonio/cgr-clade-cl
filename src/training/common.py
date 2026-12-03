"""Training pieces shared by the HPO, joint and continual runs."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import hf_ckpt
from config import CB, JOINT
from data import cb_weights, class_counts, make_loader
from model import CoAtNet0, ConvNeXtT, ResNet50, SwinT, ViTS
from monitor import evaluate

MODELS = {
    "resnet50": ResNet50,
    "coatnet0": CoAtNet0,
    "swint": SwinT,
    "vits": ViTS,
    "convnextt": ConvNeXtT,
}


def chosen_beta(encoding, path=CB.out):
    """CB beta frozen by the cb step (CB.out), or 0 for plain CE."""
    path = Path(path)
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


def load_hpo_weights(model_name, encoding, hf_repo=None, ckpt_dir=None, weights_dir=JOINT.weights_dir):
    """HPO-winning checkpoint from the Hub (local mirror first) or meta/weights; None if missing."""
    path_in_repo = f"hpo/{model_name}_{encoding}/best.pt"
    try:
        ckpt = hf_ckpt.load(hf_repo, path_in_repo, local_dir=ckpt_dir)
    except Exception as e:  # noqa: BLE001  (network/auth failure: fall back to the local copy)
        print(f"  warning: could not load {path_in_repo} ({e}); trying local HPO weights", flush=True)
        ckpt = None
    if ckpt is None:
        path = Path(weights_dir) / f"{model_name}_{encoding}.pt"
        if path.exists():
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return ckpt


def checkpoint_matches(ckpt, identity):
    """Compare a checkpoint's config against the current one (legacy-aware)."""
    stored = ckpt.get("identity")
    if stored is None:  # checkpoints written before the shared helper
        stored = (
            ckpt.get("model"), ckpt.get("encoding"), ckpt.get("hp"),
            ckpt.get("seed"), ckpt.get("num_classes"),
            *ckpt.get("identity_extra", ()),
        )
    return stored == identity


def load_grown(model, state):
    """Load `state` into `model` whose classifier head may have more rows (new clades).

    Equal-shape tensors are copied; tensors grown along dim 0 (head weight/bias) get
    the old rows copied and keep their fresh init for the new rows.
    """
    target = model.state_dict()
    for key, value in state.items():
        current = target[key]
        if value.shape == current.shape:
            current.copy_(value)
        elif value.shape[1:] == current.shape[1:] and value.shape[0] <= current.shape[0]:
            current[: value.shape[0]].copy_(value)
        else:
            raise ValueError(f"{key}: cannot load {tuple(value.shape)} into {tuple(current.shape)}")
    model.load_state_dict(target)


class Trainer:
    """One model + its optimizer/loaders, usable from either training loop."""

    def __init__(
        self, model_name, encoding, train_ds, count_ds, val_ds, num_clades, beta, hp,
        *, seed, epochs, last_k, workers, device, ckpt_every, resume_path,
        hf_repo=None, ckpt_dir=None, checkpoint=True, identity_extra=(), init_state=None,
        extra_loss_fn=None, batch_loss_fn=None,
    ):
        self.model_name, self.encoding, self.hp = model_name, encoding, hp
        self.seed, self.epochs, self.last_k = seed, epochs, last_k
        self.device, self.ckpt_every = device, ckpt_every
        self.hf_repo, self.ckpt_dir, self.checkpoint = hf_repo, ckpt_dir, checkpoint
        self.resume_path = resume_path
        self.identity_extra = identity_extra
        self.extra_loss_fn = extra_loss_fn
        self.batch_loss_fn = batch_loss_fn
        self.identity = (model_name, encoding, hp, seed, num_clades, *identity_extra)

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.model = MODELS[model_name](num_classes=num_clades, positional=encoding == "pfcgr").to(device)
        if init_state is not None:  # previous phase's weights; a matching resume checkpoint below still wins
            load_grown(self.model, init_state)

        weights = torch.as_tensor(cb_weights(class_counts(count_ds, num_clades), beta), dtype=torch.float32)
        self.loss = nn.CrossEntropyLoss(weight=weights).to(device)
        self.train_loader = make_loader(train_ds, hp["batch_size"], shuffle=True, workers=workers, seed=seed)
        self.val_loader = make_loader(val_ds, hp["batch_size"], workers=workers)

        lr, wd = hp["lr"], hp["weight_decay"]
        if hp["optimizer"] == "sgd":
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=lr, weight_decay=wd, momentum=0.9)
        elif hp["optimizer"] == "adamw":
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        else:
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        self.scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)
            if hp["scheduler"] == "cosine"
            else None
        )

        self.f1s, self.start_epoch = [], 1
        if checkpoint:
            try:
                ckpt = hf_ckpt.load(hf_repo, resume_path, local_dir=ckpt_dir)
            except Exception as e:
                ckpt = None
                print(f"  warning: HF checkpoint download failed ({e}); starting fresh", flush=True)
            if ckpt and checkpoint_matches(ckpt, self.identity):
                self.model.load_state_dict(ckpt["model_state"])
                self.optimizer.load_state_dict(ckpt["optimizer_state"])
                if self.scheduler is not None and ckpt.get("scheduler_state") is not None:
                    self.scheduler.load_state_dict(ckpt["scheduler_state"])
                self.start_epoch = ckpt["epoch"] + 1
                self.f1s = list(ckpt["f1s"])
                print(f"  resumed {model_name}/{encoding} from checkpoint at epoch {ckpt['epoch']}", flush=True)
            elif ckpt:
                print(f"  {model_name}/{encoding}: checkpoint is from a different config, starting fresh", flush=True)

    @property
    def lr(self):
        return self.optimizer.param_groups[0]["lr"]

    def step(self, x, y):
        """One mini-batch; returns the supervised loss value."""
        self.model.train()
        x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model(x)
        batch_loss = self.loss(logits, y)
        loss = batch_loss
        if self.extra_loss_fn is not None:
            loss = loss + self.extra_loss_fn(self.model)
        if self.batch_loss_fn is not None:
            loss = loss + self.batch_loss_fn(logits, x, y)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return float(batch_loss.detach())

    def evaluate(self):
        return evaluate(self.model, self.val_loader)

    def score(self):
        return float(np.mean(self.f1s[-self.last_k:]))

    def epoch_metrics(self, loss):
        return {"loss": loss, "f1": self.f1s[-1], "score": self.score(), "lr": self.lr}

    def save(self, epoch):
        hf_ckpt.save(
            self.hf_repo,
            self.resume_path,
            {
                "identity": self.identity,
                "identity_extra": self.identity_extra,
                "model": self.model_name, "encoding": self.encoding, "hp": self.hp,
                "seed": self.seed, "num_classes": self.identity[4],
                "epoch": epoch, "f1s": self.f1s,
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "scheduler_state": self.scheduler.state_dict() if self.scheduler else None,
            },
            local_dir=self.ckpt_dir,
        )


def train_eval(
    model_name, encoding, train_ds, count_ds, val_ds, num_clades, beta, hp,
    *,
    seed,
    epochs,
    last_k,
    workers,
    device,
    ckpt_every,
    resume_path,
    hf_repo=None,
    ckpt_dir=None,
    checkpoint=True,
    identity_extra=(),
    report=None,
    init_state=None,
):
    """Convenience single-model loop (used by HPO and continual); returns (f1s, model)."""
    trainer = Trainer(
        model_name, encoding, train_ds, count_ds, val_ds, num_clades, beta, hp,
        seed=seed, epochs=epochs, last_k=last_k, workers=workers, device=device,
        ckpt_every=ckpt_every, resume_path=resume_path, hf_repo=hf_repo,
        ckpt_dir=ckpt_dir, checkpoint=checkpoint, identity_extra=identity_extra,
        init_state=init_state,
    )
    for epoch in range(trainer.start_epoch, epochs + 1):
        total_loss, seen = 0.0, 0
        for x, y in trainer.train_loader:
            total_loss += trainer.step(x, y) * len(y)
            seen += len(y)
        if trainer.scheduler is not None:
            trainer.scheduler.step()
        trainer.f1s.append(trainer.evaluate())
        metrics = trainer.epoch_metrics(total_loss / max(seen, 1))
        if report is not None:
            report(epoch, metrics)
        print(
            f"  epoch {epoch}/{epochs}: train loss {metrics['loss']:.4f}, "
            f"val macro-F1 {metrics['f1']:.4f}, score {metrics['score']:.4f}",
            flush=True,
        )
        if checkpoint and (epoch % ckpt_every == 0 or epoch == epochs):
            trainer.save(epoch)
    return trainer.f1s, trainer.model
