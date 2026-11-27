from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from sklearn.metrics import f1_score, recall_score


def predict(model, loader):
    """Run `model` over `loader`; return (targets, predictions) as numpy arrays.

    Uses eval mode for the pass and restores the caller's mode afterwards, so a
    mid-training evaluation cannot leave the model in eval mode.
    """
    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        preds, targets = [], []
        with torch.no_grad():
            for x, y in loader:
                preds.append(model(x.to(device)).argmax(1).cpu())
                targets.append(y)
    finally:
        model.train(was_training)
    if not preds:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return torch.cat(targets).numpy(), torch.cat(preds).numpy()


def macro_f1(targets, preds):
    """Macro-F1 with zero division guarded (the HPO selection criterion)."""
    targets, preds = np.asarray(targets), np.asarray(preds)
    if len(targets) == 0:
        return 0.0
    return float(f1_score(targets, preds, average="macro", zero_division=0))


def evaluate(model, loader):
    """Macro-F1 of `model` on one loader."""
    targets, preds = predict(model, loader)
    return macro_f1(targets, preds)


def _class_names(labels, num_classes):
    names = [str(i) for i in range(num_classes)]
    if labels is not None:
        for name, index in labels.items():
            names[index] = str(name)
    return names


def _empty_metrics():
    return {
        "n_samples": 0,
        "macro_f1": 0.0,
        "balanced_accuracy": 0.0,
        "classes": [],
        "per_clade_f1": {},
        "per_clade_recall": {},
        "per_clade_support": {},
        "confusion_matrix": [],
    }


def classification_metrics(targets, preds, labels=None, include=None):
    """Macro-F1, balanced accuracy, per-clade recall/F1 and a confusion matrix.

    labels : mapping clade -> class index, optional
        Global label space from `data.label_index`; gives clade names to the
        per-clade dicts and fixes the class range. Without it, indices are used.
    include : iterable of class indices, optional
        Score only rows whose target belongs to this set (e.g. clades seen so
        far in a continual run). Classes with zero support are omitted.
    """
    targets = np.asarray(targets, dtype=np.int64)
    preds = np.asarray(preds, dtype=np.int64)
    if include is not None:
        keep = np.isin(targets, list(include))
        targets, preds = targets[keep], preds[keep]

    if len(targets) == 0:
        return _empty_metrics()

    if labels is not None:
        num_classes = len(labels)
    else:
        num_classes = int(max(targets.max(), preds.max())) + 1
    names = _class_names(labels, num_classes)

    class_ids = np.arange(num_classes)
    support = np.bincount(targets, minlength=num_classes)
    present = np.flatnonzero(support > 0)
    per_f1 = f1_score(targets, preds, labels=class_ids, average=None, zero_division=0)
    per_recall = recall_score(targets, preds, labels=class_ids, average=None, zero_division=0)

    # Manual matrix on the full class range: sklearn warns when only one label
    # is present, which happens for single-clade subsets during continual runs.
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (targets, preds), 1)

    return {
        "n_samples": int(len(targets)),
        # macro over classes with test support; balanced accuracy is the mean recall
        "macro_f1": float(np.mean(per_f1[present])),
        "balanced_accuracy": float(np.mean(per_recall[present])),
        "classes": [names[i] for i in present],
        "per_clade_f1": {names[i]: float(per_f1[i]) for i in present},
        "per_clade_recall": {names[i]: float(per_recall[i]) for i in present},
        "per_clade_support": {names[i]: int(support[i]) for i in present},
        "confusion_matrix": matrix[np.ix_(present, present)].tolist(),
    }


def flatten_metrics(metrics, prefix=""):
    """Flatten nested metrics into dot-separated numeric scalars for MLflow.

    Non-numeric values (class lists, confusion matrices) are skipped, so the
    result contains only valid `mlflow.log_metrics` values.
    """
    flat = {}
    for key, value in metrics.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flat.update(flatten_metrics(value, name))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            flat[name] = float(value)
    return flat


class StageTracker:
    """Class-incremental history for one joint or continual run"""

    def __init__(self, labels=None):
        self.labels = labels
        self.best_macro_f1 = {}  # stage -> best macro-F1 observed for that stage
        self.updates = []

    def update(self, model, stage, loaders, seen=None, new=None):
        """Evaluate one stage; return the report and append it to `updates`."""
        raw = {name: predict(model, loader) for name, loader in loaders.items()}
        per_stage = {
            name: classification_metrics(targets, preds, self.labels, include=seen)
            for name, (targets, preds) in raw.items()
        }

        # Forgetting vs. the best score each previous stage has ever reached.
        per_stage_forgetting = {}
        for name, metrics in per_stage.items():
            best = self.best_macro_f1.get(name)
            if best is not None:
                per_stage_forgetting[name] = max(0.0, best - metrics["macro_f1"])
        for name, metrics in per_stage.items():
            best = self.best_macro_f1.get(name)
            self.best_macro_f1[name] = max(best, metrics["macro_f1"]) if best is not None else metrics["macro_f1"]

        forgetting = (
            float(np.mean(list(per_stage_forgetting.values()))) if per_stage_forgetting else 0.0
        )
        incremental = (
            float(np.mean([m["macro_f1"] for m in per_stage.values()])) if per_stage else 0.0
        )

        # Plasticity: clades entering at the current stage.
        plasticity = 0.0
        if new and stage in raw:
            targets, preds = raw[stage]
            plasticity = classification_metrics(targets, preds, self.labels, include=new)["macro_f1"]

        # Stability: older clades on the test portions of previous stages.
        old = set(seen or ()) - set(new or ())
        older = [(targets, preds) for name, (targets, preds) in raw.items() if name != stage]
        stability = 0.0
        if old and older:
            targets = np.concatenate([t for t, _ in older])
            preds = np.concatenate([p for _, p in older])
            stability = classification_metrics(targets, preds, self.labels, include=old)["macro_f1"]

        report = {
            "stage": stage,
            "per_stage": per_stage,
            "average_incremental_accuracy": incremental,
            "forgetting": forgetting,
            "per_stage_forgetting": per_stage_forgetting,
            "plasticity": plasticity,
            "stability": stability,
        }
        self.updates.append(report)
        return report
