from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from sklearn.metrics import f1_score


def predict(model, loader):
    """Run `model` over `loader`; return (targets, predictions) as numpy arrays."""
    model.eval()
    device = next(model.parameters()).device
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(model(x.to(device)).argmax(1).cpu())
            targets.append(y)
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
