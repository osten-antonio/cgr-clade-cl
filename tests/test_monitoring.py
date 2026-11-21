import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from monitor.metrics import (  # noqa: E402
    StageTracker,
    classification_metrics,
    evaluate,
    flatten_metrics,
    predict,
)

LABELS = {"old": 0, "new": 1}


class Threshold(nn.Module):
    """Class 0 for x <= 0.5, class 1 above it; parameter only gives `predict` a device."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        positive = (x[:, 0] > 0.5).float()
        return torch.stack([1 - positive, positive], dim=1) + self.bias


def loader(values, targets):
    dataset = TensorDataset(
        torch.tensor(values, dtype=torch.float32).unsqueeze(1),
        torch.tensor(targets, dtype=torch.int64),
    )
    return DataLoader(dataset, batch_size=2)


def test_classification_metrics_reports_macro_and_per_clade():
    metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], LABELS)

    assert metrics["n_samples"] == 4
    assert metrics["classes"] == ["old", "new"]
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert metrics["balanced_accuracy"] == pytest.approx(0.75)
    assert metrics["per_clade_recall"] == {"old": 0.5, "new": 1.0}
    assert metrics["per_clade_f1"] == pytest.approx({"old": 2 / 3, "new": 0.8})
    assert metrics["per_clade_support"] == {"old": 2, "new": 2}


def test_classification_metrics_include_restricts_rows():
    metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 0], LABELS, include={0})

    assert metrics["n_samples"] == 2
    assert metrics["macro_f1"] == pytest.approx(2 / 3)
    assert metrics["per_clade_recall"] == {"old": 0.5}


def test_classification_metrics_empty_selection():
    metrics = classification_metrics([0, 1], [0, 1], LABELS, include=set())

    assert metrics["n_samples"] == 0
    assert metrics["macro_f1"] == 0.0
    assert metrics["per_clade_recall"] == {}


def test_predict_and_evaluate():
    model = Threshold()
    data = loader([0.0, 1.0], [0, 1])

    targets, preds = predict(model, data)
    assert targets.tolist() == [0, 1]
    assert preds.tolist() == [0, 1]
    assert evaluate(model, data) == 1.0


def test_stage_tracker_forgetting_plasticity_stability():
    model = Threshold()
    tracker = StageTracker(LABELS)

    first = tracker.update(model, "2020", {"2020": loader([0.0, 0.0], [0, 0])}, seen={0}, new={0})
    assert first["average_incremental_accuracy"] == 1.0
    assert first["forgetting"] == 0.0
    assert first["plasticity"] == 1.0
    assert first["stability"] == 0.0

    # Old clade now partly misclassified (F1 2/3), new clade perfect.
    second = tracker.update(
        model,
        "2021",
        {"2020": loader([0.0, 1.0], [0, 0]), "2021": loader([1.0, 1.0], [1, 1])},
        seen={0, 1},
        new={1},
    )
    assert second["per_stage"]["2020"]["macro_f1"] == pytest.approx(2 / 3)
    assert second["average_incremental_accuracy"] == pytest.approx((2 / 3 + 1.0) / 2)
    assert second["forgetting"] == pytest.approx(1 / 3)
    assert second["plasticity"] == 1.0
    assert second["stability"] == pytest.approx(2 / 3)


def test_flatten_metrics_skips_non_numeric_values():
    flat = flatten_metrics(
        {
            "macro_f1": 0.5,
            "per_clade": {"old": 0.75},
            "classes": ["old", "new"],
            "confusion_matrix": [[1, 0], [0, 1]],
        }
    )

    assert flat == {"macro_f1": 0.5, "per_clade.old": 0.75}
    assert all(isinstance(value, float) for value in flat.values())
