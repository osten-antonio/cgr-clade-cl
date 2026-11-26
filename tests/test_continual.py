import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import training.continual as continual  # noqa: E402
from data import cb_weights, load_stage  # noqa: E402
from model import ResNet50  # noqa: E402
from training import common  # noqa: E402
from training.common import load_grown  # noqa: E402
from training.continual import arrival_labels, update_buffer  # noqa: E402

# phase -> clades; B continues, C enters in 2021, A disappears
PHASES = {"2020": ("A", "B"), "2021": ("B", "C")}
ROWS = {"train": 16, "val": 3, "test": 3}
HP = {"lr": 1e-3, "weight_decay": 0.0, "batch_size": 16, "optimizer": "adam", "scheduler": "none"}


@pytest.fixture
def data_dir(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "stages").mkdir()
    (tmp_path / "encoded" / "scaled").mkdir(parents=True)
    for phase, clades in PHASES.items():
        for split, n in ROWS.items():
            clade_col = [c for c in clades for _ in range(n)]
            pd.DataFrame({"strain": [f"{phase}/{split}/{i}" for i in range(len(clade_col))],
                          "Nextstrain_clade": clade_col}).to_csv(tmp_path / "stages" / f"{phase}_{split}.csv.zst", index=False)
            for enc, ch in (("fcgr", 1), ("pfcgr", 5)):
                arr = rng.standard_normal((len(clade_col), ch, 64, 64)).astype(np.float32)
                np.save(tmp_path / "encoded" / "scaled" / f"{phase}_{split}_{enc}.npy", arr)
    return tmp_path


def test_arrival_labels_keep_old_indices(data_dir):
    first, second = arrival_labels(data_dir, ["2020", "2021"])
    assert first == {"A": 0, "B": 1}
    assert second == {"A": 0, "B": 1, "C": 2}


def test_load_grown_copies_old_rows_and_keeps_new_init():
    torch.manual_seed(0)
    old = ResNet50(num_classes=10, positional=True)
    new = ResNet50(num_classes=13, positional=True)
    fresh_rows = new.model.fc.weight[10:].detach().clone()

    load_grown(new, old.state_dict())

    assert torch.equal(new.model.fc.weight[:10], old.model.fc.weight)
    assert torch.equal(new.model.fc.bias[:10], old.model.fc.bias)
    assert torch.equal(new.model.fc.weight[10:], fresh_rows)
    assert torch.equal(new.model.conv1.weight, old.model.conv1.weight)
    with pytest.raises(ValueError):
        load_grown(ResNet50(num_classes=10, positional=False), old.state_dict())  # 5 -> 1 input channels


def test_update_buffer_is_class_balanced_and_deterministic(data_dir):
    first, second = arrival_labels(data_dir, ["2020", "2021"])
    train_2020 = load_stage(data_dir, "2020", "train", "fcgr", first)
    train_2021 = load_stage(data_dir, "2021", "train", "fcgr", second)

    seen = {}
    buffer = update_buffer([], train_2020, size=10, num_seen=2, rng=np.random.default_rng(1), seen=seen)
    assert np.bincount(np.concatenate([b.y for b in buffer])).tolist() == [5, 5]
    assert seen == {0: 16, 1: 16}

    buffer = update_buffer(buffer, train_2021, size=10, num_seen=3, rng=np.random.default_rng(2), seen=seen)
    assert np.bincount(np.concatenate([b.y for b in buffer])).tolist() == [3, 3, 3]
    assert seen == {0: 16, 1: 32, 2: 16}
    again_seen = {}
    again = update_buffer(
        update_buffer([], train_2020, 10, 2, np.random.default_rng(1), again_seen),
        train_2021, 10, 3, np.random.default_rng(2), again_seen,
    )
    assert [b.rows.tolist() for b in buffer] == [b.rows.tolist() for b in again]


def test_update_buffer_is_uniform_over_all_phases(data_dir):
    # clade B: 16 images in 2020 (5 kept) + 16 new in 2021, 3 slots -> expect half the slots from 2020
    first, second = arrival_labels(data_dir, ["2020", "2021"])
    train_2020 = load_stage(data_dir, "2020", "train", "fcgr", first)
    train_2021 = load_stage(data_dir, "2021", "train", "fcgr", second)
    old_b = []
    for seed in range(400):
        rng, seen = np.random.default_rng(seed), {}
        buffer = update_buffer(update_buffer([], train_2020, 10, 2, rng, seen), train_2021, 10, 3, rng, seen)
        old_b.append(sum(int((b.y == 1).sum()) for b in buffer if b.stage.phase == "2020"))
    assert np.mean(old_b) == pytest.approx(1.5, abs=0.15)


def test_cb_weights_zero_count_classes():
    weights = cb_weights([0, 10, 100], beta=0.99)
    assert weights[0] == 0
    assert np.all(np.isfinite(weights))
    # present classes get exactly the old formula
    n = np.array([10.0, 100.0])
    old = (1 - 0.99) / ((1 - 0.99**n) / (1 - 0.99))
    assert np.allclose(weights[1:], old / old.mean())
    assert np.allclose(cb_weights([0, 7, 3], beta=0.0), [0, 1, 1])


def test_run_finetune_and_replay_then_resume(data_dir, tmp_path, monkeypatch, capsys):
    hpo_dir = tmp_path / "hpo"
    hpo_dir.mkdir()
    (hpo_dir / "hpo_resnet50.json").write_text(json.dumps({"fcgr": {"value": 0.5, "params": HP}}))

    def no_mlflow(*args, **kwargs):
        raise RuntimeError("disabled in tests")

    monkeypatch.setattr(continual.tracking, "configure", no_mlflow)
    monkeypatch.setattr(common, "chosen_beta", lambda encoding: 0.99)
    kwargs = {
        "models": ["resnet50"], "encodings": ["fcgr"], "data_dir": data_dir, "epochs": 1, "workers": 0,
        "buffer_size": 10, "hpo_dir": hpo_dir, "reports_dir": tmp_path / "reports",
        "weights_dir": tmp_path / "weights", "ckpt_dir": tmp_path / "ckpts",
    }

    first = continual.run(strategies=("finetune", "replay"), **kwargs)

    assert [r["strategy"] for r in first] == ["finetune", "replay"]
    for result in first:
        assert [h["num_classes"] for h in result["history"]] == [2, 3]
        assert [h["new_clades"] for h in result["history"]] == [["A", "B"], ["C"]]
        assert [s["stage"] for s in result["stages"]] == ["2020", "2021"]
        assert set(result["stages"][1]["per_stage"]) == {"2020", "2021"}
        path = tmp_path / "reports" / f"continual_{result['strategy']}_resnet50_fcgr.json"
        assert json.loads(path.read_text())["stages"] == result["stages"]
    assert first[0]["buffer_size"] == 0 and first[1]["buffer_size"] == 10

    # completed jobs resume from stage.pt: no retraining, same metrics
    capsys.readouterr()
    again = continual.run(strategies=("finetune", "replay"), **kwargs)
    out = capsys.readouterr().out
    assert out.count("resuming after phase 2021") == 2
    assert "epoch 1/1" not in out
    assert [r["stages"] for r in again] == [r["stages"] for r in first]
