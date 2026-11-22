import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import training.joint as joint  # noqa: E402
from training.joint import chosen_beta, device_for, load_hpo, write_reports  # noqa: E402

HP = {
    "lr": 1e-4,
    "weight_decay": 1e-5,
    "batch_size": 64,
    "optimizer": "adamw",
    "scheduler": "cosine",
}


def test_load_hpo(tmp_path):
    (tmp_path / "hpo_resnet50.json").write_text(json.dumps({"fcgr": {"value": 0.8, "params": HP}}))

    report = load_hpo("resnet50", tmp_path)

    assert report["fcgr"]["params"] == HP
    assert report["fcgr"]["value"] == 0.8
    with pytest.raises(FileNotFoundError):
        load_hpo("vits", tmp_path)


def test_chosen_beta(tmp_path, monkeypatch):
    path = tmp_path / "cb_tune.json"
    path.write_text(json.dumps({"fcgr": {"chosen": {"beta": 0.999}}}))
    monkeypatch.setattr(joint, "CB", type("CB", (), {"out": path})())

    assert chosen_beta("fcgr") == 0.999
    assert chosen_beta("pfcgr") == 0.0


def test_device_for():
    assert str(device_for(())) == "cpu"
    assert str(device_for((2, 3))) == "cuda:2"


def test_write_reports_groups_by_model(tmp_path):
    results = [
        {"model": "resnet50", "encoding": "fcgr", "val_macro_f1": 0.9},
        {"model": "resnet50", "encoding": "pfcgr", "val_macro_f1": 0.8},
        {"model": "vits", "encoding": "fcgr", "val_macro_f1": 0.7},
    ]

    reports = write_reports(results, tmp_path, hf_repo=None)

    assert set(reports) == {"resnet50", "vits"}
    assert set(reports["resnet50"]) == {"fcgr", "pfcgr"}
    assert json.loads((tmp_path / "joint_resnet50.json").read_text()) == reports["resnet50"]
    assert (tmp_path / "joint_vits.json").exists()
