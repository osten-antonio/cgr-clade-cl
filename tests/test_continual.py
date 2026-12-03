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
from training.continual import arrival_labels, compute_fisher, make_ewc_loss, make_lwf_loss, update_buffer, update_fisher  # noqa: E402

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

    # without a Hub repo the final model is written locally
    for result in first:
        local = tmp_path / "weights" / f"continual_{result['strategy']}_resnet50_fcgr.pt"
        assert result["weights"] == str(local)
        assert local.exists()


def _no_mlflow(*args, **kwargs):
    raise RuntimeError("disabled in tests")


def _hpo_ckpt(num_classes=2, value=0.9):
    torch.manual_seed(0)
    model = ResNet50(num_classes=num_classes, positional=False)
    return {
        "model": "resnet50", "encoding": "fcgr", "phase": "2020", "num_classes": num_classes,
        "positional": False, "params": HP, "val_macro_f1": value, "state_dict": model.state_dict(),
    }


def _hpo_run_kwargs(data_dir, tmp_path):
    hpo_dir = tmp_path / "hpo"
    hpo_dir.mkdir()
    (hpo_dir / "hpo_resnet50.json").write_text(json.dumps({"fcgr": {"value": 0.5, "params": HP}}))
    return {
        "models": ["resnet50"], "encodings": ["fcgr"], "data_dir": data_dir, "epochs": 1, "workers": 0,
        "buffer_size": 10, "hpo_dir": hpo_dir, "reports_dir": tmp_path / "reports",
        "weights_dir": tmp_path / "weights", "ckpt_dir": tmp_path / "ckpts",
    }


def test_run_starts_2020_from_hpo_weights(data_dir, tmp_path, monkeypatch, capsys):
    ckpt_dir = tmp_path / "ckpts"
    path = ckpt_dir / "hpo" / "resnet50_fcgr" / "best.pt"
    path.parent.mkdir(parents=True)
    torch.save(_hpo_ckpt(), path)

    monkeypatch.setattr(continual.tracking, "configure", _no_mlflow)
    monkeypatch.setattr(common, "chosen_beta", lambda encoding: 0.99)

    result = continual.run(strategies=("finetune",), init_from_hpo=True, **_hpo_run_kwargs(data_dir, tmp_path))[0]
    out = capsys.readouterr().out

    assert "initialised from HPO best" in out
    # 2020 was not trained: only 2021 runs an epoch
    assert out.count("epoch 1/1") == 1
    assert [h["num_classes"] for h in result["history"]] == [2, 3]
    assert len(result["history"][0]["val_macro_f1"]) == 1


def test_run_trains_2020_when_hpo_weights_missing(data_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(continual.tracking, "configure", _no_mlflow)
    monkeypatch.setattr(common, "chosen_beta", lambda encoding: 0.99)

    continual.run(strategies=("finetune",), init_from_hpo=True, **_hpo_run_kwargs(data_dir, tmp_path))
    out = capsys.readouterr().out

    assert "initialised from HPO best" not in out
    assert out.count("epoch 1/1") == 2  # 2020 and 2021 both trained


def test_run_uploads_each_phase_and_final_to_hub_only(data_dir, tmp_path, monkeypatch):
    saves, jsons = [], []

    def fake_save(repo, path, obj, **kwargs):
        saves.append((repo, path, kwargs))
        return True

    def fake_json(repo, path, obj, **kwargs):
        jsons.append((repo, path))
        return True

    monkeypatch.setattr(continual.tracking, "configure", _no_mlflow)
    monkeypatch.setattr(common, "chosen_beta", lambda encoding: 0.99)
    monkeypatch.setattr(continual.hf_ckpt, "ensure_repo", lambda repo: None)
    monkeypatch.setattr(continual.hf_ckpt, "load", lambda *a, **k: None)
    monkeypatch.setattr(continual.hf_ckpt, "save", fake_save)
    monkeypatch.setattr(continual.hf_ckpt, "save_json", fake_json)

    result = continual.run(
        strategies=("finetune",), hf_repo="fake/repo", init_from_hpo=False,
        **_hpo_run_kwargs(data_dir, tmp_path),
    )[0]

    prefix = "continual/finetune/resnet50_fcgr"
    by_path = {path: kwargs for _, path, kwargs in saves}
    for phase in ("2020", "2021"):
        assert f"{prefix}/{phase}.pt" in by_path
        assert "local_dir" not in by_path[f"{prefix}/{phase}.pt"]
    assert f"{prefix}/final.pt" in by_path
    assert "local_dir" not in by_path[f"{prefix}/final.pt"]
    # resumability mirrors stay local
    assert f"{prefix}/stage.pt" in by_path
    # resumability mirrors stay local
    assert by_path[f"{prefix}/stage.pt"]["local_dir"] == tmp_path / "ckpts"
    assert "continual/continual_finetune_resnet50_fcgr.json" in [p for _, p in jsons]
    assert result["weights"] == f"fake/repo/{prefix}/final.pt"
    # no local full-model copy when the Hub is enabled
    assert not (tmp_path / "weights" / "continual_finetune_resnet50_fcgr.pt").exists()


def test_load_hpo_weights_hf_then_local_fallback(tmp_path, monkeypatch):
    ckpt = {"val_macro_f1": 0.8, "state_dict": {}}
    monkeypatch.setattr(common.hf_ckpt, "load", lambda *a, **k: ckpt)
    assert common.load_hpo_weights("resnet50", "fcgr", hf_repo="r", weights_dir=tmp_path) == ckpt

    monkeypatch.setattr(common.hf_ckpt, "load", lambda *a, **k: None)
    assert common.load_hpo_weights("resnet50", "fcgr", weights_dir=tmp_path) is None
    torch.save({"val_macro_f1": 0.7, "state_dict": {}}, tmp_path / "resnet50_fcgr.pt")
    assert common.load_hpo_weights("resnet50", "fcgr", weights_dir=tmp_path)["val_macro_f1"] == 0.7


def test_load_hpo_weights_handles_hub_error(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("network down")

    monkeypatch.setattr(common.hf_ckpt, "load", boom)
    torch.save({"val_macro_f1": 0.6, "state_dict": {}}, tmp_path / "resnet50_fcgr.pt")
    assert common.load_hpo_weights("resnet50", "fcgr", hf_repo="r", weights_dir=tmp_path)["val_macro_f1"] == 0.6



def _two_model_kwargs(data_dir, tmp_path, tag="group"):
    hpo_dir = tmp_path / f"hpo_{tag}"
    hpo_dir.mkdir()
    for name in ("resnet50", "coatnet0"):
        (hpo_dir / f"hpo_{name}.json").write_text(json.dumps({"fcgr": {"value": 0.5, "params": HP}}))
    return {
        "models": ["resnet50", "coatnet0"], "encodings": ["fcgr"], "data_dir": data_dir,
        "epochs": 2, "workers": 0, "buffer_size": 10, "hpo_dir": hpo_dir,
        "reports_dir": tmp_path / f"reports_{tag}", "weights_dir": tmp_path / f"weights_{tag}",
        "ckpt_dir": tmp_path / f"ckpts_{tag}", "init_from_hpo": False,
    }


def test_run_groups_models_of_one_encoding(data_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(continual.tracking, "configure", _no_mlflow)
    monkeypatch.setattr(common, "chosen_beta", lambda encoding: 0.99)

    results = continual.run(strategies=("finetune",), **_two_model_kwargs(data_dir, tmp_path))
    lines = capsys.readouterr().out.splitlines()

    assert [r["model"] for r in results] == ["resnet50", "coatnet0"]  # original ordering kept
    phase_lines = [i for i, line in enumerate(lines) if "] phase 2020:" in line]
    first_epoch = min(i for i, line in enumerate(lines) if "epoch 1/2" in line)
    assert len(phase_lines) == 2 and max(phase_lines) < first_epoch  # both trainers prepared first

    order = []
    for line in lines:
        if "epoch 1/2" in line or "epoch 2/2" in line:
            model = "resnet50" if "[finetune/resnet50/fcgr]" in line else "coatnet0"
            order.append((model, 1 if "epoch 1/2" in line else 2))
    # each phase: both models at epoch 1, then both at epoch 2
    assert order == [("resnet50", 1), ("coatnet0", 1), ("resnet50", 2), ("coatnet0", 2)] * 2


def test_grouped_results_have_same_structure_as_serial(data_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(continual.tracking, "configure", _no_mlflow)
    monkeypatch.setattr(common, "chosen_beta", lambda encoding: 0.99)

    grouped = continual.run(strategies=("finetune",), **_two_model_kwargs(data_dir, tmp_path, "both"))
    serial = []
    for name in ("resnet50", "coatnet0"):
        kwargs = _two_model_kwargs(data_dir, tmp_path, name)
        kwargs["models"] = [name]
        serial.extend(continual.run(strategies=("finetune",), **kwargs))

    # interleaving two trainers changes the global RNG draw order, so compare structure
    for g, s in zip(grouped, serial):
        assert g["model"] == s["model"]
        assert [h["phase"] for h in g["history"]] == [h["phase"] for h in s["history"]]
        assert [h["num_classes"] for h in g["history"]] == [h["num_classes"] for h in s["history"]]
        assert [h["new_clades"] for h in g["history"]] == [h["new_clades"] for h in s["history"]]
        assert [x["stage"] for x in g["stages"]] == [x["stage"] for x in s["stages"]]


def test_ewc_fisher_and_grown_head_penalty(data_dir):
    first, second = arrival_labels(data_dir, ["2020", "2021"])
    train_2020 = load_stage(data_dir, "2020", "train", "fcgr", first)
    train_2021 = load_stage(data_dir, "2021", "train", "fcgr", second)

    torch.manual_seed(0)
    m1 = ResNet50(num_classes=2, positional=False)
    f1 = compute_fisher(m1, train_2020, batch_size=16, workers=0, device=torch.device("cpu"))
    assert all(torch.all(t >= 0) and torch.all(torch.isfinite(t)) for t in f1.values())
    star = {n: p.detach().clone() for n, p in m1.named_parameters() if p.requires_grad}

    m2 = ResNet50(num_classes=3, positional=False)
    load_grown(m2, m1.state_dict())
    penalty = make_ewc_loss(f1, star, ewc_lambda=100.0, device=torch.device("cpu"))
    assert float(penalty(m2)) == pytest.approx(0.0)

    with torch.no_grad():
        m2.model.fc.weight[2].add_(10.0)
    assert float(penalty(m2)) == pytest.approx(0.0)  # newly added head row is unconstrained

    with torch.no_grad():
        m2.model.fc.weight[0].add_(1.0)
    assert float(penalty(m2)) > 0.0

    f2 = compute_fisher(m2, train_2021, batch_size=16, workers=0, device=torch.device("cpu"))
    merged = update_fisher(f1, f2, gamma=0.5)
    assert merged["model.fc.weight"].shape == (3, f1["model.fc.weight"].shape[1])
    assert torch.allclose(merged["model.fc.weight"][2], f2["model.fc.weight"][2])


def test_run_ewc_and_resume(data_dir, tmp_path, monkeypatch, capsys):
    hpo_dir = tmp_path / "hpo"
    hpo_dir.mkdir()
    (hpo_dir / "hpo_resnet50.json").write_text(json.dumps({"fcgr": {"value": 0.5, "params": HP}}))

    monkeypatch.setattr(continual.tracking, "configure", _no_mlflow)
    monkeypatch.setattr(common, "chosen_beta", lambda encoding: 0.99)
    kwargs = {
        "models": ["resnet50"], "encodings": ["fcgr"], "data_dir": data_dir, "epochs": 1, "workers": 0,
        "ewc_lambda": 500.0, "ewc_gamma": 0.9, "hpo_dir": hpo_dir,
        "reports_dir": tmp_path / "reports", "weights_dir": tmp_path / "weights", "ckpt_dir": tmp_path / "ckpts",
    }

    first = continual.run(strategies=("ewc",), **kwargs)
    assert len(first) == 1
    res = first[0]
    assert res["strategy"] == "ewc"
    assert res["ewc_lambda"] == 500.0
    assert res["ewc_gamma"] == 0.9
    assert [h["num_classes"] for h in res["history"]] == [2, 3]
    assert [s["stage"] for s in res["stages"]] == ["2020", "2021"]

    capsys.readouterr()
    again = continual.run(strategies=("ewc",), **kwargs)
    out = capsys.readouterr().out
    assert "resuming after phase 2021" in out
    assert "epoch 1/1" not in out
    assert again[0]["stages"] == res["stages"]


def test_compute_fisher_scale_independent_of_batch_size():
    torch.manual_seed(0)
    x = torch.randn(512, 16)
    w = torch.randn(16, 4)
    y = (x @ w + 0.5 * torch.randn(512, 4)).argmax(1)
    model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 4))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(150):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        opt.step()

    ds = torch.utils.data.TensorDataset(x, y)

    def mean_fisher(bs):
        f = compute_fisher(model, ds, batch_size=bs, workers=0, device=torch.device("cpu"), seed=0)
        return float(sum(t.mean().item() for t in f.values()))

    f1 = mean_fisher(1)
    f32 = mean_fisher(32)
    assert f1 > 0.0
    assert 0.5 * f1 <= f32 <= 2.0 * f1


def test_main_exposes_ewc_step(monkeypatch):
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    import main  # noqa: E402

    assert "ewc" in main.STEPS
    monkeypatch.setattr(sys, "argv", ["main.py", "--steps", "ewc", "--ewc-lambda", "500", "--ewc-gamma", "0.9"])
    args = main.parse_args()
    assert args.steps == ["ewc"]
    assert args.ewc_lambda == 500.0
    assert args.ewc_gamma == 0.9


def test_lwf_distillation_loss_properties():
    torch.manual_seed(0)
    m1 = ResNet50(num_classes=2, positional=False)
    m2 = ResNet50(num_classes=3, positional=False)
    load_grown(m2, m1.state_dict())
    m2.eval()

    x = torch.randn(4, 1, 64, 64)
    y = torch.tensor([1, 2, 1, 2])
    distill = make_lwf_loss(
        "resnet50", "fcgr", m1.state_dict(), n_old=2, lwf_lambda=2.0, lwf_temp=2.0, device=torch.device("cpu")
    )
    assert float(distill(m2(x), x, y).detach()) == pytest.approx(0.0, abs=1e-6)

    with torch.no_grad():
        m2.model.fc.weight[2].add_(10.0)
    assert float(distill(m2(x), x, y).detach()) == pytest.approx(0.0, abs=1e-6)

    cb_distill = make_lwf_loss(
        "resnet50", "fcgr", m1.state_dict(), n_old=2, lwf_lambda=2.0, lwf_temp=2.0,
        device=torch.device("cpu"), cb_sample_weights=[0.0, 0.5, 1.5],
    )
    assert float(cb_distill(m2(x), x, y).detach()) == pytest.approx(0.0, abs=1e-6)

    with torch.no_grad():
        m2.model.fc.weight[0].add_(1.0)
    m2.zero_grad(set_to_none=True)
    loss = distill(m2(x), x, y)
    assert float(loss.detach()) > 0.0
    loss.backward()
    assert m2.model.fc.weight.grad[:2].abs().sum() > 0.0
    assert m2.model.fc.weight.grad[2].abs().sum() == 0.0
    assert float(cb_distill(m2(x), x, y).detach()) > 0.0


def test_run_lwf_and_resume(data_dir, tmp_path, monkeypatch, capsys):
    hpo_dir = tmp_path / "hpo"
    hpo_dir.mkdir()
    (hpo_dir / "hpo_resnet50.json").write_text(json.dumps({"fcgr": {"value": 0.5, "params": HP}}))

    monkeypatch.setattr(continual.tracking, "configure", _no_mlflow)
    monkeypatch.setattr(common, "chosen_beta", lambda encoding: 0.99)
    kwargs = {
        "models": ["resnet50"], "encodings": ["fcgr"], "data_dir": data_dir, "epochs": 1, "workers": 0,
        "lwf_lambda": 1.5, "lwf_temp": 2.0, "hpo_dir": hpo_dir,
        "reports_dir": tmp_path / "reports", "weights_dir": tmp_path / "weights", "ckpt_dir": tmp_path / "ckpts",
    }

    first = continual.run(strategies=("lwf",), **kwargs)
    assert len(first) == 1
    res = first[0]
    assert res["strategy"] == "lwf"
    assert res["lwf_lambda"] == 1.5
    assert res["lwf_temp"] == 2.0
    assert [h["num_classes"] for h in res["history"]] == [2, 3]
    assert [s["stage"] for s in res["stages"]] == ["2020", "2021"]

    capsys.readouterr()
    again = continual.run(strategies=("lwf",), **kwargs)
    out = capsys.readouterr().out
    assert "resuming after phase 2021" in out
    assert "epoch 1/1" not in out
    assert again[0]["stages"] == res["stages"]


def test_main_exposes_lwf_step(monkeypatch):
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    import main  # noqa: E402

    assert "lwf" in main.STEPS
    monkeypatch.setattr(sys, "argv", ["main.py", "--steps", "lwf"])
    args = main.parse_args()
    assert args.steps == ["lwf"]
