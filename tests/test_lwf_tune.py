import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import tuning.lwf_tune as lwf_tune  # noqa: E402
from training.common import load_grown  # noqa: E402
from tuning.toy_model import ToyCNN  # noqa: E402

PHASES = {"2020": ("A", "B"), "2021": ("B", "C"), "2022": ("C", "D")}
ROWS = {"train": 16, "val": 3, "test": 3}


@pytest.fixture
def data_dir(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "stages").mkdir()
    (tmp_path / "encoded" / "scaled").mkdir(parents=True)
    for phase, clades in PHASES.items():
        for split, n in ROWS.items():
            clade_col = [c for c in clades for _ in range(n)]
            pd.DataFrame(
                {"strain": [f"{phase}/{split}/{i}" for i in range(len(clade_col))], "Nextstrain_clade": clade_col}
            ).to_csv(tmp_path / "stages" / f"{phase}_{split}.csv.zst", index=False)
            arr = rng.standard_normal((len(clade_col), 1, 64, 64)).astype(np.float32)
            np.save(tmp_path / "encoded" / "scaled" / f"{phase}_{split}_fcgr.npy", arr)
    return tmp_path


def test_lwf_tune_run_writes_report_and_ranks_lambdas(data_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(lwf_tune, "chosen_beta", lambda encoding: 0.99)
    out = tmp_path / "lwf_tune.json"
    lambdas = (0.0, 0.5, 2.0)

    report = lwf_tune.run(
        data_dir=data_dir,
        out=out,
        model="cnn",
        encodings=("fcgr",),
        lambdas=lambdas,
        temp=2.0,
        seeds=(5,),
        epochs=1,
        batch_size=16,
        subset_frac=1.0,
        workers=0,
    )

    assert out.exists()
    saved = json.loads(out.read_text())
    assert saved["model"] == "cnn"
    assert saved["temp"] == 2.0
    assert saved["lambdas"] == list(lambdas)
    fcgr = saved["fcgr"]
    assert fcgr["phases"] == ["2020", "2021", "2022"]
    assert [entry["lwf_lambda"] for entry in fcgr["grid"]] == list(lambdas)
    assert fcgr["chosen"]["lwf_lambda"] in lambdas
    assert report["fcgr"]["chosen"] == fcgr["chosen"]


def test_lwf_tune_distillation_affects_training():
    torch.manual_seed(0)
    device = torch.device("cpu")
    prev_model = ToyCNN(num_clades=2, in_ch=1).to(device)
    x = torch.randn(16, 1, 64, 64)
    y = torch.randint(1, 3, (16,))
    counts = np.array([0, 8, 8])
    teacher_logits = lwf_tune._predict_logits(prev_model, x, batch_size=16, device=device)

    torch.manual_seed(42)
    m_plain = ToyCNN(num_clades=3, in_ch=1).to(device)
    load_grown(m_plain, prev_model.state_dict())

    torch.manual_seed(42)
    m_lwf = ToyCNN(num_clades=3, in_ch=1).to(device)
    load_grown(m_lwf, prev_model.state_dict())

    torch.manual_seed(7)
    lwf_tune._train_phase(
        m_plain, x, y, counts, 0.99,
        epochs=2, batch_size=8, lr=1e-2, device=device,
        teacher_logits=None, lwf_lambda=0.0, lwf_temp=2.0,
    )

    torch.manual_seed(7)
    lwf_tune._train_phase(
        m_lwf, x, y, counts, 0.99,
        epochs=2, batch_size=8, lr=1e-2, device=device,
        teacher_logits=teacher_logits, lwf_lambda=2.0, lwf_temp=2.0,
    )

    diffs = [
        not torch.allclose(p1, p2)
        for p1, p2 in zip(m_plain.parameters(), m_lwf.parameters())
    ]
    assert any(diffs)
    assert all(torch.all(torch.isfinite(p)) for p in m_lwf.parameters())
