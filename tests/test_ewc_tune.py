import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import tuning.ewc_tune as ewc_tune  # noqa: E402
from training.common import load_grown  # noqa: E402
from tuning.toy_model import ToyViT  # noqa: E402

PHASES = {"2020": ("A", "B"), "2021": ("B", "C"), "2022": ("C", "D")}
ROWS = {"train": 16, "val": 3, "test": 3}


def test_toy_vit_shapes_and_load_grown():
    for positional, ch in ((False, 1), (True, 5)):
        m = ToyViT(num_clades=4, positional=positional)
        assert not any(isinstance(mod, (nn.Conv2d, nn.BatchNorm2d)) for mod in m.modules())
        x = torch.randn(2, ch, 64, 64)
        out = m(x)
        assert out.shape == (2, 4)

    old = ToyViT(num_clades=2, positional=False)
    grown = ToyViT(num_clades=3, positional=False)
    fresh_row = grown.head.weight[2].detach().clone()
    load_grown(grown, old.state_dict())
    assert torch.equal(grown.head.weight[:2], old.head.weight)
    assert torch.equal(grown.head.weight[2], fresh_row)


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


def test_ewc_tune_run_writes_report_and_ranks_lambdas(data_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ewc_tune, "chosen_beta", lambda encoding: 0.99)
    out = tmp_path / "ewc_tune.json"
    lambdas = (0.0, 100.0, 1000.0)

    report = ewc_tune.run(
        data_dir=data_dir,
        out=out,
        model="vit",
        encodings=("fcgr",),
        lambdas=lambdas,
        seeds=(5,),
        epochs=1,
        batch_size=16,
        subset_frac=1.0,
        workers=0,
    )

    assert out.exists()
    saved = json.loads(out.read_text())
    assert saved["model"] == "vit"
    assert saved["lambdas"] == list(lambdas)
    fcgr = saved["fcgr"]
    assert fcgr["phases"] == ["2020", "2021", "2022"]
    assert [entry["ewc_lambda"] for entry in fcgr["grid"]] == list(lambdas)
    assert fcgr["chosen"]["ewc_lambda"] in lambdas
    assert report["fcgr"]["chosen"] == fcgr["chosen"]
