import json
import sys
from pathlib import Path

import numpy as np
import pytest

from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import SEED  # noqa: E402
from results import (  # noqa: E402
    FriedmanResult,
    architecture_comparison,
    encoding_comparison,
    load_clade_f1,
    strategy_comparison,
)

HP = {
    "lr": 1e-4,
    "weight_decay": 1e-5,
    "batch_size": 64,
    "optimizer": "adamw",
    "scheduler": "cosine",
}


def _clf_metrics(per_clade_f1: dict[str, float], per_clade_support: dict[str, int] | None = None) -> dict:
    clades = list(per_clade_f1.keys())
    sup = per_clade_support or {c: 100 for c in clades}
    macro = float(np.mean(list(per_clade_f1.values()))) if clades else 0.0
    n = len(clades)
    return {
        "n_samples": int(sum(sup.values())),
        "macro_f1": macro,
        "balanced_accuracy": macro,
        "classes": clades,
        "per_clade_f1": {c: float(v) for c, v in per_clade_f1.items()},
        "per_clade_recall": {c: float(v) for c, v in per_clade_f1.items()},
        "per_clade_support": {c: int(sup[c]) for c in clades},
        "confusion_matrix": [[0] * n for _ in range(n)],
    }


def _write_joint(
    directory: Path,
    model: str,
    entries: dict[str, tuple[dict[str, float], dict[str, float]]],
) -> None:
    """Write a synthetic joint_{model}.json with {encoding: (overall_f1s, per_phase_2020_f1s)}."""
    payload = {}
    for encoding, (overall_f1s, phase_f1s) in entries.items():
        overall = _clf_metrics(overall_f1s)
        per_phase = {
            "2020": _clf_metrics(phase_f1s),
            "2025": _clf_metrics(overall_f1s),
        }
        payload[encoding] = {
            "model": model,
            "encoding": encoding,
            "params": HP,
            "hpo_value": overall["macro_f1"],
            "beta": 0.5,
            "epochs": 10,
            "seed": 42,
            "num_classes": len(overall_f1s),
            "phases": ["2020", "2025"],
            "n_train": 1000,
            "n_val": 200,
            "val_macro_f1": overall["macro_f1"],
            "history": [overall["macro_f1"]],
            "val": {"overall": overall, "per_phase": per_phase},
            "test": {"overall": overall, "per_phase": per_phase},
            "weights": f"meta/weights/joint_{model}_{encoding}.pt",
        }
    (directory / f"joint_{model}.json").write_text(json.dumps(payload), encoding="utf-8")


def _write_continual(
    directory: Path,
    strategy: str,
    model: str,
    encoding: str,
    stages_data: dict[str, tuple[dict[str, tuple[dict[str, float], dict[str, int]]], float, float, float, float]],
) -> None:
    """Write a synthetic continual_{strategy}_{model}_{encoding}.json."""
    phases = list(stages_data.keys())
    all_clades: dict[str, int] = {}
    stages_list = []
    history_list = []

    for stage, (per_stage_map, avg_inc, forg, plast, stab) in stages_data.items():
        per_stage = {
            ph: _clf_metrics(f1s, sups)
            for ph, (f1s, sups) in per_stage_map.items()
        }
        for f1s, _ in per_stage_map.values():
            for c in f1s:
                all_clades.setdefault(c, len(all_clades))
        stages_list.append(
            {
                "stage": stage,
                "per_stage": per_stage,
                "average_incremental_accuracy": avg_inc,
                "forgetting": forg,
                "per_stage_forgetting": {},
                "plasticity": plast,
                "stability": stab,
            }
        )
        history_list.append(
            {
                "phase": stage,
                "num_classes": len(all_clades),
                "new_clades": list(per_stage_map[stage][0].keys()),
                "val_macro_f1": [avg_inc],
            }
        )

    payload = {
        "strategy": strategy,
        "model": model,
        "encoding": encoding,
        "params": HP,
        "beta": 0.5,
        "epochs_per_phase": 5,
        "seed": 42,
        "phases": phases,
        "labels": all_clades,
        "history": history_list,
        "stages": stages_list,
        "weights": f"weights/{strategy}_{model}_{encoding}.pt",
    }
    if strategy == "replay":
        payload["buffer_size"] = 500
    elif strategy == "ewc":
        payload["ewc_lambda"] = 1000.0
        payload["ewc_gamma"] = 0.9
    elif strategy == "lwf":
        payload["lwf_lambda"] = 1.0
        payload["lwf_temp"] = 2.0

    (directory / f"continual_{strategy}_{model}_{encoding}.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def test_load_clade_f1_support_weighting(tmp_path):
    _write_joint(
        tmp_path,
        "resnet50",
        {"fcgr": ({"A": 0.92, "B": 0.96}, {"A": 0.90, "B": 0.90})},
    )
    _write_continual(
        tmp_path,
        "finetune",
        "resnet50",
        "fcgr",
        {
            "2020": ({"2020": ({"A": 0.90}, {"A": 900})}, 0.90, 0.0, 0.90, 0.0),
            "2025": (
                {
                    "2020": ({"A": 0.50}, {"A": 900}),
                    "2025": ({"A": 1.00, "B": 0.80}, {"A": 100, "B": 200}),
                },
                0.70,
                0.40,
                0.80,
                0.50,
            ),
        },
    )

    df = load_clade_f1(tmp_path)
    joint_a = df[(df["strategy"] == "joint") & (df["clade"] == "A")].iloc[0]
    assert joint_a["f1"] == pytest.approx(0.92)

    ft_2025_a = df[
        (df["strategy"] == "finetune") & (df["stage"] == "2025") & (df["clade"] == "A")
    ].iloc[0]
    assert ft_2025_a["f1"] == pytest.approx((900 * 0.50 + 100 * 1.00) / 1000)
    assert ft_2025_a["support"] == 1000


def test_encoding_comparison_synthetic_and_edge_cases(tmp_path):
    clades = [f"C{i}" for i in range(10)]
    base = {c: 0.70 + 0.01 * i for i, c in enumerate(clades)}
    better = {c: min(1.0, base[c] + 0.08) for c in clades}

    # 3 models with positive diff, 1 model with zero diff, 1 incomplete pair (fcgr only)
    for m in ("m1", "m2", "m3"):
        _write_joint(tmp_path, m, {"fcgr": (base, base), "pfcgr": (better, better)})
    _write_joint(tmp_path, "m4_zero", {"fcgr": (base, base), "pfcgr": (base, base)})
    _write_joint(tmp_path, "m5_incomplete", {"fcgr": (base, base)})

    df = encoding_comparison(tmp_path, n_boot=1000)
    df_seed = encoding_comparison(tmp_path, n_boot=1000, seed=SEED)
    assert df.equals(df_seed)
    assert list(df["model"]) == ["m1", "m2", "m3", "m4_zero"]
    assert (df["n_clades"] == 10).all()

    # Zero-diff model handled cleanly without Wilcoxon ValueError or bootstrap NaN
    zero_row = df[df["model"] == "m4_zero"].iloc[0]
    assert zero_row["diff_f1"] == pytest.approx(0.0)
    assert zero_row["ci_low"] == pytest.approx(0.0)
    assert zero_row["ci_high"] == pytest.approx(0.0)
    assert zero_row["p_value"] == pytest.approx(1.0)
    assert not bool(zero_row["significant"])

    # Holm adjustment matches statsmodels across the 4 complete models in (joint, overall)
    expected_holm = multipletests(df["p_value"].to_numpy(), method="holm")[1]
    np.testing.assert_allclose(df["p_holm"].to_numpy(), expected_holm, atol=1e-12)

    pos_rows = df[df["model"].isin(["m1", "m2", "m3"])]
    assert (pos_rows["diff_f1"] > 0).all()
    assert (pos_rows["ci_low"] > 0).all()
    assert (pos_rows["p_holm"] >= pos_rows["p_value"]).all()
    assert pos_rows["significant"].all()


def test_architecture_comparison_synthetic(tmp_path):
    clades = [f"C{i}" for i in range(12)]
    offsets = {"arch_a": 0.95, "arch_b": 0.85, "arch_c": 0.75, "arch_d": 0.65, "arch_e": 0.55}
    for m, top in offsets.items():
        f1s = {c: top - 0.005 * i for i, c in enumerate(clades)}
        _write_joint(tmp_path, m, {"fcgr": (f1s, f1s)})

    res = architecture_comparison(tmp_path)
    assert isinstance(res, FriedmanResult)
    summary, posthoc = res  # verify tuple unpacking

    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["n_clades"] == 12
    assert row["n_models"] == 5
    assert row["p_value"] < 1e-4
    assert bool(row["significant"])
    assert row["rank_arch_a"] == pytest.approx(1.0)
    assert row["rank_arch_e"] == pytest.approx(5.0)

    # 5 choose 2 = 10 unique unordered pairs
    assert len(posthoc) == 10
    assert (posthoc["model_a"] < posthoc["model_b"]).all()
    ae = posthoc[(posthoc["model_a"] == "arch_a") & (posthoc["model_b"] == "arch_e")].iloc[0]
    assert ae["rank_diff"] == pytest.approx(-4.0)
    assert bool(ae["significant"])

    # Constant-across-models matrix handled without NaN crash
    const_dir = tmp_path / "const"
    const_dir.mkdir()
    flat = {c: 0.8 for c in clades}
    for m in ("arch_a", "arch_b", "arch_c"):
        _write_joint(const_dir, m, {"fcgr": (flat, flat)})
    const_res = architecture_comparison(const_dir)
    assert len(const_res.summary) == 1
    assert np.isnan(const_res.summary.iloc[0]["friedman_stat"])
    assert const_res.summary.iloc[0]["p_value"] == pytest.approx(1.0)
    assert not bool(const_res.summary.iloc[0]["significant"])


def test_strategy_comparison_synthetic_and_stage_filter(tmp_path):
    # Joint: 2 phases with phase F1s 0.90 and 0.94 -> avg_inc_f1 = 0.92
    _write_joint(
        tmp_path,
        "resnet50",
        {"fcgr": ({"A": 0.92, "B": 0.96}, {"A": 0.90, "B": 0.90})},
    )
    # Fix per_phase 2020 and 2025 explicitly by editing joint file? Better: check computed avg_inc_f1
    # In _write_joint, per_phase has 2020 (0.90) and 2025 (0.94) -> mean = 0.92.

    # Continual finetune and replay at stage 2025 with unequal clade supports across phases
    # Clade A appears in 2020 (sup=900, f1=0.50) and 2025 (sup=100, f1=1.00) -> weighted = 0.55
    _write_continual(
        tmp_path,
        "finetune",
        "resnet50",
        "fcgr",
        {
            "2020": ({"2020": ({"A": 0.90}, {"A": 900})}, 0.90, 0.0, 0.90, 0.0),
            "2025": (
                {
                    "2020": ({"A": 0.50}, {"A": 900}),
                    "2025": ({"A": 1.00, "B": 0.80}, {"A": 100, "B": 200}),
                },
                0.70,
                0.40,
                0.80,
                0.50,
            ),
        },
    )
    _write_continual(
        tmp_path,
        "replay",
        "resnet50",
        "fcgr",
        {
            "2020": ({"2020": ({"A": 0.90}, {"A": 900})}, 0.90, 0.0, 0.90, 0.0),
            "2025": (
                {
                    "2020": ({"A": 0.88}, {"A": 900}),
                    "2025": ({"A": 0.98, "B": 0.92}, {"A": 100, "B": 200}),
                },
                0.89,
                0.02,
                0.92,
                0.88,
            ),
        },
    )

    df_all = strategy_comparison(tmp_path)
    ft_2025 = df_all[(df_all["strategy"] == "finetune") & (df_all["stage"] == "2025")].iloc[0]
    # Clade A support-weighted F1 = (900*0.50 + 100*1.00)/1000 = 0.55; Clade B = 0.80 -> mean = 0.675
    assert ft_2025["clade_macro_f1"] == pytest.approx(0.675)
    assert ft_2025["gain_over_finetune"] == pytest.approx(0.0)
    assert ft_2025["gap_to_joint"] == pytest.approx(0.70 - 0.92)

    # Filtering to stages=["2025"] must still preserve gap_to_joint from joint's "overall" row
    df_2025 = strategy_comparison(tmp_path, stages=["2025"])
    assert set(df_2025["stage"]) == {"2025"}
    rp_2025 = df_2025[df_2025["strategy"] == "replay"].iloc[0]
    assert rp_2025["gain_over_finetune"] == pytest.approx(0.89 - 0.70)
    assert rp_2025["gap_to_joint"] == pytest.approx(0.89 - 0.92)


def test_mismatched_clades_raise_value_error(tmp_path):
    enc_dir = tmp_path / "enc_mismatch"
    enc_dir.mkdir()
    _write_joint(
        enc_dir,
        "m1",
        {"fcgr": ({"A": 0.9, "B": 0.8}, {"A": 0.9}), "pfcgr": ({"A": 0.9, "C": 0.8}, {"A": 0.9})},
    )
    with pytest.raises(ValueError, match="Mismatched clades between FCGR and PFCGR"):
        encoding_comparison(enc_dir)

    arch_dir = tmp_path / "arch_mismatch"
    arch_dir.mkdir()
    _write_joint(arch_dir, "m1", {"fcgr": ({"A": 0.9, "B": 0.8}, {"A": 0.9})})
    _write_joint(arch_dir, "m2", {"fcgr": ({"A": 0.8, "B": 0.7}, {"A": 0.8})})
    _write_joint(arch_dir, "m3", {"fcgr": ({"A": 0.7, "C": 0.6}, {"A": 0.7})})
    with pytest.raises(ValueError, match="Mismatched clades across models"):
        architecture_comparison(arch_dir)


def test_integration_real_results():
    res_dir = Path(__file__).resolve().parents[1] / "results"
    if not res_dir.is_dir():
        pytest.skip("results/ directory not present")

    enc_df = encoding_comparison(res_dir, n_boot=500)
    assert not enc_df.empty
    assert {"strategy", "stage", "model", "p_value", "p_holm", "ci_low", "ci_high", "significant"}.issubset(
        enc_df.columns
    )
    # All 5 models present for finetune stage 2025 and all 5 strategies loaded
    ft_2025 = enc_df[(enc_df["strategy"] == "finetune") & (enc_df["stage"] == "2025")]
    assert len(ft_2025) == 5
    assert (ft_2025["n_clades"] == 60).all()
    assert {"joint", "finetune", "ewc", "lwf", "replay"}.issubset(set(enc_df["strategy"]))

    arch = architecture_comparison(res_dir)
    assert not arch.summary.empty
    assert not arch.posthoc.empty
    joint_sum = arch.summary[arch.summary["strategy"] == "joint"]
    assert (joint_sum["n_clades"] == 60).all()
    assert (joint_sum["n_models"] == 5).all()

    strat_df = strategy_comparison(res_dir)
    assert not strat_df.empty
    joint_rows = strat_df[strat_df["strategy"] == "joint"]
    assert len(joint_rows) == 10
    assert (joint_rows["gap_to_joint"] == 0.0).all()
    assert joint_rows["clade_macro_f1"].notna().all()
