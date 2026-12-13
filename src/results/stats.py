"""Statistical analysis helpers for FCGR vs. PFCGR continual clade classification."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy.stats import bootstrap, friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import SEED
from results.loading import RES_DIR, load_clade_f1, load_joint_results, load_results

_STRATEGY_ORDER = ("joint", "finetune", "ewc", "lwf", "replay")
_STRATEGY_RANK = {name: i for i, name in enumerate(_STRATEGY_ORDER)}

_ENCODING_COLUMNS = [
    "strategy",
    "stage",
    "model",
    "n_clades",
    "fcgr_f1",
    "pfcgr_f1",
    "diff_f1",
    "ci_low",
    "ci_high",
    "wilcoxon_stat",
    "p_value",
    "p_holm",
    "significant",
]
_ARCH_SUMMARY_BASE_COLUMNS = [
    "strategy",
    "encoding",
    "stage",
    "n_clades",
    "n_models",
    "friedman_stat",
    "p_value",
    "significant",
]
_ARCH_POSTHOC_COLUMNS = [
    "strategy",
    "encoding",
    "stage",
    "model_a",
    "model_b",
    "rank_a",
    "rank_b",
    "rank_diff",
    "p_nemenyi",
    "significant",
]
_STRATEGY_COLUMNS = [
    "strategy",
    "model",
    "encoding",
    "stage",
    "average_incremental_f1",
    "clade_macro_f1",
    "balanced_accuracy",
    "forgetting",
    "plasticity",
    "stability",
    "gain_over_finetune",
    "gap_to_joint",
]


class FriedmanResult(NamedTuple):
    """Omnibus clade-blocked Friedman test summary and Nemenyi pairwise post-hoc table."""

    summary: pd.DataFrame
    posthoc: pd.DataFrame


def _sort_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    key_cols = [c for c in cols if c in df.columns]
    if not key_cols:
        return df
    out = df.copy()
    if "strategy" in key_cols:
        # Keep lower bound -> continual strategies -> upper bound in canonical paper order.
        out["_strategy_order"] = out["strategy"].map(
            lambda s: (_STRATEGY_RANK.get(s, len(_STRATEGY_ORDER)), str(s))
        )
        sort_cols = ["_strategy_order" if c == "strategy" else c for c in key_cols]
        out = out.sort_values(sort_cols, kind="mergesort").drop(columns="_strategy_order")
    else:
        out = out.sort_values(key_cols, kind="mergesort")
    return out.reset_index(drop=True)


def encoding_comparison(
    directory: str | Path = RES_DIR,
    *,
    strategies: Sequence[str] | None = None,
    stages: Sequence[str] | None = None,
    n_boot: int = 10_000,
    ci: float = 0.95,
    alpha: float = 0.05,
    seed: int = SEED,
) -> pd.DataFrame:
    """Compare FCGR vs. PFCGR per architecture via clade-blocked Wilcoxon, Holm, and bootstrap CI."""
    df = load_clade_f1(directory)
    if strategies is not None:
        df = df[df["strategy"].isin(strategies)]
    if stages is not None:
        df = df[df["stage"].isin(stages)]
    if df.empty:
        return pd.DataFrame(columns=_ENCODING_COLUMNS)

    rows: list[dict[str, Any]] = []
    for (strategy, stage, model), grp in df.groupby(["strategy", "stage", "model"], sort=False):
        pivot = grp.pivot(index="clade", columns="encoding", values="f1")
        if "fcgr" not in pivot.columns or "pfcgr" not in pivot.columns:
            continue
        paired = pivot[["fcgr", "pfcgr"]]
        if paired.isna().any().any():
            missing = paired.index[paired.isna().any(axis=1)].tolist()
            raise ValueError(
                f"Mismatched clades between FCGR and PFCGR for ({strategy}, {stage}, {model}): {missing}"
            )
        if paired.empty:
            continue
        fcgr = paired["fcgr"].to_numpy(dtype=float)
        pfcgr = paired["pfcgr"].to_numpy(dtype=float)
        diff = pfcgr - fcgr

        # Macro-F1 is the arithmetic mean of clade F1s, so resampling matched clade diffs
        # yields the paired bootstrap CI on the Macro-F1 delta. Percentile avoids BCa
        # degenerate-data NaNs when all clade differences are identical (e.g. all zero).
        boot = bootstrap(
            (diff,),
            np.mean,
            n_resamples=n_boot,
            confidence_level=ci,
            method="percentile",
            rng=np.random.default_rng(seed),
        )
        ci_low = float(boot.confidence_interval.low)
        ci_high = float(boot.confidence_interval.high)

        # scipy.stats.wilcoxon raises ValueError when every paired difference is zero.
        if np.allclose(diff, 0.0):
            w_stat, p_val = 0.0, 1.0
        else:
            res = wilcoxon(pfcgr, fcgr, zero_method="wilcox", alternative="two-sided")
            w_stat, p_val = float(res.statistic), float(res.pvalue)

        rows.append(
            {
                "strategy": strategy,
                "stage": stage,
                "model": model,
                "n_clades": int(len(paired)),
                "fcgr_f1": float(fcgr.mean()),
                "pfcgr_f1": float(pfcgr.mean()),
                "diff_f1": float(diff.mean()),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "wilcoxon_stat": w_stat,
                "p_value": p_val,
            }
        )

    if not rows:
        return pd.DataFrame(columns=_ENCODING_COLUMNS)

    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    # Holm-adjust across the five architectures within each (strategy, stage) family.
    for _, idx in out.groupby(["strategy", "stage"], sort=False).groups.items():
        pvals = out.loc[idx, "p_value"].to_numpy(dtype=float)
        out.loc[idx, "p_holm"] = multipletests(pvals, method="holm")[1]
    out["significant"] = out["p_holm"] < alpha
    out = out[_ENCODING_COLUMNS]
    return _sort_frame(out, ["strategy", "stage", "model"])


def architecture_comparison(
    directory: str | Path = RES_DIR,
    *,
    strategies: Sequence[str] | None = None,
    encodings: Sequence[str] | None = None,
    stages: Sequence[str] | None = None,
    alpha: float = 0.05,
) -> FriedmanResult:
    """Compare architectures via clade-blocked Friedman and Nemenyi post-hoc tests."""
    df = load_clade_f1(directory)
    if strategies is not None:
        df = df[df["strategy"].isin(strategies)]
    if encodings is not None:
        df = df[df["encoding"].isin(encodings)]
    if stages is not None:
        df = df[df["stage"].isin(stages)]

    if df.empty:
        return FriedmanResult(
            summary=pd.DataFrame(columns=_ARCH_SUMMARY_BASE_COLUMNS),
            posthoc=pd.DataFrame(columns=_ARCH_POSTHOC_COLUMNS),
        )

    summary_rows: list[dict[str, Any]] = []
    posthoc_rows: list[dict[str, Any]] = []

    for (strategy, encoding, stage), grp in df.groupby(["strategy", "encoding", "stage"], sort=False):
        # Complete-block (clades x models) matrix so every model is paired on identical clades.
        matrix = grp.pivot(index="clade", columns="model", values="f1")
        matrix = matrix.reindex(sorted(matrix.columns), axis=1)
        if matrix.isna().any().any():
            missing = matrix.index[matrix.isna().any(axis=1)].tolist()
            raise ValueError(
                f"Mismatched clades across models for ({strategy}, {encoding}, {stage}): {missing}"
            )
        if matrix.shape[1] < 3 or matrix.shape[0] < 2:
            continue

        models = list(matrix.columns)
        # Rank 1 = highest F1 per clade, matching Demšar (2006) Friedman/Nemenyi convention.
        ranks = matrix.rank(axis=1, ascending=False).mean()
        means = matrix.mean()

        # Guard constant blocks where every model ties on every clade (friedmanchisquare yields NaN).
        arr = matrix.to_numpy(dtype=float)
        if np.allclose(arr, arr[:, :1]):
            chi2, p_val = float("nan"), 1.0
            nemenyi = pd.DataFrame(1.0, index=models, columns=models)
        else:
            stat, p = friedmanchisquare(*[matrix[m].to_numpy(dtype=float) for m in models])
            chi2 = float(stat)
            p_val = 1.0 if np.isnan(p) else float(p)
            nemenyi = sp.posthoc_nemenyi_friedman(matrix)

        row: dict[str, Any] = {
            "strategy": strategy,
            "encoding": encoding,
            "stage": stage,
            "n_clades": int(matrix.shape[0]),
            "n_models": int(matrix.shape[1]),
            "friedman_stat": chi2,
            "p_value": p_val,
            "significant": bool(p_val < alpha),
        }
        for m in models:
            row[f"rank_{m}"] = float(ranks[m])
        for m in models:
            row[f"f1_{m}"] = float(means[m])
        summary_rows.append(row)

        # Emit unique unordered pairs (upper triangle) to avoid symmetric duplicate rows.
        for i, m_a in enumerate(models):
            for m_b in models[i + 1 :]:
                p_nem = float(nemenyi.loc[m_a, m_b])
                posthoc_rows.append(
                    {
                        "strategy": strategy,
                        "encoding": encoding,
                        "stage": stage,
                        "model_a": m_a,
                        "model_b": m_b,
                        "rank_a": float(ranks[m_a]),
                        "rank_b": float(ranks[m_b]),
                        "rank_diff": float(ranks[m_a] - ranks[m_b]),
                        "p_nemenyi": p_nem,
                        "significant": bool(p_nem < alpha),
                    }
                )

    summary_df = (
        _sort_frame(pd.DataFrame(summary_rows), ["strategy", "encoding", "stage"])
        if summary_rows
        else pd.DataFrame(columns=_ARCH_SUMMARY_BASE_COLUMNS)
    )
    posthoc_df = (
        _sort_frame(
            pd.DataFrame(posthoc_rows, columns=_ARCH_POSTHOC_COLUMNS),
            ["strategy", "encoding", "stage", "model_a", "model_b"],
        )
        if posthoc_rows
        else pd.DataFrame(columns=_ARCH_POSTHOC_COLUMNS)
    )
    return FriedmanResult(summary=summary_df, posthoc=posthoc_df)


def strategy_comparison(
    directory: str | Path = RES_DIR,
    *,
    models: Sequence[str] | None = None,
    encodings: Sequence[str] | None = None,
    stages: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Summarize continual-learning metrics, bounds, and forgetting across strategies."""
    clade_df = load_clade_f1(directory)
    clade_macro_map: dict[tuple[str, str, str, str], float] = {}
    if not clade_df.empty:
        grouped = clade_df.groupby(["strategy", "model", "encoding", "stage"], sort=False)["f1"].mean()
        clade_macro_map = {tuple(k): float(v) for k, v in grouped.items()}

    rows: list[dict[str, Any]] = []
    for res in load_joint_results(directory):
        per_phase = res.test.get("per_phase", {})
        # Joint upper bound for average incremental F1 is the unweighted mean across phase test sets.
        avg_inc_f1 = (
            float(np.mean([m["macro_f1"] for m in per_phase.values()]))
            if per_phase
            else float(res.test["overall"]["macro_f1"])
        )
        rows.append(
            {
                "strategy": "joint",
                "model": res.model,
                "encoding": res.encoding,
                "stage": "overall",
                "average_incremental_f1": avg_inc_f1,
                "clade_macro_f1": float(res.test["overall"]["macro_f1"]),
                "balanced_accuracy": float(res.test["overall"]["balanced_accuracy"]),
                "forgetting": float("nan"),
                "plasticity": float("nan"),
                "stability": float("nan"),
            }
        )

    for res in load_results(directory):
        for st in res.stages:
            bal_acc = (
                float(np.mean([m.balanced_accuracy for m in st.per_stage.values()]))
                if st.per_stage
                else float("nan")
            )
            clade_f1 = clade_macro_map.get(
                (res.strategy, res.model, res.encoding, st.stage),
                float("nan"),
            )
            rows.append(
                {
                    "strategy": res.strategy,
                    "model": res.model,
                    "encoding": res.encoding,
                    "stage": st.stage,
                    "average_incremental_f1": float(st.average_incremental_accuracy),
                    "clade_macro_f1": clade_f1,
                    "balanced_accuracy": bal_acc,
                    "forgetting": float(st.forgetting),
                    "plasticity": float(st.plasticity),
                    "stability": float(st.stability),
                }
            )

    if not rows:
        return pd.DataFrame(columns=_STRATEGY_COLUMNS)

    df = pd.DataFrame(rows)

    # Compute lower/upper bound deltas before stage filtering so e.g. stages=["2025"]
    # still retains the joint "overall" reference for gap_to_joint.
    finetune_ref = {
        (r.model, r.encoding, r.stage): float(r.average_incremental_f1)
        for r in df[df["strategy"] == "finetune"].itertuples(index=False)
    }
    joint_ref = {
        (r.model, r.encoding): float(r.average_incremental_f1)
        for r in df[df["strategy"] == "joint"].itertuples(index=False)
    }

    gains: list[float] = []
    gaps: list[float] = []
    for r in df.itertuples(index=False):
        if r.strategy == "joint":
            gains.append(float("nan"))
        else:
            ft_val = finetune_ref.get((r.model, r.encoding, r.stage))
            gains.append(float(r.average_incremental_f1) - ft_val if ft_val is not None else float("nan"))
        j_val = joint_ref.get((r.model, r.encoding))
        gaps.append(float(r.average_incremental_f1) - j_val if j_val is not None else float("nan"))

    df["gain_over_finetune"] = gains
    df["gap_to_joint"] = gaps

    if models is not None:
        df = df[df["model"].isin(models)]
    if encodings is not None:
        df = df[df["encoding"].isin(encodings)]
    if stages is not None:
        df = df[df["stage"].isin(stages)]

    if df.empty:
        return pd.DataFrame(columns=_STRATEGY_COLUMNS)

    df = df[_STRATEGY_COLUMNS]
    return _sort_frame(df, ["strategy", "encoding", "stage", "model"])


if __name__ == "__main__":
    print("=== Encoding Comparison (Joint & Final Stage 2025) ===")
    enc_df = encoding_comparison(stages=["overall", "2025"])
    print(enc_df.to_string(index=False))

    print("\n=== Architecture Comparison: Friedman Summary (Joint & Final Stage 2025) ===")
    arch = architecture_comparison(stages=["overall", "2025"])
    print(arch.summary.to_string(index=False))

    print("\n=== Architecture Comparison: Significant Nemenyi Pairs (Joint & Final Stage 2025) ===")
    sig_pairs = arch.posthoc[arch.posthoc["significant"]]
    print(sig_pairs.to_string(index=False) if not sig_pairs.empty else "None")

    print("\n=== Strategy Comparison (Joint & Final Stage 2025) ===")
    strat_df = strategy_comparison(stages=["overall", "2025"])
    print(strat_df.to_string(index=False))
