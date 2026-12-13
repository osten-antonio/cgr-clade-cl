"""Loaders and DataFrame helpers for continual-learning result reports."""

from __future__ import annotations

from collections import defaultdict
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from results.classes import ContinualResult, JointResult, ResultArchetype

RES_DIR = Path(__file__).resolve().parents[2] / "results"
_CLADE_F1_COLUMNS = ["strategy", "model", "encoding", "stage", "clade", "f1", "support"]


def load_result(path: str | Path) -> ResultArchetype:
    """Load a single continual-learning result JSON file into its archetype dataclass."""
    return ContinualResult.from_json(path)  # type: ignore[return-value]


def load_results(directory: str | Path = RES_DIR) -> list[ResultArchetype]:
    """Load all ``continual_*.json`` result files from ``directory`` sorted by filename.

    ``joint_*.json`` reports have a different schema and are skipped.
    """
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise FileNotFoundError(f"Results directory not found: {dir_path}")
    return [load_result(path) for path in sorted(dir_path.glob("continual_*.json"))]


def cleanup_results(directory: str | Path = RES_DIR) -> list[pd.DataFrame]:
    """Convert continual-learning result reports in ``directory`` to per-stage DataFrames."""
    dfs: list[pd.DataFrame] = []

    for res in load_results(directory):
        rows = []
        for stage in res.stages:
            current = stage.per_stage.get(stage.stage)
            rows.append(
                {
                    "stage": stage.stage,
                    "average_incremental_accuracy": stage.average_incremental_accuracy,
                    "forgetting": stage.forgetting,
                    "plasticity": stage.plasticity,
                    "stability": stage.stability,
                    "macro_f1": current.macro_f1 if current is not None else None,
                    "balanced_accuracy": current.balanced_accuracy if current is not None else None,
                }
            )
        df = pd.DataFrame(rows).set_index("stage")
        df.attrs["strategy"] = res.strategy
        df.attrs["model"] = res.model
        df.attrs["encoding"] = res.encoding
        df.attrs["source"] = res.source
        dfs.append(df)

    return dfs

def load_joint_result(path: str | Path) -> list[JointResult]:
    """Load a ``joint_{model}.json`` file (one entry per encoding) into ``JointResult`` objects."""
    path = Path(path)
    with path.open() as f:
        data = json.load(f)
    return [JointResult.from_dict(entry, source=path) for entry in data.values()]


def load_joint_results(directory: str | Path = RES_DIR) -> list[JointResult]:
    """Load all ``joint_*.json`` reports from ``directory`` sorted by filename."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise FileNotFoundError(f"Results directory not found: {dir_path}")
    return [r for path in sorted(dir_path.glob("joint_*.json")) for r in load_joint_result(path)]

def joint_summary(directory: str | Path = RES_DIR) -> pd.DataFrame:
    """One row per (model, encoding): overall val/test metrics and per-phase test macro-F1."""
    rows = []
    for res in load_joint_results(directory):
        row: dict[str, Any] = {
            "model": res.model,
            "encoding": res.encoding,
            "val_macro_f1": res.val["overall"]["macro_f1"],
            "val_balanced_accuracy": res.val["overall"]["balanced_accuracy"],
            "test_macro_f1": res.test["overall"]["macro_f1"],
            "test_balanced_accuracy": res.test["overall"]["balanced_accuracy"],
        }
        for phase, m in res.test.get("per_phase", {}).items():
            row[f"test_macro_f1_{phase}"] = m["macro_f1"]
        rows.append(row)
    return pd.DataFrame(rows).set_index(["model", "encoding"])

def load_clade_f1(directory: str | Path = RES_DIR) -> pd.DataFrame:
    """Build tidy per-clade F1 scores across joint and continual result reports."""
    rows: list[dict[str, Any]] = []

    # Joint reports store exact pooled per-clade metrics across all 60 test clades.
    for res in load_joint_results(directory):
        overall = res.test["overall"]
        per_f1 = overall["per_clade_f1"]
        per_sup = overall["per_clade_support"]
        for clade, f1 in per_f1.items():
            rows.append(
                {
                    "strategy": "joint",
                    "model": res.model,
                    "encoding": res.encoding,
                    "stage": "overall",
                    "clade": clade,
                    "f1": float(f1),
                    "support": int(per_sup[clade]),
                }
            )

    # Continual reports record per-phase metrics only, and clades often span multiple
    # yearly phases while sliced confusion matrices drop off-stage false positives.
    # Aggregate across seen phases via support-weighted mean (within ~1e-4 of exact pooled F1).
    for res in load_results(directory):
        for st in res.stages:
            weighted: dict[str, float] = defaultdict(float)
            supports: dict[str, int] = defaultdict(int)
            for metrics in st.per_stage.values():
                for clade, f1 in metrics.per_clade_f1.items():
                    sup = int(metrics.per_clade_support[clade])
                    weighted[clade] += sup * float(f1)
                    supports[clade] += sup
            for clade, total_sup in supports.items():
                agg_f1 = weighted[clade] / total_sup if total_sup > 0 else 0.0
                rows.append(
                    {
                        "strategy": res.strategy,
                        "model": res.model,
                        "encoding": res.encoding,
                        "stage": st.stage,
                        "clade": clade,
                        "f1": float(agg_f1),
                        "support": int(total_sup),
                    }
                )

    if not rows:
        return pd.DataFrame(columns=_CLADE_F1_COLUMNS)
    return pd.DataFrame(rows, columns=_CLADE_F1_COLUMNS)


if __name__ == "__main__":
    print(f"Loading results from: {RES_DIR}")
    dfs = cleanup_results()
    for df in dfs:
        print(
            f"Model: {df.attrs['model']}, "
            f"Strategy: {df.attrs['strategy']}, "
            f"Encoding: {df.attrs['encoding']}"
        )
        print(df)

    print("\nJoint training summary")
    print(joint_summary().to_string())
