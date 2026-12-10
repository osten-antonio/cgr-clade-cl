"""Loaders and DataFrame helpers for continual-learning result reports."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from results.classes import ContinualResult, ResultArchetype

RES_DIR = Path(__file__).resolve().parents[2] / "meta" / "results"


def load_result(path: str | Path) -> ResultArchetype:
    """Load a single continual-learning result JSON file into its archetype dataclass."""
    return ContinualResult.from_json(path)  # type: ignore[return-value]


def load_results(directory: str | Path = RES_DIR) -> list[ResultArchetype]:
    """Load all ``*.json`` result files from ``directory`` sorted by filename."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise FileNotFoundError(f"Results directory not found: {dir_path}")
    return [load_result(path) for path in sorted(dir_path.glob("*.json"))]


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


if __name__ == "__main__":
    dfs = cleanup_results()
    for df in dfs:
        print(
            f"Model: {df.attrs['model']}, "
            f"Strategy: {df.attrs['strategy']}, "
            f"Encoding: {df.attrs['encoding']}"
        )
        print(df)
