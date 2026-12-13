"""Structured dataclasses and loaders for continual-learning result reports."""

from .classes import (
    ARCHETYPES,
    ClassificationMetrics,
    ContinualResult,
    EwcResult,
    FinetuneResult,
    JointResult,
    LwfResult,
    PhaseHistory,
    ReplayResult,
    ResultArchetype,
    StageResult,
    TrainingParams,
)
from .loading import load_clade_f1, load_joint_result, load_joint_results, load_result, load_results
from .stats import (
    FriedmanResult,
    architecture_comparison,
    encoding_comparison,
    strategy_comparison,
)

__all__ = [
    "ARCHETYPES",
    "ClassificationMetrics",
    "ContinualResult",
    "EwcResult",
    "FinetuneResult",
    "FriedmanResult",
    "JointResult",
    "LwfResult",
    "PhaseHistory",
    "ReplayResult",
    "ResultArchetype",
    "StageResult",
    "TrainingParams",
    "architecture_comparison",
    "encoding_comparison",
    "load_clade_f1",
    "load_joint_result",
    "load_joint_results",
    "load_result",
    "load_results",
    "strategy_comparison",
]
