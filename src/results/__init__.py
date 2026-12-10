"""Structured dataclasses and loaders for continual-learning result reports."""

from .classes import (
    ARCHETYPES,
    ClassificationMetrics,
    ContinualResult,
    EwcResult,
    FinetuneResult,
    LwfResult,
    PhaseHistory,
    ReplayResult,
    ResultArchetype,
    StageResult,
    TrainingParams,
)
from .loading import load_result, load_results

__all__ = [
    "ARCHETYPES",
    "ClassificationMetrics",
    "ContinualResult",
    "EwcResult",
    "FinetuneResult",
    "LwfResult",
    "PhaseHistory",
    "ReplayResult",
    "ResultArchetype",
    "StageResult",
    "TrainingParams",
    "load_result",
    "load_results",
]
