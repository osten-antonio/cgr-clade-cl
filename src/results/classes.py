"""Typed frozen dataclasses for continual-learning result archetypes in ``meta/results/``."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Self


def _check_strategy(actual: Any, expected: str) -> None:
    if actual != expected:
        raise ValueError(f"Expected strategy {expected!r}, got {actual!r}")


@dataclass(frozen=True)
class TrainingParams:
    """Winning HPO training hyperparameters recorded for a run."""

    lr: float
    weight_decay: float
    batch_size: int
    optimizer: str
    scheduler: str

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainingParams:
        """Construct ``TrainingParams`` from a JSON mapping."""
        return cls(
            lr=float(data["lr"]),
            weight_decay=float(data["weight_decay"]),
            batch_size=int(data["batch_size"]),
            optimizer=str(data["optimizer"]),
            scheduler=str(data["scheduler"]),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters to a JSON-compatible dictionary."""
        return {
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "optimizer": self.optimizer,
            "scheduler": self.scheduler,
        }


@dataclass(frozen=True)
class PhaseHistory:
    """Per-phase training progression and validation macro-F1 history."""

    phase: str
    num_classes: int
    new_clades: tuple[str, ...]
    val_macro_f1: tuple[float, ...]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PhaseHistory:
        """Construct ``PhaseHistory`` from a JSON mapping."""
        return cls(
            phase=str(data["phase"]),
            num_classes=int(data["num_classes"]),
            new_clades=tuple(str(clade) for clade in data["new_clades"]),
            val_macro_f1=tuple(float(score) for score in data["val_macro_f1"]),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize phase history to a JSON-compatible dictionary."""
        return {
            "phase": self.phase,
            "num_classes": self.num_classes,
            "new_clades": list(self.new_clades),
            "val_macro_f1": list(self.val_macro_f1),
        }


@dataclass(frozen=True)
class ClassificationMetrics:
    """Per-stage classification metrics produced by ``monitor.classification_metrics``."""

    n_samples: int
    macro_f1: float
    balanced_accuracy: float
    classes: tuple[str, ...]
    per_clade_f1: dict[str, float]
    per_clade_recall: dict[str, float]
    per_clade_support: dict[str, int]
    confusion_matrix: tuple[tuple[int, ...], ...]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClassificationMetrics:
        """Construct ``ClassificationMetrics`` from a JSON mapping."""
        return cls(
            n_samples=int(data["n_samples"]),
            macro_f1=float(data["macro_f1"]),
            balanced_accuracy=float(data["balanced_accuracy"]),
            classes=tuple(str(name) for name in data["classes"]),
            per_clade_f1={str(k): float(v) for k, v in data["per_clade_f1"].items()},
            per_clade_recall={str(k): float(v) for k, v in data["per_clade_recall"].items()},
            per_clade_support={str(k): int(v) for k, v in data["per_clade_support"].items()},
            confusion_matrix=tuple(tuple(int(cell) for cell in row) for row in data["confusion_matrix"]),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize classification metrics to a JSON-compatible dictionary."""
        return {
            "n_samples": self.n_samples,
            "macro_f1": self.macro_f1,
            "balanced_accuracy": self.balanced_accuracy,
            "classes": list(self.classes),
            "per_clade_f1": dict(self.per_clade_f1),
            "per_clade_recall": dict(self.per_clade_recall),
            "per_clade_support": dict(self.per_clade_support),
            "confusion_matrix": [list(row) for row in self.confusion_matrix],
        }


@dataclass(frozen=True)
class StageResult:
    """Continual evaluation snapshot after completing a yearly phase."""

    stage: str
    per_stage: dict[str, ClassificationMetrics]
    average_incremental_accuracy: float
    forgetting: float
    per_stage_forgetting: dict[str, float]
    plasticity: float
    stability: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StageResult:
        """Construct ``StageResult`` from a JSON mapping."""
        return cls(
            stage=str(data["stage"]),
            per_stage={
                str(phase): ClassificationMetrics.from_dict(metrics)
                for phase, metrics in data["per_stage"].items()
            },
            average_incremental_accuracy=float(data["average_incremental_accuracy"]),
            forgetting=float(data["forgetting"]),
            per_stage_forgetting={str(k): float(v) for k, v in data["per_stage_forgetting"].items()},
            plasticity=float(data["plasticity"]),
            stability=float(data["stability"]),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize stage evaluation metrics to a JSON-compatible dictionary."""
        return {
            "stage": self.stage,
            "per_stage": {phase: metrics.to_dict() for phase, metrics in self.per_stage.items()},
            "average_incremental_accuracy": self.average_incremental_accuracy,
            "forgetting": self.forgetting,
            "per_stage_forgetting": dict(self.per_stage_forgetting),
            "plasticity": self.plasticity,
            "stability": self.stability,
        }


@dataclass(frozen=True, kw_only=True)
class ContinualResult:
    """Shared base schema for all continual-learning result JSON reports."""

    strategy: str
    model: str
    encoding: str
    params: TrainingParams
    beta: float
    epochs_per_phase: int
    seed: int
    phases: tuple[str, ...]
    labels: dict[str, int]
    history: tuple[PhaseHistory, ...]
    stages: tuple[StageResult, ...]
    weights: str
    source: Path | None = field(default=None, compare=False)

    @property
    def final_stage(self) -> StageResult:
        """Return the evaluation summary after the final continual phase."""
        if not self.stages:
            raise ValueError("Result contains no stages")
        return self.stages[-1]

    def stage_by_phase(self, phase: str) -> StageResult:
        """Return the ``StageResult`` matching ``phase``, or raise ``KeyError``."""
        for stage in self.stages:
            if stage.stage == phase:
                return stage
        raise KeyError(phase)

    def history_by_phase(self, phase: str) -> PhaseHistory:
        """Return the ``PhaseHistory`` matching ``phase``, or raise ``KeyError``."""
        for entry in self.history:
            if entry.phase == phase:
                return entry
        raise KeyError(phase)

    @classmethod
    def _common_kwargs(
        cls,
        data: Mapping[str, Any],
        *,
        source: Path | None = None,
    ) -> dict[str, Any]:
        return {
            "strategy": str(data["strategy"]),
            "model": str(data["model"]),
            "encoding": str(data["encoding"]),
            "params": TrainingParams.from_dict(data["params"]),
            "beta": float(data["beta"]),
            "epochs_per_phase": int(data["epochs_per_phase"]),
            "seed": int(data["seed"]),
            "phases": tuple(str(phase) for phase in data["phases"]),
            "labels": {str(clade): int(idx) for clade, idx in data["labels"].items()},
            "history": tuple(PhaseHistory.from_dict(entry) for entry in data["history"]),
            "stages": tuple(StageResult.from_dict(stage) for stage in data["stages"]),
            "weights": str(data["weights"]),
            "source": source,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        source: Path | None = None,
    ) -> ContinualResult:
        """Deserialize a result mapping, dispatching to the matching archetype when called on the base class."""
        if cls is ContinualResult:
            return _dispatch_archetype(data, source=source)
        raise NotImplementedError(f"{cls.__name__} must implement from_dict")

    @classmethod
    def from_json(cls, path: str | Path) -> Self:
        """Load and parse a continual-learning JSON report from ``path``."""
        file_path = Path(path)
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected JSON object in {file_path}, got {type(data).__name__}")
        return cls.from_dict(data, source=file_path)  # type: ignore[return-value]

    def to_dict(self) -> dict[str, Any]:
        """Serialize common report fields (excluding ``source``) to a JSON-compatible dictionary."""
        return {
            "strategy": self.strategy,
            "model": self.model,
            "encoding": self.encoding,
            "params": self.params.to_dict(),
            "beta": self.beta,
            "epochs_per_phase": self.epochs_per_phase,
            "seed": self.seed,
            "phases": list(self.phases),
            "labels": dict(self.labels),
            "history": [entry.to_dict() for entry in self.history],
            "stages": [stage.to_dict() for stage in self.stages],
            "weights": self.weights,
        }


@dataclass(frozen=True, kw_only=True)
class FinetuneResult(ContinualResult):
    """Result archetype for sequential fine-tuning (no regularization or replay buffer)."""

    strategy: Literal["finetune"] = "finetune"

    def __post_init__(self) -> None:
        _check_strategy(self.strategy, "finetune")

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        source: Path | None = None,
    ) -> FinetuneResult:
        """Construct ``FinetuneResult``, ignoring inactive sibling-strategy sentinel keys."""
        _check_strategy(data.get("strategy"), "finetune")
        return cls(**cls._common_kwargs(data, source=source))


@dataclass(frozen=True, kw_only=True)
class ReplayResult(ContinualResult):
    """Result archetype for experience replay with a class-balanced exemplar buffer."""

    buffer_size: int
    strategy: Literal["replay"] = "replay"

    def __post_init__(self) -> None:
        _check_strategy(self.strategy, "replay")

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        source: Path | None = None,
    ) -> ReplayResult:
        """Construct ``ReplayResult`` from a JSON mapping."""
        _check_strategy(data.get("strategy"), "replay")
        return cls(
            **cls._common_kwargs(data, source=source),
            buffer_size=int(data["buffer_size"]),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize replay report fields to a JSON-compatible dictionary."""
        return {**super().to_dict(), "buffer_size": self.buffer_size}


@dataclass(frozen=True, kw_only=True)
class EwcResult(ContinualResult):
    """Result archetype for Online Elastic Weight Consolidation (EWC)."""

    ewc_lambda: float
    ewc_gamma: float
    strategy: Literal["ewc"] = "ewc"

    def __post_init__(self) -> None:
        _check_strategy(self.strategy, "ewc")

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        source: Path | None = None,
    ) -> EwcResult:
        """Construct ``EwcResult``, ignoring inactive sibling-strategy sentinel keys."""
        _check_strategy(data.get("strategy"), "ewc")
        return cls(
            **cls._common_kwargs(data, source=source),
            ewc_lambda=float(data["ewc_lambda"]),
            ewc_gamma=float(data["ewc_gamma"]),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize EWC report fields to a JSON-compatible dictionary."""
        return {
            **super().to_dict(),
            "ewc_lambda": self.ewc_lambda,
            "ewc_gamma": self.ewc_gamma,
        }


@dataclass(frozen=True, kw_only=True)
class LwfResult(ContinualResult):
    """Result archetype for Learning without Forgetting (LwF)."""

    lwf_lambda: float
    lwf_temp: float
    strategy: Literal["lwf"] = "lwf"

    def __post_init__(self) -> None:
        _check_strategy(self.strategy, "lwf")

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        source: Path | None = None,
    ) -> LwfResult:
        """Construct ``LwfResult``, ignoring inactive sibling-strategy sentinel keys."""
        _check_strategy(data.get("strategy"), "lwf")
        return cls(
            **cls._common_kwargs(data, source=source),
            lwf_lambda=float(data["lwf_lambda"]),
            lwf_temp=float(data["lwf_temp"]),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize LwF report fields to a JSON-compatible dictionary."""
        return {
            **super().to_dict(),
            "lwf_lambda": self.lwf_lambda,
            "lwf_temp": self.lwf_temp,
        }


@dataclass(frozen=True, kw_only=True)
class JointResult:
    """One joint-training report for a (model, encoding) pair."""

    model: str
    encoding: str
    params: dict[str, Any]
    hpo_value: float
    beta: float
    epochs: int
    seed: int
    num_classes: int
    phases: list[str]
    n_train: int
    n_val: int
    val_macro_f1: float
    history: list[float]
    val: dict[str, Any]
    test: dict[str, Any]
    weights: str | None = None
    source: Path | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source: Path | None = None) -> JointResult:
        """Build from one encoding entry of a ``joint_{model}.json`` file."""
        return cls(
            model=data["model"],
            encoding=data["encoding"],
            params=dict(data["params"]),
            hpo_value=float(data["hpo_value"]),
            beta=float(data["beta"]),
            epochs=int(data["epochs"]),
            seed=int(data["seed"]),
            num_classes=int(data["num_classes"]),
            phases=[str(p) for p in data["phases"]],
            n_train=int(data["n_train"]),
            n_val=int(data["n_val"]),
            val_macro_f1=float(data["val_macro_f1"]),
            history=list(data.get("history", [])),
            val=data["val"],
            test=data["test"],
            weights=data.get("weights"),
            source=source,
        )


ResultArchetype = FinetuneResult | ReplayResult | EwcResult | LwfResult

ARCHETYPES: dict[str, type[ContinualResult]] = {
    "finetune": FinetuneResult,
    "replay": ReplayResult,
    "ewc": EwcResult,
    "lwf": LwfResult,
}

def _dispatch_archetype(
    data: Mapping[str, Any],
    *,
    source: Path | None = None,
) -> ResultArchetype:
    strategy = data.get("strategy")
    archetype_cls = ARCHETYPES.get(strategy) if isinstance(strategy, str) else None
    if archetype_cls is None:
        raise ValueError(f"Unknown continual result strategy: {strategy!r}")
    return archetype_cls.from_dict(data, source=source)  # type: ignore[return-value]

