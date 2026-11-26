"""Monitoring helpers: shared training metrics, MLflow tracking, Optuna dashboard."""

from . import tracking
from .metrics import (
    StageTracker,
    classification_metrics,
    evaluate,
    flatten_metrics,
    macro_f1,
    predict,
)
from .tracking import (
    artifact_root,
    configure,
    is_main_process,
    log_metrics,
    normalize_postgres_url,
    tracking_uri,
)

__all__ = [
    "StageTracker",
    "artifact_root",
    "classification_metrics",
    "configure",
    "evaluate",
    "flatten_metrics",
    "is_main_process",
    "log_metrics",
    "macro_f1",
    "normalize_postgres_url",
    "predict",
    "tracking",
    "tracking_uri",
]


def __getattr__(name):
    """Expose the Optuna dashboard lazily so importing metrics cannot create a cycle."""
    if name == "dashboard":
        from .dashboard import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
