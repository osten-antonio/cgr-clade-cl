from __future__ import annotations

import os

from .metrics import flatten_metrics


def normalize_postgres_url(url, driver=None):
    """Normalize a Postgres URL for a SQLAlchemy consumer"""
    if not url:
        return url
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    if driver and url.startswith("postgresql://"):
        url = url.replace("postgresql://", f"{driver}://", 1)
    return url

def is_main_process():
    """True on rank 0; torchrun sets RANK, single-process runs default to 0."""
    return int(os.environ.get("RANK", 0)) == 0


def tracking_uri(url=None):
    """Explicit MLflow URL, MLFLOW_TRACKING_URI, or None (MLflow's local default)."""
    return normalize_postgres_url(url or os.environ.get("MLFLOW_TRACKING_URI"))

def configure(url=None, experiment=None):
    """Point MLflow at the tracking backend; returns the resolved URI."""
    import mlflow

    resolved = tracking_uri(url)
    if resolved:
        mlflow.set_tracking_uri(resolved)
    if experiment:
        mlflow.set_experiment(experiment)
    return mlflow.get_tracking_uri()


def log_metrics(metrics, step=None, only_main=True):
    if only_main and not is_main_process():
        return {}
    import mlflow

    flat = flatten_metrics(metrics)
    if flat:
        mlflow.log_metrics(flat, step=step)
    return flat
