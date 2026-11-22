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
    """Explicit URL, MLFLOW_TRACKING_URI, DB_URL, or None (MLflow's local default)."""
    resolved = url or os.environ.get("MLFLOW_TRACKING_URI") or os.environ.get("DB_URL")
    return normalize_postgres_url(resolved)


def artifact_root(root=None):
    """Explicit S3 artifact root, MLFLOW_ARTIFACT_ROOT, or None (MLflow's default)."""
    return root or os.environ.get("MLFLOW_ARTIFACT_ROOT")


def configure(url=None, experiment=None, artifact_location=None):
    """Point MLflow at the tracking backend; returns the resolved URI.

    DB_URL is accepted as a fallback for the tracking backend. For S3/MinIO
    artifacts, AWS_ENDPOINT_URL is copied to MLFLOW_S3_ENDPOINT_URL (the name
    MLflow checks). Set MLFLOW_ARTIFACT_ROOT to s3://<bucket>/<prefix> to create
    a new experiment with that artifact root; an existing experiment keeps its
    own root.
    """
    import mlflow

    endpoint = os.environ.get("AWS_ENDPOINT_URL")
    if endpoint and not os.environ.get("MLFLOW_S3_ENDPOINT_URL"):
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = endpoint

    resolved = tracking_uri(url)
    if resolved:
        mlflow.set_tracking_uri(resolved)
    if experiment:
        location = artifact_root(artifact_location)
        existing = mlflow.get_experiment_by_name(experiment)
        if existing is None and location:
            mlflow.create_experiment(experiment, artifact_location=location)
        else:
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
