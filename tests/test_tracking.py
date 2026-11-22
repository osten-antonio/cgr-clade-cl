import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from monitor.tracking import (  # noqa: E402
    artifact_root,
    configure,
    is_main_process,
    log_metrics,
    normalize_postgres_url,
    tracking_uri,
)


def test_normalize_postgres_url():
    assert normalize_postgres_url("postgres://u:p@host/db") == "postgresql://u:p@host/db"
    assert (
        normalize_postgres_url("postgres://u:p@host/db", driver="postgresql+psycopg2")
        == "postgresql+psycopg2://u:p@host/db"
    )
    assert (
        normalize_postgres_url("postgresql://u:p@host/db", driver="postgresql+psycopg2")
        == "postgresql+psycopg2://u:p@host/db"
    )
    assert normalize_postgres_url("sqlite:///meta/hpo/hpo.db") == "sqlite:///meta/hpo/hpo.db"
    assert normalize_postgres_url(None) is None


def test_tracking_uri_from_env(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "postgres://u:p@host/mlflow")
    assert tracking_uri() == "postgresql://u:p@host/mlflow"
    assert tracking_uri("postgresql://u:p@host/other") == "postgresql://u:p@host/other"


def test_is_main_process(monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    assert is_main_process()
    monkeypatch.setenv("RANK", "0")
    assert is_main_process()
    monkeypatch.setenv("RANK", "2")
    assert not is_main_process()


def test_log_metrics_skips_non_main_rank(monkeypatch):
    monkeypatch.setenv("RANK", "1")
    assert log_metrics({"train": {"loss": 1.0}}) == {}


def test_tracking_uri_falls_back_to_db_url(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("DB_URL", "postgres://u:p@host/mlflow")

    assert tracking_uri() == "postgresql://u:p@host/mlflow"


def test_tracking_uri_precedence(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///explicit.db")
    monkeypatch.setenv("DB_URL", "postgresql://u:p@host/mlflow")

    assert tracking_uri() == "sqlite:///explicit.db"


def test_artifact_root_from_env(monkeypatch):
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", "s3://bucket/prefix")

    assert artifact_root() == "s3://bucket/prefix"
    assert artifact_root("s3://other") == "s3://other"


def test_configure_maps_endpoint_and_creates_s3_experiment(monkeypatch):
    import mlflow

    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://minio:9000")
    monkeypatch.delenv("MLFLOW_S3_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("DB_URL", raising=False)
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: uri)
    monkeypatch.setattr(mlflow, "get_experiment_by_name", lambda name: None)
    created = {}
    monkeypatch.setattr(
        mlflow, "create_experiment",
        lambda name, artifact_location=None: created.update(name=name, location=artifact_location) or "1",
    )
    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: "postgresql://u:p@host/mlflow")

    uri = configure("postgresql://u:p@host/mlflow", experiment="joint", artifact_location="s3://bucket/prefix")

    assert uri == "postgresql://u:p@host/mlflow"
    assert os.environ["MLFLOW_S3_ENDPOINT_URL"] == "http://minio:9000"
    assert created == {"name": "joint", "location": "s3://bucket/prefix"}
