import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from monitor.tracking import (  # noqa: E402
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
