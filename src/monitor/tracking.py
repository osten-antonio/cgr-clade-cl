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