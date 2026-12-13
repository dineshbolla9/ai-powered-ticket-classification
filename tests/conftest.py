"""Shared fixtures: a small model trained on the committed sample (no PyTorch, no MLflow)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ticketclf.config import Settings
from ticketclf.data import prepare

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_tickets.csv"


@pytest.fixture(scope="session")
def sample_data():
    return prepare(FIXTURE)


@pytest.fixture(scope="session")
def trained(tmp_path_factory, sample_data):
    from ticketclf.train import train_all

    root = tmp_path_factory.mktemp("trained")
    settings = Settings(
        raw_csv=FIXTURE,
        processed_dir=root / "processed",
        models_dir=root / "models",
        reports_dir=root / "reports",
        mlflow_uri=f"sqlite:///{root / 'mlflow.db'}",
        embedding_model="unused",
    )
    meta = train_all(settings, sample_data, include_transformer=False, track_mlflow=False)
    return settings, meta
