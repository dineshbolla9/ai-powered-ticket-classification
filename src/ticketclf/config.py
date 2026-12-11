"""Paths and settings (override with environment variables)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATASET_URL = "https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets/resolve/main/aa_dataset-tickets-multi-lang-5-2-50-version.csv"
DATASET_SHA256 = "f187c090e59581c2bbf3aa1377c8db4dd647464ecf2ae51bf8966e42e0ed6bc0"
DATASET_CITATION = "Tobi Bueck, 'customer-support-tickets' (synthetic), Hugging Face, CC BY-NC 4.0, doi:10.57967/hf/6184"

TARGETS = ("queue", "priority")
SEED = 42


@dataclass(frozen=True)
class Settings:
    raw_csv: Path
    processed_dir: Path
    models_dir: Path
    reports_dir: Path
    mlflow_uri: str
    embedding_model: str

    @classmethod
    def from_env(cls) -> Settings:
        def p(name: str, default: str) -> Path:
            v = Path(os.getenv(name, default))
            return v if v.is_absolute() else ROOT / v

        return cls(
            raw_csv=p("TICKETCLF_RAW_CSV", "data/raw/tickets.csv"),
            processed_dir=p("TICKETCLF_PROCESSED_DIR", "data/processed"),
            models_dir=p("TICKETCLF_MODELS_DIR", "models"),
            reports_dir=p("TICKETCLF_REPORTS_DIR", "reports"),
            mlflow_uri=os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"),
            embedding_model=os.getenv("TICKETCLF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        )
