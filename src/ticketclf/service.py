"""Prediction service shared by the CLI, API and UI."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ticketclf.explain import word_contributions
from ticketclf.policy import review_decision
from ticketclf.text import ticket_text
from ticketclf.train import BUNDLE_NAME, load_bundle

log = logging.getLogger(__name__)

MAX_TEXT_CHARS = 5000
MAX_BATCH_ROWS = 10_000


@dataclass
class Predictor:
    bundle: dict

    @classmethod
    def load(cls, models_dir: Path) -> Predictor:
        path = models_dir / BUNDLE_NAME
        if not path.exists():
            raise FileNotFoundError(f"model bundle not found at {path}; run `ticketclf train` first")
        bundle = load_bundle(path)
        if set(bundle.get("targets", {})) != {"queue", "priority"}:
            raise ValueError("model bundle is missing a target model")
        return cls(bundle)

    @property
    def metadata(self) -> dict:
        return self.bundle["metadata"]

    @property
    def version(self) -> str:
        return self.metadata["version"]

    def _probas(self, texts: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out = {}
        for target, spec in self.bundle["targets"].items():
            pipe = spec["pipeline"]
            proba = pipe.predict_proba(texts)
            out[target] = (pipe.classes_[proba.argmax(axis=1)], proba.max(axis=1))
        return out

    def predict(self, subjects: list[str], bodies: list[str], explain: bool = False) -> list[dict]:
        texts = [ticket_text(s, b)[:MAX_TEXT_CHARS] for s, b in zip(subjects, bodies, strict=True)]
        start = time.perf_counter()
        probas = self._probas(texts)
        q_t = self.bundle["targets"]["queue"]["threshold"]
        p_t = self.bundle["targets"]["priority"]["threshold"]
        results = []
        for i, text in enumerate(texts):
            q, qc = str(probas["queue"][0][i]), float(probas["queue"][1][i])
            p, pc = str(probas["priority"][0][i]), float(probas["priority"][1][i])
            r = {
                "predicted_queue": q,
                "queue_confidence": round(qc, 4),
                "predicted_priority": p,
                "priority_confidence": round(pc, 4),
                **review_decision(text, q, qc, p, pc, q_t, p_t),
                "model_version": self.version,
            }
            if explain:
                r["queue_evidence"] = word_contributions(self.bundle["targets"]["queue"]["pipeline"], text, q)
                r["priority_evidence"] = word_contributions(self.bundle["targets"]["priority"]["pipeline"], text, p)
            results.append(r)
        # never log ticket text: only counts and timing
        log.info("predicted", extra={"tickets": len(texts), "ms": round((time.perf_counter() - start) * 1000, 1)})
        return results

    def predict_one(self, text: str, subject: str = "") -> dict:
        return self.predict([subject], [text], explain=True)[0]

    def class_probabilities(self, text: str, subject: str = "") -> dict[str, dict[str, float]]:
        t = ticket_text(subject, text)[:MAX_TEXT_CHARS]
        out = {}
        for target, spec in self.bundle["targets"].items():
            pipe = spec["pipeline"]
            out[target] = dict(zip(map(str, pipe.classes_), map(float, pipe.predict_proba([t])[0]), strict=True))
        return out

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Batch classification. Needs a `body` (or `text`/`description`) column; `subject` is optional."""
        cols = {c.lower().strip(): c for c in df.columns}
        body_col = next((cols[c] for c in ("body", "text", "description") if c in cols), None)
        if body_col is None:
            raise ValueError("CSV needs a 'body', 'text' or 'description' column")
        if len(df) > MAX_BATCH_ROWS:
            raise ValueError(f"at most {MAX_BATCH_ROWS:,} rows per batch")
        subject_col = cols.get("subject")
        subjects = df[subject_col].fillna("").astype(str).tolist() if subject_col else [""] * len(df)
        res = pd.DataFrame(self.predict(subjects, df[body_col].fillna("").astype(str).tolist()))
        res["review_reasons"] = res["review_reasons"].map("; ".join)
        return pd.concat([df.reset_index(drop=True), res], axis=1)
