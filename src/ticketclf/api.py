"""REST API: single and batch classification, model information."""

from __future__ import annotations

import io
import os
from functools import lru_cache
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ticketclf.config import Settings
from ticketclf.service import MAX_TEXT_CHARS, Predictor

MAX_UPLOAD_MB = float(os.getenv("TICKETCLF_MAX_UPLOAD_MB", "10"))

app = FastAPI(
    title="Ticket Classification API",
    version="1.0.0",
    description="Suggests a queue and priority for a support ticket. Decision support only: "
    "predictions flagged `needs_review` must be checked by a person.",
)


@lru_cache(maxsize=1)
def predictor() -> Predictor:
    return Predictor.load(Settings.from_env().models_dir)


class Ticket(BaseModel):
    subject: str = Field(default="", max_length=500)
    body: str = Field(min_length=3, max_length=MAX_TEXT_CHARS)
    explain: bool = True


class Prediction(BaseModel):
    predicted_queue: str
    queue_confidence: float
    predicted_priority: str
    priority_confidence: float
    needs_review: bool
    review_reasons: list[str]
    recommendation: str
    model_version: str
    queue_evidence: list[dict] | None = None
    priority_evidence: list[dict] | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": predictor().version}


@app.get("/model")
def model_info() -> dict:
    meta = predictor().metadata
    return {k: meta[k] for k in ("version", "trained_at", "dataset", "split_sizes", "summary", "intended_use")}


@app.post("/predict", response_model=Prediction)
def predict(ticket: Ticket) -> dict:
    return predictor().predict([ticket.subject], [ticket.body], explain=ticket.explain)[0]


@app.post("/predict/batch")
def predict_batch(file: Annotated[UploadFile, File(description="CSV with a 'body' column and optional 'subject'")]) -> StreamingResponse:
    raw = file.file.read(int(MAX_UPLOAD_MB * 1024 * 1024) + 1)
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"file larger than {MAX_UPLOAD_MB:g} MB")
    try:
        df = pd.read_csv(io.BytesIO(raw), dtype=str)
        out = predictor().predict_frame(df)
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise HTTPException(422, str(exc)) from exc
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    return StreamingResponse(
        iter([buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=classified_tickets.csv"}
    )
