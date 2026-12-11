"""Background jobs: training a workspace model, classifying a batch file, classifying pending tickets.

Jobs live in PostgreSQL (`tt_jobs`), claimed with `FOR UPDATE SKIP LOCKED`; one running job per
workspace. Runs as a thread in the API (default) or as a separate process.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd
from sqlalchemy import select, text

from saas_core.db import Database
from ticketclf.org_training import TrainingDataError, prepare_labelled, train_workspace_models
from ticketclf.service import Predictor
from ticketclf.triage.models import Dataset, Job, ModelVersion, Ticket, Workspace
from ticketclf.triage.settings import ServiceSettings
from ticketclf.triage.storage import WorkspaceFiles
from ticketclf.triage.tabular import mapped_frame, read_table

log = logging.getLogger(__name__)
CHUNK = 1000
MAX_BODY = 20_000

CLAIM_SQL = text(
    """
    select j.id from tt_jobs j
    where j.status = 'queued'
      and not exists (select 1 from tt_jobs r where r.workspace_id = j.workspace_id and r.status = 'running')
    order by j.created_at
    limit 1
    for update skip locked
    """
)


class PredictorCache:
    """Small LRU of loaded model bundles. Bundles are written by the worker only, never uploaded."""

    def __init__(self, size: int = 8) -> None:
        self._items: OrderedDict[Path, Predictor] = OrderedDict()
        self._lock = threading.Lock()
        self.size = size

    def get(self, path: Path) -> Predictor:
        with self._lock:
            if path in self._items:
                self._items.move_to_end(path)
                return self._items[path]
        predictor = Predictor(joblib.load(path))
        with self._lock:
            self._items[path] = predictor
            while len(self._items) > self.size:
                self._items.popitem(last=False)
        return predictor


CACHE = PredictorCache()


def apply_prediction(ticket: Ticket, result: dict, model: ModelVersion) -> None:
    ticket.model_id, ticket.model_version = model.id, model.version
    ticket.predicted_queue, ticket.queue_confidence = result["predicted_queue"], result["queue_confidence"]
    ticket.predicted_priority, ticket.priority_confidence = result["predicted_priority"], result["priority_confidence"]
    ticket.review_reasons = list(result["review_reasons"])
    ticket.evidence = {"queue": result.get("queue_evidence", []), "priority": result.get("priority_evidence", [])}
    ticket.status = "needs_review" if result["needs_review"] else "suggested"


def predictor_for(svc: ServiceSettings, model: ModelVersion) -> Predictor:
    path = WorkspaceFiles(svc.data_dir, model.org_id, model.workspace_id).model_path(model.artifact_name)
    return CACHE.get(path)


def _training_frame(session, ws: Workspace, files: WorkspaceFiles) -> tuple[pd.DataFrame, dict]:
    frames, sources = [], []
    datasets = session.scalars(
        select(Dataset).where(
            Dataset.workspace_id == ws.id,
            Dataset.org_id == ws.org_id,
            Dataset.kind == "labelled",
            Dataset.mapping_confirmed.is_(True),
            Dataset.original_deleted_at.is_(None),
        )
    ).all()
    for ds in datasets:
        df = mapped_frame(read_table(files.upload_path(ds.stored_name)), ds.mapping)
        frames.append(df[["subject", "body", "queue", "priority"]])
        sources.append({"dataset_id": str(ds.id), "filename": ds.filename, "rows": len(df)})
    confirmed = session.execute(
        select(Ticket.subject, Ticket.body, Ticket.final_queue, Ticket.final_priority).where(
            Ticket.workspace_id == ws.id, Ticket.org_id == ws.org_id, Ticket.status == "confirmed"
        )
    ).all()
    if confirmed:
        frames.append(pd.DataFrame(confirmed, columns=["subject", "body", "queue", "priority"]))
    if not frames:
        raise TrainingDataError("No labelled data yet: upload labelled tickets and confirm the column mapping, or review tickets.")
    return pd.concat(frames, ignore_index=True), {"datasets": sources, "confirmed_tickets": len(confirmed)}


def _train(session, job: Job, ws: Workspace, files: WorkspaceFiles) -> None:
    mv = session.get(ModelVersion, job.model_id)
    data, sources = _training_frame(session, ws, files)
    prepared = prepare_labelled(data)
    bundle, report = train_workspace_models(prepared, {"queue": ws.queue_target_accuracy, "priority": ws.priority_target_accuracy})
    report["sources"] = sources
    artifact = f"{mv.id}.joblib"
    joblib.dump(bundle, files.model_path(artifact), compress=3)
    mv.version, mv.report, mv.artifact_name, mv.status = report["version"], report, artifact, "ready"
    mv.finished_at = datetime.now(UTC)
    job.detail = {"version": mv.version, "rows_used": report["data"]["rows_used"]}


def _classify_batch(session, job: Job, ws: Workspace, files: WorkspaceFiles, svc: ServiceSettings) -> None:
    ds = session.get(Dataset, job.dataset_id)
    model = session.get(ModelVersion, job.model_id)
    predictor = predictor_for(svc, model)
    df = mapped_frame(read_table(files.upload_path(ds.stored_name)), ds.mapping)
    empty = df["body"].str.len() == 0
    rows = df[~empty]
    created = 0
    for start in range(0, len(rows), CHUNK):
        part = rows.iloc[start : start + CHUNK]
        results = predictor.predict(part["subject"].tolist(), part["body"].tolist(), explain=True)
        for (_, row), res in zip(part.iterrows(), results, strict=True):
            t = Ticket(
                org_id=ws.org_id,
                workspace_id=ws.id,
                external_id=row["external_id"][:120] or None,
                subject=row["subject"][:500],
                body=row["body"][:MAX_BODY],
                source="batch",
                dataset_id=ds.id,
                created_by=job.requested_by,
            )
            apply_prediction(t, res, model)
            session.add(t)
            created += 1
        session.flush()
    ds.status = "processed"
    skipped = int(empty.sum())
    ds.detail = f"{created} {'ticket' if created == 1 else 'tickets'} classified" + (
        f"; {skipped} {'row' if skipped == 1 else 'rows'} skipped because the text was empty." if skipped else "."
    )
    job.detail = {"created": created, "skipped_empty_rows": int(empty.sum()), "skipped_rows": (df.loc[empty, "source_row"].head(50).tolist())}


def _classify_pending(session, job: Job, ws: Workspace, svc: ServiceSettings) -> None:
    model = session.get(ModelVersion, job.model_id)
    predictor = predictor_for(svc, model)
    tickets = session.scalars(select(Ticket).where(Ticket.workspace_id == ws.id, Ticket.org_id == ws.org_id, Ticket.status == "unclassified")).all()
    for start in range(0, len(tickets), CHUNK):
        part = tickets[start : start + CHUNK]
        results = predictor.predict([t.subject for t in part], [t.body for t in part], explain=True)
        for t, res in zip(part, results, strict=True):
            apply_prediction(t, res, model)
    job.detail = {"classified": len(tickets)}


def run_once(db: Database, svc: ServiceSettings) -> bool:
    """Claim and run one queued job. Returns False when there was nothing to do."""
    with db.sync_session() as session:
        job_id = session.execute(CLAIM_SQL).scalar_one_or_none()
        if job_id is None:
            session.rollback()
            return False
        job = session.get(Job, job_id)
        job.status, job.started_at = "running", datetime.now(UTC)
        session.commit()

    with db.sync_session() as session:
        job = session.get(Job, job_id)
        ws = session.get(Workspace, job.workspace_id)
        files = WorkspaceFiles(svc.data_dir, ws.org_id, ws.id)
        files.ensure()
        try:
            if job.kind == "train":
                _train(session, job, ws, files)
            elif job.kind == "classify_batch":
                _classify_batch(session, job, ws, files, svc)
            elif job.kind == "classify_pending":
                _classify_pending(session, job, ws, svc)
            else:
                raise ValueError(f"unknown job kind {job.kind}")
            job.status = "succeeded"
        except Exception as exc:  # recorded on the job (and model / dataset); nothing partial is kept
            expected = isinstance(exc, TrainingDataError | ValueError)
            (log.warning if expected else log.exception)("job failed", extra={"job_id": str(job_id)})
            session.rollback()
            job = session.get(Job, job_id)
            message = str(exc) if expected else f"{type(exc).__name__}: {exc}"
            job.status, job.error = "failed", message[:4000]
            if job.kind == "train" and job.model_id:
                mv = session.get(ModelVersion, job.model_id)
                mv.status, mv.error, mv.finished_at = "failed", job.error, datetime.now(UTC)
            if job.kind == "classify_batch" and job.dataset_id:
                ds = session.get(Dataset, job.dataset_id)
                ds.status, ds.detail = "failed", job.error
        job.finished_at = datetime.now(UTC)
        session.commit()
    return True


def purge_expired_originals(db: Database, svc: ServiceSettings) -> int:
    removed, now = 0, datetime.now(UTC)
    with db.sync_session() as session:
        rows = session.execute(
            select(Dataset, Workspace)
            .join(Workspace, Workspace.id == Dataset.workspace_id)
            .where(Workspace.retention_days.is_not(None), Dataset.original_deleted_at.is_(None), Dataset.status != "queued")
        ).all()
        for ds, ws in rows:
            if ds.created_at > now - timedelta(days=ws.retention_days):
                continue
            path = WorkspaceFiles(svc.data_dir, ws.org_id, ws.id).upload_path(ds.stored_name)
            if path.exists():
                path.chmod(0o600)
                path.unlink()
            ds.original_deleted_at = now
            removed += 1
        session.commit()
    return removed


class WorkerThread(threading.Thread):
    def __init__(self, db: Database, svc: ServiceSettings) -> None:
        super().__init__(name="tt-worker", daemon=True)
        self.db, self.svc = db, svc
        self.stop_event = threading.Event()
        self._last_purge = 0.0

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                if time.monotonic() - self._last_purge > 3600:
                    purge_expired_originals(self.db, self.svc)
                    self._last_purge = time.monotonic()
                if not run_once(self.db, self.svc):
                    self.stop_event.wait(self.svc.worker_poll_seconds)
            except Exception:
                log.exception("worker loop error")
                self.stop_event.wait(self.svc.worker_poll_seconds)
