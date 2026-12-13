"""Workspace, dataset, model, ticket, review, statistics and export endpoints.

Every query filters by the caller's organisation (`ctx.org_id`); other organisations' ids return 404.
Nothing here contacts a ticket's requester: predictions are suggestions that a person confirms.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import shutil
import uuid
from datetime import UTC, datetime, timedelta
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sqlalchemy import Select, delete, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from saas_core.audit import audit, request_ip
from saas_core.core import Core
from saas_core.rbac import OrgContext
from ticketclf.text import ticket_text
from ticketclf.triage.models import Dataset, Job, ModelVersion, Ticket, Workspace
from ticketclf.triage.settings import ServiceSettings
from ticketclf.triage.storage import WorkspaceFiles, org_root
from ticketclf.triage.tabular import SUFFIXES, mapped_frame, read_table, suggest_mapping, validate_mapping
from ticketclf.triage.worker import MAX_BODY, apply_prediction, predictor_for

CHUNK = 1024 * 1024
LABEL = Field(min_length=1, max_length=120)


TicketStatus = Literal["unclassified", "needs_review", "suggested", "confirmed"]


# ---- schemas ---------------------------------------------------------------------------------------


class WorkspaceIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class WorkspacePatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    queue_target_accuracy: float | None = Field(default=None, ge=0.5, le=0.99)
    priority_target_accuracy: float | None = Field(default=None, ge=0.5, le=0.99)
    retention_days: int | None = Field(default=None, ge=1, le=3650)
    clear_retention: bool = False


class ModelSummary(BaseModel):
    id: uuid.UUID
    version: str | None
    status: str
    created_at: datetime
    finished_at: datetime | None
    activated_at: datetime | None
    error: str | None
    is_active: bool
    rows_used: int | None
    queue_f1_macro: float | None
    priority_f1_macro: float | None
    beats_baseline: dict[str, bool] | None
    drift: dict[str, dict | None] | None = None


class WorkspaceOut(BaseModel):
    id: uuid.UUID
    name: str
    queue_target_accuracy: float
    priority_target_accuracy: float
    retention_days: int | None
    created_at: datetime
    active_model: ModelSummary | None


class DatasetOut(BaseModel):
    id: uuid.UUID
    kind: str
    filename: str
    sha256: str
    size_bytes: int
    columns: list[str]
    rows_read: int
    mapping: dict | None
    mapping_confirmed: bool
    status: str
    detail: str | None
    created_at: datetime
    original_deleted_at: datetime | None


class MappingIn(BaseModel):
    mapping: dict[str, str]


class TicketIn(BaseModel):
    subject: str = Field(default="", max_length=500)
    body: str = Field(min_length=1, max_length=MAX_BODY)
    external_id: str | None = Field(default=None, max_length=120)

    @field_validator("body")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("ticket text is empty")
        return v


class ReviewIn(BaseModel):
    queue: str = LABEL
    priority: str = LABEL


class TicketOut(BaseModel):
    id: uuid.UUID
    external_id: str | None
    subject: str
    body: str
    source: str
    created_at: datetime
    status: str
    model_version: str | None
    predicted_queue: str | None
    queue_confidence: float | None
    predicted_priority: str | None
    priority_confidence: float | None
    review_reasons: list[str]
    evidence: dict | None
    final_queue: str | None
    final_priority: str | None
    corrected: bool | None
    reviewed_at: datetime | None


class JobOut(BaseModel):
    id: uuid.UUID
    kind: str
    status: str
    dataset_id: uuid.UUID | None
    model_id: uuid.UUID | None
    detail: dict | None
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


def safe_filename(name: str | None) -> str:
    base = (name or "upload").replace("\\", "/").rsplit("/", 1)[-1]
    base = re.sub(r"[^\w.\- ]+", "_", base).strip(" .") or "upload"
    return base[:200]


def _summary(mv: ModelVersion, active_id: uuid.UUID | None) -> ModelSummary:
    rep = mv.report or {}
    t = rep.get("targets", {})
    drift = None
    if t:
        queue_drift = t.get("queue", {}).get("drift")
        priority_drift = t.get("priority", {}).get("drift")
        if queue_drift or priority_drift:
            drift = {"queue": queue_drift, "priority": priority_drift}
    return ModelSummary(
        id=mv.id,
        version=mv.version,
        status=mv.status,
        created_at=mv.created_at,
        finished_at=mv.finished_at,
        activated_at=mv.activated_at,
        error=mv.error,
        is_active=mv.id == active_id,
        rows_used=rep.get("data", {}).get("rows_used"),
        queue_f1_macro=t.get("queue", {}).get("test", {}).get("f1_macro"),
        priority_f1_macro=t.get("priority", {}).get("test", {}).get("f1_macro"),
        beats_baseline={k: v.get("beats_baseline", False) for k, v in t.items()} if t else None,
        drift=drift,
    )


def _drift_info(mv: ModelVersion, previous_report: dict | None) -> dict | None:
    """Compute drift between current model's confidence distribution and previous model's."""
    if previous_report is None:
        return None
    curr = mv.report or {}
    prev = previous_report
    curr_dist = (curr.get("targets", {}) or {}).get("queue", {}).get("confidence_distribution")
    prev_dist = prev.get("targets", {}).get("queue", {}).get("confidence_distribution")
    if curr_dist is None or prev_dist is None:
        return None
    return {
        "queue": {
            "mean_shift": _mean_shift(curr_dist, prev_dist),
            "distribution_change": _distribution_change(curr_dist, prev_dist),
        }
    }


def _mean_shift(curr: dict[str, int | float], prev: dict[str, int | float]) -> float | None:
    """Compute approximate mean shift from bin distributions."""
    curr_mean = curr.get("mean")
    prev_mean = prev.get("mean")
    if curr_mean is not None and prev_mean is not None:
        return round(curr_mean - prev_mean, 4)
    return None


def _distribution_change(curr: dict[str, int | float], prev: dict[str, int | float]) -> dict[str, int | None]:
    """Compute per-bin differences between two histograms."""
    result = {}
    for key in set(curr.keys()) | set(prev.keys()):
        c = curr.get(key, 0)
        p = prev.get(key, 0)
        if c != p:
            result[key] = c - p
    return result


def _drift_info(mv: ModelVersion, previous_report: dict | None) -> dict | None:
    """Compute drift between current model's confidence distribution and previous model's."""
    if previous_report is None:
        return None
    curr = mv.report or {}
    prev = previous_report
    curr_dist = (curr.get("targets", {}) or {}).get("queue", {}).get("confidence_distribution")
    prev_dist = prev.get("targets", {}).get("queue", {}).get("confidence_distribution")
    if curr_dist is None or prev_dist is None:
        return None
    return {
        "queue": {
            "mean_shift": _mean_shift(curr_dist, prev_dist),
            "distribution_change": _distribution_change(curr_dist, prev_dist),
        }
    }


def _ticket_out(t: Ticket) -> TicketOut:
    return TicketOut(**{f: getattr(t, f) for f in TicketOut.model_fields if f != "review_reasons"}, review_reasons=t.review_reasons or [])


def _csv_safe(v):
    return "'" + v if isinstance(v, str) and v[:1] in "=+-@\t\r" else v


def build_router(core: Core, svc: ServiceSettings) -> APIRouter:
    r = APIRouter(prefix="/api/orgs/{org_id}/workspaces", tags=["ticket triage"])
    session_dep = Depends(core.db.session)

    def ctx_dep(permission: str):
        return Depends(core.org_context(permission))

    def act(ctx: OrgContext) -> dict:
        return {"org_id": ctx.org_id, "user_id": ctx.user_id, "api_key_id": ctx.api_key_id}

    def files_for(ws: Workspace) -> WorkspaceFiles:
        return WorkspaceFiles(svc.data_dir, ws.org_id, ws.id)

    async def get_ws(session: AsyncSession, ctx: OrgContext, ws_id: uuid.UUID) -> Workspace:
        ws = (await session.execute(select(Workspace).where(Workspace.id == ws_id, Workspace.org_id == ctx.org_id))).scalar_one_or_none()
        if ws is None:
            raise HTTPException(404, "Not found")
        return ws

    async def get_owned(session: AsyncSession, model, ctx: OrgContext, ws: Workspace, obj_id: uuid.UUID):
        obj = (
            await session.execute(select(model).where(model.id == obj_id, model.workspace_id == ws.id, model.org_id == ctx.org_id))
        ).scalar_one_or_none()
        if obj is None:
            raise HTTPException(404, "Not found")
        return obj

    async def active_model(session: AsyncSession, ws: Workspace) -> ModelVersion | None:
        if ws.active_model_id is None:
            return None
        return (
            await session.execute(select(ModelVersion).where(ModelVersion.id == ws.active_model_id, ModelVersion.org_id == ws.org_id))
        ).scalar_one_or_none()

    async def ws_out(session: AsyncSession, ws: Workspace) -> WorkspaceOut:
        mv = await active_model(session, ws)
        return WorkspaceOut(
            id=ws.id,
            name=ws.name,
            queue_target_accuracy=ws.queue_target_accuracy,
            priority_target_accuracy=ws.priority_target_accuracy,
            retention_days=ws.retention_days,
            created_at=ws.created_at,
            active_model=_summary(mv, ws.active_model_id) if mv else None,
        )

    async def busy(session: AsyncSession, ws: Workspace, kind: str) -> bool:
        q = select(func.count()).select_from(Job).where(Job.workspace_id == ws.id, Job.kind == kind, Job.status.in_(["queued", "running"]))
        return bool((await session.execute(q)).scalar_one())

    # ---- workspaces -----------------------------------------------------------------------------

    @r.post("", response_model=WorkspaceOut, status_code=201)
    async def create_ws(body: WorkspaceIn, request: Request, ctx: OrgContext = ctx_dep("workspace:manage"), session: AsyncSession = session_dep):
        ws = Workspace(org_id=ctx.org_id, name=body.name.strip(), created_by=ctx.user_id, queue_target_accuracy=0.85, priority_target_accuracy=0.75)
        session.add(ws)
        await session.flush()
        audit(session, "workspace.created", **act(ctx), target_type="workspace", target_id=ws.id, details={"name": ws.name}, ip=request_ip(request))
        await session.commit()
        return await ws_out(session, ws)

    @r.get("", response_model=list[WorkspaceOut])
    async def list_ws(ctx: OrgContext = ctx_dep("data:read"), session: AsyncSession = session_dep):
        rows = (await session.execute(select(Workspace).where(Workspace.org_id == ctx.org_id).order_by(Workspace.created_at))).scalars().all()
        return [await ws_out(session, w) for w in rows]

    @r.get("/{ws_id}", response_model=WorkspaceOut)
    async def get_one(ws_id: uuid.UUID, ctx: OrgContext = ctx_dep("data:read"), session: AsyncSession = session_dep):
        return await ws_out(session, await get_ws(session, ctx, ws_id))

    @r.patch("/{ws_id}", response_model=WorkspaceOut)
    async def update_ws(
        ws_id: uuid.UUID, body: WorkspacePatch, request: Request, ctx: OrgContext = ctx_dep("workspace:manage"), session: AsyncSession = session_dep
    ):
        ws = await get_ws(session, ctx, ws_id)
        changes = {}
        for field in ("name", "queue_target_accuracy", "priority_target_accuracy", "retention_days"):
            value = getattr(body, field)
            if value is not None and value != getattr(ws, field):
                changes[field] = [getattr(ws, field), value]
                setattr(ws, field, value.strip() if isinstance(value, str) else value)
        if body.clear_retention and ws.retention_days is not None:
            changes["retention_days"] = [ws.retention_days, None]
            ws.retention_days = None
        if changes:
            audit(session, "workspace.updated", **act(ctx), target_type="workspace", target_id=ws.id, details=changes, ip=request_ip(request))
        await session.commit()
        return await ws_out(session, ws)

    @r.delete("/{ws_id}", status_code=204)
    async def delete_ws(ws_id: uuid.UUID, request: Request, ctx: OrgContext = ctx_dep("workspace:manage"), session: AsyncSession = session_dep):
        ws = await get_ws(session, ctx, ws_id)
        await session.delete(ws)
        audit(session, "workspace.deleted", **act(ctx), target_type="workspace", target_id=ws.id, details={"name": ws.name}, ip=request_ip(request))
        await session.commit()
        await run_in_threadpool(files_for(ws).purge)

    # ---- datasets (uploaded files) ----------------------------------------------------------------

    @r.post("/{ws_id}/datasets", response_model=DatasetOut, status_code=201)
    async def upload(
        ws_id: uuid.UUID,
        request: Request,
        kind: Literal["labelled", "batch"] = Form(...),
        file: UploadFile = File(...),
        ctx: OrgContext = ctx_dep("data:write"),
        session: AsyncSession = session_dep,
    ):
        ws = await get_ws(session, ctx, ws_id)
        filename = safe_filename(file.filename)
        suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if suffix not in SUFFIXES:
            raise HTTPException(400, f"Upload a {' or '.join(sorted(SUFFIXES))} file")
        files = files_for(ws)
        await run_in_threadpool(files.ensure)
        ds_id = uuid.uuid4()
        stored = f"{ds_id.hex}{suffix}"
        path = files.upload_path(stored)
        digest, size, limit = hashlib.sha256(), 0, svc.max_upload_mb * 1024 * 1024
        with path.open("wb") as out:
            while chunk := await file.read(CHUNK):
                size += len(chunk)
                if size > limit:
                    out.close()
                    path.unlink(missing_ok=True)
                    raise HTTPException(413, f"File is larger than {svc.max_upload_mb} MB")
                digest.update(chunk)
                out.write(chunk)
        if size == 0:
            path.unlink(missing_ok=True)
            raise HTTPException(400, "The file is empty")
        try:
            df = await run_in_threadpool(read_table, path)
        except Exception as exc:  # unreadable files are rejected, not stored
            path.unlink(missing_ok=True)
            raise HTTPException(400, f"Could not read the file: {exc}") from exc
        path.chmod(0o440)  # originals are never modified
        cols = list(df.columns)
        ds = Dataset(
            id=ds_id,
            org_id=ctx.org_id,
            workspace_id=ws.id,
            kind=kind,
            filename=filename,
            stored_name=stored,
            sha256=digest.hexdigest(),
            size_bytes=size,
            columns=cols,
            rows_read=len(df),
            mapping=suggest_mapping(cols),
            mapping_confirmed=False,
            status="uploaded",
            uploaded_by=ctx.user_id,
        )
        session.add(ds)
        audit(
            session,
            "dataset.uploaded",
            **act(ctx),
            target_type="dataset",
            target_id=ds.id,
            details={"filename": filename, "kind": kind, "rows": len(df), "sha256": ds.sha256},
            ip=request_ip(request),
        )
        await session.commit()
        return DatasetOut.model_validate(ds, from_attributes=True)

    @r.get("/{ws_id}/datasets", response_model=list[DatasetOut])
    async def list_datasets(ws_id: uuid.UUID, ctx: OrgContext = ctx_dep("data:read"), session: AsyncSession = session_dep):
        ws = await get_ws(session, ctx, ws_id)
        rows = (
            await session.execute(
                select(Dataset).where(Dataset.workspace_id == ws.id, Dataset.org_id == ctx.org_id).order_by(Dataset.created_at.desc())
            )
        ).scalars()
        return [DatasetOut.model_validate(d, from_attributes=True) for d in rows]

    @r.get("/{ws_id}/datasets/{ds_id}/preview")
    async def preview(ws_id: uuid.UUID, ds_id: uuid.UUID, ctx: OrgContext = ctx_dep("data:read"), session: AsyncSession = session_dep):
        """First rows as mapped, plus label counts and empty-text rows, so the mapping can be checked."""
        ws = await get_ws(session, ctx, ws_id)
        ds = await get_owned(session, Dataset, ctx, ws, ds_id)
        if ds.original_deleted_at:
            raise HTTPException(410, "The original file was deleted under the retention policy")
        df = await run_in_threadpool(read_table, files_for(ws).upload_path(ds.stored_name))
        mapping = {k: v for k, v in (ds.mapping or {}).items() if v in df.columns}
        m = mapped_frame(df, mapping)
        out = {
            "rows": m.head(15).to_dict(orient="records"),
            "rows_total": len(m),
            "empty_text_rows": int((m["body"] == "").sum()) if mapping.get("body") else None,
            "label_counts": {},
        }
        for field in ("queue", "priority"):
            if mapping.get(field):
                vc = m[field].replace("", "(empty)").value_counts()
                out["label_counts"][field] = {str(k): int(v) for k, v in vc.head(40).items()}
        return out

    @r.put("/{ws_id}/datasets/{ds_id}/mapping", response_model=DatasetOut)
    async def confirm_mapping(
        ws_id: uuid.UUID,
        ds_id: uuid.UUID,
        body: MappingIn,
        request: Request,
        ctx: OrgContext = ctx_dep("data:write"),
        session: AsyncSession = session_dep,
    ):
        ws = await get_ws(session, ctx, ws_id)
        ds = await get_owned(session, Dataset, ctx, ws, ds_id)
        if ds.status not in {"uploaded", "ready", "failed"}:
            raise HTTPException(409, "This file has already been processed")
        mapping = {k: v for k, v in body.mapping.items() if v}
        try:
            validate_mapping(mapping, ds.columns, ds.kind)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        ds.mapping, ds.mapping_confirmed, ds.status, ds.detail = mapping, True, "ready", None
        audit(
            session,
            "dataset.mapping_confirmed",
            **act(ctx),
            target_type="dataset",
            target_id=ds.id,
            details={"mapping": mapping},
            ip=request_ip(request),
        )
        await session.commit()
        return DatasetOut.model_validate(ds, from_attributes=True)

    @r.post("/{ws_id}/datasets/{ds_id}/classify", response_model=JobOut, status_code=202)
    async def classify_dataset(
        ws_id: uuid.UUID, ds_id: uuid.UUID, request: Request, ctx: OrgContext = ctx_dep("data:write"), session: AsyncSession = session_dep
    ):
        ws = await get_ws(session, ctx, ws_id)
        ds = await get_owned(session, Dataset, ctx, ws, ds_id)
        if ds.kind != "batch":
            raise HTTPException(409, "Only batch files are classified; labelled files are used for training")
        if not ds.mapping_confirmed or ds.status != "ready":
            raise HTTPException(409, "Confirm the column mapping first" if not ds.mapping_confirmed else "This file has already been processed")
        mv = await active_model(session, ws)
        if mv is None:
            raise HTTPException(409, "Train and activate a model first")
        job = Job(org_id=ctx.org_id, workspace_id=ws.id, kind="classify_batch", dataset_id=ds.id, model_id=mv.id, requested_by=ctx.user_id)
        session.add(job)
        ds.status = "queued"
        audit(session, "dataset.classify_requested", **act(ctx), target_type="dataset", target_id=ds.id, ip=request_ip(request))
        await session.commit()
        return JobOut.model_validate(job, from_attributes=True)

    @r.delete("/{ws_id}/datasets/{ds_id}", status_code=204)
    async def delete_dataset(
        ws_id: uuid.UUID, ds_id: uuid.UUID, request: Request, ctx: OrgContext = ctx_dep("workspace:manage"), session: AsyncSession = session_dep
    ):
        """Deletes the uploaded original. Tickets already created from it are kept."""
        ws = await get_ws(session, ctx, ws_id)
        ds = await get_owned(session, Dataset, ctx, ws, ds_id)
        if ds.status == "queued":
            raise HTTPException(409, "The file is being processed")
        path = files_for(ws).upload_path(ds.stored_name)
        await session.delete(ds)
        audit(
            session, "dataset.deleted", **act(ctx), target_type="dataset", target_id=ds.id, details={"filename": ds.filename}, ip=request_ip(request)
        )
        await session.commit()
        if path.exists():
            path.chmod(0o600)
            path.unlink()

    # ---- models ---------------------------------------------------------------------------------

    @r.post("/{ws_id}/models/train", response_model=JobOut, status_code=202)
    async def train(ws_id: uuid.UUID, request: Request, ctx: OrgContext = ctx_dep("data:write"), session: AsyncSession = session_dep):
        ws = await get_ws(session, ctx, ws_id)
        if await busy(session, ws, "train"):
            raise HTTPException(409, "A model is already being trained")
        mv = ModelVersion(org_id=ctx.org_id, workspace_id=ws.id, status="training", trained_by=ctx.user_id)
        session.add(mv)
        await session.flush()
        job = Job(org_id=ctx.org_id, workspace_id=ws.id, kind="train", model_id=mv.id, requested_by=ctx.user_id)
        session.add(job)
        audit(session, "model.training_requested", **act(ctx), target_type="model", target_id=mv.id, ip=request_ip(request))
        await session.commit()
        return JobOut.model_validate(job, from_attributes=True)

    @r.get("/{ws_id}/models", response_model=list[ModelSummary])
    async def list_models(ws_id: uuid.UUID, ctx: OrgContext = ctx_dep("data:read"), session: AsyncSession = session_dep):
        ws = await get_ws(session, ctx, ws_id)
        rows = (
            await session.execute(
                select(ModelVersion)
                .where(ModelVersion.workspace_id == ws.id, ModelVersion.org_id == ctx.org_id)
                .order_by(ModelVersion.created_at.desc())
            )
        ).scalars()
        return [_summary(m, ws.active_model_id) for m in rows]

    @r.get("/{ws_id}/models/{model_id}")
    async def model_report(ws_id: uuid.UUID, model_id: uuid.UUID, ctx: OrgContext = ctx_dep("data:read"), session: AsyncSession = session_dep):
        ws = await get_ws(session, ctx, ws_id)
        mv = await get_owned(session, ModelVersion, ctx, ws, model_id)
        previous_mv = (
            await session.execute(select(ModelVersion).where(ModelVersion.id == ws.active_model_id, ModelVersion.org_id == ws.org_id))
            .scalar_one_or_none()
        ) if ws.active_model_id and ws.active_model_id != mv.id else None
        previous_report = previous_mv.report if previous_mv else None
        drift = _drift_info(mv, previous_report)
        return {"summary": _summary(mv, ws.active_model_id).model_dump(mode="json"), "report": mv.report, "drift": drift}

    @r.post("/{ws_id}/models/{model_id}/activate", response_model=WorkspaceOut)
    async def activate(
        ws_id: uuid.UUID, model_id: uuid.UUID, request: Request, ctx: OrgContext = ctx_dep("workspace:manage"), session: AsyncSession = session_dep
    ):
        """A person decides which model version classifies new tickets (after reading its evaluation)."""
        ws = await get_ws(session, ctx, ws_id)
        mv = await get_owned(session, ModelVersion, ctx, ws, model_id)
        if mv.status != "ready":
            raise HTTPException(409, "Only a successfully trained model can be activated")
        previous_model_id = ws.active_model_id
        previous_mv = (
            await session.execute(select(ModelVersion).where(ModelVersion.id == previous_model_id, ModelVersion.org_id == ws.org_id))
            .scalar_one_or_none()
        ) if previous_model_id else None
        previous_report = previous_mv.report if previous_mv else None
        ws.active_model_id, mv.activated_at = mv.id, datetime.now(UTC)
        drift = _drift_info(mv, previous_report)
        if drift:
            mv.report = _add_drift_to_report(mv.report, drift)
        pending = (
            await session.execute(select(func.count()).select_from(Ticket).where(Ticket.workspace_id == ws.id, Ticket.status == "unclassified"))
        ).scalar_one()
        if pending and not await busy(session, ws, "classify_pending"):
            session.add(Job(org_id=ctx.org_id, workspace_id=ws.id, kind="classify_pending", model_id=mv.id, requested_by=ctx.user_id))
        audit(
            session,
            "model.activated",
            **act(ctx),
            target_type="model",
            target_id=mv.id,
            details={"version": mv.version, "previous_model_id": str(previous_model_id) if previous_model_id else None},
            ip=request_ip(request),
        )
        await session.commit()
        return await ws_out(session, ws)


def _add_drift_to_report(report: dict, drift: dict) -> dict:
    """Merge drift metrics into the model's report under a 'drift' key."""
    targets = report.get("targets", {}) or {}
    for target_name, target_drift in drift.items():
        if target_name not in targets:
            targets[target_name] = {}
        targets[target_name]["drift"] = target_drift
    report["targets"] = targets
    return report

    # ---- tickets --------------------------------------------------------------------------------

    @r.post("/{ws_id}/tickets", response_model=TicketOut, status_code=201)
    async def create_ticket(
        ws_id: uuid.UUID, body: TicketIn, request: Request, ctx: OrgContext = ctx_dep("data:write"), session: AsyncSession = session_dep
    ):
        ws = await get_ws(session, ctx, ws_id)
        t = Ticket(
            org_id=ctx.org_id,
            workspace_id=ws.id,
            external_id=(body.external_id or "").strip() or None,
            subject=body.subject.strip(),
            body=body.body.strip(),
            source="api" if ctx.api_key_id else "manual",
            created_by=ctx.user_id,
            status="unclassified",
            review_reasons=[],
        )
        mv = await active_model(session, ws)
        if mv is not None:
            predictor = await run_in_threadpool(predictor_for, svc, mv)
            result = (await run_in_threadpool(predictor.predict, [t.subject], [t.body], True))[0]
            apply_prediction(t, result, mv)
        session.add(t)
        await session.flush()
        audit(
            session,
            "ticket.created",
            **act(ctx),
            target_type="ticket",
            target_id=t.id,
            details={"source": t.source, "status": t.status},
            ip=request_ip(request),
        )
        await session.commit()
        return _ticket_out(t)

    def ticket_query(ws: Workspace, ctx: OrgContext, status: str | None, queue: str | None, priority: str | None, q: str | None) -> Select:
        stmt = select(Ticket).where(Ticket.workspace_id == ws.id, Ticket.org_id == ctx.org_id)
        if status:
            stmt = stmt.where(Ticket.status == status)
        if queue:
            stmt = stmt.where(func.coalesce(Ticket.final_queue, Ticket.predicted_queue) == queue)
        if priority:
            stmt = stmt.where(func.coalesce(Ticket.final_priority, Ticket.predicted_priority) == priority)
        if q:
            like = "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            stmt = stmt.where(
                or_(Ticket.subject.ilike(like, escape="\\"), Ticket.body.ilike(like, escape="\\"), Ticket.external_id.ilike(like, escape="\\"))
            )
        return stmt

    @r.get("/{ws_id}/tickets")
    async def list_tickets(
        ws_id: uuid.UUID,
        status: TicketStatus | None = None,
        queue: str | None = Query(default=None, max_length=120),
        priority: str | None = Query(default=None, max_length=120),
        q: str | None = Query(default=None, max_length=200),
        page: int = Query(default=1, ge=1, le=100_000),
        page_size: int = Query(default=25, ge=1, le=200),
        ctx: OrgContext = ctx_dep("data:read"),
        session: AsyncSession = session_dep,
    ):
        ws = await get_ws(session, ctx, ws_id)
        stmt = ticket_query(ws, ctx, status, queue, priority, q)
        total = (await session.execute(select(func.count()).select_from(stmt.subquery()))).scalar_one()
        rows = (await session.execute(stmt.order_by(Ticket.created_at.desc(), Ticket.id).offset((page - 1) * page_size).limit(page_size))).scalars()
        return {"total": total, "page": page, "page_size": page_size, "items": [_ticket_out(t).model_dump(mode="json") for t in rows]}

    @r.get("/{ws_id}/tickets/export.csv")
    async def export_tickets(
        ws_id: uuid.UUID,
        request: Request,
        status: TicketStatus | None = None,
        ctx: OrgContext = ctx_dep("data:read"),
        session: AsyncSession = session_dep,
    ):
        ws = await get_ws(session, ctx, ws_id)
        rows = (await session.execute(ticket_query(ws, ctx, status, None, None, None).order_by(Ticket.created_at))).scalars().all()
        cols = [
            "id", "external_id", "created_at", "source", "subject", "body", "status", "model_version", "predicted_queue", "queue_confidence",
            "predicted_priority", "priority_confidence", "final_queue", "final_priority", "corrected", "reviewed_at",
        ]  # fmt: skip
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow([*cols, "review_reasons"])
        for t in rows:
            w.writerow(
                [_csv_safe(str(getattr(t, c)) if getattr(t, c) is not None else "") for c in cols] + [_csv_safe("; ".join(t.review_reasons or []))]
            )
        audit(
            session,
            "export.downloaded",
            **act(ctx),
            target_type="workspace",
            target_id=ws.id,
            details={"rows": len(rows), "status": status},
            ip=request_ip(request),
        )
        await session.commit()
        return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="tickets.csv"'})

    @r.get("/{ws_id}/tickets/{ticket_id}")
    async def get_ticket(ws_id: uuid.UUID, ticket_id: uuid.UUID, ctx: OrgContext = ctx_dep("data:read"), session: AsyncSession = session_dep):
        ws = await get_ws(session, ctx, ws_id)
        t = await get_owned(session, Ticket, ctx, ws, ticket_id)
        others = (
            await session.execute(
                select(
                    Ticket.id,
                    Ticket.subject,
                    Ticket.body,
                    Ticket.status,
                    func.coalesce(Ticket.final_queue, Ticket.predicted_queue),
                    func.coalesce(Ticket.final_priority, Ticket.predicted_priority),
                )
                .where(Ticket.workspace_id == ws.id, Ticket.org_id == ctx.org_id, Ticket.id != t.id)
                .order_by(Ticket.created_at.desc())
                .limit(5000)
            )
        ).all()
        similar = await run_in_threadpool(_similar, t, others)
        return {"ticket": _ticket_out(t).model_dump(mode="json"), "similar": similar}

    @r.post("/{ws_id}/tickets/{ticket_id}/review", response_model=TicketOut)
    async def review(
        ws_id: uuid.UUID,
        ticket_id: uuid.UUID,
        body: ReviewIn,
        request: Request,
        ctx: OrgContext = ctx_dep("data:write"),
        session: AsyncSession = session_dep,
    ):
        """A person confirms or corrects the queue and priority. Corrections become training data."""
        ws = await get_ws(session, ctx, ws_id)
        t = await get_owned(session, Ticket, ctx, ws, ticket_id)
        queue, priority = body.queue.strip(), body.priority.strip()
        before = {"queue": t.final_queue, "priority": t.final_priority, "status": t.status}
        t.final_queue, t.final_priority = queue, priority
        t.corrected = (queue != t.predicted_queue or priority != t.predicted_priority) if t.predicted_queue else None
        t.status, t.reviewed_by, t.reviewed_at = "confirmed", ctx.user_id, datetime.now(UTC)
        audit(
            session,
            "ticket.reviewed",
            **act(ctx),
            target_type="ticket",
            target_id=t.id,
            details={"before": before, "queue": queue, "priority": priority, "corrected": t.corrected},
            ip=request_ip(request),
        )
        await session.commit()
        return _ticket_out(t)

    @r.get("/{ws_id}/labels")
    async def labels(ws_id: uuid.UUID, ctx: OrgContext = ctx_dep("data:read"), session: AsyncSession = session_dep):
        """Known queue and priority values: the active model's classes plus values people have confirmed."""
        ws = await get_ws(session, ctx, ws_id)
        out: dict[str, set[str]] = {"queue": set(), "priority": set()}
        mv = await active_model(session, ws)
        if mv and mv.report:
            for k in out:
                out[k].update(mv.report["targets"][k]["classes"])
        rows = (
            await session.execute(
                select(Ticket.final_queue, Ticket.final_priority).where(Ticket.workspace_id == ws.id, Ticket.status == "confirmed").distinct()
            )
        ).all()
        for fq, fp in rows:
            out["queue"].add(fq)
            out["priority"].add(fp)
        return {k: sorted(v) for k, v in out.items()}

    # ---- statistics and jobs ------------------------------------------------------------------

    @r.get("/{ws_id}/stats")
    async def stats(ws_id: uuid.UUID, ctx: OrgContext = ctx_dep("data:read"), session: AsyncSession = session_dep):
        ws = await get_ws(session, ctx, ws_id)
        base = (Ticket.workspace_id == ws.id, Ticket.org_id == ctx.org_id)
        by_status = dict((await session.execute(select(Ticket.status, func.count()).where(*base).group_by(Ticket.status))).all())
        reviewed = (Ticket.status == "confirmed", Ticket.predicted_queue.is_not(None))
        per_model = (
            await session.execute(
                select(
                    Ticket.model_version,
                    func.count(),
                    func.count().filter(*reviewed),
                    func.count().filter(*reviewed, Ticket.final_queue == Ticket.predicted_queue),
                    func.count().filter(*reviewed, Ticket.final_priority == Ticket.predicted_priority),
                    func.count().filter(Ticket.status == "needs_review"),
                )
                .where(*base, Ticket.model_version.is_not(None))
                .group_by(Ticket.model_version)
                .order_by(Ticket.model_version)
            )
        ).all()
        queue_col = func.coalesce(Ticket.final_queue, Ticket.predicted_queue)
        by_queue = (
            await session.execute(
                select(queue_col, func.count()).where(*base, queue_col.is_not(None)).group_by(queue_col).order_by(func.count().desc())
            )
        ).all()
        today = datetime.now(UTC).date()
        first_day = today - timedelta(days=29)
        since = datetime(first_day.year, first_day.month, first_day.day, tzinfo=UTC)
        day = func.date(func.timezone("UTC", Ticket.created_at))
        daily = (await session.execute(select(day, func.count()).where(*base, Ticket.created_at >= since).group_by(day).order_by(day))).all()

        per_day = dict(daily)
        days = [first_day + timedelta(days=i) for i in range(30)]

        def rate(a, b):
            return round(a / b, 4) if b else None

        return {
            "total": sum(by_status.values()),
            "by_status": {s: by_status.get(s, 0) for s in ("unclassified", "needs_review", "suggested", "confirmed")},
            "by_model": [
                {
                    "model_version": v,
                    "tickets": n,
                    "sent_to_review": nr,
                    "reviewed": rv,
                    "queue_agreement": rate(qa, rv),
                    "priority_agreement": rate(pa, rv),
                }
                for v, n, rv, qa, pa, nr in per_model
            ],
            "by_queue": [{"queue": q, "tickets": n} for q, n in by_queue],
            # every one of the last 30 days, with 0 where no ticket arrived (UTC days)
            "daily": [{"day": d.isoformat(), "tickets": per_day.get(d, 0)} for d in days],
            "note": "Agreement = share of reviewed tickets where the person kept the model's suggestion. "
            "It is measured only on tickets people reviewed, which are mostly the uncertain ones.",
        }

    @r.get("/{ws_id}/jobs", response_model=list[JobOut])
    async def jobs(ws_id: uuid.UUID, ctx: OrgContext = ctx_dep("data:read"), session: AsyncSession = session_dep):
        ws = await get_ws(session, ctx, ws_id)
        rows = (
            await session.execute(select(Job).where(Job.workspace_id == ws.id, Job.org_id == ctx.org_id).order_by(Job.created_at.desc()).limit(50))
        ).scalars()
        return [JobOut.model_validate(j, from_attributes=True) for j in rows]

    # ---- organisation deletion hook -----------------------------------------------------------

    async def purge_org(session: AsyncSession, org_id: uuid.UUID) -> None:
        await session.execute(delete(Workspace).where(Workspace.org_id == org_id))
        root = org_root(svc.data_dir, org_id)
        if root.exists():
            await run_in_threadpool(shutil.rmtree, root)

    core.org_deletion_hooks.append(purge_org)
    return r


def _similar(t: Ticket, others: list) -> list[dict]:
    """Most similar earlier tickets in the same workspace (TF-IDF cosine on the cleaned text)."""
    if not others:
        return []
    texts = [ticket_text(o[1], o[2]) for o in others]
    query = ticket_text(t.subject, t.body)
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1).fit([*texts, query])
    except ValueError:  # empty vocabulary
        return []
    scores = linear_kernel(vec.transform([query]), vec.transform(texts)).ravel()
    order = scores.argsort()[::-1][:5]
    return [
        {
            "id": str(others[i][0]),
            "subject": others[i][1],
            "status": others[i][3],
            "queue": others[i][4],
            "priority": others[i][5],
            "similarity": round(float(scores[i]), 3),
        }
        for i in order
        if scores[i] >= 0.15
    ]
