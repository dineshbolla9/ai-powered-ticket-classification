"""Product tables (PostgreSQL). Every row carries `org_id`; queries always filter by it."""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import BigInteger, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from saas_core.db import Base
from saas_core.models import utcnow


class Workspace(Base):
    __tablename__ = "tt_workspaces"
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    org_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    queue_target_accuracy: Mapped[float] = mapped_column(Float, default=0.85)
    priority_target_accuracy: Mapped[float] = mapped_column(Float, default=0.75)
    active_model_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)  # tt_models.id; set only by an admin
    retention_days: Mapped[int | None] = mapped_column(Integer)  # delete uploaded originals after N days
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Dataset(Base):
    """An uploaded file: labelled history for training, or a batch of new tickets to classify."""

    __tablename__ = "tt_datasets"
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    org_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"), index=True)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tt_workspaces.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(16))  # labelled | batch
    filename: Mapped[str] = mapped_column(String(255))
    stored_name: Mapped[str] = mapped_column(String(64))
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    columns: Mapped[list] = mapped_column(JSONB, default=list)
    rows_read: Mapped[int] = mapped_column(BigInteger, default=0)
    mapping: Mapped[dict | None] = mapped_column(JSONB)  # field -> source column
    mapping_confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(16), default="uploaded")  # uploaded|ready|queued|processed|failed
    detail: Mapped[str | None] = mapped_column(Text)
    uploaded_by: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    original_deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ModelVersion(Base):
    __tablename__ = "tt_models"
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    org_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"), index=True)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tt_workspaces.id", ondelete="CASCADE"), index=True)
    version: Mapped[str | None] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(16), default="training")  # training|ready|failed
    report: Mapped[dict | None] = mapped_column(JSONB)
    artifact_name: Mapped[str | None] = mapped_column(String(64))
    error: Mapped[str | None] = mapped_column(Text)
    trained_by: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Ticket(Base):
    __tablename__ = "tt_tickets"
    __table_args__ = (Index("ix_tt_tickets_ws_created", "workspace_id", "created_at"),)
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    org_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"), index=True)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tt_workspaces.id", ondelete="CASCADE"))
    external_id: Mapped[str | None] = mapped_column(String(120))
    subject: Mapped[str] = mapped_column(String(500), default="")
    body: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(String(16))  # manual | api | batch
    dataset_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("tt_datasets.id", ondelete="SET NULL"))
    created_by: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # prediction (null when no model was active)
    model_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    model_version: Mapped[str | None] = mapped_column(String(40))
    predicted_queue: Mapped[str | None] = mapped_column(String(120))
    queue_confidence: Mapped[float | None] = mapped_column(Float)
    predicted_priority: Mapped[str | None] = mapped_column(String(120))
    priority_confidence: Mapped[float | None] = mapped_column(Float)
    review_reasons: Mapped[list] = mapped_column(JSONB, default=list)
    evidence: Mapped[dict | None] = mapped_column(JSONB)
    # review: a person confirms or corrects; nothing is ever sent to the ticket's requester
    status: Mapped[str] = mapped_column(String(16), index=True)  # unclassified|needs_review|suggested|confirmed
    final_queue: Mapped[str | None] = mapped_column(String(120))
    final_priority: Mapped[str | None] = mapped_column(String(120))
    corrected: Mapped[bool | None] = mapped_column(Boolean)
    reviewed_by: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Job(Base):
    __tablename__ = "tt_jobs"
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    org_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"), index=True)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tt_workspaces.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(24))  # train | classify_batch | classify_pending
    dataset_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("tt_datasets.id", ondelete="CASCADE"))
    model_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)  # queued|running|succeeded|failed
    detail: Mapped[dict | None] = mapped_column(JSONB)
    requested_by: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error: Mapped[str | None] = mapped_column(Text)
