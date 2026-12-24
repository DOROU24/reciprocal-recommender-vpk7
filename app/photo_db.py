from dataclasses import asdict
from uuid import uuid4

from pydantic import ValidationError
from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Index,
    String,
    Table,
    Text,
    Uuid,
    func,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB

from .db import metadata, users
from .photo_client import AppearanceInput, PhotoServiceError

photo_analyses = Table(
    "photo_analyses",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("user_id", ForeignKey("users.id"), nullable=False),
    Column("external_id", String(128)),
    Column("status", String(12), nullable=False),
    Column("raw_result", Text, nullable=False),
    Column("result", JSONB(none_as_null=True)),
    Column("confirmed", JSONB(none_as_null=True)),
    Column("error_code", String(32)),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=text("now()")),
    Column("confirmed_at", DateTime(timezone=True)),
    CheckConstraint(
        "status IN ('pending', 'completed', 'rejected', 'confirmed') "
        "AND (status <> 'pending' OR external_id IS NOT NULL) "
        "AND ((status IN ('completed', 'confirmed')) = (result IS NOT NULL)) "
        "AND ((status = 'confirmed') = (confirmed IS NOT NULL)) "
        "AND ((status = 'confirmed') = (confirmed_at IS NOT NULL)) "
        "AND ((status = 'rejected') = (error_code IS NOT NULL))",
        name="ck_photo_analysis_state",
    ),
)
Index(
    "ix_photo_analyses_user_confirmation", photo_analyses.c.user_id, photo_analyses.c.confirmed_at
)


class PhotoRepository:
    def __init__(self, session):
        self.session = session

    def require_user(self, uid):
        if self.session.scalar(select(users.c.id).where(users.c.id == uid)) is None:
            raise PhotoServiceError(404, "user_not_found")

    def add(self, uid, remote):
        return (
            self.session.execute(
                photo_analyses.insert()
                .values(id=uuid4(), user_id=uid, **asdict(remote))
                .returning(photo_analyses)
            )
            .mappings()
            .one()
        )

    def get(self, uid, analysis_id, *, locked=False):
        query = select(photo_analyses).where(
            photo_analyses.c.user_id == uid, photo_analyses.c.id == analysis_id
        )
        if locked:
            query = query.with_for_update()
        row = self.session.execute(query).mappings().one_or_none()
        if row is None:
            raise PhotoServiceError(404, "photo_analysis_not_found")
        return row

    def complete_pending(self, uid, analysis_id, remote):
        self.session.execute(
            photo_analyses.update()
            .where(
                photo_analyses.c.user_id == uid,
                photo_analyses.c.id == analysis_id,
                photo_analyses.c.status == "pending",
            )
            .values(**asdict(remote))
        )
        return self.get(uid, analysis_id)

    def confirm(self, uid, analysis_id, correction):
        row = self.get(uid, analysis_id, locked=True)
        if row["status"] not in ("completed", "confirmed"):
            raise PhotoServiceError(409, "photo_analysis_not_ready")
        confirmed = row["result"] | correction
        if row["status"] == "confirmed":
            if row["confirmed"] != confirmed:
                raise PhotoServiceError(409, "photo_analysis_already_confirmed")
            return row
        try:
            AppearanceInput.model_validate(confirmed)
        except ValidationError as exc:
            raise PhotoServiceError(422, "invalid_photo_appearance") from exc
        return (
            self.session.execute(
                photo_analyses.update()
                .where(photo_analyses.c.id == analysis_id)
                .values(
                    status="confirmed", confirmed=confirmed, confirmed_at=func.clock_timestamp()
                )
                .returning(photo_analyses)
            )
            .mappings()
            .one()
        )

    def latest_appearance(self, uid):
        self.require_user(uid)
        return (
            self.session.execute(
                select(photo_analyses)
                .where(photo_analyses.c.user_id == uid, photo_analyses.c.confirmed_at.is_not(None))
                .order_by(photo_analyses.c.confirmed_at.desc(), photo_analyses.c.id.desc())
                .limit(1)
            )
            .mappings()
            .one_or_none()
        )
