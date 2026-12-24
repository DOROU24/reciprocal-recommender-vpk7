from datetime import timezone

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    Computed,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Table,
    UniqueConstraint,
    Uuid,
    cast,
    func,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import DOUBLE_PRECISION, JSONB, insert

from .db import metadata, users

snapshots = Table(
    "recommendation_snapshots",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("user_id", BigInteger, ForeignKey("users.id"), nullable=False),
    Column("candidate_id", BigInteger, ForeignKey("users.id"), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=text("now()")),
    Column("algorithm", String(64), nullable=False),
    Column("position", Integer, nullable=False),
    Column("state", JSONB, nullable=False),
    Column("forward_score", DOUBLE_PRECISION, nullable=False),
    Column("reverse_score", DOUBLE_PRECISION, nullable=False),
    Column("score", DOUBLE_PRECISION, nullable=False),
    UniqueConstraint("id", "user_id", "candidate_id", name="uq_snapshot_pair"),
    CheckConstraint("user_id <> candidate_id", name="ck_snapshot_distinct_users"),
    CheckConstraint("position > 0", name="ck_snapshot_position"),
    CheckConstraint(
        "forward_score BETWEEN 0 AND 1 AND reverse_score BETWEEN 0 AND 1 AND score BETWEEN 0 AND 1",
        name="ck_snapshot_scores",
    ),
)

interactions = Table(
    "interactions",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column("event_id", Uuid, nullable=False, unique=True),
    Column("user_id", BigInteger, ForeignKey("users.id"), nullable=False),
    Column("candidate_id", BigInteger, ForeignKey("users.id"), nullable=False),
    Column("kind", String(10), nullable=False),
    Column(
        "occurred_at",
        DateTime(timezone=True),
        nullable=False,
        server_default=text("clock_timestamp()"),
    ),
    Column("snapshot_id", Uuid),
    Column("impression_id", Uuid),
    Column(
        "impression_ref",
        Uuid,
        Computed("CASE WHEN kind::text = 'impression'::text THEN event_id ELSE NULL::uuid END"),
    ),
    UniqueConstraint("impression_ref", "user_id", "candidate_id", name="uq_impression_pair"),
    ForeignKeyConstraint(
        ("snapshot_id", "user_id", "candidate_id"),
        (
            "recommendation_snapshots.id",
            "recommendation_snapshots.user_id",
            "recommendation_snapshots.candidate_id",
        ),
        name="fk_interaction_snapshot",
    ),
    ForeignKeyConstraint(
        ("impression_id", "user_id", "candidate_id"),
        ("interactions.impression_ref", "interactions.user_id", "interactions.candidate_id"),
        name="fk_interaction_impression",
    ),
    CheckConstraint("user_id <> candidate_id", name="ck_interaction_distinct_users"),
    CheckConstraint(
        "(kind = 'impression' AND snapshot_id IS NOT NULL AND impression_id IS NULL) OR "
        "(kind IN ('like', 'dislike') AND snapshot_id IS NULL AND impression_id IS NOT NULL)",
        name="ck_interaction_kind_refs",
    ),
)
Index("ix_interaction_history", interactions.c.user_id, interactions.c.id)
Index(
    "ix_interaction_latest_reaction",
    interactions.c.user_id,
    interactions.c.candidate_id,
    interactions.c.id.desc(),
    postgresql_where=text("kind IN ('like', 'dislike')"),
)


class EventConflict(Exception):
    pass


class ReferenceNotFound(Exception):
    pass


def _snapshot(row):
    return {
        "id": row[snapshots.c.id],
        "created_at": row[snapshots.c.created_at].astimezone(timezone.utc),
        "algorithm": row[snapshots.c.algorithm],
        "position": row[snapshots.c.position],
        "forward_score": row[snapshots.c.forward_score],
        "reverse_score": row[snapshots.c.reverse_score],
        "score": row[snapshots.c.score],
        **row[snapshots.c.state],
    }


def _event(row):
    return {
        "sequence": row[interactions.c.id],
        "event_id": row[interactions.c.event_id],
        "user_id": row[interactions.c.user_id],
        "candidate_id": row[interactions.c.candidate_id],
        "type": row[interactions.c.kind],
        "occurred_at": row[interactions.c.occurred_at].astimezone(timezone.utc),
        "impression_id": row[interactions.c.impression_id],
        "snapshot": None if row[snapshots.c.id] is None else _snapshot(row),
    }


def _events():
    return select(interactions, snapshots).select_from(
        interactions.outerjoin(snapshots, interactions.c.snapshot_id == snapshots.c.id)
    )


class FeedbackRepository:
    def __init__(self, session):
        self.session = session

    def save_snapshots(self, records):
        if records:
            self.session.execute(snapshots.insert(), records)

    def _require_user(self, uid):
        if self.session.scalar(select(users.c.id).where(users.c.id == uid)) is None:
            raise ReferenceNotFound("user_not_found")

    def _record(self, values):
        # Serialize writes for one actor so history cursors follow committed events.
        self.session.execute(
            select(func.pg_advisory_xact_lock(cast(values["user_id"], BigInteger)))
        )
        self.session.execute(
            insert(interactions)
            .values(**values)
            .on_conflict_do_nothing(index_elements=[interactions.c.event_id])
        )
        row = (
            self.session.execute(_events().where(interactions.c.event_id == values["event_id"]))
            .mappings()
            .one()
        )
        if any(row[interactions.c[field]] != value for field, value in values.items()):
            raise EventConflict
        return _event(row)

    def impression(self, uid, event_id, snapshot_id):
        candidate = self.session.scalar(
            select(snapshots.c.candidate_id).where(
                snapshots.c.id == snapshot_id, snapshots.c.user_id == uid
            )
        )
        if candidate is None:
            raise ReferenceNotFound("snapshot_not_found")
        return self._record(
            dict(
                event_id=event_id,
                user_id=uid,
                candidate_id=candidate,
                kind="impression",
                snapshot_id=snapshot_id,
                impression_id=None,
            )
        )

    def reaction(self, uid, event_id, impression_id, kind):
        candidate = self.session.scalar(
            select(interactions.c.candidate_id).where(
                interactions.c.impression_ref == impression_id, interactions.c.user_id == uid
            )
        )
        if candidate is None:
            raise ReferenceNotFound("impression_not_found")
        return self._record(
            dict(
                event_id=event_id,
                user_id=uid,
                candidate_id=candidate,
                kind=kind,
                snapshot_id=None,
                impression_id=impression_id,
            )
        )

    def history(self, uid, after, limit):
        self._require_user(uid)
        rows = (
            self.session.execute(
                _events()
                .where(interactions.c.user_id == uid, interactions.c.id > after)
                .order_by(interactions.c.id)
                .limit(limit + 1)
            )
            .mappings()
            .all()
        )
        return {
            "user_id": uid,
            "events": [_event(row) for row in rows[:limit]],
            "next_after": rows[limit - 1][interactions.c.id] if len(rows) > limit else None,
        }

    def matches(self, uid):
        self._require_user(uid)
        latest = (
            select(interactions.c.candidate_id, interactions.c.kind)
            .where(interactions.c.user_id == uid, interactions.c.kind.in_(("like", "dislike")))
            .distinct(interactions.c.candidate_id)
            .order_by(interactions.c.candidate_id, interactions.c.id.desc())
            .subquery()
        )
        reverse = (
            select(interactions.c.kind)
            .where(
                interactions.c.user_id == latest.c.candidate_id,
                interactions.c.candidate_id == uid,
                interactions.c.kind.in_(("like", "dislike")),
            )
            .order_by(interactions.c.id.desc())
            .limit(1)
            .scalar_subquery()
        )
        return list(
            self.session.scalars(
                select(latest.c.candidate_id)
                .where(latest.c.kind == "like", reverse == "like")
                .order_by(latest.c.candidate_id)
            )
        )
