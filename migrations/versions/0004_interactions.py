"""Store server ranking snapshots and append-only interaction events."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import DOUBLE_PRECISION, JSONB

revision = "0004_interactions"
down_revision = "0003_preference_initialization"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "recommendation_snapshots",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("user_id", sa.BigInteger(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("candidate_id", sa.BigInteger(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("algorithm", sa.String(64), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("state", JSONB(), nullable=False),
        sa.Column("forward_score", DOUBLE_PRECISION(), nullable=False),
        sa.Column("reverse_score", DOUBLE_PRECISION(), nullable=False),
        sa.Column("score", DOUBLE_PRECISION(), nullable=False),
        sa.UniqueConstraint("id", "user_id", "candidate_id", name="uq_snapshot_pair"),
        sa.CheckConstraint("user_id <> candidate_id", name="ck_snapshot_distinct_users"),
        sa.CheckConstraint("position > 0", name="ck_snapshot_position"),
        sa.CheckConstraint(
            "forward_score BETWEEN 0 AND 1 AND reverse_score BETWEEN 0 AND 1 "
            "AND score BETWEEN 0 AND 1",
            name="ck_snapshot_scores",
        ),
    )
    op.create_table(
        "interactions",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("event_id", sa.Uuid(), nullable=False, unique=True),
        sa.Column("user_id", sa.BigInteger(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("candidate_id", sa.BigInteger(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("kind", sa.String(10), nullable=False),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("clock_timestamp()"),
        ),
        sa.Column("snapshot_id", sa.Uuid()),
        sa.Column("impression_id", sa.Uuid()),
        sa.Column(
            "impression_ref",
            sa.Uuid(),
            sa.Computed(
                "CASE WHEN kind::text = 'impression'::text THEN event_id ELSE NULL::uuid END"
            ),
        ),
        sa.UniqueConstraint("impression_ref", "user_id", "candidate_id", name="uq_impression_pair"),
        sa.ForeignKeyConstraint(
            ("snapshot_id", "user_id", "candidate_id"),
            (
                "recommendation_snapshots.id",
                "recommendation_snapshots.user_id",
                "recommendation_snapshots.candidate_id",
            ),
            name="fk_interaction_snapshot",
        ),
        sa.ForeignKeyConstraint(
            ("impression_id", "user_id", "candidate_id"),
            ("interactions.impression_ref", "interactions.user_id", "interactions.candidate_id"),
            name="fk_interaction_impression",
        ),
        sa.CheckConstraint("user_id <> candidate_id", name="ck_interaction_distinct_users"),
        sa.CheckConstraint(
            "(kind = 'impression' AND snapshot_id IS NOT NULL AND impression_id IS NULL) OR "
            "(kind IN ('like', 'dislike') AND snapshot_id IS NULL AND impression_id IS NOT NULL)",
            name="ck_interaction_kind_refs",
        ),
    )
    op.create_index("ix_interaction_history", "interactions", ["user_id", "id"])
    op.create_index(
        "ix_interaction_latest_reaction",
        "interactions",
        ["user_id", "candidate_id", sa.text("id DESC")],
        postgresql_where=sa.text("kind IN ('like', 'dislike')"),
    )


def downgrade():
    op.drop_table("interactions")
    op.drop_table("recommendation_snapshots")
