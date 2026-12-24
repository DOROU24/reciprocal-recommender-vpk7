"""Store photo-analysis results and separately confirmed appearance."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0005_photo_analyses"
down_revision = "0004_interactions"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "photo_analyses",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("user_id", sa.BigInteger(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("external_id", sa.String(128)),
        sa.Column("status", sa.String(12), nullable=False),
        sa.Column("raw_result", sa.Text(), nullable=False),
        sa.Column("result", JSONB(none_as_null=True)),
        sa.Column("confirmed", JSONB(none_as_null=True)),
        sa.Column("error_code", sa.String(32)),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("confirmed_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint(
            "status IN ('pending', 'completed', 'rejected', 'confirmed') "
            "AND (status <> 'pending' OR external_id IS NOT NULL) "
            "AND ((status IN ('completed', 'confirmed')) = (result IS NOT NULL)) "
            "AND ((status = 'confirmed') = (confirmed IS NOT NULL)) "
            "AND ((status = 'confirmed') = (confirmed_at IS NOT NULL)) "
            "AND ((status = 'rejected') = (error_code IS NOT NULL))",
            name="ck_photo_analysis_state",
        ),
    )
    op.create_index(
        "ix_photo_analyses_user_confirmation", "photo_analyses", ["user_id", "confirmed_at"]
    )


def downgrade():
    op.drop_table("photo_analyses")
