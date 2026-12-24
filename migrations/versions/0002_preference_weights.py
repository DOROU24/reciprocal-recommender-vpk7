"""Add initial and adaptive weights for each stored preference vector."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0002_preference_weights"
down_revision = "0001_profiles"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("preferences", sa.Column("initial_weights", JSONB()))
    op.add_column("preferences", sa.Column("adaptive_weights", JSONB()))
    op.add_column("preferences", sa.Column("initial_weights_source", sa.String(8)))
    op.execute("""
        UPDATE preferences AS p
        SET initial_weights = (
                SELECT COALESCE(jsonb_object_agg(feature, '1.0'::jsonb), '{}'::jsonb)
                FROM jsonb_object_keys(
                    CASE WHEN jsonb_typeof(p.initial_preferences) = 'object'
                         THEN p.initial_preferences ELSE '{}'::jsonb END
                ) AS keys(feature)
            ),
            adaptive_weights = (
                SELECT COALESCE(jsonb_object_agg(feature, '1.0'::jsonb), '{}'::jsonb)
                FROM jsonb_object_keys(
                    CASE WHEN jsonb_typeof(p.adaptive_preferences) = 'object'
                         THEN p.adaptive_preferences ELSE '{}'::jsonb END
                ) AS keys(feature)
            ),
            initial_weights_source = 'migrated'
    """)
    for column in ("initial_weights", "adaptive_weights", "initial_weights_source"):
        op.alter_column("preferences", column, nullable=False)
    op.create_check_constraint(
        "ck_preferences_initial_weights_source",
        "preferences",
        "initial_weights_source IN ('explicit', 'default', 'migrated')",
    )


def downgrade():
    op.drop_constraint("ck_preferences_initial_weights_source", "preferences", type_="check")
    op.drop_column("preferences", "initial_weights_source")
    op.drop_column("preferences", "adaptive_weights")
    op.drop_column("preferences", "initial_weights")
