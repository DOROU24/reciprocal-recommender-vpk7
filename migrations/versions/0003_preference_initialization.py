"""Store original observations and initialization provenance alongside complete vectors."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0003_preference_initialization"
down_revision = "0002_preference_weights"
branch_labels = None
depends_on = None

json_columns = ("input_preferences", "input_weights", "preference_sources", "weight_sources")
source_constraint = "ck_preferences_initial_weights_source"


def upgrade():
    for column in json_columns:
        op.add_column("preferences", sa.Column(column, JSONB()))
    op.add_column("preferences", sa.Column("initialization_algorithm", sa.String(64)))
    op.execute("""
        UPDATE preferences AS p
        SET input_preferences = p.initial_preferences,
            input_weights = CASE WHEN p.initial_weights_source = 'explicit'
                THEN p.initial_weights ELSE (
                    SELECT COALESCE(jsonb_object_agg(feature, 'null'::jsonb), '{}'::jsonb)
                    FROM jsonb_object_keys(
                        CASE WHEN jsonb_typeof(p.initial_weights) = 'object'
                             THEN p.initial_weights ELSE '{}'::jsonb END
                    ) AS keys(feature)
                ) END,
            preference_sources = (
                SELECT COALESCE(jsonb_object_agg(feature, 'migrated'::text), '{}'::jsonb)
                FROM jsonb_object_keys(
                    CASE WHEN jsonb_typeof(p.initial_preferences) = 'object'
                         THEN p.initial_preferences ELSE '{}'::jsonb END
                ) AS keys(feature)
            ),
            weight_sources = (
                SELECT COALESCE(jsonb_object_agg(feature, p.initial_weights_source), '{}'::jsonb)
                FROM jsonb_object_keys(
                    CASE WHEN jsonb_typeof(p.initial_weights) = 'object'
                         THEN p.initial_weights ELSE '{}'::jsonb END
                ) AS keys(feature)
            ),
            initialization_algorithm = 'legacy_initializer_v0_2_0'
    """)
    for column in (*json_columns, "initialization_algorithm"):
        op.alter_column("preferences", column, nullable=False)
    op.drop_constraint(source_constraint, "preferences", type_="check")
    op.alter_column("preferences", "initial_weights_source", type_=sa.String(11))
    op.create_check_constraint(
        source_constraint,
        "preferences",
        "initial_weights_source IN ('explicit', 'default', 'migrated', 'initialized')",
    )


def downgrade():
    inferred_preferences = op.get_bind().scalar(
        sa.text("""
        SELECT EXISTS (
            SELECT 1 FROM preferences AS p
            CROSS JOIN LATERAL jsonb_each_text(p.preference_sources) AS source(feature, origin)
            WHERE source.origin IN ('neighbors', 'global_mean', 'default')
        )
    """)
    )
    if inferred_preferences:
        raise RuntimeError(
            "Cannot downgrade profiles with inferred preferences: revision 0002 cannot preserve "
            "their provenance. Restore a backup from before the upgrade to roll back these data."
        )
    op.drop_constraint(source_constraint, "preferences", type_="check")
    # Carry inferred vectors into the old schema without marking them as explicit observations.
    op.execute("""
        UPDATE preferences SET initial_weights_source = 'migrated'
        WHERE initial_weights_source = 'initialized'
    """)
    op.alter_column("preferences", "initial_weights_source", type_=sa.String(8))
    op.create_check_constraint(
        source_constraint,
        "preferences",
        "initial_weights_source IN ('explicit', 'default', 'migrated')",
    )
    op.drop_column("preferences", "initialization_algorithm")
    for column in reversed(json_columns):
        op.drop_column("preferences", column)
