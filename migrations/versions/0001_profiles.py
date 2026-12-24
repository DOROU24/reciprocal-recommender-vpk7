"""Create users and their preferences."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001_profiles"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "users",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("characteristics", JSONB(), nullable=False),
    )
    op.create_table(
        "preferences",
        sa.Column(
            "user_id",
            sa.BigInteger(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("initial_preferences", JSONB(), nullable=False),
        sa.Column("adaptive_preferences", JSONB(), nullable=False),
    )


def downgrade():
    op.drop_table("preferences")
    op.drop_table("users")
