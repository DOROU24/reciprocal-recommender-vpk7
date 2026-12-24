from alembic import context

from app.db import make_engine
from app import feedback_db  # noqa: F401 - register feedback tables
from app.photo_db import metadata


def migrate(connection):
    context.configure(connection=connection, target_metadata=metadata)
    with context.begin_transaction():
        context.run_migrations()


connection = context.config.attributes.get("connection")
if connection is not None:
    migrate(connection)
else:
    engine = make_engine()
    with engine.begin() as connection:
        migrate(connection)
    engine.dispose()
