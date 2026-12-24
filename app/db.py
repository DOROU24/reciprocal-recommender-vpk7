import os
from dataclasses import asdict, dataclass

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    ForeignKey,
    MetaData,
    String,
    Table,
    create_engine,
    select,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import URL, Engine
from sqlalchemy.orm import Session


def make_engine(url: str | URL | None = None) -> Engine:
    if url is None:
        url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("Set DATABASE_URL before starting the API, Alembic or the generator")
    return create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 3})


metadata = MetaData()
users = Table(
    "users",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column("characteristics", JSONB, nullable=False),
)
preferences = Table(
    "preferences",
    metadata,
    Column("user_id", ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
    Column("initial_preferences", JSONB, nullable=False),
    Column("adaptive_preferences", JSONB, nullable=False),
    Column("initial_weights", JSONB, nullable=False),
    Column("adaptive_weights", JSONB, nullable=False),
    Column("initial_weights_source", String(11), nullable=False),
    Column("input_preferences", JSONB, nullable=False),
    Column("input_weights", JSONB, nullable=False),
    Column("preference_sources", JSONB, nullable=False),
    Column("weight_sources", JSONB, nullable=False),
    Column("initialization_algorithm", String(64), nullable=False),
    CheckConstraint(
        "initial_weights_source IN ('explicit', 'default', 'migrated', 'initialized')",
        name="ck_preferences_initial_weights_source",
    ),
)


@dataclass
class InitializationRecord:
    input_preferences: dict
    input_weights: dict
    preference_sources: dict
    weight_sources: dict
    initialization_algorithm: str


@dataclass
class StoredUser:
    id: int
    characteristics: dict
    initial_preferences: dict | None
    adaptive_preferences: dict | None
    initial_weights: dict | None
    adaptive_weights: dict | None
    initial_weights_source: str | None
    input_preferences: dict | None
    input_weights: dict | None
    preference_sources: dict | None
    weight_sources: dict | None
    initialization_algorithm: str | None


class Repository:
    def __init__(self, session: Session):
        self.session = session

    def add(
        self,
        traits: dict,
        initial: dict,
        weights: dict | None = None,
        *,
        initialization: InitializationRecord | None = None,
        weights_source: str | None = None,
    ) -> StoredUser:
        source = weights_source or ("default" if weights is None else "explicit")
        initial_weights = dict.fromkeys(initial, 1.0) if weights is None else weights
        if initialization is None:
            initialization = InitializationRecord(
                initial,
                dict.fromkeys(initial) if weights is None else weights,
                dict.fromkeys(initial, "explicit"),
                dict.fromkeys(initial_weights, source),
                "constant_initializer_v1",
            )
        details = asdict(initialization)
        uid = self.session.execute(
            users.insert().values(characteristics=traits).returning(users.c.id)
        ).scalar_one()
        self.session.execute(
            preferences.insert().values(
                user_id=uid,
                initial_preferences=initial,
                adaptive_preferences=initial,
                initial_weights=initial_weights,
                adaptive_weights=initial_weights,
                initial_weights_source=source,
                **details,
            )
        )
        return StoredUser(
            uid,
            traits,
            initial,
            initial.copy(),
            initial_weights,
            initial_weights.copy(),
            source,
            **details,
        )

    def profiles(self, uid: int | None = None) -> list[StoredUser]:
        query = select(
            users.c.id,
            users.c.characteristics,
            preferences.c.initial_preferences,
            preferences.c.adaptive_preferences,
            preferences.c.initial_weights,
            preferences.c.adaptive_weights,
            preferences.c.initial_weights_source,
            preferences.c.input_preferences,
            preferences.c.input_weights,
            preferences.c.preference_sources,
            preferences.c.weight_sources,
            preferences.c.initialization_algorithm,
        ).select_from(users.outerjoin(preferences))
        if uid is not None:
            query = query.where(users.c.id == uid)
        return [StoredUser(*row) for row in self.session.execute(query)]
