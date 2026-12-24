import hashlib
import json
import os
import socket
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from threading import Thread
from time import monotonic, sleep
from uuid import uuid4

import httpx
import pytest
import uvicorn
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError, IntegrityError
from sqlalchemy.orm import Session

from app.api import create_app, session
from app.db import make_engine, preferences, users
from app.features import load_features
from app.feedback_db import interactions, snapshots
from app.photo_api import MAX_PHOTO_BYTES
from app.photo_client import PhotoAnalysisClient
from app.photo_db import photo_analyses
from app.ranking import Profile, ReciprocalBaseline, ReciprocalWeighted, Scores
from app.seed import dataset, generated_weights, populate
from dev.photo_analysis_mock import RESULT as PHOTO_RESULT
from dev.photo_analysis_mock import create_mock


TEST_DB = "reciprocal_test"


def isolated_test_url():
    raw_url = os.getenv("TEST_DATABASE_URL")
    if not raw_url:
        raise RuntimeError("Set TEST_DATABASE_URL explicitly to the dedicated test database")
    main_url = os.getenv("DATABASE_URL")
    try:
        url = make_url(raw_url)
        main_database = make_url(main_url).database if main_url else None
    except (ArgumentError, ValueError):
        raise RuntimeError("Invalid DATABASE_URL or TEST_DATABASE_URL") from None
    if (
        url.drivername != "postgresql+psycopg"
        or url.database != TEST_DB
        or url.database == main_database
        or url.host not in {"127.0.0.1", "localhost", "::1"}
        or not url.port
        or url.query
    ):
        raise RuntimeError(
            "TEST_DATABASE_URL must target the separate local reciprocal_test database"
        )
    return url


@pytest.fixture
def isolated_connection():
    engine = make_engine(isolated_test_url())
    try:
        with engine.connect() as conn:
            with conn.begin() as tx:
                # Verify the actual target before writing, then roll back the whole test.
                if conn.scalar(text("SELECT current_database()")) != TEST_DB:
                    raise RuntimeError("PostgreSQL did not connect to the dedicated test database")
                schema = "test_" + uuid4().hex
                conn.execute(text(f"CREATE SCHEMA {schema}"))
                conn.execute(text(f"SET LOCAL search_path TO {schema}"))
                yield conn
                tx.rollback()
    finally:
        engine.dispose()


def migration_config(connection):
    config = Config("alembic.ini")
    config.attributes["connection"] = connection
    return config


@pytest.fixture
def connection(isolated_connection):
    command.upgrade(migration_config(isolated_connection), "head")
    return isolated_connection


@pytest.fixture
def client_factory(connection):
    def build(algorithm=None):
        app = create_app(algorithm, database_url=connection.engine.url)

        def test_session():
            with Session(connection, join_transaction_mode="create_savepoint") as db:
                yield db

        app.dependency_overrides[session] = test_session
        return TestClient(app)

    return build


def body(trait, pref):
    return {
        "characteristics": dict.fromkeys(load_features(), trait),
        "initial_preferences": dict.fromkeys(load_features(), pref),
    }


def add(client, trait, pref):
    resp = client.post("/v1/users", json=body(trait, pref))
    assert resp.status_code == 201
    data = resp.json()
    assert data["adaptive_preferences"] == data["initial_preferences"]
    assert data["adaptive_weights"] == data["initial_weights"] == dict.fromkeys(load_features(), 1)
    assert data["initial_weights_source"] == "default"
    assert client.get(f"/v1/users/{data['id']}").json() == data
    return data["id"]


def test_end_to_end(client_factory, connection):
    with client_factory() as client:
        assert client.get("/health").json() == {"status": "ok"}
        a = add(client, 0, 0.75)
        url = f"/v1/users/{a}/recommendations"
        assert client.get(url).json() == {
            "user_id": a,
            "algorithm": "reciprocal_weighted_v1",
            "recommendations": [],
        }
        add(client, 0, 1)  # zero reverse compatibility
        lower = add(client, 0, 0.5)
        b = add(client, 0.5, 0.5)
        c = add(client, 0.5, 0.5)
        ranked = client.get(url).json()["recommendations"]
        assert [item["candidate_id"] for item in ranked] == [b, c, lower]
        assert client.get(url, params={"limit": 1}).json()["recommendations"] == [
            {
                "candidate_id": b,
                "forward_score": 0.75,
                "reverse_score": 0.5,
                "score": pytest.approx(0.6123724356957945),
            }
        ]
        connection.execute(
            preferences.update()
            .where(preferences.c.user_id == c)
            .values(adaptive_preferences=body(0, 0)["initial_preferences"])
        )
        assert client.get(url).json()["recommendations"][0]["candidate_id"] == c
        for limit in (0, 101, "x"):
            assert client.get(url, params={"limit": limit}).status_code == 422
        for suffix in ("", "/recommendations"):
            assert client.get("/v1/users/999" + suffix).status_code == 404
            assert client.get("/v1/users/0" + suffix).status_code == 422


def test_incomplete_profile(client_factory, connection):
    with client_factory() as client:
        a = add(client, 0.5, 0.5)
        b = connection.execute(
            users.insert().values(characteristics={}).returning(users.c.id)
        ).scalar_one()
        for suffix in ("", "/recommendations"):
            assert client.get(f"/v1/users/{b}" + suffix).status_code == 409
        assert client.get(f"/v1/users/{a}/recommendations").json()["recommendations"] == []


def test_validation(client_factory, connection):
    with client_factory() as client:
        for field in ("characteristics", "initial_preferences", "weights"):
            invalid_values = (
                {"extra": 0},
                *[dict.fromkeys(load_features(), value) for value in (-0.1, 1.1, True, "0.5")],
            )
            if field == "characteristics":
                invalid_values += ({}, None, dict.fromkeys(load_features()))
            elif field == "initial_preferences":
                invalid_values += (None,)
            for invalid in invalid_values:
                payload = body(0, 1)
                payload[field] = invalid
                assert client.post("/v1/users", json=payload).status_code == 422
        assert (
            client.post("/v1/users", json={**body(0, 1), "adaptive_preferences": {}}).status_code
            == 422
        )
        assert connection.scalar(text("SELECT count(*) FROM users")) == 0


def test_partial_registration_preserves_input_and_uses_only_original_observations(client_factory):
    names = load_features()
    first, second = names[:2]
    with client_factory() as client:
        legacy = client.post("/v1/users", json=body(0.5, 0.9)).json()
        assert legacy["initial_weights_source"] == "default"
        assert legacy["input_weights"] == dict.fromkeys(names)

        payload = {"characteristics": dict.fromkeys(names, 0.5), "preferences": {first: None}}
        first_fill = client.post("/v1/users", json=payload | {"weights": None}).json()
        assert (
            first_fill["input_preferences"] == first_fill["input_weights"] == dict.fromkeys(names)
        )
        assert first_fill["initial_preferences"] == dict.fromkeys(names, 0.9)
        assert first_fill["preference_sources"] == dict.fromkeys(names, "global_mean")
        assert first_fill["initial_weights"] == dict.fromkeys(names, 1)
        assert first_fill["weight_sources"] == dict.fromkeys(names, "default")
        assert first_fill["initial_weights_source"] == "initialized"

        donor = client.post("/v1/users", json=body(0.5, 0.3) | {"weights": {first: 0}}).json()
        assert donor["input_weights"] == dict.fromkeys(names) | {first: 0}
        assert donor["weight_sources"][first] == "explicit"
        assert donor["weight_sources"][second] == "default"

        for request in (
            payload | {"weights": {}},
            payload | {"weights": {first: None}},
            payload,
        ):
            response = client.post("/v1/users", json=request)
            assert response.status_code == 201
            data = response.json()
            assert data["input_preferences"] == data["input_weights"] == dict.fromkeys(names)
            assert data["initial_preferences"] == data["adaptive_preferences"]
            assert data["initial_preferences"][first] == pytest.approx(0.6)
            assert data["preference_sources"] == dict.fromkeys(names, "global_mean")
            assert (
                data["initial_weights"]
                == data["adaptive_weights"]
                == dict.fromkeys(names, 1) | {first: 0}
            )
            assert data["weight_sources"] == dict.fromkeys(names, "default") | {
                first: "global_mean"
            }
            assert data["initialization_algorithm"] == "weighted_neighbors_initializer_v1"
            assert client.get(f"/v1/users/{data['id']}").json() == data
            rank = client.get(f"/v1/users/{data['id']}/recommendations")
            assert rank.status_code == 200 and rank.json()["recommendations"]


def test_neighbor_provenance_and_estimated_all_zero_weights(client_factory):
    names = load_features()
    zero = dict.fromkeys(names, 0)
    with client_factory() as client:
        for pref in (0.25, 0.5, 0.75):
            explicit = client.post("/v1/users", json=body(0.5, pref) | {"weights": zero}).json()
            assert explicit["weight_sources"] == dict.fromkeys(names, "explicit")
        traits = dict.fromkeys(names, 0.5)
        data = client.post(
            "/v1/users", json={"characteristics": traits, "preferences": {}, "weights": None}
        ).json()
        assert data["initial_weights"] == zero
        assert (
            data["preference_sources"]
            == data["weight_sources"]
            == dict.fromkeys(names, "neighbors")
        )
        assert data["initial_weights_source"] == "initialized"
        ranked = client.get(f"/v1/users/{data['id']}/recommendations").json()["recommendations"]
        assert len(ranked) == 3
        assert all(row["forward_score"] == row["reverse_score"] == 1 for row in ranked)


def test_replace_algorithm_and_features(client_factory, tmp_path, monkeypatch):
    schema = tmp_path / "schema.json"
    schema.write_text('["z", "a"]')
    monkeypatch.setenv("FEATURE_SCHEMA", str(schema))

    class Fixed:
        name = "test_algorithm"

        def compare(self, user, candidate):
            assert user.characteristics == (0.25, 0.5)
            return Scores(0.5, 0.5, 0.25)

    with client_factory(Fixed()) as client:
        payload = body(0, 0)
        payload["characteristics"] = {"a": 0.5, "z": 0.25}
        a = client.post("/v1/users", json=payload).json()["id"]
        b = add(client, 0, 0)
        assert client.get(f"/v1/users/{a}/recommendations").json() == {
            "user_id": a,
            "algorithm": "test_algorithm",
            "recommendations": [
                {"candidate_id": b, "forward_score": 0.5, "reverse_score": 0.5, "score": 0.25}
            ],
        }


def test_seed_replay(connection):
    rows = dataset(load_features(), 4, 123)
    with Session(connection, join_transaction_mode="create_savepoint") as db, db.begin():
        first = populate(db, rows)
        assert populate(db, rows) == first
        with pytest.raises(ValueError):
            populate(db, dataset(load_features(), 4, 124))
        assert db.scalar(text("SELECT count(*) FROM users")) == 4


def test_creation_rolls_back_both_records(client_factory, connection):
    connection.execute(text("ALTER TABLE preferences ADD CHECK (false)"))
    with client_factory() as client, pytest.raises(IntegrityError):
        client.post("/v1/users", json=body(0, 1))
    assert connection.scalar(text("SELECT count(*) FROM users")) == 0


def test_reference_cohort_on_fresh_schema(client_factory, connection, monkeypatch):
    monkeypatch.delenv("FEATURE_SCHEMA", raising=False)
    with Session(connection, join_transaction_mode="create_savepoint") as db, db.begin():
        uid = populate(db, dataset(load_features(), 20, 42))
    with client_factory() as client:
        result = client.get(f"/v1/users/{uid}/recommendations?limit=3").json()
    top = result["recommendations"]
    assert [item["candidate_id"] for item in top] == [5, 19, 15]
    assert [item["score"] for item in top] == pytest.approx(
        [0.800633794836949, 0.7845116941145822, 0.7338275812935352], abs=1e-14, rel=0
    )


@pytest.mark.parametrize("migrated_cohort", [False, True])
def test_equal_weights_match_stable_rankings(
    client_factory, connection, monkeypatch, migrated_cohort
):
    monkeypatch.delenv("FEATURE_SCHEMA", raising=False)
    names = load_features()
    rows = dataset(names, 20, 42)
    if migrated_cohort:
        config = migration_config(connection)
        command.downgrade(config, "0002_preference_weights")
        for traits, p in rows:
            uid = connection.scalar(
                users.insert().values(characteristics=traits).returning(users.c.id)
            )
            connection.execute(
                text("""
                    INSERT INTO preferences (user_id, initial_preferences, adaptive_preferences,
                                             initial_weights, adaptive_weights, initial_weights_source)
                    VALUES (:uid, CAST(:p AS jsonb), CAST(:p AS jsonb),
                            CAST(:w AS jsonb), CAST(:w AS jsonb), 'migrated')
                """),
                {"uid": uid, "p": json.dumps(p), "w": json.dumps(dict.fromkeys(names, 1))},
            )
        command.upgrade(config, "head")
    else:
        with Session(connection, join_transaction_mode="create_savepoint") as db, db.begin():
            assert populate(db, rows) == 1

    rankings = []
    with client_factory() as client:
        for uid in range(1, 21):
            url = f"/v1/users/{uid}/recommendations"
            baseline = client.get(url, params={"algorithm": "reciprocal_baseline_v1"}).json()
            weighted = client.get(url, params={"algorithm": "reciprocal_weighted_v1"}).json()
            assert baseline["algorithm"] == "reciprocal_baseline_v1"
            assert weighted["algorithm"] == "reciprocal_weighted_v1"
            assert baseline["recommendations"] == weighted["recommendations"]
            rankings.append(baseline["recommendations"])
        if migrated_cohort:
            target = client.post(
                "/v1/users", json=body(0.5, 0) | {"initial_preferences": {}, "weights": None}
            ).json()
            assert target["preference_sources"] == dict.fromkeys(names, "neighbors")
            assert target["weight_sources"] == dict.fromkeys(names, "default")

    assert sum(map(len, rankings)) == 380
    payload = json.dumps(rankings, sort_keys=True, separators=(",", ":")).encode()
    # Digest of the 20 ordered lists served by local v0.1.1 for seed=42.
    assert hashlib.sha256(payload).hexdigest() == (
        "d5fc71c87d8d69f6bcd744738baecd6ce522eda7c9e7b026fb9b3850e01169b8"
    )


def test_weights_change_rank_and_legacy_algorithm_ignores_them(
    client_factory, connection, monkeypatch
):
    monkeypatch.delenv("FEATURE_SCHEMA", raising=False)
    names = load_features()
    first, second = names[:2]
    zero = dict.fromkeys(names, 0.0)
    focus = zero | {second: 1.0}

    with client_factory() as client:
        resp = client.post(
            "/v1/users",
            json={
                "characteristics": zero,
                "preferences": zero,
                "weights": focus,
            },
        )
        assert resp.status_code == 201
        owner = resp.json()
        assert owner["initial_preferences"] == owner["adaptive_preferences"] == zero
        assert owner["initial_weights"] == owner["adaptive_weights"] == focus
        assert owner["initial_weights_source"] == "explicit"
        assert client.get(f"/v1/users/{owner['id']}").json() == owner

        def candidate(traits):
            result = client.post("/v1/users", json=body(0, 0) | {"characteristics": traits})
            assert result.status_code == 201
            return result.json()["id"]

        b = candidate(zero | {second: 0.5})
        c = candidate(zero | {first: 0.75})
        url = f"/v1/users/{owner['id']}/recommendations"
        baseline = client.get(url, params={"algorithm": "reciprocal_baseline_v1"}).json()
        expected = client.get(url, params={"algorithm": "reciprocal_weighted_v1"}).json()
        assert client.get(url).json() == expected
        assert [row["candidate_id"] for row in baseline["recommendations"]] == [b, c]
        assert [row["candidate_id"] for row in expected["recommendations"]] == [c, b]
        assert [row["forward_score"] for row in expected["recommendations"]] == [1.0, 0.5]
        invalid = client.get(url, params={"algorithm": "arbitrary"})
        assert invalid.status_code == 422 and invalid.json()["detail"][0]["loc"] == [
            "query",
            "algorithm",
        ]

        connection.execute(
            preferences.update()
            .where(preferences.c.user_id == owner["id"])
            .values(adaptive_weights=zero | {first: 1.0})
        )
        assert client.get(url, params={"algorithm": "reciprocal_baseline_v1"}).json() == baseline
        assert [row["candidate_id"] for row in client.get(url).json()["recommendations"]] == [b, c]
        assert client.get(f"/v1/users/{owner['id']}").json()["initial_weights"] == focus


def test_migration_preserves_legacy_profiles_and_downgrade(isolated_connection):
    conn = isolated_connection
    config = migration_config(conn)
    command.upgrade(config, "0001_profiles")
    conn.execute(
        text("""
        INSERT INTO users (characteristics) VALUES ('{"custom": 0.25, "outside_demo": 0.5}'),
        ('{"custom": 0.75, "outside_demo": 1}'), ('{"custom": 1}')
    """)
    )
    conn.execute(
        text("""
        INSERT INTO preferences (user_id, initial_preferences, adaptive_preferences) VALUES
        (1, '{"custom": 0.1, "outside_demo": 0.2}', '{"custom": 0.3, "outside_demo": 0.4}'),
        (2, '{"custom": 0.9, "outside_demo": 0.8}', '{"custom": 0.7, "outside_demo": 0.6}')
    """)
    )
    old_users = text("SELECT id, characteristics FROM users ORDER BY id")
    old_prefs = text(
        "SELECT user_id, initial_preferences, adaptive_preferences FROM preferences ORDER BY user_id"
    )
    users_before = conn.execute(old_users).all()
    prefs_before = conn.execute(old_prefs).all()

    command.upgrade(config, "head")
    assert conn.execute(old_users).all() == users_before
    assert conn.execute(old_prefs).all() == prefs_before
    migrated = conn.execute(
        text("SELECT initial_weights, adaptive_weights, initial_weights_source FROM preferences")
    ).all()
    expected = {"custom": 1.0, "outside_demo": 1.0}
    assert migrated == [(expected, expected, "migrated")] * 2
    command.check(config)
    conn.execute(
        text("""UPDATE preferences SET adaptive_weights = '{"custom": 0.5}' WHERE user_id=1""")
    )

    command.downgrade(config, "0001_profiles")
    assert conn.execute(old_users).all() == users_before
    assert conn.execute(old_prefs).all() == prefs_before
    assert [c["name"] for c in inspect(conn).get_columns("preferences")] == [
        "user_id",
        "initial_preferences",
        "adaptive_preferences",
    ]
    command.upgrade(config, "head")
    assert conn.scalar(text("SELECT adaptive_weights FROM preferences WHERE user_id=1")) == expected


def test_random_seed_replay_preserves_generated_weights(connection):
    names = load_features()
    rows = dataset(names, 4, 123)
    weights = generated_weights(names, 4, 123)
    with Session(connection, join_transaction_mode="create_savepoint") as db, db.begin():
        assert populate(db, rows, weights) == populate(db, rows, generated_weights(names, 4, 123))
        stored = db.execute(preferences.select().order_by(preferences.c.user_id)).mappings().all()
        assert [row["adaptive_weights"] for row in stored] == weights
        assert all(row["initial_weights_source"] == "explicit" for row in stored)
        with pytest.raises(ValueError):
            populate(db, rows)


def test_preference_initialization_migration_preserves_v02_data(
    isolated_connection, monkeypatch, tmp_path
):
    conn = isolated_connection
    config = migration_config(conn)
    command.upgrade(config, "0002_preference_weights")
    conn.execute(
        text("""
        INSERT INTO users (characteristics) VALUES
        ('{"custom": 0.25}'), ('{"custom": 0.5}'), ('{"custom": 0.75}'), ('{"custom": 1}');
        INSERT INTO preferences (user_id, initial_preferences, adaptive_preferences,
                                 initial_weights, adaptive_weights, initial_weights_source) VALUES
        (1, '{"custom": 0.2}', '{"custom": 0.3}', '{"custom": 0}', '{"custom": 0.7}', 'explicit'),
        (2, '{"custom": 0.4}', '{"custom": 0.5}', '{"custom": 1}', '{"custom": 0.6}', 'default'),
        (3, '{"custom": 0.6}', '{"custom": 0.7}', '{"custom": 1}', '{"custom": 1}', 'migrated');
        """)
    )
    user_query = text("SELECT * FROM users ORDER BY id")
    legacy_query = text("""
        SELECT user_id, initial_preferences, adaptive_preferences, initial_weights, adaptive_weights,
               initial_weights_source FROM preferences ORDER BY user_id
    """)
    users_before = conn.execute(user_query).all()
    preferences_before = conn.execute(legacy_query).all()
    command.upgrade(config, "head")
    assert conn.execute(user_query).all() == users_before
    assert conn.execute(legacy_query).all() == preferences_before
    new_data = conn.execute(
        text("""
        SELECT input_preferences, input_weights, preference_sources, weight_sources,
               initialization_algorithm FROM preferences ORDER BY user_id
        """)
    ).all()
    for row, (_, p, _, w, _, source) in zip(new_data, preferences_before, strict=True):
        assert row == (
            p,
            w if source == "explicit" else {"custom": None},
            {"custom": "migrated"},
            {"custom": source},
            "legacy_initializer_v0_2_0",
        )
    command.check(config)
    command.downgrade(config, "0002_preference_weights")
    assert conn.execute(user_query).all() == users_before
    assert (
        conn.execute(text("SELECT * FROM preferences ORDER BY user_id")).all() == preferences_before
    )
    command.upgrade(config, "head")
    assert conn.execute(legacy_query).all() == preferences_before

    schema = tmp_path / "features.json"
    schema.write_text('["custom"]')
    monkeypatch.setenv("FEATURE_SCHEMA", str(schema))
    app = create_app(database_url=conn.engine.url)

    def test_session():
        with Session(conn, join_transaction_mode="create_savepoint") as db:
            yield db

    app.dependency_overrides[session] = test_session
    with TestClient(app) as client:
        for traits, expected in ((0.25, 0.8 / 2.25), (1, 0.7 / 1.5), (0.5, 0.4)):
            response = client.post(
                "/v1/users",
                json={"characteristics": {"custom": traits}, "preferences": {}, "weights": None},
            )
            assert response.status_code == 201
            data = response.json()
            assert data["initial_preferences"]["custom"] == pytest.approx(expected)
            assert data["initial_weights"] == {"custom": 0}
            assert data["preference_sources"] == {"custom": "neighbors"}
            assert data["weight_sources"] == {"custom": "global_mean"}


def test_downgrade_protects_inferred_preferences_but_preserves_full_weights(
    client_factory, connection
):
    config = migration_config(connection)
    command.downgrade(config, "0003_preference_initialization")
    with client_factory() as client:
        estimates = client.post("/v1/users", json=body(0.5, 0.3) | {"weights": None}).json()
        inferred = client.post(
            "/v1/users", json=body(0.5, 0.3) | {"initial_preferences": {}}
        ).json()
    with pytest.raises(RuntimeError, match="cannot preserve their provenance"):
        command.downgrade(config, "0002_preference_weights")
    assert connection.scalar(text("SELECT version_num FROM alembic_version")) == (
        "0003_preference_initialization"
    )
    assert (
        connection.scalar(
            preferences.select()
            .with_only_columns(preferences.c.user_id)
            .where(preferences.c.user_id == inferred["id"])
        )
        == inferred["id"]
    )
    # Remove the synthetic profile inside the rolled-back test to verify the W-only downgrade.
    connection.execute(users.delete().where(users.c.id == inferred["id"]))
    command.downgrade(config, "0002_preference_weights")
    stored = connection.execute(
        text("SELECT initial_weights, adaptive_weights, initial_weights_source FROM preferences")
    ).one()
    assert stored == (estimates["initial_weights"], estimates["adaptive_weights"], "migrated")
    command.upgrade(config, "0003_preference_initialization")
    assert connection.scalar(text("SELECT input_weights FROM preferences")) == dict.fromkeys(
        load_features()
    )


@pytest.mark.parametrize(
    ("test_url", "main_url"),
    [
        (None, None),
        ("postgresql+psycopg://app@127.0.0.1:55432/reciprocal", None),
        (
            "postgresql+psycopg://test@localhost:55433/reciprocal_test",
            "postgresql+psycopg://app@127.0.0.1:55433/reciprocal_test",
        ),
        ("postgresql+psycopg://test@localhost:55433/reciprocal_test?dbname=reciprocal", None),
    ],
)
def test_database_guard_rejects_unsafe_configuration(monkeypatch, test_url, main_url):
    for key, value in (("TEST_DATABASE_URL", test_url), ("DATABASE_URL", main_url)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError):
        isolated_test_url()


def test_documentation_endpoints(client_factory):
    with client_factory() as client:
        swagger = client.get("/docs")
        redoc = client.get("/redoc")
        spec = client.get("/openapi.json")
    assert swagger.status_code == redoc.status_code == spec.status_code == 200
    assert "SwaggerUIBundle" in swagger.text
    assert "<redoc" in redoc.text
    assert spec.json()["info"]["version"] == "0.4.2"
    assert "/v1/users/{user_id}/recommendations" in spec.json()["paths"]


def test_api_with_limited_database_role(client_factory, connection):
    schema = connection.scalar(text("SELECT current_schema()"))
    role = "app_" + uuid4().hex
    connection.execute(text(f"CREATE ROLE {role} NOSUPERUSER NOCREATEDB NOCREATEROLE"))
    connection.execute(text(f"GRANT USAGE ON SCHEMA {schema} TO {role}"))
    connection.execute(text(f"GRANT SELECT, INSERT ON users, preferences TO {role}"))
    connection.execute(text(f"GRANT USAGE ON SEQUENCE users_id_seq TO {role}"))
    connection.execute(text(f"SET LOCAL ROLE {role}"))
    assert connection.scalar(text("SELECT current_user")) == role
    assert not connection.scalar(text("SELECT has_table_privilege('users', 'DELETE')"))
    assert not connection.scalar(text("SELECT has_schema_privilege(current_schema(), 'CREATE')"))
    with client_factory() as client:
        assert client.get("/health").status_code == 200
        first = add(client, 0.25, 0.5)
        second = add(client, 0.5, 0.25)
        recs = client.get(f"/v1/users/{first}/recommendations").json()["recommendations"]
        assert [item["candidate_id"] for item in recs] == [second]


def new_impression(client, uid, candidate, *, query=""):
    response = client.post(f"/v1/users/{uid}/recommendation-snapshots{query}")
    assert response.status_code == 201
    snapshot = next(
        item for item in response.json()["recommendations"] if item["candidate_id"] == candidate
    )
    return {"event_id": str(uuid4()), "snapshot_id": snapshot["snapshot_id"]}


def post_impression(client, uid, payload):
    response = client.post(f"/v1/users/{uid}/impressions", json=payload)
    assert response.status_code == 201
    return response.json()


def post_reaction(client, uid, impression, kind, event_id=None):
    response = client.post(
        f"/v1/users/{uid}/impressions/{impression['event_id']}/reactions",
        json={"event_id": event_id or str(uuid4()), "type": kind},
    )
    assert response.status_code == 201
    return response.json()


def get_history(client, uid, **params):
    response = client.get(f"/v1/users/{uid}/interactions", params=params)
    assert response.status_code == 200
    return response.json()


def test_only_confirmed_impression_records_an_event(client_factory, connection):
    with client_factory() as client:
        uid = add(client, 0.3, 0.4)
        candidate = add(client, 0.4, 0.3)
        add(client, 0.5, 0.5)
        path = f"/v1/users/{uid}"
        ordinary = client.get(f"{path}/recommendations?limit=1").json()
        assert ordinary["recommendations"][0]["candidate_id"] == candidate
        assert connection.scalar(text("SELECT count(*) FROM recommendation_snapshots")) == 0
        assert get_history(client, uid) == {"user_id": uid, "events": [], "next_after": None}

        payload = new_impression(client, uid, candidate, query="?limit=1")
        assert connection.scalar(text("SELECT count(*) FROM recommendation_snapshots")) == 1
        assert get_history(client, uid)["events"] == []
        assert client.get(f"{path}/matches").json() == {"user_id": uid, "candidate_ids": []}

        event = post_impression(client, uid, payload)
        assert event["type"] == "impression" and event["impression_id"] is None
        assert event["event_id"] == payload["event_id"]
        assert event["user_id"] == uid and event["candidate_id"] == candidate
        snapshot = event["snapshot"]
        assert snapshot["id"] == payload["snapshot_id"] and snapshot["position"] == 1
        assert snapshot["algorithm"] == ordinary["algorithm"]
        assert snapshot["feature_names"] == list(load_features())
        assert all(
            snapshot[field] == ordinary["recommendations"][0][field]
            for field in ("forward_score", "reverse_score", "score")
        )
        shown = datetime.fromisoformat(event["occurred_at"])
        captured = datetime.fromisoformat(snapshot["created_at"])
        assert shown.tzinfo == captured.tzinfo == timezone.utc
        assert shown >= captured
        assert get_history(client, uid)["events"] == [event]
        assert get_history(client, candidate)["events"] == []


def test_reactions_and_matches_use_latest_explicit_reaction(client_factory):
    with client_factory() as client:
        uid = add(client, 0.4, 0.4)
        peer = add(client, 0.4, 0.4)
        original_profiles = {who: client.get(f"/v1/users/{who}").json() for who in (uid, peer)}
        original_recommendations = {
            who: client.get(f"/v1/users/{who}/recommendations").json() for who in (uid, peer)
        }
        impression = post_impression(client, uid, new_impression(client, uid, peer))
        reverse = post_impression(client, peer, new_impression(client, peer, uid))
        like = post_reaction(client, uid, impression, "like")
        assert like["type"] == "like" and like["impression_id"] == impression["event_id"]
        assert like["candidate_id"] == peer and like["user_id"] == uid and like["snapshot"] is None
        assert client.get(f"/v1/users/{uid}/matches").json()["candidate_ids"] == []
        post_reaction(client, peer, reverse, "like")
        assert client.get(f"/v1/users/{uid}/matches").json()["candidate_ids"] == [peer]
        assert client.get(f"/v1/users/{peer}/matches").json()["candidate_ids"] == [uid]

        second = post_impression(client, uid, new_impression(client, uid, peer))
        assert client.get(f"/v1/users/{uid}/matches").json()["candidate_ids"] == [peer]
        dislike = post_reaction(client, uid, second, "dislike")
        assert dislike["type"] == "dislike" and dislike["impression_id"] == second["event_id"]
        assert client.get(f"/v1/users/{uid}/matches").json()["candidate_ids"] == []
        assert client.get(f"/v1/users/{peer}/matches").json()["candidate_ids"] == []
        assert post_reaction(client, uid, impression, "like", like["event_id"]) == like
        assert client.get(f"/v1/users/{uid}/matches").json()["candidate_ids"] == []
        restored = post_reaction(client, uid, second, "like")
        assert client.get(f"/v1/users/{uid}/matches").json()["candidate_ids"] == [peer]
        assert get_history(client, uid)["events"] == [impression, like, second, dislike, restored]
        for who, original in original_profiles.items():
            assert client.get(f"/v1/users/{who}").json() == original
            assert (
                client.get(f"/v1/users/{who}/recommendations").json()
                == original_recommendations[who]
            )


def test_feedback_idempotence_and_repeated_show(client_factory, connection):
    with client_factory() as client:
        uid = add(client, 0.5, 0.5)
        peer = add(client, 0.5, 0.5)
        path = f"/v1/users/{uid}/impressions"
        request = new_impression(client, uid, peer)
        first = post_impression(client, uid, request)
        assert post_impression(client, uid, request) == first
        second = post_impression(client, uid, request | {"event_id": str(uuid4())})
        assert second["sequence"] > first["sequence"]
        assert second["snapshot"] == first["snapshot"] and second["event_id"] != first["event_id"]
        conflict = new_impression(client, uid, peer) | {"event_id": first["event_id"]}
        assert client.post(path, json=conflict).status_code == 409
        reaction = post_reaction(client, uid, first, "like")
        assert post_reaction(client, uid, first, "like", reaction["event_id"]) == reaction
        reaction_path = f"{path}/{first['event_id']}/reactions"
        payload = {"event_id": reaction["event_id"], "type": "dislike"}
        response = client.post(reaction_path, json=payload)
        assert response.status_code == 409 and response.json() == {"detail": "event_id_conflict"}
        assert (
            client.post(reaction_path, json=payload | {"event_id": first["event_id"]}).status_code
            == 409
        )
        assert get_history(client, uid)["events"] == [first, second, reaction]
        assert connection.scalar(text("SELECT count(*) FROM interactions")) == 3


def test_feedback_rejects_invalid_ids_refs_and_client_scores(client_factory):
    with client_factory() as client:
        uid = add(client, 0.5, 0.5)
        path = f"/v1/users/{uid}"
        assert client.post(f"{path}/recommendation-snapshots").json()["recommendations"] == []
        peer = add(client, 0.5, 0.5)
        request = new_impression(client, uid, peer)
        for field, value in (
            ("event_id", "x"),
            ("snapshot_id", 1),
            ("forward_score", 1),
            ("candidate_id", uid),
        ):
            assert (
                client.post(f"{path}/impressions", json=request | {field: value}).status_code == 422
            )
        assert (
            client.post(
                f"{path}/impressions", json=request | {"snapshot_id": str(uuid4())}
            ).status_code
            == 404
        )
        assert client.post(f"/v1/users/{peer}/impressions", json=request).status_code == 404
        assert (
            client.post(f"{path}/recommendation-snapshots?algorithm=arbitrary").status_code == 422
        )
        assert client.post(f"{path}/recommendation-snapshots?limit=101").status_code == 422
        event = post_impression(client, uid, request)
        payload = {"event_id": str(uuid4()), "type": "like"}

        def reaction_response(who, impression_id, body=payload):
            return client.post(f"/v1/users/{who}/impressions/{impression_id}/reactions", json=body)

        assert (
            reaction_response(uid, event["event_id"], payload | {"type": "impression"}).status_code
            == 422
        )
        assert reaction_response(uid, "invalid").status_code == 422
        assert reaction_response(uid, uuid4()).status_code == 404
        assert reaction_response(peer, event["event_id"]).status_code == 404
        reaction = post_reaction(client, uid, event, "dislike")
        assert reaction_response(uid, reaction["event_id"]).status_code == 404
        assert client.post("/v1/users/0/impressions", json=request).status_code == 422
        assert client.post(f"/v1/users/{2**63}/recommendation-snapshots").status_code == 422
        assert client.get(f"{path}/interactions?after=-1").status_code == 422
        assert client.get("/v1/users/999/interactions").status_code == 404
        assert client.get("/v1/users/999/matches").status_code == 404


@pytest.mark.parametrize(
    "algorithm", [ReciprocalBaseline(), ReciprocalWeighted()], ids=lambda item: item.name
)
def test_snapshot_replays_the_ranked_state_after_profile_changes(
    client_factory, connection, algorithm
):
    names = load_features()
    with client_factory() as client:
        uid = add(client, 0.2, 0.3)
        first = add(client, 0.3, 0.2)
        peer = add(client, 0.4, 0.4)
        connection.execute(
            preferences.update()
            .where(preferences.c.user_id == uid)
            .values(adaptive_weights=dict.fromkeys(names, 0) | {names[0]: 0.75})
        )
        payload = new_impression(client, uid, peer, query=f"?algorithm={algorithm.name}")
        for who in (uid, peer):
            connection.execute(
                users.update()
                .where(users.c.id == who)
                .values(characteristics=dict.fromkeys(names, 1))
            )
            connection.execute(
                preferences.update()
                .where(preferences.c.user_id == who)
                .values(
                    adaptive_preferences=dict.fromkeys(names, 0.8),
                    adaptive_weights=dict.fromkeys(names, 0.1),
                )
            )
        event = post_impression(client, uid, payload)
        snapshot = event["snapshot"]
        assert snapshot["position"] == 2 and first != event["candidate_id"]
        assert snapshot["user"]["characteristics"] == [0.2] * len(names)
        assert snapshot["user"]["preferences"] == [0.3] * len(names)
        assert snapshot["user"]["weights"] == [0.75] + [0.0] * (len(names) - 1)
        assert snapshot["candidate"]["characteristics"] == [0.4] * len(names)
        assert snapshot["candidate"]["preferences"] == [0.4] * len(names)
        assert snapshot["candidate"]["weights"] == [1.0] * len(names)
        actors = [
            Profile(**{key: tuple(value) for key, value in snapshot[side].items()})
            for side in ("user", "candidate")
        ]
        scores = asdict(algorithm.compare(*actors))
        assert {field: snapshot[field] for field in scores} == scores
        assert snapshot["algorithm"] == algorithm.name
        connection.execute(
            preferences.update()
            .where(preferences.c.user_id == peer)
            .values(adaptive_weights=dict.fromkeys(names, 0))
        )
        assert get_history(client, uid)["events"] == [event]


def test_history_has_deterministic_order_and_cursor_with_equal_times(client_factory, connection):
    with client_factory() as client:
        uid = add(client, 0.5, 0.5)
        peer = add(client, 0.5, 0.5)
        request = new_impression(client, uid, peer)
        first = post_impression(client, uid, request)
        other = post_impression(client, peer, new_impression(client, peer, uid))
        second = post_impression(client, uid, request | {"event_id": str(uuid4())})
        third = post_reaction(client, uid, second, "like")
        assert first["sequence"] < other["sequence"] < second["sequence"] < third["sequence"]
        fixed_time = datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)
        connection.execute(interactions.update().values(occurred_at=fixed_time))
        first_page = get_history(client, uid, limit=2)
        assert first_page["next_after"] == second["sequence"]
        last_page = get_history(client, uid, limit=2, after=first_page["next_after"])
        assert last_page["next_after"] is None
        events = first_page["events"] + last_page["events"]
        assert [event["event_id"] for event in events] == [
            item["event_id"] for item in (first, second, third)
        ]
        assert all(datetime.fromisoformat(event["occurred_at"]) == fixed_time for event in events)
        assert get_history(client, uid, after=third["sequence"])["events"] == []


def test_feedback_migration_constraints_and_downgrade(isolated_connection):
    conn = isolated_connection
    config = migration_config(conn)
    command.upgrade(config, "0003_preference_initialization")
    names = load_features()
    with Session(conn, join_transaction_mode="create_savepoint") as db, db.begin():
        populate(db, dataset(names, 2, 42))
    users_before = conn.execute(users.select().order_by(users.c.id)).all()
    preferences_before = conn.execute(preferences.select().order_by(preferences.c.user_id)).all()
    assert not inspect(conn).has_table("interactions")

    command.upgrade(config, "head")
    command.check(config)
    assert conn.scalar(text("SELECT version_num FROM alembic_version")) == "0005_photo_analyses"
    assert inspect(conn).has_table("recommendation_snapshots")
    snapshot_id = uuid4()
    base_snapshot = dict(
        id=snapshot_id,
        user_id=1,
        candidate_id=2,
        algorithm="reciprocal_weighted_v1",
        position=1,
        state={},
        forward_score=1,
        reverse_score=1,
        score=1,
    )
    with pytest.raises(IntegrityError), conn.begin_nested():
        conn.execute(snapshots.insert().values(**(base_snapshot | {"candidate_id": 1})))
    conn.execute(snapshots.insert().values(**base_snapshot))
    base_impression = dict(
        event_id=uuid4(), user_id=1, candidate_id=2, kind="impression", snapshot_id=snapshot_id
    )
    for bad in ({"candidate_id": 1}, {"user_id": 2, "candidate_id": 1}, {"snapshot_id": None}):
        with pytest.raises(IntegrityError), conn.begin_nested():
            conn.execute(interactions.insert().values(**(base_impression | bad)))
    conn.execute(interactions.insert().values(**base_impression))
    base_reaction = dict(
        event_id=uuid4(),
        user_id=1,
        candidate_id=2,
        kind="like",
        impression_id=base_impression["event_id"],
    )
    for bad in ({"user_id": 2, "candidate_id": 1}, {"kind": "other"}):
        with pytest.raises(IntegrityError), conn.begin_nested():
            conn.execute(interactions.insert().values(**(base_reaction | bad)))
    conn.execute(interactions.insert().values(**base_reaction))
    with pytest.raises(IntegrityError), conn.begin_nested():
        conn.execute(
            interactions.insert().values(
                **(
                    base_reaction
                    | {
                        "event_id": uuid4(),
                        "impression_id": base_reaction["event_id"],
                    }
                )
            )
        )

    command.downgrade(config, "0003_preference_initialization")
    assert not inspect(conn).has_table("interactions")
    assert not inspect(conn).has_table("recommendation_snapshots")
    assert conn.execute(users.select().order_by(users.c.id)).all() == users_before
    assert (
        conn.execute(preferences.select().order_by(preferences.c.user_id)).all()
        == preferences_before
    )
    command.upgrade(config, "head")
    assert conn.scalar(text("SELECT count(*) FROM interactions")) == 0
    assert conn.scalar(text("SELECT count(*) FROM recommendation_snapshots")) == 0
    command.check(config)


PHOTO = b"\x89PNG\r\n\x1a\n" + b"test-image-bytes"


def photo_upload(client, uid, data=PHOTO, mime="image/png"):
    return client.post(
        f"/v1/users/{uid}/photo-analyses", files={"image": ("personal-name.png", data, mime)}
    )


def photo_transport(monkeypatch, handler):
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        PhotoAnalysisClient,
        "from_env",
        lambda: PhotoAnalysisClient("http://mock", 1, transport=transport),
    )


def test_photo_submission_confirmation_and_isolation(client_factory, connection, monkeypatch):
    calls = []
    draft = PHOTO_RESULT | {"eye_color": None}

    def upstream(request):
        assert not connection.in_nested_transaction()
        calls.append(request)
        assert request.method == "POST" and request.url.path == "/analyses"
        assert PHOTO in request.content
        assert b'name="image"; filename="photo.png"' in request.content
        assert b'name="user_id"\r\n\r\n1\r\n' in request.content
        assert b'name="profile_id"' not in request.content
        assert b"personal-name" not in request.content
        return httpx.Response(
            201,
            json=draft,
            headers={"X-Analysis-Id": "external-1", "Location": "/analyses/external-1"},
        )

    photo_transport(monkeypatch, upstream)
    with client_factory() as client:
        uid = add(client, 0.4, 0.4)
        stranger = add(client, 0.5, 0.5)
        user_path = f"/v1/users/{uid}"
        profile_before = client.get(user_path).json()
        recommendations_before = client.get(user_path + "/recommendations").json()
        assert client.get(user_path + "/appearance").json()["appearance"] is None
        assert photo_upload(client, 999).status_code == 404 and not calls
        response = photo_upload(client, uid)
        assert response.status_code == 201
        analysis = response.json()
        assert analysis["status"] == "completed" and analysis["result"] == draft
        assert (
            connection.scalar(
                photo_analyses.select().with_only_columns(photo_analyses.c.external_id)
            )
            == "external-1"
        )
        assert analysis["result"]["has_glasses"] is False
        assert analysis["result"]["eye_color"] is None
        assert analysis["confirmed"] is None and analysis["created_at"].endswith("Z")
        route = f"/photo-analyses/{analysis['analysis_id']}"
        assert client.get(user_path + route).json() == analysis
        assert client.get(f"/v1/users/{stranger}" + route).status_code == 404
        assert client.post(f"/v1/users/{stranger}" + route + "/confirm", json={}).status_code == 404
        assert (
            client.post(user_path + route + "/confirm", json={"has_beard": "false"}).status_code
            == 422
        )
        invalid = client.post(user_path + route + "/confirm", json={"hair_length": "bald"})
        assert invalid.status_code == 422
        assert invalid.json() == {"detail": "invalid_photo_appearance"}
        assert client.get(user_path + route).json() == analysis
        corrections = {"eye_color": "gray", "has_beard": False, "hair_length": None}
        confirmed = client.post(user_path + route + "/confirm", json=corrections).json()
        assert confirmed["result"] == draft and confirmed["confirmed"] == draft | corrections
        assert confirmed["status"] == "confirmed" and confirmed["confirmed_at"].endswith("Z")
        assert client.post(user_path + route + "/confirm", json=corrections).json() == confirmed
        assert client.post(user_path + route + "/confirm", json={}).status_code == 409
        saved = client.get(user_path + "/appearance").json()
        assert saved["appearance"] == draft | corrections
        next_analysis = photo_upload(client, uid).json()
        assert next_analysis["status"] == "completed"
        assert client.get(user_path + "/appearance").json() == saved
        next_route = f"{user_path}/photo-analyses/{next_analysis['analysis_id']}"
        bald = {"hair_length": "bald", "hair_color": None}
        assert client.post(next_route + "/confirm", json=bald).json()["confirmed"] == draft | bald
        assert (
            client.get(user_path + "/appearance").json()["analysis_id"]
            == next_analysis["analysis_id"]
        )
        assert client.get(user_path).json() == profile_before
        assert client.get(user_path + "/recommendations").json() == recommendations_before
        raw = connection.scalar(
            photo_analyses.select().with_only_columns(photo_analyses.c.raw_result).limit(1)
        )
        assert json.loads(raw) == draft and len(calls) == 2
        schema = client.get("/openapi.json").json()
        upload = schema["paths"]["/v1/users/{user_id}/photo-analyses"]["post"]["requestBody"]
        assert (
            upload["content"]["multipart/form-data"]["schema"]["properties"]["image"]["format"]
            == "binary"
        )
        inputs = schema["components"]["schemas"]["AppearanceInput"]
        colors = inputs["properties"]["hair_color"]["anyOf"][0]["enum"]
        assert "white" in colors and "bald" not in colors
        assert inputs["then"]["properties"]["hair_color"] == {"type": "null"}


@pytest.mark.parametrize(
    ("scenario", "status", "code"),
    [
        ("connection", 503, "photo_analysis_unavailable"),
        ("timeout", 504, "photo_analysis_timeout"),
        ("unavailable", 503, "photo_analysis_unavailable"),
        ("invalid_json", 502, "invalid_photo_analysis_response"),
        ("invalid_type", 502, "invalid_photo_analysis_response"),
        ("incomplete", 502, "invalid_photo_analysis_response"),
        ("invalid_category", 502, "invalid_photo_analysis_response"),
        ("bald_color", 502, "invalid_photo_analysis_response"),
        ("bald_with_color", 502, "invalid_photo_analysis_response"),
        ("invalid_header_id", 502, "invalid_photo_analysis_response"),
        ("conflicting_header_id", 502, "invalid_photo_analysis_response"),
        ("not_configured", 503, "photo_analysis_not_configured"),
    ],
)
def test_photo_provider_errors_preserve_core_api(
    client_factory, monkeypatch, scenario, status, code
):
    def upstream(request):
        if scenario == "connection":
            raise httpx.ConnectError("unavailable")
        if scenario == "timeout":
            raise httpx.ReadTimeout("timeout")
        if scenario == "unavailable":
            return httpx.Response(503)
        if scenario == "invalid_json":
            return httpx.Response(200, text="not JSON")
        if scenario == "invalid_header_id":
            return httpx.Response(201, json=PHOTO_RESULT, headers={"X-Analysis-Id": "invalid/id"})
        if scenario == "conflicting_header_id":
            return httpx.Response(
                201,
                json={"analysis_id": "body-id", "status": "completed", "result": PHOTO_RESULT},
                headers={"X-Analysis-Id": "different-id"},
            )
        payload = PHOTO_RESULT.copy()
        if scenario == "invalid_type":
            payload["has_glasses"] = 0
        elif scenario == "invalid_category":
            payload["eye_color"] = "violet"
        elif scenario == "bald_color":
            payload["hair_color"] = "bald"
        elif scenario == "bald_with_color":
            payload["hair_length"] = "bald"
        else:
            payload.pop("eye_color")
        return httpx.Response(200, json=payload)

    if scenario == "not_configured":
        monkeypatch.delenv("PHOTO_ANALYSIS_API_URL", raising=False)
    else:
        photo_transport(monkeypatch, upstream)
    with client_factory() as client:
        uid = add(client, 0.4, 0.4)
        response = photo_upload(client, uid)
        assert response.status_code == status and response.json() == {"detail": code}
        assert client.get(f"/v1/users/{uid}/appearance").json()["appearance"] is None
        assert client.get(f"/v1/users/{uid}/recommendations").status_code == 200


def test_photo_rejected_and_invalid_uploads(client_factory, monkeypatch):
    calls = []

    def upstream(request):
        calls.append(request)
        return httpx.Response(422, json={"detail": "no_person"})

    photo_transport(monkeypatch, upstream)
    with client_factory() as client:
        uid = add(client, 0.4, 0.4)
        route = f"/v1/users/{uid}/photo-analyses"
        assert photo_upload(client, uid, mime="image/gif").status_code == 415
        assert photo_upload(client, uid, data=b"not an image").status_code == 415
        assert photo_upload(client, uid, data=PHOTO + b"x" * MAX_PHOTO_BYTES).status_code == 413
        assert (
            photo_upload(client, uid, data=PHOTO + b"x" * (MAX_PHOTO_BYTES + 32 * 1024)).status_code
            == 413
        )
        assert (
            client.post(
                route, content=b"malformed", headers={"Content-Type": "multipart/form-data"}
            ).status_code
            == 400
        )
        assert (
            client.post(route, files={"wrong": ("photo.png", PHOTO, "image/png")}).status_code
            == 422
        )
        assert client.get(f"/v1/users/{uid}/photo-analyses/unknown").status_code == 422
        assert not calls
        response = photo_upload(client, uid)
        assert response.status_code == 201
        analysis = response.json()
        assert analysis["status"] == "rejected" and analysis["error_code"] == "no_person"
        assert client.post(f"{route}/{analysis['analysis_id']}/confirm", json={}).status_code == 409
        assert len(calls) == 1


def test_photo_pending_can_retry_after_timeout(client_factory, connection, monkeypatch):
    states = iter(("timeout", "wrong_id", "completed"))

    def upstream(request):
        assert not connection.in_nested_transaction()
        if request.method == "POST":
            return httpx.Response(202, json={"analysis_id": 41})
        assert request.url.path == "/analyses/41"
        state = next(states)
        if state == "timeout":
            raise httpx.ReadTimeout("timeout")
        return httpx.Response(
            200,
            json={
                "analysis_id": "wrong" if state == "wrong_id" else "41",
                "status": "completed",
                "result": PHOTO_RESULT,
            },
        )

    photo_transport(monkeypatch, upstream)
    with client_factory() as client:
        uid = add(client, 0.4, 0.4)
        submitted = photo_upload(client, uid).json()
        assert submitted["status"] == "pending"
        route = f"/v1/users/{uid}/photo-analyses/{submitted['analysis_id']}"
        assert client.get(route).status_code == 504
        assert client.get(route).status_code == 502
        assert client.get(route).json()["result"] == PHOTO_RESULT
        assert client.get(route).json()["status"] == "completed"


@contextmanager
def photo_test_server(app):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as transport:
        transport.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = Thread(target=server.run, kwargs={"sockets": [transport]}, daemon=True)
        url = f"http://127.0.0.1:{transport.getsockname()[1]}"
        thread.start()
        try:
            deadline = monotonic() + 10
            while not server.started and thread.is_alive() and monotonic() < deadline:
                sleep(0.05)
            assert server.started
            yield url
        finally:
            server.should_exit = True
            thread.join(10)
            assert not thread.is_alive()


@pytest.mark.parametrize("scenario", ["success", "async", "bald"])
def test_photo_full_http_round_trip_uses_profile_callback(connection, monkeypatch, scenario):
    app = create_app(database_url=connection.engine.url)

    def test_session():
        with Session(connection, join_transaction_mode="create_savepoint") as db:
            yield db

    app.dependency_overrides[session] = test_session
    expected = PHOTO_RESULT
    if scenario == "bald":
        expected = PHOTO_RESULT | {"hair_length": "bald", "hair_color": None}
    with photo_test_server(app) as profile_url:
        with photo_test_server(create_mock(profile_url, scenario)) as mock_url:
            monkeypatch.setenv("PHOTO_ANALYSIS_API_URL", mock_url)
            monkeypatch.setenv("PHOTO_ANALYSIS_TIMEOUT_SECONDS", "5")
            with httpx.Client(base_url=profile_url, trust_env=False, timeout=10) as client:
                uid = add(client, 0.4, 0.4)
                response = photo_upload(client, uid)
                assert response.status_code == 201
                analysis = response.json()
                route = f"/v1/users/{uid}/photo-analyses/{analysis['analysis_id']}"
                if scenario == "async":
                    assert analysis["status"] == "pending"
                    assert client.post(route + "/confirm", json={}).status_code == 409
                    assert client.get(route).json()["status"] == "pending"
                else:
                    assert analysis["status"] == "completed" and analysis["result"] == expected
                assert client.get(route).json()["result"] == expected
                assert client.post(route + "/confirm", json={}).json()["status"] == "confirmed"
                assert client.get(f"/v1/users/{uid}/appearance").json()["appearance"] == expected
                missing = httpx.post(
                    mock_url + "/analyses",
                    files={"image": ("photo.png", PHOTO, "image/png")},
                    data={"user_id": "999"},
                    trust_env=False,
                    timeout=5,
                )
                assert missing.status_code == 404 and missing.json() == {
                    "detail": "profile_not_found"
                }


def test_photo_migration_and_downgrade(isolated_connection):
    conn = isolated_connection
    config = migration_config(conn)
    command.upgrade(config, "0004_interactions")
    with Session(conn, join_transaction_mode="create_savepoint") as db, db.begin():
        populate(db, dataset(load_features(), 2, 42))
    before = conn.execute(preferences.select().order_by(preferences.c.user_id)).all()
    before_users = conn.execute(users.select().order_by(users.c.id)).all()
    command.upgrade(config, "head")
    command.check(config)
    assert inspect(conn).has_table("photo_analyses")
    conn.execute(
        photo_analyses.insert().values(
            id=uuid4(),
            user_id=1,
            status="completed",
            raw_result=json.dumps(PHOTO_RESULT),
            result=PHOTO_RESULT,
        )
    )
    command.downgrade(config, "0004_interactions")
    assert not inspect(conn).has_table("photo_analyses")
    assert inspect(conn).has_table("interactions")
    assert conn.execute(preferences.select().order_by(preferences.c.user_id)).all() == before
    assert conn.execute(users.select().order_by(users.c.id)).all() == before_users
