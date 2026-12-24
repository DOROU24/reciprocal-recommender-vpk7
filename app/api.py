from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path as FilePath
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import UUID4, AliasChoices, AwareDatetime, BaseModel, ConfigDict, Field
from sqlalchemy import text
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from .db import Repository, make_engine
from .features import load_features, valid_vector
from .feedback_db import EventConflict, FeedbackRepository, ReferenceNotFound
from .initialization import (
    WEIGHTED_NEIGHBORS,
    CoordinateSource,
    InitializationConfig,
    Observations,
    PreferenceInitializer,
)
from .ranking import Algorithm, ReciprocalBaseline, ReciprocalWeighted
from .photo_api import photo_router
from .photo_client import PhotoServiceError
from .service import (
    IncompleteProfile,
    UnknownUser,
    profile,
    rank,
    recommend,
    register,
    require_user,
)

Unit = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
UserId = Annotated[int, Path(gt=0, le=2**63 - 1)]
AlgorithmName = Literal["reciprocal_baseline_v1", "reciprocal_weighted_v1"]
WeightSource = Literal["explicit", "default", "migrated", "initialized"]
ReactionType = Literal["like", "dislike"]
RankLimit = Annotated[int, Query(ge=1, le=100)]
RankAlgorithm = Annotated[
    AlgorithmName | None, Query(description="Defaults to reciprocal_weighted_v1")
]


class UserInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    characteristics: dict[str, Unit]
    initial_preferences: dict[str, Unit | None] = Field(
        validation_alias=AliasChoices("initial_preferences", "preferences")
    )
    weights: dict[str, Unit | None] | None = None


class UserOutput(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    characteristics: dict[str, Unit]
    initial_preferences: dict[str, Unit]
    adaptive_preferences: dict[str, Unit]
    initial_weights: dict[str, Unit]
    adaptive_weights: dict[str, Unit]
    initial_weights_source: WeightSource
    input_preferences: dict[str, Unit | None]
    input_weights: dict[str, Unit | None]
    preference_sources: dict[str, CoordinateSource]
    weight_sources: dict[str, CoordinateSource]
    initialization_algorithm: str


class Recommendation(BaseModel):
    candidate_id: int
    forward_score: Unit
    reverse_score: Unit
    score: Unit


class Result(BaseModel):
    user_id: int
    algorithm: str
    recommendations: list[Recommendation]


class SnapshotRecommendation(Recommendation):
    snapshot_id: UUID4


class SnapshotResult(Result):
    recommendations: list[SnapshotRecommendation]


class ImpressionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: UUID4
    snapshot_id: UUID4


class ReactionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: UUID4
    type: ReactionType


class RankedProfile(BaseModel):
    characteristics: list[Unit]
    preferences: list[Unit]
    weights: list[Unit]


class RankingSnapshot(BaseModel):
    id: UUID4
    created_at: AwareDatetime
    algorithm: str
    position: int
    feature_names: list[str]
    user: RankedProfile
    candidate: RankedProfile
    forward_score: Unit
    reverse_score: Unit
    score: Unit


class Interaction(BaseModel):
    sequence: int
    event_id: UUID4
    user_id: int
    candidate_id: int
    type: Literal["impression", "like", "dislike"]
    occurred_at: AwareDatetime
    impression_id: UUID4 | None
    snapshot: RankingSnapshot | None


class History(BaseModel):
    user_id: int
    events: list[Interaction]
    next_after: int | None


class Matches(BaseModel):
    user_id: int
    candidate_ids: list[int]


def session(request: Request):
    with Session(request.app.state.engine) as db:
        yield db


def create_app(
    algorithm: Algorithm | None = None,
    *,
    database_url: str | URL | None = None,
    initializer: PreferenceInitializer = WEIGHTED_NEIGHBORS,
    initialization_config: InitializationConfig = InitializationConfig(),
):
    baseline = ReciprocalBaseline()
    weighted = ReciprocalWeighted()
    algorithms = {baseline.name: baseline, weighted.name: weighted}
    default_ranker = weighted if algorithm is None else algorithm
    names = load_features()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = make_engine(database_url)
        app.state.engine = engine
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(
        title="Reciprocal recommender",
        version="0.4.2",
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        # Keep errors JSON-serializable even for a non-finite numeric input.
        return JSONResponse(
            status_code=422,
            content={
                "detail": [{k: item[k] for k in ("loc", "msg", "type")} for item in error.errors()]
            },
        )

    @app.exception_handler(UnknownUser)
    async def missing(request, error):
        return JSONResponse(status_code=404, content={"detail": "user_not_found"})

    @app.exception_handler(IncompleteProfile)
    async def incomplete(request, error):
        return JSONResponse(status_code=409, content={"detail": "incomplete_profile"})

    @app.exception_handler(ReferenceNotFound)
    async def missing_feedback_reference(request, error):
        return JSONResponse(status_code=404, content={"detail": str(error)})

    @app.exception_handler(EventConflict)
    async def conflicting_feedback_event(request, error):
        return JSONResponse(status_code=409, content={"detail": "event_id_conflict"})

    @app.exception_handler(PhotoServiceError)
    async def failed_photo_analysis(request, error):
        return JSONResponse(status_code=error.status_code, content={"detail": error.code})

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(FilePath(__file__).with_name("dashboard.html"))

    @app.get("/health")
    def health(db: Session = Depends(session)):
        try:
            db.execute(text("SELECT 1"))
        except SQLAlchemyError as error:
            raise HTTPException(503, "database_unavailable") from error
        return {"status": "ok"}

    @app.post("/v1/users", response_model=UserOutput, status_code=201)
    def create_user(body: UserInput, db: Session = Depends(session)):
        weights = body.weights or {}
        checks = (
            ("characteristics", valid_vector(body.characteristics, names), "exactly"),
            ("initial_preferences", body.initial_preferences.keys() <= set(names), "only"),
            ("weights", weights.keys() <= set(names), "only"),
        )
        for field, valid, expectation in checks:
            if not valid:
                raise HTTPException(
                    422,
                    detail=[
                        {
                            "loc": ["body", field],
                            "type": "feature_schema",
                            "msg": f"Expected {expectation} these features: {', '.join(names)}",
                        }
                    ],
                )
        target = Observations(
            None,
            tuple(body.characteristics[key] for key in names),
            tuple(body.initial_preferences.get(key) for key in names),
            tuple(weights.get(key) for key in names),
        )
        with db.begin():
            return register(
                Repository(db),
                names,
                target,
                initializer,
                initialization_config,
                omitted_weights="weights" not in body.model_fields_set,
            )

    @app.get("/v1/users/{user_id}", response_model=UserOutput)
    def get_user(user_id: UserId, db: Session = Depends(session)):
        return require_user(Repository(db).profiles(user_id), user_id, names)

    @app.get("/v1/users/{user_id}/recommendations", response_model=Result)
    def recommendations(
        user_id: UserId,
        limit: RankLimit = 20,
        algorithm: RankAlgorithm = None,
        db: Session = Depends(session),
    ):
        ranker = default_ranker if algorithm is None else algorithms[algorithm]
        return recommend(Repository(db), user_id, limit, names, ranker)

    @app.post(
        "/v1/users/{user_id}/recommendation-snapshots",
        response_model=SnapshotResult,
        status_code=201,
    )
    def create_recommendation_snapshots(
        user_id: UserId,
        limit: RankLimit = 20,
        algorithm: RankAlgorithm = None,
        db: Session = Depends(session),
    ):
        ranker = default_ranker if algorithm is None else algorithms[algorithm]
        with db.begin():
            rows = Repository(db).profiles()
            result = rank(rows, user_id, limit, names, ranker)
            by_id = {row.id: row for row in rows}
            user = asdict(profile(by_id[user_id], names))
            records = []
            for position, item in enumerate(result["recommendations"], start=1):
                snapshot_id = uuid4()
                candidate = asdict(profile(by_id[item["candidate_id"]], names))
                records.append(
                    {
                        **item,
                        "id": snapshot_id,
                        "user_id": user_id,
                        "algorithm": ranker.name,
                        "position": position,
                        "state": {"feature_names": names, "user": user, "candidate": candidate},
                    }
                )
                item["snapshot_id"] = snapshot_id
            FeedbackRepository(db).save_snapshots(records)
        return result

    @app.post("/v1/users/{user_id}/impressions", response_model=Interaction, status_code=201)
    def create_impression(user_id: UserId, body: ImpressionInput, db: Session = Depends(session)):
        with db.begin():
            return FeedbackRepository(db).impression(user_id, body.event_id, body.snapshot_id)

    @app.post(
        "/v1/users/{user_id}/impressions/{impression_id}/reactions",
        response_model=Interaction,
        status_code=201,
    )
    def create_reaction(
        user_id: UserId, impression_id: UUID4, body: ReactionInput, db: Session = Depends(session)
    ):
        with db.begin():
            return FeedbackRepository(db).reaction(user_id, body.event_id, impression_id, body.type)

    @app.get("/v1/users/{user_id}/interactions", response_model=History)
    def interaction_history(
        user_id: UserId,
        after: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0,
        limit: RankLimit = 100,
        db: Session = Depends(session),
    ):
        return FeedbackRepository(db).history(user_id, after, limit)

    @app.get("/v1/users/{user_id}/matches", response_model=Matches)
    def mutual_likes(user_id: UserId, db: Session = Depends(session)):
        return {"user_id": user_id, "candidate_ids": FeedbackRepository(db).matches(user_id)}

    app.include_router(photo_router(session))
    return app


app = create_app()
