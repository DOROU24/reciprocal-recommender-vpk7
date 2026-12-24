from datetime import timezone
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Path, Request
from pydantic import UUID4, AwareDatetime, BaseModel
from python_multipart.exceptions import MultipartParseError
from sqlalchemy.orm import Session
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

from .photo_client import Appearance, AppearanceInput, Photo, PhotoAnalysisClient, PhotoServiceError
from .photo_db import PhotoRepository

MAX_PHOTO_BYTES = 5 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_PHOTO_BYTES + 16 * 1024
IMAGE_HEADERS = {"image/jpeg": b"\xff\xd8\xff", "image/png": b"\x89PNG\r\n\x1a\n"}
UserId = Annotated[int, Path(gt=0, le=2**63 - 1)]


class AnalysisOutput(BaseModel):
    analysis_id: UUID4
    status: Literal["pending", "completed", "rejected", "confirmed"]
    result: Appearance | None
    confirmed: Appearance | None
    error_code: str | None
    created_at: AwareDatetime
    confirmed_at: AwareDatetime | None


class AppearanceOutput(BaseModel):
    analysis_id: UUID4 | None
    appearance: Appearance | None
    confirmed_at: AwareDatetime | None


class _PhotoFormParser(MultiPartParser):
    # The bounded stream fits in memory, including malformed uploads.
    spool_max_size = MAX_REQUEST_BYTES


class _RequestTooLarge(MultiPartException):
    pass


async def read_photo(request: Request) -> Photo:
    if (
        request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        != "multipart/form-data"
    ):
        raise PhotoServiceError(415, "expected_photo_multipart")

    async def bounded_stream():
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_REQUEST_BYTES:
                raise _RequestTooLarge("Photo upload exceeds request limit")
            yield chunk

    try:
        form = await _PhotoFormParser(
            request.headers, bounded_stream(), max_files=1, max_fields=0
        ).parse()
    except _RequestTooLarge as exc:
        raise PhotoServiceError(413, "photo_too_large") from exc
    except (MultiPartException, MultipartParseError, ClientDisconnect) as exc:
        raise PhotoServiceError(400, "invalid_photo_multipart") from exc
    try:
        file = form.get("image")
        if not isinstance(file, UploadFile) or len(form) != 1:
            raise PhotoServiceError(422, "photo_required")
        if file.size is not None and file.size > MAX_PHOTO_BYTES:
            raise PhotoServiceError(413, "photo_too_large")
        content_type = file.content_type
        signature = IMAGE_HEADERS.get(content_type)
        if signature is None:
            raise PhotoServiceError(415, "unsupported_photo_format")
        if await file.read(len(signature)) != signature:
            raise PhotoServiceError(415, "unsupported_photo_format")
        return Photo(content_type, signature + await file.read())
    finally:
        await form.close()


def _utc(value):
    return value.astimezone(timezone.utc) if value is not None else None


def _analysis(row):
    return {
        "analysis_id": row["id"],
        "status": row["status"],
        "result": row["result"],
        "confirmed": row["confirmed"],
        "error_code": row["error_code"],
        "created_at": _utc(row["created_at"]),
        "confirmed_at": _utc(row["confirmed_at"]),
    }


def photo_router(session):
    router = APIRouter(prefix="/v1/users/{user_id}", tags=["Photo analysis"])

    @router.post(
        "/photo-analyses",
        response_model=AnalysisOutput,
        status_code=201,
        responses={400: {}, 404: {}, 413: {}, 415: {}, 422: {}, 502: {}, 503: {}, 504: {}},
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": ["image"],
                            "properties": {"image": {"type": "string", "format": "binary"}},
                        }
                    }
                },
            }
        },
    )
    def submit_photo(
        user_id: UserId,
        photo: Annotated[Photo, Depends(read_photo)],
        db: Session = Depends(session),
    ):
        repository = PhotoRepository(db)
        with db.begin():
            repository.require_user(user_id)
        remote = PhotoAnalysisClient.from_env().submit(user_id, photo)
        with db.begin():
            return _analysis(repository.add(user_id, remote))

    @router.get(
        "/photo-analyses/{analysis_id}",
        response_model=AnalysisOutput,
        responses={404: {}, 502: {}, 503: {}, 504: {}},
    )
    def get_analysis(user_id: UserId, analysis_id: UUID4, db: Session = Depends(session)):
        repository = PhotoRepository(db)
        with db.begin():
            row = repository.get(user_id, analysis_id)
        if row["status"] == "pending":
            remote = PhotoAnalysisClient.from_env().poll(row["external_id"])
            with db.begin():
                if remote.status == "pending":
                    row = repository.get(user_id, analysis_id)
                else:
                    row = repository.complete_pending(user_id, analysis_id, remote)
        return _analysis(row)

    @router.post(
        "/photo-analyses/{analysis_id}/confirm",
        response_model=AnalysisOutput,
        responses={404: {}, 409: {}, 422: {}},
    )
    def confirm_analysis(
        user_id: UserId,
        analysis_id: UUID4,
        correction: AppearanceInput,
        db: Session = Depends(session),
    ):
        with db.begin():
            return _analysis(
                PhotoRepository(db).confirm(
                    user_id, analysis_id, correction.model_dump(exclude_unset=True)
                )
            )

    @router.get("/appearance", response_model=AppearanceOutput, responses={404: {}})
    def get_appearance(user_id: UserId, db: Session = Depends(session)):
        with db.begin():
            row = PhotoRepository(db).latest_appearance(user_id)
        if row is None:
            return {"analysis_id": None, "appearance": None, "confirmed_at": None}
        return {
            "analysis_id": row["id"],
            "appearance": row["confirmed"],
            "confirmed_at": _utc(row["confirmed_at"]),
        }

    return router
