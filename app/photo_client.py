"""Adapter for the provisional external photo-analysis REST contract."""

import json
import os
import re
from dataclasses import dataclass
from math import isfinite
from typing import Literal, Self
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator


class Appearance(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    hair_color: Literal["black", "brown", "blonde", "red", "gray", "white", "other"] | None = None
    hair_length: Literal["short", "medium", "long", "bald"] | None = None
    eye_color: Literal["brown", "blue", "green", "gray", "hazel", "other"] | None = None
    has_glasses: bool | None = None
    has_beard: bool | None = None


class AppearanceInput(Appearance):
    model_config = ConfigDict(
        json_schema_extra={
            "if": {"required": ["hair_length"], "properties": {"hair_length": {"const": "bald"}}},
            "then": {"properties": {"hair_color": {"type": "null"}}},
        }
    )

    @model_validator(mode="after")
    def validate_bald_hair(self) -> Self:
        if self.hair_length == "bald" and self.hair_color is not None:
            raise ValueError("hair_color must be null when hair_length is bald")
        return self


@dataclass(frozen=True)
class Photo:
    content_type: str
    data: bytes


@dataclass(frozen=True)
class RemoteAnalysis:
    status: Literal["pending", "completed", "rejected"]
    external_id: str | None
    raw_result: str
    result: dict | None = None
    error_code: str | None = None


class PhotoServiceError(Exception):
    def __init__(self, status_code: int, code: str):
        super().__init__(code)
        self.status_code = status_code
        self.code = code


def _invalid_response():
    return PhotoServiceError(502, "invalid_photo_analysis_response")


def _invalid_json_constant(_):
    raise ValueError("Non-finite JSON constant")


def _remote_id(value):
    if type(value) is int and value > 0:
        value = str(value)
    if not isinstance(value, str) or re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", value) is None:
        raise _invalid_response()
    return value


class PhotoAnalysisClient:
    def __init__(self, base_url: str, timeout: float, *, transport=None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.transport = transport

    @classmethod
    def from_env(cls):
        base_url = os.getenv("PHOTO_ANALYSIS_API_URL", "").strip()
        if not base_url:
            raise PhotoServiceError(503, "photo_analysis_not_configured")
        try:
            url = urlsplit(base_url)
            timeout = float(os.getenv("PHOTO_ANALYSIS_TIMEOUT_SECONDS", "10"))
            # Accessing port validates the authority even before an HTTP request is made.
            port = url.port
            if (
                url.scheme not in ("http", "https")
                or not url.hostname
                or url.username is not None
                or url.query
                or url.fragment
                or port == 0
                or not isfinite(timeout)
                or timeout <= 0
            ):
                raise ValueError("Invalid photo-analysis configuration")
        except ValueError as exc:
            raise PhotoServiceError(503, "photo_analysis_invalid_config") from exc
        return cls(url.geturl(), timeout)

    def submit(self, profile_id: int, photo: Photo) -> RemoteAnalysis:
        suffix = "jpg" if photo.content_type == "image/jpeg" else "png"
        return self._request(
            "POST",
            "/analyses",
            data={"user_id": str(profile_id)},
            files={"image": (f"photo.{suffix}", photo.data, photo.content_type)},
        )

    def poll(self, external_id: str) -> RemoteAnalysis:
        return self._request("GET", f"/analyses/{_remote_id(external_id)}", external_id)

    def _request(self, method, path, external_id=None, **kwargs):
        try:
            with (
                httpx.Client(
                    timeout=self.timeout, trust_env=False, transport=self.transport
                ) as client,
                client.stream(method, self.base_url + path, **kwargs) as response,
            ):
                status_code = response.status_code
                if status_code in (408, 504):
                    raise PhotoServiceError(504, "photo_analysis_timeout")
                if status_code in (429, 502, 503):
                    raise PhotoServiceError(503, "photo_analysis_unavailable")
                if status_code not in (200, 201, 202, 422):
                    raise _invalid_response()
                header_id = response.headers.get("X-Analysis-Id") if status_code == 201 else None
                # The completed response already contains the result. Location is
                # informational; poll() only uses the configured provider and ID.
                body = bytearray()
                for chunk in response.iter_bytes():
                    if len(body) + len(chunk) > 64 * 1024:
                        raise _invalid_response()
                    body.extend(chunk)
                raw_result = body.decode("utf-8")
                raw = json.loads(raw_result, parse_constant=_invalid_json_constant)
        except httpx.TimeoutException as exc:
            raise PhotoServiceError(504, "photo_analysis_timeout") from exc
        except httpx.TransportError as exc:
            raise PhotoServiceError(503, "photo_analysis_unavailable") from exc
        except (ValueError, RecursionError, httpx.InvalidURL, httpx.DecodingError) as exc:
            raise _invalid_response() from exc

        if not isinstance(raw, dict):
            raise _invalid_response()
        for value in (header_id, raw.get("analysis_id")):
            if value is None:
                continue
            returned_id = _remote_id(value)
            if external_id is not None and external_id != returned_id:
                raise _invalid_response()
            external_id = returned_id
        status = raw.get("status")
        no_person = (
            status_code == 422
            and raw.keys() <= {"detail", "analysis_id"}
            and raw.get("detail") == "no_person"
        ) or (
            status_code in (200, 201)
            and raw.keys() <= {"status", "reason", "analysis_id"}
            and status == "rejected"
            and raw.get("reason") == "no_person"
        )
        if no_person:
            return RemoteAnalysis("rejected", external_id, raw_result, error_code="no_person")
        if status_code == 422:
            raise _invalid_response()
        if status in ("pending", "processing") or (
            status is None and raw.keys() == {"analysis_id"}
        ):
            if external_id is None or raw.keys() - {"status", "analysis_id"}:
                raise _invalid_response()
            return RemoteAnalysis("pending", external_id, raw_result)
        if status_code == 202 or status not in (None, "completed"):
            raise _invalid_response()
        if status == "completed" and raw.keys() - {"status", "result", "analysis_id"}:
            raise _invalid_response()
        result = raw if status is None else raw.get("result")
        if not isinstance(result, dict) or result.keys() != Appearance.model_fields.keys():
            raise _invalid_response()
        try:
            validated = AppearanceInput.model_validate(result).model_dump()
        except ValidationError as exc:
            raise _invalid_response() from exc
        return RemoteAnalysis("completed", external_id, raw_result, validated)
