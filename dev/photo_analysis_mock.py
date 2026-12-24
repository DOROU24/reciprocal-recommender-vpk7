"""Development-only stand-in for the external service, with a real profile callback."""

import os
from time import sleep
from typing import Annotated
from uuid import uuid4

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse

RESULT = {
    "hair_color": "white",
    "hair_length": "short",
    "eye_color": "green",
    "has_glasses": False,
    "has_beard": True,
}


def create_mock(profile_api: str, scenario: str = "success"):
    app = FastAPI(title="Development photo-analysis mock")
    pending = {}

    @app.post("/analyses", status_code=201)
    def submit(image: Annotated[UploadFile, File()], user_id: Annotated[int, Form(gt=0)]):
        try:
            response = httpx.get(
                f"{profile_api.rstrip('/')}/v1/users/{user_id}", timeout=5, trust_env=False
            )
        except httpx.RequestError as exc:
            raise HTTPException(503, "profile_api_unavailable") from exc
        if response.status_code == 404:
            raise HTTPException(404, "profile_not_found")
        if response.status_code != 200 or response.json().get("id") != user_id:
            raise HTTPException(502, "profile_lookup_failed")
        if not image.size:
            raise HTTPException(422, "image_required")
        if scenario == "no_person":
            raise HTTPException(422, "no_person")
        if scenario == "unavailable":
            raise HTTPException(503, "photo_analysis_unavailable")
        if scenario == "invalid_json":
            return PlainTextResponse("not JSON")
        if scenario == "timeout":
            sleep(2)
        if scenario == "partial":
            return RESULT | {"eye_color": None, "has_beard": None}
        if scenario == "bald":
            return RESULT | {"hair_length": "bald", "hair_color": None}
        if scenario == "async":
            analysis_id = uuid4().hex
            pending[analysis_id] = 0
            return {"analysis_id": analysis_id, "status": "pending"}
        return RESULT

    @app.get("/analyses/{analysis_id}")
    def get_analysis(analysis_id: str):
        if analysis_id not in pending:
            raise HTTPException(404, "analysis_not_found")
        if pending[analysis_id] == 0:
            pending[analysis_id] = 1
            return {"analysis_id": analysis_id, "status": "processing"}
        return {"analysis_id": analysis_id, "status": "completed", "result": RESULT}

    return app


app = create_mock(
    os.getenv("PHOTO_MOCK_PROFILE_API_URL", "http://127.0.0.1:8000"),
    os.getenv("PHOTO_MOCK_SCENARIO", "success"),
)
