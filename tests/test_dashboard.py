from fastapi.testclient import TestClient

from app.api import app


def test_dashboard_and_swagger():
    client = TestClient(app)
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert 'id="ranking"' in page.text
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/" not in schema["paths"]
    assert "/v1/users/{user_id}/recommendations" in schema["paths"]
