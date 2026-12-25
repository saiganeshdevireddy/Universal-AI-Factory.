from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_versioned_status_marks_ai_unimplemented(monkeypatch) -> None:
    response = client.get("/api/v1/status")
    assert response.status_code == 200
    assert response.json()["api_version"] == "v1"
    assert response.json()["integrations"]["ai_generation"] == "not_implemented"


def test_projects_endpoint_returns_clear_not_implemented_error() -> None:
    response = client.get("/api/v1/projects")
    assert response.status_code == 501
    assert response.json()["error"]["code"] == "PROJECT_PERSISTENCE_NOT_IMPLEMENTED"


def test_project_validation_uses_structured_error() -> None:
    response = client.post("/api/v1/projects", json={"name": "", "project_type": "unsupported"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
