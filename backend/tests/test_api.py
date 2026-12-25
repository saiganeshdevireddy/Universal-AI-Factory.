import asyncio

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.security import MAX_REQUEST_BODY_BYTES, RequestSecurityMiddleware

client = TestClient(app)


def run_security_middleware_with_headers(headers: list[tuple[bytes, bytes]]) -> tuple[int | None, bool]:
    response_status = None
    app_called = False

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        nonlocal response_status
        if message["type"] == "http.response.start":
            response_status = message["status"]

    async def downstream(scope, inner_receive, inner_send):
        nonlocal app_called
        app_called = True

    scope = {"type": "http", "method": "POST", "headers": headers, "client": ("127.0.0.1", 1)}
    middleware = RequestSecurityMiddleware(downstream, cors_origins=["http://localhost:5173"])
    asyncio.run(middleware(scope, receive, send))
    return response_status, app_called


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


def test_host_headers_are_local_while_test_client_remains_supported() -> None:
    assert client.get("/health").status_code == 200
    assert client.get("/health", headers={"Host": "localhost:8000"}).status_code == 200
    denied = client.get("/health", headers={"Host": "attacker.example"})
    assert denied.status_code == 400
    assert denied.json()["error"]["code"] == "INVALID_HOST"


def test_post_origin_is_checked_but_missing_and_allowed_origins_work() -> None:
    payload = {"name": "Test", "project_type": "model"}
    assert client.post("/api/v1/projects", json=payload).status_code == 501
    allowed = client.post("/api/v1/projects", json=payload, headers={"Origin": "http://localhost:5173"})
    assert allowed.status_code == 501
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    denied = client.post("/api/v1/projects", json=payload, headers={"Origin": "https://attacker.example"})
    assert denied.status_code == 403
    assert denied.json()["error"]["code"] == "ORIGIN_NOT_ALLOWED"


def test_oversized_body_without_content_length_stops_before_full_consumption() -> None:
    events = [
        {"type": "http.request", "body": b"x" * (MAX_REQUEST_BODY_BYTES // 2), "more_body": True},
        {"type": "http.request", "body": b"y" * (MAX_REQUEST_BODY_BYTES // 2), "more_body": True},
        {"type": "http.request", "body": b"z", "more_body": True},
        {"type": "http.request", "body": b"remaining-body", "more_body": False},
    ]
    receive_calls = 0
    response_status = None
    app_called = False

    async def receive():
        nonlocal receive_calls
        receive_calls += 1
        return events.pop(0)

    async def send(message):
        nonlocal response_status
        if message["type"] == "http.response.start":
            response_status = message["status"]

    async def downstream(scope, inner_receive, inner_send):
        nonlocal app_called
        app_called = True

    scope = {"type": "http", "method": "POST", "headers": [(b"host", b"localhost")], "client": ("127.0.0.1", 1)}
    middleware = RequestSecurityMiddleware(downstream, cors_origins=["http://localhost:5173"])
    asyncio.run(middleware(scope, receive, send))

    assert response_status == 413
    assert receive_calls == 3
    assert len(events) == 1
    assert not app_called


def test_oversized_content_length_is_rejected_before_body_read() -> None:
    response = client.post("/api/v1/projects", headers={"Content-Length": str(MAX_REQUEST_BODY_BYTES + 1)})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "REQUEST_TOO_LARGE"


@pytest.mark.parametrize(
    "headers",
    [
        [(b"host", b"localhost"), (b"host", b"localhost")],
        [(b"host", b"localhost:bad")],
        [(b"host", b"localhost"), (b"origin", b"http://localhost:5173"), (b"origin", b"http://localhost:5173")],
        [(b"host", b"localhost"), (b"origin", b"http://localhost:5173/path")],
        [(b"host", b"localhost"), (b"content-length", b"4"), (b"content-length", b"4")],
        [(b"host", b"localhost"), (b"content-length", b"+4")],
        [(b"host", b"localhost"), (b"content-length", b"4"), (b"transfer-encoding", b"chunked")],
    ],
)
def test_ambiguous_or_malformed_security_headers_are_rejected(headers: list[tuple[bytes, bytes]]) -> None:
    status, app_called = run_security_middleware_with_headers(headers)
    assert status == 400
    assert not app_called
