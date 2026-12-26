import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from supabase_auth.errors import AuthApiError

from app.api import dependencies
from app.core.config import Settings
from app.main import app
from app.core.security import MAX_REQUEST_BODY_BYTES, RequestSecurityMiddleware

client = TestClient(app)
USER_A = "11111111-1111-4111-8111-111111111111"
USER_B = "22222222-2222-4222-8222-222222222222"


class FakeQuery:
    def __init__(self, db: "FakeDatabase"):
        self.db = db
        self.filters: dict[str, str] = {}
        self.operation = "select"
        self.values: dict = {}
        self.one = False

    def select(self, *_args, **_kwargs):
        if self.operation == "select": self.operation = "select"
        return self
    def eq(self, field, value): self.filters[field] = value; return self
    def order(self, *_args, **_kwargs): return self
    def limit(self, *_args, **_kwargs): return self
    def insert(self, values): self.operation = "insert"; self.values = values; return self
    def update(self, values): self.operation = "update"; self.values = values; return self
    def delete(self): self.operation = "delete"; return self
    def single(self): self.one = True; return self

    def execute(self):
        now = datetime.now(timezone.utc).isoformat()
        rows = [row for row in self.db.rows if all(str(row.get(k)) == str(v) for k, v in self.filters.items())]
        if self.operation == "insert":
            row = {"id": str(uuid4()), **self.values, "created_at": now, "updated_at": now}
            self.db.rows.append(row)
            rows = [row]
        elif self.operation == "update":
            for row in rows:
                row.update(self.values)
                row["updated_at"] = now
        elif self.operation == "delete":
            self.db.rows = [row for row in self.db.rows if row not in rows]
            rows = []
        return SimpleNamespace(data=rows[0] if self.one and rows else None if self.one else rows)


class FakeDatabase:
    def __init__(self):
        self.rows: list[dict] = []

    def table(self, _name): return FakeQuery(self)


class FakeClient:
    def __init__(self, user_id: str, db: FakeDatabase, invalid: bool = False):
        self.db = db
        self.auth = SimpleNamespace(get_user=lambda _token: self._get_user(user_id, invalid))

    def table(self, name): return self.db.table(name)

    @staticmethod
    def _get_user(user_id: str, invalid: bool):
        if invalid:
            raise AuthApiError("bad token", 401, "bad_jwt")
        return SimpleNamespace(user=SimpleNamespace(id=user_id, email=f"{user_id[:4]}@example.test"))


@pytest.fixture
def configured_auth(monkeypatch):
    db = FakeDatabase()
    monkeypatch.setattr(dependencies, "get_settings", lambda: Settings(supabase_url="https://example.supabase.co", supabase_anon_key="public-anon-key"))
    monkeypatch.setattr(dependencies, "create_authenticated_client", lambda token: FakeClient(USER_A if token == "user-a" else USER_B, db))
    return db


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


def test_versioned_status_marks_ai_unimplemented() -> None:
    response = client.get("/api/v1/status")
    assert response.status_code == 200
    assert response.json()["api_version"] == "v1"
    assert response.json()["integrations"]["ai_generation"] == "not_implemented"


def test_projects_reject_missing_token() -> None:
    response = client.get("/api/v1/projects")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "AUTH_REQUIRED"


def test_projects_reject_invalid_token(monkeypatch) -> None:
    monkeypatch.setattr(dependencies, "get_settings", lambda: Settings(supabase_url="https://example.supabase.co", supabase_anon_key="public-anon-key"))
    monkeypatch.setattr(dependencies, "create_authenticated_client", lambda _token: FakeClient(USER_A, FakeDatabase(), invalid=True))
    response = client.get("/api/v1/projects", headers={"Authorization": "Bearer invalid"})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "INVALID_TOKEN"


@pytest.mark.parametrize("method,path,kwargs", [
    ("post", "/api/v1/model-generator/datasets/preview", {"files": {"file": ("x.csv", b"x,y\n1,2\n", "text/csv")}}),
    ("post", "/api/v1/model-generator/datasets/known-id/intelligence", {}),
    ("get", "/api/v1/model-generator/sample", {}),
    ("post", "/api/v1/model-generator/train", {"json": {"dataset_id": "known-id", "target_column": "y", "task": "regression"}}),
    ("get", "/api/v1/model-generator/models/known-id/download", {}),
    ("post", "/api/v1/model-generator/models/known-id/predict", {"files": {"file": ("x.csv", b"x\n1\n", "text/csv")}}),
])
def test_all_model_generator_routes_require_a_valid_bearer_token(monkeypatch, method, path, kwargs):
    missing = getattr(client, method)(path, **kwargs)
    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == "AUTH_REQUIRED"

    monkeypatch.setattr(dependencies, "get_settings", lambda: Settings(supabase_url="https://example.supabase.co", supabase_anon_key="public-anon-key"))
    monkeypatch.setattr(dependencies, "create_authenticated_client", lambda _token: FakeClient(USER_A, FakeDatabase(), invalid=True))
    invalid = getattr(client, method)(path, headers={"Authorization": "Bearer bad-token"}, **kwargs)
    assert invalid.status_code == 401
    assert invalid.json()["error"]["code"] == "INVALID_TOKEN"


def test_project_crud_and_owner_scope(configured_auth) -> None:
    db = configured_auth
    created_response = client.post("/api/v1/projects", headers={"Authorization": "Bearer user-a"}, json={"name": "Account A", "description": "private", "project_type": "application", "owner_id": USER_B})
    assert created_response.status_code == 201
    created = created_response.json()
    assert created["owner_id"] == USER_A

    other_project = {**created, "id": str(uuid4()), "owner_id": USER_B, "name": "Account B"}
    db.rows.append(other_project)
    listed = client.get("/api/v1/projects", headers={"Authorization": "Bearer user-a"})
    assert [item["name"] for item in listed.json()] == ["Account A"]

    detail = client.get(f"/api/v1/projects/{created['id']}", headers={"Authorization": "Bearer user-a"})
    assert detail.status_code == 200
    assert detail.json()["id"] == created["id"]
    assert client.get(f"/api/v1/projects/{other_project['id']}", headers={"Authorization": "Bearer user-a"}).status_code == 404

    updated = client.put(f"/api/v1/projects/{created['id']}", headers={"Authorization": "Bearer user-a"}, json={"name": "Renamed", "description": "updated", "project_type": "model"})
    assert updated.status_code == 200
    assert updated.json()["name"] == "Renamed"

    deleted = client.delete(f"/api/v1/projects/{created['id']}", headers={"Authorization": "Bearer user-a"})
    assert deleted.status_code == 204
    assert client.get(f"/api/v1/projects/{created['id']}", headers={"Authorization": "Bearer user-a"}).status_code == 404
    assert db.rows == [other_project]


def test_project_validation_uses_structured_error(configured_auth) -> None:
    response = client.post("/api/v1/projects", headers={"Authorization": "Bearer user-a"}, json={"name": "", "project_type": "unsupported"})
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
    assert client.post("/api/v1/projects", json=payload).status_code == 401
    allowed = client.post("/api/v1/projects", json=payload, headers={"Origin": "http://localhost:5173"})
    assert allowed.status_code == 401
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
