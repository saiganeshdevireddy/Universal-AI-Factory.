from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.api import dependencies
from app.core.config import Settings
from app.main import app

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
            raise ValueError("bad token")
        return SimpleNamespace(user=SimpleNamespace(id=user_id, email=f"{user_id[:4]}@example.test"))


@pytest.fixture
def configured_auth(monkeypatch):
    db = FakeDatabase()
    monkeypatch.setattr(dependencies, "get_settings", lambda: Settings(supabase_url="https://example.supabase.co", supabase_anon_key="public-anon-key"))
    monkeypatch.setattr(dependencies, "create_authenticated_client", lambda token: FakeClient(USER_A if token == "user-a" else USER_B, db))
    return db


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
