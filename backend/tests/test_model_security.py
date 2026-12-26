import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from sklearn.pipeline import Pipeline

import httpx
import pytest
from fastapi.testclient import TestClient
from supabase_auth.errors import AuthApiError

from app.api import dependencies
from app.core.config import Settings
from app.core.model_resources import model_workers
from app.core.security import RequestSecurityMiddleware
from app.main import app
from app.services import tabular_models as models

A = "11111111-1111-4111-8111-111111111111"
B = "22222222-2222-4222-8222-222222222222"
HEADERS = {"Authorization": "Bearer a"}
client = TestClient(app)


@pytest.fixture(autouse=True)
def auth(monkeypatch):
    monkeypatch.setattr(dependencies, "get_settings", lambda: Settings(supabase_url="https://example.supabase.co", supabase_anon_key="test"))
    def make_client(token):
        return SimpleNamespace(auth=SimpleNamespace(get_user=lambda _: SimpleNamespace(user=SimpleNamespace(id=A if token == "a" else B, email=None))))
    monkeypatch.setattr(dependencies, "create_authenticated_client", make_client)
    models.clear_registries_for_tests()
    yield
    models.clear_registries_for_tests()


def test_training_rejects_class_and_encoding_complexity():
    cases = [
        ("x,target\n" + "".join(f"{i},c{i // 5}\n" for i in range(165)), "classification", "classes"),
        ("category,target\n" + "".join(f"cat{i},{i}\n" for i in range(65)), "regression", "categorical feature"),
        (",".join([*(f"c{j}" for j in range(9)), "target"]) + "\n" + "".join(",".join([*(f"v{j}_{i}" for j in range(9)), str(i)]) + "\n" for i in range(60)), "regression", "Encoded features"),
    ]
    for csv, task, message in cases:
        dataset = models.preview_dataset(csv.encode(), "input.csv", A)
        response = client.post("/api/v1/model-generator/train", headers=HEADERS, json={"dataset_id": dataset["dataset_id"], "target_column": "target", "task": task})
        assert response.status_code == 422
        assert message in response.json()["error"]["message"]


def test_training_releases_active_reservation_on_exception(monkeypatch):
    dataset = models.preview_dataset(b"x,target\n1,2\n2,3\n", "input.csv", A)
    def fail(*_):
        raise RuntimeError("internal failure")
    monkeypatch.setattr(models, "_train_model", fail)
    with pytest.raises(RuntimeError):
        models.train_model(dataset["dataset_id"], "target", "regression", A)
    assert models._training_limiter._active_total == 0
    assert not models._training_limiter._active_by_user


def test_cache_evicts_only_owners_entries_and_rejects_global_overflow(monkeypatch):
    monkeypatch.setattr(models, "MAX_DATASETS_IN_MEMORY", 3)
    data = b"x,target\n1,2\n2,3\n"
    a1 = models.preview_dataset(data, "a.csv", A)["dataset_id"]
    b1 = models.preview_dataset(data, "b.csv", B)["dataset_id"]
    models.preview_dataset(data, "a2.csv", A)
    models.preview_dataset(data, "a3.csv", A)
    with pytest.raises(models.ModelInputError):
        models.get_dataset_snapshot(a1, A)
    assert models.get_dataset_snapshot(b1, B)[1] == "b.csv"
    with pytest.raises(models.CacheCapacityError):
        models.preview_dataset(data, "new.csv", "third-user")
    assert models.get_dataset_snapshot(b1, B)[1] == "b.csv"


def test_model_cache_never_evicts_another_account(monkeypatch):
    monkeypatch.setattr(models, "MAX_MODELS_IN_MEMORY", 3)
    def store(key, owner):
        models._store_model(key, models.ModelEntry(Pipeline([]), ["x"], "y", "regression", "test", owner))
    store("a1", A)
    store("b1", B)
    store("a2", A)
    store("a3", A)
    with pytest.raises(models.ModelInputError):
        models.get_model("a1", A)
    assert models.get_model("b1", B).owner_id == B
    with pytest.raises(models.CacheCapacityError):
        store("c1", "third-user")
    with pytest.raises(models.ModelInputError):
        models.get_model("b1", A)


def test_idle_expiration_frees_capacity_without_evicting_active_accounts(monkeypatch):
    monkeypatch.setattr(models, "MAX_DATASETS_IN_MEMORY", 2)
    data = b"x,y\n1,2\n"
    a = models.preview_dataset(data, "a.csv", A)["dataset_id"]
    b = models.preview_dataset(data, "b.csv", B)["dataset_id"]
    models._datasets[a].last_access = time.monotonic() - models.CACHE_IDLE_TTL_SECONDS - 1
    models.preview_dataset(data, "c.csv", "third-user")
    with pytest.raises(models.ModelInputError):
        models.get_dataset_snapshot(a, A)
    assert models.get_dataset_snapshot(b, B)[1] == "b.csv"


def test_csv_rejects_excess_fields_and_long_lines_before_parsing():
    with pytest.raises(models.ModelInputError, match="more fields"):
        models.preview_dataset(b"a,b\n1,2,3\n", "input.csv", A)
    with pytest.raises(models.ModelInputError, match="line exceeds"):
        models.preview_dataset(b"a,b\n" + b"x" * (models.MAX_CSV_LINE_CHARS + 1) + b",1\n", "input.csv", A)


@pytest.mark.parametrize("operation", ["upload", "predict"])
def test_concurrent_expensive_operations_are_rejected_and_slots_released(monkeypatch, operation):
    started, finish = Event(), Event()
    def slow(*_):
        started.set()
        assert finish.wait(10)
        return {"ok": True}
    monkeypatch.setattr(models, "preview_dataset" if operation == "upload" else "predict_csv", slow)
    path = "/api/v1/model-generator/datasets/preview" if operation == "upload" else "/api/v1/model-generator/models/id/predict"
    def request():
        return client.post(path, headers=HEADERS, files={"file": ("input.csv", b"x,y\n1,2\n", "text/csv")})
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(request)
        try:
            assert started.wait(10)
            second = pool.submit(request).result(timeout=10)
            assert second.status_code == 429
            assert second.json()["error"]["code"] == "RESOURCE_BUSY"
        finally:
            finish.set()
        assert first.result(timeout=10).status_code == 200
    assert model_workers._active == 0


@pytest.mark.parametrize("failure,status,code", [
    (AuthApiError("invalid", 401, "bad_jwt"), 401, "INVALID_TOKEN"),
    (AuthApiError("upstream", 503, None), 503, "AUTH_PROVIDER_UNAVAILABLE"),
    (httpx.ConnectError("private network detail"), 503, "AUTH_PROVIDER_UNAVAILABLE"),
    (RuntimeError("private implementation detail"), 500, "AUTH_INTERNAL_ERROR"),
])
def test_provider_errors_are_distinguished_and_sanitized(monkeypatch, failure, status, code):
    def fail(_):
        raise failure
    monkeypatch.setattr(dependencies, "create_authenticated_client", lambda _: SimpleNamespace(auth=SimpleNamespace(get_user=fail)))
    response = client.post("/api/v1/model-generator/datasets/preview", headers=HEADERS, files={"file": ("x.csv", b"x,y\n1,2\n")})
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert "private" not in response.text


def test_unauthenticated_model_request_does_not_read_body():
    async def receive():
        raise AssertionError("Unauthenticated body must not be read")
    messages = []
    async def send(message):
        messages.append(message)
    middleware = RequestSecurityMiddleware(app, [], model_prefix="/api/v1/model-generator")
    asyncio.run(middleware({"type": "http", "method": "POST", "path": "/api/v1/model-generator/datasets/preview", "headers": [(b"host", b"localhost")], "client": ("127.0.0.1", 1)}, receive, send))
    assert messages[0]["status"] == 401
