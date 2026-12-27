import asyncio
import base64
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError

from app.core import security
from app.core.config import Settings
from app.core.errors import register_error_handlers
from app.core.model_resources import ResourceSlots
from app.services.readiness import ReadinessCheck
from app.main import app


def production_settings(**overrides):
    values = dict(app_env="production", allowed_hosts=["api.example.com"],
                  cors_origins=["https://app.example.com"],
                  supabase_url="https://example.supabase.co", supabase_anon_key="public-test-key")
    return Settings(**(values | overrides))


@pytest.mark.parametrize("overrides", [
    {"allowed_hosts": ["*"]}, {"allowed_hosts": ["localhost"]},
    {"allowed_hosts": ["127.0.0.2"]}, {"allowed_hosts": ["api.example.com:8000"]},
    {"cors_origins": ["*"]}, {"cors_origins": ["http://app.example.com"]},
    {"cors_origins": ["https://localhost"]}, {"cors_origins": ["https://app.example.com/path"]},
    {"supabase_url": None}, {"supabase_url": "http://example.supabase.co"},
    {"supabase_anon_key": ""}, {"supabase_anon_key": "sb_secret_test"},
])
def test_unsafe_production_configuration_is_rejected(overrides):
    with pytest.raises(ValidationError):
        production_settings(**overrides)


def test_service_role_jwt_is_rejected():
    payload = base64.urlsafe_b64encode(json.dumps({"role": "service_role"}).encode()).decode().rstrip("=")
    with pytest.raises(ValidationError):
        production_settings(supabase_anon_key=f"header.{payload}.signature")


def make_app():
    api = security.SecureFastAPI(security_origins=["https://app.example.com"], security_production=True)
    register_error_handlers(api)
    api.add_middleware(security.RequestSecurityMiddleware, cors_origins=["https://app.example.com"],
                       allowed_hosts=["api.example.com"], production=True, model_prefix="/models")

    @api.api_route("/health", methods=["GET"])
    @api.api_route("/resource", methods=["GET", "POST", "PUT", "DELETE"])
    async def resource():
        return {"ok": True}

    return api


def test_production_host_https_and_headers():
    client = TestClient(make_app(), base_url="https://api.example.com")
    response = client.get("/resource")
    assert response.status_code == 200
    assert response.headers["strict-transport-security"] == "max-age=31536000"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert client.get("/resource", headers={"Host": "evil.example.com"}).status_code == 400
    assert client.get("/resource", headers={"Host": "api.example.com?other"}).status_code == 400
    insecure = TestClient(make_app(), base_url="http://api.example.com")
    assert insecure.get("/resource", headers={"X-Forwarded-Proto": "https"}).status_code == 400
    assert insecure.get("/health").status_code == 200
    denied = client.post("/resource", headers={"Origin": "https://evil.example.com"})
    assert denied.status_code == 403
    assert client.put("/resource", headers={"Origin": "https://evil.example.com"}).status_code == 403
    assert client.delete("/resource", headers={"Origin": "https://evil.example.com"}).status_code == 403
    allowed = client.post("/resource", headers={"Origin": "https://app.example.com"})
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "https://app.example.com"


def test_non_model_body_is_limited_without_length():
    async def run():
        events = [{"type": "http.request", "body": b"x" * (security.SMALL_BODY_BYTES + 1), "more_body": True}]
        sent = []
        async def receive():
            return events.pop()
        async def send(message):
            sent.append(message)
        async def downstream(*args):
            pytest.fail("Oversized request reached downstream")
        middleware = security.RequestSecurityMiddleware(downstream, [], model_prefix="/models")
        await middleware({"type": "http", "method": "POST", "path": "/projects",
                          "headers": [(b"host", b"localhost")], "client": ("127.0.0.1", 1)}, receive, send)
        assert sent[0]["status"] == 413
    asyncio.run(run())


def test_body_capacity_and_cancellation_release(monkeypatch):
    slots = ResourceSlots(1, 1)
    monkeypatch.setattr(security, "anonymous_requests", slots)
    async def run():
        started = asyncio.Event()
        async def receive():
            started.set()
            await asyncio.Event().wait()
        async def send(message):
            pass
        async def downstream(*args):
            pytest.fail("Incomplete body reached downstream")
        middleware = security.RequestSecurityMiddleware(downstream, [], model_prefix="/models")
        scope = {"type": "http", "method": "POST", "path": "/projects",
                 "headers": [(b"host", b"localhost")], "client": ("127.0.0.1", 1)}
        task = asyncio.create_task(middleware(scope, receive, send))
        await started.wait()
        sent = []
        async def capture(message):
            sent.append(message)
        await middleware(scope, receive, capture)
        assert sent[0]["status"] == 429
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert slots._active == 0
    asyncio.run(run())


def test_body_timeout_releases_slot(monkeypatch):
    slots = ResourceSlots(1, 1)
    monkeypatch.setattr(security, "anonymous_requests", slots)
    monkeypatch.setattr(security, "BODY_TIMEOUT_SECONDS", 0.01)
    async def run():
        sent = []
        async def receive():
            await asyncio.Event().wait()
        async def send(message):
            sent.append(message)
        async def downstream(*args):
            pytest.fail("Timed out body reached downstream")
        middleware = security.RequestSecurityMiddleware(downstream, [], model_prefix="/models")
        await middleware({"type": "http", "method": "POST", "path": "/projects",
                          "headers": [(b"host", b"localhost")]}, receive, send)
        assert sent[0]["status"] == 408
        assert slots._active == 0
    asyncio.run(run())


def test_readiness_is_cached_and_sanitized(monkeypatch):
    probe = ReadinessCheck()
    settings = production_settings()
    calls = []
    async def unavailable(_settings):
        calls.append(1)
        raise httpx.ConnectError("private provider detail")
    monkeypatch.setattr(probe, "_probe", unavailable)
    async def run():
        assert not await probe.check(settings)
        assert not await probe.check(settings)
        assert len(calls) == 1
        assert not await ReadinessCheck().check(Settings(supabase_url=None, supabase_anon_key=None))
        successful = ReadinessCheck()
        async def available(_settings):
            return True
        monkeypatch.setattr(successful, "_probe", available)
        assert await successful.check(settings)
    asyncio.run(run())


def test_readiness_failure_does_not_break_liveness(monkeypatch):
    from app.services.readiness import readiness_check
    async def unavailable(_settings):
        return False
    monkeypatch.setattr(readiness_check, "check", unavailable)
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    response = client.get("/ready")
    assert response.status_code == 503 and response.json() == {"status": "not_ready"}


def test_validation_does_not_echo_input():
    api = FastAPI()
    register_error_handlers(api)
    class Payload(BaseModel):
        count: int
    @api.post("/")
    def submit(payload: Payload):
        return payload
    response = TestClient(api).post("/", json={"count": "private-value"})
    assert response.status_code == 422
    assert "private-value" not in response.text
