import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from app.api import dependencies
from app.core import security
from app.core.config import Settings
from app.main import app, settings
from app.services import readiness


def production_settings(url):
    return Settings(app_env="production", allowed_hosts=["api.example.com"],
                    cors_origins=["https://app.example.com"], supabase_url=url,
                    supabase_anon_key="public-test-key")


@pytest.mark.parametrize("url", ["https://example.com", "https://example.supabase.co/"])
def test_valid_supabase_base_urls(url):
    assert production_settings(url).supabase_configured


@pytest.mark.parametrize("url", [
    "https://example.com#", "https://example.com?", "https://example.com?x=1",
    "https://example.com#fragment", "https://user:pass@example.com",
    "https://example.com/path", "https://example.com//", "http://example.com",
    "https://example.com:", "https://example.com:65536",
])
def test_invalid_supabase_base_urls_are_rejected(url):
    with pytest.raises(ValueError):
        production_settings(url)


@pytest.mark.parametrize("host", [
    "api.example.com..", "api.example.com:", "api.example.com#",
    "api.example.com?", "api.example.com:65536", "api.example.com:abc",
    "user@api.example.com", "api.example.com/path", "api.example.com\\t",
    "[::1]extra", "::1",
])
def test_malformed_host_authorities_are_rejected(host):
    assert security.parse_host_authority(host) is None


@pytest.mark.parametrize("host,expected", [
    ("api.example.com", "api.example.com"), ("API.EXAMPLE.COM:443", "api.example.com"),
    ("api.example.com.", "api.example.com"), ("127.0.0.1:8000", "127.0.0.1"),
    ("[::1]:8000", "::1"), ("[2001:db8::1]", "2001:db8::1"),
])
def test_valid_host_authorities(host, expected):
    assert security.parse_host_authority(host) == expected


def scope_for(path, token=None):
    headers = [(b"host", b"localhost")]
    if token:
        headers.append((b"authorization", f"Bearer {token}".encode()))
    return {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
            "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(),
            "root_path": "", "query_string": b"", "headers": headers,
            "client": ("192.0.2.1", 1234), "server": ("localhost", 80)}


def test_unknown_routes_do_not_read_or_consume_capacity():
    async def run():
        async def unreadable():
            pytest.fail("Unknown route attempted to read the request body")
        async def request(i):
            messages = []
            async def send(message):
                messages.append(message)
            await app(scope_for(f"/missing/{i}"), unreadable, send)
            assert messages[0]["status"] == 404
        await asyncio.gather(*(request(i) for i in range(16)))
        assert security.body_requests._active == 0
        assert security.anonymous_requests._active == 0
    asyncio.run(run())


def test_shared_proxy_cannot_exhaust_other_users_capacity(monkeypatch):
    api = FastAPI()
    @api.post("/projects")
    async def project():
        return {"ok": True}
    api.add_middleware(security.RequestSecurityMiddleware, cors_origins=[],
                       project_prefix="/projects", model_prefix="/models", routes=api.router.routes)
    slots = security.ResourceSlots(8, 1)
    monkeypatch.setattr(security, "body_requests", slots)
    monkeypatch.setattr(dependencies, "verify_access_token",
                        lambda token: SimpleNamespace(user_id=token))
    async def run():
        release = asyncio.Event()
        started = asyncio.Queue()
        async def slow_receive():
            await started.put(True)
            await release.wait()
            return {"type": "http.request", "body": b"", "more_body": False}
        async def fast_receive():
            return {"type": "http.request", "body": b"", "more_body": False}
        async def call(token, receive):
            messages = []
            async def send(message):
                messages.append(message)
            await api(scope_for("/projects", token), receive, send)
            return messages[0]["status"]
        tasks = [asyncio.create_task(call(f"user-{i}", slow_receive)) for i in range(4)]
        try:
            for _ in tasks:
                await started.get()
            # All requests have the same proxy address, but different verified users.
            assert await call("other-user", fast_receive) == 200
            assert await call("user-0", fast_receive) == 429
            assert await call(None, fast_receive) == 401
        finally:
            release.set()
            assert await asyncio.gather(*tasks) == [200] * 4
        assert slots._active == 0
    asyncio.run(run())


def test_total_body_deadline_is_not_reset_per_chunk(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(security, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    async def run():
        chunks = []
        sent = []
        async def receive():
            chunks.append(True)
            clock[0] += 11
            return {"type": "http.request", "body": b"x", "more_body": len(chunks) < 3}
        async def send(message):
            sent.append(message)
        async def downstream(*args):
            pytest.fail("Timed-out body reached downstream")
        middleware = security.RequestSecurityMiddleware(downstream, [], model_prefix="/models")
        await middleware(scope_for("/public"), receive, send)
        assert sent[0]["status"] == 408
        assert len(chunks) == 3
    asyncio.run(run())


def test_readiness_refresh_does_not_serve_expired_success(monkeypatch):
    probe = readiness.ReadinessCheck()
    clock = [100.0]
    monkeypatch.setattr(readiness, "monotonic", lambda: clock[0])
    calls = []
    async def run():
        started, finish = asyncio.Event(), asyncio.Event()
        async def stalled(_settings):
            calls.append(True)
            started.set()
            await finish.wait()
            return False
        monkeypatch.setattr(probe, "_probe", stalled)
        probe._result = (True, 100.0)
        cfg = production_settings("https://example.com")
        assert await probe.check(cfg)
        clock[0] += readiness.FRESHNESS_SECONDS + 1
        task = asyncio.create_task(probe.check(cfg))
        await started.wait()
        try:
            assert not await probe.check(cfg)
            clock[0] += 1000
            assert not await probe.check(cfg)
            assert len(calls) == 1
        finally:
            finish.set()
            assert not await task
    asyncio.run(run())


def test_stalled_readiness_probe_times_out_and_releases_lock(monkeypatch):
    probe = readiness.ReadinessCheck()
    monkeypatch.setattr(readiness, "PROBE_DEADLINE_SECONDS", 0.02)
    async def run():
        cancelled = asyncio.Event()
        async def stalled(_settings):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        monkeypatch.setattr(probe, "_probe", stalled)
        cfg = production_settings("https://example.com")
        assert not await probe.check(cfg)
        assert cancelled.is_set()
        assert not probe._lock.locked()
    asyncio.run(run())


def test_readiness_streams_headers_only(monkeypatch):
    class UnreadableStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            pytest.fail("Readiness must not consume the response body")
            yield b""
    async def handler(request):
        assert request.url.path == "/auth/v1/health"
        return httpx.Response(200, stream=UnreadableStream())
    client_type = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client_type(transport=httpx.MockTransport(handler), **kwargs))
    assert asyncio.run(readiness.ReadinessCheck().check(production_settings("https://example.com")))


def test_unhandled_500_has_security_headers():
    api = security.SecureFastAPI(security_origins=["https://app.example.com"], security_production=True)
    @api.get("/failure")
    async def fail():
        raise RuntimeError("private detail")
    client = TestClient(api, base_url="https://api.example.com", raise_server_exceptions=False)
    response = client.get("/failure", headers={"Origin": "https://app.example.com"})
    assert response.status_code == 500
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["strict-transport-security"] == "max-age=31536000"
    assert response.headers["access-control-allow-origin"] == "https://app.example.com"
    assert "private detail" not in response.text


def test_actual_cors_preflight():
    client = TestClient(app)
    origin = settings.cors_origins[0]
    headers = {"Origin": origin, "Access-Control-Request-Method": "POST",
               "Access-Control-Request-Headers": "authorization,content-type"}
    allowed = client.options("/api/v1/projects", headers=headers)
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == origin
    assert "access-control-allow-credentials" not in allowed.headers
    denied = client.options("/api/v1/projects", headers=headers | {"Origin": "https://untrusted.example"})
    assert denied.status_code == 400
    assert "access-control-allow-origin" not in denied.headers
    bad_header = client.options("/api/v1/projects", headers=headers | {"Access-Control-Request-Headers": "x-unapproved"})
    assert bad_header.status_code == 400


def test_forwarded_scheme_requires_trusted_proxy():
    api = security.SecureFastAPI(security_origins=[], security_production=True)
    @api.get("/resource")
    async def resource():
        return {"ok": True}
    api.add_middleware(security.RequestSecurityMiddleware, cors_origins=[], allowed_hosts=["api.example.com"],
                       production=True, routes=api.router.routes)
    wrapped = ProxyHeadersMiddleware(api, trusted_hosts=["127.0.0.1"])
    headers = {"X-Forwarded-Proto": "https", "X-Forwarded-For": "198.51.100.1"}
    trusted = TestClient(wrapped, base_url="http://api.example.com", client=("127.0.0.1", 1))
    untrusted = TestClient(wrapped, base_url="http://api.example.com", client=("192.0.2.1", 1))
    assert trusted.get("/resource", headers=headers).status_code == 200
    assert untrusted.get("/resource", headers=headers).status_code == 400

def test_mounted_root_path_keeps_auth_before_body():
    async def run():
        scope = scope_for("/prefix/api/v1/projects")
        scope["root_path"] = "/prefix"
        async def unreadable():
            pytest.fail("Protected request read body before authentication")
        messages = []
        async def send(message):
            messages.append(message)
        await app(scope, unreadable, send)
        assert messages[0]["status"] == 401
    asyncio.run(run())


def test_verification_capacity_rejects_before_threadpool_and_body(monkeypatch):
    slots = security.ResourceSlots(1, 1)
    monkeypatch.setattr(security, "verification_requests", slots)
    def unexpected(_token):
        pytest.fail("Verification should not enter the thread pool when full")
    monkeypatch.setattr(dependencies, "verify_access_token", unexpected)
    async def run():
        async def unreadable():
            pytest.fail("Rejected request read its body")
        messages = []
        async def send(message):
            messages.append(message)
        slots.acquire("provider")
        try:
            await app(scope_for("/api/v1/projects", "token"), unreadable, send)
            assert messages[0]["status"] == 429
        finally:
            slots.release("provider")
    asyncio.run(run())
