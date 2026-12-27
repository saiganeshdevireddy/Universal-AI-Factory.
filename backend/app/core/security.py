from __future__ import annotations

import asyncio
import ipaddress
import re
import time

from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.routing import Match
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.config import _valid_host
from app.core.errors import AppError
from app.core.model_resources import ResourceSlots, model_requests

MAX_REQUEST_BODY_BYTES = 10 * 1024 * 1024 + 64 * 1024
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
SMALL_BODY_BYTES = 64 * 1024
BODY_TIMEOUT_SECONDS = 30
# Authenticated capacity is keyed by verified identity, independent of proxy IP.
body_requests = ResourceSlots(total=16, per_user=4)
# Public write routes, if added, cannot consume authenticated capacity.
anonymous_requests = ResourceSlots(total=4, per_user=2)
# Reject excess verification work before submitting it to the shared thread pool.
verification_requests = ResourceSlots(total=8, per_user=8)


def _normalized_host(host: str) -> str:
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        return host.lower()


def parse_host_authority(authority: str) -> str | None:
    """Return a canonical hostname only for a complete valid authority."""
    if not authority or any(ord(c) < 33 or ord(c) > 126 for c in authority):
        return None
    if authority.startswith("["):
        match = re.fullmatch(r"\[([0-9a-fA-F:.]+)\](?::([0-9]{1,5}))?", authority)
        if not match:
            return None
        try:
            host = str(ipaddress.IPv6Address(match[1]))
        except ValueError:
            return None
        port = match[2]
    else:
        match = re.fullmatch(r"([^:]+)(?::([0-9]{1,5}))?", authority)
        if not match:
            return None
        host, port = match.groups()
        host = host.removesuffix(".")
        if not _valid_host(host) or ":" in host:
            return None
        host = _normalized_host(host)
    if port is not None and int(port) > 65535:
        return None
    return host


async def _reject(send: Send, status: int, code: str, message: str) -> None:
    body = f'{{"error":{{"code":"{code}","message":"{message}"}}}}'.encode()
    await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


class SecurityHeadersMiddleware:
    """Wrap the entire FastAPI stack, including ServerErrorMiddleware."""
    def __init__(self, app: ASGIApp, origins: list[str], production: bool):
        self.app = app
        self.origins = frozenset(origin.encode("ascii") for origin in origins)
        self.production = production

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def secure_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                required = [(b"x-content-type-options", b"nosniff"),
                            (b"x-frame-options", b"DENY"),
                            (b"referrer-policy", b"no-referrer"),
                            (b"permissions-policy", b"camera=(), microphone=(), geolocation=()")]
                if self.production and scope.get("scheme") == "https":
                    required.append((b"strict-transport-security", b"max-age=31536000"))
                existing = {key.lower() for key, _ in headers}
                headers.extend((key, value) for key, value in required if key not in existing)
                origins = [value for key, value in scope.get("headers", []) if key.lower() == b"origin"]
                if len(origins) == 1 and origins[0] in self.origins and b"access-control-allow-origin" not in existing:
                    headers.extend([(b"access-control-allow-origin", origins[0]), (b"vary", b"Origin")])
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, secure_send)


class SecureFastAPI(FastAPI):
    def __init__(self, *, security_origins: list[str], security_production: bool, **kwargs):
        super().__init__(**kwargs)
        self.security_origins = security_origins
        self.security_production = security_production

    def build_middleware_stack(self) -> ASGIApp:
        return SecurityHeadersMiddleware(super().build_middleware_stack(), self.security_origins, self.security_production)


class RequestSecurityMiddleware:
    """Validate metadata, authenticate protected routes and bound body consumption."""
    def __init__(self, app: ASGIApp, cors_origins: list[str], model_prefix: str | None = None,
                 allowed_hosts: list[str] | None = None, production: bool = False,
                 project_prefix: str | None = None, routes=None):
        self.app = app
        self.cors_origins = frozenset(cors_origins)
        self.model_prefix = model_prefix
        self.project_prefix = project_prefix
        self.routes = routes
        self.allowed_hosts = frozenset(_normalized_host(host) for host in (allowed_hosts or LOCAL_HOSTS))
        self.production = production

    @staticmethod
    def _under(path: str, prefix: str | None) -> bool:
        return bool(prefix and (path == prefix or path.startswith(prefix + "/")))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        raw_headers = scope.get("headers", [])
        hosts = [value for key, value in raw_headers if key.lower() == b"host"]
        try:
            authority = hosts[0].decode("ascii") if len(hosts) == 1 else ""
        except UnicodeDecodeError:
            authority = ""
        hostname = parse_host_authority(authority)
        peer = scope.get("client")
        is_test_client = bool(not self.production and peer and peer[0] == "testclient" and authority == "testserver")
        if not is_test_client and (hostname is None or hostname not in self.allowed_hosts):
            await _reject(send, 400, "INVALID_HOST", "This Host header is not allowed.")
            return
        path = scope.get("path", "")
        root_path = scope.get("root_path", "").rstrip("/")
        if root_path and (path == root_path or path.startswith(root_path + "/")):
            path = path[len(root_path):]
        method = scope.get("method", "GET").upper()
        if self.production and scope.get("scheme") != "https" and path not in {"/health", "/ready"}:
            await _reject(send, 400, "HTTPS_REQUIRED", "HTTPS is required.")
            return

        origins = [value for key, value in raw_headers if key.lower() == b"origin"]
        try:
            origin = origins[0].decode("ascii") if len(origins) == 1 else None
        except UnicodeDecodeError:
            origin = ""
        if len(origins) > 1:
            await _reject(send, 400, "INVALID_ORIGIN", "Requests must include at most one Origin header.")
            return
        if origin is not None:
            from app.core.config import _origin
            if not _origin(origin):
                await _reject(send, 400, "INVALID_ORIGIN", "Origin must be a valid HTTP or HTTPS origin.")
                return
            if method in {"POST", "PUT", "PATCH", "DELETE"} and origin not in self.cors_origins:
                await _reject(send, 403, "ORIGIN_NOT_ALLOWED", "This request Origin is not allowed.")
                return

        lengths = [value for key, value in raw_headers if key.lower() == b"content-length"]
        transfers = [value for key, value in raw_headers if key.lower() == b"transfer-encoding"]
        if len(lengths) > 1 or len(transfers) > 1 or (lengths and transfers):
            await _reject(send, 400, "INVALID_CONTENT_LENGTH", "Ambiguous request length headers are not allowed.")
            return
        model_route = self._under(path, self.model_prefix)
        protected = model_route or self._under(path, self.project_prefix)
        limit = MAX_REQUEST_BODY_BYTES if model_route or not self.model_prefix else SMALL_BODY_BYTES
        if lengths:
            length = lengths[0]
            if not length or len(length) > 20 or any(byte < 48 or byte > 57 for byte in length):
                await _reject(send, 400, "INVALID_CONTENT_LENGTH", "Content-Length must be a valid non-negative integer.")
                return
            if int(length) > limit:
                await _reject(send, 413, "REQUEST_TOO_LARGE", "Request body exceeds the configured size limit.")
                return

        # Let the router produce its normal 404/405 without buffering unknown paths.
        # CORS preflights are handled by the inner CORS middleware.
        if method == "OPTIONS":
            await self._dispatch_bounded(scope, receive, send, limit, None)
            return
        if self.routes is not None and not any(route.matches(scope)[0] == Match.FULL for route in self.routes):
            await self.app(scope, receive, send)
            return

        user_id = None
        if protected:
            from app.api.dependencies import verify_access_token
            try:
                auth = [value for key, value in raw_headers if key.lower() == b"authorization"]
                parts = auth[0].decode("ascii").split() if len(auth) == 1 else []
                if len(parts) != 2 or parts[0].lower() != "bearer":
                    raise AppError(401, "AUTH_REQUIRED", "A valid Supabase bearer token is required.")
                verification_requests.acquire("provider")
                try:
                    context = await run_in_threadpool(verify_access_token, parts[1])
                finally:
                    verification_requests.release("provider")
                user_id = str(context.user_id)
                if model_route:
                    model_requests.acquire(user_id)
            except (UnicodeDecodeError, AppError) as exc:
                error = exc if isinstance(exc, AppError) else AppError(401, "AUTH_REQUIRED", "A valid Supabase bearer token is required.")
                await JSONResponse({"error": {"code": error.code, "message": error.message}}, status_code=error.status_code)(scope, receive, send)
                return
            scope.setdefault("state", {})["authenticated_context"] = context

        try:
            await self._dispatch_bounded(scope, receive, send, limit, user_id)
        finally:
            if model_route and user_id is not None:
                model_requests.release(user_id)

    async def _dispatch_bounded(self, scope: Scope, receive: Receive, send: Send, limit: int, user_id: str | None) -> None:
        if scope.get("method", "GET").upper() in {"GET", "HEAD", "OPTIONS"}:
            consumed = 0
            async def streaming_receive() -> Message:
                nonlocal consumed
                message = await receive()
                if message["type"] == "http.request":
                    consumed += len(message.get("body", b""))
                    if consumed > limit:
                        raise AppError(413, "REQUEST_TOO_LARGE", "Request body exceeds the configured size limit.")
                return message
            await self.app(scope, streaming_receive, send)
            return

        peer = scope.get("client")
        slots = body_requests if user_id is not None else anonymous_requests
        key = user_id if user_id is not None else (str(peer[0]) if peer else "unknown")
        try:
            slots.acquire(key)
        except AppError:
            await _reject(send, 429, "REQUEST_CAPACITY", "Request capacity is busy. Try again shortly.")
            return
        try:
            await self._buffer_and_dispatch(scope, receive, send, limit)
        finally:
            slots.release(key)

    async def _buffer_and_dispatch(self, scope: Scope, receive: Receive, send: Send, limit: int) -> None:
        body = bytearray()
        deadline = time.monotonic() + BODY_TIMEOUT_SECONDS
        while True:
            try:
                message = await asyncio.wait_for(receive(), timeout=max(0, deadline - time.monotonic()))
            except TimeoutError:
                await _reject(send, 408, "REQUEST_TIMEOUT", "Request body timed out.")
                return
            if time.monotonic() > deadline:
                await _reject(send, 408, "REQUEST_TIMEOUT", "Request body timed out.")
                return
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > limit:
                await _reject(send, 413, "REQUEST_TOO_LARGE", "Request body exceeds the configured size limit.")
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        delivered = False
        async def replay_receive() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)