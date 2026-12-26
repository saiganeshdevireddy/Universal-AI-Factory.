from __future__ import annotations

from urllib.parse import urlsplit

from starlette.types import ASGIApp, Message, Receive, Scope, Send
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from app.core.errors import AppError
from app.core.model_resources import model_requests

MAX_REQUEST_BODY_BYTES = 10 * 1024 * 1024 + 64 * 1024
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


async def _reject(send: Send, status: int, code: str, message: str) -> None:
    body = f'{{"error":{{"code":"{code}","message":"{message}"}}}}'.encode()
    await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


class RequestSecurityMiddleware:
    """Bounds HTTP bodies and restricts browser-facing request metadata."""

    def __init__(self, app: ASGIApp, cors_origins: list[str], model_prefix: str | None = None):
        self.app = app
        self.cors_origins = frozenset(cors_origins)
        self.model_prefix = model_prefix

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        raw_headers = scope.get("headers", [])
        host_values = [value for key, value in raw_headers if key.lower() == b"host"]
        if len(host_values) != 1:
            await _reject(send, 400, "INVALID_HOST", "Requests must include exactly one local Host header.")
            return
        try:
            raw_host = host_values[0].decode("ascii")
        except UnicodeDecodeError:
            await _reject(send, 400, "INVALID_HOST", "Host must be a valid local hostname.")
            return
        peer = scope.get("client")
        is_test_client = bool(peer and peer[0] == "testclient" and raw_host == "testserver")
        try:
            parsed_host = urlsplit(f"//{raw_host}") if raw_host and raw_host == raw_host.strip() else None
            hostname = parsed_host.hostname if parsed_host else None
            if parsed_host is not None:
                _ = parsed_host.port  # Validate that a supplied port is numeric and in range.
                if parsed_host.username is not None or parsed_host.password is not None or parsed_host.path:
                    hostname = None
        except ValueError:
            hostname = None
        if not is_test_client and (hostname is None or hostname.lower().rstrip(".") not in LOCAL_HOSTS):
            await _reject(send, 400, "INVALID_HOST", "Requests must use a local Host header.")
            return

        origin_values = [value for key, value in raw_headers if key.lower() == b"origin"]
        if len(origin_values) > 1:
            await _reject(send, 400, "INVALID_ORIGIN", "Requests must include at most one Origin header.")
            return
        supplied_origin = None
        if origin_values:
            try:
                supplied_origin = origin_values[0].decode("ascii")
                parsed_origin = urlsplit(supplied_origin)
                _ = parsed_origin.port
                valid_origin = (
                    supplied_origin == supplied_origin.strip()
                    and parsed_origin.scheme in {"http", "https"}
                    and bool(parsed_origin.hostname)
                    and parsed_origin.username is None
                    and parsed_origin.password is None
                    and not parsed_origin.path
                    and not parsed_origin.query
                    and not parsed_origin.fragment
                )
            except (UnicodeDecodeError, ValueError):
                valid_origin = False
            if not valid_origin:
                await _reject(send, 400, "INVALID_ORIGIN", "Origin must be a valid HTTP or HTTPS origin.")
                return
        if scope.get("method", "").upper() == "POST" and supplied_origin is not None:
            if supplied_origin not in self.cors_origins:
                await _reject(send, 403, "ORIGIN_NOT_ALLOWED", "This request Origin is not allowed.")
                return

        content_length_values = [value for key, value in raw_headers if key.lower() == b"content-length"]
        transfer_encoding_values = [value for key, value in raw_headers if key.lower() == b"transfer-encoding"]
        if len(content_length_values) > 1 or len(transfer_encoding_values) > 1:
            await _reject(send, 400, "INVALID_CONTENT_LENGTH", "Ambiguous request length headers are not allowed.")
            return
        if content_length_values and transfer_encoding_values:
            await _reject(send, 400, "INVALID_CONTENT_LENGTH", "Content-Length cannot be combined with Transfer-Encoding.")
            return
        if content_length_values:
            raw_length = content_length_values[0]
            if not raw_length or len(raw_length) > 20 or any(byte < ord("0") or byte > ord("9") for byte in raw_length):
                await _reject(send, 400, "INVALID_CONTENT_LENGTH", "Content-Length must be a valid non-negative integer.")
                return
            content_length = int(raw_length)
            if content_length > MAX_REQUEST_BODY_BYTES:
                await _reject(send, 413, "REQUEST_TOO_LARGE", "Request body exceeds the configured size limit.")
                return

        path = scope.get("path", "")
        protected = self.model_prefix and (path == self.model_prefix or path.startswith(self.model_prefix + "/"))
        if protected and scope.get("method", "").upper() != "OPTIONS":
            from app.api.dependencies import verify_access_token

            try:
                auth = [value for key, value in raw_headers if key.lower() == b"authorization"]
                parts = auth[0].decode("ascii").split() if len(auth) == 1 else []
                if len(parts) != 2 or parts[0].lower() != "bearer":
                    raise AppError(401, "AUTH_REQUIRED", "A valid Supabase bearer token is required.")
                context = await run_in_threadpool(verify_access_token, parts[1])
                user_id = str(context.user_id)
                model_requests.acquire(user_id)
            except (UnicodeDecodeError, AppError) as exc:
                error = exc if isinstance(exc, AppError) else AppError(401, "AUTH_REQUIRED", "A valid Supabase bearer token is required.")
                headers = {"Access-Control-Allow-Origin": supplied_origin, "Access-Control-Allow-Credentials": "true", "Vary": "Origin"} if supplied_origin in self.cors_origins else None
                await JSONResponse({"error": {"code": error.code, "message": error.message}}, status_code=error.status_code, headers=headers)(scope, receive, send)
                return
            scope.setdefault("state", {})["authenticated_context"] = context
            try:
                await self._dispatch_bounded(scope, receive, send)
            finally:
                model_requests.release(user_id)
            return
        await self._dispatch_bounded(scope, receive, send)

    async def _dispatch_bounded(self, scope: Scope, receive: Receive, send: Send) -> None:
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                await self.app(scope, receive, send)
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > MAX_REQUEST_BODY_BYTES:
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
