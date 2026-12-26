from dataclasses import dataclass
from typing import Any
from uuid import UUID

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from httpx import RequestError
from supabase_auth.errors import AuthApiError, AuthInvalidJwtError, AuthRetryableError, AuthUnknownError, UserDoesntExist

from app.core.config import get_settings
from app.core.errors import AppError
from app.core.model_resources import auth_verifications
from app.services.supabase import create_authenticated_client

bearer_scheme = HTTPBearer(auto_error=False)


@dataclass
class AuthenticatedContext:
    user_id: UUID
    email: str | None
    client: Any


def get_authenticated_context(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> AuthenticatedContext:
    cached = getattr(request.state, "authenticated_context", None)
    if cached is not None:
        return cached
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise AppError(401, "AUTH_REQUIRED", "A valid Supabase bearer token is required.")
    return verify_access_token(credentials.credentials)


def verify_access_token(token: str) -> AuthenticatedContext:
    if not get_settings().supabase_configured:
        raise AppError(503, "SUPABASE_NOT_CONFIGURED", "Supabase authentication is not configured on this API.")
    try:
        with auth_verifications.slot("provider"):
            client = create_authenticated_client(token)
            response = client.auth.get_user(token)
        user = response.user
        if user is None:
            raise AppError(401, "INVALID_TOKEN", "The Supabase access token is invalid or expired.")
        user_id = UUID(str(user.id))
        email = getattr(user, "email", None)
    except AppError:
        raise
    except (UserDoesntExist, AuthInvalidJwtError) as exc:
        raise AppError(401, "INVALID_TOKEN", "The Supabase access token is invalid or expired.") from exc
    except AuthApiError as exc:
        if exc.status in (400, 401, 403, 404) and exc.code in {"bad_jwt", "invalid_jwt", "user_not_found", "session_not_found", "no_authorization", "invalid_credentials"}:
            raise AppError(401, "INVALID_TOKEN", "The Supabase access token is invalid or expired.") from exc
        raise AppError(503, "AUTH_PROVIDER_UNAVAILABLE", "Authentication is temporarily unavailable. Try again later.") from exc
    except (RequestError, AuthRetryableError, AuthUnknownError, TimeoutError) as exc:
        raise AppError(503, "AUTH_PROVIDER_UNAVAILABLE", "Authentication is temporarily unavailable. Try again later.") from exc
    except Exception as exc:
        raise AppError(500, "AUTH_INTERNAL_ERROR", "Authentication could not be completed.") from exc
    return AuthenticatedContext(user_id=user_id, email=email, client=client)
