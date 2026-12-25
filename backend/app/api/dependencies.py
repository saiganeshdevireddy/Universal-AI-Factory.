from dataclasses import dataclass
from typing import Any
from uuid import UUID

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import get_settings
from app.core.errors import AppError
from app.services.supabase import create_authenticated_client

bearer_scheme = HTTPBearer(auto_error=False)


@dataclass
class AuthenticatedContext:
    user_id: UUID
    email: str | None
    client: Any


def get_authenticated_context(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> AuthenticatedContext:
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise AppError(401, "AUTH_REQUIRED", "A valid Supabase bearer token is required.")
    if not get_settings().supabase_configured:
        raise AppError(503, "SUPABASE_NOT_CONFIGURED", "Supabase authentication is not configured on this API.")
    try:
        client = create_authenticated_client(credentials.credentials)
        response = client.auth.get_user(credentials.credentials)
        user = response.user
        if user is None:
            raise ValueError("Supabase returned no user for this token.")
        user_id = UUID(str(user.id))
        email = getattr(user, "email", None)
    except Exception as exc:
        raise AppError(401, "INVALID_TOKEN", "The Supabase access token is invalid or expired.") from exc
    return AuthenticatedContext(user_id=user_id, email=email, client=client)
