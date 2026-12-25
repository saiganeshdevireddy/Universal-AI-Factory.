from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, EmailStr


class UserProfile(BaseModel):
    id: UUID
    email: EmailStr | None = None
    display_name: str | None = None
    avatar_url: str | None = None
    created_at: datetime
