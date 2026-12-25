from fastapi import APIRouter

from app.core.config import get_settings
from app.services.supabase import get_supabase_client

router = APIRouter()


@router.get("/status")
def api_status() -> dict[str, object]:
    settings = get_settings()
    return {"service": settings.app_name, "api_version": "v1", "integrations": {"supabase": "configured" if get_supabase_client() else "not_configured", "ai_generation": "not_implemented"}}
