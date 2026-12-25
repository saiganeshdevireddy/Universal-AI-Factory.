from fastapi import APIRouter

from app.core.config import get_settings

router = APIRouter()


@router.get("/status")
def api_status() -> dict[str, object]:
    settings = get_settings()
    return {"service": settings.app_name, "api_version": "v1", "integrations": {"supabase": "configured" if settings.supabase_configured else "not_configured", "ai_generation": "not_implemented"}}
