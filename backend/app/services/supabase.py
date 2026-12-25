from functools import lru_cache

from supabase import Client, create_client

from app.core.config import get_settings


@lru_cache
def get_supabase_client() -> Client | None:
    settings = get_settings()
    if not settings.supabase_configured:
        return None
    return create_client(settings.supabase_url, settings.supabase_key)


def upload_project_asset(project_id: str, filename: str, content: bytes, content_type: str) -> str:
    """Upload an asset to the configured private bucket and return its object path."""
    client = get_supabase_client()
    if client is None:
        raise RuntimeError("Supabase is not configured; set SUPABASE_URL and SUPABASE_KEY.")
    path = f"{project_id}/{filename}"
    client.storage.from_(get_settings().supabase_storage_bucket).upload(
        path, content, {"content-type": content_type, "upsert": "false"}
    )
    return path
