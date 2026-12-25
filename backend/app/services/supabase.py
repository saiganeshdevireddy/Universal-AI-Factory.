from supabase import Client, create_client
from supabase.lib.client_options import ClientOptions

from app.core.config import get_settings


def get_supabase_client() -> Client | None:
    settings = get_settings()
    if not settings.supabase_configured:
        return None
    return create_client(settings.supabase_url, settings.supabase_anon_key)


def create_authenticated_client(access_token: str) -> Client:
    """Create an isolated anon client carrying only this request's user token."""
    settings = get_settings()
    if not settings.supabase_configured:
        raise RuntimeError("Supabase is not configured.")
    return create_client(
        settings.supabase_url,
        settings.supabase_anon_key,
        ClientOptions(headers={"Authorization": f"Bearer {access_token}"}),
    )


def upload_project_asset(client: Client, project_id: str, filename: str, content: bytes, content_type: str) -> str:
    """Upload through the caller's per-request authenticated client so Storage RLS applies."""
    path = f"{project_id}/{filename}"
    client.storage.from_(get_settings().supabase_storage_bucket).upload(
        path, content, {"content-type": content_type, "upsert": "false"}
    )
    return path
