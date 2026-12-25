from fastapi import APIRouter

from app.core.errors import AppError
from app.models.project import ProjectCreate

router = APIRouter()


@router.get("")
def list_projects() -> dict[str, object]:
    raise AppError(501, "PROJECT_PERSISTENCE_NOT_IMPLEMENTED", "Project persistence requires Supabase authentication and database integration, which are not implemented yet.")


@router.post("", status_code=501)
def create_project(_: ProjectCreate) -> None:
    raise AppError(501, "PROJECT_PERSISTENCE_NOT_IMPLEMENTED", "Project creation is not implemented yet. No project was created.")
