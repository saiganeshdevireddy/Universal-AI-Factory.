from uuid import UUID

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import AuthenticatedContext, get_authenticated_context
from app.core.errors import AppError
from app.models.project import ProjectCreate, ProjectRecord, ProjectUpdate

router = APIRouter()


def _project_or_404(context: AuthenticatedContext, project_id: UUID) -> dict:
    result = (
        context.client.table("projects")
        .select("id,owner_id,name,description,project_type,created_at,updated_at")
        .eq("id", str(project_id))
        .eq("owner_id", str(context.user_id))
        .limit(1)
        .execute()
    )
    if not result.data:
        raise AppError(404, "PROJECT_NOT_FOUND", "Project not found.")
    return result.data[0]


@router.get("", response_model=list[ProjectRecord])
def list_projects(
    context: AuthenticatedContext = Depends(get_authenticated_context),
) -> list[dict]:
    try:
        result = (
            context.client.table("projects")
            .select("id,owner_id,name,description,project_type,created_at,updated_at")
            .eq("owner_id", str(context.user_id))
            .order("updated_at", desc=True)
            .execute()
        )
        return result.data or []
    except AppError:
        raise
    except Exception as exc:
        raise AppError(502, "PROJECT_QUERY_FAILED", "Projects could not be loaded.") from exc


@router.post("", response_model=ProjectRecord, status_code=status.HTTP_201_CREATED)
def create_project(
    payload: ProjectCreate,
    context: AuthenticatedContext = Depends(get_authenticated_context),
) -> dict:
    values = payload.model_dump()
    values["owner_id"] = str(context.user_id)
    try:
        result = (
            context.client.table("projects")
            .insert(values)
            .select("id,owner_id,name,description,project_type,created_at,updated_at")
            .single()
            .execute()
        )
        return result.data
    except Exception as exc:
        raise AppError(502, "PROJECT_CREATE_FAILED", "Project could not be created.") from exc


@router.get("/{project_id}", response_model=ProjectRecord)
def get_project(
    project_id: UUID,
    context: AuthenticatedContext = Depends(get_authenticated_context),
) -> dict:
    try:
        return _project_or_404(context, project_id)
    except AppError:
        raise
    except Exception as exc:
        raise AppError(502, "PROJECT_QUERY_FAILED", "Project could not be loaded.") from exc


@router.put("/{project_id}", response_model=ProjectRecord)
def update_project(
    project_id: UUID,
    payload: ProjectUpdate,
    context: AuthenticatedContext = Depends(get_authenticated_context),
) -> dict:
    try:
        _project_or_404(context, project_id)
        result = (
            context.client.table("projects")
            .update(payload.model_dump())
            .eq("id", str(project_id))
            .eq("owner_id", str(context.user_id))
            .select("id,owner_id,name,description,project_type,created_at,updated_at")
            .single()
            .execute()
        )
        return result.data
    except AppError:
        raise
    except Exception as exc:
        raise AppError(502, "PROJECT_UPDATE_FAILED", "Project could not be updated.") from exc


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(
    project_id: UUID,
    context: AuthenticatedContext = Depends(get_authenticated_context),
) -> Response:
    try:
        _project_or_404(context, project_id)
        (
            context.client.table("projects")
            .delete()
            .eq("id", str(project_id))
            .eq("owner_id", str(context.user_id))
            .execute()
        )
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except AppError:
        raise
    except Exception as exc:
        raise AppError(502, "PROJECT_DELETE_FAILED", "Project could not be deleted.") from exc
