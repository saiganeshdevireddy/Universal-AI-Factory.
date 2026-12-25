from fastapi import APIRouter

from app.api.routes import projects, status

api_router = APIRouter()
api_router.include_router(status.router, tags=["status"])
api_router.include_router(projects.router, prefix="/projects", tags=["projects"])
