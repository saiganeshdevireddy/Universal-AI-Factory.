from fastapi import APIRouter

from app.api.routes import model_generator, projects, status

api_router = APIRouter()
api_router.include_router(status.router, tags=["status"])
api_router.include_router(projects.router, prefix="/projects", tags=["projects"])
api_router.include_router(model_generator.router, prefix="/model-generator", tags=["model-generator"])
