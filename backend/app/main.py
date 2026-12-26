from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core.config import get_settings
from app.core.errors import register_error_handlers
from app.core.security import RequestSecurityMiddleware

settings = get_settings()
app = FastAPI(title=settings.app_name, version="0.1.0", description="Universal AI Factory API foundation")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.add_middleware(RequestSecurityMiddleware, cors_origins=settings.cors_origins, model_prefix=f"{settings.api_v1_prefix}/model-generator")
register_error_handlers(app)
app.include_router(api_router, prefix=settings.api_v1_prefix)


@app.get("/health", tags=["health"])
def health() -> dict[str, str]:
    return {"status": "ok", "service": settings.app_name}
