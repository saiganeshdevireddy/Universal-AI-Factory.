from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core.config import get_settings
from app.core.errors import register_error_handlers
from app.core.security import RequestSecurityMiddleware, SecureFastAPI
from app.services.readiness import readiness_check

settings = get_settings()
app = SecureFastAPI(security_origins=settings.cors_origins, security_production=settings.app_env == "production", title=settings.app_name, version="0.1.0", description="Universal AI Factory API foundation")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=False, allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"], allow_headers=["Authorization", "Content-Type"])
app.add_middleware(RequestSecurityMiddleware, cors_origins=settings.cors_origins, model_prefix=f"{settings.api_v1_prefix}/model-generator", allowed_hosts=settings.allowed_hosts, production=settings.app_env == "production", project_prefix=f"{settings.api_v1_prefix}/projects", routes=app.router.routes)
register_error_handlers(app)
app.include_router(api_router, prefix=settings.api_v1_prefix)


@app.get("/health", tags=["health"])
def health() -> dict[str, str]:
    return {"status": "ok", "service": settings.app_name}


@app.get("/ready", tags=["health"], responses={503: {"description": "Dependency unavailable"}})
async def ready():
    from fastapi.responses import JSONResponse

    if not await readiness_check.check(settings):
        return JSONResponse({"status": "not_ready"}, status_code=503)
    return {"status": "ready"}
