from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes.active_sampler import router as active_sampler_router
from backend.app.api.routes.agent import router as agent_router
from backend.app.api.routes.agent_harness import router as agent_harness_router
from backend.app.api.routes.alarms import router as alarms_router
from backend.app.api.routes.autolabel import router as autolabel_router
from backend.app.api.routes.datasets import router as datasets_router
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.model_eval import router as model_eval_router
from backend.app.api.routes.reviews import router as reviews_router
from backend.app.api.routes.trace import router as trace_router
from backend.app.api.routes.trainer import router as trainer_router
from backend.app.api.routes.training_agent import router as training_agent_router
from backend.app.api.routes.uploads import router as uploads_router
from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.observability import (
    ObservabilityMiddleware,
    configure_observability_logging,
    metrics_response,
)
from backend.app.security import ApiKeyAuthMiddleware

# 本地开发时 Vite 端口经常会从 5173 自动让到 5174/5175，
# 用正则同时放行 localhost / 127.0.0.1 的任意端口，避免每次手动改环境变量。
LOCAL_ORIGIN_REGEX = r"^http://(localhost|127\.0\.0\.1)(:\d+)?$"


def create_app() -> FastAPI:
    configure_observability_logging()
    app = FastAPI(title=settings.app_name)

    explicit_origins = list(
        {
            settings.frontend_origin,
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        }
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=explicit_origins,
        allow_origin_regex=(
            LOCAL_ORIGIN_REGEX
            if settings.app_env.strip().lower() in {"development", "dev", "test"}
            else None
        ),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.add_middleware(ApiKeyAuthMiddleware)
    # Starlette prepends newly added middleware. Register observability last so
    # it wraps auth, CORS and the router and records denied/error responses too.
    app.add_middleware(ObservabilityMiddleware)

    app.include_router(health_router, prefix="/api")
    app.include_router(alarms_router, prefix="/api")
    app.include_router(agent_router, prefix="/api")
    app.include_router(autolabel_router, prefix="/api")
    app.include_router(active_sampler_router, prefix="/api")
    app.include_router(model_eval_router, prefix="/api")
    app.include_router(datasets_router, prefix="/api")
    app.include_router(trainer_router, prefix="/api")
    app.include_router(training_agent_router, prefix="/api")
    app.include_router(agent_harness_router, prefix="/api")
    app.include_router(trace_router, prefix="/api")
    app.include_router(reviews_router, prefix="/api")
    app.include_router(uploads_router, prefix="/api")
    app.add_api_route("/metrics", metrics_response, methods=["GET"], include_in_schema=False)

    uploads_dir = PROJECT_ROOT / "data" / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/uploads", StaticFiles(directory=str(uploads_dir)), name="uploads")

    # Publish only the image corpus used by the UI. Mounting the entire data
    # root exposed agent traces, service-manager PID/log files, experiment
    # records, and training metadata through unauthenticated static URLs.
    detection_assets = PROJECT_ROOT / "data" / "real_person_detection"
    detection_assets.mkdir(parents=True, exist_ok=True)
    app.mount(
        "/data/real_person_detection",
        StaticFiles(directory=str(detection_assets)),
        name="real-person-detection-assets",
    )

    return app


app = create_app()
