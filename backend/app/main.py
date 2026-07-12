from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes.agent import router as agent_router
from backend.app.api.routes.active_sampler import router as active_sampler_router
from backend.app.api.routes.alarms import router as alarms_router
from backend.app.api.routes.autolabel import router as autolabel_router
from backend.app.api.routes.datasets import router as datasets_router
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.model_eval import router as model_eval_router
from backend.app.api.routes.reviews import router as reviews_router
from backend.app.api.routes.trainer import router as trainer_router
from backend.app.api.routes.training_agent import router as training_agent_router
from backend.app.api.routes.trace import router as trace_router
from backend.app.api.routes.uploads import router as uploads_router
from backend.app.core.config import PROJECT_ROOT, settings


# 本地开发时 Vite 端口经常会从 5173 自动让到 5174/5175，
# 用正则同时放行 localhost / 127.0.0.1 的任意端口，避免每次手动改环境变量。
LOCAL_ORIGIN_REGEX = r"^http://(localhost|127\.0\.0\.1)(:\d+)?$"


def create_app() -> FastAPI:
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
        allow_origin_regex=LOCAL_ORIGIN_REGEX,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router, prefix="/api")
    app.include_router(alarms_router, prefix="/api")
    app.include_router(agent_router, prefix="/api")
    app.include_router(autolabel_router, prefix="/api")
    app.include_router(active_sampler_router, prefix="/api")
    app.include_router(model_eval_router, prefix="/api")
    app.include_router(datasets_router, prefix="/api")
    app.include_router(trainer_router, prefix="/api")
    app.include_router(training_agent_router, prefix="/api")
    app.include_router(trace_router, prefix="/api")
    app.include_router(reviews_router, prefix="/api")
    app.include_router(uploads_router, prefix="/api")

    uploads_dir = PROJECT_ROOT / "data" / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/uploads", StaticFiles(directory=str(uploads_dir)), name="uploads")

    # 把 data/ 直接挂成静态资源，前端可以引用 /data/real_person_detection/... 显示真实告警图。
    data_dir = PROJECT_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/data", StaticFiles(directory=str(data_dir)), name="data")

    return app


app = create_app()
