from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    app_name: str = "GDSAgent"
    app_env: str = "development"
    api_host: str = "127.0.0.1"
    api_port: int = 7000
    frontend_origin: str = "http://localhost:5173"
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3:8b"
    training_agent_llm_model: str = "qwen3:4b"
    embedding_model: str = "bge-m3"
    vector_store_path: str = "./data/vector_store"
    knowledge_base_path: str = "./data/knowledge_base"
    rag_top_k: int = 3
    company_leak_dataset_path: str = "D:/Projects/datasets/leak_packages"
    public_water_leak_yolo_root: str = "D:/Projects/datasets/gds_standing_water/raw_sources/water leakage.v4i.yolo26"
    public_water_leak_data_yaml: str = "D:/Projects/datasets/gds_standing_water/raw_sources/water leakage.v4i.yolo26/data.yaml"
    autolabel_tool_project_root: str = "D:/Projects/auto-label-project"
    autolabel_tool_config_path: str = "configs/autolabel.yaml"
    autolabel_tool_batch_script: str = "scripts/run_batch.ps1"
    autolabel_tool_default_raw_images: str = "D:/Projects/datasets/leak_packages"
    autolabel_tool_default_raw_videos: str = ""
    autolabel_tool_dry_run_models: bool = False
    autolabel_tool_powershell: str = "powershell"
    autolabel_tool_python_executable: str = "D:/python/Python311/python.exe"
    redis_url: str = "redis://127.0.0.1:6379/0"
    celery_broker_url: str = "redis://127.0.0.1:6379/0"
    celery_result_backend: str = "redis://127.0.0.1:6379/1"
    # Keep planning/orchestration away from the single-GPU execution lane.
    # A long YOLO job must not prevent the Agent from accepting a new run,
    # advancing a campaign, or persisting its next decision.
    agent_control_task_queue: str = "agent.control"
    trainer_task_queue: str = "trainer.gpu"
    evaluation_task_queue: str = "evaluation.gpu"
    trainer_require_gpu: bool = True
    trainer_queue_probe_timeout_seconds: float = 0.5
    trainer_task_visibility_timeout_seconds: int = Field(
        default=24 * 60 * 60,
        ge=60 * 60,
        le=7 * 24 * 60 * 60,
    )
    storage_backend: str = "json"
    database_url: str = "mysql+pymysql://root@127.0.0.1:3306/yolo_training_agent?charset=utf8mb4"
    # Database schemas are versioned by Alembic. Runtime create_all can race a
    # pending migration and leave physical tables ahead of alembic_version.
    database_auto_create_schema: bool = False
    api_auth_enabled: bool = False
    api_viewer_key: str = ""
    api_operator_key: str = ""
    api_admin_key: str = ""
    dashboard_cache_ttl_seconds: float = Field(default=10.0, ge=0.0, le=300.0)
    database_pool_size: int = Field(default=10, ge=1, le=100)
    database_max_overflow: int = Field(default=20, ge=0, le=200)
    database_pool_recycle_seconds: int = Field(default=1800, ge=60, le=86400)
    database_pool_timeout_seconds: int = Field(default=15, ge=1, le=120)
    # Agent evaluation: local keyless traces are always available by default;
    # Langfuse upload is optional and only activates when keys are supplied.
    local_trace_enabled: bool = True
    local_trace_dir: str = "data/agent_shared/local_traces"
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_environment: str = "development"

    @model_validator(mode="after")
    def validate_production_security(self) -> "Settings":
        if self.app_env.strip().lower() not in {"production", "prod"}:
            return self
        if not self.api_auth_enabled:
            raise ValueError("production requires API_AUTH_ENABLED=true")
        keys = [self.api_viewer_key, self.api_operator_key, self.api_admin_key]
        if any(len(key) < 24 for key in keys):
            raise ValueError("production API keys must each contain at least 24 characters")
        if len(set(keys)) != len(keys):
            raise ValueError("production API keys must be distinct for each role")
        return self

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
