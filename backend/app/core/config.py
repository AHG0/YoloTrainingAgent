from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    app_name: str = "GDSAgent"
    app_env: str = "development"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    frontend_origin: str = "http://localhost:5173"
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3:8b"
    embedding_model: str = "bge-m3"
    vector_store_path: str = "./data/vector_store"
    knowledge_base_path: str = "./data/knowledge_base"
    rag_top_k: int = 3
    company_leak_dataset_path: str = "D:/Projects/datasets/leak_packages"
    public_water_leak_yolo_root: str = "D:/Projects/datasets/water leakage.v4i.yolo26"
    public_water_leak_data_yaml: str = "D:/Projects/datasets/water leakage.v4i.yolo26/data.yaml"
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
    trainer_task_queue: str = "trainer"
    trainer_local_fallback: bool = True
    trainer_require_gpu: bool = True
    trainer_queue_probe_timeout_seconds: float = 0.5

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
