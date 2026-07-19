"""共享存储入口。

辅助业务对象继续使用 file-backed JSON；训练 Agent 的四类核心事实记录
可通过一个配置开关切换为 SQLAlchemy/MySQL，服务层不感知具体后端。
"""
# One controlled switch point keeps services unaware of persistence mechanics.
# JSON remains the safe default; SQL repositories must pass the complete live
# contract before replacing these four source-of-truth globals.
from backend.app.core.config import settings

from .active_sampler_store import ActiveSamplerRunStore, active_sampler_run_store  # noqa: F401
from .agent_harness_store import harness_case_store, harness_execution_store  # noqa: F401
from .autolabel_store import AutoLabelSampleStore, autolabel_sample_store  # noqa: F401
from .autonomy_store import benchmark_store, campaign_state_store, leakage_report_store  # noqa: F401
from .batch_run_store import BatchRunStore, batch_run_store  # noqa: F401
from .dataset_version_store import DatasetVersionStore, dataset_version_store  # noqa: F401
from .error_case_store import ErrorCaseStore, error_case_store  # noqa: F401
from .experiment_store import ExperimentStore, experiment_store  # noqa: F401
from .factory import contract_check, create_database_core_stores
from .model_eval_report_store import ModelEvalReportStore, model_eval_report_store  # noqa: F401
from .model_version_store import (  # noqa: F401
    EvalMetricStore,
    ModelVersionStore,
    eval_metric_store,
    model_version_store,
)
from .review_store import ReviewStore, review_store  # noqa: F401
from .trace_store import (  # noqa: F401
    AgentRunStore,
    ArtifactStore,
    ToolInvocationStore,
    agent_run_store,
    artifact_store,
    tool_invocation_store,
)
from .training_agent_store import TrainingAgentRunStore, training_agent_run_store  # noqa: F401
from .training_job_store import TrainingJobStore, training_job_store  # noqa: F401

_auto_create_schema = settings.database_auto_create_schema
_database_core_stores = create_database_core_stores(
    settings.storage_backend,
    settings.database_url,
    auto_create_schema=_auto_create_schema,
    engine_kwargs=(
        {
            "pool_size": settings.database_pool_size,
            "max_overflow": settings.database_max_overflow,
            "pool_recycle": settings.database_pool_recycle_seconds,
            "pool_timeout": settings.database_pool_timeout_seconds,
        }
        if settings.storage_backend.strip().lower() == "mysql"
        else None
    ),
)
core_repositories = _database_core_stores
if _database_core_stores is not None:
    contract_check(_database_core_stores)
    dataset_version_store = _database_core_stores.dataset_versions
    training_agent_run_store = _database_core_stores.training_agent_runs
    training_job_store = _database_core_stores.training_jobs
    experiment_store = _database_core_stores.experiments
    benchmark_store = _database_core_stores.benchmarks
    campaign_state_store = _database_core_stores.campaign_states
    leakage_report_store = _database_core_stores.leakage_reports
    harness_case_store = _database_core_stores.harness_cases
    harness_execution_store = _database_core_stores.harness_executions
    audit_event_store = _database_core_stores.audit_events
else:
    audit_event_store = None
