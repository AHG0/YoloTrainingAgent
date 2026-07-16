export type RequiredServiceState = "online" | "busy" | "degraded" | "offline" | "unknown";

export type RequiredServiceStatus = {
  key: string;
  name: string;
  state: RequiredServiceState;
  healthy: boolean;
  required: boolean;
  running: boolean;
  controllable: boolean;
  detail: string;
  latency_ms?: number | null;
};

export type ServiceControlAction = "start" | "stop";

export type ServiceControlResult = {
  service: "redis" | "celery" | "ollama";
  action: ServiceControlAction;
  message: string;
};

export type SystemStatus = {
  status: "ready" | "degraded";
  planning_ready: boolean;
  training_ready: boolean;
  autonomous_training_ready: boolean;
  healthy_count: number;
  total_count: number;
  checked_at: string;
  services: RequiredServiceStatus[];
};

export type SystemOverview = {
  agent_runs: TrainingAgentRun[];
  experiments: TrainingExperiment[];
  datasets: DatasetVersion[];
  jobs: TrainingJob[];
  runtime: TrainerRuntime | null;
  system_status: SystemStatus | null;
  summary: SystemOverviewSummary;
  /** Age of the cached aggregate facts; recent record lists are fetched per request. */
  summary_age_seconds: number;
  loaded_at: string;
};

type StatusCounts = Record<string, number>;

export type SystemOverviewSummary = {
  agent_runs: {
    total: number; by_status: StatusCounts; terminal: number; completed: number; success_rate: number;
    workflow_success_rate?: number; verified_training_completed?: number; verified_training_terminal?: number; verified_training_success_rate?: number;
  };
  tool_calls: {
    total: number; succeeded: number; failed: number; skipped: number; reliability_rate: number;
    by_tool?: Record<string, { total: number; succeeded: number; failed: number; skipped: number; reliability_rate: number }>;
  };
  agent_protocol?: {
    planner_attempts: number; validated_decisions: number; decision_success_rate: number;
    native_tool_decisions: number; native_tool_rate: number; contract_decisions: number;
    recovered_decisions: number; recovery_rate: number;
    structured_result_reviews: number; deterministic_result_reviews: number; degraded_review_rate: number;
  };
  jobs: {
    total: number; by_status: StatusCounts; terminal: number; succeeded: number; success_rate: number;
    training_terminal?: number; submission_failures?: number; training_failures?: number;
    active: number; resumable: number; weights_produced: number; average_success_duration_ms: number;
    by_task: Record<string, { total: number; by_status: StatusCounts }>;
  };
  experiments: {
    total: number; by_status: StatusCounts; terminal: number; comparable?: number; improved: number;
    retained?: number; cold_start_baselines?: number; improvement_rate: number; retention_rate?: number;
  };
  datasets: {
    total_versions: number; training_ready_versions: number; training_ready_samples: number;
    holdout_versions: number; locked_holdouts: number;
    by_task: Record<string, { versions: number; training_ready_versions: number; training_ready_samples: number }>;
  };
  record_integrity?: {
    runs_with_job_ref: number; missing_job_refs: number;
    runs_with_experiment_ref: number; missing_experiment_refs: number;
    experiments_with_job_ref: number; missing_experiment_job_refs: number;
  };
};
import type { DatasetVersion, TrainerRuntime, TrainingJob } from "./dataPipeline";
import type { TrainingAgentRun, TrainingExperiment } from "./trainingAgent";
