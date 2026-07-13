export type TrainingAgentRequest = {
  task: "person_detect" | "water_leak" | "sleep" | "fall" | "ppe" | "custom";
  campaign_id?: string;
  objective: string;
  dataset_id?: string;
  mode: "plan" | "execute";
  dry_run: boolean;
  use_llm_planner: boolean;
  constraints: {
    max_epochs: number;
    max_batch: number;
    preferred_model?: string;
    device: string;
    seed: number;
  };
  holdout_dataset_id?: string;
  baseline_experiment_id?: string;
  experiment_budget?: {
    max_rounds: number;
    max_total_epochs: number;
    min_improvement: number;
    primary_metric: "map50" | "map50_95" | "precision" | "recall" | "f1" | "fitness";
  };
};

export type TrainingDecisionSpace = {
  version: string;
  planner: "constrained_generation";
  required_discovery_tools: string[];
  parameters: Record<string, {
    type: string;
    strategy: "candidate_selection" | "bounded_generation" | "user_controlled";
    values?: string[];
    minimum?: number;
    maximum?: number;
    multiple_of?: number;
    user_cap?: string;
  }>;
  safeguards: string[];
};

export type TrainingAgentRun = {
  run_id: string;
  status: "planned" | "submitted" | "completed" | "failed";
  request: TrainingAgentRequest;
  job_id?: string;
  experiment_id?: string;
  error?: string;
  plan?: {
    task: string;
    objective: string;
    model_name: string;
    planner: string;
    planner_rationale: string;
    planner_trace: {
      provider?: string;
      model?: string;
      attempts?: number;
      elapsed_ms?: number;
      candidate_datasets?: Array<Record<string, unknown>>;
      raw_response?: string;
      validated_proposal?: Record<string, unknown>;
      validation?: string;
      fallback?: string;
      error?: string;
    };
    dataset: { dataset_id: string; score: number; reasons: string[]; rejected_candidates: string[] };
    hyper_params: Record<string, unknown>;
    safeguards: string[];
  };
  analysis?: {
    job_id: string;
    status: string;
    headline: string;
    normalized_metrics: Record<string, number>;
    strengths: string[];
    risks: string[];
    next_actions: string[];
    ready_for_review: boolean;
  };
  tool_calls: Array<{
    tool: string;
    arguments: Record<string, unknown>;
    outcome: string;
    summary: string;
    result?: unknown;
  }>;
  created_at: string;
  updated_at: string;
};

export type TrainingExperiment = {
  experiment_id: string;
  run_id: string;
  campaign_id: string;
  job_id?: string;
  task: string;
  dataset_id?: string;
  round_index: number;
  baseline_experiment_id?: string;
  changed_fields: string[];
  hyper_params: Record<string, unknown>;
  status: string;
  metrics: Record<string, number>;
  metric_deltas: Record<string, number>;
  budget?: {
    primary_metric: string;
    min_improvement: number;
    max_rounds: number;
    max_total_epochs: number;
  };
  improved?: boolean;
  decision?: string;
  stop_reason?: string;
  evidence?: {
    baseline_metrics?: Record<string, number>;
    metric_source?: string;
    training_metrics?: Record<string, number>;
    holdout_metrics?: Record<string, number>;
    holdout_evaluation_status?: string;
    next_run_id?: string;
    campaign_stop_reason?: string;
    [key: string]: unknown;
  };
  created_at: string;
  updated_at: string;
};
