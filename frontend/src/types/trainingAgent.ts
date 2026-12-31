export type TrainingAgentRequest = {
  task: "person_detect" | "water_leak" | "sleep" | "fall" | "ppe" | "custom";
  campaign_id?: string;
  thread_id?: string;
  objective: string;
  dataset_id?: string;
  mode: "plan" | "execute";
  approval_policy?: "manual" | "auto";
  use_llm_planner: boolean;
  constraints: {
    max_epochs: number;
    max_batch: number;
    preferred_model?: string;
    device: string;
    seed: number;
  };
  holdout_dataset_id?: string;
  development_dataset_id?: string;
  release_holdout_dataset_id?: string;
  evaluation_protocol?: "auto" | "legacy_locked_holdout" | "separated_v2";
  planner_strategy?: "agent" | "fixed" | "optuna_tpe";
  baseline_experiment_id?: string;
  /** Set on runs auto-launched by the campaign controller as a next round. */
  continued_from_run_id?: string | null;
  experiment_budget?: {
    max_rounds: number;
    max_total_epochs: number;
    max_gpu_hours: number;
    max_failed_rounds: number;
    no_improvement_patience: number;
    prune_regression_margin: number;
    min_improvement: number;
    primary_metric: "map50" | "map50_95" | "precision" | "recall" | "f1" | "fitness";
    search_strategy: "llm_guided" | "optuna_tpe" | "hybrid";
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

export type TrainingAgentApproval = {
  approval_id: string;
  stage: "execute";
  status: "pending" | "approved" | "rejected";
  requested_at: string;
  decided_at?: string | null;
  decided_by?: string | null;
  note?: string;
};

export type TrainingAgentThread = {
  thread_id: string;
  title: string;
  task: string;
  created_at: string;
  updated_at: string;
  last_run_id?: string | null;
  last_status?: string | null;
  run_ids?: string[];
  run_count: number;
  message_count: number;
  summary?: string;
  summarized_message_count?: number;
};

export type TrainingAgentMessage = {
  message_id: string;
  thread_id: string;
  role: "user" | "assistant";
  content: string;
  run_id?: string | null;
  created_at: string;
  metadata?: Record<string, unknown>;
};

export type TrainingAgentThreadDetail = {
  thread: TrainingAgentThread;
  messages: TrainingAgentMessage[];
  runs: TrainingAgentRun[];
};

export type TrainingAgentRun = {
  run_id: string;
  status: "planning" | "planned" | "awaiting_approval" | "executing" | "rejected" | "submitted" | "completed" | "failed";
  request: TrainingAgentRequest;
  phase?: "plan" | "execute";
  approval?: TrainingAgentApproval | null;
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
      protocol?: string;
      recovery_kind?: string;
      [key: string]: unknown;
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
  planning_task_id?: string;
  tool_calls: Array<{
    tool: string;
    arguments: Record<string, unknown>;
    outcome: string;
    summary: string;
    result?: unknown;
    origin?: "legacy" | "llm_native" | "llm_json_contract" | "llm_content_recovery" | "llm_json_recovery" | "protocol_recovery" | "runtime_controlled" | "policy" | "system";
    execution_source?: "legacy" | "live" | "harness_cassette" | "internal";
    decision_turn?: number;
    call_id?: string;
    latency_ms?: number;
  }>;
  runtime_version?: Record<string, string>;
  decision_context?: Record<string, unknown>;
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

export type BenchmarkStrategy = "agent" | "fixed" | "optuna_tpe";

export type TrainingBenchmark = {
  benchmark_id: string;
  status: "planned" | "running" | "completed" | "failed" | "budget_exhausted";
  request: {
    task: string;
    dataset_id: string;
    development_dataset_id: string;
    release_holdout_dataset_id: string;
    primary_metric: string;
    strategies: BenchmarkStrategy[];
    seeds: number[];
    epochs_per_trial: number;
    max_batch: number;
    max_gpu_hours: number;
    minimum_evidence_seeds?: number;
    confidence_level?: 0.95;
    require_paired_evidence_for_release?: boolean;
    max_release_generalization_gap?: number;
    minimum_release_recall?: number;
  };
  trials: Array<{
    trial_id: string;
    strategy: BenchmarkStrategy;
    seed: number;
    status: string;
    run_id?: string;
    experiment_id?: string;
    job_id?: string;
    hyper_params?: Record<string, unknown>;
    metric?: number;
    elapsed_ms: number;
    error?: string;
  }>;
  summary: {
    primary_metric?: string;
    by_strategy?: Partial<Record<BenchmarkStrategy, {
      trials: number;
      completed_trials?: number;
      pending_trials?: number;
      succeeded: number;
      failed: number;
      pruned: number;
      success_rate: number;
      mean?: number | null;
      std?: number | null;
      confidence_interval_95?: { sample_size: number; lower?: number | null; upper?: number | null; margin?: number | null };
      best?: number | null;
      gpu_hours: number;
      mean_gpu_hours_per_observed_trial?: number | null;
      metric_per_gpu_hour?: number | null;
      failure_reasons?: Record<string, number>;
    }>>;
    agent_lift_vs_fixed?: number | null;
    agent_lift_vs_optuna?: number | null;
    paired_comparisons?: Partial<Record<Exclude<BenchmarkStrategy, "agent">, {
      opponent: string;
      paired_seeds: number[];
      paired_count: number;
      mean_delta?: number | null;
      confidence_interval_95?: { sample_size: number; lower?: number | null; upper?: number | null; margin?: number | null };
      conclusion?: "agent_superior" | "agent_inferior" | "inconclusive";
      wins: number;
      ties: number;
      losses: number;
      cohens_dz?: number | null;
      hedges_gz?: number | null;
      sign_test_p_value?: number | null;
      sign_test_p_value_adjusted?: number | null;
      robust_sensitivity_conclusion?: "agent_superior" | "agent_inferior" | "inconclusive";
      mean_gpu_hour_delta?: number | null;
      efficiency_lift?: number | null;
    }>>;
    release_candidate_experiment_id?: string | null;
    release_holdout_used_for_tuning?: boolean;
    release_gate_eligible?: boolean;
    release_evaluation_status?: "not_started" | "pending" | "queued" | "running" | "succeeded" | "rejected" | "failed";
    release_evaluation_task_id?: string;
    release_evaluation_error?: string | null;
    release_evaluation?: {
      decision: "allow" | "reject";
      candidate_experiment_id: string;
      job_id: string;
      holdout_dataset_id: string;
      development_metric: number;
      release_metrics: Record<string, number>;
      generalization_gap: number;
      gates: Record<string, boolean>;
      thresholds: Record<string, number>;
    };
    statistical_evidence?: {
      status: "incomplete" | "agent_only" | "decision_ready" | "insufficient_paired_seeds";
      confidence_level: number;
      minimum_paired_seeds: number;
      paired_evidence_sufficient: boolean;
      all_trials_terminal: boolean;
      release_gate_eligible: boolean;
      limitations: string[];
      effect_size?: string;
      robust_sensitivity_test?: string;
      multiplicity_correction?: string;
    };
    [key: string]: unknown;
  };
  created_at: string;
  updated_at: string;
};
