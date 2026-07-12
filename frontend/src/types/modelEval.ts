export type TrainingConfig = {
  dataset_version: string;
  dataset_size: number;
  augmentation: string[];
  lr: number | null;
  epoch: number | null;
  notes: string | null;
};

export type ModelVersion = {
  version_id: string;
  model_name: string;
  task: string;
  stage: "dev" | "staging" | "production" | "archived";
  training_config: TrainingConfig;
  created_at: string;
  parent_version_id: string | null;
  description: string;
};

export type EvalMetric = {
  eval_id: string;
  version_id: string;
  dataset_id: string;
  map50: number | null;
  map50_95: number | null;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  image_level_fp_rate: number | null;
  rps: number | null;
  extra: Record<string, unknown>;
  evaluated_at: string;
};

export type ErrorCase = {
  case_id: string;
  version_id: string;
  report_id: string | null;
  sample_id: string | null;
  alarm_type: string;
  camera_area: string;
  error_type: "false_positive" | "false_negative" | "boundary";
  predicted_label: string | null;
  predicted_confidence: number | null;
  ground_truth_label: string | null;
  image_url: string | null;
  bbox: number[] | null;
  iou: number | null;
  cluster_id: string | null;
  cluster_label: string | null;
  tags: string[];
  created_at: string;
};

export type ErrorCluster = {
  cluster_id: string;
  label: string;
  size: number;
  representative_case_ids: string[];
  dominant_alarm_type: string | null;
  dominant_error_type: string | null;
  description: string;
};

export type VersionComparison = {
  base_version_id: string;
  candidate_version_id: string;
  metric_deltas: Record<string, number>;
  candidate_wins: boolean;
  rationale: string;
};

export type DeploymentSuggestion = {
  target_version_id: string;
  decision: "promote" | "hold" | "rollback";
  rationale: string;
  next_actions: string[];
};

export type NextDataSuggestion = {
  cluster_id: string;
  needed_samples: number;
  rationale: string;
  suggested_sources: string[];
};

export type ModelEvalReport = {
  report_id: string;
  base_version_id: string;
  candidate_version_id: string;
  holdout_dataset_id: string | null;
  summary: string;
  version_comparison: VersionComparison;
  error_clusters: ErrorCluster[];
  deployment_suggestion: DeploymentSuggestion;
  next_data_suggestions: NextDataSuggestion[];
  candidate_metric: EvalMetric | null;
  base_metric: EvalMetric | null;
  error_case_ids: string[];
  deployment_decision: "allow" | "reject" | "needs_review" | null;
  gate_reasons: string[];
  audit: Record<string, unknown>;
  created_at: string;
};
