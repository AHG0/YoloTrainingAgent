export type DatasetSplit = {
  train_sample_ids: string[];
  val_sample_ids: string[];
  holdout_sample_ids: string[];
};

export type DatasetVersion = {
  dataset_id: string;
  task: string;
  source_type: "autolabel_snapshot" | "external_yolo";
  purpose: "training" | "mixed" | "holdout";
  evaluation_role: "none" | "development" | "release";
  blind: boolean;
  source_uri: string | null;
  data_yaml_path: string | null;
  parent_dataset_id: string | null;
  sample_count: number;
  manifest_hash: string;
  classes: string[];
  split: DatasetSplit;
  is_holdout_locked: boolean;
  notes: string;
  created_at: string;
};

export type ExportResult = {
  dataset_id: string;
  export_root: string;
  train_count: number;
  val_count: number;
  classes: string[];
  missing_images: string[];
  skipped_no_box: string[];
  skipped_qc_failed: string[];
  warnings: string[];
};

export type TrainingHyperParams = {
  base_weights: string;
  epochs: number;
  imgsz: number;
  batch: number;
  lr0: number;
  patience: number;
  device: string;
  seed: number;
  extra: Record<string, unknown>;
};

export type TrainingJobStatus = "pending" | "running" | "succeeded" | "failed" | "cancelled";

export type TrainingJob = {
  job_id: string;
  dataset_id: string;
  task: string;
  model_name: string;
  hyper_params: TrainingHyperParams;
  initial_weights_path: string | null;
  parent_experiment_id: string | null;
  status: TrainingJobStatus;
  celery_task_id: string | null;
  execution_backend: "celery" | "local_thread" | null;
  started_at: string | null;
  finished_at: string | null;
  elapsed_ms: number;
  log_path: string | null;
  weights_path: string | null;
  artifact_uri: string | null;
  metrics_path: string | null;
  progress: Record<string, unknown>;
  effective_train_args?: Record<string, unknown>;
  log_tail?: string[];
  result_metrics: Record<string, number>;
  error: string | null;
  error_message: string | null;
  promoted_version_id: string | null;
  notes: string;
  created_at: string;
};

export type TrainerRuntime = {
  ultralytics_installed: boolean;
  gpu_required: boolean;
  cuda_available: boolean;
  cuda_device_count: number;
  recommended_device: string;
  cuda_device_name?: string;
  cuda_total_memory_gb?: number;
};
