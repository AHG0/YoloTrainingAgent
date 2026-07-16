import type {
  DatasetVersion,
  ExportResult,
  TrainerRuntime,
  TrainingHyperParams,
  TrainingJob,
} from "../types";
import { API_BASE_URL, request } from "./base";

export type SnapshotPayload = {
  task?: string;
  classes?: string[];
  val_ratio?: number;
  holdout_ratio?: number;
  notes?: string;
  parent_dataset_id?: string | null;
  sample_ids?: string[] | null;
  require_human_for_holdout?: boolean;
};

export type ExternalYoloPayload = {
  dataset_id?: string;
  task?: string;
  data_yaml_path?: string;
  source_uri?: string | null;
  classes?: string[];
  notes?: string;
};

export type SubmitJobPayload = {
  dataset_id: string;
  base_model?: string | null;
  epochs?: number | null;
  imgsz?: number | null;
  batch?: number | null;
  device?: string | null;
  task?: string;
  model_name?: string;
  hyper_params?: TrainingHyperParams | null;
  notes?: string;
};

export const datasetApi = {
  snapshot: (payload: SnapshotPayload) =>
    request<DatasetVersion>(`/api/datasets/snapshot`, { method: "POST", json: payload }),
  registerExternalYolo: (payload: ExternalYoloPayload = {}) =>
    request<DatasetVersion>(`/api/datasets/external-yolo`, { method: "POST", json: payload }),
  list: (task?: string) =>
    request<DatasetVersion[]>(`/api/datasets${task ? `?task=${task}` : ""}`),
  get: (datasetId: string) => request<DatasetVersion>(`/api/datasets/${datasetId}`),
  exportYolo: (datasetId: string, exportRoot?: string) =>
    request<ExportResult>(`/api/datasets/${datasetId}/export-yolo`, {
      method: "POST",
      json: { export_root: exportRoot ?? null },
    }),
};

export const trainerApi = {
  runtime: () => request<TrainerRuntime>(`/api/trainer/runtime`),
  listJobs: (limit = 20) => request<TrainingJob[]>(`/api/trainer/jobs?limit=${limit}`),
  getJob: (jobId: string) => request<TrainingJob>(`/api/trainer/jobs/${jobId}`),
  getLog: (jobId: string, maxLines = 200) =>
    request<{ job_id: string; lines: string[] }>(
      `/api/trainer/jobs/${jobId}/logs?max_lines=${maxLines}`,
    ),
  artifactUrl: (jobId: string, kind: "weights" | "metrics" | "log") =>
    `${API_BASE_URL}/api/trainer/jobs/${encodeURIComponent(jobId)}/artifacts/${kind}`,
  submitJob: (payload: SubmitJobPayload) =>
    request<TrainingJob>(`/api/trainer/jobs`, { method: "POST", json: payload }),
  resumeJob: (jobId: string) =>
    request<TrainingJob>(`/api/trainer/jobs/${jobId}/resume`, { method: "POST" }),
  promote: (jobId: string, stage: string = "staging") =>
    request<{ version_id: string }>(`/api/trainer/jobs/${jobId}/promote`, {
      method: "POST",
      json: { stage },
    }),
};
