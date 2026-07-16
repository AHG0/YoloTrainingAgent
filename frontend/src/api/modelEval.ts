import type {
  ErrorCase,
  EvalMetric,
  ModelEvalReport,
  ModelVersion,
} from "../types";
import { request } from "./base";

export const modelEvalApi = {
  listVersions: (task?: string) =>
    request<ModelVersion[]>(`/api/model-eval/versions${task ? `?task=${task}` : ""}`),
  upsertVersion: (payload: ModelVersion) =>
    request<ModelVersion>(`/api/model-eval/versions`, { method: "POST", json: payload }),
  listMetrics: (versionId?: string) =>
    request<EvalMetric[]>(`/api/model-eval/metrics${versionId ? `?version_id=${versionId}` : ""}`),
  upsertMetric: (payload: EvalMetric) =>
    request<EvalMetric>(`/api/model-eval/metrics`, { method: "POST", json: payload }),
  listErrors: (versionId?: string, reportId?: string) => {
    const params = new URLSearchParams();
    if (versionId) params.set("version_id", versionId);
    if (reportId) params.set("report_id", reportId);
    const query = params.toString();
    return request<ErrorCase[]>(`/api/model-eval/errors${query ? `?${query}` : ""}`);
  },
  runEvaluation: (payload: {
    candidate_model_id: string;
    base_model_id: string;
    holdout_dataset_id: string;
    critical_classes?: string[] | null;
    report_id?: string | null;
  }) =>
    request<ModelEvalReport>(`/api/model-eval/runs`, {
      method: "POST",
      json: payload,
    }),
  getReport: (reportId: string) =>
    request<ModelEvalReport>(`/api/model-eval/reports/${reportId}`),
  listReports: (limit = 20) =>
    request<ModelEvalReport[]>(`/api/model-eval/reports?limit=${limit}`),
  applyReport: (reportId: string) =>
    request<ModelVersion>(`/api/model-eval/reports/${reportId}/apply`, { method: "POST" }),
  triggerReport: (payload: {
    base_version_id: string;
    candidate_version_id: string;
    report_id?: string;
  }) =>
    request<ModelEvalReport>(`/api/model-eval/reports`, {
      method: "POST",
      json: payload,
    }),
};
