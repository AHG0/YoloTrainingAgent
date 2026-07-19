import { request } from "./base";
import type { HarnessCase, HarnessExecution, HarnessVersion } from "../types/agentHarness";

export const agentHarnessApi = {
  version: () => request<HarnessVersion>("/api/agent-harness/version"),
  cases: (limit = 50) => request<HarnessCase[]>(`/api/agent-harness/cases?limit=${limit}`),
  executions: (limit = 50) => request<HarnessExecution[]>(`/api/agent-harness/executions?limit=${limit}`),
  capture: (runId: string, name?: string) => request<HarnessCase>("/api/agent-harness/cases/capture", {
    method: "POST",
    json: { run_id: runId, name: name?.trim() || null },
  }),
  replay: (caseId: string, candidateRunId?: string) => request<HarnessExecution>(
    `/api/agent-harness/cases/${encodeURIComponent(caseId)}/replay`,
    { method: "POST", json: { candidate_run_id: candidateRunId || null }, timeout: 180_000 },
  ),
  injectToolFailure: (caseId: string, tool: "list_dataset_versions" | "inspect_dataset_quality" | "inspect_training_runtime" | "list_training_history") => request<HarnessExecution>(
    `/api/agent-harness/cases/${encodeURIComponent(caseId)}/replay`,
    { method: "POST", json: { candidate_run_id: null, inject_tool_failure: tool }, timeout: 180_000 },
  ),
};
