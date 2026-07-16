import { API_BASE_URL, ApiError, apiKeyHeader, request } from "./base";
import type {
  BenchmarkStrategy,
  TrainingAgentRequest,
  TrainingAgentRun,
  TrainingBenchmark,
  TrainingDecisionSpace,
  TrainingExperiment,
} from "../types/trainingAgent";

type StreamCallbacks = {
  onStage: (payload: { key: string; label: string }) => void;
  onToken: (text: string) => void;
  onTool?: (payload: { name: string; arguments?: Record<string, unknown>; outcome: string; result?: unknown; error?: string }) => void;
  onConnected?: (payload: { run_id: string; cursor?: number; status?: string }) => void;
  onDecision?: (payload: { plan: NonNullable<TrainingAgentRun["plan"]> }) => void;
  onReasoning?: (payload: { node: string; summary: string; sources?: string[]; observations?: string[] }) => void;
};

export const trainingAgentApi = {
  decisionSpace: () => request<TrainingDecisionSpace>("/api/training-agent/decision-space"),
  create: (payload: TrainingAgentRequest) =>
    request<TrainingAgentRun>("/api/training-agent/runs", { method: "POST", json: payload }),
  list: (limit = 20) => request<TrainingAgentRun[]>(`/api/training-agent/runs?limit=${limit}`),
  experiments: (limit = 50) => request<TrainingExperiment[]>(`/api/training-agent/experiments?limit=${limit}`),
  benchmarks: (limit = 50) => request<TrainingBenchmark[]>(`/api/training-agent/benchmarks?limit=${limit}`),
  createBenchmark: (payload: {
    task: string; dataset_id: string; development_dataset_id: string; release_holdout_dataset_id: string;
    primary_metric: string; strategies: BenchmarkStrategy[]; seeds: number[];
    epochs_per_trial: number; max_batch: number; max_gpu_hours: number;
    minimum_evidence_seeds?: number; confidence_level?: 0.95;
    require_paired_evidence_for_release?: boolean;
    max_release_generalization_gap?: number; minimum_release_recall?: number;
  }) => request<TrainingBenchmark>("/api/training-agent/benchmarks", { method: "POST", json: payload }),
  advanceBenchmark: (benchmarkId: string) => request<TrainingBenchmark>(`/api/training-agent/benchmarks/${encodeURIComponent(benchmarkId)}/advance`, { method: "POST" }),
  evaluateBenchmarkRelease: (benchmarkId: string) => request<TrainingBenchmark>(`/api/training-agent/benchmarks/${encodeURIComponent(benchmarkId)}/release-evaluate`, { method: "POST" }),
  get: (runId: string, refresh = true) =>
    request<TrainingAgentRun>(`/api/training-agent/runs/${runId}?refresh=${refresh}`),
  retryEvaluation: (runId: string) =>
    request<TrainingAgentRun>(`/api/training-agent/runs/${encodeURIComponent(runId)}/retry-evaluation`, { method: "POST" }),
  stream: async (
    payload: TrainingAgentRequest,
    callbacks: StreamCallbacks,
    signal?: AbortSignal,
  ): Promise<TrainingAgentRun> => {
    let runId = "";
    let cursor = 0;
    let result: TrainingAgentRun | null = null;

    const consume = (block: string) => {
      let event = "message";
      let eventId: number | null = null;
      const dataLines: string[] = [];
      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        if (line.startsWith("id:")) {
          const parsed = Number(line.slice(3).trim());
          if (Number.isInteger(parsed) && parsed >= 0) eventId = parsed;
        }
        if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
      }
      if (!dataLines.length) return;
      let data: any;
      try {
        data = JSON.parse(dataLines.join("\n"));
      } catch {
        return; // one malformed optional event must not terminate a durable run
      }
      if (eventId !== null) cursor = Math.max(cursor, eventId);
      if (event === "stage") callbacks.onStage(data);
      if (event === "token") callbacks.onToken(data.text ?? "");
      if (event === "tool") callbacks.onTool?.(data);
      if (event === "connected") {
        runId = String(data.run_id ?? runId);
        cursor = Math.max(cursor, Number(data.cursor ?? 0) || 0);
        callbacks.onConnected?.({ run_id: runId, cursor, status: data.status });
      }
      if (event === "decision") callbacks.onDecision?.(data);
      if (event === "reasoning") callbacks.onReasoning?.(data);
      if (event === "result") result = data;
      if (event === "error") throw new ApiError(500, data.detail ?? "规划执行失败", data);
    };

    const readResponse = async (response: Response) => {
      if (!response.ok || !response.body) {
        throw new ApiError(response.status, await response.text(), null);
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value, { stream: !done });
        const blocks = buffer.split(/\r?\n\r?\n/);
        buffer = blocks.pop() ?? "";
        for (const block of blocks) consume(block);
        if (done) break;
      }
      if (buffer.trim()) consume(buffer);
    };

    let response = await fetch(`${API_BASE_URL}/api/training-agent/runs/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream", ...apiKeyHeader() },
      body: JSON.stringify(payload),
      signal,
    });
    for (let attempt = 0; attempt <= 6; attempt += 1) {
      try {
        await readResponse(response);
      } catch (error) {
        if (error instanceof ApiError || signal?.aborted || !runId) throw error;
      }
      if (result) return result;
      if (!runId || attempt === 6) break;
      await new Promise<void>((resolve, reject) => {
        const timer = window.setTimeout(resolve, Math.min(500 * 2 ** attempt, 8_000));
        signal?.addEventListener("abort", () => {
          window.clearTimeout(timer);
          reject(new DOMException("Aborted", "AbortError"));
        }, { once: true });
      });
      response = await fetch(
        `${API_BASE_URL}/api/training-agent/runs/${encodeURIComponent(runId)}/events?cursor=${cursor}`,
        { headers: { Accept: "text/event-stream", ...apiKeyHeader() }, signal },
      );
    }
    if (runId) {
      const persisted = await trainingAgentApi.get(runId, true);
      if (persisted.status !== "planning") return persisted;
    }
    throw new Error("实时连接中断，任务仍在后台运行；可从执行历史继续查看");
  },
};
