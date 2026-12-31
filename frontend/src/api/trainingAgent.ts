import { API_BASE_URL, ApiError, apiKeyHeader, formatApiErrorText, request } from "./base";
import type {
  BenchmarkStrategy,
  TrainingAgentRequest,
  TrainingAgentRun,
  TrainingAgentThread,
  TrainingAgentThreadDetail,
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
  threads: (limit = 50) => request<TrainingAgentThread[]>(`/api/training-agent/threads?limit=${limit}`),
  thread: (threadId: string) =>
    request<TrainingAgentThreadDetail>(`/api/training-agent/threads/${encodeURIComponent(threadId)}`),
  deleteThread: (threadId: string) =>
    request<void>(`/api/training-agent/threads/${encodeURIComponent(threadId)}`, { method: "DELETE" }),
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
  decideApproval: (runId: string, decision: "approve" | "reject", note = "") =>
    request<TrainingAgentRun>(`/api/training-agent/runs/${encodeURIComponent(runId)}/approval`, {
      method: "POST",
      json: { decision, note },
    }),
  stream: async (
    payload: TrainingAgentRequest,
    callbacks: StreamCallbacks,
    signal?: AbortSignal,
  ): Promise<TrainingAgentRun> => {
    const state: StreamState = { runId: "", cursor: 0, result: null };
    const consume = createStreamConsumer(callbacks, state);

    let response = await fetch(`${API_BASE_URL}/api/training-agent/runs/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream", ...apiKeyHeader() },
      body: JSON.stringify(payload),
      signal,
    });
    for (let attempt = 0; attempt <= 6; attempt += 1) {
      try {
        await readSseResponse(response, consume);
      } catch (error) {
        if (error instanceof ApiError || signal?.aborted || !state.runId) throw error;
      }
      if (state.result) return state.result;
      if (!state.runId || attempt === 6) break;
      await new Promise<void>((resolve, reject) => {
        const timer = window.setTimeout(resolve, Math.min(500 * 2 ** attempt, 8_000));
        signal?.addEventListener("abort", () => {
          window.clearTimeout(timer);
          reject(new DOMException("Aborted", "AbortError"));
        }, { once: true });
      });
      response = await fetch(
        `${API_BASE_URL}/api/training-agent/runs/${encodeURIComponent(state.runId)}/events?cursor=${state.cursor}`,
        { headers: { Accept: "text/event-stream", ...apiKeyHeader() }, signal },
      );
    }
    if (state.runId) {
      const persisted = await trainingAgentApi.get(state.runId, true);
      if (persisted.status !== "planning") return persisted;
    }
    throw new Error("实时连接中断，任务仍在后台运行；可从执行历史继续查看");
  },
  attach: async (
    runId: string,
    callbacks: StreamCallbacks,
    signal?: AbortSignal,
  ): Promise<TrainingAgentRun> => {
    const state: StreamState = { runId, cursor: 0, result: null };
    const consume = createStreamConsumer(callbacks, state);
    const response = await fetch(
      `${API_BASE_URL}/api/training-agent/runs/${encodeURIComponent(runId)}/events?cursor=0`,
      { headers: { Accept: "text/event-stream", ...apiKeyHeader() }, signal },
    );
    await readSseResponse(response, consume);
    if (state.result) return state.result;
    return trainingAgentApi.get(runId, true);
  },
};

type StreamState = { runId: string; cursor: number; result: TrainingAgentRun | null };

function createStreamConsumer(callbacks: StreamCallbacks, state: StreamState) {
  return (block: string) => {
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
    if (eventId !== null) state.cursor = Math.max(state.cursor, eventId);
    if (event === "stage") callbacks.onStage(data);
    if (event === "token") callbacks.onToken(data.text ?? "");
    if (event === "tool") callbacks.onTool?.(data);
    if (event === "connected") {
      state.runId = String(data.run_id ?? state.runId);
      state.cursor = Math.max(state.cursor, Number(data.cursor ?? 0) || 0);
      callbacks.onConnected?.({ run_id: state.runId, cursor: state.cursor, status: data.status });
    }
    if (event === "decision") callbacks.onDecision?.(data);
    if (event === "reasoning") callbacks.onReasoning?.(data);
    if (event === "result") state.result = data;
    if (event === "error") throw new ApiError(500, data.detail ?? "规划执行失败", data);
  };
}

async function readSseResponse(response: Response, consume: (block: string) => void): Promise<void> {
  if (!response.ok || !response.body) {
    const text = await response.text();
    throw new ApiError(response.status, formatApiErrorText(response.status, text), null);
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
}
