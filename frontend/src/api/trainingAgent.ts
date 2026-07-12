import { API_BASE_URL, ApiError, request } from "./base";
import type { TrainingAgentRequest, TrainingAgentRun, TrainingDecisionSpace, TrainingExperiment } from "../types/trainingAgent";

export const trainingAgentApi = {
  decisionSpace: () => request<TrainingDecisionSpace>("/api/training-agent/decision-space"),
  create: (payload: TrainingAgentRequest) =>
    request<TrainingAgentRun>("/api/training-agent/runs", { method: "POST", json: payload }),
  list: (limit = 20) => request<TrainingAgentRun[]>(`/api/training-agent/runs?limit=${limit}`),
  experiments: (limit = 50) => request<TrainingExperiment[]>(`/api/training-agent/experiments?limit=${limit}`),
  get: (runId: string, refresh = true) =>
    request<TrainingAgentRun>(`/api/training-agent/runs/${runId}?refresh=${refresh}`),
  stream: async (
    payload: TrainingAgentRequest,
    callbacks: {
      onStage: (payload: { key: string; label: string }) => void;
      onToken: (text: string) => void;
      onTool?: (payload: { name: string; arguments?: Record<string, unknown>; outcome: string; result?: unknown; error?: string }) => void;
      onConnected?: () => void;
      onDecision?: (payload: { plan: NonNullable<TrainingAgentRun["plan"]> }) => void;
      onReasoning?: (payload: { node: string; summary: string; sources?: string[]; observations?: string[] }) => void;
    },
  ): Promise<TrainingAgentRun> => {
    const response = await fetch(`${API_BASE_URL}/api/training-agent/runs/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(payload),
    });
    if (!response.ok || !response.body) {
      throw new ApiError(response.status, await response.text(), null);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let result: TrainingAgentRun | null = null;
    const consume = (block: string) => {
      let event = "message";
      const dataLines: string[] = [];
      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
      }
      if (!dataLines.length) return;
      const data = JSON.parse(dataLines.join("\n"));
      if (event === "stage") callbacks.onStage(data);
      if (event === "token") callbacks.onToken(data.text ?? "");
      if (event === "tool") callbacks.onTool?.(data);
      if (event === "connected") callbacks.onConnected?.();
      if (event === "decision") callbacks.onDecision?.(data);
      if (event === "reasoning") callbacks.onReasoning?.(data);
      if (event === "result") result = data;
      if (event === "error") throw new Error(data.detail ?? "规划流执行失败");
    };
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() ?? "";
      blocks.forEach(consume);
      if (done) break;
    }
    if (buffer.trim()) consume(buffer);
    if (!result) throw new Error("规划流结束但未返回结果");
    return result;
  },
};
