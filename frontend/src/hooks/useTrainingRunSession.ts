import { useReducer } from "react";

import type { TrainingAgentRun } from "../types/trainingAgent";

export type ReasoningEvent = {
  node: string;
  summary: string;
  sources: string[];
  observations: string[];
};

export type ToolEvent = {
  name: string;
  outcome: string;
  arguments: Record<string, unknown>;
  result: unknown;
  origin?: TrainingAgentRun["tool_calls"][number]["origin"];
  executionSource?: TrainingAgentRun["tool_calls"][number]["execution_source"];
  latencyMs?: number;
  callId?: string;
};

type TrainingRunSession = {
  stages: Array<{ key: string; label: string }>;
  tools: ToolEvent[];
  output: string;
  decision: TrainingAgentRun["plan"] | null;
  reasoning: ReasoningEvent[];
  submitError: string | null;
};

type SessionAction =
  | { type: "reset" }
  | { type: "connected"; text: string }
  | { type: "stage"; stage: { key: string; label: string } }
  | { type: "token"; token: string }
  | { type: "tool"; tool: ToolEvent; detail: string }
  | { type: "decision"; plan: NonNullable<TrainingAgentRun["plan"]> }
  | { type: "reasoning"; event: ReasoningEvent }
  | { type: "submitError"; error: string };

const INITIAL_SESSION: TrainingRunSession = {
  stages: [],
  tools: [],
  output: "",
  decision: null,
  reasoning: [],
  submitError: null,
};

function appendLine(current: string, line: string): string {
  return `${current}\n${line}`.trim();
}

function sessionReducer(state: TrainingRunSession, action: SessionAction): TrainingRunSession {
  switch (action.type) {
    case "reset":
      return INITIAL_SESSION;
    case "connected":
      return { ...state, output: action.text };
    case "stage":
      return {
        ...state,
        stages: [...state.stages.filter((item) => item.key !== action.stage.key), action.stage],
        output: appendLine(state.output, `[阶段] ${action.stage.label}`),
      };
    case "token":
      return { ...state, output: state.output + action.token };
    case "tool":
      return {
        ...state,
        tools: [...state.tools, action.tool],
        output: appendLine(state.output, `[执行] ${action.tool.name} · ${action.tool.outcome}\n${action.detail}`),
      };
    case "decision":
      return {
        ...state,
        decision: action.plan,
        output: appendLine(state.output, "[决策] 已生成并通过训练参数校验"),
      };
    case "reasoning":
      return {
        ...state,
        reasoning: [...state.reasoning, action.event],
        output: appendLine(state.output, `[分析] ${action.event.summary}`),
      };
    case "submitError":
      return { ...state, submitError: action.error };
  }
}

export function useTrainingRunSession() {
  const [state, dispatch] = useReducer(sessionReducer, INITIAL_SESSION);
  return { state, dispatch };
}
