export type HarnessVersion = {
  agent_version: string;
  prompt_version: string;
  context_builder_version: string;
  decision_space_version: string;
  tool_schema_version: string;
  evaluation_version: string;
  llm_provider: string;
  llm_model: string;
};

export type HarnessCassetteEntry = {
  sequence_no: number;
  tool: string;
  arguments_hash: string;
  arguments: Record<string, unknown>;
  outcome: "succeeded" | "failed" | "skipped";
  result?: unknown;
};

export type HarnessCase = {
  case_id: string;
  name: string;
  task: string;
  case_type: "historical_run" | "golden" | "fault";
  source_run_id?: string;
  request_snapshot: Record<string, unknown>;
  context_snapshot: Record<string, unknown>;
  context_hash: string;
  revision: number;
  content_hash: string;
  captured_version_inferred: boolean;
  expected_invariants: Record<string, unknown>;
  tool_cassette: HarnessCassetteEntry[];
  captured_version: HarnessVersion;
  active: boolean;
  created_at: string;
  updated_at: string;
};

export type HarnessAssertion = {
  rule: string;
  passed: boolean;
  severity: "hard" | "quality";
  expected?: unknown;
  actual?: unknown;
  evidence: Record<string, unknown>;
};

export type HarnessExecution = {
  execution_id: string;
  case_id: string;
  mode: "replay" | "shadow" | "live" | "fault";
  status: "running" | "passed" | "failed" | "error";
  source_run_id?: string;
  candidate_run_id?: string;
  replay_kind: "candidate_llm" | "trace_compare";
  candidate_version: HarnessVersion;
  baseline_version: HarnessVersion;
  assertions: HarnessAssertion[];
  score_summary: {
    total?: number;
    passed?: number;
    failed?: number;
    hard_gate_passed?: boolean;
    protocol_completion_rate?: number;
    autonomy_ratio?: number;
    native_tool_call_rate?: number;
    recovery_dependency_ratio?: number;
    tool_success_rate?: number;
    decision_fingerprint?: string;
    trace_fingerprint?: string;
    decision_trace?: {
      decision_tool_calls: number;
      successful_decision_tool_calls: number;
      tool_success_rate: number;
      model_selected_calls: number;
      autonomy_ratio: number;
      native_tool_calls: number;
      native_tool_call_rate: number;
      recovery_selected_calls: number;
      recovery_dependency_ratio: number;
      cassette_executed_calls: number;
      origin_counts: Record<string, number>;
      execution_source_counts: Record<string, number>;
      decision_tool_latency_ms: number;
    };
  };
  candidate_plan?: Record<string, unknown>;
  candidate_tool_calls: Record<string, unknown>[];
  decision_context: Record<string, unknown>;
  lifecycle_nodes: Array<{
    node: string;
    status: string;
    started_at?: string;
    finished_at?: string;
    [key: string]: unknown;
  }>;
  fault_injection?: Record<string, unknown>;
  error?: string;
  started_at: string;
  finished_at?: string;
};
