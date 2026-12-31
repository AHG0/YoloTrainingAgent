import type { DatasetVersion } from "../types";
import type { TrainingAgentRequest, TrainingDecisionSpace } from "../types/trainingAgent";

export type ChatConfig = {
  task: TrainingAgentRequest["task"];
  datasetId: string;
  developmentDatasetId: string;
  releaseHoldoutDatasetId: string;
  mode: "plan" | "execute";
  maxEpochs: number;
  maxBatch: number;
  useLlmPlanner: boolean;
  evaluationProtocol: "separated_v2" | "auto";
};

export const TASK_OPTIONS: TrainingAgentRequest["task"][] = [
  "water_leak",
  "person_detect",
  "ppe",
  "fall",
  "sleep",
  "custom",
];

const TASK_KEYWORDS: Array<[TrainingAgentRequest["task"], RegExp]> = [
  ["water_leak", /漏水|渗水|水浸|water[-_ ]?leak/i],
  ["person_detect", /人员|行人|人影|person/i],
  ["ppe", /安全帽|工服|防护|ppe|helmet/i],
  ["fall", /跌倒|摔倒|fall/i],
  ["sleep", /睡觉|睡眠|sleep/i],
];

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function bound(decisionSpace: TrainingDecisionSpace | null, key: string, fallback: { min: number; max: number }) {
  // ``key`` is the parameter name in the versioned decision space (``epochs``
  // and ``batch``). The request field names ``max_epochs`` / ``max_batch`` are
  // the user caps declared through ``user_cap`` and are not parameter keys.
  const spec = decisionSpace?.parameters?.[key];
  return {
    min: spec?.minimum ?? fallback.min,
    max: spec?.maximum ?? fallback.max,
  };
}

export function defaultChatConfig(
  datasets: DatasetVersion[],
  decisionSpace: TrainingDecisionSpace | null,
): ChatConfig {
  const task = TASK_KEYWORDS.find(([, re]) => re.test(datasets[0]?.task ?? ""))?.[0]
    ?? (TASK_OPTIONS.includes(datasets[0]?.task as TrainingAgentRequest["task"])
      ? (datasets[0].task as TrainingAgentRequest["task"])
      : "water_leak");
  const taskDatasets = datasets.filter((item) => item.task === task);
  const training = taskDatasets.find((item) => item.purpose !== "holdout") ?? null;
  const epochBounds = bound(decisionSpace, "epochs", { min: 1, max: 20 });
  const batchBounds = bound(decisionSpace, "batch", { min: 1, max: 16 });
  return {
    task,
    datasetId: training?.dataset_id ?? "",
    developmentDatasetId: taskDatasets.find((item) => item.evaluation_role === "development")?.dataset_id ?? "",
    releaseHoldoutDatasetId: taskDatasets.find(
      (item) => item.evaluation_role === "release" && item.blind && item.is_holdout_locked,
    )?.dataset_id ?? "",
    mode: "plan",
    maxEpochs: clamp(2, epochBounds.min, epochBounds.max),
    maxBatch: clamp(16, batchBounds.min, batchBounds.max),
    useLlmPlanner: true,
    evaluationProtocol: "separated_v2",
  };
}

/** Derive structured fields from the user's message; only real registered IDs are accepted. */
export function parseChatPrompt(
  prompt: string,
  base: ChatConfig,
  datasets: DatasetVersion[],
  decisionSpace: TrainingDecisionSpace | null,
): ChatConfig {
  const next: ChatConfig = { ...base };
  const mentioned = prompt.match(/\bds_[A-Za-z0-9_]+\b/g) ?? [];
  const known = new Map(datasets.map((item) => [item.dataset_id, item]));
  const selected = mentioned.map((id) => known.get(id)).filter((item): item is DatasetVersion => Boolean(item));
  if (selected.length) {
    const training = selected.find((item) => item.purpose !== "holdout");
    if (training) {
      next.datasetId = training.dataset_id;
      next.task = (TASK_OPTIONS.includes(training.task as TrainingAgentRequest["task"])
        ? training.task
        : next.task) as TrainingAgentRequest["task"];
    }
    const dev = selected.find((item) => item.evaluation_role === "development");
    if (dev) next.developmentDatasetId = dev.dataset_id;
    const release = selected.find(
      (item) => item.evaluation_role === "release" && item.blind && item.is_holdout_locked,
    );
    if (release) next.releaseHoldoutDatasetId = release.dataset_id;
  }
  const taskKeyword = TASK_KEYWORDS.find(([, re]) => re.test(prompt));
  if (taskKeyword && !selected.length) next.task = taskKeyword[0];

  if (/执行|开始训练|跑训练|启动|直接跑|execute|\brun\b/i.test(prompt)) next.mode = "execute";
  if (/只规划|仅规划|先规划|出方案|拟方案|plan only|\bplan\b/i.test(prompt)) next.mode = "plan";

  const epochMatch = prompt.match(/(\d+)\s*(?:个?轮|epochs?|轮)/i);
  if (epochMatch) {
    const bounds = bound(decisionSpace, "epochs", { min: 1, max: 500 });
    next.maxEpochs = clamp(Number(epochMatch[1]), bounds.min, bounds.max);
  }
  const batchMatch = prompt.match(/\bbatch\s*[=: ]\s*(\d+)/i);
  if (batchMatch) {
    const bounds = bound(decisionSpace, "batch", { min: 1, max: 256 });
    next.maxBatch = clamp(Number(batchMatch[1]), bounds.min, bounds.max);
  }
  if (/固定方案|不用\s*llm|关闭\s*llm|deterministic/i.test(prompt)) next.useLlmPlanner = false;
  return next;
}

export function buildChatRequest(
  objective: string,
  config: ChatConfig,
  campaignId: string,
  threadId?: string,
): TrainingAgentRequest {
  const request: TrainingAgentRequest = {
    task: config.task,
    campaign_id: campaignId,
    thread_id: threadId ?? campaignId,
    objective,
    dataset_id: config.datasetId || undefined,
    mode: config.mode,
    use_llm_planner: config.useLlmPlanner,
    constraints: {
      max_epochs: config.maxEpochs,
      max_batch: config.maxBatch,
      device: "auto",
      seed: 0,
    },
    evaluation_protocol: config.evaluationProtocol,
    development_dataset_id: config.developmentDatasetId || undefined,
    release_holdout_dataset_id: config.releaseHoldoutDatasetId || undefined,
    planner_strategy: "agent",
    experiment_budget: {
      max_rounds: 1,
      max_total_epochs: config.maxEpochs,
      max_gpu_hours: 24,
      max_failed_rounds: 1,
      no_improvement_patience: 1,
      prune_regression_margin: 0.15,
      min_improvement: 0.005,
      primary_metric: "map50_95",
      search_strategy: "hybrid",
    },
  };
  return request;
}

export function newCampaignId(): string {
  return `campaign_${crypto.randomUUID().replace(/-/g, "").slice(0, 12)}`;
}

export function newThreadId(): string {
  return `thread_${crypto.randomUUID().replace(/-/g, "").slice(0, 12)}`;
}
