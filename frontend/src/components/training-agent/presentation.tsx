import { Tag } from "antd";

export const TRAINING_TASKS = ["person_detect", "water_leak", "sleep", "fall", "ppe", "custom"];

export const TRAINING_TASK_LABELS: Record<string, string> = {
  person_detect: "人体检测",
  water_leak: "漏水检测",
  sleep: "睡岗检测",
  fall: "跌倒检测",
  ppe: "防护装备检测",
  custom: "自定义检测",
};

export function isSuccessOutcome(value: string | null | undefined): boolean {
  return ["succeeded", "success", "completed", "passed", "approved"].includes(value ?? "");
}

export function isFailureOutcome(value: string | null | undefined): boolean {
  return ["failed", "error", "cancelled", "canceled", "rejected"].includes(value ?? "");
}

export function StatusTag({ status }: { status: string }) {
  const color = isSuccessOutcome(status) || status === "completed" ? "green"
    : isFailureOutcome(status) || status === "budget_exhausted" ? "red"
      : status === "awaiting_approval" ? "gold"
        : ["planned", "pruned", "pending", "not_started"].includes(status) ? "blue"
          : "processing";
  const labels: Record<string, string> = {
    completed: "已完成", succeeded: "成功", success: "成功", failed: "失败", cancelled: "已取消",
    submitted: "训练中", running: "运行中", pending: "等待中", planned: "已规划", planning: "决策中",
    awaiting_approval: "等待审批", executing: "执行中",
    pruned: "已提前停止", budget_exhausted: "预算已用完", idle: "空闲", not_started: "未开始",
    queued: "排队中", rejected: "未通过", approved: "通过", allow: "通过", reject: "未通过",
  };
  return <Tag color={color}>{labels[status] ?? status}</Tag>;
}

export function outcomeLabel(value: string): string {
  return ({ succeeded: "成功", success: "成功", failed: "失败", error: "失败", skipped: "已跳过", pending: "等待中", running: "执行中" } as Record<string, string>)[value] ?? value;
}

export function plannerLabel(value: string | null | undefined): string {
  const normalized = String(value ?? "").toLowerCase();
  if (!normalized) return "-";
  if (normalized.includes("optuna") || normalized.includes("tpe")) return "算法自动调优";
  if (normalized.includes("ollama") || normalized.includes("llm")) return "模型自主决策";
  if (normalized.includes("deterministic") || normalized.includes("fixed")) return "固定规则";
  return "自主决策";
}

export function metricLabel(key: string): string {
  const labels: Record<string, string> = { map50: "mAP50", map50_95: "mAP50-95", precision: "Precision", recall: "Recall", f1: "F1", fitness: "Fitness" };
  return labels[key] ?? key;
}

export function displayChineseNarrative(
  value: string | null | undefined,
  fallback = "旧版记录未满足中文输出要求，请在审计详情中查看原始内容。",
): string {
  const text = String(value ?? "").trim();
  if (!text) return "暂无结论";
  if ([...text].some((character) => character >= "\u4e00" && character <= "\u9fff")) return text;
  const legacyTranslations: Record<string, string> = {
    "Training was cancelled.": "训练已取消。",
    "Training is still in progress.": "训练仍在进行中。",
    "Training failed and requires intervention.": "训练失败，需要人工处理。",
    "Training completed; holdout review is required before promotion.": "训练已完成，进入发布前需要通过独立验证。",
    "Training completed with quality risks to review.": "训练已完成，但仍有质量风险需要复核。",
    "precision and recall are reasonably balanced": "精确率与召回率较为均衡",
    "recall trails precision, indicating likely false-negative pressure": "召回率明显低于精确率，存在较高漏检风险",
    "precision trails recall, indicating likely false-positive pressure": "精确率明显低于召回率，存在较高误报风险",
    "evaluate best.pt on a locked holdout set": "使用锁定的独立验证集评估 best.pt",
    "compare against the current baseline before promotion": "进入发布前与当前历史基线进行对比",
  };
  return legacyTranslations[text] ?? fallback;
}
