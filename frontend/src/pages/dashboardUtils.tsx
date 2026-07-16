import { Tag, type TagProps } from "antd";

export const BEIJING_TIME_ZONE = "Asia/Shanghai";

export function formatTime(value: string | null | undefined): string {
  if (!value) return "-";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat("zh-CN", {
    timeZone: BEIJING_TIME_ZONE,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  }).format(date).replace(/\//g, "-");
}

export function formatLogLine(line: string): string {
  return line.replace(/^\[([^\]]+)]/, (match, timestamp: string) => {
    const formatted = formatTime(timestamp);
    return formatted === timestamp ? match : `[${formatted}]`;
  });
}

export function normalizeTrainingLogs(lines: string[]): string[] {
  return lines
    .filter((line) => !line.includes("training still running; waiting for") || !line.includes("results.csv"))
    .map(formatLogLine);
}

export function compactId(value: string | null | undefined, size = 18): string {
  if (!value) return "-";
  return value.length > size ? `${value.slice(0, size)}...` : value;
}

export function asPercent(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "-";
  return `${(value * 100).toFixed(1)}%`;
}

export function statusColor(status: string | null | undefined): TagProps["color"] {
  if (!status) return "default";
  if (["succeeded", "success", "succeed", "completed", "approved", "allow", "stored", "passed", "production"].includes(status)) {
    return "success";
  }
  if (["running", "submitted", "planning", "training", "evaluating", "active_sampling", "staging"].includes(status)) {
    return "processing";
  }
  if (["pending", "planned", "created", "waiting", "waiting_review", "needs_review", "dev", "pruned", "budget_exhausted"].includes(status)) {
    return "warning";
  }
  if (["failed", "error", "rejected", "reject", "cancelled", "canceled"].includes(status)) return "error";
  return "default";
}

export function StatusTag({ value }: { value: string | null | undefined }) {
  return <Tag color={statusColor(value)}>{statusLabel(value)}</Tag>;
}

export function statusLabel(status: string | null | undefined): string {
  if (!status) return "-";
  const labels: Record<string, string> = {
    succeeded: "成功",
    success: "成功",
    succeed: "成功",
    completed: "完成",
    approved: "通过",
    allow: "通过",
    stored: "已保存",
    passed: "通过",
    production: "正式环境",
    running: "运行中",
    submitted: "已提交",
    queued: "排队中",
    planning: "方案生成中",
    training: "训练中",
    evaluating: "评估中",
    active_sampling: "样本筛选中",
    staging: "待发布",
    pending: "等待中",
    planned: "方案已生成",
    created: "已创建",
    waiting: "等待中",
    waiting_review: "待复核",
    needs_review: "待复核",
    dev: "开发环境",
    pruned: "已提前停止",
    budget_exhausted: "预算已用完",
    failed: "失败",
    error: "失败",
    rejected: "未通过",
    reject: "未通过",
    cancelled: "已取消",
    canceled: "已取消",
    false_positive: "误报",
    false_negative: "漏报",
    boundary: "边界错误",
    not_started: "尚未开始",
  };
  return labels[status] ?? status.replace(/_/g, " ");
}
