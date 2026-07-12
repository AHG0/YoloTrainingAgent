import { Tag, type TagProps } from "antd";

export function formatTime(value: string | null | undefined): string {
  if (!value) return "-";
  return value.slice(0, 19).replace("T", " ");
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
  if (["succeeded", "approved", "allow", "stored", "passed", "production"].includes(status)) {
    return "success";
  }
  if (["running", "training", "evaluating", "active_sampling", "staging"].includes(status)) {
    return "processing";
  }
  if (["pending", "created", "waiting", "waiting_review", "needs_review", "dev"].includes(status)) {
    return "warning";
  }
  if (["failed", "rejected", "reject", "cancelled"].includes(status)) return "error";
  return "default";
}

export function StatusTag({ value }: { value: string | null | undefined }) {
  return <Tag color={statusColor(value)}>{value ?? "-"}</Tag>;
}
