import type { CSSProperties, ReactNode } from "react";

export type BadgeTone = "neutral" | "ok" | "warn" | "danger" | "info" | "brand";

const TONE_CLASS: Record<BadgeTone, string> = {
  neutral: "badge badge--neutral",
  ok: "badge badge--ok",
  warn: "badge badge--warn",
  danger: "badge badge--danger",
  info: "badge badge--info",
  brand: "badge badge--brand",
};

export function StatusBadge({
  tone = "neutral",
  children,
  icon,
  style,
}: {
  tone?: BadgeTone;
  children: ReactNode;
  icon?: ReactNode;
  style?: CSSProperties;
}) {
  return (
    <span className={TONE_CLASS[tone]} style={style}>
      {icon}
      {children}
    </span>
  );
}

export function toneForRiskLevel(level: string): BadgeTone {
  const normalized = (level ?? "").toLowerCase();
  if (normalized === "low") return "ok";
  if (normalized === "medium") return "warn";
  if (normalized === "high") return "danger";
  return "neutral";
}

export function toneForBatchStatus(status: string): BadgeTone {
  if (status === "ok") return "ok";
  if (status === "qc_failed") return "warn";
  if (status === "no_box") return "danger";
  if (status === "json_error") return "danger";
  return "neutral";
}

export function toneForFinalStatus(status: string | undefined | null): BadgeTone {
  if (status === "ok") return "ok";
  if (status === "degraded") return "warn";
  if (status === "failed") return "danger";
  return "neutral";
}

export function toneForDeploymentDecision(decision: string): BadgeTone {
  if (decision === "promote") return "ok";
  if (decision === "rollback") return "danger";
  return "warn";
}
