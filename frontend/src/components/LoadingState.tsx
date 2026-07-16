import type { ReactNode } from "react";

export function LoadingState({ label = "加载中" }: { label?: ReactNode }) {
  return (
    <div className="loading-row" role="status" aria-live="polite">
      <span className="spinner" aria-hidden />
      <span>{label}</span>
    </div>
  );
}
