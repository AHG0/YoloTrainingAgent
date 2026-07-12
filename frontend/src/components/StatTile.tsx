import type { ReactNode } from "react";

type Props = {
  label: ReactNode;
  value: ReactNode;
  hint?: ReactNode;
};

export function StatTile({ label, value, hint }: Props) {
  return (
    <div className="stat-tile">
      <span className="stat-tile__label">{label}</span>
      <strong className="stat-tile__value">{value}</strong>
      {hint && <span className="stat-tile__hint">{hint}</span>}
    </div>
  );
}
