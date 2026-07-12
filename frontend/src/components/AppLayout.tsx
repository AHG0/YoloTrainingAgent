import type { ReactNode } from "react";

import type { PageKey } from "../navigation";
import { PAGE_TITLES } from "../navigation";
import { Sidebar } from "./Sidebar";

type Props = {
  current: PageKey;
  pendingReviews?: number;
  onNavigate: (key: PageKey) => void;
  topbarActions?: ReactNode;
  children: ReactNode;
};

export function AppLayout({ current, pendingReviews, onNavigate, topbarActions, children }: Props) {
  const { title, subtitle } = PAGE_TITLES[current];
  return (
    <div className="app-shell">
      <Sidebar current={current} onNavigate={onNavigate} pendingReviews={pendingReviews} />
      <main className="workspace">
        <header className="topbar">
          <div className="topbar__title">
            <strong>{title}</strong>
            <span>{subtitle}</span>
          </div>
          <div className="topbar__actions">{topbarActions}</div>
        </header>
        <div className={`workspace__body${current === "training-agent" ? " workspace__body--training-agent" : ""}${current === "dashboard" ? " workspace__body--dashboard" : ""}`}>
          {children}
        </div>
      </main>
    </div>
  );
}
