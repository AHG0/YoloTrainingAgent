import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { Menu } from "lucide-react";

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
  const [navigationOpen, setNavigationOpen] = useState(false);
  const navigationId = useId();
  const menuButtonRef = useRef<HTMLButtonElement>(null);
  const previousPageRef = useRef(current);
  const { title, subtitle } = PAGE_TITLES[current];

  const closeNavigation = (restoreFocus = false) => {
    setNavigationOpen(false);
    if (restoreFocus) window.requestAnimationFrame(() => menuButtonRef.current?.focus());
  };

  const handleNavigate = (key: PageKey) => {
    closeNavigation();
    onNavigate(key);
    window.requestAnimationFrame(() => document.getElementById("main-content")?.focus());
  };

  useEffect(() => {
    if (!navigationOpen) return;

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") closeNavigation(true);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [navigationOpen]);

  useEffect(() => {
    if (previousPageRef.current !== current) setNavigationOpen(false);
    previousPageRef.current = current;
  }, [current]);

  useEffect(() => {
    const desktopQuery = window.matchMedia("(min-width: 961px)");
    const closeOnDesktop = (event: MediaQueryListEvent) => {
      if (event.matches) setNavigationOpen(false);
    };
    desktopQuery.addEventListener("change", closeOnDesktop);
    return () => desktopQuery.removeEventListener("change", closeOnDesktop);
  }, []);

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        跳到主要内容
      </a>
      <Sidebar
        id={navigationId}
        current={current}
        open={navigationOpen}
        onClose={() => closeNavigation(true)}
        onNavigate={handleNavigate}
        pendingReviews={pendingReviews}
      />
      {navigationOpen && (
        <button
          className="sidebar-backdrop"
          type="button"
          aria-label="关闭导航"
          aria-hidden="true"
          tabIndex={-1}
          onClick={() => closeNavigation(true)}
        />
      )}
      <main
        id="main-content"
        className="workspace"
        aria-label={`${title}：${subtitle}`}
        inert={navigationOpen}
        tabIndex={-1}
      >
        <header className="topbar">
          <button
            ref={menuButtonRef}
            className="mobile-menu-button"
            type="button"
            aria-label="打开导航"
            aria-controls={navigationId}
            aria-expanded={navigationOpen}
            onClick={() => setNavigationOpen(true)}
          >
            <Menu size={19} aria-hidden="true" />
          </button>
          <div className="topbar__title">
            <strong>{title}</strong>
            <span>{subtitle}</span>
          </div>
          {topbarActions && <div className="topbar__actions">{topbarActions}</div>}
        </header>
        <div
          className={`workspace__body${["agent-run", "experiments", "benchmarks"].includes(current) ? " workspace__body--training-agent" : ""}${current === "dashboard" ? " workspace__body--dashboard" : ""}${current === "trainer" || current === "eval-report" ? " workspace__body--model-assets" : ""}${current === "chat" ? " workspace__body--chat" : ""}`}
        >
          {children}
        </div>
      </main>
    </div>
  );
}
