import { useEffect, useRef, useState, type ComponentType } from "react";
import {
  BarChart3,
  FlaskConical,
  History,
  LayoutDashboard,
  PlaySquare,
  WandSparkles,
  X,
  type LucideProps,
} from "lucide-react";

import { systemApi } from "../api/system";
import { NAVIGATION_GROUPS, type PageKey } from "../navigation";
import type { SystemStatus } from "../types/system";

type NavItem = {
  icon: ComponentType<LucideProps>;
};

type Props = {
  id: string;
  current: PageKey;
  open: boolean;
  onClose: () => void;
  onNavigate: (key: PageKey) => void;
  pendingReviews?: number;
};

const NAVIGATION_ICONS: Record<PageKey, NavItem["icon"]> = {
  dashboard: LayoutDashboard,
  "agent-run": WandSparkles,
  experiments: History,
  benchmarks: FlaskConical,
  trainer: PlaySquare,
  "eval-report": BarChart3,
};

export function Sidebar({
  id,
  current,
  open,
  onClose,
  onNavigate,
  pendingReviews = 0,
}: Props) {
  const [systemStatus, setSystemStatus] = useState<SystemStatus | null>(null);
  const [statusUnavailable, setStatusUnavailable] = useState(false);
  const requestInFlight = useRef(false);
  const sidebarRef = useRef<HTMLElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;

    // Run after the menu button's click default action, otherwise focus can return to
    // the now-inert workspace instead of entering the mobile dialog.
    const focusTimer = window.setTimeout(() => closeButtonRef.current?.focus(), 0);
    const sidebar = sidebarRef.current;
    if (!sidebar) {
      window.clearTimeout(focusTimer);
      return;
    }

    const keepFocusInside = (event: KeyboardEvent) => {
      if (event.key !== "Tab") return;
      const focusable = Array.from(
        sidebar.querySelectorAll<HTMLElement>(
          'button:not(:disabled), a[href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex="-1"])',
        ),
      ).filter((element) => element.offsetParent !== null);
      if (!focusable.length) return;

      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };

    sidebar.addEventListener("keydown", keepFocusInside);
    return () => {
      window.clearTimeout(focusTimer);
      sidebar.removeEventListener("keydown", keepFocusInside);
    };
  }, [open]);

  useEffect(() => {
    let active = true;

    const check = async () => {
      if (requestInFlight.current || document.visibilityState === "hidden") return;
      requestInFlight.current = true;
      try {
        const value = await systemApi.status(false);
        if (active) {
          setSystemStatus(value);
          setStatusUnavailable(false);
        }
      } catch {
        if (active) setStatusUnavailable(true);
      } finally {
        requestInFlight.current = false;
      }
    };

    void check();
    const timer = window.setInterval(() => void check(), 30_000);
    const onVisibilityChange = () => {
      if (document.visibilityState === "visible") void check();
    };
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      active = false;
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, []);

  const serviceState = statusUnavailable
    ? "unavailable"
    : systemStatus == null
      ? "checking"
      : systemStatus.training_ready
        ? "ready"
        : "warning";
  const serviceLabel = statusUnavailable
    ? "服务状态暂不可用"
    : systemStatus == null
      ? "训练服务检测中"
      : systemStatus.training_ready
        ? "训练服务就绪"
        : "训练服务未就绪";

  return (
    <aside
      ref={sidebarRef}
      id={id}
      className={`sidebar${open ? " sidebar--open" : ""}`}
      aria-label="应用导航"
    >
      <div className="sidebar__brand">
        <div className="sidebar__brand-icon" aria-hidden="true">
          G
        </div>
        <div className="sidebar__brand-text">
          <strong>GDSAgent</strong>
          <span>自主训练平台</span>
        </div>
        <button
          ref={closeButtonRef}
          className="sidebar__close"
          type="button"
          aria-label="关闭导航"
          onClick={onClose}
        >
          <X size={18} aria-hidden="true" />
        </button>
      </div>
      <nav className="sidebar__nav" aria-label="主导航">
        {NAVIGATION_GROUPS.map((group) => (
          <div className="sidebar__group" key={group.label}>
            <div className="sidebar__group-label">{group.label}</div>
            {group.items.map((item) => {
              const Icon = NAVIGATION_ICONS[item.key];
              const badge = item.key === "eval-report" ? pendingReviews : 0;
              return (
                <button
                  key={item.key}
                  type="button"
                  className={`nav-item${current === item.key ? " active" : ""}`}
                  aria-current={current === item.key ? "page" : undefined}
                  onClick={() => onNavigate(item.key)}
                >
                  <Icon size={16} aria-hidden="true" />
                  <span className="nav-item__label">{item.label}</span>
                  {badge > 0 && (
                    <span className="nav-item__badge" aria-label={`${badge} 项待审核`}>
                      {badge > 99 ? "99+" : badge}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        ))}
      </nav>
      <div className="sidebar__footer" aria-live="polite">
        <div className="sidebar__service-state">
          <span className={`sidebar__status-dot sidebar__status-dot--${serviceState}`} aria-hidden="true" />
          <span>{serviceLabel}</span>
        </div>
        <div>
          {systemStatus
            ? `${systemStatus.healthy_count}/${systemStatus.total_count} 项服务健康`
            : "YOLO 训练与模型评估"}
        </div>
      </div>
    </aside>
  );
}
