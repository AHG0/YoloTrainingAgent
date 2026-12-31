import { lazy, Suspense, useCallback, useEffect } from "react";
import { Navigate, Route, Routes, useLocation, useNavigate } from "react-router-dom";

import { AppLayout } from "./components/AppLayout";
import { PageErrorBoundary } from "./components/PageErrorBoundary";
import { LoadingState } from "./components/LoadingState";
import { PAGE_PATHS, PAGE_TITLES, type PageKey } from "./navigation";

const ChatPage = lazy(() =>
  import("./pages/ChatPage").then((module) => ({ default: module.ChatPage })),
);
const DashboardPage = lazy(() =>
  import("./pages/DashboardPage").then((module) => ({ default: module.DashboardPage })),
);
const EvalReportPage = lazy(() =>
  import("./pages/EvalReportPage").then((module) => ({ default: module.EvalReportPage })),
);
const TrainerPage = lazy(() =>
  import("./pages/TrainerPage").then((module) => ({ default: module.TrainerPage })),
);
const TrainingAgentPage = lazy(() =>
  import("./pages/TrainingAgentPage").then((module) => ({ default: module.TrainingAgentPage })),
);

const PAGE_STORAGE_KEY = "gdsagent.page";
const PATH_TO_PAGE = new Map(Object.entries(PAGE_PATHS).map(([key, path]) => [path, key as PageKey]));

function rememberPage(page: PageKey) {
  try {
    window.localStorage.setItem(PAGE_STORAGE_KEY, page);
  } catch {
    // Routing remains functional when storage is unavailable.
  }
}

function storedPath(): string {
  try {
    const page = window.localStorage.getItem(PAGE_STORAGE_KEY) as PageKey | null;
    return page && PAGE_PATHS[page] ? PAGE_PATHS[page] : PAGE_PATHS.dashboard;
  } catch {
    return PAGE_PATHS.dashboard;
  }
}

export default function App() {
  const location = useLocation();
  const routerNavigate = useNavigate();
  const current = PATH_TO_PAGE.get(location.pathname) ?? "dashboard";

  const navigate = useCallback((page: PageKey, options?: { runId?: string }) => {
    rememberPage(page);
    if (page === current && !options?.runId) {
      // Re-selecting the active navigation entry (for example the sidebar
      // "Agent 对话" button while a thread is open) must keep the current
      // query state such as ?thread= or ?run= instead of resetting the view.
      routerNavigate(`${PAGE_PATHS[page]}${location.search}`, { replace: true });
      return;
    }
    const path = options?.runId
      ? `${PAGE_PATHS[page]}?run=${encodeURIComponent(options.runId)}`
      : PAGE_PATHS[page];
    routerNavigate(path);
  }, [current, location.search, routerNavigate]);

  useEffect(() => {
    if (!PATH_TO_PAGE.has(location.pathname)) return;
    rememberPage(current);
    document.title = `${PAGE_TITLES[current].title} · GDSAgent`;
  }, [current, location.pathname]);

  return (
    <AppLayout current={current} onNavigate={navigate}>
      <PageErrorBoundary resetKey={location.pathname}>
        <Suspense fallback={<LoadingState label="页面加载中" />}>
          <Routes>
            <Route path="/" element={<Navigate to={storedPath()} replace />} />
            <Route path="/dashboard" element={<DashboardPage onNavigate={navigate} />} />
            <Route path="/chat" element={<ChatPage onNavigate={navigate} />} />
            <Route path="/agent-run" element={<TrainingAgentPage workspace="run" onNavigate={navigate} />} />
            <Route path="/experiments" element={<TrainingAgentPage workspace="results" onNavigate={navigate} />} />
            <Route path="/benchmarks" element={<TrainingAgentPage workspace="benchmark" onNavigate={navigate} />} />
            <Route path="/trainer" element={<TrainerPage />} />
            <Route path="/eval-report" element={<EvalReportPage />} />
            <Route path="/training-agent" element={<Navigate to={PAGE_PATHS["agent-run"]} replace />} />
            <Route path="*" element={<Navigate to={PAGE_PATHS.dashboard} replace />} />
          </Routes>
        </Suspense>
      </PageErrorBoundary>
    </AppLayout>
  );
}
