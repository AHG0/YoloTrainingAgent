import { lazy, Suspense, useCallback, useEffect, useState } from "react";

import { AppLayout } from "./components/AppLayout";
import { PageErrorBoundary } from "./components/PageErrorBoundary";
import { LoadingState } from "./components/LoadingState";
import { PAGE_KEYS, PAGE_TITLES, type PageKey } from "./navigation";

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
const VALID_PAGES = new Set<PageKey>(PAGE_KEYS);
const LEGACY_ROUTES: Record<string, PageKey> = { "training-agent": "agent-run" };

function pageFromHash(): PageKey | null {
  const value = window.location.hash.replace(/^#\/?/, "").replace(/\/$/, "");
  if (LEGACY_ROUTES[value]) return LEGACY_ROUTES[value];
  return VALID_PAGES.has(value as PageKey) ? (value as PageKey) : null;
}

function storedPage(): PageKey | null {
  try {
    const value = window.localStorage.getItem(PAGE_STORAGE_KEY);
    if (value && LEGACY_ROUTES[value]) return LEGACY_ROUTES[value];
    return VALID_PAGES.has(value as PageKey) ? (value as PageKey) : null;
  } catch {
    return null;
  }
}

function rememberPage(page: PageKey) {
  try {
    window.localStorage.setItem(PAGE_STORAGE_KEY, page);
  } catch {
    // Storage can be unavailable in privacy-restricted browsers; routing still works.
  }
}

function routeHash(page: PageKey) {
  return `#/${page}`;
}

function initialPage(): PageKey {
  const hashPage = pageFromHash();
  if (hashPage) return hashPage;
  // A present but unknown hash is an invalid route, not a signal to restore
  // an unrelated page from a previous session.
  if (window.location.hash) return "dashboard";
  return storedPage() ?? "dashboard";
}

export default function App() {
  const [page, setPage] = useState<PageKey>(initialPage);

  const navigate = useCallback((nextPage: PageKey) => {
    if (!VALID_PAGES.has(nextPage)) return;
    rememberPage(nextPage);
    setPage(nextPage);

    const nextHash = routeHash(nextPage);
    if (window.location.hash !== nextHash) {
      window.history.pushState({ page: nextPage }, "", nextHash);
    }
  }, []);

  useEffect(() => {
    const expectedHash = routeHash(page);
    if (window.location.hash !== expectedHash) {
      window.history.replaceState({ page }, "", expectedHash);
    }
    rememberPage(page);
  }, []); // Canonicalize the initial URL without adding an artificial history entry.

  useEffect(() => {
    const syncFromLocation = () => {
      const nextPage = pageFromHash();
      if (nextPage) {
        rememberPage(nextPage);
        setPage(nextPage);
        return;
      }

      // Unknown hashes must not leave the URL and visible page out of sync.
      const fallback: PageKey = "dashboard";
      window.history.replaceState({ page: fallback }, "", routeHash(fallback));
      rememberPage(fallback);
      setPage(fallback);
    };

    window.addEventListener("hashchange", syncFromLocation);
    window.addEventListener("popstate", syncFromLocation);
    return () => {
      window.removeEventListener("hashchange", syncFromLocation);
      window.removeEventListener("popstate", syncFromLocation);
    };
  }, []);

  useEffect(() => {
    document.title = `${PAGE_TITLES[page].title} · GDSAgent`;
  }, [page]);

  return (
    <AppLayout current={page} onNavigate={navigate}>
      <PageErrorBoundary resetKey={page}>
        <Suspense fallback={<LoadingState label="页面加载中…" />}>
          {page === "dashboard" && <DashboardPage onNavigate={navigate} />}
          {page === "agent-run" && <TrainingAgentPage workspace="run" onNavigate={navigate} />}
          {page === "experiments" && <TrainingAgentPage workspace="results" onNavigate={navigate} />}
          {page === "benchmarks" && <TrainingAgentPage workspace="benchmark" onNavigate={navigate} />}
          {page === "trainer" && <TrainerPage />}
          {page === "eval-report" && <EvalReportPage />}
        </Suspense>
      </PageErrorBoundary>
    </AppLayout>
  );
}
