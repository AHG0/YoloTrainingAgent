import { lazy, Suspense, useEffect, useState } from "react";
import { AppLayout } from "./components/AppLayout";
import { LoadingState } from "./components/LoadingState";
import type { PageKey } from "./navigation";

const DashboardPage = lazy(() => import("./pages/DashboardPage").then((m) => ({ default: m.DashboardPage })));
const EvalReportPage = lazy(() => import("./pages/EvalReportPage").then((m) => ({ default: m.EvalReportPage })));
const TrainerPage = lazy(() => import("./pages/TrainerPage").then((m) => ({ default: m.TrainerPage })));
const TrainingAgentPage = lazy(() => import("./pages/TrainingAgentPage").then((m) => ({ default: m.TrainingAgentPage })));
const PAGE_STORAGE_KEY = "gdsagent.page";
const VALID_PAGES: PageKey[] = ["dashboard", "training-agent", "trainer", "eval-report"];
function initialPage(): PageKey { const stored = window.localStorage.getItem(PAGE_STORAGE_KEY) as PageKey | null; return stored && VALID_PAGES.includes(stored) ? stored : "dashboard"; }

export default function App() {
  const [page, setPage] = useState<PageKey>(initialPage);
  useEffect(() => { window.localStorage.setItem(PAGE_STORAGE_KEY, page); }, [page]);
  return <AppLayout current={page} onNavigate={setPage}><Suspense fallback={<LoadingState />}>
    {page === "dashboard" && <DashboardPage onNavigate={setPage} />}
    {page === "training-agent" && <TrainingAgentPage />}
    {page === "trainer" && <TrainerPage />}
    {page === "eval-report" && <EvalReportPage />}
  </Suspense></AppLayout>;
}
