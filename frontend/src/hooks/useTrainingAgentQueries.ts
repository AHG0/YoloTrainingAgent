import { useCallback, useEffect, useRef } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";

import { datasetApi, trainerApi, trainingAgentApi } from "../api";
import { queryKeys } from "../lib/queryClient";
import type { TrainingJob } from "../types";
import type { TrainingAgentRun } from "../types/trainingAgent";
import { normalizeTrainingLogs } from "../lib/formatters";

export type TrainingAgentWorkspace = "run" | "results" | "benchmark";

function runIsActive(run: TrainingAgentRun | null | undefined): boolean {
  // ``executing`` is persisted between approval and job submission while the
  // control worker runs the execute phase; without polling here the run page
  // would stay frozen on "执行中" until a manual refresh.
  return run?.status === "planning"
    || run?.status === "executing"
    || run?.status === "submitted";
}

function jobIsActive(job: TrainingJob | null | undefined): boolean {
  return job?.status === "pending" || job?.status === "running";
}

function upsertRun(items: TrainingAgentRun[] | undefined, run: TrainingAgentRun): TrainingAgentRun[] {
  return [run, ...(items ?? []).filter((item) => item.run_id !== run.run_id)];
}

export function useTrainingAgentQueries(workspace: TrainingAgentWorkspace, selectedRunId: string | null) {
  const queryClient = useQueryClient();
  const previousJobStatusRef = useRef<string | null>(null);

  const runsQuery = useQuery({
    queryKey: queryKeys.trainingRuns(100),
    queryFn: () => trainingAgentApi.list(100),
    enabled: workspace !== "benchmark",
  });
  const runs = runsQuery.data ?? [];
  const selectedFromList = selectedRunId
    ? runs.find((item) => item.run_id === selectedRunId) ?? null
    : null;

  const runQuery = useQuery({
    queryKey: queryKeys.trainingRun(selectedRunId ?? "none"),
    queryFn: () => trainingAgentApi.get(selectedRunId!, true),
    enabled: Boolean(selectedRunId),
    placeholderData: selectedFromList ?? undefined,
    refetchInterval: (query) => {
      const run = query.state.data;
      return runIsActive(run) ? 5_000 : false;
    },
  });
  const selected = selectedRunId ? runQuery.data ?? selectedFromList : null;
  const jobId = selected?.job_id ?? null;

  useEffect(() => {
    if (!runQuery.data) return;
    queryClient.setQueryData<TrainingAgentRun[]>(
      queryKeys.trainingRuns(100),
      (items) => upsertRun(items, runQuery.data!),
    );
  }, [queryClient, runQuery.data]);

  const jobQuery = useQuery({
    queryKey: queryKeys.trainingJob(jobId ?? "none"),
    queryFn: () => trainerApi.getJob(jobId!),
    enabled: Boolean(jobId),
    refetchInterval: (query) => jobIsActive(query.state.data) ? 5_000 : false,
  });

  const logQuery = useQuery({
    queryKey: queryKeys.trainingJobLog(jobId ?? "none", 300),
    queryFn: () => trainerApi.getLog(jobId!, 300),
    enabled: Boolean(jobId),
    select: (value) => normalizeTrainingLogs(value.lines),
    refetchInterval: jobIsActive(jobQuery.data) ? 5_000 : false,
  });

  useEffect(() => {
    const currentStatus = jobQuery.data?.status ?? null;
    const previousStatus = previousJobStatusRef.current;
    previousJobStatusRef.current = currentStatus;
    if (!jobId || !previousStatus || !["pending", "running"].includes(previousStatus)) return;
    if (currentStatus && !["pending", "running"].includes(currentStatus)) {
      void queryClient.invalidateQueries({ queryKey: queryKeys.trainingJobLog(jobId, 300), exact: true });
    }
  }, [jobId, jobQuery.data?.status, queryClient]);

  const datasetsQuery = useQuery({
    queryKey: queryKeys.datasets,
    queryFn: () => datasetApi.list(),
    enabled: workspace !== "results",
    staleTime: 5 * 60_000,
  });
  const decisionSpaceQuery = useQuery({
    queryKey: queryKeys.trainingDecisionSpace,
    queryFn: trainingAgentApi.decisionSpace,
    enabled: workspace === "run",
    staleTime: 5 * 60_000,
  });
  const benchmarksQuery = useQuery({
    queryKey: queryKeys.trainingBenchmarks(50),
    queryFn: () => trainingAgentApi.benchmarks(50),
    enabled: workspace === "benchmark",
    refetchInterval: (query) => {
      const active = (query.state.data ?? []).some((item) => item.status === "planned"
        || item.status === "running"
        || ["queued", "running"].includes(item.summary.release_evaluation_status ?? ""));
      return active ? 5_000 : false;
    },
  });

  const cacheRun = useCallback((run: TrainingAgentRun) => {
    queryClient.setQueryData(queryKeys.trainingRun(run.run_id), run);
    queryClient.setQueryData<TrainingAgentRun[]>(
      queryKeys.trainingRuns(100),
      (items) => upsertRun(items, run),
    );
  }, [queryClient]);

  const cacheJob = useCallback((job: TrainingJob) => {
    queryClient.setQueryData(queryKeys.trainingJob(job.job_id), job);
  }, [queryClient]);

  const refreshRuns = useCallback(async () => {
    await runsQuery.refetch();
  }, [runsQuery.refetch]);

  const refreshSelected = useCallback(async () => {
    const results = await Promise.allSettled([
      selectedRunId ? runQuery.refetch({ throwOnError: true }) : Promise.resolve(),
      runsQuery.refetch({ throwOnError: true }),
      jobId ? jobQuery.refetch({ throwOnError: true }) : Promise.resolve(),
      jobId ? logQuery.refetch({ throwOnError: true }) : Promise.resolve(),
    ]);
    const failures = results.filter((result) => result.status === "rejected");
    if (failures.length) throw (failures[0] as PromiseRejectedResult).reason;
  }, [jobId, jobQuery.refetch, logQuery.refetch, runQuery.refetch, runsQuery.refetch, selectedRunId]);

  const loadError = runsQuery.error instanceof Error ? runsQuery.error.message : null;
  const liveErrors = [runQuery, jobQuery, logQuery].filter((query) => query.isError);
  const jobLoadError = liveErrors.length
    ? `${liveErrors.length} 项实时运行数据暂时无法刷新，正在保留已有内容并重试`
    : null;
  const resourceFailures = [datasetsQuery, decisionSpaceQuery].filter((query) => query.isError).length;

  return {
    runs,
    selected,
    job: jobQuery.data ?? null,
    logs: logQuery.data ?? [],
    datasets: datasetsQuery.data ?? [],
    decisionSpace: decisionSpaceQuery.data ?? null,
    benchmarks: benchmarksQuery.data ?? [],
    loadError,
    jobLoadError,
    resourceError: resourceFailures
      ? `${resourceFailures} 项训练配置数据加载失败，已保留上次成功快照`
      : null,
    benchmarkError: benchmarksQuery.error instanceof Error ? benchmarksQuery.error.message : null,
    refreshRuns,
    refreshSelected,
    refreshBenchmarks: async () => { await benchmarksQuery.refetch(); },
    cacheRun,
    cacheJob,
  };
}
