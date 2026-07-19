import { QueryClient } from "@tanstack/react-query";

export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 15_000,
      gcTime: 10 * 60_000,
      retry: (failureCount, error) => {
        const status = (error as { status?: number } | null)?.status;
        if (status && status >= 400 && status < 500) return false;
        return failureCount < 2;
      },
      refetchOnWindowFocus: true,
      refetchOnReconnect: true,
    },
    mutations: { retry: false },
  },
});

export const queryKeys = {
  systemStatus: ["system", "status"] as const,
  trainingRuns: (limit = 100) => ["training-agent", "runs", limit] as const,
  trainingRun: (runId: string) => ["training-agent", "run", runId] as const,
  trainingDecisionSpace: ["training-agent", "decision-space"] as const,
  trainingBenchmarks: (limit = 50) => ["training-agent", "benchmarks", limit] as const,
  trainingJob: (jobId: string) => ["trainer", "job", jobId] as const,
  trainingJobLog: (jobId: string, maxLines = 300) => ["trainer", "job", jobId, "log", maxLines] as const,
  datasets: ["datasets"] as const,
};
