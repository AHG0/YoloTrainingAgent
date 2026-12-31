import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Alert, App as AntApp, Button } from "antd";

import { trainerApi, trainingAgentApi } from "../api";
import type { TrainingAgentRequest, TrainingAgentRun } from "../types/trainingAgent";
import type { PageKey } from "../navigation";
import { useTrainingRunSession } from "../hooks/useTrainingRunSession";
import { useTrainingAgentQueries, type TrainingAgentWorkspace } from "../hooks/useTrainingAgentQueries";
import { formatJson } from "../lib/formatters";
import { TrainingResultsWorkspace } from "../components/training-agent/TrainingResultsWorkspace";
import { TrainingValidationWorkspace } from "../components/training-agent/TrainingValidationWorkspace";
import { TrainingRunWorkspace } from "../components/training-agent/TrainingRunWorkspace";
export function TrainingAgentPage({ workspace, onNavigate }: {
  workspace: TrainingAgentWorkspace;
  onNavigate: (page: PageKey, options?: { runId?: string }) => void;
}) {
  const { message } = AntApp.useApp();
  const [searchParams, setSearchParams] = useSearchParams();
  // ?run=<run_id> deep-links a specific run so opening "运行详情" from a chat
  // conversation lands on that run and stays shareable across reloads.
  const runParam = searchParams.get("run");
  const [selectedRunId, setSelectedRunId] = useState<string | null>(runParam);
  const [submitting, setSubmitting] = useState(false);
  const [resuming, setResuming] = useState(false);
  const [deciding, setDeciding] = useState(false);
  const { state: runSession, dispatch: dispatchRunSession } = useTrainingRunSession();
  const liveStages = runSession.stages;
  const liveTools = runSession.tools;
  const liveOutput = runSession.output;
  const liveDecision = runSession.decision;
  const liveReasoning = runSession.reasoning;
  const submitError = runSession.submitError;
  const streamAbortRef = useRef<AbortController | null>(null);
  const {
    runs, selected, job, logs, datasets, decisionSpace, benchmarks,
    loadError, jobLoadError, resourceError, benchmarkError,
    refreshRuns, refreshSelected: refreshSelectedData, refreshBenchmarks,
    cacheRun, cacheJob,
  } = useTrainingAgentQueries(workspace, selectedRunId);

  useEffect(() => () => streamAbortRef.current?.abort(), []);

  const syncRunParam = (runId: string | null) => {
    const next = new URLSearchParams(searchParams);
    if (runId) next.set("run", runId);
    else next.delete("run");
    setSearchParams(next, { replace: true });
  };

  useEffect(() => {
    if (!runParam || runParam === selectedRunId) return;
    setSelectedRunId(runParam);
    dispatchRunSession({ type: "reset" });
  }, [runParam, selectedRunId, dispatchRunSession]);

  useEffect(() => {
    if (workspace === "results" && !selectedRunId && runs.length) {
      setSelectedRunId(runs[0].run_id);
    }
  }, [runs, selectedRunId, workspace]);

  const submit = async (values: TrainingAgentRequest) => {
    streamAbortRef.current?.abort();
    const streamController = new AbortController();
    streamAbortRef.current = streamController;
    setSubmitting(true);
    setSelectedRunId(null);
    syncRunParam(null);
    dispatchRunSession({ type: "reset" });
    try {
      const run = await trainingAgentApi.stream(values, {
        onConnected: () => dispatchRunSession({ type: "connected", text: "已连接训练服务，正在准备数据和决策环境..." }),
        onStage: (stage) => dispatchRunSession({ type: "stage", stage }),
        onToken: (token) => dispatchRunSession({ type: "token", token }),
        onTool: (tool) => {
          const result = tool.result ?? (tool.error ? { error: tool.error } : null);
          const detail = formatJson(result);
          dispatchRunSession({
            type: "tool",
            tool: { name: tool.name, outcome: tool.outcome, arguments: tool.arguments ?? {}, result },
            detail,
          });
        },
        onDecision: ({ plan }) => {
          dispatchRunSession({ type: "decision", plan });
        },
        onReasoning: (event) => {
          const item = { ...event, sources: event.sources ?? [], observations: event.observations ?? [] };
          dispatchRunSession({ type: "reasoning", event: item });
        },
      }, streamController.signal);
      cacheRun(run);
      setSelectedRunId(run.run_id);
      syncRunParam(run.run_id);
      if (run.status === "failed") {
        message.error(run.error ?? "自主训练执行失败");
        await refreshRuns();
        return;
      }
      if (run.status === "awaiting_approval") {
        message.info("训练方案已生成并通过校验，请在运行详情中审批后进入 execute 阶段");
      } else {
        message.success(values.mode === "execute" ? "训练任务已提交" : "训练方案已生成");
      }
      await refreshRuns();
    } catch (error) {
      const detail = error instanceof Error ? error.message : "自主训练执行失败";
      dispatchRunSession({ type: "submitError", error: detail });
      message.error(detail);
    } finally {
      if (streamAbortRef.current === streamController) streamAbortRef.current = null;
      setSubmitting(false);
    }
  };

  const refreshSelected = async () => {
    if (!selected) return;
    try {
      const refreshed = await trainingAgentApi.get(selected.run_id, true);
      cacheRun(refreshed);
      await refreshRuns();
    } catch (error) {
      message.error(error instanceof Error ? error.message : "运行状态刷新失败");
    }
  };

  const resumeSelected = async () => {
    if (!selected?.job_id || !job || job.status !== "failed") return;
    setResuming(true);
    try {
      const resumedJob = await trainerApi.resumeJob(selected.job_id);
      cacheJob(resumedJob);
      const refreshed = await trainingAgentApi.get(selected.run_id, true);
      cacheRun(refreshed);
      await refreshRuns();
      message.success(`已从第 ${Number(resumedJob.progress.epoch ?? 0)} 轮继续训练`);
    } catch (error) {
      message.error(error instanceof Error ? error.message : "断点恢复失败");
    } finally {
      setResuming(false);
    }
  };

  const decideSelected = async (decision: "approve" | "reject") => {
    if (!selected || deciding) return;
    setDeciding(true);
    try {
      const updated = await trainingAgentApi.decideApproval(selected.run_id, decision);
      cacheRun(updated);
      await refreshRuns();
      message.success(decision === "approve" ? "审批通过，已进入 execute 阶段" : "已拒绝进入 execute 阶段");
      if (decision === "approve") {
        window.setTimeout(() => { void refreshSelectedData(); }, 1_500);
      }
    } catch (error) {
      message.error(error instanceof Error ? error.message : "审批操作失败");
    } finally {
      setDeciding(false);
    }
  };

  const selectRun = (run: TrainingAgentRun) => {
    setSelectedRunId(run.run_id);
    syncRunParam(run.run_id);
    dispatchRunSession({ type: "reset" });
  };

  // A persisted "submitted" run is not necessarily still active. Once its
  // training job has reached a terminal state, it must not lock the form for
  // the next experiment.
  const selectedRunActive = selected?.status === "planning"
    || selected?.status === "executing"
    || (selected?.status === "submitted" && Boolean(job && ["pending", "running"].includes(job.status)));

  return (
    <div className="page training-agent-page">
      {loadError && <Alert type="warning" showIcon title="部分运行数据未刷新" description={loadError} action={<Button size="small" onClick={() => void refreshRuns()}>重试</Button>} />}
      {resourceError && <Alert type="warning" showIcon title="训练配置数据不完整" description={resourceError} />}

      {workspace === "run" ? (
        <TrainingRunWorkspace
          selected={selected}
          job={job}
          logs={logs}
          liveStages={liveStages}
          liveTools={liveTools}
          liveOutput={liveOutput}
          datasets={datasets}
          decisionSpace={decisionSpace}
          liveDecision={liveDecision}
          liveReasoning={liveReasoning}
          submitting={submitting}
          resuming={resuming}
          deciding={deciding}
          submitError={submitError}
          jobLoadError={jobLoadError}
          configLocked={submitting || selectedRunActive}
          onSubmit={submit}
          onRefresh={refreshSelected}
          onResume={resumeSelected}
          onDecide={(decision) => void decideSelected(decision)}
          onOpenResults={() => onNavigate("experiments", selected ? { runId: selected.run_id } : undefined)}
        />
      ) : workspace === "results" ? (
        <TrainingResultsWorkspace
          runs={runs}
          selected={selected}
          job={job}
          logs={logs}
          onSelect={selectRun}
          onRefresh={refreshSelectedData}
        />
      ) : <TrainingValidationWorkspace datasets={datasets} benchmarks={benchmarks} loadError={benchmarkError} onRefresh={refreshBenchmarks} />}
    </div>
  );
}
