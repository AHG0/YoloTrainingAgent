import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Alert, App as AntApp, Button, Collapse, Col, Descriptions, Empty, Form, Input,
  InputNumber, Progress, Row, Segmented, Select, Space, Statistic,
  Switch, Table, Tag, Typography,
} from "antd";
import {
  Activity, Bot, Box, BrainCircuit, CheckCircle2, ChevronDown, ChevronRight, CircleX, Clock3, Cpu, Database, FileChartColumn,
  Play, RefreshCw, RotateCcw, Settings2, TerminalSquare, Weight,
} from "lucide-react";

import { API_BASE_URL } from "../api/base";
import { datasetApi, trainerApi, trainingAgentApi } from "../api";
import type { BenchmarkStrategy, TrainingAgentRequest, TrainingAgentRun, TrainingBenchmark, TrainingDecisionSpace } from "../types/trainingAgent";
import type { DatasetVersion, TrainingJob } from "../types";
import type { PageKey } from "../navigation";
import { Card } from "../components/Card";
import { formatTime, normalizeTrainingLogs } from "./dashboardUtils";

const TASKS = ["person_detect", "water_leak", "sleep", "fall", "ppe", "custom"];
const TASK_LABELS: Record<string, string> = {
  person_detect: "人体检测",
  water_leak: "漏水检测",
  sleep: "睡岗检测",
  fall: "跌倒检测",
  ppe: "防护装备检测",
  custom: "自定义检测",
};
export type TrainingAgentWorkspace = "run" | "results" | "benchmark";
type ReasoningEvent = { node: string; summary: string; sources: string[]; observations: string[] };
type ToolEvent = { name: string; outcome: string; arguments: Record<string, unknown>; result: unknown };
type JobSnapshot = { jobId: string | null; job: TrainingJob | null; logs: string[] };

export function TrainingAgentPage({ workspace, onNavigate }: {
  workspace: TrainingAgentWorkspace;
  onNavigate: (page: PageKey) => void;
}) {
  const { message } = AntApp.useApp();
  const [runs, setRuns] = useState<TrainingAgentRun[]>([]);
  const [selected, setSelected] = useState<TrainingAgentRun | null>(null);
  const [jobSnapshot, setJobSnapshot] = useState<JobSnapshot>({ jobId: null, job: null, logs: [] });
  const [submitting, setSubmitting] = useState(false);
  const [resuming, setResuming] = useState(false);
  const [liveStages, setLiveStages] = useState<Array<{ key: string; label: string }>>([]);
  const [liveTools, setLiveTools] = useState<ToolEvent[]>([]);
  const [liveOutput, setLiveOutput] = useState("");
  const [datasets, setDatasets] = useState<DatasetVersion[]>([]);
  const [decisionSpace, setDecisionSpace] = useState<TrainingDecisionSpace | null>(null);
  const [benchmarks, setBenchmarks] = useState<TrainingBenchmark[]>([]);
  const [liveDecision, setLiveDecision] = useState<TrainingAgentRun["plan"] | null>(null);
  const [liveReasoning, setLiveReasoning] = useState<ReasoningEvent[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [resourceError, setResourceError] = useState<string | null>(null);
  const [benchmarkError, setBenchmarkError] = useState<string | null>(null);
  const [jobLoadError, setJobLoadError] = useState<string | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const submittingRef = useRef(false);
  const streamAbortRef = useRef<AbortController | null>(null);
  const runsRequestRef = useRef(0);
  const benchmarksRequestRef = useRef(0);

  useEffect(() => () => streamAbortRef.current?.abort(), []);

  const loadRuns = useCallback(async () => {
    const requestId = ++runsRequestRef.current;
    try {
      const items = await trainingAgentApi.list(100);
      if (requestId !== runsRequestRef.current) return;
      setRuns(items);
      setLoadError(null);
      setSelected((current) => {
        if (current) return items.find((item) => item.run_id === current.run_id) ?? current;
        return submittingRef.current ? null : items[0] ?? null;
      });
    } catch (error) {
      if (requestId !== runsRequestRef.current) return;
      setLoadError(error instanceof Error ? error.message : "自主训练记录加载失败");
    }
  }, []);
  const loadBenchmarks = useCallback(async () => {
    const requestId = ++benchmarksRequestRef.current;
    try {
      const items = await trainingAgentApi.benchmarks(50);
      if (requestId !== benchmarksRequestRef.current) return;
      setBenchmarks(items);
      setBenchmarkError(null);
    } catch (error) {
      if (requestId !== benchmarksRequestRef.current) return;
      setBenchmarkError(error instanceof Error ? error.message : "对照实验记录加载失败");
    }
  }, []);

  useEffect(() => {
    if (workspace !== "benchmark") void loadRuns();
    if (workspace === "benchmark") void loadBenchmarks();
    let cancelled = false;
    const datasetRequest = workspace === "results" ? Promise.resolve([] as DatasetVersion[]) : datasetApi.list();
    const decisionRequest = workspace === "run" ? trainingAgentApi.decisionSpace() : Promise.resolve(null);
    void Promise.allSettled([datasetRequest, decisionRequest]).then(([datasetResult, decisionResult]) => {
      if (cancelled) return;
      if (datasetResult.status === "fulfilled" && workspace !== "results") setDatasets(datasetResult.value);
      if (decisionResult.status === "fulfilled" && decisionResult.value) setDecisionSpace(decisionResult.value);
      const failures = [datasetResult, decisionResult].filter((item) => item.status === "rejected").length;
      setResourceError(failures ? `${failures} 项训练配置数据加载失败，已保留上次成功快照` : null);
    });
    return () => { cancelled = true; };
  }, [loadBenchmarks, loadRuns, workspace]);

  const hasActiveBenchmark = benchmarks.some((item) =>
    item.status === "planned"
    || item.status === "running"
    || ["queued", "running"].includes(item.summary.release_evaluation_status ?? ""),
  );
  useEffect(() => {
    if (!hasActiveBenchmark) return;
    const timer = window.setInterval(() => void loadBenchmarks(), 5_000);
    return () => window.clearInterval(timer);
  }, [hasActiveBenchmark, loadBenchmarks]);

  useEffect(() => {
    if (!selected?.job_id) {
      setJobSnapshot({ jobId: null, job: null, logs: [] });
      setJobLoadError(null);
      if (!selected || !isActive(selected.status)) return;
      let cancelled = false;
      let timer: number | null = null;
      const pollRun = async () => {
        try {
          const refreshed = await trainingAgentApi.get(selected.run_id, true);
          if (cancelled) return;
          setSelected((current) => current?.run_id === refreshed.run_id ? refreshed : current);
          setRuns((items) => items.map((item) => item.run_id === refreshed.run_id ? refreshed : item));
          setJobLoadError(null);
          if (isActive(refreshed.status) && !refreshed.job_id) timer = window.setTimeout(() => void pollRun(), 5_000);
        } catch (error) {
          if (cancelled) return;
          setJobLoadError(error instanceof Error ? error.message : "训练状态暂时无法刷新");
          timer = window.setTimeout(() => void pollRun(), 5_000);
        }
      };
      void pollRun();
      return () => {
        cancelled = true;
        if (timer != null) window.clearTimeout(timer);
      };
    }
    const jobId = selected.job_id;
    let cancelled = false;
    let polling = false;
    let timer: number | null = null;
    let knownRunStatus = selected.status;
    setJobSnapshot({ jobId, job: null, logs: [] });
    setJobLoadError(null);
    const loadJob = async (refreshRun: boolean) => {
      if (polling) return;
      polling = true;
      const [runResult, jobResult, logResult] = await Promise.allSettled([
        refreshRun ? trainingAgentApi.get(selected.run_id, true) : Promise.resolve(selected),
        trainerApi.getJob(jobId),
        trainerApi.getLog(jobId, 300),
      ]);
      polling = false;
      if (cancelled) return;
      if (runResult.status === "fulfilled") {
        knownRunStatus = runResult.value.status;
        setSelected((current) => current?.run_id === runResult.value.run_id ? runResult.value : current);
        setRuns((items) => items.map((item) => item.run_id === runResult.value.run_id ? runResult.value : item));
      }
      setJobSnapshot((current) => current.jobId !== jobId ? current : ({
        jobId,
        job: jobResult.status === "fulfilled" ? jobResult.value : current.job,
        logs: logResult.status === "fulfilled" ? normalizeTrainingLogs(logResult.value.lines) : current.logs,
      }));
      const failures = [runResult, jobResult, logResult].filter((item) => item.status === "rejected").length;
      setJobLoadError(failures ? `${failures} 项实时运行数据暂时无法刷新，正在保留已有内容并重试` : null);
      const jobStatus = jobResult.status === "fulfilled" ? jobResult.value.status : null;
      const shouldContinue = isActive(knownRunStatus)
        || failures > 0
        || jobStatus === "pending"
        || jobStatus === "running";
      if (shouldContinue && !cancelled) timer = window.setTimeout(() => void loadJob(true), 5_000);
    };
    void loadJob(false);
    return () => {
      cancelled = true;
      if (timer != null) window.clearTimeout(timer);
    };
  }, [selected?.run_id, selected?.job_id]);

  const job = selected?.job_id === jobSnapshot.jobId ? jobSnapshot.job : null;
  const logs = selected?.job_id === jobSnapshot.jobId ? jobSnapshot.logs : [];

  const submit = async (values: TrainingAgentRequest) => {
    streamAbortRef.current?.abort();
    const streamController = new AbortController();
    streamAbortRef.current = streamController;
    submittingRef.current = true;
    setSubmitting(true);
    setSubmitError(null);
    setSelected(null);
    setLiveStages([]);
    setLiveTools([]);
    setLiveOutput("");
    setLiveDecision(null);
    setLiveReasoning([]);
    setJobSnapshot({ jobId: null, job: null, logs: [] });
    setJobLoadError(null);
    try {
      const run = await trainingAgentApi.stream(values, {
        onConnected: () => setLiveOutput("已连接训练服务，正在准备数据和决策环境..."),
        onStage: (stage) => {
          setLiveStages((items) => [...items.filter((item) => item.key !== stage.key), stage]);
          setLiveOutput((current) => `${current}\n[阶段] ${stage.label}`.trim());
        },
        onToken: (token) => setLiveOutput((current) => current + token),
        onTool: (tool) => {
          const result = tool.result ?? (tool.error ? { error: tool.error } : null);
          const detail = formatJson(result);
          setLiveTools((items) => [...items, { name: tool.name, outcome: tool.outcome, arguments: tool.arguments ?? {}, result }]);
          setLiveOutput((current) => `${current}\n[执行] ${tool.name} · ${tool.outcome}\n${detail}`.trim());
        },
        onDecision: ({ plan }) => {
          setLiveDecision(plan);
          setLiveOutput((current) => `${current}\n[决策] 已生成并通过训练参数校验`.trim());
        },
        onReasoning: (event) => {
          const item = { ...event, sources: event.sources ?? [], observations: event.observations ?? [] };
          setLiveReasoning((items) => [...items, item]);
          setLiveOutput((current) => `${current}\n[分析] ${event.summary}`.trim());
        },
      }, streamController.signal);
      setSelected(run);
      if (run.status === "failed") {
        message.error(run.error ?? "自主训练执行失败");
        await loadRuns();
        return;
      }
      message.success(values.mode === "execute" ? "训练任务已提交" : "训练方案已生成");
      await loadRuns();
    } catch (error) {
      const detail = error instanceof Error ? error.message : "自主训练执行失败";
      setSubmitError(detail);
      message.error(detail);
    } finally {
      if (streamAbortRef.current === streamController) streamAbortRef.current = null;
      submittingRef.current = false;
      setSubmitting(false);
    }
  };

  const refreshSelected = async () => {
    if (!selected) return;
    try {
      const refreshed = await trainingAgentApi.get(selected.run_id, true);
      setSelected(refreshed);
      await loadRuns();
    } catch (error) {
      message.error(error instanceof Error ? error.message : "运行状态刷新失败");
    }
  };

  const resumeSelected = async () => {
    if (!selected?.job_id || !job || job.status !== "failed") return;
    setResuming(true);
    try {
      const resumedJob = await trainerApi.resumeJob(selected.job_id);
      setJobSnapshot((current) => ({ jobId: selected.job_id!, job: resumedJob, logs: current.jobId === selected.job_id ? current.logs : [] }));
      const refreshed = await trainingAgentApi.get(selected.run_id, true);
      setSelected(refreshed);
      await loadRuns();
      message.success(`已从第 ${Number(resumedJob.progress.epoch ?? 0)} 轮继续训练`);
    } catch (error) {
      message.error(error instanceof Error ? error.message : "断点恢复失败");
    } finally {
      setResuming(false);
    }
  };

  const selectRun = (run: TrainingAgentRun) => {
    setSelected(run);
    setLiveStages([]);
    setLiveTools([]);
    setLiveOutput("");
    setLiveDecision(null);
    setLiveReasoning([]);
    setSubmitError(null);
    setJobLoadError(null);
  };

  return (
    <div className="page training-agent-page">
      {loadError && <Alert type="warning" showIcon title="部分运行数据未刷新" description={loadError} action={<Button size="small" onClick={() => void loadRuns()}>重试</Button>} />}
      {resourceError && <Alert type="warning" showIcon title="训练配置数据不完整" description={resourceError} />}

      {workspace === "run" ? (
        <RunWorkspace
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
          submitError={submitError}
          jobLoadError={jobLoadError}
          configLocked={submitting || selected?.status === "planning" || selected?.status === "submitted"}
          onSubmit={submit}
          onRefresh={refreshSelected}
          onResume={resumeSelected}
          onOpenResults={() => onNavigate("experiments")}
        />
      ) : workspace === "results" ? (
        <ResultsWorkspace
          runs={runs}
          selected={selected}
          job={job}
          logs={logs}
          onSelect={selectRun}
          onRefresh={async () => { await loadRuns(); await refreshSelected(); }}
        />
      ) : <BenchmarkWorkspace datasets={datasets} benchmarks={benchmarks} loadError={benchmarkError} onRefresh={loadBenchmarks} />}
    </div>
  );
}

function RunWorkspace({ selected, job, logs, liveStages, liveTools, liveOutput, liveDecision, liveReasoning, datasets, decisionSpace, submitting, resuming, submitError, jobLoadError, configLocked, onSubmit, onRefresh, onResume, onOpenResults }: {
  selected: TrainingAgentRun | null;
  job: TrainingJob | null;
  logs: string[];
  liveStages: Array<{ key: string; label: string }>;
  liveTools: ToolEvent[];
  liveOutput: string;
  datasets: DatasetVersion[];
  decisionSpace: TrainingDecisionSpace | null;
  liveDecision: TrainingAgentRun["plan"] | null;
  liveReasoning: ReasoningEvent[];
  submitting: boolean;
  resuming: boolean;
  submitError: string | null;
  jobLoadError: string | null;
  configLocked: boolean;
  onSubmit: (values: TrainingAgentRequest) => Promise<void>;
  onRefresh: () => Promise<void>;
  onResume: () => Promise<void>;
  onOpenResults: () => void;
}) {
  const [form] = Form.useForm<TrainingAgentRequest>();
  const [configMode, setConfigMode] = useState<"quick" | "advanced">("quick");
  const toolCalls = selected?.tool_calls ?? [];
  const selectedTask = Form.useWatch("task", form) ?? "water_leak";
  const selectedMode = Form.useWatch("mode", form) ?? "plan";
  const selectedDatasetId = Form.useWatch("dataset_id", form);
  const maxEpochs = Form.useWatch(["constraints", "max_epochs"], form) ?? 20;
  const maxRounds = Form.useWatch(["experiment_budget", "max_rounds"], form) ?? 3;
  const totalEpochs = Form.useWatch(["experiment_budget", "max_total_epochs"], form) ?? maxEpochs * maxRounds;
  const maxGpuHours = Form.useWatch(["experiment_budget", "max_gpu_hours"], form) ?? 24;
  const taskDatasets = datasets.filter((item) => item.task === selectedTask);
  const developmentDatasets = taskDatasets.filter((item) => item.evaluation_role === "development" && item.is_holdout_locked);
  const releaseHoldouts = taskDatasets.filter((item) => item.evaluation_role === "release" && item.is_holdout_locked && item.blind && item.dataset_id !== selectedDatasetId);
  const datasetOptions = taskDatasets.filter((item) => item.purpose !== "holdout").map((item) => ({ label: `${item.dataset_id} · ${item.sample_count} 个样本`, value: item.dataset_id }));
  const developmentOptions = [
    ...taskDatasets.filter((item) => item.dataset_id === selectedDatasetId && item.purpose !== "holdout").map((item) => ({ label: `${item.dataset_id} · 内置验证集`, value: item.dataset_id })),
    ...developmentDatasets.map((item) => ({ label: `${item.dataset_id} · 独立开发验证集`, value: item.dataset_id })),
  ];
  const releaseOptions = releaseHoldouts.map((item) => ({ label: `${item.dataset_id} · 独立发布测试集`, value: item.dataset_id }));
  useEffect(() => {
    if (selected) form.setFieldsValue(selected.request);
  }, [form, selected?.run_id]);
  // Once the run has been persisted it is the complete source of truth. Live
  // SSE events only cover the initial planning/submission connection and would
  // otherwise hide later holdout/reviewer calls from the execution nodes.
  const activeEvents: ToolEvent[] = toolCalls.length ? toolCalls.map((item) => ({
    name: item.tool,
    outcome: item.outcome,
    arguments: item.arguments,
    result: item.result ?? parseLegacySummary(item.summary),
  })) : liveTools;
  const decision = selected?.plan ?? liveDecision;
  const reasoningEvents = liveReasoning.length ? liveReasoning : persistedReasoning(selected);
  const modelOutput = liveOutput || persistedModelOutput(selected);
  const submitWithUnifiedLimits = async (values: TrainingAgentRequest) => {
    const epochLimit = values.constraints.max_epochs;
    await onSubmit({
      ...values,
      campaign_id: `campaign_${crypto.randomUUID().replace(/-/g, "").slice(0, 12)}`,
      experiment_budget: {
        max_rounds: values.experiment_budget?.max_rounds ?? 3,
        max_total_epochs: values.experiment_budget?.max_total_epochs ?? Math.max(epochLimit * 3, epochLimit),
        max_gpu_hours: values.experiment_budget?.max_gpu_hours ?? 24,
        max_failed_rounds: values.experiment_budget?.max_failed_rounds ?? 2,
        no_improvement_patience: values.experiment_budget?.no_improvement_patience ?? 2,
        prune_regression_margin: values.experiment_budget?.prune_regression_margin ?? 0.15,
        min_improvement: values.experiment_budget?.min_improvement ?? 0.005,
        primary_metric: values.experiment_budget?.primary_metric ?? "map50_95",
        search_strategy: values.experiment_budget?.search_strategy ?? "hybrid",
      },
    });
  };
  const applyBudgetPreset = (value: string | number) => {
    const preset = {
      fast: { epochs: 10, rounds: 2, total: 20, gpu: 2 },
      balanced: { epochs: 20, rounds: 3, total: 60, gpu: 8 },
      thorough: { epochs: 50, rounds: 5, total: 250, gpu: 24 },
    }[String(value)];
    if (!preset) return;
    form.setFieldValue(["constraints", "max_epochs"], preset.epochs);
    form.setFieldValue(["experiment_budget", "max_rounds"], preset.rounds);
    form.setFieldValue(["experiment_budget", "max_total_epochs"], preset.total);
    form.setFieldValue(["experiment_budget", "max_gpu_hours"], preset.gpu);
  };

  return (
    <div className="training-run-workbench">
      <aside className="training-run-config">
        <Card title="训练配置" subtitle={configLocked ? "当前任务运行中，配置已冻结" : "常用参数优先，高级约束按需展开"} icon={<Settings2 size={17} />}>
          {decisionSpace && <Alert className="training-decision-space-alert" type="info" showIcon title={`自主决策范围 · v${decisionSpace.version}`} description={`系统会在已批准的数据集、初始权重和参数范围内选择方案，并应用 ${decisionSpace.safeguards.length} 项成本与安全保护。`} />}
          <div className="training-config-mode">
            <Segmented
              block
              value={configMode}
              disabled={configLocked}
              onChange={(value) => setConfigMode(value as "quick" | "advanced")}
              options={[{ value: "quick", label: "快速启动" }, { value: "advanced", label: "高级约束" }]}
            />
          </div>
          {configMode === "quick" && <div className="training-quick-settings">
            <Typography.Text type="secondary">系统自动选择合规的数据集、基线和模型；你只需设置目标与成本档位。</Typography.Text>
            <Segmented
              block
              defaultValue="balanced"
              disabled={configLocked}
              onChange={applyBudgetPreset}
              options={[{ value: "fast", label: "省时" }, { value: "balanced", label: "均衡" }, { value: "thorough", label: "充分" }]}
            />
          </div>}
          <Form form={form} layout="vertical" disabled={configLocked} onFinish={submitWithUnifiedLimits} initialValues={{
            task: "water_leak", objective: "在控制误报的同时提高召回率", mode: "plan",
            use_llm_planner: true,
            evaluation_protocol: "separated_v2",
            constraints: { max_epochs: 20, max_batch: 16, device: "auto", seed: 0 },
            experiment_budget: { max_rounds: 3, max_total_epochs: 150, max_gpu_hours: 24, max_failed_rounds: 2, no_improvement_patience: 2, prune_regression_margin: 0.15, min_improvement: 0.005, primary_metric: "map50_95", search_strategy: "hybrid" },
          }}>
            <Collapse className={configMode === "quick" ? "training-config-collapse--quick" : ""} ghost defaultActiveKey={["goal"]} items={[
              { key: "goal", label: <Space><Bot size={15} />任务目标</Space>, children: <>
                <Form.Item name="task" label="检测任务" rules={[{ required: true }]}><Select options={TASKS.map((value) => ({ value, label: TASK_LABELS[value] ?? value }))} /></Form.Item>
                <Form.Item name="objective" label="优化目标" rules={[{ required: true }]}><Input.TextArea rows={3} /></Form.Item>
                <Form.Item name="mode" label="运行模式"><Segmented block options={[{ value: "plan", label: "仅规划" }, { value: "execute", label: "规划并训练" }]} /></Form.Item>
              </> },
              { key: "data", label: <Space><Database size={15} />数据与隔离评估</Space>, children: <>
                <Form.Item name="dataset_id" label="训练数据集"><Select allowClear showSearch placeholder="留空由系统自动选择" options={datasetOptions} optionFilterProp="label" /></Form.Item>
                <Form.Item name="development_dataset_id" label="开发验证集" rules={[{ required: selectedMode === "execute" && configMode === "advanced", message: "请选择只用于调参的开发验证集" }]}><Select showSearch allowClear placeholder="执行模式用于多轮调参，不参与发布盲测" options={developmentOptions} optionFilterProp="label" /></Form.Item>
                <Form.Item name="release_holdout_dataset_id" label="独立发布测试集" rules={[{ required: selectedMode === "execute" && configMode === "advanced", message: "请选择独立发布测试集" }]}><Select showSearch allowClear placeholder="仅用于最终发布检查" options={releaseOptions} optionFilterProp="label" /></Form.Item>
                <Form.Item name="evaluation_protocol" hidden><Input /></Form.Item>
                {selectedMode === "execute" && (!developmentOptions.length || !releaseHoldouts.length) && <Alert type="warning" showIcon title="缺少独立评估数据" description="开发验证可以使用训练数据自带的验证集；发布测试集必须锁定并与训练数据隔离。系统还会检查重复图片，防止结果失真。" />}
                <Form.Item name="baseline_experiment_id" label="历史对照实验"><Input allowClear placeholder="留空自动选择最佳历史结果" /></Form.Item>
              </> },
              { key: "capacity", label: <Space><Cpu size={15} />模型、资源与实验预算</Space>, children: <>
                <Form.Item name={["constraints", "preferred_model"]} label="偏好模型"><Select allowClear placeholder="留空自动选择" options={[
                  { value: "yolo11n.pt", label: "YOLO11 Nano" },
                  { value: "yolo11s.pt", label: "YOLO11 Small" },
                  { value: "yolo11m.pt", label: "YOLO11 Medium" },
                  { value: "yolov8n.pt", label: "YOLOv8 Nano" },
                  { value: "yolov8s.pt", label: "YOLOv8 Small" },
                ]} /></Form.Item>
                <Row gutter={8}><Col xs={24} sm={12}><Form.Item name={["constraints", "max_epochs"]} label="单次训练轮数上限" extra="一次训练不能超过此值"><InputNumber min={1} max={500} style={{ width: "100%" }} /></Form.Item></Col><Col xs={24} sm={12}><Form.Item name={["constraints", "max_batch"]} label="每批图片上限" extra="用于限制显存占用"><InputNumber min={1} max={256} style={{ width: "100%" }} /></Form.Item></Col></Row>
                <Row gutter={8}><Col xs={24} sm={12}><Form.Item name={["experiment_budget", "max_rounds"]} label="最多实验次数" extra="每次评估后自动判断是否继续"><InputNumber min={1} max={20} style={{ width: "100%" }} /></Form.Item></Col><Col xs={24} sm={12}><Form.Item name={["experiment_budget", "max_total_epochs"]} label="累计训练轮数" extra="整个优化过程的训练成本上限"><InputNumber min={1} max={2000} style={{ width: "100%" }} /></Form.Item></Col></Row>
                <Row gutter={8}><Col xs={24} sm={12}><Form.Item name={["constraints", "device"]} label="设备"><Select options={[{ value: "auto" }, { value: "cpu" }, { value: "0", label: "CUDA 0" }]} /></Form.Item></Col><Col xs={24} sm={12}><Form.Item name={["constraints", "seed"]} label="随机种子"><InputNumber min={0} style={{ width: "100%" }} /></Form.Item></Col></Row>
                <Row gutter={8}><Col xs={24} sm={12}><Form.Item name={["experiment_budget", "primary_metric"]} label="主指标"><Select options={["map50_95", "map50", "precision", "recall", "f1"].map((value) => ({ value }))} /></Form.Item></Col><Col xs={24} sm={12}><Form.Item name={["experiment_budget", "min_improvement"]} label="最小提升"><InputNumber min={0} max={1} step={0.001} style={{ width: "100%" }} /></Form.Item></Col></Row>
                <Row gutter={8}><Col xs={24} sm={12}><Form.Item name={["experiment_budget", "max_gpu_hours"]} label="GPU 小时预算"><InputNumber min={0.1} max={10000} step={0.5} style={{ width: "100%" }} /></Form.Item></Col><Col xs={24} sm={12}><Form.Item name={["experiment_budget", "max_failed_rounds"]} label="失败轮次上限"><InputNumber min={0} max={20} style={{ width: "100%" }} /></Form.Item></Col></Row>
                <Row gutter={8}><Col xs={24} sm={12}><Form.Item name={["experiment_budget", "no_improvement_patience"]} label="无提升耐心轮数"><InputNumber min={1} max={20} style={{ width: "100%" }} /></Form.Item></Col><Col xs={24} sm={12}><Form.Item name={["experiment_budget", "prune_regression_margin"]} label="回退剪枝阈值"><InputNumber min={0} max={1} step={0.01} style={{ width: "100%" }} /></Form.Item></Col></Row>
                <Form.Item name={["experiment_budget", "search_strategy"]} label="优化方式"><Select options={[{ value: "hybrid", label: "自动组合（推荐）" }, { value: "llm_guided", label: "模型自主优化" }, { value: "optuna_tpe", label: "算法自动调优" }]} /></Form.Item>
              </> },
            ]} />
            <div className="training-agent-toggle-row"><Form.Item name="use_llm_planner" label="启用模型自主决策" valuePropName="checked"><Switch aria-label="启用模型自主决策" /></Form.Item></div>
            <div className="training-cost-preview">成本上限：最多 {maxRounds} 次实验 · {totalEpochs} 个 Epoch · {maxGpuHours} GPU 小时</div>
            <Button type="primary" htmlType="submit" loading={submitting} disabled={configLocked} icon={<Play size={15} />} block size="large">
              {configLocked && !submitting ? "自主训练运行中" : "开始自主训练"}
            </Button>
          </Form>
        </Card>
      </aside>

      <section className="training-run-main" aria-label="本次自主训练实时状态">
        <Card title="实时运行" subtitle="决策、执行步骤与训练状态" actions={<Space wrap>
          {job?.status === "failed" && job.progress.resume_available === true && <Button type="primary" icon={<RotateCcw size={14} />} loading={resuming} onClick={() => void onResume()}>断点恢复</Button>}
          <Button icon={<RefreshCw size={14} />} disabled={!selected} onClick={() => void onRefresh()}>刷新</Button>
          <Button disabled={!selected} onClick={onOpenResults}>查看完整结果</Button>
        </Space>}>
          {!selected && !submitting && !submitError && !liveOutput ? <Empty description="尚未开始自主训练" /> : (
            <Space orientation="vertical" size={16} style={{ width: "100%" }}>
              <RunHeader run={selected} job={job} submitting={submitting} />
              {submitError && <Alert type="error" showIcon title="自主训练启动失败" description={submitError} action={<Button size="small" onClick={() => form.submit()}>重试</Button>} />}
              {jobLoadError && <Alert type="warning" showIcon title="实时状态暂时不可用" description={jobLoadError} />}
              {selected?.error && <Alert type="error" showIcon title="运行失败" description={selected.error} />}
              {decision && <DecisionSummary plan={decision} run={selected} />}
              <ExecutionNodes key={selected?.run_id ?? "live-run"} stages={liveStages} tools={activeEvents} reasoning={reasoningEvents} plan={decision} analysis={selected?.analysis ?? null} job={job} runStatus={selected?.status ?? null} requestMode={selected?.request.mode ?? selectedMode} submitting={submitting} />
              <div><div className="training-agent-section-title"><Bot size={16} />决策过程</div><pre className="training-model-stream" role="status" aria-live="polite" aria-label="模型决策过程">{modelOutput || (submitting ? "正在连接模型..." : "开始运行后将在此显示决策过程和依据")}</pre></div>
              <div><div className="training-agent-section-title"><TerminalSquare size={16} />训练日志（北京时间）</div><pre className="training-agent-log" role="log" aria-live="polite" aria-label="YOLO 训练日志">{logs.length ? logs.join("\n") : job ? "训练任务已创建，等待日志..." : "训练提交后将在此实时刷新"}</pre></div>
            </Space>
          )}
        </Card>
      </section>
    </div>
  );
}

type BenchmarkFormValues = {
  task: string;
  dataset_id: string;
  development_dataset_id: string;
  release_holdout_dataset_id: string;
  primary_metric: string;
  strategies: BenchmarkStrategy[];
  seeds: string;
  epochs_per_trial: number;
  max_batch: number;
  max_gpu_hours: number;
  minimum_evidence_seeds: number;
  confidence_level: 0.95;
  require_paired_evidence_for_release: boolean;
  max_release_generalization_gap: number;
  minimum_release_recall: number;
};

function benchmarkNumber(value: number | null | undefined, signed = false) {
  if (value == null || !Number.isFinite(value)) return "-";
  return `${signed && value > 0 ? "+" : ""}${value.toFixed(4)}`;
}

function EvidenceStatusTag({ benchmark }: { benchmark: TrainingBenchmark }) {
  const evidence = benchmark.summary.statistical_evidence;
  const status = evidence?.status ?? (
    benchmark.status !== "completed"
      ? "incomplete"
      : benchmark.request.strategies.length < 2
        ? "agent_only"
        : "insufficient_paired_seeds"
  );
  const presentation = {
    decision_ready: { color: "green", label: "可决策" },
    insufficient_paired_seeds: { color: "orange", label: "样本不足" },
    agent_only: { color: "blue", label: "仅自主方案" },
    incomplete: { color: "default", label: "采集中" },
  }[status];
  return <Tag color={presentation.color} title={evidence?.limitations.join("；")}>{presentation.label}</Tag>;
}

function BenchmarkDetails({ benchmark }: { benchmark: TrainingBenchmark }) {
  const evidence = benchmark.summary.statistical_evidence;
  const fixedComparison = benchmark.summary.paired_comparisons?.fixed;
  const interval = fixedComparison?.confidence_interval_95;
  const release = benchmark.summary.release_evaluation;
  const confidence = interval?.lower == null || interval?.upper == null
    ? "样本不足"
    : `[${interval.lower.toFixed(4)}, ${interval.upper.toFixed(4)}]`;
  return <Space direction="vertical" size={12} style={{ width: "100%" }}>
    <Descriptions size="small" bordered column={{ xs: 1, md: 2, xl: 4 }}>
      <Descriptions.Item label="统计证据"><EvidenceStatusTag benchmark={benchmark} /></Descriptions.Item>
      <Descriptions.Item label="相对固定方案的结果区间（95%）">{confidence}</Descriptions.Item>
      <Descriptions.Item label="有效重复测试">{fixedComparison ? `${fixedComparison.paired_count}/${evidence?.minimum_paired_seeds ?? benchmark.request.minimum_evidence_seeds ?? 5}` : "-"}</Descriptions.Item>
      <Descriptions.Item label="平均提升">{benchmarkNumber(fixedComparison?.mean_delta, true)}</Descriptions.Item>
      <Descriptions.Item label="效果大小">{fixedComparison?.hedges_gz == null ? "-" : `Hedges g=${fixedComparison.hedges_gz.toFixed(3)}`}</Descriptions.Item>
      <Descriptions.Item label="成本效率变化">{benchmarkNumber(fixedComparison?.efficiency_lift, true)}</Descriptions.Item>
      <Descriptions.Item label="稳健性检查">{fixedComparison ? <Tag color={fixedComparison.robust_sensitivity_conclusion === "agent_superior" ? "green" : fixedComparison.robust_sensitivity_conclusion === "agent_inferior" ? "red" : "default"}>{fixedComparison.robust_sensitivity_conclusion === "agent_superior" ? "自主方案更优" : fixedComparison.robust_sensitivity_conclusion === "agent_inferior" ? "自主方案较弱" : "证据不足"}</Tag> : "-"}</Descriptions.Item>
      <Descriptions.Item label="发布候选"><Typography.Text copyable={Boolean(benchmark.summary.release_candidate_experiment_id)}>{benchmark.summary.release_candidate_experiment_id ?? "尚未产生"}</Typography.Text></Descriptions.Item>
      <Descriptions.Item label="发布测试状态"><StatusTag status={benchmark.summary.release_evaluation_status ?? "not_started"} /></Descriptions.Item>
      <Descriptions.Item label="泛化差距">{release ? benchmarkNumber(release.generalization_gap, true) : "-"}</Descriptions.Item>
      <Descriptions.Item label="发布决策">{release ? <StatusTag status={release.decision === "allow" ? "approved" : "rejected"} /> : "-"}</Descriptions.Item>
      <Descriptions.Item label="发布测试集隔离">{benchmark.summary.release_holdout_used_for_tuning === false ? <Tag color="green">未参与优化</Tag> : <Tag color="red">需检查</Tag>}</Descriptions.Item>
    </Descriptions>
    {benchmark.summary.release_evaluation_error && <Alert type="error" showIcon title="发布测试失败" description={benchmark.summary.release_evaluation_error} />}
    <Table rowKey="trial_id" size="small" pagination={false} dataSource={benchmark.trials} columns={[
      { title: "策略", dataIndex: "strategy" }, { title: "Seed", dataIndex: "seed", width: 70 },
      { title: "状态", dataIndex: "status", render: (value) => <StatusTag status={value} /> },
      { title: benchmark.request.primary_metric, dataIndex: "metric", render: (value) => value == null ? "-" : Number(value).toFixed(4) },
      { title: "GPU 时间", dataIndex: "elapsed_ms", render: (value) => `${(Number(value || 0) / 3_600_000).toFixed(3)} h` },
    ]} />
  </Space>;
}

function BenchmarkWorkspace({ datasets, benchmarks, loadError, onRefresh }: {
  datasets: DatasetVersion[];
  benchmarks: TrainingBenchmark[];
  loadError: string | null;
  onRefresh: () => Promise<void>;
}) {
  const { message } = AntApp.useApp();
  const [form] = Form.useForm<BenchmarkFormValues>();
  const [starting, setStarting] = useState(false);
  const [advancingId, setAdvancingId] = useState<string | null>(null);
  const [releaseId, setReleaseId] = useState<string | null>(null);
  const task = Form.useWatch("task", form) ?? "water_leak";
  const trainingDatasetId = Form.useWatch("dataset_id", form);
  const developmentDatasetId = Form.useWatch("development_dataset_id", form);
  const taskDatasets = datasets.filter((item) => item.task === task);
  const trainingOptions = taskDatasets.filter((item) => item.purpose !== "holdout").map((item) => ({ label: `${item.dataset_id} · ${item.sample_count}`, value: item.dataset_id }));
  const developmentOptions = taskDatasets
    .filter((item) => item.dataset_id === trainingDatasetId || (item.evaluation_role === "development" && item.is_holdout_locked))
    .map((item) => ({ label: `${item.dataset_id} · ${item.dataset_id === trainingDatasetId ? "内置 val" : "development"}`, value: item.dataset_id }));
  const releaseOptions = taskDatasets
    .filter((item) => item.evaluation_role === "release" && item.is_holdout_locked && item.blind && item.dataset_id !== trainingDatasetId && item.dataset_id !== developmentDatasetId)
    .map((item) => ({ label: `${item.dataset_id} · locked blind`, value: item.dataset_id }));
  useEffect(() => {
    form.setFieldsValue({ dataset_id: undefined, development_dataset_id: undefined, release_holdout_dataset_id: undefined });
  }, [form, task]);
  useEffect(() => {
    const currentDevelopment = form.getFieldValue("development_dataset_id");
    if (currentDevelopment && !developmentOptions.some((item) => item.value === currentDevelopment)) {
      form.setFieldsValue({ development_dataset_id: undefined, release_holdout_dataset_id: undefined });
    }
  }, [developmentOptions, form]);
  useEffect(() => {
    const currentRelease = form.getFieldValue("release_holdout_dataset_id");
    if (currentRelease && !releaseOptions.some((item) => item.value === currentRelease)) {
      form.setFieldValue("release_holdout_dataset_id", undefined);
    }
  }, [form, releaseOptions]);
  const start = async (values: BenchmarkFormValues) => {
    setStarting(true);
    try {
      const seeds = [...new Set(values.seeds.split(/[,，\s]+/).filter(Boolean).map(Number))];
      if (!seeds.length || seeds.some((value) => !Number.isInteger(value) || value < 0)) throw new Error("随机种子格式不正确");
      if (seeds.length < values.minimum_evidence_seeds) throw new Error(`至少需要 ${values.minimum_evidence_seeds} 个配对随机种子才能形成发布级证据`);
      const created = await trainingAgentApi.createBenchmark({ ...values, seeds });
      await trainingAgentApi.advanceBenchmark(created.benchmark_id);
      await onRefresh();
      message.success("对照实验已创建，第一项真实训练已提交");
    } catch (error) {
      message.error(error instanceof Error ? error.message : "创建对照实验失败");
    } finally {
      setStarting(false);
    }
  };
  const advance = async (benchmarkId: string) => {
    setAdvancingId(benchmarkId);
    try {
      await trainingAgentApi.advanceBenchmark(benchmarkId);
      await onRefresh();
    } catch (error) {
      message.error(error instanceof Error ? error.message : "推进对照实验失败");
    } finally {
      setAdvancingId(null);
    }
  };
  const evaluateRelease = async (benchmarkId: string) => {
    setReleaseId(benchmarkId);
    try {
      await trainingAgentApi.evaluateBenchmarkRelease(benchmarkId);
      await onRefresh();
      message.success("候选模型已进入独立发布测试队列");
    } catch (error) {
      message.error(error instanceof Error ? error.message : "发布测试提交失败");
    } finally {
      setReleaseId(null);
    }
  };
  return <Row gutter={[16, 16]} align="stretch" className="training-equal-card-row">
    <Col xs={24} xl={8}>
      <Card title="对照实验设置" subtitle="用相同数据和训练成本比较自主方案、固定方案与自动调优方案">
        <Alert type="info" showIcon title="发布测试集不会参与优化" description="所有方案只使用开发验证集；选出最佳候选后，才进行一次独立发布测试。" />
        <Form form={form} layout="vertical" onFinish={start} initialValues={{ task: "water_leak", primary_metric: "map50_95", strategies: ["agent", "fixed", "optuna_tpe"], seeds: "0,1,2,3,4", epochs_per_trial: 10, max_batch: 16, max_gpu_hours: 24, minimum_evidence_seeds: 5, confidence_level: 0.95, require_paired_evidence_for_release: true, max_release_generalization_gap: 0.05, minimum_release_recall: 0.3 }}>
          <Form.Item name="task" label="任务" rules={[{ required: true }]}><Select options={TASKS.map((value) => ({ value, label: TASK_LABELS[value] ?? value }))} /></Form.Item>
          <Form.Item name="dataset_id" label="训练数据集" rules={[{ required: true }]}><Select options={trainingOptions} /></Form.Item>
          <Form.Item name="development_dataset_id" label="开发验证集" rules={[{ required: true }, { validator: (_, value) => !value || developmentOptions.some((item) => item.value === value) ? Promise.resolve() : Promise.reject(new Error("开发验证集不在当前任务的允许范围内")) }]}><Select options={developmentOptions} /></Form.Item>
        <Form.Item name="release_holdout_dataset_id" label="独立发布测试集" rules={[{ required: true }, { validator: (_, value) => !value || releaseOptions.some((item) => item.value === value) ? Promise.resolve() : Promise.reject(new Error("发布测试集必须锁定并与开发数据隔离")) }]}><Select options={releaseOptions} /></Form.Item>
        <Form.Item name="strategies" label="对照方案" rules={[{ required: true, type: "array", min: 2, message: "至少选择两种方案才能形成对照" }]}><Select mode="multiple" options={[{ value: "agent", label: "自主决策" }, { value: "fixed", label: "固定参数" }, { value: "optuna_tpe", label: "自动调优" }]} /></Form.Item>
        <Form.Item name="seeds" label="重复测试编号" extra="逗号分隔；每种方案使用相同编号，默认重复五次以降低偶然波动"><Input /></Form.Item>
        <Form.Item name="minimum_evidence_seeds" label="发布前最少重复次数"><InputNumber min={3} max={20} style={{ width: "100%" }} /></Form.Item>
          <Form.Item name="confidence_level" hidden><InputNumber /></Form.Item>
          <Form.Item name="require_paired_evidence_for_release" valuePropName="checked" hidden><Switch /></Form.Item>
        <Row gutter={8}><Col span={12}><Form.Item name="epochs_per_trial" label="每次训练轮数"><InputNumber min={1} max={500} style={{ width: "100%" }} /></Form.Item></Col><Col span={12}><Form.Item name="max_batch" label="每批图片上限"><InputNumber min={1} max={256} style={{ width: "100%" }} /></Form.Item></Col></Row>
          <Row gutter={8}><Col span={12}><Form.Item name="max_release_generalization_gap" label="最大泛化差距"><InputNumber min={0} max={1} step={0.01} style={{ width: "100%" }} /></Form.Item></Col><Col span={12}><Form.Item name="minimum_release_recall" label="发布最低 Recall"><InputNumber min={0} max={1} step={0.05} style={{ width: "100%" }} /></Form.Item></Col></Row>
          <Form.Item name="max_gpu_hours" label="总 GPU 小时预算"><InputNumber min={0.1} max={10000} step={0.5} style={{ width: "100%" }} /></Form.Item>
        <Button type="primary" htmlType="submit" loading={starting} block disabled={!developmentOptions.length || !releaseOptions.length}>开始对照实验</Button>
        </Form>
      </Card>
    </Col>
    <Col xs={24} xl={16}>
      <Card title="对照结果" actions={<Button icon={<RefreshCw size={14} />} onClick={() => void onRefresh()}>刷新</Button>}>
        {loadError && <Alert className="training-benchmark-alert" type="warning" showIcon title="对照实验状态未刷新" description={loadError} action={<Button size="small" onClick={() => void onRefresh()}>重试</Button>} />}
        <Table rowKey="benchmark_id" dataSource={benchmarks} pagination={{ pageSize: 8 }} expandable={{ expandedRowRender: (benchmark) => <BenchmarkDetails benchmark={benchmark} /> }} columns={[
          { title: "对照编号", dataIndex: "benchmark_id", render: (value) => <Typography.Text copyable>{value}</Typography.Text> },
          { title: "状态", dataIndex: "status", width: 120, render: (value) => <StatusTag status={value} /> },
          { title: "进度", width: 110, render: (_, item) => `${item.trials.filter((trial) => ["succeeded", "failed", "pruned"].includes(trial.status)).length}/${item.trials.length}` },
          { title: "证据等级", width: 135, render: (_, item) => <EvidenceStatusTag benchmark={item} /> },
          { title: "发布测试", width: 120, render: (_, item) => <StatusTag status={item.summary.release_evaluation_status ?? "not_started"} /> },
          { title: "自主方案均值", width: 115, render: (_, item) => benchmarkNumber(item.summary.by_strategy?.agent?.mean) },
          { title: "固定均值", width: 105, render: (_, item) => benchmarkNumber(item.summary.by_strategy?.fixed?.mean) },
          { title: "自动调优均值", width: 115, render: (_, item) => benchmarkNumber(item.summary.by_strategy?.optuna_tpe?.mean) },
          { title: "自主方案提升", width: 115, render: (_, item) => benchmarkNumber(item.summary.agent_lift_vs_fixed, true) },
          { title: "操作", width: 180, fixed: "right", render: (_, item) => {
            const releaseStatus = item.summary.release_evaluation_status ?? "not_started";
            const releaseTerminal = ["queued", "running", "succeeded", "rejected"].includes(releaseStatus);
            return <Space size={6}>
              <Button size="small" loading={advancingId === item.benchmark_id} disabled={advancingId !== null || ["completed", "failed", "budget_exhausted"].includes(item.status)} onClick={() => void advance(item.benchmark_id)}>推进</Button>
              <Button size="small" type="primary" loading={releaseId === item.benchmark_id} title={item.summary.release_gate_eligible ? "对冻结候选执行一次独立发布测试" : "重复测试证据不足，暂不可发布测试"} disabled={releaseId !== null || item.status !== "completed" || !item.summary.release_gate_eligible || releaseTerminal} onClick={() => void evaluateRelease(item.benchmark_id)}>发布测试</Button>
            </Space>;
          } },
        ]} locale={{ emptyText: "暂无对照记录，请先创建一组对照实验" }} scroll={{ x: 1400 }} />
      </Card>
    </Col>
  </Row>;
}

function ResultsWorkspace({ runs, selected, job, logs, onSelect, onRefresh }: {
  runs: TrainingAgentRun[];
  selected: TrainingAgentRun | null;
  job: TrainingJob | null;
  logs: string[];
  onSelect: (run: TrainingAgentRun) => void;
  onRefresh: () => Promise<void>;
}) {
  const [statusFilter, setStatusFilter] = useState("all");
  const filtered = useMemo(
    () => runs.filter((run) => statusFilter === "all" || normalizedRunStatus(run.status) === statusFilter),
    [runs, statusFilter],
  );
  const metrics = selected?.analysis?.normalized_metrics ?? job?.result_metrics ?? {};

  return (
    <Row gutter={[16, 16]} align="top">
      <Col xs={24} xl={8}>
        <Card title="执行历史" actions={<Button icon={<RefreshCw size={14} />} onClick={() => void onRefresh()}>刷新</Button>}>
          <Segmented value={statusFilter} onChange={setStatusFilter} block options={[
            { value: "all", label: `全部 ${runs.length}` },
            { value: "succeed", label: "成功" },
            { value: "failed", label: "失败" },
            { value: "running", label: "运行中" },
          ]} />
          <div className="training-agent-history" role="list" aria-label="Agent 执行历史">
            {!filtered.length && <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无执行记录" />}
            {filtered.map((run) => <div key={run.run_id} role="listitem">
              <button
                type="button"
                className={`training-agent-history__item${selected?.run_id === run.run_id ? " is-selected" : ""}`}
                aria-current={selected?.run_id === run.run_id ? "true" : undefined}
                aria-label={`查看 ${run.request.task} 运行 ${run.run_id}`}
                onClick={() => onSelect(run)}
              >
                <span className="training-agent-history__status"><RunStatusIcon status={run.status} /></span>
                <span className="training-agent-history__content">
                  <span className="training-agent-history__title"><Typography.Text strong>{run.request.task}</Typography.Text><StatusTag status={run.status} />{experimentDecision(run) === "reject" && <Tag color="red">候选拒绝</Tag>}</span>
                  <Typography.Text type="secondary">{run.plan?.dataset.dataset_id ?? "未选择数据集"}</Typography.Text>
                  <Typography.Text type="secondary">{formatDate(run.created_at)}</Typography.Text>
                </span>
              </button>
            </div>)}
          </div>
        </Card>
      </Col>

      <Col xs={24} xl={16}>
        {!selected ? <Card><Empty description="选择一条执行历史查看结果" /></Card> : <Space orientation="vertical" size={16} style={{ width: "100%" }}>
          <Card title="运行结果" actions={<Space><StatusTag status={selected.status} />{experimentDecision(selected) === "reject" && <Tag color="red">候选拒绝</Tag>}<Typography.Text code>{selected.run_id}</Typography.Text></Space>}>
            {selected.error && <Alert type="error" showIcon title={selected.error} />}
            <Descriptions size="small" bordered column={{ xs: 1, md: 2 }}>
              <Descriptions.Item label="训练任务">{selected.job_id ?? "仅规划，未训练"}</Descriptions.Item>
              <Descriptions.Item label="数据集版本">{selected.plan?.dataset.dataset_id ?? "-"}</Descriptions.Item>
              <Descriptions.Item label="YOLO 权重">{String(selected.plan?.hyper_params.base_weights ?? "-")}</Descriptions.Item>
              <Descriptions.Item label="模型名称">{selected.plan?.model_name ?? "-"}</Descriptions.Item>
              <Descriptions.Item label="决策方式">{plannerLabel(selected.plan?.planner)}</Descriptions.Item>
              <Descriptions.Item label="更新时间">{formatDate(selected.updated_at)}</Descriptions.Item>
            </Descriptions>
          </Card>

          <Card title="训练指标">
            {Object.keys(metrics).length === 0 ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无训练指标" /> : <div className="training-agent-metrics">
              {Object.entries(metrics).map(([key, value]) => <Statistic key={key} title={metricLabel(key)} value={Number(value)} precision={4} />)}
            </div>}
            {selected.analysis && <Alert
              className="mt-16"
              type={selected.analysis.ready_for_review ? "success" : "warning"}
              showIcon
              title={selected.analysis.headline}
              description={<AnalysisDetails run={selected} />}
            />}
          </Card>

          <Card title="模型权重与训练产物">
            {!job ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="该记录没有关联训练产物" /> : <div className="training-agent-artifacts">
              <ArtifactRow jobId={job.job_id} kind="weights" icon={<Weight size={17} />} title="模型权重" path={job.weights_path} download />
              <ArtifactRow jobId={job.job_id} kind="manifest" icon={<Box size={17} />} title="产物目录" path={job.artifact_uri} />
              <ArtifactRow jobId={job.job_id} kind="metrics" icon={<FileChartColumn size={17} />} title="指标文件" path={job.metrics_path} />
              <ArtifactRow jobId={job.job_id} kind="log" icon={<TerminalSquare size={17} />} title="训练日志" path={job.log_path} />
            </div>}
          </Card>

          <Card title="执行记录与审计">
            <Table
              size="small"
              pagination={false}
              rowKey="_rowKey"
              dataSource={selected.tool_calls.map((call, index) => ({ ...call, _rowKey: `${index}-${call.tool}` }))}
              locale={{ emptyText: "该运行没有执行记录" }}
              columns={[
                { title: "执行步骤", dataIndex: "tool", width: 210 },
                { title: "状态", dataIndex: "outcome", width: 90, render: (value) => <Tag color={value === "succeeded" ? "green" : value === "skipped" ? "gold" : "red"}>{outcomeLabel(value)}</Tag> },
                { title: "执行摘要", dataIndex: "summary", ellipsis: true },
              ]}
            />
          </Card>

          {logs.length > 0 && <Card title="完整训练日志"><pre className="training-agent-log training-agent-log--large">{logs.join("\n")}</pre></Card>}
        </Space>}
      </Col>
    </Row>
  );
}

function RunHeader({ run, job, submitting }: { run: TrainingAgentRun | null; job: TrainingJob | null; submitting: boolean }) {
  const status = run?.status ?? (submitting ? "planning" : "idle");
  return <div className="training-agent-run-header">
    <div className="training-agent-run-icon"><Bot size={24} /></div>
    <div><Typography.Title level={4}>{status === "planning" ? "正在生成训练方案" : run?.plan?.model_name ?? "自主训练"}</Typography.Title><Typography.Text type="secondary">{run?.run_id ?? "正在检查数据集和运行环境"}</Typography.Text></div>
    <div className="training-agent-run-status"><StatusTag status={status} /></div>
  </div>;
}

function DecisionSummary({ plan, run }: { plan: NonNullable<TrainingAgentRun["plan"]>; run: TrainingAgentRun | null }) {
  return <div className="training-agent-plan-grid">
    <DecisionFact label="数据集版本" value={plan.dataset.dataset_id} />
    <DecisionFact label="基础权重" value={String(plan.hyper_params.base_weights ?? "-")} />
    <DecisionFact label="训练轮数" value={String(plan.hyper_params.epochs ?? 0)} />
    <DecisionFact label="每批图片数" value={String(plan.hyper_params.batch ?? 0)} />
    <DecisionFact label="历史对照" value={run?.request.baseline_experiment_id ?? autoBaselineId(run) ?? "自动最佳"} />
    <DecisionFact label="开发验证集" value={run?.request.development_dataset_id ?? run?.request.holdout_dataset_id ?? autoHoldoutId(run) ?? "自动选择"} />
    <DecisionFact label="独立发布测试集" value={run?.request.release_holdout_dataset_id ?? autoReleaseHoldoutId(run) ?? "最终发布检查时使用"} />
  </div>;
}

function DecisionFact({ label, value }: { label: string; value: string }) {
  return <div className="training-decision-fact"><span>{label}</span><strong title={value}>{value}</strong></div>;
}

function ExecutionNodes({ stages, tools, reasoning, plan, analysis, job, runStatus, requestMode, submitting }: {
  stages: Array<{ key: string; label: string }>;
  tools: ToolEvent[];
  reasoning: ReasoningEvent[];
  plan: TrainingAgentRun["plan"] | null;
  analysis: TrainingAgentRun["analysis"] | null;
  job: TrainingJob | null;
  runStatus: TrainingAgentRun["status"] | null;
  requestMode: TrainingAgentRequest["mode"];
  submitting: boolean;
}) {
  const [expandedNodes, setExpandedNodes] = useState<Set<string>>(() => new Set(["training"]));
  const toggleNode = (key: string) => {
    setExpandedNodes((current) => {
      const next = new Set(current);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };
  const definitions = [
    { key: "data", label: "数据集审计", names: ["list_dataset_versions", "list_datasets", "inspect_dataset"] },
    { key: "context", label: "环境与历史", names: ["inspect_training_runtime", "list_training_history", "inspect_runtime_and_plan_hyperparameters"] },
    { key: "decision", label: "方案决策与检查", names: ["training_agent", "training_agent_protocol", "training_agent_protocol_recovery", "rank_training_candidate", "validate_benchmark_candidate", "finalize_training_plan"] },
    { key: "submit", label: "训练提交", names: ["export_yolo_dataset", "submit_yolo_training"] },
    { key: "training", label: "YOLO 训练", names: [] },
    { key: "holdout", label: "隔离验证集评估", names: ["evaluate_locked_holdout", "retry_development_evaluation", "prune_experiment_candidate"] },
    { key: "review", label: "指标与结果分析", names: ["result_reviewer_protocol", "result_reviewer_protocol_recovery", "inspect_training_result", "analyze_training_result", "finalize_training_analysis", "deterministic_training_analysis", "finalize_experiment_analysis", "launch_next_experiment_round", "repair_result_review"] },
  ];
  const hasFailure = (items: typeof tools) => items.some((item) => isFailureOutcome(item.outcome));
  const toolSucceeded = (name: string) => tools.some((item) => item.name === name && isSuccessOutcome(item.outcome));
  const hasPlan = plan != null;
  const hasSubmittedJob = job != null || toolSucceeded("submit_yolo_training");
  const workflowCompleted = runStatus === "completed" && analysis?.status === "succeeded";
  const rawCompleted = definitions.map((node) => {
    // A validated plan is downstream proof that the mandatory discovery and
    // constraint checks finished, including legacy records whose read-only
    // tool details were not persisted.
    if (node.key === "data") return hasPlan || toolSucceeded("list_dataset_versions") || toolSucceeded("inspect_dataset");
    if (node.key === "context") return hasPlan || (toolSucceeded("inspect_training_runtime") && toolSucceeded("list_training_history")) || toolSucceeded("inspect_runtime_and_plan_hyperparameters");
    if (node.key === "decision") return hasPlan;
    if (node.key === "submit") return hasSubmittedJob;
    if (node.key === "training") return job?.status === "succeeded";
    if (node.key === "holdout") return workflowCompleted || toolSucceeded("evaluate_locked_holdout");
    if (node.key === "review") return workflowCompleted;
    return false;
  });
  const skipped = definitions.map((node) => requestMode === "plan" && hasPlan && ["submit", "training", "holdout", "review"].includes(node.key));
  const completed = rawCompleted.map((done, index) => done && rawCompleted.slice(0, index).every((previous, previousIndex) => previous || skipped[previousIndex]));
  const activeIndex = definitions.findIndex((_node, index) => !completed[index] && !skipped[index]);
  const workflowActive = submitting || runStatus === "planning" || runStatus === "submitted" || Boolean(job && ["pending", "running"].includes(job.status));
  return <div>
    <div className="training-agent-section-title"><BrainCircuit size={16} />执行节点</div>
    <div className="training-node-flow">
      {definitions.map((node, index) => {
        const nodeTools = tools.filter((item) => node.names.includes(item.name));
        const nodeReasoning = reasoning.filter((item) => item.node === node.key);
        const isTraining = node.key === "training";
        const isDone = completed[index];
        const isSkipped = skipped[index];
        // Protocol misses may be followed by a successful bounded recovery.
        // A phase is failed only when no downstream completion evidence exists.
        const isFailed = !isDone && !isSkipped && (isTraining ? isFailureOutcome(job?.status) : hasFailure(nodeTools) || (runStatus === "failed" && index === activeIndex));
        const isRunning = !isDone && !isSkipped && !isFailed && index === activeIndex && workflowActive;
        const isExpanded = expandedNodes.has(node.key);
        const state = isFailed ? "failed" : isDone ? "done" : isRunning ? "running" : isSkipped ? "skipped" : "pending";
        const stateLabel = isFailed ? "失败" : isDone ? "完成" : isRunning ? "执行中" : isSkipped ? "未执行" : "等待";
        const detailsId = `training-node-${node.key}-details`;
        return <div key={node.key} className={`training-node is-${state}`} aria-label={`${node.label}：${stateLabel}`}>
          <div className="training-node__rail"><span>{isDone ? "✓" : isSkipped ? "—" : index + 1}</span></div>
          <div className="training-node__content">
            <div className="training-node__title"><strong>{node.label}</strong><Tag color={isFailed ? "red" : isDone ? "green" : isRunning ? "blue" : "default"}>{stateLabel}</Tag></div>
            {isTraining && job && <div className="training-node__job"><Progress aria-label={`训练进度 ${trainingProgress(job)}%`} percent={trainingProgress(job)} size="small" status={isFailureOutcome(job.status) ? "exception" : job.status === "succeeded" ? "success" : "active"} /><span>{trainingProgressLabel(job)} · {executionBackendLabel(job.execution_backend)}</span></div>}
            <Button className="training-node__expand" type="text" size="small" title={isExpanded ? "收起节点详情" : "展开节点详情"} aria-label={`${isExpanded ? "收起" : "展开"}${node.label}详情`} aria-expanded={isExpanded} aria-controls={detailsId} icon={isExpanded ? <ChevronDown size={15} /> : <ChevronRight size={15} />} onClick={() => toggleNode(node.key)}>{isExpanded ? "收起" : "展开"}</Button>
            {isExpanded && <div id={detailsId} className="training-node__details">
            {nodeTools.map((tool, toolIndex) => <div key={`${tool.name}-${toolIndex}`} className="training-node__tool"><div><Activity size={13} /><strong>{tool.name}</strong><Tag color={isFailureOutcome(tool.outcome) ? "red" : tool.outcome === "skipped" ? "gold" : isSuccessOutcome(tool.outcome) ? "green" : "blue"}>{outcomeLabel(tool.outcome)}</Tag></div><span className="training-node__json-label">输入参数</span><pre>{formatJson(tool.arguments)}</pre><span className="training-node__json-label">执行结果</span><pre>{formatJson(tool.result)}</pre></div>)}
            {isTraining && job?.effective_train_args && Object.keys(job.effective_train_args).length > 0 && <div className="training-node__tool"><div><Activity size={13} /><strong>最终生效训练参数</strong><Tag color="blue">已生效</Tag></div><pre>{formatJson(job.effective_train_args)}</pre></div>}
            {nodeReasoning.map((item, reasonIndex) => <div key={`${node.key}-reason-${reasonIndex}`} className="training-node__reasoning"><strong>决策分析</strong><p>{item.summary}</p>{item.sources.length > 0 && <><span>查看来源</span><ul>{item.sources.map((source) => <li key={source}><code>{source}</code></li>)}</ul></>}{item.observations.length > 0 && <><span>关键事实</span><ul>{item.observations.map((fact) => <li key={fact}>{fact}</li>)}</ul></>}</div>)}
            {node.key === "decision" && plan && <div className="training-node__decision"><strong>最终参数</strong><p>{plan.dataset.dataset_id} · {String(plan.hyper_params.base_weights)} · 训练 {String(plan.hyper_params.epochs)} 轮 · 每批 {String(plan.hyper_params.batch)} 张</p><p>{plan.planner_rationale}</p></div>}
            {node.key === "review" && analysis && <div className="training-node__decision"><strong>分析结论</strong><p>{analysis.headline}</p><p>{analysis.ready_for_review ? "已达到评审条件" : "尚未达到评审条件"}</p></div>}
            {!nodeTools.length && !isTraining && isRunning && <span className="training-agent-muted">{stages[stages.length - 1]?.label ?? "等待系统执行下一步"}</span>}
            {!nodeTools.length && !isTraining && isDone && <span className="training-agent-muted">已由后续结果确认完成；该历史记录没有保留此步骤的详细内容。</span>}
            {isSkipped && <span className="training-agent-muted">当前为仅规划模式，不会提交或执行真实训练。</span>}
            </div>}
          </div>
        </div>;
      })}
    </div>
  </div>;
}

function AnalysisDetails({ run }: { run: TrainingAgentRun }) {
  const analysis = run.analysis!;
  return <div className="training-agent-analysis">
    {analysis.strengths.map((item) => <div key={item} className="is-good">优势：{item}</div>)}
    {analysis.risks.map((item) => <div key={item} className="is-risk">风险：{item}</div>)}
    {analysis.next_actions.map((item) => <div key={item}>下一步：{item}</div>)}
  </div>;
}

function ArtifactRow({ jobId, kind, icon, title, path, download = false }: { jobId: string; kind: "weights" | "metrics" | "log" | "manifest"; icon: React.ReactNode; title: string; path: string | null; download?: boolean }) {
  const url = path
    ? `${API_BASE_URL}/api/trainer/jobs/${encodeURIComponent(jobId)}/artifacts${kind === "manifest" ? "" : `/${kind}`}`
    : null;
  return <div className="training-agent-artifact-row">
    <div className="training-agent-artifact-icon">{icon}</div>
    <div><Typography.Text strong>{title}</Typography.Text><Typography.Text type="secondary" copyable={Boolean(path)}>{path ?? "未生成"}</Typography.Text></div>
    {url && <Button type="link" href={url} target="_blank" rel="noreferrer" download={download}>打开</Button>}
  </div>;
}

function RunStatusIcon({ status }: { status: string }) {
  if (status === "completed" || status === "planned") return <CheckCircle2 color="#16a34a" size={22} />;
  if (status === "failed") return <CircleX color="#dc2626" size={22} />;
  return <Clock3 color="#2563eb" size={22} />;
}

function StatusTag({ status }: { status: string }) {
  const color = isSuccessOutcome(status) || status === "completed" ? "green"
    : isFailureOutcome(status) || status === "budget_exhausted" ? "red"
      : status === "planned" || status === "pruned" || status === "pending" || status === "not_started" ? "blue"
        : "processing";
  const labels: Record<string, string> = {
    completed: "已完成", succeeded: "成功", success: "成功", failed: "失败", cancelled: "已取消",
    submitted: "训练中", running: "运行中", pending: "等待中", planned: "已规划", planning: "决策中",
    pruned: "已提前停止", budget_exhausted: "预算已用完", idle: "空闲", not_started: "未开始",
    queued: "排队中", rejected: "未通过", approved: "通过", allow: "通过", reject: "未通过",
  };
  return <Tag color={color}>{labels[status] ?? status}</Tag>;
}

function outcomeLabel(value: string): string {
  return ({ succeeded: "成功", success: "成功", failed: "失败", error: "失败", skipped: "自动恢复", pending: "等待中", running: "执行中" } as Record<string, string>)[value] ?? value;
}

function plannerLabel(value: string | null | undefined): string {
  const normalized = String(value ?? "").toLowerCase();
  if (!normalized) return "-";
  if (normalized.includes("optuna") || normalized.includes("tpe")) return "算法自动调优";
  if (normalized.includes("ollama") || normalized.includes("llm")) return "模型自主决策";
  if (normalized.includes("deterministic") || normalized.includes("fixed")) return "固定规则";
  return "自主决策";
}

function isSuccessOutcome(value: string | null | undefined): boolean {
  return ["succeeded", "success", "completed", "passed", "approved"].includes(value ?? "");
}

function isFailureOutcome(value: string | null | undefined): boolean {
  return ["failed", "error", "cancelled", "canceled", "rejected"].includes(value ?? "");
}

function trainingProgress(job: TrainingJob | null): number {
  if (!job) return 0;
  if (job.status === "succeeded") return 100;
  const precisePercent = Number(job.progress.percent);
  if (Number.isFinite(precisePercent)) return Math.max(0, Math.min(99, Math.round(precisePercent)));
  const epoch = Number(job.progress.epoch ?? 0);
  const epochs = Number(job.progress.epochs ?? job.hyper_params.epochs ?? 1);
  return Math.max(0, Math.min(99, Math.round((epoch / Math.max(epochs, 1)) * 100)));
}

function trainingProgressLabel(job: TrainingJob): string {
  const rawStage = String(job.progress.stage ?? job.status);
  const stage = ({
    finished: "已完成",
    succeeded: "已完成",
    completed: "已完成",
    running: "训练中",
    training: "训练中",
    starting: "准备中",
    preparing: "准备中",
    pending: "排队中",
    queued: "排队中",
    resuming: "恢复中",
    failed: "失败",
    cancelled: "已取消",
  } as Record<string, string>)[rawStage] ?? rawStage.replace(/_/g, " ");
  const currentEpoch = Number(job.progress.current_epoch ?? job.progress.epoch ?? 0);
  const epochs = Number(job.progress.epochs ?? job.hyper_params.epochs ?? 0);
  const batch = Number(job.progress.batch ?? 0);
  const batches = Number(job.progress.batches ?? 0);
  const epochText = epochs > 0 ? `第 ${currentEpoch}/${epochs} 轮` : "";
  const batchText = batch > 0 && batches > 0 ? `当前批次 ${batch}/${batches}` : "";
  return [stage, epochText, batchText].filter(Boolean).join(" · ");
}

function executionBackendLabel(value: string | null | undefined): string {
  return ({ celery: "持久训练队列", local: "本机执行", thread: "本机执行" } as Record<string, string>)[value ?? ""] ?? "等待执行";
}

function metricLabel(key: string): string {
  const labels: Record<string, string> = { map50: "mAP50", map50_95: "mAP50-95", precision: "Precision", recall: "Recall", f1: "F1", fitness: "Fitness" };
  return labels[key] ?? key;
}

function formatDate(value: string | null | undefined): string {
  if (!value) return "-";
  return formatTime(value);
}

function isActive(status: string): boolean {
  return status === "planning" || status === "submitted";
}

function normalizedRunStatus(status: TrainingAgentRun["status"]): "running" | "succeed" | "failed" {
  if (status === "failed") return "failed";
  if (status === "planned" || status === "completed") return "succeed";
  return "running";
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return value != null && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null;
}

function autoBaselineId(run: TrainingAgentRun | null): string | null {
  const history = run?.tool_calls.find((item) => item.tool === "list_training_history" && item.outcome === "succeeded");
  const value = asRecord(history?.result)?.best_baseline_experiment_id;
  return typeof value === "string" ? value : null;
}

function autoHoldoutId(run: TrainingAgentRun | null): string | null {
  const call = run?.tool_calls.find((item) => item.tool === "finalize_experiment_analysis")
    ?? run?.tool_calls.find((item) => item.tool === "evaluate_locked_holdout");
  const value = call?.arguments.holdout_dataset_id;
  return typeof value === "string" ? value : null;
}

function autoReleaseHoldoutId(run: TrainingAgentRun | null): string | null {
  const calls = run?.tool_calls.filter((item) => item.tool === "finalize_experiment_analysis") ?? [];
  const value = calls.length ? calls[calls.length - 1].arguments.release_holdout_dataset_id : null;
  return typeof value === "string" ? value : null;
}

function experimentDecision(run: TrainingAgentRun | null): string | null {
  const calls = run?.tool_calls.filter((item) => item.tool === "finalize_experiment_analysis") ?? [];
  const value = asRecord(calls.length ? calls[calls.length - 1].result : null)?.experiment_decision;
  return typeof value === "string" ? value : null;
}

function persistedReasoning(run: TrainingAgentRun | null): ReasoningEvent[] {
  if (!run) return [];
  const events: ReasoningEvent[] = [];
  const source = (tool: string) => run.tool_calls.find((item) => item.tool === tool && item.outcome === "succeeded");
  const datasets = source("list_dataset_versions");
  const datasetRows = asRecord(datasets?.result)?.datasets;
  if (datasets) events.push({
    node: "data",
    summary: `Agent 已审计同任务训练数据，发现 ${Array.isArray(datasetRows) ? datasetRows.length : "可用"} 个候选版本。`,
    sources: [],
    observations: [run.plan ? `最终选择 ${run.plan.dataset.dataset_id}` : "尚未形成数据集结论"],
  });
  const history = source("list_training_history");
  if (history) events.push({
    node: "context",
    summary: `Agent 已读取运行环境与历史实验，自动基线为 ${autoBaselineId(run) ?? "尚未建立"}。`,
    sources: [],
    observations: [asRecord(run.plan?.planner_trace)?.protocol ? `决策协议 ${String(asRecord(run.plan?.planner_trace)?.protocol)}` : "决策协议已记录"],
  });
  if (run.plan) events.push({
    node: "decision",
    summary: run.plan.planner_rationale || "完整训练参数已通过约束校验。",
    sources: [],
    observations: [
      `数据集=${run.plan.dataset.dataset_id}`,
      `权重=${String(run.plan.hyper_params.base_weights)}`,
      `训练轮数=${run.plan.hyper_params.epochs}，每批图片数=${run.plan.hyper_params.batch}`,
    ],
  });
  if (source("evaluate_locked_holdout")) events.push({
    node: "holdout",
    summary: `候选权重已在独立开发验证集 ${autoHoldoutId(run) ?? "数据集"} 上完成评估；发布测试集仍保持隔离。`,
    sources: [],
    observations: [],
  });
  if (run.analysis) events.push({
    node: "review",
    summary: run.analysis.headline,
    sources: [],
    observations: Object.entries(run.analysis.normalized_metrics).map(([key, value]) => `${key}=${Number(value).toFixed(4)}`),
  });
  return events;
}

function persistedModelOutput(run: TrainingAgentRun | null): string {
  if (!run) return "";
  const lines = ["[审计回放] 以下内容来自已持久化的模型事件与工具结果。"];
  for (const call of run.tool_calls) {
    lines.push(`[工具] ${call.tool} · ${call.outcome}`);
    const response = asRecord(call.result)?.response;
    if (typeof response === "string" && response.trim()) lines.push(response.trim());
    else if (call.summary) lines.push(call.summary);
  }
  if (run.plan?.planner_rationale) lines.push(`[决策] ${run.plan.planner_rationale}`);
  if (run.analysis?.headline) lines.push(`[复盘] ${run.analysis.headline}`);
  return lines.join("\n");
}

function formatJson(result: unknown): string {
  if (result == null) return "null";
  if (typeof result === "string") {
    try {
      return JSON.stringify(JSON.parse(result), null, 2);
    } catch {
      return result;
    }
  }
  try {
    return JSON.stringify(result, null, 2);
  } catch {
    return String(result);
  }
}

function parseLegacySummary(summary: string): unknown {
  if (!summary) return null;
  try {
    return JSON.parse(summary);
  } catch {
    return summary;
  }
}
