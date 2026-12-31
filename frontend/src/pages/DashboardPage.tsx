import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Alert, Button, Card, Col, Progress, Row, Space, Statistic, Table, Tag, Typography } from "antd";
import { Activity, AlertTriangle, ArrowRight, Bot, Cpu, FlaskConical, RefreshCw, Server, Wrench } from "lucide-react";
import {
  Bar, BarChart, CartesianGrid, Cell, LabelList, Legend, Line, LineChart, Pie, PieChart,
  ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";

import { datasetApi, systemApi, trainerApi, trainingAgentApi } from "../api";
import type { PageKey } from "../navigation";
import type { DatasetVersion, TrainerRuntime, TrainingJob } from "../types";
import type { RequiredServiceState, ServiceControlAction, SystemOverviewSummary, SystemStatus } from "../types/system";
import type { TrainingAgentRun, TrainingExperiment } from "../types/trainingAgent";
import { BEIJING_TIME_ZONE, formatTime, StatusTag } from "./dashboardUtils";

type Props = { onNavigate: (key: PageKey) => void };
type Snapshot = {
  agentRuns: TrainingAgentRun[];
  experiments: TrainingExperiment[];
  datasets: DatasetVersion[];
  jobs: TrainingJob[];
  runtime: TrainerRuntime | null;
  systemStatus: SystemStatus | null;
  summary: SystemOverviewSummary | null;
  summaryAgeSeconds: number | null;
  loadedAt: Date | null;
};

const EMPTY: Snapshot = { agentRuns: [], experiments: [], datasets: [], jobs: [], runtime: null, systemStatus: null, summary: null, summaryAgeSeconds: null, loadedAt: null };
const METRIC_KEYS = ["precision", "recall", "map50", "map50_95"] as const;

export function DashboardPage({ onNavigate }: Props) {
  const [data, setData] = useState<Snapshot>(EMPTY);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [serviceActionKey, setServiceActionKey] = useState<string | null>(null);
  const [serviceActionError, setServiceActionError] = useState<string | null>(null);
  const loadGeneration = useRef(0);
  const mounted = useRef(true);
  const loadPromise = useRef<Promise<void> | null>(null);

  const load = useCallback(async (force = false): Promise<void> => {
    if (loadPromise.current) {
      await loadPromise.current;
      if (!force || !mounted.current) return;
    }
    const generation = ++loadGeneration.current;
    const isCurrent = () => mounted.current && generation === loadGeneration.current;
    setLoading(true);
    const pending = (async () => {
      try {
        const overview = await systemApi.overview();
        if (!isCurrent()) return;
        const overviewTime = new Date(overview.loaded_at);
        setData({
          agentRuns: overview.agent_runs,
          experiments: overview.experiments,
          datasets: overview.datasets,
          jobs: overview.jobs,
          runtime: overview.runtime,
          systemStatus: overview.system_status,
          summary: overview.summary ?? null,
          summaryAgeSeconds: Number.isFinite(overview.summary_age_seconds) ? overview.summary_age_seconds : null,
          loadedAt: Number.isNaN(overviewTime.getTime()) ? new Date() : overviewTime,
        });
        setLoadError(null);
        if (!overview.system_status) {
          void systemApi.status(false)
            .then((systemStatus) => {
              if (isCurrent()) setData((current) => ({ ...current, systemStatus }));
            })
            .catch(() => undefined);
        }
      } catch (overviewError) {
        const results = await Promise.allSettled([
          trainingAgentApi.list(30),
          trainingAgentApi.experiments(50),
          datasetApi.list(),
          trainerApi.listJobs(30),
          trainerApi.runtime(),
        ]);
        if (!isCurrent()) return;
        const succeeded = results.filter((item) => item.status === "fulfilled").length;
        if (succeeded > 0) {
          setData((current) => ({
            agentRuns: results[0].status === "fulfilled" ? results[0].value : current.agentRuns,
            experiments: results[1].status === "fulfilled" ? results[1].value : current.experiments,
            datasets: results[2].status === "fulfilled" ? results[2].value : current.datasets,
            jobs: results[3].status === "fulfilled" ? results[3].value : current.jobs,
            runtime: results[4].status === "fulfilled" ? results[4].value : current.runtime,
            systemStatus: current.systemStatus,
            summary: null,
            summaryAgeSeconds: null,
            loadedAt: new Date(),
          }));
          setLoadError(`聚合总览暂时不可用，已从 ${succeeded}/5 个独立数据源更新；未成功部分保留上次快照。`);
        } else {
          const detail = overviewError instanceof Error ? overviewError.message : "后端接口不可用";
          setLoadError(`总览刷新失败（${detail}），当前展示上次成功快照。`);
        }
        // Service probing may take several seconds on a cold start. It must not
        // hold back the operational metrics and recent-run table.
        void systemApi.status(false)
          .then((systemStatus) => {
            if (isCurrent()) setData((current) => ({ ...current, systemStatus }));
          })
          .catch(() => undefined);
      } finally {
        if (isCurrent()) setLoading(false);
      }
    })().finally(() => { loadPromise.current = null; });
    loadPromise.current = pending;
    await pending;
  }, []);

  useEffect(() => {
    mounted.current = true;
    void load();
    const timer = window.setInterval(() => void load(), 10_000);
    return () => {
      mounted.current = false;
      window.clearInterval(timer);
    };
  }, [load]);

  const controlService = useCallback(async (
    service: "redis" | "celery" | "ollama",
    action: ServiceControlAction,
  ) => {
    if (action === "stop" && !window.confirm(`确定停止 ${service} 服务吗？运行中的训练可能依赖该服务。`)) return;
    setServiceActionError(null);
    setServiceActionKey(`${service}:${action}`);
    try {
      await systemApi.control(service, action);
      await load(true);
    } catch (error) {
      setServiceActionError(error instanceof Error ? error.message : "服务操作失败");
    } finally {
      setServiceActionKey(null);
    }
  }, [load]);

  const activeRun = data.agentRuns.find((run) => {
    if (!["planning", "executing", "submitted"].includes(run.status)) return false;
    if (run.status === "planning" || run.status === "executing") return true;
    const linkedJob = run.job_id ? data.jobs.find((job) => job.job_id === run.job_id) : null;
    return !linkedJob || ["pending", "running"].includes(linkedJob.status);
  }) ?? null;
  const displayRun = activeRun ?? data.agentRuns[0] ?? null;
  const displayJob = displayRun?.job_id ? data.jobs.find((job) => job.job_id === displayRun.job_id) ?? null : null;
  const displayExperiment = displayRun?.experiment_id
    ? data.experiments.find((item) => item.experiment_id === displayRun.experiment_id) ?? null
    : null;
  const runningJobs = data.jobs.filter((job) => ["pending", "running"].includes(job.status));
  const resumableJobs = data.jobs.filter((job) => job.status === "failed" && job.progress.resume_available === true);
  const trainingReady = data.datasets.filter((item) => item.purpose !== "holdout" && item.sample_count > 0);
  const terminalRuns = data.agentRuns.filter((run) => ["completed", "failed"].includes(run.status));
  const verifiedTrainingRuns = terminalRuns.filter((run) => {
    const linked = run.job_id ? data.jobs.find((job) => job.job_id === run.job_id) : null;
    return Boolean(linked && ["succeeded", "failed", "cancelled"].includes(linked.status) && (linked.started_at || Number(linked.progress.epoch ?? 0) > 0));
  });
  const verifiedTrainingCompleted = verifiedTrainingRuns.filter((run) => {
    const linked = data.jobs.find((job) => job.job_id === run.job_id);
    return run.status === "completed" && linked?.status === "succeeded";
  });
  const toolCalls = data.agentRuns.flatMap((run) => run.tool_calls ?? []);
  const successfulTools = toolCalls.filter((call) => ["succeeded", "success", "completed"].includes(call.outcome));
  const retainedExperiments = data.experiments.filter((item) => item.decision === "keep");
  const terminalJobs = data.jobs.filter((job) => ["succeeded", "failed", "cancelled"].includes(job.status));
  const succeededJobs = terminalJobs.filter((job) => job.status === "succeeded");
  const completedExperiments = data.experiments.filter((item) => ["succeeded", "failed", "rejected", "pruned", "cancelled"].includes(item.status));
  const comparableExperiments = completedExperiments.filter((item) => Boolean(item.baseline_experiment_id));
  const improvedExperiments = comparableExperiments.filter((item) => item.improved === true);
  const coldStartBaselines = completedExperiments.filter((item) => !item.baseline_experiment_id && item.decision === "keep");
  const datasetSamples = trainingReady.reduce((sum, item) => sum + item.sample_count, 0);
  const producedWeights = data.jobs.filter((job) => Boolean(job.weights_path)).length;
  const averageDuration = succeededJobs.length
    ? succeededJobs.reduce((sum, job) => sum + Number(job.elapsed_ms || 0), 0) / succeededJobs.length
    : 0;
  const summary = data.summary;
  const verifiedAgentSuccessRate = summary
    ? Math.round((summary.agent_runs.verified_training_success_rate ?? summary.agent_runs.success_rate) * 100)
    : rate(verifiedTrainingCompleted.length, verifiedTrainingRuns.length);
  const toolSuccessRate = summary ? Math.round(summary.tool_calls.reliability_rate * 100) : rate(successfulTools.length, toolCalls.filter((call) => call.outcome !== "skipped").length);
  const jobSuccessRate = summary ? Math.round(summary.jobs.success_rate * 100) : rate(succeededJobs.length, terminalJobs.length);
  const experimentImprovementRate = summary ? Math.round(summary.experiments.improvement_rate * 100) : rate(improvedExperiments.length, comparableExperiments.length);
  const experimentRetentionRate = summary?.experiments.retention_rate != null
    ? Math.round(summary.experiments.retention_rate * 100)
    : rate(retainedExperiments.length, completedExperiments.length);
  const experimentCount = summary?.experiments.total ?? data.experiments.length;
  const comparableExperimentCount = summary?.experiments.comparable ?? comparableExperiments.length;
  const improvedExperimentCount = summary?.experiments.improved ?? improvedExperiments.length;
  const retainedExperimentCount = summary?.experiments.retained ?? retainedExperiments.length;
  const coldStartBaselineCount = summary?.experiments.cold_start_baselines ?? coldStartBaselines.length;
  const activeJobCount = summary?.jobs.active ?? runningJobs.length;
  const resumableJobCount = summary?.jobs.resumable ?? resumableJobs.length;
  const submissionFailureCount = summary?.jobs.submission_failures ?? data.jobs.filter((job) => job.status === "failed" && !job.started_at && Number(job.progress.epoch ?? 0) === 0).length;
  const totalJobCount = summary?.jobs.total ?? data.jobs.length;
  const trainingReadyCount = summary?.datasets.training_ready_versions ?? trainingReady.length;
  const totalDatasetSamples = summary?.datasets.training_ready_samples ?? datasetSamples;
  const producedWeightCount = summary?.jobs.weights_produced ?? producedWeights;
  const successDuration = summary?.jobs.average_success_duration_ms ?? averageDuration;
  const toolFailureCount = summary?.tool_calls.failed ?? toolCalls.filter((call) => call.outcome === "failed").length;
  const totalToolCallCount = summary?.tool_calls.total ?? toolCalls.length;
  const evaluatedToolCallCount = summary
    ? summary.tool_calls.succeeded + summary.tool_calls.failed
    : toolCalls.filter((call) => call.outcome !== "skipped").length;
  const protocol = summary?.agent_protocol;
  const plannerDecisionRate = Math.round((protocol?.decision_success_rate ?? 0) * 100);
  const plannerRecoveryRate = Math.round((protocol?.recovery_rate ?? 0) * 100);
  const nativeToolRate = Math.round((protocol?.native_tool_rate ?? 0) * 100);
  const missingRecordLinks = summary?.record_integrity
    ? summary.record_integrity.missing_job_refs + summary.record_integrity.missing_experiment_refs + summary.record_integrity.missing_experiment_job_refs
    : 0;
  const metricSource = displayExperiment?.evidence?.metric_source;
  const hasComparableExperimentMetrics = metricSource === "locked_holdout" || metricSource === "development_validation";
  const metrics = hasComparableExperimentMetrics ? displayExperiment?.metrics ?? {} : normalizedMetrics(displayRun, displayJob);
  const baseline = hasComparableExperimentMetrics
    ? displayExperiment?.evidence?.baseline_metrics ?? subtractDeltas(metrics, displayExperiment?.metric_deltas)
    : {};
  const progress = jobProgress(displayJob);
  const showingLive = Boolean(activeRun);
  const metricTrend = useMemo(() => {
    const comparable = data.experiments
      .filter((item) => ["locked_holdout", "development_validation"].includes(String(item.evidence?.metric_source)) && item.metrics?.map50_95 != null)
      .slice()
      .sort((a, b) => Date.parse(a.created_at) - Date.parse(b.created_at));
    const latest = comparable[comparable.length - 1];
    if (!latest) return { points: [], task: null, dataset: null };

    // A line implies a comparable sequence. Never connect experiments from
    // different detection tasks or dataset lineages on the same trend line.
    const scoped = comparable
      .filter((item) => item.task === latest.task && item.dataset_id === latest.dataset_id)
      .slice(-12);
    return {
      task: latest.task,
      dataset: latest.dataset_id ?? null,
      points: scoped.map((item, index) => {
        const baselineMetric = item.evidence?.baseline_metrics?.map50_95
          ?? (item.metric_deltas?.map50_95 != null ? item.metrics.map50_95 - item.metric_deltas.map50_95 : null);
        return {
          name: `#${index + 1}`,
          experiment: item.experiment_id,
          time: formatTime(item.created_at),
          candidate: percentMetric(item.metrics.map50_95),
          baseline: percentMetric(baselineMetric ?? undefined),
          recall: percentMetric(item.metrics.recall),
        };
      }),
    };
  }, [data.experiments]);
  const jobStatusChart = useMemo(
    () => summary ? statusDistributionFromSummary(summary.jobs.by_status) : statusDistribution(data.jobs),
    [data.jobs, summary],
  );
  const toolReliability = useMemo(
    () => summary?.tool_calls.by_tool ? toolReliabilityFromSummary(summary.tool_calls.by_tool) : toolReliabilityData(toolCalls),
    [summary, toolCalls],
  );
  const datasetScale = useMemo(() => trainingReady
    .slice()
    .sort((a, b) => b.sample_count - a.sample_count)
    .slice(0, 8)
    .map((item) => ({
      name: middleLabel(item.dataset_id, 20),
      fullName: item.dataset_id,
      samples: item.sample_count,
      sampleLabel: compactNumber(item.sample_count),
    })), [trainingReady]);
  const taskCoverage = useMemo(
    () => summary ? taskDistributionFromSummary(summary.jobs.by_task) : taskDistribution(data.jobs),
    [data.jobs, summary],
  );

  const attentionItems = useMemo<Array<{ label: string; page: PageKey; tone: "warning" | "error" }>>(() => [
    ...(submissionFailureCount ? [{ label: `${submissionFailureCount} 个任务在训练启动前失败，请检查队列或依赖服务`, page: "trainer" as const, tone: "warning" as const }] : []),
    ...(resumableJobCount ? [{ label: `${resumableJobCount} 个训练任务可从断点恢复`, page: "trainer" as const, tone: "error" as const }] : []),
    ...(missingRecordLinks ? [{ label: `${missingRecordLinks} 条历史记录缺少关联的真实任务或实验`, page: "trainer" as const, tone: "warning" as const }] : []),
    ...((data.summaryAgeSeconds ?? 0) > 30 ? [{ label: `汇总指标已缓存 ${Math.round(data.summaryAgeSeconds ?? 0)} 秒，后台正在刷新`, page: "dashboard" as const, tone: "warning" as const }] : []),
    ...(data.systemStatus && !data.systemStatus.autonomous_training_ready ? [{ label: `${data.systemStatus.total_count - data.systemStatus.healthy_count} 个必需服务未就绪`, page: "dashboard" as const, tone: "error" as const }] : []),
    ...(!data.systemStatus && data.loadedAt ? [{ label: "无法读取必需服务状态，请重启后端", page: "dashboard" as const, tone: "error" as const }] : []),
    ...(data.runtime && !data.runtime.cuda_available ? [{ label: "CUDA 当前不可用，真实训练将无法启动", page: "trainer" as const, tone: "error" as const }] : []),
    ...(!trainingReady.length ? [{ label: "没有可直接使用的数据集，暂时无法开始自主训练", page: "agent-run" as const, tone: "warning" as const }] : []),
  ], [data.loadedAt, data.runtime?.cuda_available, data.summaryAgeSeconds, data.systemStatus, missingRecordLinks, resumableJobCount, submissionFailureCount, trainingReady.length]);

  return <div className="page dashboard-v2 agent-ops-dashboard" aria-busy={loading}>
    <div className="page-toolbar">
      <Space wrap>
        <Typography.Text type="secondary" className="agent-freshness">{data.loadedAt ? `更新于 ${data.loadedAt.toLocaleTimeString("zh-CN", { timeZone: BEIJING_TIME_ZONE, hour12: false })}` : loading ? "正在加载" : "尚未成功加载"} · 北京时间 · 汇总缓存 {Math.round(data.summaryAgeSeconds ?? 0)} 秒 · 10 秒自动刷新</Typography.Text>
        <Button icon={<RefreshCw size={15} />} loading={loading} onClick={() => void load(true)}>刷新</Button>
          <Button type="primary" icon={<Bot size={15} />} onClick={() => onNavigate("agent-run")}>开始自主训练</Button>
      </Space>
    </div>

    {loadError && <Alert type="warning" showIcon title="总览数据可能不是最新" description={loadError} action={<Button size="small" onClick={() => void load(true)}>重新加载</Button>} />}

    <RequiredServicesPanel
      status={data.systemStatus}
      loading={loading}
      actionKey={serviceActionKey}
      actionError={serviceActionError}
      onAction={controlService}
    />

    <Row gutter={[12, 12]} className="agent-dashboard-row agent-kpi-row">
      <Kpi title="真实训练成功率" value={verifiedAgentSuccessRate} suffix="%" note={`${summary?.agent_runs.verified_training_completed ?? verifiedTrainingCompleted.length}/${summary?.agent_runs.verified_training_terminal ?? verifiedTrainingRuns.length} 次真正启动的训练成功${submissionFailureCount ? ` · ${submissionFailureCount} 次启动前失败` : ""}`} icon={<Activity size={17} />} />
        <Kpi title="自动执行成功率" value={toolSuccessRate} suffix="%" note={`${summary?.tool_calls.succeeded ?? successfulTools.length}/${evaluatedToolCallCount} 个已执行步骤成功`} icon={<Wrench size={17} />} />
      <Kpi title="自主实验" value={experimentCount} note={`${improvedExperimentCount} 次可比提升 · ${retainedExperimentCount} 次候选保留（${coldStartBaselineCount} 次冷启动基线）`} icon={<FlaskConical size={17} />} />
      <Kpi title="运行中任务" value={activeJobCount} note={`${resumableJobCount} 个任务可恢复`} icon={<Cpu size={17} />} />
    </Row>

    <Row gutter={[12, 12]} align="stretch" className="agent-dashboard-row agent-primary-row">
      <Col xs={24} xl={16}>
        <Card className="agent-fill-card agent-training-card" title={showingLive ? "当前训练" : "最近训练结果"} extra={<Button type="link" onClick={() => onNavigate(showingLive ? "agent-run" : "experiments")}>{showingLive ? "查看运行中心" : "查看实验记录"} <ArrowRight size={14} /></Button>}>
          {!displayRun ? <Typography.Text type="secondary">暂无训练 Agent 运行记录</Typography.Text> : <>
            <div className="agent-current-run">
              <div>
              <Space wrap><Typography.Title level={4}>{String(displayRun.plan?.hyper_params.base_weights ?? displayRun.plan?.model_name ?? displayRun.request.task)}</Typography.Title><AgentRunStatusTag value={alignedAgentRunStatus(displayRun, data.jobs, data.experiments)} />{["queued", "running"].includes(displayExperiment?.evidence?.holdout_evaluation_status ?? "") && <Tag color="purple">独立评估中</Tag>}{Boolean(displayJob?.progress.resume_from) && <Tag color="blue">断点恢复</Tag>}</Space>
                <div className="agent-run-context">
                  <span>{displayRun.plan?.dataset.dataset_id ?? displayRun.request.dataset_id ?? "等待数据集决策"}</span>
                  <span>{taskLabel(displayRun.request.task)}</span>
                  <span>{displayRun.experiment_id ? `实验 ${displayRun.experiment_id}` : displayRun.run_id}</span>
                </div>
              </div>
              <strong>{progress}%</strong>
            </div>
            <Progress aria-label={`训练进度 ${progress}%`} percent={progress} status={["failed", "cancelled"].includes(displayJob?.status ?? "") ? "exception" : displayJob?.status === "succeeded" ? "success" : "active"} />
            <div className="agent-progress-meta">
              <span>{progressLabel(displayJob)}</span>
                <span>训练 {String(displayRun.plan?.hyper_params.epochs ?? "-")} 轮 · 每批 {String(displayRun.plan?.hyper_params.batch ?? "-")} 张 · {String(displayRun.plan?.hyper_params.device ?? data.runtime?.recommended_device ?? "-")}</span>
            </div>
            <Typography.Text type="secondary" className="agent-metric-scope">{metricScopeLabel(metricSource)}</Typography.Text>
            <div className="agent-metric-grid">
              {METRIC_KEYS.map((key) => <Metric key={key} name={metricName(key)} value={metrics[key]} baseline={baseline[key]} />)}
            </div>
          </>}
        </Card>
      </Col>
      <Col xs={24} xl={8}>
        <Card title="需要处理" className="agent-attention-card agent-fill-card">
          {attentionItems.length === 0 ? <div className="agent-all-clear">当前没有需要人工介入的问题</div> : attentionItems.map((item) => <button key={item.label} className={`agent-attention-item is-${item.tone}`} onClick={() => onNavigate(item.page)}><AlertTriangle size={15} /><span>{item.label}</span><ArrowRight size={14} /></button>)}
          <div className="agent-resource-summary">
            <span>可训练数据集 <strong>{trainingReadyCount}</strong></span>
            <span>训练任务 <strong>{totalJobCount}</strong></span>
            <span>GPU <strong>{data.runtime?.cuda_available ? "可用" : "不可用"}</strong></span>
          </div>
        </Card>
      </Col>
    </Row>

    <Row gutter={[12, 12]} align="stretch" className="agent-dashboard-row agent-chart-row">
      <Col xs={24} xl={16}>
        <Card className="agent-fill-card" title="候选模型质量趋势" extra={<Typography.Text type="secondary">{metricTrend.task ? `${taskLabel(metricTrend.task)} · ` : ""}最近 {metricTrend.points.length || 0} 次 · 单位 %</Typography.Text>}>
          <ChartFrame empty={!metricTrend.points.length} label="同一任务和数据集最近十二次隔离验证实验的候选 mAP50-95、对照基线和召回率趋势">
            <ResponsiveContainer width="100%" height="100%" initialDimension={{ width: 640, height: 285 }}>
              <LineChart data={metricTrend.points} margin={{ top: 8, right: 12, left: -14, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e5e7eb" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} tickFormatter={(value) => `${value}%`} />
                <Tooltip
                  labelFormatter={(label, payload) => {
                    const point = payload?.[0]?.payload as { experiment?: string; time?: string } | undefined;
                    return point ? `${label} · ${point.time} · ${point.experiment}` : label;
                  }}
                  formatter={(value, name) => [`${Number(value).toFixed(1)}%`, name]}
                />
                <Legend verticalAlign="top" align="right" content={<OrderedLegend items={[
                  { label: "候选 mAP50-95", color: "#722ed1", line: true },
                  { label: "对照基线", color: "#94a3b8", line: true, dashed: true },
                  { label: "Recall", color: "#13a8a8", line: true },
                ]} />} />
                <Line name="候选 mAP50-95" type="monotone" dataKey="candidate" stroke="#722ed1" strokeWidth={3} dot={{ r: 3.5, fill: "#722ed1" }} activeDot={{ r: 5 }} connectNulls />
                <Line name="对照基线" type="stepAfter" dataKey="baseline" stroke="#94a3b8" strokeWidth={2} strokeDasharray="6 4" dot={false} connectNulls />
                <Line name="Recall" type="monotone" dataKey="recall" stroke="#13a8a8" strokeWidth={2} dot={{ r: 2.5 }} connectNulls />
              </LineChart>
            </ResponsiveContainer>
          </ChartFrame>
          {metricTrend.dataset && <div className="agent-chart-scope">比较范围：{taskLabel(metricTrend.task ?? "")} · <span title={metricTrend.dataset}>{shortLabel(metricTrend.dataset, 42)}</span> · 仅隔离验证证据</div>}
        </Card>
      </Col>
      <Col xs={24} xl={8}>
        <Card className="agent-fill-card" title="训练任务状态" extra={<Typography.Text type="secondary">全量 {totalJobCount} 个</Typography.Text>}>
          <ChartFrame empty={!jobStatusChart.length} compact label="训练任务成功、运行中、失败和取消状态分布">
            <div className="agent-donut-layout">
              <div className="agent-donut-plot">
                <ResponsiveContainer width="100%" height="100%" initialDimension={{ width: 170, height: 220 }}>
                  <PieChart>
                    <Pie data={jobStatusChart} dataKey="value" nameKey="name" innerRadius={50} outerRadius={76} paddingAngle={2} stroke="#fff" strokeWidth={2}>
                      {jobStatusChart.map((entry) => <Cell key={entry.key} fill={entry.color} />)}
                    </Pie>
                    <Tooltip formatter={(value, name) => [`${value} 个`, name]} />
                  </PieChart>
                </ResponsiveContainer>
                <div className="agent-donut-total"><strong>{totalJobCount}</strong><span>训练任务</span></div>
              </div>
              <div className="agent-donut-legend">
                {jobStatusChart.map((entry) => <div key={entry.key}>
                  <i style={{ backgroundColor: entry.color }} />
                  <span>{entry.name}</span>
                  <strong>{entry.value}</strong>
                  <small>{rate(entry.value, totalJobCount)}%</small>
                </div>)}
              </div>
            </div>
          </ChartFrame>
        </Card>
      </Col>
    </Row>

    <Row gutter={[12, 12]} align="stretch" className="agent-dashboard-row agent-chart-row agent-evidence-chart-row">
      <Col xs={24} md={12} xl={8}>
      <Card className="agent-fill-card" title="自动执行可靠性" extra={<Typography.Text type="secondary">风险优先 · 目标 ≥95%</Typography.Text>}>
        <ChartFrame empty={!toolReliability.length} label="各自动执行步骤成功率">
            <ResponsiveContainer width="100%" height="100%" initialDimension={{ width: 420, height: 285 }}>
              <BarChart data={toolReliability} layout="vertical" margin={{ top: 4, right: 42, left: 18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e5e7eb" />
                <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 10 }} tickFormatter={(value) => `${value}%`} />
                <YAxis type="category" dataKey="name" width={112} tick={{ fontSize: 9.5 }} />
                <ReferenceLine x={95} stroke="#64748b" strokeDasharray="3 3" />
                <Tooltip
                  labelFormatter={(label, payload) => String(payload?.[0]?.payload?.fullName ?? label)}
                  formatter={(_value, _name, item) => [`${item.payload.rate}% · ${item.payload.success}/${item.payload.total} 成功`, "可靠性"]}
                />
                <Bar dataKey="barRate" name="成功率" background={{ fill: "#eef2f7" }} radius={[0, 5, 5, 0]}>
                  {toolReliability.map((item) => <Cell key={item.fullName} fill={reliabilityColor(item.rate)} />)}
                  <LabelList dataKey="rateLabel" position="right" fill="#475569" fontSize={10} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </ChartFrame>
        </Card>
      </Col>
      <Col xs={24} md={12} xl={8}>
        <Card className="agent-fill-card" title="数据资产规模" extra={<Typography.Text type="secondary">样本量 Top 8</Typography.Text>}>
          <ChartFrame empty={!datasetScale.length} label="样本量最大的八个可训练数据集版本">
            <ResponsiveContainer width="100%" height="100%" initialDimension={{ width: 420, height: 285 }}>
              <BarChart data={datasetScale} layout="vertical" margin={{ top: 4, right: 46, left: 18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e5e7eb" />
                <XAxis type="number" tick={{ fontSize: 10 }} tickFormatter={compactNumber} />
                <YAxis type="category" dataKey="name" width={116} tick={{ fontSize: 9.5 }} />
                <Tooltip labelFormatter={(label, payload) => String(payload?.[0]?.payload?.fullName ?? label)} formatter={(value) => [`${Number(value).toLocaleString()} 个`, "样本"]} />
                <Bar dataKey="samples" name="样本" fill="#1677ff" radius={[0, 5, 5, 0]}>
                  <LabelList dataKey="sampleLabel" position="right" fill="#475569" fontSize={10} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </ChartFrame>
        </Card>
      </Col>
      <Col xs={24} md={24} xl={8}>
        <Card className="agent-fill-card" title="任务覆盖与执行结果" extra={<Typography.Text type="secondary">按检测任务统计</Typography.Text>}>
          <ChartFrame empty={!taskCoverage.length} label="各检测任务的训练成功、运行中和失败数量">
            <ResponsiveContainer width="100%" height="100%" initialDimension={{ width: 420, height: 285 }}>
              <BarChart data={taskCoverage} layout="vertical" margin={{ top: 4, right: 34, left: 4, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e5e7eb" />
                <XAxis type="number" allowDecimals={false} tick={{ fontSize: 10 }} />
                <YAxis type="category" dataKey="displayName" width={72} tick={{ fontSize: 10 }} />
                <Tooltip labelFormatter={(label, payload) => String(payload?.[0]?.payload?.fullName ?? label)} formatter={(value, name) => [`${value} 个`, name]} />
                <Legend verticalAlign="top" align="right" content={<OrderedLegend items={[
                  { label: "成功", color: "#52c41a" },
                  { label: "运行中", color: "#1677ff" },
                  { label: "失败/取消", color: "#ff4d4f" },
                ]} />} />
                <Bar dataKey="succeeded" stackId="jobs" name="成功" fill="#52c41a" radius={[4, 0, 0, 4]} />
                <Bar dataKey="running" stackId="jobs" name="运行中" fill="#1677ff" />
                <Bar dataKey="failed" stackId="jobs" name="失败/取消" fill="#ff4d4f" radius={[0, 4, 4, 0]}>
                  <LabelList dataKey="totalLabel" position="right" fill="#475569" fontSize={10} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </ChartFrame>
        </Card>
      </Col>
    </Row>

    <Row gutter={[12, 12]} align="stretch" className="agent-dashboard-row agent-insight-row">
      <Col xs={24} xl={14}>
        <Card className="agent-fill-card" title="系统量化状态" extra={<Typography.Text type="secondary">当前数据窗口</Typography.Text>}>
          <div className="agent-system-grid">
            <SystemMetric label="训练成功率" value={`${jobSuccessRate}%`} detail={`${summary?.jobs.succeeded ?? succeededJobs.length}/${summary?.jobs.terminal ?? terminalJobs.length} 个全量终态任务`} />
            <SystemMetric label="实验提升率" value={`${experimentImprovementRate}%`} detail={`${improvedExperimentCount}/${comparableExperimentCount} 次有历史基线的可比实验 · 保留率 ${experimentRetentionRate}%`} />
            <SystemMetric label="可训练样本" value={compactNumber(totalDatasetSamples)} detail={`${trainingReadyCount} 个数据集版本`} />
            <SystemMetric label="模型权重产出" value={String(producedWeightCount)} detail={`${totalJobCount} 个真实任务记录`} />
            <SystemMetric label="平均训练耗时" value={formatDuration(successDuration)} detail="仅统计全量成功任务" />
          <SystemMetric label="执行异常" value={String(toolFailureCount)} detail={`${totalToolCallCount} 个自动步骤均有审计记录`} tone={toolFailureCount ? "warning" : "normal"} />
          <SystemMetric label="决策有效率" value={protocol ? `${plannerDecisionRate}%` : "-"} detail={protocol ? `${protocol.validated_decisions}/${protocol.planner_attempts} 次规划生成了完整且可执行的配置` : "等待决策统计"} tone={protocol && plannerDecisionRate < 99 ? "warning" : "normal"} />
          <SystemMetric label="异常恢复占比" value={protocol ? `${plannerRecoveryRate}%` : "-"} detail={protocol ? `模型直接完成 ${nativeToolRate}% · 系统自动恢复 ${protocol.recovered_decisions} 次` : "用于区分模型直接决策和系统自动恢复"} tone={protocol && plannerRecoveryRate > 20 ? "warning" : "normal"} />
          </div>
        </Card>
      </Col>
      <Col xs={24} xl={10}>
        <Card className="agent-fill-card" title="最近实验效果" extra={<Typography.Text type="secondary">基线对比</Typography.Text>}>
          {data.experiments.length === 0 ? <Typography.Text type="secondary">暂无自主实验记录</Typography.Text> : <div className="agent-experiment-list">
            {data.experiments.slice(0, 5).map((experiment) => {
              const primary = primaryDelta(experiment);
              return <div key={experiment.experiment_id} className="agent-experiment-row">
                <div><strong>第 {experiment.round_index} 轮</strong><span>{taskLabel(experiment.task)} · {experiment.dataset_id ?? "-"}</span></div>
                <div className="agent-experiment-result"><StatusTag value={experiment.status} />{primary.value == null
                  ? <span>{experiment.baseline_experiment_id ? "暂无可比指标" : "冷启动基线"}</span>
                  : <span className={primary.value >= 0 ? "is-positive" : "is-negative"}>{primary.value >= 0 ? "+" : ""}{(primary.value * 100).toFixed(1)} 个百分点 {primary.label}</span>}</div>
                <Tag color={experiment.decision === "keep" || experiment.improved ? "green" : experiment.decision === "stop" || experiment.decision === "reject" ? "red" : "default"}>{experimentDecisionLabel(experiment.decision)}</Tag>
              </div>;
            })}
          </div>}
        </Card>
      </Col>
    </Row>

    <Row gutter={[12, 12]} align="stretch" className="agent-dashboard-row agent-history-row">
      <Col xs={24} xl={16}>
      <Card className="agent-fill-card agent-history-card" title="最近自主训练">
          <Table size="small" pagination={false} rowKey="run_id" scroll={{ x: 870 }} dataSource={data.agentRuns.slice(0, 8)} columns={[
            { title: "任务", dataIndex: ["request", "task"], width: 110, render: (value: string) => taskLabel(value) },
            { title: "数据集", width: 180, ellipsis: true, render: (_v, run: TrainingAgentRun) => run.plan?.dataset.dataset_id ?? run.request.dataset_id ?? "-" },
            { title: "模型", width: 120, render: (_v, run: TrainingAgentRun) => String(run.plan?.hyper_params.base_weights ?? "-") },
            { title: "状态", dataIndex: "status", width: 100, render: (_value, run: TrainingAgentRun) => <AgentRunStatusTag value={alignedAgentRunStatus(run, data.jobs, data.experiments)} /> },
            { title: "实验结论", width: 110, render: (_value, run: TrainingAgentRun) => { const item = data.experiments.find((experiment) => experiment.experiment_id === run.experiment_id); const decision = item?.decision ?? "pending"; return <Tag color={decision === "keep" ? "green" : decision === "reject" || decision === "stop" ? "red" : "default"}>{experimentDecisionLabel(decision)}</Tag>; } },
            { title: "mAP50", width: 90, render: (_v, run: TrainingAgentRun) => formatMetric(auditedRunMetric(run, "map50", data.jobs, data.experiments)) },
            { title: "Recall", width: 90, render: (_v, run: TrainingAgentRun) => formatMetric(auditedRunMetric(run, "recall", data.jobs, data.experiments)) },
            { title: "更新时间", dataIndex: "updated_at", width: 150, render: formatTime },
          ]} />
        </Card>
      </Col>
      <Col xs={24} xl={8}>
        <Card className="agent-fill-card agent-runtime-card" title="训练运行环境" extra={<Cpu size={16} />}>
          <div className="agent-runtime-list">
            <div><span>CUDA</span><StatusTag value={data.runtime?.cuda_available ? "succeeded" : "failed"} /></div>
            <div><span>设备</span><strong>{data.runtime?.cuda_device_name ?? data.runtime?.recommended_device ?? "-"}</strong></div>
            <div><span>显存</span><strong>{data.runtime?.cuda_total_memory_gb ? `${data.runtime.cuda_total_memory_gb} GB` : "-"}</strong></div>
            <div><span>训练队列</span><strong>{activeJobCount ? `${activeJobCount} 个活跃任务` : "空闲"}</strong></div>
          </div>
          <Button block onClick={() => onNavigate("trainer")}>查看训练任务</Button>
        </Card>
      </Col>
    </Row>
  </div>;
}

function Kpi({ title, value, suffix, note, icon }: { title: string; value: number; suffix?: string; note: string; icon: React.ReactNode }) {
  return <Col xs={12} lg={6}><Card size="small" className="agent-kpi-card"><Statistic title={title} value={value} suffix={suffix} prefix={icon} /><div className="agent-kpi-note">{note}</div></Card></Col>;
}

function Metric({ name, value, baseline }: { name: string; value?: number; baseline?: number }) {
  const delta = value != null && baseline != null ? value - baseline : undefined;
  return <div><span>{name}</span><strong>{formatMetric(value)}</strong>{delta == null ? <small>暂无可比基线</small> : <small className={delta >= 0 ? "is-positive" : "is-negative"}>{delta >= 0 ? "↑" : "↓"} {Math.abs(delta * 100).toFixed(1)} 个百分点</small>}</div>;
}

function SystemMetric({ label, value, detail, tone = "normal" }: { label: string; value: string; detail: string; tone?: "normal" | "warning" }) {
  return <div className={`agent-system-metric is-${tone}`}><span>{label}</span><strong>{value}</strong><small>{detail}</small></div>;
}

function AgentRunStatusTag({ value }: { value: string | null | undefined }) {
  const status = normalizeAgentRunStatus(value);
  const color = status === "succeed" ? "success" : status === "failed" ? "error" : "processing";
  return <Tag color={color}>{status}</Tag>;
}

function normalizeAgentRunStatus(value: string | null | undefined): "running" | "succeed" | "failed" {
  if (["completed", "succeeded", "success", "succeed"].includes(value ?? "")) return "succeed";
  if (["failed", "cancelled", "canceled", "rejected"].includes(value ?? "")) return "failed";
  return "running";
}

function alignedAgentRunStatus(
  run: TrainingAgentRun,
  jobs: TrainingJob[],
  experiments: TrainingExperiment[],
): "running" | "succeed" | "failed" {
  if (run.status === "failed") return "failed";
  if (run.status === "planned") return "succeed";
  const job = run.job_id ? jobs.find((item) => item.job_id === run.job_id) : undefined;
  const experiment = run.experiment_id ? experiments.find((item) => item.experiment_id === run.experiment_id) : undefined;
  if (job?.status === "failed" || job?.status === "cancelled" || experiment?.status === "failed") return "failed";
  if (run.status === "completed" && job?.status === "succeeded") return "succeed";
  // A terminal execute run with a broken job reference is an integrity
  // failure, never an actively running workflow.
  if (run.status === "completed") return run.request.mode === "plan" ? "succeed" : "failed";
  return "running";
}

function auditedRunMetric(
  run: TrainingAgentRun,
  key: string,
  jobs: TrainingJob[],
  experiments: TrainingExperiment[],
): number | undefined {
  const job = run.job_id ? jobs.find((item) => item.job_id === run.job_id) : undefined;
  if (job && ["pending", "running"].includes(job.status)) return undefined;
  const experiment = run.experiment_id ? experiments.find((item) => item.experiment_id === run.experiment_id) : undefined;
  const source = experiment?.evidence?.metric_source;
  if (["locked_holdout", "development_validation"].includes(String(source))) return experiment?.metrics[key];
  return run.analysis?.normalized_metrics[key];
}

function RequiredServicesPanel({
  status,
  loading,
  actionKey,
  actionError,
  onAction,
}: {
  status: SystemStatus | null;
  loading: boolean;
  actionKey: string | null;
  actionError: string | null;
  onAction: (service: "redis" | "celery" | "ollama", action: ServiceControlAction) => Promise<void>;
}) {
  const ready = Boolean(status?.autonomous_training_ready);
  return <Card
    className="agent-required-services"
    title={<Space size={8}><Server size={17} /><span>必需服务状态</span></Space>}
    extra={<Space size={8}><Typography.Text type="secondary">{status ? `${status.healthy_count}/${status.total_count} 正常` : loading ? "检测中" : "状态未知"}</Typography.Text><Tag color={ready ? "green" : status ? "red" : "default"}>{ready ? "完整链路就绪" : status ? "存在异常" : "等待检测"}</Tag></Space>}
  >
    {actionError && <div className="agent-service-action-error"><AlertTriangle size={14} />{actionError}</div>}
      {!status ? <div className="agent-service-empty">{loading ? "正在检测后端、任务队列、模型服务与 GPU 环境…" : "无法读取服务状态，请确认后端已更新并重新启动。"}</div> : <>
      <div className="agent-service-grid">
        {status.services.map((service) => {
          const action: ServiceControlAction = service.running ? "stop" : "start";
          const controllableKey = service.key as "redis" | "celery" | "ollama";
          return <div key={service.key} className={`agent-service-item is-${service.state}`}>
            <div className="agent-service-item__header"><strong>{service.name}</strong><Tag color={serviceStateColor(service.state)}>{serviceStateLabel(service.state)}</Tag></div>
            <span>{service.detail}</span>
            <div className="agent-service-item__footer">
              <small>{service.latency_ms == null ? "本地检查" : `响应 ${service.latency_ms} ms`}</small>
              {service.controllable
                ? <Button
                  size="small"
                  danger={action === "stop"}
                  type={action === "start" ? "primary" : "default"}
                  loading={actionKey === `${service.key}:${action}`}
                  disabled={actionKey !== null && actionKey !== `${service.key}:${action}`}
                  onClick={() => void onAction(controllableKey, action)}
                >{action === "start" ? "启动" : "停止"}</Button>
                : <small>系统管理</small>}
            </div>
          </div>;
        })}
      </div>
      <div className="agent-readiness-strip">
          <Readiness label="模型自主决策" ready={status.planning_ready} />
        <Readiness label="GPU 训练链路" ready={status.training_ready} />
        <Readiness label="完整自动实验" ready={status.autonomous_training_ready} />
        <Typography.Text type="secondary">检测于 {new Date(status.checked_at).toLocaleTimeString("zh-CN", { timeZone: BEIJING_TIME_ZONE, hour12: false })}（北京时间）</Typography.Text>
      </div>
    </>}
  </Card>;
}

function Readiness({ label, ready }: { label: string; ready: boolean }) {
  return <span className={ready ? "is-ready" : "is-blocked"}><i />{label}：{ready ? "就绪" : "未就绪"}</span>;
}

function serviceStateLabel(state: RequiredServiceState): string {
  return { online: "已开启", busy: "忙碌", degraded: "配置不完整", offline: "未开启", unknown: "未知" }[state];
}

function serviceStateColor(state: RequiredServiceState): string {
  return { online: "green", busy: "blue", degraded: "orange", offline: "red", unknown: "default" }[state];
}

function ChartFrame({ empty, compact = false, label, children }: { empty: boolean; compact?: boolean; label: string; children: React.ReactNode }) {
  if (empty) return <div className={`agent-chart-empty ${compact ? "is-compact" : ""}`} role="status">暂无可视化数据，完成训练或实验后自动生成</div>;
  return <div className={`agent-chart ${compact ? "is-compact" : ""}`} role="img" aria-label={label}>{children}</div>;
}

function OrderedLegend({ items }: { items: Array<{ label: string; color: string; line?: boolean; dashed?: boolean }> }) {
  return <div className="agent-chart-legend" aria-hidden="true">
    {items.map((item) => <span key={item.label}>
      <i className={item.line ? `is-line${item.dashed ? " is-dashed" : ""}` : ""} style={{ color: item.color, backgroundColor: item.color }} />
      {item.label}
    </span>)}
  </div>;
}

function normalizedMetrics(run: TrainingAgentRun | null, job: TrainingJob | null): Record<string, number> {
  // In-progress results.csv values are incomplete and must not be compared with
  // a terminal locked-holdout baseline as if they were final quality evidence.
  if (job && ["pending", "running"].includes(job.status)) return {};
  return run?.analysis?.normalized_metrics ?? normalize(job?.result_metrics ?? {});
}

function metricScopeLabel(source: unknown): string {
  if (source === "locked_holdout") return "独立验证指标（最终实验证据）";
  if (source === "development_validation") return "隔离开发验证集指标（用于自主实验决策，不等同发布盲测）";
  if (source === "training_validation") return "训练验证集指标（仅供训练诊断）";
  return "训练验证集指标（尚无隔离评估证据）";
}

function normalize(input: Record<string, number>): Record<string, number> {
  return {
    ...input,
    precision: input.precision ?? input["metrics/precision(B)"],
    recall: input.recall ?? input["metrics/recall(B)"],
    map50: input.map50 ?? input["metrics/mAP50(B)"],
    map50_95: input.map50_95 ?? input["metrics/mAP50-95(B)"],
  };
}

function subtractDeltas(metrics: Record<string, number>, deltas?: Record<string, number>): Record<string, number> {
  if (!deltas) return {};
  return Object.fromEntries(Object.entries(deltas).flatMap(([key, delta]) => metrics[key] == null ? [] : [[key, metrics[key] - delta]]));
}

function rate(part: number, total: number): number { return total ? Math.round((part / total) * 100) : 0; }
function percentMetric(value?: number): number | null { return value == null || !Number.isFinite(value) ? null : Number((value * 100).toFixed(2)); }
function shortLabel(value: string, max: number): string { return value.length <= max ? value : `${value.slice(0, max - 1)}…`; }
function statusDistribution(jobs: TrainingJob[]) {
  const definitions = [
    { key: "succeeded", name: "成功", color: "#52c41a", statuses: ["succeeded"] },
    { key: "running", name: "运行中", color: "#1677ff", statuses: ["running", "pending"] },
    { key: "failed", name: "失败", color: "#ff4d4f", statuses: ["failed"] },
    { key: "cancelled", name: "已取消", color: "#faad14", statuses: ["cancelled"] },
  ];
  return definitions.map((item) => ({ ...item, value: jobs.filter((job) => item.statuses.includes(job.status)).length })).filter((item) => item.value > 0);
}
function statusDistributionFromSummary(counts: Record<string, number>) {
  const definitions = [
    { key: "succeeded", name: "成功", color: "#52c41a", statuses: ["succeeded"] },
    { key: "running", name: "运行中", color: "#1677ff", statuses: ["running", "pending"] },
    { key: "failed", name: "失败", color: "#ff4d4f", statuses: ["failed"] },
    { key: "cancelled", name: "已取消", color: "#faad14", statuses: ["cancelled"] },
  ];
  return definitions
    .map((item) => ({ ...item, value: item.statuses.reduce((sum, status) => sum + Number(counts[status] ?? 0), 0) }))
    .filter((item) => item.value > 0);
}
function toolReliabilityData(calls: TrainingAgentRun["tool_calls"]) {
  const grouped = new Map<string, { total: number; success: number }>();
  calls.filter((call) => call.outcome !== "skipped").forEach((call) => {
    const item = grouped.get(call.tool) ?? { total: 0, success: 0 };
    item.total += 1;
    if (["succeeded", "success", "completed"].includes(call.outcome)) item.success += 1;
    grouped.set(call.tool, item);
  });
  return [...grouped.entries()]
    .map(([name, item]) => {
      const reliabilityRate = Math.round(item.success / item.total * 100);
      return {
        name: middleLabel(name, 18),
        fullName: name,
        ...item,
        rate: reliabilityRate,
        // Keep a one-pixel-scale risk marker visible for a genuine 0% tool;
        // the label and tooltip still report the exact value.
        barRate: Math.max(reliabilityRate, 1),
        rateLabel: `${reliabilityRate}%`,
      };
    })
    .sort((a, b) => a.rate - b.rate || b.total - a.total)
    .slice(0, 8);
}
function toolReliabilityFromSummary(byTool: NonNullable<SystemOverviewSummary["tool_calls"]["by_tool"]>) {
  return Object.entries(byTool)
    .map(([name, item]) => {
      const reliabilityRate = Math.round(item.reliability_rate * 100);
      return {
        name: middleLabel(name, 18),
        fullName: name,
        total: item.total,
        success: item.succeeded,
        rate: reliabilityRate,
        barRate: Math.max(reliabilityRate, 1),
        rateLabel: `${reliabilityRate}%`,
      };
    })
    .sort((a, b) => a.rate - b.rate || b.total - a.total)
    .slice(0, 8);
}
function taskDistribution(jobs: TrainingJob[]) {
  const grouped = new Map<string, { name: string; succeeded: number; running: number; failed: number }>();
  jobs.forEach((job) => {
    const item = grouped.get(job.task) ?? { name: job.task, succeeded: 0, running: 0, failed: 0 };
    if (job.status === "succeeded") item.succeeded += 1;
    else if (["running", "pending"].includes(job.status)) item.running += 1;
    else item.failed += 1;
    grouped.set(job.task, item);
  });
  return [...grouped.values()]
    .map((item) => ({
      ...item,
      fullName: item.name,
      displayName: taskLabel(item.name),
      total: item.succeeded + item.running + item.failed,
      totalLabel: `${item.succeeded + item.running + item.failed} 个`,
    }))
    .sort((a, b) => b.total - a.total);
}
function taskDistributionFromSummary(byTask: SystemOverviewSummary["jobs"]["by_task"]) {
  return Object.entries(byTask).map(([name, item]) => {
    const succeeded = Number(item.by_status.succeeded ?? 0);
    const running = Number(item.by_status.running ?? 0) + Number(item.by_status.pending ?? 0);
    const failed = Number(item.by_status.failed ?? 0) + Number(item.by_status.cancelled ?? 0);
    const total = succeeded + running + failed;
    return { name, fullName: name, displayName: taskLabel(name), succeeded, running, failed, total, totalLabel: `${total} 个` };
  }).sort((a, b) => b.total - a.total);
}
function reliabilityColor(value: number): string {
  if (value >= 95) return "#22a06b";
  if (value >= 80) return "#f59e0b";
  return "#ef4444";
}
function middleLabel(value: string, max: number): string {
  if (value.length <= max) return value;
  const available = Math.max(2, max - 1);
  const head = Math.ceil(available * 0.52);
  return `${value.slice(0, head)}…${value.slice(-(available - head))}`;
}
function taskLabel(value: string): string {
  const labels: Record<string, string> = {
    water_leak: "漏水检测",
    person_detect: "人体检测",
    person: "人体检测",
    person_detection: "人体检测",
    human: "人体检测",
    sleep: "睡岗检测",
    fall: "跌倒检测",
    ppe: "防护装备检测",
    custom: "自定义检测",
    phone: "手机使用",
    phone_use: "手机使用",
    mobile_phone: "手机使用",
  };
  return labels[value] ?? value.replace(/_/g, " ");
}
function experimentDecisionLabel(value: string | null | undefined): string {
  return {
    keep: "保留",
    reject: "不保留",
    stop: "停止后续实验",
    pending: "待判断",
  }[value ?? "pending"] ?? value ?? "待判断";
}
function compactNumber(value: number): string { return new Intl.NumberFormat("zh-CN", { notation: "compact", maximumFractionDigits: 1 }).format(value); }
function formatDuration(milliseconds: number): string {
  if (!milliseconds) return "-";
  const minutes = Math.round(milliseconds / 60_000);
  return minutes >= 60 ? `${(minutes / 60).toFixed(1)} 小时` : `${minutes} 分钟`;
}
function primaryDelta(experiment: TrainingExperiment): { label: string; value: number | null } {
  const preferred = [experiment.budget?.primary_metric, "map50_95", "map50", "recall", "precision"].filter(Boolean) as string[];
  const key = preferred.find((item) => experiment.metric_deltas?.[item] != null) ?? Object.keys(experiment.metric_deltas ?? {})[0];
  return { label: key ? metricName(key) : "暂无变化", value: key ? Number(experiment.metric_deltas[key]) : null };
}
function jobProgress(job: TrainingJob | null): number {
  if (!job) return 0;
  if (job.status === "succeeded") return 100;
  const precise = Number(job.progress.percent);
  if (Number.isFinite(precise)) return Math.max(0, Math.min(99, Math.round(precise)));
  const epoch = Number(job.progress.epoch ?? 0);
  const epochs = Number(job.progress.epochs ?? job.hyper_params?.epochs ?? 1);
  return Math.max(0, Math.min(99, Math.round((epoch / Math.max(epochs, 1)) * 100)));
}
function progressLabel(job: TrainingJob | null): string {
  if (!job) return "尚未创建训练任务";
  const epoch = Number(job.progress.current_epoch ?? job.progress.epoch ?? 0);
  const epochs = Number(job.progress.epochs ?? job.hyper_params?.epochs ?? 0);
  const batch = Number(job.progress.batch ?? 0);
  const batches = Number(job.progress.batches ?? 0);
  return [String(job.progress.stage ?? job.status), epochs ? `第 ${epoch}/${epochs} 轮` : "", batches ? `当前批次 ${batch}/${batches}` : ""].filter(Boolean).join(" · ");
}
function formatMetric(value?: number): string { return value == null || !Number.isFinite(value) ? "-" : `${(value * 100).toFixed(1)}%`; }
function metricName(key: string): string { return ({ precision: "Precision", recall: "Recall", map50: "mAP50", map50_95: "mAP50-95" } as Record<string, string>)[key] ?? key; }
