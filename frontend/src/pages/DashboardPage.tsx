import { useCallback, useEffect, useMemo, useState } from "react";
import { Button, Card, Col, Progress, Row, Space, Statistic, Table, Tag, Typography } from "antd";
import { Activity, AlertTriangle, ArrowRight, Bot, Cpu, FlaskConical, RefreshCw, Wrench } from "lucide-react";
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";

import { datasetApi, trainerApi, trainingAgentApi } from "../api";
import type { PageKey } from "../navigation";
import type { DatasetVersion, TrainerRuntime, TrainingJob } from "../types";
import type { TrainingAgentRun, TrainingExperiment } from "../types/trainingAgent";
import { formatTime, StatusTag } from "./dashboardUtils";

type Props = { onNavigate: (key: PageKey) => void };
type Snapshot = {
  agentRuns: TrainingAgentRun[];
  experiments: TrainingExperiment[];
  datasets: DatasetVersion[];
  jobs: TrainingJob[];
  runtime: TrainerRuntime | null;
  loadedAt: Date | null;
};

const EMPTY: Snapshot = { agentRuns: [], experiments: [], datasets: [], jobs: [], runtime: null, loadedAt: null };
const METRIC_KEYS = ["precision", "recall", "map50", "map50_95"] as const;

export function DashboardPage({ onNavigate }: Props) {
  const [data, setData] = useState<Snapshot>(EMPTY);
  const [loading, setLoading] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    const [agentRuns, experiments, datasets, jobs, runtime] = await Promise.all([
      trainingAgentApi.list(30).catch(() => []),
      trainingAgentApi.experiments(50).catch(() => []),
      datasetApi.list().catch(() => []),
      trainerApi.listJobs(30).catch(() => []),
      trainerApi.runtime().catch(() => null),
    ]);
    setData({ agentRuns, experiments, datasets, jobs, runtime, loadedAt: new Date() });
    setLoading(false);
  }, []);

  useEffect(() => {
    void load();
    const timer = window.setInterval(() => void load(), 10_000);
    return () => window.clearInterval(timer);
  }, [load]);

  const activeRun = data.agentRuns.find((run) => run.status === "submitted") ?? null;
  const displayRun = activeRun ?? data.agentRuns[0] ?? null;
  const activeJob = activeRun?.job_id ? data.jobs.find((job) => job.job_id === activeRun.job_id) ?? null : null;
  const displayJob = displayRun?.job_id ? data.jobs.find((job) => job.job_id === displayRun.job_id) ?? null : null;
  const displayExperiment = displayRun?.experiment_id
    ? data.experiments.find((item) => item.experiment_id === displayRun.experiment_id) ?? null
    : null;
  const runningJobs = data.jobs.filter((job) => ["pending", "running"].includes(job.status));
  const resumableJobs = data.jobs.filter((job) => job.status === "failed" && Number(job.progress.epoch ?? 0) > 0);
  const trainingReady = data.datasets.filter((item) => item.purpose !== "holdout" && item.sample_count > 0);
  const terminalRuns = data.agentRuns.filter((run) => ["completed", "failed"].includes(run.status));
  const completedRuns = terminalRuns.filter((run) => run.status === "completed");
  const toolCalls = data.agentRuns.flatMap((run) => run.tool_calls ?? []);
  const successfulTools = toolCalls.filter((call) => ["succeeded", "success", "completed"].includes(call.outcome));
  const kept = data.experiments.filter((item) => item.decision === "keep" || item.improved === true).length;
  const terminalJobs = data.jobs.filter((job) => ["succeeded", "failed", "cancelled"].includes(job.status));
  const succeededJobs = terminalJobs.filter((job) => job.status === "succeeded");
  const completedExperiments = data.experiments.filter((item) => ["succeeded", "failed"].includes(item.status));
  const improvedExperiments = completedExperiments.filter((item) => item.improved === true || item.decision === "keep");
  const datasetSamples = trainingReady.reduce((sum, item) => sum + item.sample_count, 0);
  const producedWeights = data.jobs.filter((job) => Boolean(job.weights_path)).length;
  const averageDuration = succeededJobs.length
    ? succeededJobs.reduce((sum, job) => sum + Number(job.elapsed_ms || 0), 0) / succeededJobs.length
    : 0;
  const hasHoldoutMetrics = displayExperiment?.evidence?.metric_source === "locked_holdout";
  const metrics = hasHoldoutMetrics ? displayExperiment?.metrics ?? {} : normalizedMetrics(displayRun, displayJob);
  const baseline = displayExperiment?.evidence?.baseline_metrics ?? subtractDeltas(metrics, displayExperiment?.metric_deltas);
  const progress = jobProgress(displayJob);
  const showingLive = Boolean(activeRun);
  const metricTrend = useMemo(() => data.experiments
    .filter((item) => Object.keys(item.metrics ?? {}).length > 0)
    .slice()
    .sort((a, b) => Date.parse(a.created_at) - Date.parse(b.created_at))
    .slice(-12)
    .map((item) => ({
      name: `R${item.round_index}`,
      mAP50: percentMetric(item.metrics.map50),
      "mAP50-95": percentMetric(item.metrics.map50_95),
      Recall: percentMetric(item.metrics.recall),
    })), [data.experiments]);
  const jobStatusChart = useMemo(() => statusDistribution(data.jobs), [data.jobs]);
  const toolReliability = useMemo(() => toolReliabilityData(toolCalls), [toolCalls]);
  const datasetScale = useMemo(() => trainingReady
    .slice()
    .sort((a, b) => b.sample_count - a.sample_count)
    .slice(0, 8)
    .map((item) => ({ name: shortLabel(item.dataset_id, 18), samples: item.sample_count })), [trainingReady]);
  const taskCoverage = useMemo(() => taskDistribution(data.jobs), [data.jobs]);

  const attentionItems = useMemo(() => [
    ...(resumableJobs.length ? [{ label: `${resumableJobs.length} 个训练任务可从断点恢复`, page: "training-agent" as PageKey, tone: "error" }] : []),
    ...(!data.runtime?.cuda_available ? [{ label: "CUDA 当前不可用，真实训练将无法启动", page: "trainer" as PageKey, tone: "error" }] : []),
    ...(!trainingReady.length ? [{ label: "没有可直接训练的数据集，训练 Agent 无法执行", page: "training-agent" as PageKey, tone: "warning" }] : []),
  ], [data.runtime?.cuda_available, resumableJobs.length, trainingReady.length]);

  return <div className="page dashboard-v2 agent-ops-dashboard">
    <div className="agent-ops-heading">
      <div>
        <Typography.Title level={3}>训练运营总览</Typography.Title>
        <Typography.Text type="secondary">自主实验、训练执行、基线收益和系统风险的统一视图</Typography.Text>
      </div>
      <Space wrap>
        <Typography.Text type="secondary" className="agent-freshness">{data.loadedAt ? `更新于 ${data.loadedAt.toLocaleTimeString("zh-CN")}` : "正在加载"} · 10 秒自动刷新</Typography.Text>
        <Button icon={<RefreshCw size={15} />} loading={loading} onClick={() => void load()}>刷新</Button>
        <Button type="primary" icon={<Bot size={15} />} onClick={() => onNavigate("training-agent")}>进入训练 Agent</Button>
      </Space>
    </div>

    <Row gutter={[12, 12]} className="agent-dashboard-row agent-kpi-row">
      <Kpi title="Agent 成功率" value={rate(completedRuns.length, terminalRuns.length)} suffix="%" note={`近 ${terminalRuns.length} 次终态运行`} icon={<Activity size={17} />} />
      <Kpi title="工具调用成功率" value={rate(successfulTools.length, toolCalls.length)} suffix="%" note={`${successfulTools.length}/${toolCalls.length} 次调用成功`} icon={<Wrench size={17} />} />
      <Kpi title="自主实验" value={data.experiments.length} note={`${kept} 次获得保留或提升`} icon={<FlaskConical size={17} />} />
      <Kpi title="运行中任务" value={runningJobs.length} note={`${resumableJobs.length} 个任务可恢复`} icon={<Cpu size={17} />} />
    </Row>

    <Row gutter={[12, 12]} align="stretch" className="agent-dashboard-row agent-primary-row">
      <Col xs={24} xl={16}>
        <Card className="agent-fill-card agent-training-card" title={showingLive ? "当前训练" : "最近训练结果"} extra={<Button type="link" onClick={() => onNavigate("training-agent")}>查看运行中心 <ArrowRight size={14} /></Button>}>
          {!displayRun ? <Typography.Text type="secondary">暂无训练 Agent 运行记录</Typography.Text> : <>
            <div className="agent-current-run">
              <div>
                <Space wrap><Typography.Title level={4}>{String(displayRun.plan?.hyper_params.base_weights ?? displayRun.plan?.model_name ?? displayRun.request.task)}</Typography.Title><StatusTag value={displayRun.status} />{["queued", "running"].includes(displayExperiment?.evidence?.holdout_evaluation_status ?? "") && <Tag color="purple">Holdout 评估中</Tag>}{Boolean(displayJob?.progress.resume_from) && <Tag color="blue">断点恢复</Tag>}</Space>
                <div className="agent-run-context">
                  <span>{displayRun.plan?.dataset.dataset_id ?? displayRun.request.dataset_id ?? "等待数据集决策"}</span>
                  <span>{displayRun.request.task}</span>
                  <span>{displayRun.experiment_id ? `实验 ${displayRun.experiment_id}` : displayRun.run_id}</span>
                </div>
              </div>
              <strong>{progress}%</strong>
            </div>
            <Progress percent={progress} status={displayJob?.status === "failed" ? "exception" : displayJob?.status === "succeeded" ? "success" : "active"} />
            <div className="agent-progress-meta">
              <span>{progressLabel(displayJob)}</span>
              <span>epochs {String(displayRun.plan?.hyper_params.epochs ?? "-")} · batch {String(displayRun.plan?.hyper_params.batch ?? "-")} · {String(displayRun.plan?.hyper_params.device ?? data.runtime?.recommended_device ?? "-")}</span>
            </div>
            <Typography.Text type="secondary" className="agent-metric-scope">{hasHoldoutMetrics ? "锁定 Holdout 指标" : "训练验证集指标（不用于最终实验决策）"}</Typography.Text>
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
            <span>可训练数据集 <strong>{trainingReady.length}</strong></span>
            <span>训练任务 <strong>{data.jobs.length}</strong></span>
            <span>GPU <strong>{data.runtime?.cuda_available ? "可用" : "不可用"}</strong></span>
          </div>
        </Card>
      </Col>
    </Row>

    <Row gutter={[12, 12]} align="stretch" className="agent-dashboard-row agent-chart-row">
      <Col xs={24} xl={16}>
        <Card className="agent-fill-card" title="核心指标趋势" extra={<Typography.Text type="secondary">最近 12 次有指标实验 · 单位 %</Typography.Text>}>
          <ChartFrame empty={!metricTrend.length}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={metricTrend} margin={{ top: 8, right: 12, left: -14, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e5e7eb" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(value) => [`${Number(value).toFixed(1)}%`]} />
                <Legend />
                <Line type="monotone" dataKey="mAP50" stroke="#1677ff" strokeWidth={2.5} dot={{ r: 3 }} connectNulls />
                <Line type="monotone" dataKey="mAP50-95" stroke="#722ed1" strokeWidth={2.5} dot={{ r: 3 }} connectNulls />
                <Line type="monotone" dataKey="Recall" stroke="#13a8a8" strokeWidth={2.5} dot={{ r: 3 }} connectNulls />
              </LineChart>
            </ResponsiveContainer>
          </ChartFrame>
        </Card>
      </Col>
      <Col xs={24} xl={8}>
        <Card className="agent-fill-card" title="训练任务状态" extra={<Typography.Text type="secondary">共 {data.jobs.length} 个</Typography.Text>}>
          <ChartFrame empty={!jobStatusChart.length} compact>
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={jobStatusChart} dataKey="value" nameKey="name" innerRadius={55} outerRadius={82} paddingAngle={3}>
                  {jobStatusChart.map((entry) => <Cell key={entry.key} fill={entry.color} />)}
                </Pie>
                <Tooltip formatter={(value, name) => [`${value} 个`, name]} />
                <Legend verticalAlign="bottom" />
              </PieChart>
            </ResponsiveContainer>
          </ChartFrame>
        </Card>
      </Col>
    </Row>

    <Row gutter={[12, 12]} align="stretch" className="agent-dashboard-row agent-chart-row">
      <Col xs={24} xl={12}>
        <Card className="agent-fill-card" title="工具调用可靠性" extra={<Typography.Text type="secondary">成功率与调用量</Typography.Text>}>
          <ChartFrame empty={!toolReliability.length}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={toolReliability} layout="vertical" margin={{ top: 4, right: 18, left: 34, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e5e7eb" />
                <XAxis type="number" domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="name" width={125} tick={{ fontSize: 10 }} />
                <Tooltip formatter={(value, name, item) => name === "成功率" ? [`${value}%（${item.payload.success}/${item.payload.total}）`, name] : [value, name]} />
                <Bar dataKey="rate" name="成功率" fill="#52c41a" radius={[0, 5, 5, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </ChartFrame>
        </Card>
      </Col>
      <Col xs={24} xl={12}>
        <Card className="agent-fill-card" title="数据资产规模" extra={<Typography.Text type="secondary">样本量 Top 8</Typography.Text>}>
          <ChartFrame empty={!datasetScale.length}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={datasetScale} margin={{ top: 4, right: 10, left: -10, bottom: 28 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e5e7eb" />
                <XAxis dataKey="name" angle={-24} textAnchor="end" interval={0} tick={{ fontSize: 9 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip formatter={(value) => [`${Number(value).toLocaleString()} 个`, "样本"]} />
                <Bar dataKey="samples" name="样本" fill="#1677ff" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </ChartFrame>
        </Card>
      </Col>
    </Row>

    <Row gutter={[12, 12]} align="stretch" className="agent-dashboard-row agent-chart-row">
      <Col xs={24} xl={24}>
        <Card className="agent-fill-card" title="任务覆盖与执行结果" extra={<Typography.Text type="secondary">按检测任务统计</Typography.Text>}>
          <ChartFrame empty={!taskCoverage.length} compact>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={taskCoverage} margin={{ top: 8, right: 12, left: -8, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e5e7eb" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="succeeded" stackId="jobs" name="成功" fill="#52c41a" />
                <Bar dataKey="running" stackId="jobs" name="运行中" fill="#1677ff" />
                <Bar dataKey="failed" stackId="jobs" name="失败/取消" fill="#ff4d4f" radius={[4, 4, 0, 0]} />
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
            <SystemMetric label="训练成功率" value={`${rate(succeededJobs.length, terminalJobs.length)}%`} detail={`${succeededJobs.length}/${terminalJobs.length} 个终态任务`} />
            <SystemMetric label="实验提升率" value={`${rate(improvedExperiments.length, completedExperiments.length)}%`} detail={`${improvedExperiments.length}/${completedExperiments.length} 次有效提升`} />
            <SystemMetric label="可训练样本" value={compactNumber(datasetSamples)} detail={`${trainingReady.length} 个数据集版本`} />
            <SystemMetric label="模型权重产出" value={String(producedWeights)} detail={`${data.jobs.length} 个任务记录`} />
            <SystemMetric label="平均训练耗时" value={formatDuration(averageDuration)} detail="仅统计成功任务" />
            <SystemMetric label="工具异常" value={String(toolCalls.length - successfulTools.length)} detail={`${toolCalls.length} 次调用已审计`} tone={toolCalls.length - successfulTools.length ? "warning" : "normal"} />
          </div>
        </Card>
      </Col>
      <Col xs={24} xl={10}>
        <Card className="agent-fill-card" title="最近实验效果" extra={<Typography.Text type="secondary">基线对比</Typography.Text>}>
          {data.experiments.length === 0 ? <Typography.Text type="secondary">暂无自主实验记录</Typography.Text> : <div className="agent-experiment-list">
            {data.experiments.slice(0, 5).map((experiment) => {
              const primary = primaryDelta(experiment);
              return <div key={experiment.experiment_id} className="agent-experiment-row">
                <div><strong>Round {experiment.round_index}</strong><span>{experiment.task} · {experiment.dataset_id ?? "-"}</span></div>
                <div className="agent-experiment-result"><StatusTag value={experiment.status} /><span className={primary.value >= 0 ? "is-positive" : "is-negative"}>{primary.value >= 0 ? "+" : ""}{(primary.value * 100).toFixed(1)} pp {primary.label}</span></div>
                <Tag color={experiment.decision === "keep" || experiment.improved ? "green" : experiment.decision === "stop" ? "red" : "default"}>{experiment.decision ?? "待决策"}</Tag>
              </div>;
            })}
          </div>}
        </Card>
      </Col>
    </Row>

    <Row gutter={[12, 12]} align="stretch" className="agent-dashboard-row agent-history-row">
      <Col xs={24} xl={16}>
        <Card className="agent-fill-card agent-history-card" title="最近 Agent 运行">
          <Table size="small" pagination={false} rowKey="run_id" scroll={{ x: 760 }} dataSource={data.agentRuns.slice(0, 8)} columns={[
            { title: "任务", dataIndex: ["request", "task"], width: 110 },
            { title: "数据集", width: 180, ellipsis: true, render: (_v, run: TrainingAgentRun) => run.plan?.dataset.dataset_id ?? run.request.dataset_id ?? "-" },
            { title: "模型", width: 120, render: (_v, run: TrainingAgentRun) => String(run.plan?.hyper_params.base_weights ?? "-") },
            { title: "状态", dataIndex: "status", width: 100, render: (value) => <StatusTag value={value} /> },
            { title: "mAP50", width: 90, render: (_v, run: TrainingAgentRun) => formatMetric(run.analysis?.normalized_metrics.map50) },
            { title: "Recall", width: 90, render: (_v, run: TrainingAgentRun) => formatMetric(run.analysis?.normalized_metrics.recall) },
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
            <div><span>训练队列</span><strong>{runningJobs.length ? `${runningJobs.length} 个活跃任务` : "空闲"}</strong></div>
          </div>
          <Button block onClick={() => onNavigate("trainer")}>查看模型与权重</Button>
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
  return <div><span>{name}</span><strong>{formatMetric(value)}</strong>{delta == null ? <small>暂无可比基线</small> : <small className={delta >= 0 ? "is-positive" : "is-negative"}>{delta >= 0 ? "↑" : "↓"} {Math.abs(delta * 100).toFixed(1)} pp 较基线</small>}</div>;
}

function SystemMetric({ label, value, detail, tone = "normal" }: { label: string; value: string; detail: string; tone?: "normal" | "warning" }) {
  return <div className={`agent-system-metric is-${tone}`}><span>{label}</span><strong>{value}</strong><small>{detail}</small></div>;
}

function ChartFrame({ empty, compact = false, children }: { empty: boolean; compact?: boolean; children: React.ReactNode }) {
  if (empty) return <div className={`agent-chart-empty ${compact ? "is-compact" : ""}`}>暂无可视化数据，完成训练或实验后自动生成</div>;
  return <div className={`agent-chart ${compact ? "is-compact" : ""}`}>{children}</div>;
}

function normalizedMetrics(run: TrainingAgentRun | null, job: TrainingJob | null): Record<string, number> {
  if (job && ["pending", "running"].includes(job.status)) return normalize(job.result_metrics);
  return run?.analysis?.normalized_metrics ?? normalize(job?.result_metrics ?? {});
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
function toolReliabilityData(calls: TrainingAgentRun["tool_calls"]) {
  const grouped = new Map<string, { total: number; success: number }>();
  calls.forEach((call) => {
    const item = grouped.get(call.tool) ?? { total: 0, success: 0 };
    item.total += 1;
    if (["succeeded", "success", "completed"].includes(call.outcome)) item.success += 1;
    grouped.set(call.tool, item);
  });
  return [...grouped.entries()].map(([name, item]) => ({ name: shortLabel(name, 22), ...item, rate: Math.round(item.success / item.total * 100) })).sort((a, b) => b.total - a.total).slice(0, 8);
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
  return [...grouped.values()];
}
function compactNumber(value: number): string { return new Intl.NumberFormat("zh-CN", { notation: "compact", maximumFractionDigits: 1 }).format(value); }
function formatDuration(milliseconds: number): string {
  if (!milliseconds) return "-";
  const minutes = Math.round(milliseconds / 60_000);
  return minutes >= 60 ? `${(minutes / 60).toFixed(1)} h` : `${minutes} min`;
}
function primaryDelta(experiment: TrainingExperiment): { label: string; value: number } {
  const preferred = [experiment.budget?.primary_metric, "map50_95", "map50", "recall", "precision"].filter(Boolean) as string[];
  const key = preferred.find((item) => experiment.metric_deltas?.[item] != null) ?? Object.keys(experiment.metric_deltas ?? {})[0];
  return { label: key ? metricName(key) : "暂无变化", value: key ? Number(experiment.metric_deltas[key] ?? 0) : 0 };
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
  return [String(job.progress.stage ?? job.status), epochs ? `epoch ${epoch}/${epochs}` : "", batches ? `batch ${batch}/${batches}` : ""].filter(Boolean).join(" · ");
}
function formatMetric(value?: number): string { return value == null || !Number.isFinite(value) ? "-" : `${(value * 100).toFixed(1)}%`; }
function metricName(key: string): string { return ({ precision: "Precision", recall: "Recall", map50: "mAP50", map50_95: "mAP50-95" } as Record<string, string>)[key] ?? key; }
