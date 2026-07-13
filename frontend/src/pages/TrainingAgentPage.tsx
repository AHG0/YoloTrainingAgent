import { useEffect, useMemo, useRef, useState } from "react";
import {
  Alert, App as AntApp, Button, Collapse, Col, Descriptions, Empty, Form, Input,
  InputNumber, List, Progress, Row, Segmented, Select, Space, Statistic,
  Switch, Table, Tag, Typography,
} from "antd";
import {
  Activity, Bot, Box, BrainCircuit, CheckCircle2, ChevronDown, ChevronRight, Clock3, Cpu, Database, FileChartColumn,
  History, Play, RefreshCw, RotateCcw, Settings2, TerminalSquare, Weight,
} from "lucide-react";

import { API_BASE_URL } from "../api/base";
import { datasetApi, trainerApi, trainingAgentApi } from "../api";
import type { TrainingAgentRequest, TrainingAgentRun, TrainingDecisionSpace } from "../types/trainingAgent";
import type { DatasetVersion, TrainingJob } from "../types";
import { Card } from "../components/Card";

const TASKS = ["person_detect", "water_leak", "sleep", "fall", "ppe", "custom"];
type ViewKey = "run" | "results";
type ReasoningEvent = { node: string; summary: string; sources: string[]; observations: string[] };
type ToolEvent = { name: string; outcome: string; arguments: Record<string, unknown>; result: unknown };

export function TrainingAgentPage() {
  const { message } = AntApp.useApp();
  const [view, setView] = useState<ViewKey>("run");
  const [runs, setRuns] = useState<TrainingAgentRun[]>([]);
  const [selected, setSelected] = useState<TrainingAgentRun | null>(null);
  const [job, setJob] = useState<TrainingJob | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const [resuming, setResuming] = useState(false);
  const [liveStages, setLiveStages] = useState<Array<{ key: string; label: string }>>([]);
  const [liveTools, setLiveTools] = useState<ToolEvent[]>([]);
  const [liveOutput, setLiveOutput] = useState("");
  const [datasets, setDatasets] = useState<DatasetVersion[]>([]);
  const [decisionSpace, setDecisionSpace] = useState<TrainingDecisionSpace | null>(null);
  const [liveDecision, setLiveDecision] = useState<TrainingAgentRun["plan"] | null>(null);
  const [liveReasoning, setLiveReasoning] = useState<ReasoningEvent[]>([]);
  const submittingRef = useRef(false);

  const loadRuns = async () => {
    const items = await trainingAgentApi.list(100).catch(() => []);
    setRuns(items);
    setSelected((current) => {
      if (current) return items.find((item) => item.run_id === current.run_id) ?? current;
      return submittingRef.current ? null : items[0] ?? null;
    });
  };

  useEffect(() => {
    void loadRuns();
    void datasetApi.list().then(setDatasets).catch(() => setDatasets([]));
    void trainingAgentApi.decisionSpace().then(setDecisionSpace).catch(() => setDecisionSpace(null));
  }, []);

  useEffect(() => {
    if (!selected?.job_id) {
      setJob(null);
      setLogs([]);
      return;
    }
    let cancelled = false;
    const loadJob = async () => {
      const [nextJob, logResult] = await Promise.all([
        trainerApi.getJob(selected.job_id!).catch(() => null),
        trainerApi.getLog(selected.job_id!, 300).catch(() => ({ lines: [] })),
      ]);
      if (!cancelled) {
        setJob(nextJob);
        setLogs(normalizeTrainingLogs(logResult.lines));
      }
    };
    void loadJob();
    const timer = isActive(selected.status) ? window.setInterval(async () => {
      const refreshed = await trainingAgentApi.get(selected.run_id, true).catch(() => null);
      if (!cancelled && refreshed) setSelected(refreshed);
      await loadJob();
    }, 5_000) : null;
    return () => {
      cancelled = true;
      if (timer != null) window.clearInterval(timer);
    };
  }, [selected?.run_id, selected?.job_id, selected?.status]);

  const submit = async (values: TrainingAgentRequest) => {
    submittingRef.current = true;
    setSubmitting(true);
    setSelected(null);
    setLiveStages([]);
    setLiveTools([]);
    setLiveOutput("");
    setLiveDecision(null);
    setLiveReasoning([]);
    setJob(null);
    setLogs([]);
    try {
      const run = await trainingAgentApi.stream(values, {
        onConnected: () => setLiveOutput("已连接训练 Agent，正在准备模型与工具协议..."),
        onStage: (stage) => {
          setLiveStages((items) => [...items.filter((item) => item.key !== stage.key), stage]);
          setLiveOutput((current) => `${current}\n[阶段] ${stage.label}`.trim());
        },
        onToken: (token) => setLiveOutput((current) => current + token),
        onTool: (tool) => {
          const result = tool.result ?? (tool.error ? { error: tool.error } : null);
          const detail = formatJson(result);
          setLiveTools((items) => [...items, { name: tool.name, outcome: tool.outcome, arguments: tool.arguments ?? {}, result }]);
          setLiveOutput((current) => `${current}\n[工具] ${tool.name} · ${tool.outcome}\n${detail}`.trim());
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
      });
      setSelected(run);
      if (run.status === "failed") {
        message.error(run.error ?? "Training Agent 执行失败");
        await loadRuns();
        return;
      }
      message.success(values.mode === "execute" ? "训练任务已提交" : "训练方案已生成");
      await loadRuns();
    } catch (error) {
      message.error(error instanceof Error ? error.message : "Training Agent 执行失败");
    } finally {
      submittingRef.current = false;
      setSubmitting(false);
    }
  };

  const refreshSelected = async () => {
    if (!selected) return;
    const refreshed = await trainingAgentApi.get(selected.run_id, true);
    setSelected(refreshed);
    await loadRuns();
  };

  const resumeSelected = async () => {
    if (!selected?.job_id || !job || job.status !== "failed") return;
    setResuming(true);
    try {
      const resumedJob = await trainerApi.resumeJob(selected.job_id);
      setJob(resumedJob);
      const refreshed = await trainingAgentApi.get(selected.run_id, true);
      setSelected(refreshed);
      await loadRuns();
      message.success(`已从 epoch ${Number(resumedJob.progress.epoch ?? 0)} 继续训练`);
    } catch (error) {
      message.error(error instanceof Error ? error.message : "断点恢复失败");
    } finally {
      setResuming(false);
    }
  };

  return (
    <div className="page training-agent-page">
      <div className="training-agent-switcher">
        <div>
          <Typography.Title level={3}>自主训练 Agent</Typography.Title>
          <Typography.Text type="secondary">由大模型选择数据集、YOLO 模型与参数，并追踪训练产物。</Typography.Text>
        </div>
        <Segmented<ViewKey>
          value={view}
          onChange={setView}
          options={[
            { value: "run", label: <Space><Activity size={15} />运行中心</Space> },
            { value: "results", label: <Space><History size={15} />结果中心</Space> },
          ]}
        />
      </div>

      {view === "run" ? (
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
          configLocked={submitting || selected?.status === "submitted"}
          onSubmit={submit}
          onRefresh={refreshSelected}
          onResume={resumeSelected}
          onOpenResults={() => setView("results")}
        />
      ) : (
        <ResultsWorkspace
          runs={runs}
          selected={selected}
          job={job}
          logs={logs}
          onSelect={setSelected}
          onRefresh={async () => { await loadRuns(); await refreshSelected(); }}
        />
      )}
    </div>
  );
}

function RunWorkspace({ selected, job, logs, liveStages, liveTools, liveOutput, liveDecision, liveReasoning, datasets, decisionSpace, submitting, resuming, configLocked, onSubmit, onRefresh, onResume, onOpenResults }: {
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
  configLocked: boolean;
  onSubmit: (values: TrainingAgentRequest) => Promise<void>;
  onRefresh: () => Promise<void>;
  onResume: () => Promise<void>;
  onOpenResults: () => void;
}) {
  const [form] = Form.useForm<TrainingAgentRequest>();
  const toolCalls = selected?.tool_calls ?? [];
  const selectedTask = Form.useWatch("task", form) ?? "water_leak";
  const taskDatasets = datasets.filter((item) => item.task === selectedTask);
  const lockedHoldouts = taskDatasets.filter((item) => item.is_holdout_locked);
  const datasetOptions = taskDatasets.filter((item) => item.purpose !== "holdout").map((item) => ({ label: `${item.dataset_id} · ${item.sample_count} samples`, value: item.dataset_id }));
  const holdoutOptions = lockedHoldouts.map((item) => ({ label: `${item.dataset_id} · locked`, value: item.dataset_id }));
  const activeEvents: ToolEvent[] = liveTools.length ? liveTools : toolCalls.map((item) => ({
    name: item.tool,
    outcome: item.outcome,
    arguments: item.arguments,
    result: item.result ?? parseLegacySummary(item.summary),
  }));
  const decision = selected?.plan ?? liveDecision;
  const submitWithUnifiedLimits = async (values: TrainingAgentRequest) => {
    const epochLimit = values.constraints.max_epochs;
    await onSubmit({
      ...values,
      campaign_id: `campaign_${crypto.randomUUID().replace(/-/g, "").slice(0, 12)}`,
      experiment_budget: {
        max_rounds: values.experiment_budget?.max_rounds ?? 3,
        max_total_epochs: values.experiment_budget?.max_total_epochs ?? Math.max(epochLimit * 3, epochLimit),
        min_improvement: values.experiment_budget?.min_improvement ?? 0.005,
        primary_metric: values.experiment_budget?.primary_metric ?? "map50_95",
      },
    });
  };

  return (
    <div className="training-run-workbench">
      <aside className="training-run-config">
        <Card title="训练配置" subtitle={configLocked ? "当前任务运行中，配置已冻结" : "常用参数优先，高级约束按需展开"} icon={<Settings2 size={17} />}>
          {decisionSpace && <Alert className="training-decision-space-alert" type="info" showIcon title={`受约束自主决策 · v${decisionSpace.version}`} description={`数据集/权重从候选集合选择，Epoch、Batch、imgsz、lr0 在注册边界内生成；${decisionSpace.safeguards.length} 项策略门禁。`} />}
          <Form form={form} layout="vertical" disabled={configLocked} onFinish={submitWithUnifiedLimits} initialValues={{
            task: "water_leak", objective: "在控制误报的同时提高召回率", mode: "plan",
            dry_run: true, use_llm_planner: true,
            constraints: { max_epochs: 20, max_batch: 16, device: "auto", seed: 0 },
            experiment_budget: { max_rounds: 3, max_total_epochs: 150, min_improvement: 0.005, primary_metric: "map50_95" },
          }}>
            <Collapse ghost defaultActiveKey={["goal", "data", "capacity"]} items={[
              { key: "goal", label: <Space><Bot size={15} />任务目标</Space>, children: <>
                <Form.Item name="task" label="检测任务" rules={[{ required: true }]}><Select options={TASKS.map((value) => ({ value }))} /></Form.Item>
                <Form.Item name="objective" label="优化目标" rules={[{ required: true }]}><Input.TextArea rows={3} /></Form.Item>
                <Form.Item name="mode" label="运行模式"><Segmented block options={[{ value: "plan", label: "仅规划" }, { value: "execute", label: "规划并训练" }]} /></Form.Item>
              </> },
              { key: "data", label: <Space><Database size={15} />数据与 Holdout</Space>, children: <>
                <Form.Item name="dataset_id" label="训练数据集"><Select allowClear showSearch placeholder="留空由 Agent 选择" options={datasetOptions} optionFilterProp="label" /></Form.Item>
                <Form.Item name="holdout_dataset_id" label="锁定 Holdout"><Select allowClear showSearch placeholder="留空自动选择锁定版本" options={holdoutOptions} optionFilterProp="label" /></Form.Item>
                {!lockedHoldouts.length && <Alert type="info" showIcon title="将自动准备 Holdout" description="执行时优先查找同任务锁定版本；若没有，后端会从所选数据集的 val/holdout 样本创建不可变快照。" />}
                <Form.Item name="baseline_experiment_id" label="基线实验"><Input allowClear placeholder="留空自动选择最佳历史" /></Form.Item>
              </> },
              { key: "capacity", label: <Space><Cpu size={15} />模型、资源与实验预算</Space>, children: <>
                <Form.Item name={["constraints", "preferred_model"]} label="偏好模型"><Select allowClear placeholder="留空由 Agent 自主选择" options={[
                  { value: "yolo11n.pt", label: "YOLO11 Nano" },
                  { value: "yolo11s.pt", label: "YOLO11 Small" },
                  { value: "yolo11m.pt", label: "YOLO11 Medium" },
                  { value: "yolov8n.pt", label: "YOLOv8 Nano" },
                  { value: "yolov8s.pt", label: "YOLOv8 Small" },
                ]} /></Form.Item>
                <Row gutter={8}><Col span={12}><Form.Item name={["constraints", "max_epochs"]} label="单轮 Epoch 上限" extra="每一轮训练不能超过此值"><InputNumber min={1} max={500} style={{ width: "100%" }} /></Form.Item></Col><Col span={12}><Form.Item name={["constraints", "max_batch"]} label="Batch 上限" extra="Agent 不会选择超过此值的 Batch"><InputNumber min={1} max={256} style={{ width: "100%" }} /></Form.Item></Col></Row>
                <Row gutter={8}><Col span={12}><Form.Item name={["experiment_budget", "max_rounds"]} label="最大实验轮数" extra="每轮完成 Holdout 评估后自动决定下一轮"><InputNumber min={1} max={20} style={{ width: "100%" }} /></Form.Item></Col><Col span={12}><Form.Item name={["experiment_budget", "max_total_epochs"]} label="累计 Epoch 预算" extra="整个 Campaign 的训练成本上限"><InputNumber min={1} max={2000} style={{ width: "100%" }} /></Form.Item></Col></Row>
                <Row gutter={8}><Col span={12}><Form.Item name={["constraints", "device"]} label="设备"><Select options={[{ value: "auto" }, { value: "cpu" }, { value: "0", label: "CUDA 0" }]} /></Form.Item></Col><Col span={12}><Form.Item name={["constraints", "seed"]} label="随机种子"><InputNumber min={0} style={{ width: "100%" }} /></Form.Item></Col></Row>
                <Row gutter={8}><Col span={12}><Form.Item name={["experiment_budget", "primary_metric"]} label="主指标"><Select options={["map50_95", "map50", "precision", "recall", "f1"].map((value) => ({ value }))} /></Form.Item></Col><Col span={12}><Form.Item name={["experiment_budget", "min_improvement"]} label="最小提升"><InputNumber min={0} max={1} step={0.001} style={{ width: "100%" }} /></Form.Item></Col></Row>
              </> },
            ]} />
            <div className="training-agent-toggle-row"><Form.Item name="use_llm_planner" label="LLM 工具调用" valuePropName="checked"><Switch /></Form.Item><Form.Item name="dry_run" label="Dry Run" valuePropName="checked"><Switch /></Form.Item></div>
            <Button type="primary" htmlType="submit" loading={submitting} icon={<Play size={15} />} block size="large">
              {configLocked && !submitting ? "Training Agent 运行中" : "运行 Training Agent"}
            </Button>
          </Form>
        </Card>
      </aside>

      <main className="training-run-main">
        <Card title="实时运行" subtitle="规划、工具调用与训练状态" actions={<Space>
          {job?.status === "failed" && Number(job.progress.epoch ?? 0) > 0 && <Button type="primary" icon={<RotateCcw size={14} />} loading={resuming} onClick={() => void onResume()}>断点恢复</Button>}
          <Button icon={<RefreshCw size={14} />} disabled={!selected} onClick={() => void onRefresh()}>刷新</Button>
          <Button disabled={!selected} onClick={onOpenResults}>查看完整结果</Button>
        </Space>}>
          {!selected && !submitting ? <Empty description="尚未运行训练 Agent" /> : (
            <Space orientation="vertical" size={16} style={{ width: "100%" }}>
              <RunHeader run={selected} job={job} submitting={submitting} />
              {selected?.error && <Alert type="error" showIcon title="运行失败" description={selected.error} />}
              {decision && <DecisionSummary plan={decision} />}
              <ExecutionNodes stages={liveStages} tools={activeEvents} reasoning={liveReasoning} plan={decision} analysis={selected?.analysis ?? null} job={job} runStatus={selected?.status ?? null} submitting={submitting} />
              <div><div className="training-agent-section-title"><Bot size={16} />模型事件流</div><pre className="training-model-stream">{liveOutput || (submitting ? "正在连接模型..." : "运行后将在此显示模型事件")}</pre></div>
              <div><div className="training-agent-section-title"><TerminalSquare size={16} />训练日志</div><pre className="training-agent-log">{logs.length ? logs.join("\n") : job ? "训练任务已创建，等待日志..." : "训练提交后将在此实时刷新"}</pre></div>
            </Space>
          )}
        </Card>
      </main>
    </div>
  );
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
  const filtered = useMemo(() => runs.filter((run) => statusFilter === "all" || run.status === statusFilter), [runs, statusFilter]);
  const metrics = selected?.analysis?.normalized_metrics ?? job?.result_metrics ?? {};

  return (
    <Row gutter={[16, 16]} align="top">
      <Col xs={24} xl={8}>
        <Card title="执行历史" actions={<Button icon={<RefreshCw size={14} />} onClick={() => void onRefresh()}>刷新</Button>}>
          <Segmented value={statusFilter} onChange={setStatusFilter} block options={[
            { value: "all", label: `全部 ${runs.length}` },
            { value: "completed", label: "成功" },
            { value: "failed", label: "失败" },
            { value: "submitted", label: "运行中" },
          ]} />
          <List
            className="training-agent-history"
            dataSource={filtered}
            locale={{ emptyText: "暂无执行记录" }}
            renderItem={(run) => <List.Item className={selected?.run_id === run.run_id ? "is-selected" : ""} onClick={() => onSelect(run)}>
              <List.Item.Meta
                avatar={<RunStatusIcon status={run.status} />}
                title={<Space><Typography.Text strong>{run.request.task}</Typography.Text><StatusTag status={run.status} /></Space>}
                description={<Space orientation="vertical" size={1}>
                  <Typography.Text type="secondary">{run.plan?.dataset.dataset_id ?? "未选择数据集"}</Typography.Text>
                  <Typography.Text type="secondary">{formatDate(run.created_at)}</Typography.Text>
                </Space>}
              />
            </List.Item>}
          />
        </Card>
      </Col>

      <Col xs={24} xl={16}>
        {!selected ? <Card><Empty description="选择一条执行历史查看结果" /></Card> : <Space orientation="vertical" size={16} style={{ width: "100%" }}>
          <Card title="运行结果" actions={<Space><StatusTag status={selected.status} /><Typography.Text code>{selected.run_id}</Typography.Text></Space>}>
            {selected.error && <Alert type="error" showIcon title={selected.error} />}
            <Descriptions size="small" bordered column={{ xs: 1, md: 2 }}>
              <Descriptions.Item label="训练 Job">{selected.job_id ?? "仅规划，未训练"}</Descriptions.Item>
              <Descriptions.Item label="数据集版本">{selected.plan?.dataset.dataset_id ?? "-"}</Descriptions.Item>
              <Descriptions.Item label="YOLO 权重">{String(selected.plan?.hyper_params.base_weights ?? "-")}</Descriptions.Item>
              <Descriptions.Item label="模型名称">{selected.plan?.model_name ?? "-"}</Descriptions.Item>
              <Descriptions.Item label="规划器">{selected.plan?.planner ?? "-"}</Descriptions.Item>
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

          <Card title="模型权重与训练产物" actions={job?.dry_run && <Tag color="orange">Dry Run</Tag>}>
            {!job ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="该记录没有关联训练产物" /> : <div className="training-agent-artifacts">
              <ArtifactRow icon={<Weight size={17} />} title="模型权重" path={job.weights_path} download />
              <ArtifactRow icon={<Box size={17} />} title="Artifact 目录" path={job.artifact_uri} />
              <ArtifactRow icon={<FileChartColumn size={17} />} title="指标文件" path={job.metrics_path} />
              <ArtifactRow icon={<TerminalSquare size={17} />} title="训练日志" path={job.log_path} />
            </div>}
          </Card>

          <Card title="工具调用与审计">
            <Table
              size="small"
              pagination={false}
              rowKey={(_, index) => String(index)}
              dataSource={selected.tool_calls}
              columns={[
                { title: "工具", dataIndex: "tool", width: 210 },
                { title: "状态", dataIndex: "outcome", width: 90, render: (value) => <Tag color={value === "succeeded" ? "green" : "red"}>{value}</Tag> },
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
    <div><Typography.Title level={4}>{status === "planning" ? "Agent 正在决策" : run?.plan?.model_name ?? "Training Agent"}</Typography.Title><Typography.Text type="secondary">{run?.run_id ?? "正在调用数据集与运行环境工具"}</Typography.Text></div>
    <div className="training-agent-run-status"><StatusTag status={status} />{job?.dry_run && <Tag color="orange">Dry Run</Tag>}</div>
  </div>;
}

function DecisionSummary({ plan }: { plan: NonNullable<TrainingAgentRun["plan"]> }) {
  return <div className="training-agent-plan-grid">
    <Statistic title="数据集版本" value={plan.dataset.dataset_id} />
    <Statistic title="基础权重" value={String(plan.hyper_params.base_weights ?? "-")} />
    <Statistic title="Epochs" value={Number(plan.hyper_params.epochs ?? 0)} />
    <Statistic title="Batch" value={Number(plan.hyper_params.batch ?? 0)} />
  </div>;
}

function ExecutionNodes({ stages, tools, reasoning, plan, analysis, job, runStatus, submitting }: {
  stages: Array<{ key: string; label: string }>;
  tools: ToolEvent[];
  reasoning: ReasoningEvent[];
  plan: TrainingAgentRun["plan"] | null;
  analysis: TrainingAgentRun["analysis"] | null;
  job: TrainingJob | null;
  runStatus: TrainingAgentRun["status"] | null;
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
    { key: "data", label: "数据集审计", names: ["list_dataset_versions"] },
    { key: "context", label: "环境与历史", names: ["inspect_training_runtime", "list_training_history"] },
    { key: "decision", label: "方案决策与门禁", names: ["finalize_training_plan"] },
    { key: "submit", label: "训练提交", names: ["export_yolo_dataset", "submit_yolo_training"] },
    { key: "training", label: "YOLO 训练", names: [] },
    { key: "holdout", label: "锁定 Holdout 评估", names: ["evaluate_locked_holdout"] },
    { key: "review", label: "指标与结果分析", names: ["inspect_training_result", "finalize_training_analysis", "launch_next_experiment_round"] },
  ];
  const hasFailure = (items: typeof tools) => items.some((item) => item.outcome === "failed");
  const toolSucceeded = (name: string) => tools.some((item) => item.name === name && item.outcome === "succeeded");
  const rawCompleted = definitions.map((node) => {
    if (node.key === "data") return toolSucceeded("list_dataset_versions");
    if (node.key === "context") return toolSucceeded("inspect_training_runtime") && toolSucceeded("list_training_history");
    if (node.key === "decision") return plan != null && (toolSucceeded("finalize_training_plan") || toolSucceeded("submit_yolo_training"));
    if (node.key === "submit") return toolSucceeded("submit_yolo_training");
    if (node.key === "training") return job?.status === "succeeded";
    if (node.key === "holdout") return toolSucceeded("evaluate_locked_holdout");
    if (node.key === "review") return runStatus === "completed" && analysis != null && analysis.status === "succeeded";
    return false;
  });
  const completed = rawCompleted.map((done, index) => done && rawCompleted.slice(0, index).every(Boolean));
  const activeIndex = completed.findIndex((done) => !done);
  return <div>
    <div className="training-agent-section-title"><BrainCircuit size={16} />执行节点</div>
    <div className="training-node-flow">
      {definitions.map((node, index) => {
        const nodeTools = tools.filter((item) => node.names.includes(item.name));
        const nodeReasoning = reasoning.filter((item) => item.node === node.key);
        const isTraining = node.key === "training";
        const isDone = completed[index];
        const isFailed = isTraining ? job?.status === "failed" : hasFailure(nodeTools);
        const hasCurrentActivity = submitting || (isTraining && job != null && ["pending", "running"].includes(job.status)) || (node.key === "holdout" && job?.status === "succeeded" && runStatus === "submitted");
        const isRunning = !isDone && !isFailed && index === activeIndex && hasCurrentActivity;
        const isExpanded = expandedNodes.has(node.key);
        return <div key={node.key} className={`training-node is-${isFailed ? "failed" : isDone ? "done" : isRunning ? "running" : "pending"}`}>
          <div className="training-node__rail"><span>{isDone ? "✓" : index + 1}</span></div>
          <div className="training-node__content">
            <div className="training-node__title"><strong>{node.label}</strong><Tag color={isFailed ? "red" : isDone ? "green" : isRunning ? "blue" : "default"}>{isFailed ? "失败" : isDone ? "完成" : isRunning ? "执行中" : "等待"}</Tag></div>
            {isTraining && job && <div className="training-node__job"><Progress percent={trainingProgress(job)} size="small" status={job.status === "failed" ? "exception" : job.status === "succeeded" ? "success" : "active"} /><span>{trainingProgressLabel(job)} · {job.execution_backend ?? "pending"}</span></div>}
            <Button className="training-node__expand" type="text" size="small" title={isExpanded ? "收起节点详情" : "展开节点详情"} aria-label={isExpanded ? "收起节点详情" : "展开节点详情"} icon={isExpanded ? <ChevronDown size={15} /> : <ChevronRight size={15} />} onClick={() => toggleNode(node.key)}>{isExpanded ? "收起" : "展开"}</Button>
            {isExpanded && <div className="training-node__details">
            {nodeTools.map((tool, toolIndex) => <div key={`${tool.name}-${toolIndex}`} className="training-node__tool"><div><Activity size={13} /><strong>{tool.name}</strong><Tag color={tool.outcome === "failed" ? "red" : "green"}>{tool.outcome}</Tag></div><span className="training-node__json-label">调用参数</span><pre>{formatJson(tool.arguments)}</pre><span className="training-node__json-label">执行结果</span><pre>{formatJson(tool.result)}</pre></div>)}
            {nodeReasoning.map((item, reasonIndex) => <div key={`${node.key}-reason-${reasonIndex}`} className="training-node__reasoning"><strong>决策分析</strong><p>{item.summary}</p>{item.sources.length > 0 && <><span>查看来源</span><ul>{item.sources.map((source) => <li key={source}><code>{source}</code></li>)}</ul></>}{item.observations.length > 0 && <><span>关键事实</span><ul>{item.observations.map((fact) => <li key={fact}>{fact}</li>)}</ul></>}</div>)}
            {node.key === "decision" && plan && <div className="training-node__decision"><strong>最终参数</strong><p>{plan.dataset.dataset_id} · {String(plan.hyper_params.base_weights)} · {String(plan.hyper_params.epochs)} epochs · batch {String(plan.hyper_params.batch)}</p><p>{plan.planner_rationale}</p></div>}
            {node.key === "review" && analysis && <div className="training-node__decision"><strong>分析结论</strong><p>{analysis.headline}</p><p>{analysis.ready_for_review ? "已达到评审条件" : "尚未达到评审条件"}</p></div>}
            {!nodeTools.length && !isTraining && isRunning && <span className="training-agent-muted">{stages[stages.length - 1]?.label ?? "等待 Agent 调用工具"}</span>}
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

function ArtifactRow({ icon, title, path, download = false }: { icon: React.ReactNode; title: string; path: string | null; download?: boolean }) {
  const url = artifactUrl(path);
  return <div className="training-agent-artifact-row">
    <div className="training-agent-artifact-icon">{icon}</div>
    <div><Typography.Text strong>{title}</Typography.Text><Typography.Text type="secondary" copyable={Boolean(path)}>{path ?? "未生成"}</Typography.Text></div>
    {url && <Button type="link" href={url} target="_blank" download={download}>打开</Button>}
  </div>;
}

function RunStatusIcon({ status }: { status: string }) {
  if (status === "completed") return <CheckCircle2 color="#16a34a" size={22} />;
  if (status === "failed") return <CheckCircle2 color="#dc2626" size={22} />;
  return <Clock3 color="#2563eb" size={22} />;
}

function StatusTag({ status }: { status: string }) {
  const color = status === "completed" || status === "succeeded" ? "green" : status === "failed" ? "red" : status === "planned" ? "blue" : "processing";
  const labels: Record<string, string> = { completed: "已完成", succeeded: "成功", failed: "失败", submitted: "训练中", planned: "已规划", planning: "决策中", idle: "空闲" };
  return <Tag color={color}>{labels[status] ?? status}</Tag>;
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
  const stage = String(job.progress.stage ?? job.status);
  const currentEpoch = Number(job.progress.current_epoch ?? job.progress.epoch ?? 0);
  const epochs = Number(job.progress.epochs ?? job.hyper_params.epochs ?? 0);
  const batch = Number(job.progress.batch ?? 0);
  const batches = Number(job.progress.batches ?? 0);
  const epochText = epochs > 0 ? `epoch ${currentEpoch}/${epochs}` : "";
  const batchText = batch > 0 && batches > 0 ? `batch ${batch}/${batches}` : "";
  return [stage, epochText, batchText].filter(Boolean).join(" · ");
}

function normalizeTrainingLogs(lines: string[]): string[] {
  return lines.filter((line) => !line.includes("training still running; waiting for") || !line.includes("results.csv"));
}

function artifactUrl(path: string | null): string | null {
  if (!path) return null;
  const normalized = path.replace(/\\/g, "/");
  if (!normalized.startsWith("data/")) return null;
  return `${API_BASE_URL}/${normalized}`;
}

function metricLabel(key: string): string {
  const labels: Record<string, string> = { map50: "mAP50", map50_95: "mAP50-95", precision: "Precision", recall: "Recall", f1: "F1", fitness: "Fitness" };
  return labels[key] ?? key;
}

function formatDate(value: string | null | undefined): string {
  if (!value) return "-";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString("zh-CN", { hour12: false });
}

function isActive(status: string): boolean {
  return status === "submitted";
}

function formatJson(result: unknown): string {
  if (result == null) return "null";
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
