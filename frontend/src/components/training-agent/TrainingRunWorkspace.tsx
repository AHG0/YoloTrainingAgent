import { useEffect, useMemo, useState } from "react";
import {
  Alert, App as AntApp, Button, Collapse, Col, Descriptions, Empty, Form, Input,
  InputNumber, Progress, Row, Segmented, Select, Space, Switch, Tag, Typography,
} from "antd";
import {
  Activity, Bot, BrainCircuit, CheckCircle2, ChevronDown, ChevronRight, Cpu, Database, FileChartColumn,
  Play, RefreshCw, RotateCcw, Settings2, TerminalSquare,
} from "lucide-react";

import type { DatasetVersion, TrainingJob } from "../../types";
import type { TrainingAgentRequest, TrainingAgentRun, TrainingDecisionSpace } from "../../types/trainingAgent";
import type { ReasoningEvent, ToolEvent } from "../../hooks/useTrainingRunSession";
import { formatJson } from "../../lib/formatters";
import { Card } from "../Card";
import {
  displayChineseNarrative, isFailureOutcome, isSuccessOutcome,
  outcomeLabel, plannerLabel, StatusTag, TRAINING_TASK_LABELS, TRAINING_TASKS,
} from "./presentation";

const TASKS = TRAINING_TASKS;
const TASK_LABELS = TRAINING_TASK_LABELS;

export function TrainingRunWorkspace({ selected, job, logs, liveStages, liveTools, liveOutput, liveDecision, liveReasoning, datasets, decisionSpace, submitting, resuming, deciding, submitError, jobLoadError, configLocked, onSubmit, onRefresh, onResume, onDecide, onOpenResults }: {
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
  deciding: boolean;
  submitError: string | null;
  jobLoadError: string | null;
  configLocked: boolean;
  onSubmit: (values: TrainingAgentRequest) => Promise<void>;
  onRefresh: () => Promise<void>;
  onResume: () => Promise<void>;
  onDecide: (decision: "approve" | "reject") => void;
  onOpenResults: () => void;
}) {
  const { message } = AntApp.useApp();
  const [form] = Form.useForm<TrainingAgentRequest>();
  const [configMode, setConfigMode] = useState<"quick" | "advanced">("quick");
  const [activeConfigPanels, setActiveConfigPanels] = useState<string[]>(["goal"]);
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
  const persistedEvents: ToolEvent[] = toolCalls.map((item) => ({
    name: item.tool,
    outcome: item.outcome,
    arguments: item.arguments,
    result: item.result ?? parseLegacySummary(item.summary),
    origin: item.origin,
    executionSource: item.execution_source,
    latencyMs: item.latency_ms,
    callId: item.call_id,
  }));
  const persistedEventKeys = new Set(persistedEvents.map(toolEventKey));
  const activeEvents: ToolEvent[] = [...persistedEvents, ...liveTools.filter((item) => !persistedEventKeys.has(toolEventKey(item)))];
  const decision = selected?.plan ?? liveDecision;
  const historicalReasoning = persistedReasoning(selected);
  const reasoningKeys = new Set(historicalReasoning.map((item) => `${item.node}:${item.summary}`));
  const reasoningEvents = [...historicalReasoning, ...liveReasoning.filter((item) => !reasoningKeys.has(`${item.node}:${item.summary}`))];
  const modelOutput = liveOutput || persistedModelOutput(selected);
  const submitWithUnifiedLimits = async (values: TrainingAgentRequest) => {
    // Collapse lazily mounts inactive panels, so onFinish may only contain the
    // currently rendered fields. Read the complete Form store and merge safe
    // defaults before constructing the API contract.
    const stored = form.getFieldsValue(true) as TrainingAgentRequest;
    const constraints = Object.assign({
      max_epochs: 20,
      max_batch: 16,
      device: "auto",
      seed: 0,
    }, stored.constraints ?? {}, values.constraints ?? {});
    const budget: Partial<NonNullable<TrainingAgentRequest["experiment_budget"]>> = Object.assign(
      {}, stored.experiment_budget ?? {}, values.experiment_budget ?? {},
    );
    const completeValues = { ...stored, ...values, constraints, experiment_budget: budget };
    const epochLimit = constraints.max_epochs;
    await onSubmit({
      ...completeValues,
      campaign_id: `campaign_${crypto.randomUUID().replace(/-/g, "").slice(0, 12)}`,
      experiment_budget: {
        max_rounds: budget.max_rounds ?? 3,
        max_total_epochs: budget.max_total_epochs ?? Math.max(epochLimit * 3, epochLimit),
        max_gpu_hours: budget.max_gpu_hours ?? 24,
        max_failed_rounds: budget.max_failed_rounds ?? 2,
        no_improvement_patience: budget.no_improvement_patience ?? 2,
        prune_regression_margin: budget.prune_regression_margin ?? 0.15,
        min_improvement: budget.min_improvement ?? 0.005,
        primary_metric: budget.primary_metric ?? "map50_95",
        search_strategy: budget.search_strategy ?? "hybrid",
      },
    });
  };
  const revealValidationErrors = ({ errorFields }: { errorFields: Array<{ name: Array<string | number> }> }) => {
    const panels = new Set(activeConfigPanels);
    for (const field of errorFields) {
      const root = String(field.name[0] ?? "");
      if (["task", "objective", "mode"].includes(root)) panels.add("goal");
      else if (["dataset_id", "development_dataset_id", "release_holdout_dataset_id", "baseline_experiment_id"].includes(root)) panels.add("data");
      else panels.add("capacity");
    }
    setActiveConfigPanels([...panels]);
    message.warning("请先完成标红的训练配置");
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
    <div className={`training-run-workbench ${configLocked ? "has-active-run" : ""}`}>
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
          <Form form={form} layout="vertical" disabled={configLocked} onFinish={submitWithUnifiedLimits} onFinishFailed={revealValidationErrors} initialValues={{
            task: "water_leak", objective: "在控制误报的同时提高召回率", mode: "plan",
            use_llm_planner: true,
            evaluation_protocol: "separated_v2",
            constraints: { max_epochs: 20, max_batch: 16, device: "auto", seed: 0 },
            experiment_budget: { max_rounds: 3, max_total_epochs: 150, max_gpu_hours: 24, max_failed_rounds: 2, no_improvement_patience: 2, prune_regression_margin: 0.15, min_improvement: 0.005, primary_metric: "map50_95", search_strategy: "hybrid" },
          }}>
            <Collapse className={configMode === "quick" ? "training-config-collapse--quick" : ""} ghost activeKey={activeConfigPanels} onChange={(keys) => setActiveConfigPanels((Array.isArray(keys) ? keys : [keys]).map(String))} items={[
              { key: "goal", forceRender: true, label: <Space><Bot size={15} />任务目标</Space>, children: <>
                <Form.Item name="task" label="检测任务" rules={[{ required: true }]}><Select options={TASKS.map((value) => ({ value, label: TASK_LABELS[value] ?? value }))} /></Form.Item>
                <Form.Item name="objective" label="优化目标" rules={[{ required: true }]}><Input.TextArea rows={3} /></Form.Item>
                <Form.Item name="mode" label="运行模式"><Segmented block options={[{ value: "plan", label: "仅规划" }, { value: "execute", label: "规划并训练" }]} /></Form.Item>
              </> },
              { key: "data", forceRender: true, label: <Space><Database size={15} />数据与隔离评估</Space>, children: <>
                <Form.Item name="dataset_id" label="训练数据集"><Select allowClear showSearch placeholder="留空由系统自动选择" options={datasetOptions} optionFilterProp="label" /></Form.Item>
                <Form.Item name="development_dataset_id" label="开发验证集" rules={[{ required: selectedMode === "execute" && configMode === "advanced", message: "请选择只用于调参的开发验证集" }]}><Select showSearch allowClear placeholder="执行模式用于多轮调参，不参与发布盲测" options={developmentOptions} optionFilterProp="label" /></Form.Item>
                <Form.Item name="release_holdout_dataset_id" label="独立发布测试集" rules={[{ required: selectedMode === "execute" && configMode === "advanced", message: "请选择独立发布测试集" }]}><Select showSearch allowClear placeholder="仅用于最终发布检查" options={releaseOptions} optionFilterProp="label" /></Form.Item>
                <Form.Item name="evaluation_protocol" hidden><Input /></Form.Item>
                {selectedMode === "execute" && (!developmentOptions.length || !releaseHoldouts.length) && <Alert type="warning" showIcon title="缺少独立评估数据" description="开发验证可以使用训练数据自带的验证集；发布测试集必须锁定并与训练数据隔离。系统还会检查重复图片，防止结果失真。" />}
                <Form.Item name="baseline_experiment_id" label="历史对照实验"><Input allowClear placeholder="留空自动选择最佳历史结果" /></Form.Item>
              </> },
              { key: "capacity", forceRender: true, label: <Space><Cpu size={15} />模型、资源与实验预算</Space>, children: <>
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
          {!selected && !submitting && !submitError && !liveOutput ? <HarnessEmptyState /> : (
            <Space orientation="vertical" size={16} style={{ width: "100%" }}>
              <RunHeader run={selected} job={job} submitting={submitting} />
              {(selected?.status === "awaiting_approval" || selected?.status === "planned") && (
                <Alert
                  type="warning"
                  showIcon
                  title={selected.status === "awaiting_approval" ? "方案已冻结，等待人工审批（plan → execute）" : "plan 阶段已完成，尚未进入 execute 阶段"}
                  description={selected.status === "awaiting_approval"
                    ? "批准后才会创建实验、导出数据集并提交 GPU 训练；拒绝则本次运行终止且不占用训练资源。"
                    : "批准后将基于当前已冻结方案进入 execute 阶段并提交训练。"}
                  action={<Space wrap>
                    <Button type="primary" loading={deciding} onClick={() => onDecide("approve")}>
                      {selected.status === "awaiting_approval" ? "批准执行" : "基于方案执行训练"}
                    </Button>
                    <Button danger disabled={deciding} onClick={() => onDecide("reject")}>拒绝</Button>
                  </Space>}
                />
              )}
              {submitError && <Alert type="error" showIcon title="自主训练启动失败" description={submitError} action={<Button size="small" onClick={() => form.submit()}>重试</Button>} />}
              {jobLoadError && <Alert type="warning" showIcon title="实时状态暂时不可用" description={jobLoadError} />}
              {selected?.error && <Alert type="error" showIcon title="运行失败" description={selected.error} />}
              <HarnessRunOverview run={selected} plan={decision} tools={activeEvents} job={job} submitting={submitting} />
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

function HarnessEmptyState() {
  const steps = [
    { title: "构建上下文", detail: "读取任务、数据、环境和历史基线", icon: <Database size={18} /> },
    { title: "自主决策", detail: "模型选择数据集、权重与完整参数", icon: <BrainCircuit size={18} /> },
    { title: "约束检查", detail: "校验参数边界、成本和数据隔离", icon: <Settings2 size={18} /> },
    { title: "工具执行", detail: "记录每次调用的输入、结果与耗时", icon: <Activity size={18} /> },
    { title: "训练与恢复", detail: "持久队列执行，并保存训练检查点", icon: <RotateCcw size={18} /> },
    { title: "评估门禁", detail: "独立验证、历史对比并给出结论", icon: <FileChartColumn size={18} /> },
  ];
  return <div className="training-harness-empty">
    <div className="training-harness-empty__intro">
      <div className="training-agent-run-icon"><Bot size={24} /></div>
      <div><Typography.Title level={4}>受约束的自主训练流程已就绪</Typography.Title><Typography.Text type="secondary">开始后，页面会实时展示模型依据、工具调用、训练进度、恢复点和最终门禁。</Typography.Text></div>
    </div>
    <div className="training-harness-empty__flow">
      {steps.map((step, index) => <div key={step.title} className="training-harness-empty__step">
        <span>{step.icon}</span>
        <div><b>{index + 1}. {step.title}</b><small>{step.detail}</small></div>
      </div>)}
    </div>
    <div className="training-harness-empty__assurance">
      <div><CheckCircle2 size={16} /><span><b>可约束</b>参数和预算超限会在训练前阻断</span></div>
      <div><CheckCircle2 size={16} /><span><b>可审计</b>保存脱敏上下文、版本和完整工具轨迹</span></div>
      <div><CheckCircle2 size={16} /><span><b>可恢复</b>API 重启不影响独立 Worker 中的训练任务</span></div>
    </div>
  </div>;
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

function HarnessRunOverview({ run, plan, tools, job, submitting }: {
  run: TrainingAgentRun | null;
  plan: TrainingAgentRun["plan"] | null;
  tools: ToolEvent[];
  job: TrainingJob | null;
  submitting: boolean;
}) {
  const persistedCalls = run?.tool_calls ?? [];
  const totalCalls = persistedCalls.length || tools.length;
  const succeededCalls = persistedCalls.length
    ? persistedCalls.filter((item) => isSuccessOutcome(item.outcome)).length
    : tools.filter((item) => isSuccessOutcome(item.outcome)).length;
  const failedCalls = persistedCalls.length
    ? persistedCalls.filter((item) => isFailureOutcome(item.outcome)).length
    : tools.filter((item) => isFailureOutcome(item.outcome)).length;
  const skippedCalls = persistedCalls.length
    ? persistedCalls.filter((item) => item.outcome === "skipped").length
    : tools.filter((item) => item.outcome === "skipped").length;
  const executedCalls = Math.max(0, totalCalls - skippedCalls);
  const nativeCalls = persistedCalls.filter((item) => item.origin === "llm_native").length;
  const recoveryCalls = persistedCalls.filter((item) => item.origin === "protocol_recovery" || String(item.origin).includes("recovery")).length;
  const context = asRecord(run?.decision_context);
  const invocations = Array.isArray(context?.invocations) ? context.invocations : [];
  const runtimeVersion = run?.runtime_version ?? {};
  const request = run?.request;
  const budget = request?.experiment_budget;
  const checkpointEpoch = Number(job?.progress?.epoch ?? 0);
  const resumeAvailable = job?.progress?.resume_available === true;
  const validationComplete = Boolean(run?.analysis?.status === "succeeded");
  const guardState = run?.error ? "failed" : plan ? "passed" : submitting || run?.status === "planning" ? "running" : "pending";
  const toolState = failedCalls > 0 ? "failed" : totalCalls > 0 && plan ? "passed" : submitting ? "running" : "pending";
  const trainingState = job?.status === "succeeded" ? "passed" : isFailureOutcome(job?.status) ? "failed" : job ? "running" : request?.mode === "plan" && plan ? "skipped" : "pending";
  const reviewState = validationComplete ? "passed" : run?.status === "failed" ? "failed" : job?.status === "succeeded" ? "running" : request?.mode === "plan" && plan ? "skipped" : "pending";
  const cards = [
    { key: "context", title: "输入上下文", value: invocations.length ? `${invocations.length} 次模型调用` : submitting ? "正在构建" : "等待运行", state: invocations.length ? "passed" : submitting ? "running" : "pending", detail: context?.builder_version ? `构建版本 ${String(context.builder_version)}` : "运行时保存脱敏快照" },
    { key: "guard", title: "约束与预算", value: guardState === "passed" ? "检查通过" : guardState === "failed" ? "已阻断" : guardState === "running" ? "正在检查" : "等待决策", state: guardState, detail: budget ? `最多 ${budget.max_rounds} 次实验 / ${budget.max_gpu_hours} GPU 小时` : "参数边界与成本上限" },
    { key: "tools", title: "工具执行", value: totalCalls ? `${succeededCalls}/${executedCalls} 成功` : submitting ? "正在调用" : "尚未调用", state: toolState, detail: persistedCalls.length ? `跳过 ${skippedCalls} 次 · 模型自主 ${nativeCalls} 次 · 协议恢复 ${recoveryCalls} 次` : "保留输入、结果与耗时" },
    { key: "checkpoint", title: "训练与恢复", value: trainingState === "passed" ? "训练完成" : trainingState === "failed" ? "训练失败" : trainingState === "running" ? `第 ${checkpointEpoch} 轮` : trainingState === "skipped" ? "仅规划" : "等待提交", state: trainingState, detail: resumeAvailable ? "可从检查点恢复" : job ? `${executionBackendLabel(job.execution_backend)} 持久任务` : "任务由独立 Worker 执行" },
    { key: "review", title: "评估门禁", value: reviewState === "passed" ? (run?.analysis?.ready_for_review ? "允许评审" : "评估完成") : reviewState === "failed" ? "未通过" : reviewState === "running" ? "正在评估" : reviewState === "skipped" ? "仅规划" : "等待训练", state: reviewState, detail: request?.release_holdout_dataset_id ? "开发验证与发布测试隔离" : "训练后独立复盘" },
  ];
  return <section className="training-harness" aria-label="本次运行保障">
    <div className="training-agent-section-title"><CheckCircle2 size={16} />本次运行保障</div>
    <div className="training-harness__grid">
      {cards.map((item) => <div key={item.key} className={`training-harness__item is-${item.state}`}>
        <div><strong>{item.title}</strong><HarnessStateTag state={item.state} /></div>
        <b>{item.value}</b>
        <span>{item.detail}</span>
      </div>)}
    </div>
    {(run || plan) && <Collapse className="training-harness__evidence" ghost items={[{
      key: "evidence",
      label: "查看审计与版本证据",
      children: <>
        <Descriptions size="small" bordered column={{ xs: 1, md: 2, xl: 4 }}>
          <Descriptions.Item label="运行编号"><Typography.Text copyable>{run?.run_id ?? "实时运行"}</Typography.Text></Descriptions.Item>
          <Descriptions.Item label="决策方式">{plannerLabel(plan?.planner)}</Descriptions.Item>
          <Descriptions.Item label="工具成功率">{executedCalls ? `${((succeededCalls / executedCalls) * 100).toFixed(1)}%` : "-"}</Descriptions.Item>
          <Descriptions.Item label="失败调用">{failedCalls}</Descriptions.Item>
          <Descriptions.Item label="Agent 版本"><Typography.Text copyable>{String(runtimeVersion.agent_version ?? "-")}</Typography.Text></Descriptions.Item>
          <Descriptions.Item label="Prompt 版本"><Typography.Text copyable>{String(runtimeVersion.prompt_version ?? "-")}</Typography.Text></Descriptions.Item>
          <Descriptions.Item label="决策空间"><Typography.Text copyable>{String(runtimeVersion.decision_space_version ?? "-")}</Typography.Text></Descriptions.Item>
          <Descriptions.Item label="工具规则"><Typography.Text copyable>{String(runtimeVersion.tool_schema_version ?? "-")}</Typography.Text></Descriptions.Item>
        </Descriptions>
        {context && <div className="training-harness__snapshot"><Typography.Text strong>模型输入快照（已脱敏）</Typography.Text><pre className="harness-json">{formatJson(context)}</pre></div>}
      </>,
    }]} />}
  </section>;
}

function HarnessStateTag({ state }: { state: string }) {
  const config: Record<string, { color: string; label: string }> = {
    passed: { color: "green", label: "正常" },
    running: { color: "blue", label: "进行中" },
    failed: { color: "red", label: "异常" },
    skipped: { color: "default", label: "未执行" },
    pending: { color: "default", label: "等待" },
  };
  const item = config[state] ?? config.pending;
  return <Tag color={item.color}>{item.label}</Tag>;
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
    { key: "data", label: "输入与数据检查", names: ["list_dataset_versions", "list_datasets", "inspect_dataset", "inspect_dataset_quality"] },
    { key: "context", label: "环境、历史与上下文", names: ["inspect_training_runtime", "list_training_history", "inspect_runtime_and_plan_hyperparameters"] },
    { key: "decision", label: "受约束方案决策", names: ["training_agent", "training_agent_protocol", "training_agent_protocol_recovery", "rank_training_candidate", "validate_benchmark_candidate", "finalize_training_plan"] },
    { key: "submit", label: "持久训练任务提交", names: ["export_yolo_dataset", "submit_yolo_training"] },
    { key: "training", label: "模型训练与检查点", names: [] },
    { key: "holdout", label: "独立验证", names: ["evaluate_locked_holdout", "retry_development_evaluation", "prune_experiment_candidate"] },
    { key: "review", label: "结果复盘与门禁", names: ["result_reviewer_protocol", "result_reviewer_protocol_recovery", "inspect_training_result", "analyze_training_result", "finalize_training_analysis", "deterministic_training_analysis", "finalize_experiment_analysis", "launch_next_experiment_round", "repair_result_review"] },
  ];
  const hasFailure = (items: typeof tools) => {
    let lastFailure = -1;
    items.forEach((item, index) => { if (isFailureOutcome(item.outcome)) lastFailure = index; });
    return lastFailure >= 0 && !items.slice(lastFailure + 1).some((item) => isSuccessOutcome(item.outcome));
  };
  const toolSucceeded = (name: string) => tools.some((item) => item.name === name && isSuccessOutcome(item.outcome));
  const hasPlan = plan != null;
  const hasSubmittedJob = job != null || toolSucceeded("submit_yolo_training");
  const workflowCompleted = runStatus === "completed" && isSuccessOutcome(analysis?.status);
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
  const jobIsActive = Boolean(job && ["pending", "running"].includes(job.status));
  const workflowActive = submitting || runStatus === "planning" || (runStatus === "submitted" && (!job || jobIsActive));
  const activeNodeKey = activeIndex >= 0 ? definitions[activeIndex]?.key : null;
  useEffect(() => {
    if (!activeNodeKey || (!workflowActive && runStatus !== "failed")) return;
    setExpandedNodes((current) => {
      if (current.has(activeNodeKey)) return current;
      const next = new Set(current);
      next.add(activeNodeKey);
      return next;
    });
  }, [activeNodeKey, workflowActive, runStatus]);
  const knownToolNames = new Set(definitions.flatMap((node) => node.names));
  const unmatchedTools = tools.filter((item) => !knownToolNames.has(item.name));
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
            {isTraining && job && <div className="training-node__job"><Progress aria-label={`训练进度 ${trainingProgress(job)}%`} percent={trainingProgress(job)} size="small" status={isFailureOutcome(job.status) ? "exception" : job.status === "succeeded" ? "success" : job.status === "running" ? "active" : "normal"} /><span>{trainingProgressLabel(job)} · {executionBackendLabel(job.execution_backend)}</span></div>}
            <Button className="training-node__expand" type="text" size="small" title={isExpanded ? "收起节点详情" : "展开节点详情"} aria-label={`${isExpanded ? "收起" : "展开"}${node.label}详情`} aria-expanded={isExpanded} aria-controls={detailsId} icon={isExpanded ? <ChevronDown size={15} /> : <ChevronRight size={15} />} onClick={() => toggleNode(node.key)}>{isExpanded ? "收起" : "展开"}</Button>
            {isExpanded && <div id={detailsId} className="training-node__details">
            {nodeTools.map((tool, toolIndex) => <ToolEventDetails key={tool.callId ?? `${tool.name}-${toolIndex}`} tool={tool} />)}
            {isTraining && job?.effective_train_args && Object.keys(job.effective_train_args).length > 0 && <div className="training-node__tool"><div><Activity size={13} /><strong>最终生效训练参数</strong><Tag color="blue">已生效</Tag></div><span className="training-node__json-label">训练参数</span><pre>{formatJson(job.effective_train_args)}</pre></div>}
            {nodeReasoning.map((item, reasonIndex) => <div key={`${node.key}-reason-${reasonIndex}`} className="training-node__reasoning"><strong>决策分析</strong><p>{displayChineseNarrative(item.summary)}</p>{item.sources.length > 0 && <><span>查看来源</span><ul>{item.sources.map((source) => <li key={source}><code>{source}</code></li>)}</ul></>}{item.observations.length > 0 && <><span>关键事实</span><ul>{item.observations.map((fact) => <li key={fact}>{displayChineseNarrative(fact, "已记录一项技术事实，详情请查看审计数据。")}</li>)}</ul></>}</div>)}
            {node.key === "decision" && plan && <div className="training-node__decision"><strong>最终参数</strong><p>{plan.dataset.dataset_id} · {String(plan.hyper_params.base_weights)} · 训练 {String(plan.hyper_params.epochs)} 轮 · 每批 {String(plan.hyper_params.batch)} 张</p><p>{displayChineseNarrative(plan.planner_rationale)}</p></div>}
            {node.key === "review" && analysis && <div className="training-node__decision"><strong>分析结论</strong><p>{displayChineseNarrative(analysis.headline)}</p><p>{analysis.ready_for_review ? "已达到评审条件" : "尚未达到评审条件"}</p></div>}
            {!nodeTools.length && !isTraining && isRunning && <span className="training-agent-muted">{stages[stages.length - 1]?.label ?? "等待系统执行下一步"}</span>}
            {!nodeTools.length && !isTraining && isDone && <span className="training-agent-muted">已由后续结果确认完成；该历史记录没有保留此步骤的详细内容。</span>}
            {isSkipped && <span className="training-agent-muted">当前为仅规划模式，不会提交或执行真实训练。</span>}
            </div>}
          </div>
        </div>;
      })}
    </div>
    {unmatchedTools.length > 0 && <Collapse className="training-harness__evidence" ghost items={[{
      key: "other-tools",
      label: `其他系统调用（${unmatchedTools.length}）`,
      children: unmatchedTools.map((tool, index) => <ToolEventDetails key={tool.callId ?? `${tool.name}-${index}`} tool={tool} />),
    }]} />}
  </div>;
}

function ToolEventDetails({ tool }: { tool: ToolEvent }) {
  const originLabels: Record<string, string> = {
    llm_native: "模型自主调用",
    protocol_recovery: "协议恢复",
    runtime_controlled: "运行时控制",
    policy: "策略检查",
    system: "系统调用",
  };
  return <div className="training-node__tool">
    <div>
      <Activity size={13} /><strong>{tool.name}</strong>
      <Tag color={isFailureOutcome(tool.outcome) ? "red" : tool.outcome === "skipped" ? "default" : isSuccessOutcome(tool.outcome) ? "green" : "blue"}>{outcomeLabel(tool.outcome)}</Tag>
      {tool.origin && <Tag>{originLabels[tool.origin] ?? tool.origin}</Tag>}
      {typeof tool.latencyMs === "number" && <span className="training-agent-muted">{tool.latencyMs} ms</span>}
    </div>
    <span className="training-node__json-label">输入参数</span><pre>{formatJson(tool.arguments)}</pre>
    <span className="training-node__json-label">执行结果</span><pre>{formatJson(tool.result)}</pre>
  </div>;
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
  const bestEpoch = Number(job.progress.best_epoch ?? 0);
  const bestMetric = Number(job.progress.best_metric);
  const staleEpochs = Number(job.progress.epochs_without_improvement ?? 0);
  const patience = Number(job.progress.early_stopping_patience ?? job.hyper_params.patience ?? 0);
  const epochText = epochs > 0 ? `第 ${currentEpoch}/${epochs} 轮` : "";
  const batchText = batch > 0 && batches > 0 ? `当前批次 ${batch}/${batches}` : "";
  const bestText = bestEpoch > 0 && Number.isFinite(bestMetric)
    ? `最佳第 ${bestEpoch} 轮（mAP50-95 ${bestMetric.toFixed(4)}）`
    : "";
  const patienceText = patience > 0 && currentEpoch > 0
    ? `连续 ${staleEpochs}/${patience} 轮未提升后早停`
    : "";
  return [stage, epochText, batchText, bestText, patienceText].filter(Boolean).join(" · ");
}

function executionBackendLabel(value: string | null | undefined): string {
  return ({ celery: "持久训练队列", local: "本机执行", local_thread: "本机执行", thread: "本机执行" } as Record<string, string>)[value ?? ""] ?? "等待执行";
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
    if (typeof response === "string" && response.trim()) lines.push(displayChineseNarrative(response));
    else if (call.summary) lines.push(displayChineseNarrative(call.summary, "工具调用已完成，原始技术结果请在节点详情中查看。"));
  }
  if (run.plan?.planner_rationale) lines.push(`[决策] ${displayChineseNarrative(run.plan.planner_rationale)}`);
  if (run.analysis?.headline) lines.push(`[复盘] ${displayChineseNarrative(run.analysis.headline)}`);
  return lines.join("\n");
}

function toolEventKey(event: ToolEvent): string {
  if (event.callId) return event.callId;
  return `${event.name}:${event.outcome}:${formatJson(event.arguments)}:${formatJson(event.result)}`;
}

function parseLegacySummary(summary: string): unknown {
  if (!summary) return null;
  try {
    return JSON.parse(summary);
  } catch {
    return summary;
  }
}
