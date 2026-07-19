import { useEffect, useState } from "react";
import { Alert, App as AntApp, Button, Col, Descriptions, Form, Input, InputNumber, Row, Segmented, Select, Space, Switch, Table, Tag, Typography } from "antd";
import { RefreshCw } from "lucide-react";

import { trainingAgentApi } from "../../api";
import type { DatasetVersion } from "../../types";
import type { BenchmarkStrategy, TrainingBenchmark } from "../../types/trainingAgent";
import { Card } from "../Card";
import { AgentHarnessPanel } from "./AgentHarnessPanel";
import { StatusTag, TRAINING_TASK_LABELS, TRAINING_TASKS } from "./presentation";

type Props = {
  datasets: DatasetVersion[];
  benchmarks: TrainingBenchmark[];
  loadError: string | null;
  onRefresh: () => Promise<void>;
};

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

export function TrainingValidationWorkspace(props: Props) {
  const [view, setView] = useState<"benchmark" | "harness">("benchmark");
  return <Space orientation="vertical" size={16} style={{ width: "100%" }}>
    <Segmented value={view} onChange={(value) => setView(value as typeof view)} options={[
      { label: "真实训练对照", value: "benchmark" },
      { label: "Agent 稳定性", value: "harness" },
    ]} />
    {view === "benchmark" ? <BenchmarkWorkspace {...props} /> : <AgentHarnessPanel />}
  </Space>;
}

function BenchmarkWorkspace({ datasets, benchmarks, loadError, onRefresh }: Props) {
  const { message } = AntApp.useApp();
  const [form] = Form.useForm<BenchmarkFormValues>();
  const [starting, setStarting] = useState(false);
  const [advancingId, setAdvancingId] = useState<string | null>(null);
  const [releaseId, setReleaseId] = useState<string | null>(null);
  const task = Form.useWatch("task", form) ?? "water_leak";
  const trainingDatasetId = Form.useWatch("dataset_id", form);
  const developmentDatasetId = Form.useWatch("development_dataset_id", form);
  const taskDatasets = datasets.filter((item) => item.task === task);
  const trainingOptions = taskDatasets.filter((item) => item.purpose !== "holdout")
    .map((item) => ({ label: `${item.dataset_id} · ${item.sample_count}`, value: item.dataset_id }));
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
    const value = form.getFieldValue("development_dataset_id");
    if (value && !developmentOptions.some((item) => item.value === value)) {
      form.setFieldsValue({ development_dataset_id: undefined, release_holdout_dataset_id: undefined });
    }
  }, [developmentOptions, form]);
  useEffect(() => {
    const value = form.getFieldValue("release_holdout_dataset_id");
    if (value && !releaseOptions.some((item) => item.value === value)) form.setFieldValue("release_holdout_dataset_id", undefined);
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
          <Form.Item name="task" label="任务" rules={[{ required: true }]}><Select options={TRAINING_TASKS.map((value) => ({ value, label: TRAINING_TASK_LABELS[value] ?? value }))} /></Form.Item>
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
            return <Space size={6}><Button size="small" loading={advancingId === item.benchmark_id} disabled={advancingId !== null || ["completed", "failed", "budget_exhausted"].includes(item.status)} onClick={() => void advance(item.benchmark_id)}>推进</Button><Button size="small" type="primary" loading={releaseId === item.benchmark_id} title={item.summary.release_gate_eligible ? "对冻结候选执行一次独立发布测试" : "重复测试证据不足，暂不可发布测试"} disabled={releaseId !== null || item.status !== "completed" || !item.summary.release_gate_eligible || releaseTerminal} onClick={() => void evaluateRelease(item.benchmark_id)}>发布测试</Button></Space>;
          } },
        ]} locale={{ emptyText: "暂无对照记录，请先创建一组对照实验" }} scroll={{ x: 1400 }} />
      </Card>
    </Col>
  </Row>;
}

function benchmarkNumber(value: number | null | undefined, signed = false) {
  if (value == null || !Number.isFinite(value)) return "-";
  return `${signed && value > 0 ? "+" : ""}${value.toFixed(4)}`;
}

function EvidenceStatusTag({ benchmark }: { benchmark: TrainingBenchmark }) {
  const evidence = benchmark.summary.statistical_evidence;
  const status = evidence?.status ?? (benchmark.status !== "completed" ? "incomplete" : benchmark.request.strategies.length < 2 ? "agent_only" : "insufficient_paired_seeds");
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
  const confidence = interval?.lower == null || interval?.upper == null ? "样本不足" : `[${interval.lower.toFixed(4)}, ${interval.upper.toFixed(4)}]`;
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
