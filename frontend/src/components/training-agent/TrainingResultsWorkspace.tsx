import { useMemo, useState } from "react";
import { Alert, Button, Col, Descriptions, Empty, Row, Segmented, Space, Statistic, Table, Tag, Typography } from "antd";
import { Box, CheckCircle2, CircleX, Clock3, FileChartColumn, RefreshCw, TerminalSquare, Weight } from "lucide-react";

import { API_BASE_URL } from "../../api/base";
import type { TrainingJob } from "../../types";
import type { TrainingAgentRun } from "../../types/trainingAgent";
import { formatTime } from "../../lib/formatters";
import { Card } from "../Card";
import { displayChineseNarrative, metricLabel, outcomeLabel, plannerLabel, StatusTag } from "./presentation";

type Props = {
  runs: TrainingAgentRun[];
  selected: TrainingAgentRun | null;
  job: TrainingJob | null;
  logs: string[];
  onSelect: (run: TrainingAgentRun) => void;
  onRefresh: () => Promise<void>;
};

export function TrainingResultsWorkspace({ runs, selected, job, logs, onSelect, onRefresh }: Props) {
  const [statusFilter, setStatusFilter] = useState("all");
  const filtered = useMemo(
    () => runs.filter((run) => statusFilter === "all" || normalizedRunStatus(run.status) === statusFilter),
    [runs, statusFilter],
  );
  const metrics = selected?.analysis?.normalized_metrics ?? job?.result_metrics ?? {};

  return <Row gutter={[16, 16]} align="top">
    <Col xs={24} xl={8}>
      <Card title="执行历史" actions={<Button icon={<RefreshCw size={14} />} onClick={() => void onRefresh()}>刷新</Button>}>
        <Segmented value={statusFilter} onChange={setStatusFilter} block options={[
          { value: "all", label: `全部 ${runs.length}` }, { value: "succeed", label: "成功" },
          { value: "failed", label: "失败" }, { value: "running", label: "运行中" },
        ]} />
        <div className="training-agent-history" role="list" aria-label="Agent 执行历史">
          {!filtered.length && <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无执行记录" />}
          {filtered.map((run) => <div key={run.run_id} role="listitem"><button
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
              <Typography.Text type="secondary">{formatTime(run.created_at)}</Typography.Text>
            </span>
          </button></div>)}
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
            <Descriptions.Item label="更新时间">{formatTime(selected.updated_at)}</Descriptions.Item>
          </Descriptions>
        </Card>
        <Card title="训练指标">
          {Object.keys(metrics).length === 0 ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无训练指标" /> : <div className="training-agent-metrics">
            {Object.entries(metrics).map(([key, value]) => <Statistic key={key} title={metricLabel(key)} value={Number(value)} precision={4} />)}
          </div>}
          {selected.analysis && <Alert className="mt-16" type={selected.analysis.ready_for_review ? "success" : "warning"} showIcon title={displayChineseNarrative(selected.analysis.headline)} description={<AnalysisDetails run={selected} />} />}
        </Card>
        <Card title="模型权重与训练产物">
          {!job ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="该记录没有关联训练产物" /> : <div className="training-agent-artifacts">
            <ArtifactRow jobId={job.job_id} kind="weights" icon={<Weight size={17} />} title="模型权重" path={job.weights_path} download />
            <ArtifactRow jobId={job.job_id} kind="manifest" icon={<Box size={17} />} title="产物目录" path={job.artifact_uri} />
            <ArtifactRow jobId={job.job_id} kind="metrics" icon={<FileChartColumn size={17} />} title="指标文件" path={job.metrics_path} />
            <ArtifactRow jobId={job.job_id} kind="log" icon={<TerminalSquare size={17} />} title="训练日志" path={job.log_path} />
          </div>}
        </Card>
        <Card title="执行记录与审计"><Table size="small" pagination={false} rowKey="_rowKey"
          dataSource={selected.tool_calls.map((call, index) => ({ ...call, _rowKey: `${index}-${call.tool}` }))}
          locale={{ emptyText: "该运行没有执行记录" }} columns={[
            { title: "执行步骤", dataIndex: "tool", width: 210 },
            { title: "状态", dataIndex: "outcome", width: 90, render: (value) => <Tag color={value === "succeeded" ? "green" : value === "skipped" ? "gold" : "red"}>{outcomeLabel(value)}</Tag> },
            { title: "执行摘要", dataIndex: "summary", ellipsis: true },
          ]} /></Card>
        {logs.length > 0 && <Card title="完整训练日志"><pre className="training-agent-log training-agent-log--large">{logs.join("\n")}</pre></Card>}
      </Space>}
    </Col>
  </Row>;
}

function normalizedRunStatus(status: TrainingAgentRun["status"]): "running" | "succeed" | "failed" {
  if (status === "failed") return "failed";
  if (status === "planned" || status === "completed") return "succeed";
  return "running";
}

function RunStatusIcon({ status }: { status: string }) {
  if (status === "completed" || status === "planned") return <CheckCircle2 color="#16a34a" size={22} />;
  if (status === "failed") return <CircleX color="#dc2626" size={22} />;
  return <Clock3 color="#2563eb" size={22} />;
}

function AnalysisDetails({ run }: { run: TrainingAgentRun }) {
  const analysis = run.analysis!;
  return <div className="training-agent-analysis">
    {analysis.strengths.map((item) => <div key={item} className="is-good">优势：{displayChineseNarrative(item)}</div>)}
    {analysis.risks.map((item) => <div key={item} className="is-risk">风险：{displayChineseNarrative(item)}</div>)}
    {analysis.next_actions.map((item) => <div key={item}>下一步：{displayChineseNarrative(item)}</div>)}
  </div>;
}

function ArtifactRow({ jobId, kind, icon, title, path, download = false }: { jobId: string; kind: "weights" | "metrics" | "log" | "manifest"; icon: React.ReactNode; title: string; path: string | null; download?: boolean }) {
  const url = path ? `${API_BASE_URL}/api/trainer/jobs/${encodeURIComponent(jobId)}/artifacts${kind === "manifest" ? "" : `/${kind}`}` : null;
  return <div className="training-agent-artifact-row">
    <div className="training-agent-artifact-icon">{icon}</div>
    <div><Typography.Text strong>{title}</Typography.Text><Typography.Text type="secondary" copyable={Boolean(path)}>{path ?? "未生成"}</Typography.Text></div>
    {url && <Button type="link" href={url} target="_blank" rel="noreferrer" download={download}>打开</Button>}
  </div>;
}

function experimentDecision(run: TrainingAgentRun | null): string | null {
  const review = [...(run?.tool_calls ?? [])].reverse()
    .find((item) => item.tool === "finalize_experiment_analysis" && item.outcome === "succeeded");
  const result = review?.result;
  if (!result || typeof result !== "object" || Array.isArray(result)) return null;
  const decision = (result as Record<string, unknown>).decision;
  return typeof decision === "string" ? decision : null;
}
