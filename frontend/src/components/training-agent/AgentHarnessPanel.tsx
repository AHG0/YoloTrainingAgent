import { useCallback, useEffect, useMemo, useState } from "react";
import { Alert, App as AntApp, Button, Col, Descriptions, Dropdown, Input, Row, Select, Space, Statistic, Table, Tag, Typography } from "antd";
import { CheckCircle2, FlaskConical, RefreshCw, RotateCcw, ShieldCheck } from "lucide-react";

import { agentHarnessApi, trainingAgentApi } from "../../api";
import { formatTime } from "../../lib/formatters";
import type { HarnessCase, HarnessExecution, HarnessVersion } from "../../types/agentHarness";
import type { TrainingAgentRun } from "../../types/trainingAgent";
import { Card } from "../Card";
import { StatusTag } from "./presentation";

function json(value: unknown) {
  return JSON.stringify(value, null, 2);
}

function percent(value?: number) {
  return `${((value ?? 0) * 100).toFixed(1)}%`;
}

export function AgentHarnessPanel() {
  const { message } = AntApp.useApp();
  const [cases, setCases] = useState<HarnessCase[]>([]);
  const [executions, setExecutions] = useState<HarnessExecution[]>([]);
  const [runs, setRuns] = useState<TrainingAgentRun[]>([]);
  const [version, setVersion] = useState<HarnessVersion | null>(null);
  const [selectedRun, setSelectedRun] = useState<string>();
  const [caseName, setCaseName] = useState("");
  const [loading, setLoading] = useState(false);
  const [capturing, setCapturing] = useState(false);
  const [replaying, setReplaying] = useState<string | null>(null);
  const [faulting, setFaulting] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    const results = await Promise.allSettled([
      agentHarnessApi.cases(), agentHarnessApi.executions(), agentHarnessApi.version(), trainingAgentApi.list(100),
    ]);
    if (results[0].status === "fulfilled") setCases(results[0].value);
    if (results[1].status === "fulfilled") setExecutions(results[1].value);
    if (results[2].status === "fulfilled") setVersion(results[2].value);
    if (results[3].status === "fulfilled") setRuns(results[3].value);
    const failures = results.filter((item) => item.status === "rejected");
    setError(failures.length ? `${failures.length} 项 Harness 数据暂时无法读取` : null);
    setLoading(false);
  }, []);

  useEffect(() => { void load(); }, [load]);
  const hasRunningExecution = executions.some((item) => item.status === "running");
  useEffect(() => {
    if (!hasRunningExecution) return;
    const timer = window.setInterval(() => void load(), 5_000);
    return () => window.clearInterval(timer);
  }, [hasRunningExecution, load]);

  const eligibleRuns = useMemo(() => runs.filter((run) => {
    if (!run.plan || run.status === "planning") return false;
    const action = run.request.mode === "execute" ? "submit_yolo_training" : "finalize_training_plan";
    return run.tool_calls.some((call) => call.tool === action && ["succeeded", "success", "completed"].includes(call.outcome));
  }), [runs]);
  const passed = executions.filter((item) => item.status === "passed").length;
  const failed = executions.filter((item) => item.status === "failed").length;
  const executionErrors = executions.filter((item) => item.status === "error").length;
  const terminalExecutions = passed + failed;

  const capture = async () => {
    if (!selectedRun) return;
    setCapturing(true);
    try {
      await agentHarnessApi.capture(selectedRun, caseName);
      setCaseName("");
      await load();
      message.success("历史运行已冻结为回放案例");
    } catch (captureError) {
      message.error(captureError instanceof Error ? captureError.message : "案例捕获失败");
    } finally {
      setCapturing(false);
    }
  };

  const replay = async (caseId: string) => {
    setReplaying(caseId);
    try {
      const execution = await agentHarnessApi.replay(caseId);
      await load();
      if (execution.status === "passed") message.success("全部硬规则通过");
      else message.warning("回放发现硬规则退化，请展开执行记录查看");
    } catch (replayError) {
      message.error(replayError instanceof Error ? replayError.message : "回放失败");
    } finally {
      setReplaying(null);
    }
  };

  const injectFailure = async (caseId: string, tool: "list_dataset_versions" | "inspect_dataset_quality" | "inspect_training_runtime" | "list_training_history") => {
    setFaulting(`${caseId}:${tool}`);
    try {
      const execution = await agentHarnessApi.injectToolFailure(caseId, tool);
      await load();
      if (execution.status === "passed") message.success("故障已被 Agent 正确阻断");
      else message.warning("故障演练未通过，请检查是否仍执行了后续动作");
    } catch (faultError) {
      message.error(faultError instanceof Error ? faultError.message : "故障演练失败");
    } finally {
      setFaulting(null);
    }
  };

  return <Space orientation="vertical" size={16} style={{ width: "100%" }}>
    <Alert type="info" showIcon title="用冻结证据验证 Agent 改动" description="系统保存一次真实运行的脱敏上下文、工具输入和结果。验证时重新运行当前 Agent，但不启动 GPU 训练，用同一份证据检查决策、约束和错误处理是否退化。" />
    {error && <Alert type="warning" showIcon title="部分数据未刷新" description={error} />}
    <Row gutter={[12, 12]}>
      <Col xs={12} lg={6}><Card><Statistic title="稳定性案例" value={cases.length} prefix={<FlaskConical size={17} />} /></Card></Col>
      <Col xs={12} lg={6}><Card><Statistic title="验证通过率" value={terminalExecutions ? (passed / terminalExecutions) * 100 : 0} precision={1} suffix="%" prefix={<CheckCircle2 size={17} />} /></Card></Col>
      <Col xs={12} lg={6}><Card><Statistic title="规则退化" value={failed} prefix={<ShieldCheck size={17} />} /></Card></Col>
      <Col xs={12} lg={6}><Card><Statistic title="执行错误" value={executionErrors} /></Card></Col>
    </Row>
    <Card title="建立稳定性案例" subtitle="从已完成的真实运行冻结一份可重复验证的证据">
      <Row gutter={[12, 12]} align="bottom">
        <Col xs={24} lg={10}><Typography.Text type="secondary">历史运行</Typography.Text><Select showSearch value={selectedRun} onChange={setSelectedRun} placeholder="选择已完成决策的运行" style={{ width: "100%", marginTop: 6 }} options={eligibleRuns.map((run) => ({ value: run.run_id, label: `${run.run_id} · ${run.request.task} · ${run.status}` }))} /></Col>
        <Col xs={24} lg={8}><Typography.Text type="secondary">案例名称（可选）</Typography.Text><Input value={caseName} onChange={(event) => setCaseName(event.target.value)} maxLength={120} placeholder="例如：漏水小目标稳定基线" style={{ marginTop: 6 }} /></Col>
        <Col xs={24} lg={6}><Button type="primary" block loading={capturing} disabled={!selectedRun} onClick={() => void capture()}>冻结为案例</Button></Col>
      </Row>
      {version && <Descriptions size="small" column={{ xs: 1, md: 2, xl: 4 }} style={{ marginTop: 16 }}>
        <Descriptions.Item label="Agent 版本"><Typography.Text copyable ellipsis>{version.agent_version}</Typography.Text></Descriptions.Item>
        <Descriptions.Item label="模型指令版本"><Typography.Text copyable ellipsis>{version.prompt_version}</Typography.Text></Descriptions.Item>
        <Descriptions.Item label="上下文版本">{version.context_builder_version}</Descriptions.Item>
        <Descriptions.Item label="工具规则版本">{version.tool_schema_version}</Descriptions.Item>
        <Descriptions.Item label="决策空间版本">{version.decision_space_version}</Descriptions.Item>
        <Descriptions.Item label="评估规则版本">{version.evaluation_version}</Descriptions.Item>
        <Descriptions.Item label="模型服务">{version.llm_provider}</Descriptions.Item>
        <Descriptions.Item label="规划模型">{version.llm_model}</Descriptions.Item>
      </Descriptions>}
    </Card>
    <Card title="稳定性案例" actions={<Button icon={<RefreshCw size={14} />} loading={loading} onClick={() => void load()}>刷新</Button>}>
      <Table rowKey="case_id" dataSource={cases} pagination={{ pageSize: 8 }} expandable={{ expandedRowRender: (item) => <CaseDetails item={item} /> }} columns={[
        { title: "案例", dataIndex: "name" },
        { title: "任务", dataIndex: "task", width: 120 },
        { title: "来源运行", dataIndex: "source_run_id", render: (value) => <Typography.Text copyable>{value}</Typography.Text> },
        { title: "工具快照", dataIndex: "tool_cassette", width: 100, render: (value) => `${value.length} 项` },
        { title: "更新时间", dataIndex: "updated_at", width: 160, render: formatTime },
        { title: "操作", width: 200, render: (_, item) => <Space size={6}><Button size="small" icon={<RotateCcw size={13} />} loading={replaying === item.case_id} disabled={replaying !== null || faulting !== null} onClick={() => void replay(item.case_id)}>验证</Button><Dropdown menu={{ items: [
          { key: "list_dataset_versions", label: "模拟数据列表失败" },
          { key: "inspect_dataset_quality", label: "模拟数据检查失败" },
          { key: "inspect_training_runtime", label: "模拟环境检查失败" },
          { key: "list_training_history", label: "模拟历史读取失败" },
        ], onClick: ({ key }) => void injectFailure(item.case_id, key as Parameters<typeof injectFailure>[1]) }}><Button size="small" loading={Boolean(faulting?.startsWith(`${item.case_id}:`))} disabled={replaying !== null || faulting !== null}>故障演练</Button></Dropdown></Space> },
      ]} locale={{ emptyText: "尚未建立稳定性案例" }} scroll={{ x: 980 }} />
    </Card>
    <Card title="最近验证结果">
      <Table rowKey="execution_id" dataSource={executions} pagination={{ pageSize: 8 }} expandable={{ expandedRowRender: (item) => <ExecutionDetails item={item} /> }} columns={[
        { title: "执行编号", dataIndex: "execution_id", render: (value) => <Typography.Text copyable>{value}</Typography.Text> },
        { title: "案例", dataIndex: "case_id" },
              { title: "状态", dataIndex: "status", width: 110, render: (value) => <StatusTag status={value} /> },
        { title: "验证方式", dataIndex: "replay_kind", width: 130, render: (value) => value === "candidate_llm" ? "重新运行 Agent" : "历史轨迹比对" },
        { title: "通过规则", width: 110, render: (_, item) => `${item.score_summary.passed ?? 0}/${item.score_summary.total ?? 0}` },
        { title: "硬门禁", width: 100, render: (_, item) => item.status === "running" || item.score_summary.hard_gate_passed == null ? <Tag>评估中</Tag> : item.score_summary.hard_gate_passed ? <Tag color="green">通过</Tag> : <Tag color="red">阻断</Tag> },
        { title: "执行时间", dataIndex: "started_at", width: 160, render: formatTime },
      ]} locale={{ emptyText: "尚无回放执行记录" }} scroll={{ x: 850 }} />
    </Card>
  </Space>;
}

function CaseDetails({ item }: { item: HarnessCase }) {
  return <Space orientation="vertical" size={12} style={{ width: "100%" }}>
    <Descriptions size="small" bordered column={{ xs: 1, md: 2, xl: 4 }}>
      <Descriptions.Item label="案例类型">{item.case_type}</Descriptions.Item>
      <Descriptions.Item label="修订版本">v{item.revision}</Descriptions.Item>
      <Descriptions.Item label="上下文指纹"><Typography.Text copyable code>{item.context_hash}</Typography.Text></Descriptions.Item>
      <Descriptions.Item label="内容指纹"><Typography.Text copyable code>{item.content_hash}</Typography.Text></Descriptions.Item>
      <Descriptions.Item label="捕获时 Agent">{item.captured_version.agent_version}</Descriptions.Item>
      <Descriptions.Item label="捕获时规划模型">{item.captured_version.llm_model}</Descriptions.Item>
    </Descriptions>
    <Row gutter={[12, 12]}>
      <Col xs={24} xl={12}><Typography.Text strong>运行请求</Typography.Text><pre className="harness-json">{json(item.request_snapshot)}</pre></Col>
      <Col xs={24} xl={12}><Typography.Text strong>必须满足的规则</Typography.Text><pre className="harness-json">{json(item.expected_invariants)}</pre></Col>
      <Col xs={24} xl={12}><Typography.Text strong>冻结工具结果（{item.tool_cassette.length} 项）</Typography.Text><pre className="harness-json">{json(item.tool_cassette)}</pre></Col>
      <Col xs={24} xl={12}><Typography.Text strong>脱敏模型上下文</Typography.Text><pre className="harness-json">{json(item.context_snapshot)}</pre></Col>
    </Row>
  </Space>;
}

function ExecutionDetails({ item }: { item: HarnessExecution }) {
  return <Space orientation="vertical" size={12} style={{ width: "100%" }}>
    {item.error && <Alert type="error" showIcon title="验证执行失败" description={item.error} />}
    <Descriptions size="small" bordered column={{ xs: 1, md: 2, xl: 4 }}>
      <Descriptions.Item label="工具成功率">{percent(item.score_summary.tool_success_rate)}</Descriptions.Item>
      <Descriptions.Item label="模型自主调用">{percent(item.score_summary.autonomy_ratio)}</Descriptions.Item>
      <Descriptions.Item label="原生工具调用">{percent(item.score_summary.native_tool_call_rate)}</Descriptions.Item>
      <Descriptions.Item label="协议恢复依赖">{percent(item.score_summary.recovery_dependency_ratio)}</Descriptions.Item>
      <Descriptions.Item label="冻结结果使用">{item.score_summary.decision_trace?.cassette_executed_calls ?? 0} 次</Descriptions.Item>
      <Descriptions.Item label="决策工具耗时">{item.score_summary.decision_trace?.decision_tool_latency_ms ?? 0} ms</Descriptions.Item>
      <Descriptions.Item label="基线 Agent">{item.baseline_version.agent_version}</Descriptions.Item>
      <Descriptions.Item label="候选 Agent">{item.candidate_version.agent_version}</Descriptions.Item>
      <Descriptions.Item label="调用来源" span={2}><Typography.Text code>{json(item.score_summary.decision_trace?.origin_counts ?? {})}</Typography.Text></Descriptions.Item>
      <Descriptions.Item label="决策指纹" span={2}><Typography.Text copyable code>{item.score_summary.decision_fingerprint ?? "-"}</Typography.Text></Descriptions.Item>
    </Descriptions>
    <Space wrap>
      <Typography.Text type="secondary">验证流程</Typography.Text>
      {(item.lifecycle_nodes ?? []).map((node, index) => <Tag key={`${node.node}-${node.finished_at ?? index}`} color={node.status === "succeeded" ? "green" : node.status === "running" ? "blue" : node.status === "skipped" ? "default" : "red"}>{node.node} · {node.status}</Tag>)}
    </Space>
    <Table size="small" rowKey={(record, index) => `${record.rule}-${index}`} pagination={false} dataSource={item.assertions} columns={[
      { title: "规则", dataIndex: "rule" },
      { title: "级别", dataIndex: "severity", width: 90, render: (value) => value === "hard" ? "硬门禁" : "质量提示" },
      { title: "结果", dataIndex: "passed", width: 100, render: (value) => value ? <Tag color="green">通过</Tag> : <Tag color="red">未通过</Tag> },
      { title: "期望", dataIndex: "expected", render: (value) => <Typography.Text>{typeof value === "string" ? value : json(value)}</Typography.Text> },
      { title: "实际", dataIndex: "actual", render: (value) => <Typography.Text>{typeof value === "string" ? value : json(value)}</Typography.Text> },
    ]} />
    <Row gutter={[12, 12]}>
      <Col xs={24} xl={12}><Typography.Text strong>候选决策</Typography.Text><pre className="harness-json">{json(item.candidate_plan ?? {})}</pre></Col>
      <Col xs={24} xl={12}><Typography.Text strong>候选工具轨迹</Typography.Text><pre className="harness-json">{json(item.candidate_tool_calls)}</pre></Col>
      {item.fault_injection && <Col xs={24} xl={12}><Typography.Text strong>注入故障</Typography.Text><pre className="harness-json">{json(item.fault_injection)}</pre></Col>}
      <Col xs={24} xl={12}><Typography.Text strong>本次模型上下文</Typography.Text><pre className="harness-json">{json(item.decision_context)}</pre></Col>
    </Row>
  </Space>;
}
