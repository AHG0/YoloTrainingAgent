import { useEffect, useMemo, useRef, useState } from "react";
import { App as AntApp, Alert, Button, Card, Col, Form, Progress, Row, Select, Space, Statistic, Table, Tag, Typography } from "antd";
import { AlertTriangle, CheckCircle2, Eye, GitCompare, RefreshCw, ShieldCheck, XCircle } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { datasetApi, modelEvalApi } from "../api";
import type { DatasetVersion, ErrorCase, EvalMetric, ModelEvalReport, ModelVersion } from "../types";
import { asPercent, compactId, formatTime, StatusTag } from "./dashboardUtils";

type RunValues = { task?: string; base_model_id: string; candidate_model_id: string; holdout_dataset_id: string };
const KEYS = ["map50", "map50_95", "precision", "recall", "f1"] as const;

export function EvalReportPage() {
  const { message, modal } = AntApp.useApp();
  const [form] = Form.useForm<RunValues>();
  const [versions, setVersions] = useState<ModelVersion[]>([]);
  const [datasets, setDatasets] = useState<DatasetVersion[]>([]);
  const [metrics, setMetrics] = useState<EvalMetric[]>([]);
  const [allErrors, setAllErrors] = useState<ErrorCase[]>([]);
  const [reportErrors, setReportErrors] = useState<ErrorCase[]>([]);
  const [reports, setReports] = useState<ModelEvalReport[]>([]);
  const [report, setReport] = useState<ModelEvalReport | null>(null);
  const [activeAction, setActiveAction] = useState<"evaluate" | "release" | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [reportErrorsError, setReportErrorsError] = useState<string | null>(null);
  const [reportErrorsLoading, setReportErrorsLoading] = useState(false);
  const loadPromise = useRef<Promise<void> | null>(null);
  const mounted = useRef(true);

  const load = () => {
    if (loadPromise.current) return loadPromise.current;
    setLoading(true);
    const failures: string[] = [];
    // Commit independent resources immediately. The potentially larger error
    // list must not hold the version selector and report history behind it.
    const versionRequest = modelEvalApi.listVersions()
      .then((value) => { if (mounted.current) setVersions(value); })
      .catch(() => { failures.push("模型版本"); });
    const datasetRequest = datasetApi.list()
      .then((value) => { if (mounted.current) setDatasets(value); })
      .catch(() => { failures.push("数据集"); });
    const metricRequest = modelEvalApi.listMetrics()
      .then((value) => { if (mounted.current) setMetrics(value); })
      .catch(() => { failures.push("评估指标"); });
    const errorRequest = modelEvalApi.listErrors()
      .then((value) => { if (mounted.current) setAllErrors(value); })
      .catch(() => { failures.push("错误样本"); });
    const reportRequest = modelEvalApi.listReports(50)
      .then((reportRows) => {
        if (!mounted.current) return;
        setReports(reportRows);
        setReport((current) => reportRows.find((item) => item.report_id === current?.report_id) ?? reportRows[0] ?? null);
      })
      .catch(() => { failures.push("评估报告"); });
    const pending = Promise.all([versionRequest, datasetRequest, metricRequest, errorRequest, reportRequest]).then(() => {
      if (mounted.current) setLoadError(failures.length ? `以下数据加载失败：${failures.join("、")}。页面保留上一次成功数据，请重试。` : null);
    }).finally(() => {
      loadPromise.current = null;
      if (mounted.current) setLoading(false);
    });
    loadPromise.current = pending;
    return pending;
  };

  useEffect(() => {
    mounted.current = true;
    void load();
    return () => { mounted.current = false; };
  }, []);

  useEffect(() => {
    let active = true;
    if (!report) {
      setReportErrors([]);
      setReportErrorsError(null);
      setReportErrorsLoading(false);
      return () => { active = false; };
    }
    setReportErrors([]);
    setReportErrorsError(null);
    setReportErrorsLoading(true);
    void modelEvalApi.listErrors(undefined, report.report_id)
      .then((rows) => { if (active) setReportErrors(rows); })
      .catch((error) => {
        if (!active) return;
        setReportErrors([]);
        setReportErrorsError(error instanceof Error ? error.message : "当前报告错误样本加载失败");
      })
      .finally(() => { if (active) setReportErrorsLoading(false); });
    return () => { active = false; };
  }, [report]);

  useEffect(() => {
    if (!versions.length || !datasets.length || form.isFieldsTouched()) return;
    const sorted = [...versions].sort((a, b) => b.created_at.localeCompare(a.created_at));
    const candidate = sorted.find((item) => item.stage === "staging")
      ?? sorted.find((item) => item.stage === "dev")
      ?? sorted[0];
    if (!candidate) return;
    const base = sorted.find((item) => (
      item.version_id !== candidate.version_id
      && item.task === candidate.task
      && item.stage === "production"
    )) ?? sorted.find((item) => item.version_id !== candidate.version_id && item.task === candidate.task);
    const holdout = datasets.find((item) => (
      item.task === candidate.task
      && item.purpose === "holdout"
      && item.is_holdout_locked
      && item.evaluation_role === "release"
      && item.blind
    ));
    form.setFieldsValue({
      task: candidate.task,
      candidate_model_id: candidate.version_id,
      base_model_id: base?.version_id,
      holdout_dataset_id: holdout?.dataset_id,
    });
  }, [datasets, form, versions]);

  const refreshAfterMutation = async () => {
    if (loadPromise.current) await loadPromise.current;
    await load();
  };

  const runEval = async (values: RunValues) => {
    if (values.base_model_id === values.candidate_model_id) return message.warning("基线与候选模型不能相同");
    if (activeAction) return;
    setActiveAction("evaluate");
    try {
      const nextReport = await modelEvalApi.runEvaluation({
        base_model_id: values.base_model_id,
        candidate_model_id: values.candidate_model_id,
        holdout_dataset_id: values.holdout_dataset_id,
      });
      if (!mounted.current) return;
      setReport(nextReport);
      setReports((current) => [nextReport, ...current.filter((item) => item.report_id !== nextReport.report_id)]);
      const [metricResult, errorResult] = await Promise.allSettled([
        modelEvalApi.listMetrics(),
        modelEvalApi.listErrors(),
      ]);
      if (!mounted.current) return;
      if (metricResult.status === "fulfilled") setMetrics(metricResult.value);
      if (errorResult.status === "fulfilled") setAllErrors(errorResult.value);
      if (metricResult.status === "rejected" || errorResult.status === "rejected") {
        message.warning("评估已完成，但部分汇总数据刷新失败；报告证据仍已保存，可点击刷新重试");
      }
      message.success(`评估完成：${decisionLabel(nextReport.deployment_decision)}`);
    } catch (error) {
      if (mounted.current) message.error(error instanceof Error ? error.message : "评估失败");
    } finally {
      if (mounted.current) setActiveAction(null);
    }
  };

  const executeRelease = async () => {
    if (!report || activeAction) return;
    setActiveAction("release");
    try {
      const released = await modelEvalApi.applyReport(report.report_id);
      if (!mounted.current) return;
      message.success(`${released.version_id} 已通过发布检查并进入正式环境`);
      await refreshAfterMutation();
    } catch (error) {
      if (mounted.current) message.error(error instanceof Error ? error.message : "应用发布检查失败");
      throw error;
    } finally {
      if (mounted.current) setActiveAction(null);
    }
  };

  const applyRelease = () => {
    if (!report) return;
    modal.confirm({
      title: "确认发布候选模型？",
      content: `将 ${report.candidate_version_id} 提升为 production，并归档当前同任务生产版本。此操作会写入发布审计。`,
      okText: "确认发布",
      cancelText: "取消",
      onOk: () => executeRelease(),
    });
  };

  const selectReport = (reportId: string) => {
    const next = reports.find((item) => item.report_id === reportId);
    if (!next) return;
    setReport(next);
    form.setFieldsValue({
      task: versions.find((item) => item.version_id === next.candidate_version_id)?.task,
      base_model_id: next.base_version_id,
      candidate_model_id: next.candidate_version_id,
      holdout_dataset_id: next.holdout_dataset_id ?? undefined,
    });
  };

  const lockedHoldouts = useMemo(
    () => datasets.filter((item) => item.purpose === "holdout" && item.is_holdout_locked && item.evaluation_role === "release" && item.blind),
    [datasets],
  );
  const lockedHoldoutIds = useMemo(
    () => new Set(lockedHoldouts.map((item) => item.dataset_id)),
    [lockedHoldouts],
  );
  const metricByVersion = useMemo(() => {
    const latest = new Map<string, EvalMetric>();
    const holdoutTaskById = new Map(lockedHoldouts.map((item) => [item.dataset_id, item.task]));
    const versionTaskById = new Map(versions.map((item) => [item.version_id, item.task]));
    for (const item of metrics) {
      if (!lockedHoldoutIds.has(item.dataset_id)) continue;
      if (holdoutTaskById.get(item.dataset_id) !== versionTaskById.get(item.version_id)) continue;
      const current = latest.get(item.version_id);
      if (!current || item.evaluated_at > current.evaluated_at) latest.set(item.version_id, item);
    }
    return latest;
  }, [lockedHoldoutIds, lockedHoldouts, metrics, versions]);

  const base = report?.base_metric;
  const candidate = report?.candidate_metric;
  const comparison = KEYS.map((key) => ({
    key,
    name: metricName(key),
    base: base?.[key] == null ? null : Number((base[key]! * 100).toFixed(2)),
    candidate: candidate?.[key] == null ? null : Number((candidate[key]! * 100).toFixed(2)),
    delta: candidate?.[key] == null || base?.[key] == null ? null : candidate[key]! - base[key]!,
  }));
  const displayedErrors = report ? reportErrors : allErrors;
  const errorStats = useMemo(() => ({
    fp: displayedErrors.filter((item) => item.error_type === "false_positive").length,
    fn: displayedErrors.filter((item) => item.error_type === "false_negative").length,
    boundary: displayedErrors.filter((item) => item.error_type === "boundary").length,
  }), [displayedErrors]);
  const globalErrorStats = useMemo(() => ({
    fp: allErrors.filter((item) => item.error_type === "false_positive").length,
    fn: allErrors.filter((item) => item.error_type === "false_negative").length,
    boundary: allErrors.filter((item) => item.error_type === "boundary").length,
  }), [allErrors]);
  const evaluatedVersions = versions.filter((item) => metricByVersion.has(item.version_id)).length;
  const production = versions.filter((item) => item.stage === "production").length;
  const staging = versions.filter((item) => item.stage === "staging").length;
  const development = versions.filter((item) => item.stage === "dev").length;
  const evaluationCoverage = versions.length ? Math.round(evaluatedVersions / versions.length * 100) : 0;
  const unevaluated = Math.max(versions.length - evaluatedVersions, 0);
  const holdoutSamples = lockedHoldouts.reduce((sum, item) => sum + item.sample_count, 0);
  const latestEvaluation = [...metricByVersion.values()].sort((a, b) => b.evaluated_at.localeCompare(a.evaluated_at))[0]?.evaluated_at;
  const selectedBaseId = Form.useWatch("base_model_id", form);
  const selectedCandidateId = Form.useWatch("candidate_model_id", form);
  const selectedHoldoutId = Form.useWatch("holdout_dataset_id", form);
  const selectedTaskValue = Form.useWatch("task", form);
  const selectedBase = versions.find((item) => item.version_id === selectedBaseId);
  const selectedCandidate = versions.find((item) => item.version_id === selectedCandidateId);
  const selectedHoldout = lockedHoldouts.find((item) => item.dataset_id === selectedHoldoutId);
  const selectedTask = selectedTaskValue ?? selectedCandidate?.task ?? selectedBase?.task;
  const taskOptions = [...new Set(versions.map((item) => item.task))].sort().map((task) => ({ label: task, value: task }));
  const baseOptions = versions.filter((item) => (
    item.version_id !== selectedCandidateId && (!selectedTask || item.task === selectedTask)
  ));
  const candidateOptions = versions.filter((item) => (
    item.version_id !== selectedBaseId
    && (!selectedTask || item.task === selectedTask)
    && (["dev", "staging"].includes(item.stage) || item.version_id === selectedCandidateId)
  ));
  const holdoutOptions = lockedHoldouts.filter((item) => !selectedTask || item.task === selectedTask);
  const prerequisiteIssues = [
    versions.length < 2 ? "至少需要两个模型版本" : null,
    !selectedBase ? "请选择有效基线模型" : null,
    !selectedCandidate ? "请选择有效候选模型" : null,
    selectedBase && selectedCandidate && selectedBase.version_id === selectedCandidate.version_id ? "基线和候选不能相同" : null,
    selectedBase && selectedCandidate && selectedBase.task !== selectedCandidate.task ? "基线与候选任务必须一致" : null,
    selectedCandidate && !["dev", "staging"].includes(selectedCandidate.stage) ? "候选模型必须处于 dev 或 staging" : null,
    !selectedHoldout ? "请选择有效的独立发布测试集" : null,
    selectedTask && selectedHoldout && selectedTask !== selectedHoldout.task ? "发布测试集必须与模型任务一致" : null,
  ].filter((item): item is string => Boolean(item));
  const cannotEvaluate = prerequisiteIssues.length > 0;
  const prerequisitesLoading = loading && (versions.length === 0 || datasets.length === 0);
  const busy = activeAction !== null;
  const reportCandidate = versions.find((item) => item.version_id === report?.candidate_version_id);
  const releaseApplied = reportCandidate?.stage === "production" || Boolean(report?.audit.release_applied_at);
  const canApplyRelease = report?.deployment_decision === "allow" && reportCandidate?.stage === "staging" && !releaseApplied;

  const selectTask = (task: string) => {
    const sorted = versions.filter((item) => item.task === task).sort((a, b) => b.created_at.localeCompare(a.created_at));
    const nextCandidate = sorted.find((item) => item.stage === "staging") ?? sorted.find((item) => item.stage === "dev");
    const nextBase = sorted.find((item) => item.version_id !== nextCandidate?.version_id && item.stage === "production")
      ?? sorted.find((item) => item.version_id !== nextCandidate?.version_id);
    const nextHoldout = lockedHoldouts.find((item) => item.task === task);
    form.setFieldsValue({
      task,
      base_model_id: nextBase?.version_id,
      candidate_model_id: nextCandidate?.version_id,
      holdout_dataset_id: nextHoldout?.dataset_id,
    });
  };

  const setModelRole = (item: ModelVersion, role: "base_model_id" | "candidate_model_id") => {
    const otherRole = role === "base_model_id" ? "candidate_model_id" : "base_model_id";
    const otherId = form.getFieldValue(otherRole);
    const other = versions.find((version) => version.version_id === otherId);
    const currentHoldout = lockedHoldouts.find((dataset) => dataset.dataset_id === form.getFieldValue("holdout_dataset_id"));
    form.setFieldsValue({
      task: item.task,
      [role]: item.version_id,
      [otherRole]: other && other.task === item.task && other.version_id !== item.version_id ? other.version_id : undefined,
      holdout_dataset_id: currentHoldout?.task === item.task
        ? currentHoldout.dataset_id
        : lockedHoldouts.find((dataset) => dataset.task === item.task)?.dataset_id,
    });
  };

  return <div className="page model-assets-page">
    <div className="page-toolbar">
      <Button aria-label="刷新模型、发布测试集和评估报告" icon={<RefreshCw size={15} />} loading={loading} disabled={busy} onClick={() => void load()}>刷新数据</Button>
    </div>
    {loadError && <Alert type="warning" showIcon title="部分评估数据未刷新" description={loadError} action={<Button size="small" onClick={() => void load()}>重试</Button>} />}

    <Row gutter={[12, 12]} className="equal-card-row">
      <EvalKpi title="模型版本" value={versions.length} note={`${production} production · ${staging} staging`} />
      <EvalKpi title="发布评估覆盖率" value={evaluationCoverage} suffix="%" note={`${evaluatedVersions}/${versions.length} 个版本已有独立测试结果`} />
      <EvalKpi title="独立发布测试集" value={lockedHoldouts.length} note={`共 ${holdoutSamples} 个评估样本`} />
      <EvalKpi title="错误样本" value={allErrors.length} note={`误报 ${globalErrorStats.fp} · 漏报 ${globalErrorStats.fn} · 边界错误 ${globalErrorStats.boundary}`} />
    </Row>

    <Card title="发布证据概览" className="asset-runtime-card" extra={<Typography.Text type="secondary">仅统计独立发布测试集上的最新指标</Typography.Text>}>
      <div className="asset-runtime-grid">
        <EvalFact label="版本阶段" value={`${production} / ${staging} / ${development}`} note="production / staging / dev" ok={production > 0} />
        <EvalFact label="待评估版本" value={`${unevaluated} 个`} note={unevaluated ? "发布前需要补齐评估证据" : "全部版本已有指标"} ok={unevaluated === 0} />
        <EvalFact label="冻结测试集" value={`${lockedHoldouts.length} 个`} note={`${holdoutSamples} 个样本可用于发布检查`} ok={lockedHoldouts.length > 0} />
        <EvalFact label="最新发布评估" value={formatTime(latestEvaluation)} note={`${reports.length} 份可追溯评估报告`} ok={Boolean(latestEvaluation)} />
        <EvalFact label="当前结论" value={report ? decisionLabel(report.deployment_decision) : "尚未运行"} note={report ? `${report.gate_reasons.length} 条判断依据` : "选择模型后生成结论"} ok={report?.deployment_decision === "allow"} />
        <EvalFact label="错误证据" value={`${allErrors.length} 个样本`} note={allErrors.length ? "可用于下一轮数据改进" : "当前没有错误样本记录"} ok={allErrors.length === 0} />
      </div>
    </Card>

    <Row gutter={[12, 12]} align="stretch" className="equal-card-row">
      <Col xs={24} xl={7}><Card title="创建对比评估"><Form disabled={busy} layout="vertical" form={form} onFinish={runEval}>
        <Form.Item label="任务上下文" name="task" rules={[{ required: true, message: "请选择检测任务" }]}><Select showSearch optionFilterProp="label" notFoundContent="暂无检测任务" options={taskOptions} onChange={selectTask} /></Form.Item>
        <Form.Item label="基线模型" name="base_model_id" rules={[{ required: true, message: "请选择基线" }]}><Select allowClear showSearch optionFilterProp="label" notFoundContent="没有同任务基线模型" options={baseOptions.map((item) => ({ label: `${item.model_name} · ${item.version_id} · ${item.stage}`, value: item.version_id }))} /></Form.Item>
        <Form.Item label="候选模型" name="candidate_model_id" rules={[{ required: true, message: "请选择候选模型" }]}><Select allowClear showSearch optionFilterProp="label" notFoundContent="没有 dev/staging 候选模型" options={candidateOptions.map((item) => ({ label: `${item.model_name} · ${item.version_id} · ${item.stage}`, value: item.version_id }))} /></Form.Item>
          <Form.Item label="独立发布测试集" name="holdout_dataset_id" rules={[{ required: true, message: "请选择发布测试集" }]}><Select allowClear showSearch optionFilterProp="label" notFoundContent="没有同任务发布测试集" options={holdoutOptions.map((item) => ({ label: `${item.dataset_id} · ${item.sample_count} 样本 · ${item.task}`, value: item.dataset_id }))} /></Form.Item>
          <Alert type={prerequisitesLoading ? "info" : cannotEvaluate ? "warning" : "info"} showIcon title={prerequisitesLoading ? "正在加载评估条件" : cannotEvaluate ? "评估条件未满足" : "已自动匹配同任务数据"} description={prerequisitesLoading ? "模型版本与发布测试集加载完成后即可选择。" : cannotEvaluate ? prerequisiteIssues.join("；") : "候选模型、基准模型和发布测试集属于同一任务。"} className="asset-form-alert" />
          <Button type="primary" htmlType="submit" icon={<ShieldCheck size={15} />} loading={activeAction === "evaluate"} disabled={cannotEvaluate || prerequisitesLoading || busy} block>运行发布评估</Button>
      </Form></Card></Col>
      <Col xs={24} xl={17}><Card loading={loading && reports.length === 0} title="发布评估结论" extra={reports.length > 0 && <Select disabled={busy} className="eval-report-selector" aria-label="历史评估报告" value={report?.report_id} onChange={selectReport} options={reports.map((item) => ({ value: item.report_id, label: `${decisionShortLabel(item.deployment_decision)} · ${formatTime(item.created_at)} · ${compactId(item.report_id, 18)}` }))} />}>
        {!report ? <div className="eval-empty"><GitCompare size={34} /><strong>等待评估</strong><span>选择基准模型、候选模型和发布测试集后生成指标对比、错误证据与发布建议</span></div> : <>
          <div className={`eval-decision is-${report.deployment_decision ?? "needs_review"}`}>{decisionIcon(report.deployment_decision)}<div><strong>{decisionLabel(report.deployment_decision)}</strong><span>{report.summary || "评估已完成"}</span></div></div>
          <div className="eval-context-grid">
            <ContextFact label="基线版本" value={compactId(report.base_version_id, 24)} />
            <ContextFact label="候选版本" value={compactId(report.candidate_version_id, 24)} />
            <ContextFact label="发布测试集" value={compactId(report.holdout_dataset_id, 24)} />
            <ContextFact label="候选是否胜出" value={report.version_comparison.candidate_wins ? "是" : "否"} />
            <ContextFact label="报告时间" value={formatTime(report.created_at)} />
          </div>
          <div className="eval-gates">{report.gate_reasons.length ? report.gate_reasons.map((reason, index) => <Tag key={`${reason}-${index}`} color={report.deployment_decision === "allow" ? "green" : "orange"}>{reason}</Tag>) : <Tag color="green">所有发布检查已通过</Tag>}</div>
          <div className="eval-review-grid"><div><span>对比依据</span><strong>{report.version_comparison.rationale || "报告未提供额外对比说明"}</strong></div><div><span>发布建议</span><strong>{report.deployment_suggestion.rationale || "报告未提供额外发布说明"}</strong></div></div>
          <div className="eval-release-action">
            {canApplyRelease && <Button type="primary" icon={<ShieldCheck size={15} />} loading={activeAction === "release"} disabled={busy} onClick={applyRelease}>确认并发布到正式环境</Button>}
            {report.deployment_decision === "allow" && releaseApplied && <Tag color="green">候选已在正式环境</Tag>}
            {report.deployment_decision === "allow" && !releaseApplied && reportCandidate?.stage !== "staging" && <Tag color="orange">候选模型尚未进入待发布状态</Tag>}
          </div>
          <Row gutter={[10, 10]} className="equal-metric-row">{comparison.slice(0, 4).map((item) => <Col xs={12} lg={6} key={item.key}><div className="eval-metric"><span>{item.name}</span><strong>{item.candidate == null ? "-" : `${item.candidate.toFixed(1)}%`}</strong>{item.delta == null ? <small>缺少同口径指标</small> : <small className={item.delta >= 0 ? "is-positive" : "is-negative"}>{item.delta >= 0 ? "+" : ""}{(item.delta * 100).toFixed(1)} 个百分点</small>}</div></Col>)}</Row>
        </>}
      </Card></Col>
    </Row>

    <Row gutter={[12, 12]} align="stretch" className="equal-card-row">
      <Col xs={24} xl={15}><Card title="指标对比证据" extra={<span className="asset-evidence-note">同一发布测试集、同一评价口径</span>}>{report ? <div className="chart-box" role="img" aria-label={`基准与候选模型在 ${report.holdout_dataset_id ?? "发布测试集"} 上的指标对比图`}><ResponsiveContainer width="100%" height={270}><BarChart data={comparison}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="name" /><YAxis domain={[0, 100]} /><Tooltip /><Legend /><Bar dataKey="base" name="基准" fill="#94a3b8" radius={[4, 4, 0, 0]} /><Bar dataKey="candidate" name="候选" fill="#1677ff" radius={[4, 4, 0, 0]} /></BarChart></ResponsiveContainer></div> : <div className="eval-empty"><GitCompare size={30} /><strong>暂无可对比指标</strong><span>运行评估后展示同一发布测试集上的基准与候选结果</span></div>}</Card></Col>
      <Col xs={24} xl={9}><Card title="错误样本分布" extra={<Typography.Text type="secondary">{report ? "当前报告" : "全局"}共 {displayedErrors.length} 条</Typography.Text>}>{reportErrorsError && <Alert type="warning" showIcon title="错误样本加载失败" description={reportErrorsError} className="asset-inline-alert" />}<div className="error-distribution"><ErrorBar label="误报" value={errorStats.fp} total={displayedErrors.length} color="#fa8c16" /><ErrorBar label="漏报" value={errorStats.fn} total={displayedErrors.length} color="#f5222d" /><ErrorBar label="边界错误" value={errorStats.boundary} total={displayedErrors.length} color="#1677ff" /></div><Table loading={reportErrorsLoading || (loading && !report)} size="small" rowKey="case_id" pagination={{ pageSize: 6, hideOnSinglePage: true }} locale={{ emptyText: reportErrorsLoading ? "正在加载错误样本…" : report ? "该报告未记录错误样本" : "暂无错误样本" }} scroll={{ x: 760 }} dataSource={displayedErrors} columns={[{ title: "类型", dataIndex: "error_type", width: 130, render: (value) => <StatusTag value={value} /> }, { title: "样本", dataIndex: "sample_id", width: 180, render: (value) => <span className="mono-text" title={value ?? "-"}>{compactId(value ?? "-", 20)}</span> }, { title: "真值 / 预测", width: 160, render: (_: unknown, item: ErrorCase) => <div className="asset-primary"><strong>{item.ground_truth_label ?? "-"}</strong><span>{item.predicted_label ?? "-"}</span></div> }, { title: "告警类型", dataIndex: "alarm_type", width: 100 }, { title: "区域", dataIndex: "camera_area", width: 120, ellipsis: true }, { title: "置信度", dataIndex: "predicted_confidence", width: 80, render: (value) => value == null ? "-" : asPercent(value) }]} /></Card></Col>
    </Row>

    <Card title="模型版本与最新评估证据" extra={<Typography.Text type="secondary">共 {versions.length} 个版本 · {unevaluated} 个待评估</Typography.Text>}><Table loading={loading && versions.length === 0} rowKey="version_id" dataSource={versions} scroll={{ x: 1740 }} locale={{ emptyText: loading ? "正在加载模型版本…" : "暂无模型版本" }} pagination={{ pageSize: 8, showSizeChanger: true, showTotal: (total) => `共 ${total} 个` }} columns={[
      { title: "版本", dataIndex: "version_id", width: 220, render: (value: string) => <Typography.Text className="mono-text" copyable={{ text: value }}>{compactId(value, 28)}</Typography.Text> },
      { title: "模型 / 任务", width: 160, render: (_: unknown, item: ModelVersion) => <div className="asset-primary"><strong>{item.model_name}</strong><span>{item.task}</span></div> },
      { title: "阶段", dataIndex: "stage", width: 100, render: (value) => <StatusTag value={value} /> },
      { title: "训练数据集", width: 200, render: (_: unknown, item: ModelVersion) => <div className="asset-primary"><strong>{item.training_config.dataset_version}</strong><span>{item.training_config.dataset_size} 样本 · 训练 {item.training_config.epoch ?? "-"} 轮</span></div> },
      { title: "发布测试集", width: 180, render: (_: unknown, item: ModelVersion) => metricByVersion.get(item.version_id)?.dataset_id ?? "-" },
      { title: "mAP50-95", width: 105, render: (_: unknown, item: ModelVersion) => asPercent(metricByVersion.get(item.version_id)?.map50_95) },
      { title: "Precision / Recall", width: 150, render: (_: unknown, item: ModelVersion) => { const metric = metricByVersion.get(item.version_id); return `${asPercent(metric?.precision)} / ${asPercent(metric?.recall)}`; } },
      { title: "评估证据", width: 110, render: (_: unknown, item: ModelVersion) => metricByVersion.has(item.version_id) ? <Tag color="green">已评估</Tag> : <Tag color="orange">待评估</Tag> },
      { title: "最新评估时间", width: 155, render: (_: unknown, item: ModelVersion) => formatTime(metricByVersion.get(item.version_id)?.evaluated_at) },
      { title: "创建时间", dataIndex: "created_at", width: 155, render: formatTime },
      { title: "操作", width: 170, fixed: "right" as const, render: (_: unknown, item: ModelVersion) => <Space><Button size="small" disabled={busy} onClick={() => setModelRole(item, "base_model_id")}>设为基线</Button><Button size="small" disabled={busy || !["dev", "staging"].includes(item.stage)} onClick={() => setModelRole(item, "candidate_model_id")}>设为候选</Button></Space> },
    ]} /></Card>

    <Card className="eval-report-history" title="评估报告历史" extra={<Typography.Text type="secondary">共 {reports.length} 份 · 可回看发布依据</Typography.Text>}><Table loading={loading && reports.length === 0} rowKey="report_id" dataSource={reports} scroll={{ x: 1400 }} locale={{ emptyText: loading ? "正在加载评估报告…" : "暂无评估报告" }} pagination={{ pageSize: 8, hideOnSinglePage: true, showTotal: (total) => `共 ${total} 份` }} columns={[
      { title: "报告", dataIndex: "report_id", width: 220, render: (value: string) => <Typography.Text className="mono-text" copyable={{ text: value }}>{compactId(value, 26)}</Typography.Text> },
      { title: "结论", dataIndex: "deployment_decision", width: 120, render: (value) => <Tag color={value === "allow" ? "green" : value === "reject" ? "red" : "orange"}>{decisionShortLabel(value)}</Tag> },
      { title: "基线", dataIndex: "base_version_id", width: 190, render: (value: string) => <span className="mono-text" title={value}>{compactId(value, 22)}</span> },
      { title: "候选", dataIndex: "candidate_version_id", width: 190, render: (value: string) => <span className="mono-text" title={value}>{compactId(value, 22)}</span> },
      { title: "发布测试集", dataIndex: "holdout_dataset_id", width: 190, render: (value: string | null) => <span className="mono-text" title={value ?? "-"}>{compactId(value, 22)}</span> },
      { title: "mAP50-95 Δ", width: 110, render: (_: unknown, item: ModelEvalReport) => formatMetricDelta(item.version_comparison.metric_deltas.map50_95_delta) },
      { title: "错误样本", width: 90, render: (_: unknown, item: ModelEvalReport) => item.error_case_ids.length },
      { title: "创建时间", dataIndex: "created_at", width: 155, render: formatTime },
      { title: "操作", width: 90, fixed: "right" as const, render: (_: unknown, item: ModelEvalReport) => <Button size="small" disabled={busy} type={item.report_id === report?.report_id ? "primary" : "default"} icon={<Eye size={13} />} onClick={() => selectReport(item.report_id)}>查看</Button> },
    ]} /></Card>
  </div>;
}

function EvalKpi({ title, value, suffix, note }: { title: string; value: number; suffix?: string; note: string }) { return <Col xs={24} sm={12} lg={6}><Card size="small" className="agent-kpi-card"><Statistic title={title} value={value} suffix={suffix} /><div className="agent-kpi-note">{note}</div></Card></Col>; }
function EvalFact({ label, value, note, ok }: { label: string; value: string; note: string; ok: boolean }) { return <div className="asset-runtime-item"><span>{label}</span><strong>{value}</strong><small className={ok ? "is-ok" : "is-warning"}>{note}</small></div>; }
function ContextFact({ label, value }: { label: string; value: string }) { return <div><span>{label}</span><strong className="mono-text">{value}</strong></div>; }
function ErrorBar({ label, value, total, color }: { label: string; value: number; total: number; color: string }) { return <div><div><span>{label}</span><strong>{value}</strong></div><Progress percent={total ? Math.round(value / total * 100) : 0} showInfo={false} strokeColor={color} /></div>; }
function decisionLabel(value: ModelEvalReport["deployment_decision"]) { return value === "allow" ? "允许进入发布流程" : value === "reject" ? "拒绝发布" : "需要人工复核"; }
function decisionShortLabel(value: ModelEvalReport["deployment_decision"]) { return value === "allow" ? "允许" : value === "reject" ? "拒绝" : "待复核"; }
function decisionIcon(value: ModelEvalReport["deployment_decision"]) { return value === "allow" ? <CheckCircle2 /> : value === "reject" ? <XCircle /> : <AlertTriangle />; }
function metricName(value: typeof KEYS[number]) { return value === "map50" ? "mAP50" : value === "map50_95" ? "mAP50-95" : value === "f1" ? "F1" : value[0].toUpperCase() + value.slice(1); }
function formatMetricDelta(value: number | undefined) { if (value == null || !Number.isFinite(value)) return "-"; return `${value >= 0 ? "+" : ""}${(value * 100).toFixed(1)} pp`; }
