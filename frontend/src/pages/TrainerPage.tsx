import { useEffect, useRef, useState } from "react";
import { Alert, App as AntApp, Button, Card, Col, Drawer, Empty, Form, InputNumber, Progress, Row, Select, Space, Statistic, Table, Tag, Typography } from "antd";
import { Box, Cpu, Download, FileBox, Play, RefreshCw, Rocket, RotateCcw, ScrollText } from "lucide-react";
import { datasetApi, systemApi, trainerApi } from "../api";
import type { DatasetVersion, SystemStatus, TrainingJob, TrainerRuntime } from "../types";
import { compactId, formatTime, normalizeTrainingLogs, StatusTag } from "./dashboardUtils";

type SubmitValues = { dataset_id: string; base_model?: string; epochs?: number; imgsz?: number; batch?: number; device?: string };
const APPROVED_WEIGHTS = ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolov8n.pt", "yolov8s.pt", "yolov8m.pt"];

export function TrainerPage() {
  const { message } = AntApp.useApp();
  const [form] = Form.useForm<SubmitValues>();
  const [datasets, setDatasets] = useState<DatasetVersion[]>([]);
  const [jobs, setJobs] = useState<TrainingJob[]>([]);
  const [runtime, setRuntime] = useState<TrainerRuntime | null>(null);
  const [systemStatus, setSystemStatus] = useState<SystemStatus | null>(null);
  const [selected, setSelected] = useState<TrainingJob | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [drawer, setDrawer] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionJobId, setActionJobId] = useState<string | null>(null);
  const loadPromise = useRef<Promise<void> | null>(null);
  const mounted = useRef(true);

  const load = () => {
    if (loadPromise.current) return loadPromise.current;
    setLoading(true);
    const failures: string[] = [];
    // Each section is committed as soon as it arrives so a slower health check
    // does not keep the useful job and dataset data behind a blank page.
    const datasetRequest = datasetApi.list()
      .then((value) => { if (mounted.current) setDatasets(value); })
      .catch(() => { failures.push("数据集"); });
    const jobsRequest = trainerApi.listJobs(50)
      .then((nextJobs) => {
        if (!mounted.current) return;
        setJobs(nextJobs);
        setSelected((current) => current
          ? nextJobs.find((job) => job.job_id === current.job_id) ?? nextJobs[0] ?? null
          : nextJobs[0] ?? null);
      })
      .catch(() => { failures.push("训练任务"); });
    const runtimeRequest = trainerApi.runtime()
      .then((value) => { if (mounted.current) setRuntime(value); })
      .catch(() => { failures.push("GPU 运行时"); });
    const statusRequest = systemApi.status(false)
      .then((value) => { if (mounted.current) setSystemStatus(value); })
      .catch(() => { failures.push("训练服务"); });
    const pending = Promise.all([datasetRequest, jobsRequest, runtimeRequest, statusRequest])
      .then(() => {
        if (mounted.current) setLoadError(failures.length ? `以下数据加载失败：${failures.join("、")}。页面保留上一次成功数据，请重试。` : null);
      })
      .finally(() => {
        loadPromise.current = null;
        if (mounted.current) setLoading(false);
      });
    loadPromise.current = pending;
    return pending;
  };
  useEffect(() => {
    mounted.current = true;
    void load();
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") void load();
    }, 8_000);
    return () => { mounted.current = false; window.clearInterval(timer); };
  }, []);
  useEffect(() => { if (runtime && !form.isFieldTouched("device")) form.setFieldValue("device", runtime.recommended_device); }, [form, runtime]);
  useEffect(() => { setLogs([]); }, [selected?.job_id]);
  useEffect(() => {
    if (!selected) return;
    let cancelled = false;
    let polling = false;
    const loadLogs = async () => {
      if (polling) return;
      polling = true;
      try {
        const result = await trainerApi.getLog(selected.job_id, 200);
        if (!cancelled) setLogs(normalizeTrainingLogs(result.lines));
      } catch {
        if (!cancelled) setLogs(normalizeTrainingLogs(selected.log_tail ?? []));
      } finally {
        polling = false;
      }
    };
    void loadLogs();
    const timer = ["pending", "running"].includes(selected.status)
      ? window.setInterval(() => void loadLogs(), 4_000)
      : null;
    return () => {
      cancelled = true;
      if (timer != null) window.clearInterval(timer);
    };
  }, [selected?.job_id, selected?.status]);

  const terminal = jobs.filter((j) => ["succeeded", "failed", "cancelled"].includes(j.status));
  const trainingTerminal = terminal.filter((j) => j.status === "succeeded" || Boolean(j.started_at) || Number(j.progress.epoch ?? 0) > 0);
  const startupFailures = terminal.filter((j) => j.status === "failed" && !j.started_at && Number(j.progress.epoch ?? 0) === 0);
  const succeeded = jobs.filter((j) => j.status === "succeeded");
  const failed = jobs.filter((j) => j.status === "failed");
  const running = jobs.filter((j) => ["pending", "running"].includes(j.status));
  const queued = jobs.filter((j) => j.status === "pending");
  const resumable = jobs.filter(isResumable);
  const weights = jobs.filter((j) => Boolean(j.weights_path));
  const registered = jobs.filter((j) => Boolean(j.promoted_version_id));
  const successRate = trainingTerminal.length ? Math.round(succeeded.length / trainingTerminal.length * 100) : 0;
  const deviceReady = runtime?.gpu_required ? runtime.cuda_available : true;
  const trainingReady = Boolean(systemStatus?.training_ready && runtime?.ultralytics_installed && deviceReady);

  const refreshAfterMutation = async () => {
    if (loadPromise.current) await loadPromise.current;
    await load();
  };

  const submit = async (v: SubmitValues) => {
    const dataset = datasets.find((item) => item.dataset_id === v.dataset_id);
    if (!dataset) {
      message.error("所选训练数据集已不存在，请刷新后重新选择");
      return;
    }
    setSubmitting(true);
    try {
      const baseModel = v.base_model || "yolo11n.pt";
      const job = await trainerApi.submitJob({
        dataset_id: v.dataset_id,
        task: dataset.task,
        model_name: `${baseModel.replace(/\.pt$/i, "")}_${dataset.task}_manual`,
        base_model: baseModel,
        epochs: v.epochs ?? 20,
        imgsz: v.imgsz ?? 640,
        batch: v.batch ?? 8,
        device: v.device ?? "0",
      });
      if (!mounted.current) return;
      message.success(`训练任务已提交：${job.job_id}`);
      setDrawer(false);
      setSelected(job);
      await refreshAfterMutation();
    } catch (e) {
      if (mounted.current) message.error(e instanceof Error ? e.message : "提交训练失败");
    } finally {
      if (mounted.current) setSubmitting(false);
    }
  };
  const promote = async (job: TrainingJob) => {
    if (actionJobId) return;
    setActionJobId(job.job_id);
    try {
      const result = await trainerApi.promote(job.job_id, "staging");
      if (!mounted.current) return;
      message.success(`已注册模型版本 ${result.version_id}`);
      await refreshAfterMutation();
    } catch (error) {
      if (mounted.current) message.error(error instanceof Error ? error.message : "注册失败");
    } finally {
      if (mounted.current) setActionJobId(null);
    }
  };
  const resume = async (job: TrainingJob) => {
    if (actionJobId) return;
    setActionJobId(job.job_id);
    try {
      const result = await trainerApi.resumeJob(job.job_id);
      if (!mounted.current) return;
      message.success(`已从第 ${displayEpoch(job)} 轮恢复`);
      setSelected(result);
      await refreshAfterMutation();
    } catch (error) {
      if (mounted.current) message.error(error instanceof Error ? error.message : "恢复失败");
    } finally {
      if (mounted.current) setActionJobId(null);
    }
  };

  const columns = [
    { title: "任务", dataIndex: "job_id", width: 190, render: (v: string) => <span className="mono-text">{compactId(v, 22)}</span> },
    { title: "数据集 / 模型", width: 230, render: (_: unknown, j: TrainingJob) => <div className="asset-primary"><strong>{j.dataset_id}</strong><span>{j.hyper_params?.base_weights ?? j.model_name} · {taskLabel(j.task)}</span></div> },
    { title: "训练配置", width: 190, render: (_: unknown, j: TrainingJob) => <div className="asset-primary"><strong>{j.hyper_params?.epochs ?? "-"} 轮 · {j.hyper_params?.imgsz ?? "-"} px</strong><span>每批 {j.hyper_params?.batch ?? "-"} 张 · 设备 {j.hyper_params?.device ?? "-"}</span></div> },
    { title: "状态", dataIndex: "status", width: 100, render: (_: string, j: TrainingJob) => <JobStatusTag job={j} /> },
    { title: "进度", width: 180, render: (_: unknown, j: TrainingJob) => <div className="asset-progress"><Progress percent={progressOf(j)} size="small" /><span>第 {displayEpoch(j)}/{String(j.progress.epochs ?? j.hyper_params?.epochs ?? "-")} 轮</span></div> },
    { title: "训练验证 mAP50 / 50-95", width: 155, render: (_: unknown, j: TrainingJob) => <div className="asset-primary"><strong>{metric(j.result_metrics, ["map50", "metrics/mAP50(B)"])}</strong><span>{metric(j.result_metrics, ["map50_95", "metrics/mAP50-95(B)"])}</span></div> },
    { title: "耗时", width: 90, render: (_: unknown, j: TrainingJob) => duration(j.elapsed_ms) },
    { title: "权重资产", width: 105, render: (_: unknown, j: TrainingJob) => j.promoted_version_id ? <Tag color="blue">已注册</Tag> : j.weights_path ? <Tag color="green">待注册</Tag> : <Tag>暂无</Tag> },
    { title: "创建时间", dataIndex: "created_at", width: 150, render: formatTime },
    { title: "操作", width: 190, render: (_: unknown, j: TrainingJob) => <Space>{isResumable(j) && <Button size="small" disabled={actionJobId !== null && actionJobId !== j.job_id} loading={actionJobId === j.job_id} icon={<RotateCcw size={13} />} onClick={(e) => { e.stopPropagation(); void resume(j); }}>恢复</Button>}{j.status === "succeeded" && j.weights_path && !j.promoted_version_id && <Button size="small" disabled={actionJobId !== null && actionJobId !== j.job_id} loading={actionJobId === j.job_id} icon={<Rocket size={13} />} onClick={(e) => { e.stopPropagation(); void promote(j); }}>注册</Button>}</Space> },
  ];

  return <div className="page model-assets-page training-jobs-page">
    <div className="page-toolbar"><Space><Button aria-label="刷新训练任务和运行环境" icon={<RefreshCw size={15} />} loading={loading} onClick={() => void load()}>刷新</Button><Button type="primary" icon={<Play size={15} />} disabled={!trainingReady} title={trainingReady ? undefined : "训练链路未就绪"} onClick={() => setDrawer(true)}>手工训练</Button></Space></div>
    {loadError && <Alert type="warning" showIcon title="部分训练任务数据未刷新" description={loadError} action={<Button size="small" onClick={() => void load()}>重试</Button>} />}
    <Row gutter={[12, 12]} className="equal-card-row">
      <AssetKpi title="活跃任务" value={running.length} note={`${queued.length} 个排队 · ${running.length - queued.length} 个训练中`} icon={<Cpu size={17} />} />
      <AssetKpi title="真实训练成功率" value={successRate} suffix="%" note={`${succeeded.length}/${trainingTerminal.length} 个已启动训练 · ${startupFailures.length} 个启动前失败`} icon={<Box size={17} />} />
      <AssetKpi title="权重资产" value={weights.length} note={`${registered.length} 个已注册 · ${Math.max(weights.length - registered.length, 0)} 个待注册`} icon={<FileBox size={17} />} />
      <AssetKpi title="可断点恢复" value={resumable.length} note="失败但保留了训练断点" icon={<RotateCcw size={17} />} />
    </Row>
    <Card title="训练执行环境" className="asset-runtime-card" extra={<Tag color={trainingReady ? "green" : "orange"}>{trainingReady ? "完整训练链路就绪" : "训练链路未就绪"}</Tag>}>
      <div className="asset-runtime-grid">
        <AssetFact label="训练设备" value={runtime?.cuda_available ? runtime.cuda_device_name ?? "CUDA GPU" : "CPU（备用）"} note={runtime?.cuda_available ? `${runtime.cuda_device_count} 张 CUDA 设备` : "CUDA 当前不可用"} ok={Boolean(runtime?.cuda_available)} />
        <AssetFact label="GPU 显存" value={runtime?.cuda_total_memory_gb ? `${runtime.cuda_total_memory_gb.toFixed(1)} GB` : "-"} note={`推荐设备 ${runtime?.recommended_device ?? "-"}`} ok={Boolean(runtime?.cuda_available)} />
        <AssetFact label="YOLO 运行时" value={runtime?.ultralytics_installed ? "Ultralytics 已安装" : "未安装"} note={runtime?.ultralytics_installed ? "可执行真实训练" : "训练任务将无法启动"} ok={Boolean(runtime?.ultralytics_installed)} />
        <AssetFact label="执行模式" value="真实异步训练" note="训练由独立持久进程执行" ok={Boolean(runtime?.ultralytics_installed)} />
        <AssetFact label="已注册版本" value={`${registered.length} 个`} note="已进入模型版本库" ok={registered.length > 0} />
        <AssetFact label="异常任务" value={`${failed.length} 个`} note={`${startupFailures.length} 个启动前失败 · ${resumable.length} 个可恢复`} ok={failed.length === 0} />
      </div>
    </Card>
    <Card title="训练任务" extra={<Typography.Text type="secondary">共 {jobs.length} 条 · 每 8 秒刷新</Typography.Text>}>
      <Table loading={loading && jobs.length === 0} rowKey="job_id" dataSource={jobs} columns={columns} scroll={{ x: 1590 }} pagination={{ pageSize: 10, showSizeChanger: true, showTotal: (total) => `共 ${total} 条` }} locale={{ emptyText: loading ? "正在加载训练任务…" : "暂无训练任务" }} onRow={(job) => ({
        onClick: () => setSelected(job),
        onKeyDown: (event) => {
          if (event.target !== event.currentTarget) return;
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            setSelected(job);
          }
        },
        tabIndex: 0,
        role: "row",
        "aria-label": `查看训练任务 ${job.job_id}`,
        "aria-selected": selected?.job_id === job.job_id,
      })} rowClassName={(job) => selected?.job_id === job.job_id ? "asset-row-selected" : "asset-row-interactive"} />
    </Card>
    {selected && <Row gutter={[12, 12]} align="stretch" className="equal-card-row">
      <Col xs={24} xl={11}><Card title="任务详情与训练证据" extra={<Space wrap><JobStatusTag job={selected} />{selected.weights_path && <Button size="small" href={trainerApi.artifactUrl(selected.job_id, "weights")} target="_blank" rel="noopener noreferrer" icon={<Download size={13} />}>权重</Button>}{selected.metrics_path && <Button size="small" href={trainerApi.artifactUrl(selected.job_id, "metrics")} target="_blank" rel="noopener noreferrer" icon={<Download size={13} />}>指标</Button>}{selected.log_path && <Button size="small" href={trainerApi.artifactUrl(selected.job_id, "log")} target="_blank" rel="noopener noreferrer" icon={<Download size={13} />}>日志</Button>}</Space>}>
        <div className="asset-detail-grid"><Detail label="任务 ID" value={selected.job_id} mono wide /><Detail label="检测任务" value={taskLabel(selected.task)} /><Detail label="训练数据集" value={selected.dataset_id} mono /><Detail label="基础权重" value={selected.hyper_params?.base_weights ?? selected.model_name} /><Detail label="训练参数" value={`${selected.hyper_params?.epochs ?? "-"} 轮 · ${selected.hyper_params?.imgsz ?? "-"}px · 每批 ${selected.hyper_params?.batch ?? "-"} 张`} /><Detail label="设备 / 执行方式" value={`${selected.hyper_params?.device ?? "-"} / ${executionBackendLabel(selected.execution_backend)}`} /><Detail label="耗时" value={duration(selected.elapsed_ms)} /><Detail label="开始时间" value={formatTime(selected.started_at)} /><Detail label="结束时间" value={formatTime(selected.finished_at)} /><Detail label="注册版本" value={selected.promoted_version_id ?? "尚未注册"} mono /><Detail label="权重路径" value={selected.weights_path ?? "-"} mono wide /><Detail label="产物目录" value={selected.artifact_uri ?? "-"} mono wide /></div>
        <Typography.Text className="asset-metric-caption" type="secondary">以下为训练过程中的验证指标，最终发布结论以独立发布测试集为准</Typography.Text>
        <div className="asset-metric-strip"><MetricFact label="Precision" value={metric(selected.result_metrics, ["precision", "metrics/precision(B)"])} /><MetricFact label="Recall" value={metric(selected.result_metrics, ["recall", "metrics/recall(B)"])} /><MetricFact label="mAP50" value={metric(selected.result_metrics, ["map50", "metrics/mAP50(B)"])} /><MetricFact label="mAP50-95" value={metric(selected.result_metrics, ["map50_95", "metrics/mAP50-95(B)"])} /></div>
        {(selected.error_message || selected.error) && <Alert type="error" showIcon title={!selected.started_at && Number(selected.progress.epoch ?? 0) === 0 ? "训练启动前失败" : "训练任务错误"} description={selected.error_message ?? selected.error} />}
      </Card></Col>
      <Col xs={24} xl={13}><Card title="训练日志（北京时间）" extra={<Space><Typography.Text type="secondary">最近 {logs.length} 行</Typography.Text><ScrollText aria-hidden="true" size={16} /></Space>}><div className="log-panel asset-log" role="log" aria-live={selected.status === "running" ? "polite" : "off"} aria-label={`训练任务 ${selected.job_id} 的日志`}>{logs.length ? logs.join("\n") : "暂无训练日志"}</div></Card></Col>
    </Row>}
    {!selected && !loading && <Card><Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无训练任务；训练链路就绪后可提交手工训练" /></Card>}
    <Drawer rootClassName="asset-training-drawer" title="提交手工训练任务" open={drawer} onClose={() => { if (!submitting) setDrawer(false); }} size={460} closable={!submitting} maskClosable={!submitting} forceRender>
      <Form disabled={submitting} layout="vertical" form={form} onFinish={submit} initialValues={{ base_model: "yolo11n.pt", epochs: 20, imgsz: 640, batch: 8, device: runtime?.recommended_device ?? "0" }}>
        <Form.Item label="训练数据集" name="dataset_id" rules={[{ required: true, message: "请选择数据集" }]}><Select showSearch optionFilterProp="label" notFoundContent="没有可训练的数据集" options={datasets.filter((d) => d.purpose !== "holdout" && d.sample_count > 0 && d.classes.length > 0).map((d) => ({ label: `${d.dataset_id} · ${taskLabel(d.task)} · ${d.sample_count} 样本`, value: d.dataset_id }))} /></Form.Item>
        <Form.Item label="基础权重" name="base_model" rules={[{ required: true, message: "请选择允许的基础权重" }]}><Select options={APPROVED_WEIGHTS.map((value) => ({ label: value, value }))} /></Form.Item>
        <Row gutter={8}><Col xs={24} sm={8}><Form.Item label="训练轮数" name="epochs" rules={[{ required: true, type: "number", min: 1, max: 500, message: "范围 1–500" }]}><InputNumber min={1} max={500} style={{ width: "100%" }} /></Form.Item></Col><Col xs={24} sm={8}><Form.Item label="图片尺寸" name="imgsz" rules={[{ required: true, type: "number", min: 320, max: 1280, message: "范围 320–1280" }]}><InputNumber min={320} max={1280} step={32} style={{ width: "100%" }} /></Form.Item></Col><Col xs={24} sm={8}><Form.Item label="每批图片数" name="batch" rules={[{ required: true, type: "number", min: 1, max: 256, message: "范围 1–256" }]}><InputNumber min={1} max={256} style={{ width: "100%" }} /></Form.Item></Col></Row>
        <Form.Item label="训练设备" name="device" rules={[{ required: true, message: "请选择训练设备" }]}><Select options={[{ label: runtime?.cuda_available ? `CUDA 0 · ${runtime.cuda_device_name ?? "GPU"}` : "CUDA 0（不可用）", value: "0", disabled: !runtime?.cuda_available }, { label: runtime?.gpu_required ? "CPU（策略禁止）" : "CPU", value: "cpu", disabled: Boolean(runtime?.gpu_required) }]} /></Form.Item>
        <Alert type="info" showIcon title="将提交真实 YOLO 训练" description="任务会在独立训练进程中执行，并生成真实指标与模型权重。" />
        <Button type="primary" htmlType="submit" loading={submitting} block>提交真实异步训练</Button>
      </Form>
    </Drawer>
  </div>;
}

function AssetKpi({ title, value, suffix, note, icon }: { title: string; value: number; suffix?: string; note: string; icon: React.ReactNode }) { return <Col xs={24} sm={12} lg={6}><Card size="small" className="agent-kpi-card"><Statistic title={title} value={value} suffix={suffix} prefix={icon} /><div className="agent-kpi-note">{note}</div></Card></Col>; }
function AssetFact({ label, value, note, ok }: { label: string; value: string; note: string; ok: boolean }) { return <div className="asset-runtime-item"><span>{label}</span><strong>{value}</strong><small className={ok ? "is-ok" : "is-warning"}>{note}</small></div>; }
function Detail({ label, value, mono, wide }: { label: string; value: string; mono?: boolean; wide?: boolean }) { return <div className={wide ? "is-wide" : ""}><span>{label}</span><strong className={mono ? "mono-text" : ""}>{value}</strong></div>; }
function MetricFact({ label, value }: { label: string; value: string }) { return <div><span>{label}</span><strong>{value}</strong></div>; }
function JobStatusTag({ job }: { job: TrainingJob }) { return job.status === "failed" && !job.started_at && Number(job.progress.epoch ?? 0) === 0 ? <Tag color="orange">启动失败</Tag> : <StatusTag value={job.status} />; }
function progressOf(j: TrainingJob | null) { if (!j) return 0; if (j.status === "succeeded") return 100; const p = Number(j.progress.percent ?? j.progress.progress); if (Number.isFinite(p)) return Math.max(0, Math.min(100, Math.round(p))); return Math.max(0, Math.min(100, Math.round(Number(j.progress.epoch ?? 0) / Math.max(Number(j.progress.epochs ?? j.hyper_params?.epochs ?? 1), 1) * 100))); }
function displayEpoch(j: TrainingJob) { return String(j.progress.current_epoch ?? j.progress.epoch ?? 0); }
function isResumable(j: TrainingJob) { return j.status === "failed" && j.progress.resume_available === true; }
function metric(m: Record<string, number>, keys: string[]) { const v = keys.map((key) => m[key]).find((value) => value != null); return v == null ? "-" : `${(v * 100).toFixed(1)}%`; }
function duration(ms: number) { if (!ms) return "-"; if (ms < 60_000) return `${Math.max(1, Math.round(ms / 1000))} 秒`; const min = Math.round(ms / 60000); return min >= 60 ? `${(min / 60).toFixed(1)} 小时` : `${min} 分钟`; }
function executionBackendLabel(value: string | null | undefined) { return ({ celery: "持久训练队列", local: "本机执行", thread: "本机执行" } as Record<string, string>)[value ?? ""] ?? "-"; }
function taskLabel(value: string) { return ({ water_leak: "漏水检测", person_detect: "人体检测", person: "人体检测", person_detection: "人体检测", human: "人体检测", sleep: "睡岗检测", fall: "跌倒检测", ppe: "防护装备检测", custom: "自定义检测", phone: "手机使用检测", phone_use: "手机使用检测", mobile_phone: "手机使用检测" } as Record<string, string>)[value] ?? value.replace(/_/g, " "); }
