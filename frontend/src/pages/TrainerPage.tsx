import { useEffect, useMemo, useState } from "react";
import { App as AntApp, Button, Card, Col, Drawer, Form, Input, InputNumber, Progress, Row, Select, Space, Statistic, Switch, Table, Tag, Typography } from "antd";
import { Box, Cpu, FileBox, Play, RefreshCw, Rocket, RotateCcw, ScrollText } from "lucide-react";
import { datasetApi, trainerApi } from "../api";
import type { DatasetVersion, TrainingJob, TrainerRuntime } from "../types";
import { compactId, formatTime, StatusTag } from "./dashboardUtils";

type SubmitValues = { dataset_id: string; base_model?: string; epochs?: number; imgsz?: number; batch?: number; device?: string; dry_run?: boolean };

export function TrainerPage() {
  const { message } = AntApp.useApp();
  const [form] = Form.useForm<SubmitValues>();
  const [datasets, setDatasets] = useState<DatasetVersion[]>([]);
  const [jobs, setJobs] = useState<TrainingJob[]>([]);
  const [runtime, setRuntime] = useState<TrainerRuntime | null>(null);
  const [selected, setSelected] = useState<TrainingJob | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [drawer, setDrawer] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [loading, setLoading] = useState(false);

  const load = async () => {
    setLoading(true);
    const [ds, js, rt] = await Promise.all([datasetApi.list().catch(() => []), trainerApi.listJobs(50).catch(() => []), trainerApi.runtime().catch(() => null)]);
    setDatasets(ds); setJobs(js); setRuntime(rt);
    setSelected((current) => current ? js.find((j) => j.job_id === current.job_id) ?? null : null);
    setLoading(false);
  };
  useEffect(() => { void load(); const timer = window.setInterval(() => void load(), 8_000); return () => window.clearInterval(timer); }, []);
  useEffect(() => { if (runtime && !form.isFieldTouched("device")) form.setFieldValue("device", runtime.recommended_device); }, [form, runtime]);
  useEffect(() => { if (!selected) return setLogs([]); trainerApi.getLog(selected.job_id, 200).then((r) => setLogs(r.lines)).catch(() => setLogs(selected.log_tail ?? [])); }, [selected]);

  const terminal = jobs.filter((j) => ["succeeded", "failed", "cancelled"].includes(j.status));
  const succeeded = jobs.filter((j) => j.status === "succeeded");
  const running = jobs.filter((j) => ["pending", "running"].includes(j.status));
  const resumable = jobs.filter((j) => j.status === "failed" && Number(j.progress.epoch ?? 0) > 0);
  const weights = jobs.filter((j) => Boolean(j.weights_path));
  const successRate = terminal.length ? Math.round(succeeded.length / terminal.length * 100) : 0;

  const submit = async (v: SubmitValues) => {
    setSubmitting(true);
    try {
      const job = await trainerApi.submitJob({ dataset_id: v.dataset_id, base_model: v.base_model || "yolo11n.pt", epochs: v.epochs ?? 20, imgsz: v.imgsz ?? 640, batch: v.batch ?? 8, device: v.device ?? "0", dry_run: v.dry_run ?? false });
      message.success(`训练任务已提交：${job.job_id}`); setDrawer(false); setSelected(job); await load();
    } catch (e) { message.error(e instanceof Error ? e.message : "提交训练失败"); } finally { setSubmitting(false); }
  };
  const promote = async (job: TrainingJob) => { try { const r = await trainerApi.promote(job.job_id, "staging"); message.success(`已注册模型版本 ${r.version_id}`); await load(); } catch (e) { message.error(e instanceof Error ? e.message : "注册失败"); } };
  const resume = async (job: TrainingJob) => { try { const r = await trainerApi.resumeJob(job.job_id); message.success(`已从 epoch ${job.progress.epoch ?? 0} 恢复`); setSelected(r); await load(); } catch (e) { message.error(e instanceof Error ? e.message : "恢复失败"); } };

  const columns = useMemo(() => [
    { title: "任务", dataIndex: "job_id", width: 190, render: (v: string) => <span className="mono-text">{compactId(v, 22)}</span> },
    { title: "数据集 / 模型", width: 250, render: (_: unknown, j: TrainingJob) => <div className="asset-primary"><strong>{j.dataset_id}</strong><span>{j.hyper_params?.base_weights ?? j.model_name}</span></div> },
    { title: "状态", dataIndex: "status", width: 100, render: (v: string) => <StatusTag value={v} /> },
    { title: "进度", width: 180, render: (_: unknown, j: TrainingJob) => <div className="asset-progress"><Progress percent={progressOf(j)} size="small" /><span>epoch {String(j.progress.epoch ?? 0)}/{String(j.progress.epochs ?? j.hyper_params?.epochs ?? "-")}</span></div> },
    { title: "mAP50", width: 90, render: (_: unknown, j: TrainingJob) => metric(j.result_metrics, "metrics/mAP50(B)") },
    { title: "权重", width: 90, render: (_: unknown, j: TrainingJob) => j.weights_path ? <Tag color="green">已生成</Tag> : <Tag>暂无</Tag> },
    { title: "创建时间", dataIndex: "created_at", width: 150, render: formatTime },
    { title: "操作", fixed: "right" as const, width: 170, render: (_: unknown, j: TrainingJob) => <Space>{j.status === "failed" && Number(j.progress.epoch ?? 0) > 0 && <Button size="small" icon={<RotateCcw size={13} />} onClick={(e) => { e.stopPropagation(); void resume(j); }}>恢复</Button>}{j.status === "succeeded" && j.weights_path && !j.dry_run && <Button size="small" icon={<Rocket size={13} />} onClick={(e) => { e.stopPropagation(); void promote(j); }}>注册</Button>}</Space> },
  ], []);

  return <div className="page model-assets-page">
    <div className="asset-page-heading"><div><Typography.Title level={3}>模型与权重</Typography.Title><Typography.Text type="secondary">追踪训练任务、检查权重产物并注册可评估的模型版本</Typography.Text></div><Space><Button icon={<RefreshCw size={15} />} loading={loading} onClick={() => void load()}>刷新</Button><Button type="primary" icon={<Play size={15} />} onClick={() => setDrawer(true)}>手工训练</Button></Space></div>
    <Row gutter={[12, 12]}>
      <AssetKpi title="活跃任务" value={running.length} note="pending + running" icon={<Cpu size={17} />} />
      <AssetKpi title="训练成功率" value={successRate} suffix="%" note={`${succeeded.length}/${terminal.length} 个终态任务`} icon={<Box size={17} />} />
      <AssetKpi title="权重资产" value={weights.length} note="可注册为 ModelVersion" icon={<FileBox size={17} />} />
      <AssetKpi title="可断点恢复" value={resumable.length} note="失败但存在 checkpoint" icon={<RotateCcw size={17} />} />
    </Row>
    <Card title="训练任务与权重资产" extra={<Typography.Text type="secondary">共 {jobs.length} 条 · 每 8 秒刷新</Typography.Text>}>
      <Table rowKey="job_id" dataSource={jobs} columns={columns} scroll={{ x: 1220 }} pagination={{ pageSize: 10 }} onRow={(j) => ({ onClick: () => setSelected(j) })} rowClassName={(j) => selected?.job_id === j.job_id ? "asset-row-selected" : ""} />
    </Card>
    {selected && <Row gutter={[12, 12]}>
      <Col xs={24} xl={9}><Card title="选中任务"><div className="asset-detail-grid"><Detail label="Job ID" value={selected.job_id} mono /><Detail label="执行后端" value={selected.execution_backend ?? "-"} /><Detail label="耗时" value={duration(selected.elapsed_ms)} /><Detail label="设备" value={String(selected.hyper_params?.device ?? "-")} /><Detail label="权重路径" value={selected.weights_path ?? "-"} mono wide /><Detail label="产物目录" value={selected.artifact_uri ?? "-"} mono wide /></div></Card></Col>
      <Col xs={24} xl={15}><Card title="训练日志" extra={<ScrollText size={16} />}><div className="log-panel asset-log">{logs.length ? logs.join("\n") : "暂无训练日志"}</div></Card></Col>
    </Row>}
    <Drawer title="提交手工训练任务" open={drawer} onClose={() => setDrawer(false)} width={460} destroyOnClose>
      <Form layout="vertical" form={form} onFinish={submit} initialValues={{ base_model: "yolo11n.pt", epochs: 20, imgsz: 640, batch: 8, device: runtime?.recommended_device ?? "0", dry_run: false }}>
        <Form.Item label="训练数据集" name="dataset_id" rules={[{ required: true, message: "请选择数据集" }]}><Select showSearch options={datasets.filter((d) => d.purpose !== "holdout" && d.sample_count > 0).map((d) => ({ label: `${d.dataset_id} · ${d.sample_count} 样本`, value: d.dataset_id }))} /></Form.Item>
        <Form.Item label="基础权重" name="base_model"><Input /></Form.Item>
        <Row gutter={8}><Col span={8}><Form.Item label="Epochs" name="epochs"><InputNumber min={1} style={{ width: "100%" }} /></Form.Item></Col><Col span={8}><Form.Item label="Image Size" name="imgsz"><InputNumber min={64} step={32} style={{ width: "100%" }} /></Form.Item></Col><Col span={8}><Form.Item label="Batch" name="batch"><InputNumber min={1} style={{ width: "100%" }} /></Form.Item></Col></Row>
        <Form.Item label="训练设备" name="device"><Select options={[{ label: runtime?.cuda_available ? `CUDA 0 · ${runtime.cuda_device_name ?? "GPU"}` : "CUDA 0（不可用）", value: "0", disabled: !runtime?.cuda_available }, { label: "CPU", value: "cpu" }]} /></Form.Item>
        <Form.Item label="仅验证流程（Dry Run）" name="dry_run" valuePropName="checked"><Switch /></Form.Item>
        <Button type="primary" htmlType="submit" loading={submitting} block>提交异步训练</Button>
      </Form>
    </Drawer>
  </div>;
}

function AssetKpi({ title, value, suffix, note, icon }: { title: string; value: number; suffix?: string; note: string; icon: React.ReactNode }) { return <Col xs={12} lg={6}><Card size="small" className="agent-kpi-card"><Statistic title={title} value={value} suffix={suffix} prefix={icon} /><div className="agent-kpi-note">{note}</div></Card></Col>; }
function Detail({ label, value, mono, wide }: { label: string; value: string; mono?: boolean; wide?: boolean }) { return <div className={wide ? "is-wide" : ""}><span>{label}</span><strong className={mono ? "mono-text" : ""}>{value}</strong></div>; }
function progressOf(j: TrainingJob | null) { if (!j) return 0; if (j.status === "succeeded") return 100; const p = Number(j.progress.percent ?? j.progress.progress); if (Number.isFinite(p)) return Math.max(0, Math.min(100, Math.round(p))); return Math.max(0, Math.min(100, Math.round(Number(j.progress.epoch ?? 0) / Math.max(Number(j.progress.epochs ?? j.hyper_params?.epochs ?? 1), 1) * 100))); }
function metric(m: Record<string, number>, key: string) { const v = m[key]; return v == null ? "-" : `${(v * 100).toFixed(1)}%`; }
function duration(ms: number) { if (!ms) return "-"; const min = Math.round(ms / 60000); return min >= 60 ? `${(min / 60).toFixed(1)} h` : `${min} min`; }
