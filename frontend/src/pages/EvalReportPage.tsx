import { useEffect, useMemo, useState } from "react";
import { App as AntApp, Alert, Button, Card, Col, Form, Progress, Row, Select, Space, Statistic, Table, Tag, Typography } from "antd";
import { AlertTriangle, CheckCircle2, GitCompare, RefreshCw, ShieldCheck, XCircle } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { datasetApi, modelEvalApi } from "../api";
import type { DatasetVersion, ErrorCase, EvalMetric, ModelEvalReport, ModelVersion } from "../types";
import { asPercent, compactId, formatTime, StatusTag } from "./dashboardUtils";

type RunValues = { base_model_id: string; candidate_model_id: string; holdout_dataset_id: string };
const KEYS = ["map50", "map50_95", "precision", "recall", "f1"] as const;

export function EvalReportPage() {
  const { message } = AntApp.useApp(); const [form] = Form.useForm<RunValues>();
  const [versions, setVersions] = useState<ModelVersion[]>([]); const [datasets, setDatasets] = useState<DatasetVersion[]>([]);
  const [metrics, setMetrics] = useState<EvalMetric[]>([]); const [errors, setErrors] = useState<ErrorCase[]>([]);
  const [report, setReport] = useState<ModelEvalReport | null>(null); const [running, setRunning] = useState(false); const [loading, setLoading] = useState(false);
  const load = async () => { setLoading(true); const [v,d,m,e] = await Promise.all([modelEvalApi.listVersions().catch(()=>[]), datasetApi.list().catch(()=>[]), modelEvalApi.listMetrics().catch(()=>[]), modelEvalApi.listErrors().catch(()=>[])]); setVersions(v);setDatasets(d);setMetrics(m);setErrors(e);setLoading(false); };
  useEffect(() => { void load(); }, []);
  const runEval = async (v: RunValues) => { if (v.base_model_id === v.candidate_model_id) return message.warning("基线与候选模型不能相同"); setRunning(true); try { const r=await modelEvalApi.runEvaluation(v); setReport(r); setErrors(await modelEvalApi.listErrors(undefined,r.report_id).catch(()=>[])); message.success(`评估完成：${decisionLabel(r.deployment_decision)}`); } catch(e){message.error(e instanceof Error?e.message:"评估失败");} finally{setRunning(false);} };
  const base=report?.base_metric; const candidate=report?.candidate_metric;
  const comparison=KEYS.map((key)=>({ key, name: metricName(key), base:Number(((base?.[key]??0)*100).toFixed(2)), candidate:Number(((candidate?.[key]??0)*100).toFixed(2)), delta:(candidate?.[key]??0)-(base?.[key]??0) }));
  const errorStats=useMemo(()=>({ fp:errors.filter(e=>e.error_type==="false_positive").length, fn:errors.filter(e=>e.error_type==="false_negative").length, boundary:errors.filter(e=>e.error_type==="boundary").length }),[errors]);
  const evaluatedVersions=new Set(metrics.map(m=>m.version_id)).size; const production=versions.filter(v=>v.stage==="production").length;

  return <div className="page model-assets-page">
    <div className="asset-page-heading"><div><Typography.Title level={3}>评估与发布决策</Typography.Title><Typography.Text type="secondary">在锁定 holdout 上比较候选模型，以量化证据决定是否进入发布流程</Typography.Text></div><Button icon={<RefreshCw size={15}/>} loading={loading} onClick={()=>void load()}>刷新</Button></div>
    <Row gutter={[12,12]}>
      <EvalKpi title="模型版本" value={versions.length} note={`${production} 个 production`} />
      <EvalKpi title="已评估版本" value={evaluatedVersions} note={`${metrics.length} 条指标记录`} />
      <EvalKpi title="锁定 Holdout" value={datasets.filter(d=>d.purpose==="holdout"&&d.is_holdout_locked).length} note="不可变评估数据集" />
      <EvalKpi title="错误样本" value={errors.length} note={`FP ${errorStats.fp} · FN ${errorStats.fn}`} />
    </Row>
    <Row gutter={[12,12]} align="stretch">
      <Col xs={24} xl={7}><Card title="创建对比评估"><Form layout="vertical" form={form} onFinish={runEval}>
        <Form.Item label="基线模型" name="base_model_id" rules={[{required:true,message:"请选择基线"}]}><Select showSearch options={versions.map(v=>({label:`${v.version_id} · ${v.stage}`,value:v.version_id}))}/></Form.Item>
        <Form.Item label="候选模型" name="candidate_model_id" rules={[{required:true,message:"请选择候选模型"}]}><Select showSearch options={versions.map(v=>({label:`${v.version_id} · ${v.stage}`,value:v.version_id}))}/></Form.Item>
        <Form.Item label="锁定 Holdout" name="holdout_dataset_id" rules={[{required:true,message:"请选择 holdout"}]}><Select options={datasets.filter(d=>d.purpose==="holdout"&&d.is_holdout_locked).map(d=>({label:`${d.dataset_id} · ${d.sample_count} 样本`,value:d.dataset_id}))}/></Form.Item>
        <Alert type="info" showIcon message="评估不会修改模型或训练数据" description="只有锁定的 holdout 数据集可用于发布门禁。" className="asset-form-alert"/>
        <Button type="primary" htmlType="submit" icon={<ShieldCheck size={15}/>} loading={running} block>运行发布门禁评估</Button>
      </Form></Card></Col>
      <Col xs={24} xl={17}><Card title="发布门禁结论" extra={report&&<span className="mono-text">{compactId(report.report_id,20)}</span>}>
        {!report?<div className="eval-empty"><GitCompare size={34}/><strong>等待评估</strong><span>选择基线、候选模型和锁定 holdout 后生成对比证据</span></div>:<>
          <div className={`eval-decision is-${report.deployment_decision??"needs_review"}`}>{decisionIcon(report.deployment_decision)}<div><strong>{decisionLabel(report.deployment_decision)}</strong><span>{report.summary||"评估已完成"}</span></div></div>
          <div className="eval-gates">{report.gate_reasons.length?report.gate_reasons.map(r=><Tag key={r} color={report.deployment_decision==="allow"?"green":"orange"}>{r}</Tag>):<Tag color="green">所有门禁已通过</Tag>}</div>
          <Row gutter={[10,10]}>{comparison.slice(0,4).map(m=><Col xs={12} lg={6} key={m.key}><div className="eval-metric"><span>{m.name}</span><strong>{m.candidate.toFixed(1)}%</strong><small className={m.delta>=0?"is-positive":"is-negative"}>{m.delta>=0?"+":""}{(m.delta*100).toFixed(1)} pp 较基线</small></div></Col>)}</Row>
        </>}
      </Card></Col>
    </Row>
    <Row gutter={[12,12]}>
      <Col xs={24} xl={15}><Card title="指标对比证据"><div className="chart-box"><ResponsiveContainer width="100%" height={270}><BarChart data={comparison}><CartesianGrid strokeDasharray="3 3" vertical={false}/><XAxis dataKey="name"/><YAxis domain={[0,100]}/><Tooltip/><Legend/><Bar dataKey="base" name="基线" fill="#94a3b8" radius={[4,4,0,0]}/><Bar dataKey="candidate" name="候选" fill="#1677ff" radius={[4,4,0,0]}/></BarChart></ResponsiveContainer></div></Card></Col>
      <Col xs={24} xl={9}><Card title="错误样本分布"><div className="error-distribution"><ErrorBar label="False Positive" value={errorStats.fp} total={errors.length} color="#fa8c16"/><ErrorBar label="False Negative" value={errorStats.fn} total={errors.length} color="#f5222d"/><ErrorBar label="Boundary" value={errorStats.boundary} total={errors.length} color="#1677ff"/></div><Table size="small" rowKey="case_id" pagination={false} dataSource={errors.slice(0,5)} columns={[{title:"类型",dataIndex:"error_type",render:(v)=><StatusTag value={v}/>},{title:"样本",dataIndex:"sample_id",render:(v)=>compactId(v??"-",12)},{title:"置信度",dataIndex:"predicted_confidence",render:(v)=>v==null?"-":asPercent(v)}]}/></Card></Col>
    </Row>
    <Card title="ModelVersion 资产清单"><Table rowKey="version_id" dataSource={versions} scroll={{x:850}} pagination={{pageSize:8}} columns={[{title:"版本",dataIndex:"version_id",width:230,render:(v:string)=><span className="mono-text">{compactId(v,28)}</span>},{title:"模型",dataIndex:"model_name"},{title:"任务",dataIndex:"task"},{title:"阶段",dataIndex:"stage",render:(v)=><StatusTag value={v}/>},{title:"训练数据集",render:(_,v:ModelVersion)=>v.training_config.dataset_version},{title:"评估",render:(_,v:ModelVersion)=>metrics.some(m=>m.version_id===v.version_id)?<Tag color="green">有证据</Tag>:<Tag>未评估</Tag>},{title:"创建时间",dataIndex:"created_at",render:formatTime}]}/></Card>
  </div>;
}

function EvalKpi({title,value,note}:{title:string;value:number;note:string}){return <Col xs={12} lg={6}><Card size="small" className="agent-kpi-card"><Statistic title={title} value={value}/><div className="agent-kpi-note">{note}</div></Card></Col>}
function ErrorBar({label,value,total,color}:{label:string;value:number;total:number;color:string}){return <div><div><span>{label}</span><strong>{value}</strong></div><Progress percent={total?Math.round(value/total*100):0} showInfo={false} strokeColor={color}/></div>}
function decisionLabel(v:ModelEvalReport["deployment_decision"]){return v==="allow"?"允许进入发布流程":v==="reject"?"拒绝发布":"需要人工复核"}
function decisionIcon(v:ModelEvalReport["deployment_decision"]){return v==="allow"?<CheckCircle2/>:v==="reject"?<XCircle/>:<AlertTriangle/>}
function metricName(k:string){return ({map50:"mAP50",map50_95:"mAP50-95",precision:"Precision",recall:"Recall",f1:"F1"} as Record<string,string>)[k]??k}
