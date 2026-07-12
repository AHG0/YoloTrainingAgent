from pydantic import BaseModel, Field
from typing import Any, Literal

class Detection(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1)
    bbox: list[int] = Field(min_length=4, max_length=4)


class Alarm(BaseModel):
    id: str
    alarm_type: str
    camera_area: str
    timestamp: str
    image_url: str
    detections: list[Detection]


class AgentAnalysisRequest(BaseModel):
    alarm_id: str
    question: str = "请分析该告警是否可能为误报，并给出处置建议。"


class Evidence(BaseModel):
    title: str
    source: str
    snippet: str

class SimilarCaseEvidence(BaseModel):
    case_id: str
    alarm_type: str
    camera_area: str
    final_result: str
    root_cause: str
    resolution: str
    score: float
    match_reason: str
    created_at: str


class NodeAudit(BaseModel):
    """单个 LangGraph 节点的可观测指标。

    对齐 auto-label-project metadata 里 workflow + geometry_detail.generation_params 的精度，
    用于审计落盘 + 前端调试面板 + 离线评估。
    """

    node: str
    elapsed_ms: int = 0
    attempts: int = 1
    model_name: str | None = None
    model_role: str | None = None
    json_parse_failed: bool = False
    critic_pass: bool | None = None
    notes: list[str] = Field(default_factory=list)


class AgentAudit(BaseModel):
    analysis_id: str
    agent_id: str
    agent_version: str
    total_elapsed_ms: int = 0
    repair_rounds: int = 0
    final_status: Literal["ok", "degraded", "failed"] = "ok"
    node_audits: list[NodeAudit] = Field(default_factory=list)


class VisualInspection(BaseModel):
    """本地多模态模型对告警图片给出的"第二意见"。

    设计参考 auto-label-project/autolabel/adapters/crop_reviewer.py 的 quality_check：
    把模型不擅长的"图像是否真有告警目标 / 图像质量是否够"提到结构化字段，
    便于主 LLM 在 generate_analysis 阶段引用，也便于前端展示。
    """

    enabled: bool = True
    model_name: str = ""
    observation: str = Field(default="", description="一句话场景描述")
    risk_signals: list[str] = Field(default_factory=list, description="支持告警成立的视觉线索")
    contradicting_signals: list[str] = Field(default_factory=list, description="反对告警成立的视觉线索")
    image_quality_issues: list[str] = Field(default_factory=list, description="模糊/曝光/遮挡等图像质量问题")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    elapsed_ms: int = 0
    error: str | None = None


class AgentAnalysisResponse(BaseModel):
    alarm_id: str
    risk_level: str
    summary: str
    rule_hits: list[str]
    evidence: list[Evidence]
    similar_cases: list[SimilarCaseEvidence] = Field(default_factory=list)
    next_actions: list[str]
    false_positive_possibility: str = ""
    missing_information: list[str] = Field(default_factory=list)
    critic_feedback: str | None = None
    visual_inspection: VisualInspection | None = None
    audit: AgentAudit | None = None

class StructuredAnalysis(BaseModel):
    risk_level: Literal["low", "medium", "high", "unknown"] = Field(
        description="告警风险等级"
    )
    summary: str = Field(description="一句话总结告警分析结论")
    false_positive_possibility: str = Field(description="误报可能性分析")
    next_actions: list[str] = Field(description="建议处置步骤")
    missing_information: list[str] = Field(description="仍需人工确认的信息")


class CriticReport(BaseModel):
    """LLM-as-judge 自审输出，对齐 auto-label-project 的 crop_reviewer quality_check。"""

    pass_check: bool = Field(description="是否通过自审")
    evidence_aligned: bool = Field(description="结论是否落到知识库依据")
    rule_aligned: bool = Field(description="结论是否照顾到规则命中")
    issues: list[str] = Field(default_factory=list, description="发现的问题点")
    suggested_fix: str = Field(default="", description="若不通过，给出整改方向")
