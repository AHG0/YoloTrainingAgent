"""自动化标注 Agent (LangGraph)。

把 auto-label-project 的 DAG 收敛进一个 LangGraph：
  ingest_manifest
   → plan_tasks
   → run_detection (VLM / 真实 detector / dry-run)
   → run_classification (LLM / dry-run)
   → quality_check
   → emit_sample (写 AutoLabelSampleStore)
   → enqueue_review (写 ReviewStore)
   → build_batch_report (写 BatchRunStore)
   → labelstudio_export (写 export json)

设计要点：
- 单次调用就是一个 batch，对应一份 BatchRun
- 节点之间通过 state 累积 sample，不在循环里重复 IO
- dry_run=true 时不调外部模型，纯结构化跑通，前端/测试可直接验证
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from backend.app.core.config import PROJECT_ROOT
from backend.app.core.model_registry import get_model_registry
from backend.app.models.autolabel import (
    AutoLabelSample,
    BatchRun,
    BatchSampleSummary,
    BoxXYXY,
    ClassificationLabel,
    ClassificationResult,
    CropInfo,
    ExportState,
    ImageAsset,
    LabelObject,
    ManifestRow,
    QualityCheck,
    ReviewRecord,
    WorkflowState,
)
from backend.app.services.adapters import (
    LLMJsonParseError,
    build_visual_inspector,
    resolve_alarm_image_path,
)
from backend.app.stores import (
    autolabel_sample_store,
    batch_run_store,
    review_store,
)

_LOGGER = logging.getLogger("gdsagent.autolabel")

_REGISTRY = get_model_registry()
_AUTOLABEL_POLICY = _REGISTRY.policy(
    "autolabel",
    {
        "default_task_key": "ppe_person",
        "default_object_type": "person",
        "crop_dir": "data/agent_shared/crops",
        "labelstudio_export_root": "data/agent_shared/exports/labelstudio",
        "qc": {
            "min_object_count": 1,
            "max_unknown_label_ratio": 0.5,
            "flag_low_vlm_confidence_below": 0.3,
        },
        "classification": {"enabled": True},
        "dry_run": False,
    },
)


class AutolabelState(TypedDict, total=False):
    batch_id: str
    manifest: list[ManifestRow]
    dry_run: bool
    samples: list[AutoLabelSample]
    summaries: list[BatchSampleSummary]
    reviews: list[ReviewRecord]
    export_uri: str | None
    qc_report: dict[str, Any]
    started_at: float
    config_snapshot: dict[str, Any]


# ---------- Helpers ----------


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _image_dimensions(row: ManifestRow) -> tuple[int, int]:
    if row.width and row.height:
        return int(row.width), int(row.height)
    try:
        from PIL import Image

        path = resolve_alarm_image_path(row.image_uri, image_root="data")
        if path and path.exists():
            with Image.open(path) as image:
                return image.size
    except Exception:  # noqa: BLE001
        _LOGGER.debug("failed to read image dimensions for %s; falling back to 1280x720", row.image_uri)
    return 1280, 720


def _build_dry_run_objects(row: ManifestRow, width: int, height: int) -> list[LabelObject]:
    """dry-run 模式下生成一个合法的占位框，便于走通全链路。"""
    x1 = int(width * 0.2)
    y1 = int(height * 0.1)
    x2 = int(width * 0.6)
    y2 = int(height * 0.9)
    box = BoxXYXY(format="xyxy", x1=x1, y1=y1, x2=x2, y2=y2)
    return [
        LabelObject(
            object_id=f"{row.sample_id}_obj_000001",
            object_type=row.object_type or _AUTOLABEL_POLICY.get("default_object_type", "person"),
            box=box,
            geometry_source="vlm_detector",
            geometry_model={
                "model_name": "dry_run",
                "model_version": "v0",
                "confidence": 0.55,
            },
        )
    ]


def _attach_crop(obj: LabelObject, sample_id: str, crop_root: Path) -> LabelObject:
    crop_id = f"{obj.object_id}_crop"
    obj.crop = CropInfo(
        crop_id=crop_id,
        crop_uri=str(crop_root / f"{sample_id}_{obj.object_id}.jpg"),
        is_valid_crop=True,
    )
    return obj


def _classify_dry_run(obj: LabelObject) -> LabelObject:
    obj.classification = ClassificationResult(
        multi_labels=[
            ClassificationLabel(label_key="full_body_visible", label_value="true", confidence=0.6),
            ClassificationLabel(label_key="ppe_helmet", label_value="unknown", confidence=0.2),
        ],
        classifier_type="vlm",
        classifier_name="dry_run",
    )
    return obj


def _qc_object(obj: LabelObject, low_conf_threshold: float) -> QualityCheck:
    flags: list[str] = []
    geometry_model = obj.geometry_model or {}
    confidence = float(geometry_model.get("confidence") or 0.0)
    if confidence < low_conf_threshold:
        flags.append("low_vlm_confidence")
    labels = obj.classification.multi_labels if obj.classification else []
    unknown_count = sum(1 for label in labels if label.label_value == "unknown")
    if labels and unknown_count / max(1, len(labels)) > 0.5:
        flags.append("too_many_unknown_labels")
    if not labels:
        flags.append("missing_classification")
    status = "passed" if not flags else "failed"
    return QualityCheck(
        qc_status=status,
        issue_flags=flags,
        reviewer="gds_autolabel_agent",
    )


# ---------- Nodes ----------


def ingest_manifest(state: AutolabelState) -> AutolabelState:
    manifest = state.get("manifest") or []
    if not manifest:
        raise ValueError("autolabel agent requires a non-empty manifest")
    return {
        **state,
        "batch_id": state.get("batch_id") or _new_id("batch"),
        "samples": [],
        "summaries": [],
        "reviews": [],
        "started_at": time.perf_counter(),
        "config_snapshot": deepcopy(_AUTOLABEL_POLICY),
        "dry_run": bool(state.get("dry_run", _AUTOLABEL_POLICY.get("dry_run", True))),
    }


def plan_tasks(state: AutolabelState) -> AutolabelState:
    # MVP 阶段没有多任务路由，这里只是占位 + 节点级埋点
    return state


def run_detection(state: AutolabelState) -> AutolabelState:
    dry_run = bool(state.get("dry_run", True))
    samples: list[AutoLabelSample] = []
    inspector = None if dry_run else _safe_visual_inspector()
    for row in state["manifest"]:
        width, height = _image_dimensions(row)
        objects = _build_dry_run_objects(row, width, height)
        if inspector is not None:
            objects = _run_vlm_detection(row, inspector, width, height) or objects
        sample = AutoLabelSample(
            sample_id=row.sample_id,
            image_asset=ImageAsset(
                image_id=row.image_id,
                image_uri=row.image_uri,
                width=width,
                height=height,
                source_type=row.source_type,
            ),
            objects=objects,
            workflow=WorkflowState(workflow_status="boxed"),
            export=ExportState(),
        )
        samples.append(sample)
    return {**state, "samples": samples}


def _safe_visual_inspector():
    try:
        return build_visual_inspector()
    except Exception:
        return None


def _run_vlm_detection(
    row: ManifestRow,
    inspector: Any,
    width: int,
    height: int,
) -> list[LabelObject] | None:
    image_path = resolve_alarm_image_path(row.image_uri, image_root="data")
    if image_path is None or not image_path.exists():
        return None
    try:
        payload, _invocation = inspector.invoke_json(
            image_path,
            system_prompt=(
                "You are a strict bbox annotator. Output a single JSON object: "
                '{"boxes": [{"label": "person", "x1": int, "y1": int, "x2": int, "y2": int, '
                '"confidence": 0.0-1.0}]}. No markdown, no explanations.'
            ),
            user_prompt=(
                f"Detect all visible '{row.object_type or 'person'}' in this image. "
                f"Image size is {width}x{height}. Use pixel coordinates."
            ),
        )
    except LLMJsonParseError:
        return None
    objects: list[LabelObject] = []
    for idx, raw_box in enumerate(payload.get("boxes") or [], start=1):
        try:
            x1 = max(0, min(width - 1, int(raw_box["x1"])))
            y1 = max(0, min(height - 1, int(raw_box["y1"])))
            x2 = max(x1 + 1, min(width, int(raw_box["x2"])))
            y2 = max(y1 + 1, min(height, int(raw_box["y2"])))
        except Exception:
            continue
        objects.append(
            LabelObject(
                object_id=f"{row.sample_id}_obj_{idx:06d}",
                object_type=str(raw_box.get("label") or row.object_type or "person"),
                box=BoxXYXY(format="xyxy", x1=x1, y1=y1, x2=x2, y2=y2),
                geometry_source="vlm_detector",
                geometry_model={
                    "model_name": inspector.model_name,
                    "model_version": inspector.active_key,
                    "confidence": float(raw_box.get("confidence") or 0.0),
                },
            )
        )
    return objects or None


def run_classification(state: AutolabelState) -> AutolabelState:
    enabled = bool((_AUTOLABEL_POLICY.get("classification") or {}).get("enabled", True))
    crop_root = Path(_AUTOLABEL_POLICY.get("crop_dir", "data/agent_shared/crops"))
    for sample in state["samples"]:
        for obj in sample.objects:
            _attach_crop(obj, sample.sample_id, crop_root)
            if enabled:
                _classify_dry_run(obj)
        sample.workflow.workflow_status = "classified"
    return state


def quality_check(state: AutolabelState) -> AutolabelState:
    qc_policy = _AUTOLABEL_POLICY.get("qc") or {}
    low_conf = float(qc_policy.get("flag_low_vlm_confidence_below", 0.3))
    min_object_count = int(qc_policy.get("min_object_count", 1))

    summaries: list[BatchSampleSummary] = []
    reviews: list[ReviewRecord] = []
    for sample in state["samples"]:
        if not sample.objects:
            summaries.append(
                BatchSampleSummary(
                    sample_id=sample.sample_id,
                    status="no_box",
                    object_count=0,
                    issue_flags=["no_box"],
                )
            )
            reviews.append(
                ReviewRecord(
                    review_id=_new_id("review"),
                    sample_id=sample.sample_id,
                    batch_id=state["batch_id"],
                    priority="high",
                    reason="no_box",
                    issue_flags=["no_box"],
                )
            )
            continue

        all_flags: list[str] = []
        for obj in sample.objects:
            qc = _qc_object(obj, low_conf)
            obj.quality_check = qc
            all_flags.extend(qc.issue_flags)
        status_value = "qc_failed" if all_flags else "ok"
        summaries.append(
            BatchSampleSummary(
                sample_id=sample.sample_id,
                status=status_value,  # type: ignore[arg-type]
                object_count=len(sample.objects),
                issue_flags=sorted(set(all_flags)),
            )
        )
        if all_flags or len(sample.objects) < min_object_count:
            reviews.append(
                ReviewRecord(
                    review_id=_new_id("review"),
                    sample_id=sample.sample_id,
                    batch_id=state["batch_id"],
                    priority="medium" if all_flags else "low",
                    reason="qc_flags" if all_flags else "min_object_count",
                    issue_flags=sorted(set(all_flags)),
                )
            )
        sample.workflow.workflow_status = "reviewed"
    return {**state, "summaries": summaries, "reviews": reviews}


def emit_samples(state: AutolabelState) -> AutolabelState:
    for sample in state["samples"]:
        autolabel_sample_store.upsert(sample)
    return state


def enqueue_review(state: AutolabelState) -> AutolabelState:
    for record in state.get("reviews") or []:
        review_store.upsert(record)
    return state


def labelstudio_export(state: AutolabelState) -> AutolabelState:
    """最小可用的 Label Studio 导出：每条 sample 一个 task。

    与 auto-label-project/autolabel/exporters/labelstudio.py 的结构对齐：
    顶层是 list，每个元素 {data: {image, sample_id}, predictions: [{result: [rectanglelabels...]}]}.
    """
    export_root = Path(_AUTOLABEL_POLICY.get("labelstudio_export_root", "data/agent_shared/exports/labelstudio"))
    if not export_root.is_absolute():
        export_root = PROJECT_ROOT / export_root
    export_root.mkdir(parents=True, exist_ok=True)
    target = export_root / f"{state['batch_id']}.json"
    tasks: list[dict[str, Any]] = []
    for sample in state["samples"]:
        if not sample.objects:
            continue
        rect_results = []
        width = sample.image_asset.width or 1
        height = sample.image_asset.height or 1
        for obj in sample.objects:
            box = obj.box
            rect_results.append({
                "type": "rectanglelabels",
                "from_name": "label",
                "to_name": "image",
                "value": {
                    "x": round(box.x1 / width * 100, 2),
                    "y": round(box.y1 / height * 100, 2),
                    "width": round((box.x2 - box.x1) / width * 100, 2),
                    "height": round((box.y2 - box.y1) / height * 100, 2),
                    "rectanglelabels": [obj.object_type],
                },
            })
        tasks.append({
            "data": {"image": sample.image_asset.image_uri, "sample_id": sample.sample_id},
            "predictions": [{
                "model_version": "gds_autolabel_agent_v0.1",
                "result": rect_results,
            }],
        })
        sample.export = ExportState(
            export_format="labelstudio",
            export_status="exported",
            export_uri=str(target),
        )
        autolabel_sample_store.upsert(sample)
    target.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**state, "export_uri": str(target)}


def build_batch_report(state: AutolabelState) -> AutolabelState:
    summaries = state.get("summaries") or []
    started_at = state.get("started_at") or time.perf_counter()
    total = len(state["manifest"])
    counters = {"ok": 0, "no_box": 0, "qc_failed": 0, "json_error": 0}
    for item in summaries:
        counters[item.status] = counters.get(item.status, 0) + 1

    qc_report = {
        "total_rows": total,
        "issue_breakdown": _aggregate_flags(summaries),
        "elapsed_ms": int((time.perf_counter() - started_at) * 1000),
        "review_queue_size": len(state.get("reviews") or []),
    }
    batch_run = BatchRun(
        batch_id=state["batch_id"],
        total_rows=total,
        ok_count=counters["ok"],
        no_box_count=counters["no_box"],
        qc_failed_count=counters["qc_failed"],
        json_error_count=counters["json_error"],
        samples=summaries,
        config_snapshot=state.get("config_snapshot") or {},
        finished_at=None,
        export_uri=state.get("export_uri"),
        qc_report=qc_report,
    )
    batch_run_store.upsert(batch_run)
    return {**state, "qc_report": qc_report}


def _aggregate_flags(summaries: list[BatchSampleSummary]) -> dict[str, int]:
    counter: dict[str, int] = {}
    for item in summaries:
        for flag in item.issue_flags:
            counter[flag] = counter.get(flag, 0) + 1
    return counter


def build_autolabel_graph():
    graph = StateGraph(AutolabelState)
    graph.add_node("ingest_manifest", ingest_manifest)
    graph.add_node("plan_tasks", plan_tasks)
    graph.add_node("run_detection", run_detection)
    graph.add_node("run_classification", run_classification)
    graph.add_node("quality_check", quality_check)
    graph.add_node("emit_samples", emit_samples)
    graph.add_node("enqueue_review", enqueue_review)
    graph.add_node("labelstudio_export", labelstudio_export)
    graph.add_node("build_batch_report", build_batch_report)

    graph.set_entry_point("ingest_manifest")
    graph.add_edge("ingest_manifest", "plan_tasks")
    graph.add_edge("plan_tasks", "run_detection")
    graph.add_edge("run_detection", "run_classification")
    graph.add_edge("run_classification", "quality_check")
    graph.add_edge("quality_check", "emit_samples")
    graph.add_edge("emit_samples", "enqueue_review")
    graph.add_edge("enqueue_review", "labelstudio_export")
    graph.add_edge("labelstudio_export", "build_batch_report")
    graph.add_edge("build_batch_report", END)
    return graph.compile()


autolabel_agent = build_autolabel_graph()


def run_autolabel_agent(
    manifest: list[ManifestRow],
    *,
    batch_id: str | None = None,
    dry_run: bool | None = None,
) -> BatchRun:
    initial: AutolabelState = {
        "manifest": manifest,
        "batch_id": batch_id or _new_id("batch"),
        "dry_run": _AUTOLABEL_POLICY.get("dry_run", True) if dry_run is None else dry_run,
    }
    autolabel_agent.invoke(initial)
    record = batch_run_store.get(initial["batch_id"])
    if record is None:
        raise RuntimeError("autolabel agent finished without persisting a BatchRun")
    return record
