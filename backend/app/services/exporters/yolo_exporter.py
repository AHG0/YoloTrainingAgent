"""AutoLabelSample[] → Ultralytics YOLO 目录导出器 (Phase 0)。

布局：
    <export_root>/<dataset_id>/
        data.yaml
        images/{train,val}/<sample_id>.<ext>
        labels/{train,val}/<sample_id>.txt        # 一行：cls cx cy w h（归一化）

设计要点：
- 训练资格在 DatasetVersion snapshot 时冻结，exporter 只消费已冻结 split。
- 找不到原图时不阻塞：跳过样本并记录 warning，避免 0 字节坏图进入 YOLO。
- 空标签图片允许导出为空 txt，用于 negative sample。
- 类别必须在 DatasetVersion.classes 中声明，避免训练时类别漂移。
- 不依赖 cv2 / PIL：bbox 归一化使用 ImageAsset.width/height，要求 manifest 提供。
- 未来可扩展 COCO 导出器，复用 _resolve_image_path 等工具。
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import yaml  # type: ignore[import-not-found]

from backend.app.core.config import PROJECT_ROOT
from backend.app.models.autolabel import AutoLabelSample
from backend.app.models.dataset import DatasetVersion


@dataclass
class YoloExportResult:
    dataset_id: str
    export_root: str
    train_count: int
    val_count: int
    classes: list[str]
    missing_images: list[str] = field(default_factory=list)
    skipped_no_box: list[str] = field(default_factory=list)
    skipped_qc_failed: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _resolve_image_path(image_uri: str, project_root: Path) -> Path | None:
    """把 manifest 里的 image_uri 解析到本地文件。

    支持：
      - /uploads/foo.jpg → <project>/data/uploads/foo.jpg
      - data/raw/foo.jpg → <project>/data/raw/foo.jpg
      - 绝对路径
    """
    if not image_uri:
        return None
    if image_uri.startswith("/uploads/"):
        return project_root / "data" / "uploads" / image_uri[len("/uploads/") :]
    if image_uri.startswith("/data/"):
        return project_root / image_uri.lstrip("/")
    if image_uri.startswith("data/"):
        return project_root / image_uri
    candidate = Path(image_uri)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    return project_root / image_uri


def _box_to_yolo(
    x1: int, y1: int, x2: int, y2: int, width: int, height: int
) -> tuple[float, float, float, float]:
    x1 = max(0, min(width, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height, y1))
    y2 = max(0, min(height, y2))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    cx = (x1 + x2) / 2.0 / width
    cy = (y1 + y2) / 2.0 / height
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    return (
        max(0.0, min(1.0, cx)),
        max(0.0, min(1.0, cy)),
        max(0.0, min(1.0, w)),
        max(0.0, min(1.0, h)),
    )


def _is_sample_usable(sample: AutoLabelSample) -> tuple[bool, str]:
    """拒绝显式 QC failed；空标签样本允许作为 negative sample 导出。"""
    for obj in sample.objects:
        qc = obj.quality_check
        if qc is not None and qc.qc_status == "failed":
            return False, "qc_failed"
    return True, "ok"


def export_dataset_to_yolo(
    dataset_version: DatasetVersion,
    samples: Iterable[AutoLabelSample],
    export_root: Path,
    project_root: Path | None = None,
    copy_images: bool = True,
) -> YoloExportResult:
    """根据 dataset_version 的 split，把 samples 导出成 YOLO 目录。

    holdout 不导出（评估时单独走，避免训练污染）。
    """
    project_root = project_root or PROJECT_ROOT
    sample_map = {s.sample_id: s for s in samples}

    out_root = export_root / dataset_version.dataset_id
    (out_root / "images" / "train").mkdir(parents=True, exist_ok=True)
    (out_root / "images" / "val").mkdir(parents=True, exist_ok=True)
    (out_root / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (out_root / "labels" / "val").mkdir(parents=True, exist_ok=True)

    classes: list[str] = list(dataset_version.classes)
    class_index = {c: i for i, c in enumerate(classes)}

    def _ensure_class(name: str) -> int:
        if name not in class_index:
            raise ValueError(
                f"class '{name}' is not declared in DatasetVersion.classes={classes}"
            )
        return class_index[name]

    result = YoloExportResult(
        dataset_id=dataset_version.dataset_id,
        export_root=str(out_root),
        train_count=0,
        val_count=0,
        classes=classes,
    )

    splits = (
        ("train", dataset_version.split.train_sample_ids),
        ("val", dataset_version.split.val_sample_ids),
    )

    for split_name, sample_ids in splits:
        for sid in sample_ids:
            sample = sample_map.get(sid)
            if sample is None:
                result.skipped_no_box.append(sid)
                continue
            usable, reason = _is_sample_usable(sample)
            if not usable:
                if reason == "no_box":
                    result.skipped_no_box.append(sid)
                else:
                    result.skipped_qc_failed.append(sid)
                continue

            img_path = _resolve_image_path(sample.image_asset.image_uri, project_root)
            ext = (img_path.suffix if img_path else ".jpg") or ".jpg"
            target_img = out_root / "images" / split_name / f"{sid}{ext}"
            target_lbl = out_root / "labels" / split_name / f"{sid}.txt"

            if img_path and img_path.exists() and copy_images:
                shutil.copy2(img_path, target_img)
            else:
                result.missing_images.append(sample.image_asset.image_uri)
                result.warnings.append(
                    f"missing image for sample_id={sid}: {sample.image_asset.image_uri}"
                )
                continue

            label_lines: list[str] = []
            w = sample.image_asset.width
            h = sample.image_asset.height
            for obj in sample.objects:
                cls_idx = _ensure_class(obj.object_type)
                cx, cy, bw, bh = _box_to_yolo(
                    obj.box.x1, obj.box.y1, obj.box.x2, obj.box.y2, w, h
                )
                label_lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            target_lbl.write_text(
                ("\n".join(label_lines) + "\n") if label_lines else "",
                encoding="utf-8",
            )

            if split_name == "train":
                result.train_count += 1
            else:
                result.val_count += 1

    data_yaml = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(classes)},
        "nc": len(classes),
    }
    (out_root / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    result.classes = classes
    return result
