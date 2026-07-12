from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-not-found]
from pydantic import BaseModel, Field

from backend.app.models.dataset import DatasetVersion
from backend.app.models.model_eval import ModelVersion


class DetectionBox(BaseModel):
    sample_id: str
    class_name: str
    bbox: list[float]
    confidence: float | None = None
    image_path: str | None = None


class YoloEvalResult(BaseModel):
    map50: float | None = None
    map50_95: float | None = None
    precision: float | None = None
    recall: float | None = None
    per_class: dict[str, dict[str, float]] = Field(default_factory=dict)
    predictions: list[DetectionBox] = Field(default_factory=list)
    ground_truths: list[DetectionBox] = Field(default_factory=list)
    raw: dict[str, Any] = Field(default_factory=dict)


def resolve_weights_path(model: ModelVersion) -> Path:
    notes = model.training_config.notes or ""
    match = re.search(r"weights_path=([^\s]+)", notes)
    if match:
        return Path(match.group(1))
    match = re.search(r"artifact_uri=([^\s]+)", notes)
    if match:
        return Path(match.group(1)) / "best.pt"
    return Path(model.description)


def resolve_data_yaml(dataset: DatasetVersion) -> Path:
    if dataset.data_yaml_path and Path(dataset.data_yaml_path).exists():
        return Path(dataset.data_yaml_path)
    candidate = Path("data/agent_shared/dataset_exports") / dataset.dataset_id / "data.yaml"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"data.yaml not found for holdout dataset: {dataset.dataset_id}")


class YoloEvaluationRunner:
    """Run Ultralytics validation and collect detections for error mining."""

    def evaluate(self, model: ModelVersion, holdout: DatasetVersion) -> YoloEvalResult:
        from PIL import Image
        from ultralytics import YOLO  # type: ignore

        data_yaml = resolve_data_yaml(holdout)
        weights_path = resolve_weights_path(model)
        if not weights_path.exists():
            raise FileNotFoundError(f"model weights not found: {weights_path}")

        data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
        root = Path(data.get("path") or data_yaml.parent)
        val_rel = data.get("val") or "images/val"
        val_dir = Path(val_rel)
        if not val_dir.is_absolute():
            val_dir = root / val_dir
        names_raw = data.get("names") or {i: name for i, name in enumerate(holdout.classes)}
        if isinstance(names_raw, dict):
            names = {int(k): str(v) for k, v in names_raw.items()}
        else:
            names = {i: str(v) for i, v in enumerate(names_raw)}

        model_obj = YOLO(str(weights_path))
        metrics_obj = model_obj.val(data=str(data_yaml), split="val", verbose=False)
        predictions = self._predict_boxes(model_obj, val_dir, names)
        ground_truths = self._load_ground_truths(val_dir, names, Image)
        return YoloEvalResult(
            map50=_metric(metrics_obj, ("box", "map50")),
            map50_95=_metric(metrics_obj, ("box", "map")),
            precision=_metric(metrics_obj, ("box", "mp")),
            recall=_metric(metrics_obj, ("box", "mr")),
            per_class=_per_class(metrics_obj, names),
            predictions=predictions,
            ground_truths=ground_truths,
            raw={"data_yaml": str(data_yaml), "weights_path": str(weights_path)},
        )

    def _predict_boxes(self, model_obj: Any, val_dir: Path, names: dict[int, str]) -> list[DetectionBox]:
        images = _image_files(val_dir)
        if not images:
            return []
        results = model_obj.predict(source=[str(p) for p in images], conf=0.001, verbose=False, save=False)
        boxes: list[DetectionBox] = []
        for result in results:
            image_path = Path(getattr(result, "path", ""))
            sample_id = image_path.stem
            xyxy = getattr(getattr(result, "boxes", None), "xyxy", [])
            cls = getattr(getattr(result, "boxes", None), "cls", [])
            conf = getattr(getattr(result, "boxes", None), "conf", [])
            for idx, coords in enumerate(xyxy):
                class_id = int(cls[idx].item() if hasattr(cls[idx], "item") else cls[idx])
                score = float(conf[idx].item() if hasattr(conf[idx], "item") else conf[idx])
                values = [float(v.item() if hasattr(v, "item") else v) for v in coords]
                boxes.append(
                    DetectionBox(
                        sample_id=sample_id,
                        class_name=names.get(class_id, str(class_id)),
                        confidence=score,
                        bbox=values,
                        image_path=str(image_path),
                    )
                )
        return boxes

    def _load_ground_truths(self, val_dir: Path, names: dict[int, str], image_module: Any) -> list[DetectionBox]:
        labels_dir = Path(str(val_dir).replace(f"{Path.sep}images{Path.sep}", f"{Path.sep}labels{Path.sep}"))
        boxes: list[DetectionBox] = []
        for image_path in _image_files(val_dir):
            label_path = labels_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                continue
            with image_module.open(image_path) as img:
                width, height = img.size
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(float(parts[0]))
                cx, cy, bw, bh = [float(v) for v in parts[1:]]
                x1 = (cx - bw / 2) * width
                y1 = (cy - bh / 2) * height
                x2 = (cx + bw / 2) * width
                y2 = (cy + bh / 2) * height
                boxes.append(
                    DetectionBox(
                        sample_id=image_path.stem,
                        class_name=names.get(cls_id, str(cls_id)),
                        bbox=[x1, y1, x2, y2],
                        image_path=str(image_path),
                    )
                )
        return boxes


def _image_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        p
        for p in directory.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )


def _metric(metrics_obj: Any, attr_path: tuple[str, str]) -> float | None:
    value: Any = metrics_obj
    for attr in attr_path:
        value = getattr(value, attr, None)
        if value is None:
            return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _per_class(metrics_obj: Any, names: dict[int, str]) -> dict[str, dict[str, float]]:
    box = getattr(metrics_obj, "box", None)
    if box is None:
        return {}
    precision = getattr(box, "p", None)
    recall = getattr(box, "r", None)
    result: dict[str, dict[str, float]] = {}
    for class_id, class_name in names.items():
        values: dict[str, float] = {}
        for key, source in (("precision", precision), ("recall", recall)):
            try:
                values[key] = float(source[class_id])
            except Exception:
                pass
        if values:
            result[class_name] = values
    return result
