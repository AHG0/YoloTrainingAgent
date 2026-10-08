from __future__ import annotations

import gc
import logging
import re
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-not-found]
from pydantic import BaseModel, Field

from backend.app.core.config import PROJECT_ROOT
from backend.app.models.dataset import DatasetSplit, DatasetVersion
from backend.app.models.model_eval import ModelVersion, TrainingConfig
from backend.app.services.exporters import export_dataset_to_yolo
from backend.app.stores import autolabel_sample_store

_LOGGER = logging.getLogger("gdsagent.model_eval")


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
        path = Path(match.group(1))
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()
    match = re.search(r"artifact_uri=([^\s]+)", notes)
    if match:
        path = Path(match.group(1))
        path = path if path.is_absolute() else (PROJECT_ROOT / path).resolve()
        return path / "best.pt"
    path = Path(model.description)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def resolve_data_yaml(dataset: DatasetVersion) -> Path:
    configured = Path(dataset.data_yaml_path) if dataset.data_yaml_path else None
    if configured is not None and not configured.is_absolute():
        configured = (PROJECT_ROOT / configured).resolve()
    if configured is not None and configured.exists():
        source = configured
        if dataset.purpose == "holdout":
            data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
            split_dirs = [
                _resolve_yaml_split_path(source, data, raw)
                for key in ("train", "val", "test")
                for raw in ([data.get(key)] if not isinstance(data.get(key), list) else data.get(key))
                if raw
            ]
            unique_dirs = list(dict.fromkeys(str(path.resolve()) for path in split_dirs if path.exists()))
            if unique_dirs:
                generated_dir = PROJECT_ROOT / "data" / "agent_shared" / "holdout_exports" / dataset.dataset_id
                generated_dir.mkdir(parents=True, exist_ok=True)
                generated = dict(data)
                generated["train"] = unique_dirs[0]
                generated["val"] = unique_dirs
                target = generated_dir / "data.yaml"
                target.write_text(
                    yaml.safe_dump(generated, allow_unicode=True, sort_keys=False),
                    encoding="utf-8",
                )
                return target
        return source
    candidate = PROJECT_ROOT / "data" / "agent_shared" / "dataset_exports" / dataset.dataset_id / "data.yaml"
    if candidate.exists():
        return candidate
    frozen_ids = list(dict.fromkeys(dataset.split.holdout_sample_ids or dataset.split.val_sample_ids))
    if frozen_ids:
        evaluation_view = dataset.model_copy(deep=True)
        evaluation_view.split = DatasetSplit(val_sample_ids=frozen_ids)
        sample_map = {sample.sample_id: sample for sample in autolabel_sample_store.list()}
        samples = [sample_map[sample_id] for sample_id in frozen_ids if sample_id in sample_map]
        result = export_dataset_to_yolo(
            evaluation_view,
            samples,
            PROJECT_ROOT / "data" / "agent_shared" / "holdout_exports",
        )
        if result.val_count <= 0:
            raise FileNotFoundError(
                f"locked holdout has no exportable validation samples: {dataset.dataset_id}"
            )
        generated = Path(result.export_root) / "data.yaml"
        if generated.exists():
            return generated
    raise FileNotFoundError(f"data.yaml not found for holdout dataset: {dataset.dataset_id}")


def _resolve_yaml_split_path(source_yaml: Path, data: dict[str, Any], raw: Any) -> Path:
    candidate = Path(str(raw))
    if candidate.is_absolute():
        return candidate
    root_raw = data.get("path")
    root = Path(str(root_raw)) if root_raw else source_yaml.parent
    if not root.is_absolute():
        root = source_yaml.parent / root
    return root / candidate


def evaluate_weights_on_holdout(
    *,
    weights_path: str | Path,
    model_name: str,
    task: str,
    training_dataset_id: str,
    holdout: DatasetVersion,
    runner: YoloEvaluationRunner | None = None,
) -> YoloEvalResult:
    """Evaluate an unregistered training artifact on an immutable holdout."""
    path = Path(weights_path)
    if not path.exists():
        raise FileNotFoundError(f"model weights not found: {path}")
    transient = ModelVersion(
        version_id=f"holdout_candidate_{path.stem}",
        model_name=model_name,
        task=task,
        training_config=TrainingConfig(
            dataset_version=training_dataset_id,
            notes=f"weights_path={path}",
        ),
        description=str(path),
    )
    return (runner or YoloEvaluationRunner()).evaluate(transient, holdout)


def _release_cuda_cache() -> None:
    """Release allocator cache between training, validation and prediction.

    The Celery trainer uses a long-lived worker process. PyTorch otherwise
    keeps the previous training/validation cache reserved, which made a small
    holdout prediction intermittently fail with CUDA OOM even after training
    had already completed successfully.
    """
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except (ImportError, RuntimeError):
        # Evaluation will report the real runtime error later. Cache cleanup is
        # deliberately best-effort and must not mask a usable CPU runtime.
        return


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
        val_values = data.get("val") or "images/val"
        if not isinstance(val_values, list):
            val_values = [val_values]
        val_dirs = [_resolve_yaml_split_path(data_yaml, data, value) for value in val_values]
        names_raw = data.get("names") or dict(enumerate(holdout.classes))
        if isinstance(names_raw, dict):
            names = {int(k): str(v) for k, v in names_raw.items()}
        else:
            names = {i: str(v) for i, v in enumerate(names_raw)}

        _release_cuda_cache()
        model_obj = YOLO(str(weights_path))
        # Holdout evaluation runs inside a Celery worker. On Windows, nested
        # DataLoader processes can fail to import the worker entry point and
        # crash the evaluation, so keep this small acceptance workload in-process.
        # Ultralytics defaults to a much larger validation batch. That default
        # can allocate more than an 8 GiB GPU when the candidate is YOLO11s/m.
        # A release holdout is an acceptance check, so deterministic completion
        # is more valuable than maximum validation throughput.
        metrics_obj = model_obj.val(
            data=str(data_yaml),
            split="val",
            verbose=False,
            workers=0,
            batch=1,
        )
        _release_cuda_cache()
        prediction_confidence = 0.25
        predictions = self._predict_boxes(model_obj, val_dirs, names, prediction_confidence)
        ground_truths = self._load_ground_truths(val_dirs, names, Image)
        return YoloEvalResult(
            map50=_metric(metrics_obj, ("box", "map50")),
            map50_95=_metric(metrics_obj, ("box", "map")),
            precision=_metric(metrics_obj, ("box", "mp")),
            recall=_metric(metrics_obj, ("box", "mr")),
            per_class=_per_class(metrics_obj, names),
            predictions=predictions,
            ground_truths=ground_truths,
            raw={
                "data_yaml": str(data_yaml),
                "weights_path": str(weights_path),
                "prediction_confidence": prediction_confidence,
                "evaluated_image_count": len(_image_files(val_dirs)),
                "ground_truth_box_count": len(ground_truths),
            },
        )

    def _predict_boxes(
        self,
        model_obj: Any,
        val_dirs: list[Path],
        names: dict[int, str],
        confidence_threshold: float,
    ) -> list[DetectionBox]:
        images = _image_files(val_dirs)
        if not images:
            return []
        boxes: list[DetectionBox] = []
        # A path list is treated as one inference batch by Ultralytics even
        # with stream=True. Feeding a large validation split in one call can
        # therefore allocate tens of GiB before the generator yields. Bound
        # each call independently so error mining fits on an 8 GiB GPU.
        prediction_batch_size = 1
        for start in range(0, len(images), prediction_batch_size):
            image_batch = images[start:start + prediction_batch_size]
            results = model_obj.predict(
                source=[str(path) for path in image_batch],
                conf=confidence_threshold,
                verbose=False,
                save=False,
                stream=True,
            )
            for result_index, result in enumerate(results):
                # Ultralytics may label a list-of-paths batch as image0/image1
                # even though ordering still matches the supplied source list.
                image_path = (
                    image_batch[result_index]
                    if result_index < len(image_batch)
                    else Path(getattr(result, "path", ""))
                )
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

    def _load_ground_truths(self, val_dirs: list[Path], names: dict[int, str], image_module: Any) -> list[DetectionBox]:
        boxes: list[DetectionBox] = []
        for image_path in _image_files(val_dirs):
            parts = list(image_path.parent.parts)
            image_positions = [index for index, part in enumerate(parts) if part.lower() == "images"]
            if image_positions:
                parts[image_positions[-1]] = "labels"
                labels_dir = Path(*parts)
            else:
                labels_dir = image_path.parent.parent / "labels"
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


def _image_files(directories: Path | list[Path]) -> list[Path]:
    items = [directories] if isinstance(directories, Path) else directories
    return sorted({
        path
        for directory in items
        if directory.exists()
        for path in directory.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    })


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
            except (TypeError, KeyError, IndexError, ValueError):
                pass
        if values:
            result[class_name] = values
    return result
