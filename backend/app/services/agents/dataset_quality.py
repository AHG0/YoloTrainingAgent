"""Bounded, read-only YOLO dataset diagnostics used as Agent evidence."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from backend.app.models.dataset import DatasetVersion

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MAX_INSPECTED_IMAGES = 2_000


def _resolve(root: Path, value: str) -> Path:
    candidate = Path(value).expanduser()
    return candidate if candidate.is_absolute() else (root / candidate).resolve()


def _images_from_entry(root: Path, entry: Any) -> list[Path]:
    if isinstance(entry, list):
        rows: list[Path] = []
        for item in entry:
            rows.extend(_images_from_entry(root, item))
        return rows
    if not isinstance(entry, str) or not entry.strip():
        return []
    path = _resolve(root, entry)
    if path.is_dir():
        return [item for item in path.rglob("*") if item.suffix.lower() in IMAGE_SUFFIXES]
    if path.is_file() and path.suffix.lower() == ".txt":
        images: list[Path] = []
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                images.append(_resolve(root, line.strip()))
        return images
    if any(token in entry for token in ("*", "?", "[")):
        return [item for item in root.glob(entry) if item.suffix.lower() in IMAGE_SUFFIXES]
    return [path] if path.suffix.lower() in IMAGE_SUFFIXES else []


def _label_path(image: Path) -> Path:
    parts = list(image.parts)
    for index in range(len(parts) - 2, -1, -1):
        if parts[index].lower() == "images":
            parts[index] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image.parent.parent / "labels" / f"{image.stem}.txt"


def inspect_dataset_quality(dataset: DatasetVersion) -> dict[str, Any]:
    profile: dict[str, Any] = {
        "dataset_id": dataset.dataset_id,
        "status": "metadata_only",
        "sample_count": dataset.sample_count,
        "class_count": len(dataset.classes),
        "classes": dataset.classes,
        "train_count": len(dataset.split.train_sample_ids),
        "val_count": len(dataset.split.val_sample_ids),
        "inspected_images": 0,
        "annotation_count": 0,
        "missing_label_files": 0,
        "empty_label_files": 0,
        "invalid_annotation_rows": 0,
        "duplicate_annotation_rows": 0,
        "small_object_ratio": None,
        "class_distribution": {},
        "unobserved_classes": [],
        "class_imbalance_ratio": None,
        "quality_score": 100,
        "blocking_issues": [],
        "warnings": [],
        "recommended_actions": [],
    }
    yaml_path = Path(dataset.data_yaml_path).expanduser() if dataset.data_yaml_path else None
    if yaml_path is None or not yaml_path.is_file():
        profile["warnings"].append("data.yaml is unavailable; only registry metadata was inspected")
        profile["quality_score"] = 75
        return profile

    try:
        config = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        profile["blocking_issues"].append(f"data.yaml cannot be parsed: {exc}")
        profile["quality_score"] = 0
        profile["status"] = "failed"
        return profile

    configured_root = config.get("path")
    root = _resolve(yaml_path.parent, str(configured_root)) if configured_root else yaml_path.parent
    train_images = _images_from_entry(root, config.get("train"))
    val_images = _images_from_entry(root, config.get("val"))
    if not dataset.split.train_sample_ids and not dataset.split.val_sample_ids:
        # 外部 YOLO 数据集没有内部样本 ID；直接按 data.yaml 的真实图像数报告 split 规模。
        profile["train_count"] = len(train_images)
        profile["val_count"] = len(val_images)
    images = sorted(
        set(train_images + val_images),
        key=lambda item: str(item).lower(),
    )[:MAX_INSPECTED_IMAGES]
    profile["status"] = "inspected"
    profile["inspected_images"] = len(images)
    if not images:
        profile["blocking_issues"].append("no image files could be enumerated from data.yaml")
        profile["recommended_actions"].append("repair data.yaml path and train/val image entries")
        profile["quality_score"] = 0
        profile["status"] = "blocked"
        return profile

    class_counts: Counter[int] = Counter()
    annotation_count = invalid_rows = duplicates = missing = empty = small_objects = 0
    for image in images:
        label_path = _label_path(image)
        if not label_path.is_file():
            missing += 1
            continue
        lines = [line.strip() for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]
        if not lines:
            empty += 1
            continue
        duplicates += len(lines) - len(set(lines))
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                invalid_rows += 1
                continue
            try:
                class_id = int(float(parts[0]))
                x, y, width, height = map(float, parts[1:])
            except ValueError:
                invalid_rows += 1
                continue
            if (
                class_id < 0
                or (dataset.classes and class_id >= len(dataset.classes))
                or not all(0 <= value <= 1 for value in (x, y, width, height))
                or width <= 0
                or height <= 0
            ):
                invalid_rows += 1
                continue
            class_counts[class_id] += 1
            annotation_count += 1
            if width * height < 0.01:
                small_objects += 1

    nonzero_counts = [count for count in class_counts.values() if count > 0]
    imbalance = max(nonzero_counts) / min(nonzero_counts) if len(nonzero_counts) >= 2 else 1.0
    unobserved_classes = [
        class_name
        for class_id, class_name in enumerate(dataset.classes)
        if class_counts[class_id] == 0
    ]
    profile.update({
        "annotation_count": annotation_count,
        "missing_label_files": missing,
        "empty_label_files": empty,
        "invalid_annotation_rows": invalid_rows,
        "duplicate_annotation_rows": duplicates,
        "small_object_ratio": round(small_objects / annotation_count, 4) if annotation_count else None,
        "class_distribution": {
            class_name: class_counts[class_id]
            for class_id, class_name in enumerate(dataset.classes)
        },
        "unobserved_classes": unobserved_classes,
        "class_imbalance_ratio": round(imbalance, 3),
    })

    penalties = 0
    if annotation_count == 0:
        profile["blocking_issues"].append("no valid detection annotations were found")
        penalties += 70
    if invalid_rows:
        profile["blocking_issues"].append(f"{invalid_rows} invalid annotation rows require repair")
        penalties += min(30, invalid_rows)
    missing_ratio = missing / len(images)
    if missing_ratio > 0.2:
        profile["warnings"].append(f"{missing_ratio:.1%} of inspected images have no label file")
        profile["recommended_actions"].append("confirm whether missing labels are intentional negative samples")
        penalties += 10
    if imbalance >= 5:
        profile["warnings"].append(f"class imbalance ratio is {imbalance:.1f}:1")
        profile["recommended_actions"].append("consider class-aware sampling or adding minority-class examples")
        penalties += 10
    if unobserved_classes:
        profile["warnings"].append(
            f"declared classes without annotations in the inspected sample: {', '.join(unobserved_classes)}"
        )
        profile["recommended_actions"].append(
            "verify class names and add examples for classes absent from the inspected sample"
        )
        penalties += min(15, 5 * len(unobserved_classes))
    if annotation_count and small_objects / annotation_count >= 0.5:
        profile["warnings"].append("more than half of annotations are small objects")
        profile["recommended_actions"].append("prefer a larger image size and verify small-box labels")
        penalties += 5
    if duplicates:
        profile["warnings"].append(f"{duplicates} duplicate annotation rows were found")
        profile["recommended_actions"].append("deduplicate repeated boxes before the next dataset version")
        penalties += min(10, duplicates)
    profile["quality_score"] = max(0, 100 - penalties)
    if profile["blocking_issues"]:
        profile["status"] = "blocked"
    return profile


def inspect_training_candidates(
    datasets: list[DatasetVersion],
    *,
    limit: int = 10,
) -> dict[str, Any]:
    profiles = [inspect_dataset_quality(item) for item in datasets[:limit]]
    return {
        "profiles": profiles,
        "inspected": len(profiles),
        "truncated": len(datasets) > limit,
        "blocking_dataset_ids": [
            item["dataset_id"] for item in profiles if item.get("blocking_issues")
        ],
    }
