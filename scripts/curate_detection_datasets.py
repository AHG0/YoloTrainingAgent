"""Build flat, directly trainable YOLO datasets from D:/Projects/datasets.

Original sources are read-only. Generated datasets live under
D:/Projects/datasets/curated_detection/{漏水检测,人体检测}/<dataset>.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

import yaml


SOURCE = Path("D:/Projects/datasets").resolve()
OUTPUT = (SOURCE / "curated_detection").resolve()
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


@dataclass
class Sample:
    image: Path
    label: Path | None
    group: str
    preferred_split: str | None = None
    source: str = ""


def file_sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_split(group: str) -> str:
    value = int(hashlib.sha1(group.encode("utf-8", errors="ignore")).hexdigest()[:8], 16) % 100
    if value < 75:
        return "train"
    if value < 90:
        return "val"
    return "test"


def video_group(stem: str) -> str:
    value = unquote(stem).lower()
    value = re.sub(r"(?:_sec_|_frame|_)[0-9]{3,}(?:s)?$", "", value)
    value = re.sub(r"\.rf\.[0-9a-f]{16,}$", "", value)
    return value


def read_yolo(path: Path | None, remap: dict[int, int] | None = None) -> tuple[list[str], list[str]]:
    if path is None or not path.exists():
        return [], []
    output: list[str] = []
    warnings: list[str] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) < 5:
            warnings.append(f"{path}:{line_no}: fewer than 5 fields")
            continue
        try:
            class_id = int(float(parts[0]))
            coords = [float(value) for value in parts[1:5]]
        except ValueError:
            warnings.append(f"{path}:{line_no}: non-numeric YOLO row")
            continue
        if remap is not None:
            if class_id not in remap:
                continue
            class_id = remap[class_id]
        if any(not 0 <= value <= 1 for value in coords):
            warnings.append(f"{path}:{line_no}: coordinates outside [0,1]")
            continue
        output.append(" ".join([str(class_id), *[f"{value:.8f}" for value in coords], *parts[5:]]))
    return output, warnings


def reset_dataset(category: str, name: str) -> Path:
    target = (OUTPUT / category / name).resolve()
    if OUTPUT not in target.parents:
        raise RuntimeError(f"unsafe generated target: {target}")
    if target.exists():
        shutil.rmtree(target)
    for split in SPLITS:
        (target / "images" / split).mkdir(parents=True, exist_ok=True)
        (target / "labels" / split).mkdir(parents=True, exist_ok=True)
    return target


def emit_dataset(
    category: str,
    name: str,
    class_names: list[str],
    samples: list[Sample],
    *,
    remap: dict[int, int] | None = None,
    description: str,
    deduplicate: bool = True,
) -> dict:
    target = reset_dataset(category, name)
    rows: list[dict[str, str]] = []
    warnings: list[str] = []
    counts = {split: {"images": 0, "boxes": 0, "negative_images": 0} for split in SPLITS}
    class_counts = {index: 0 for index in range(len(class_names))}
    seen_hashes: set[str] = set()

    for index, sample in enumerate(samples):
        if not sample.image.exists() or sample.image.suffix.lower() not in IMAGE_EXTENSIONS:
            warnings.append(f"missing/unsupported image: {sample.image}")
            continue
        image_hash = file_sha1(sample.image) if deduplicate else hashlib.sha1(str(sample.image).encode()).hexdigest()
        if image_hash in seen_hashes:
            continue
        seen_hashes.add(image_hash)
        split = sample.preferred_split if sample.preferred_split in SPLITS else stable_split(sample.group)
        label_lines, label_warnings = read_yolo(sample.label, remap=remap)
        warnings.extend(label_warnings)
        suffix = sample.image.suffix.lower() if sample.image.suffix.lower() in IMAGE_EXTENSIONS else ".jpg"
        generated_stem = f"{index:06d}_{image_hash[:12]}"
        image_target = target / "images" / split / f"{generated_stem}{suffix}"
        label_target = target / "labels" / split / f"{generated_stem}.txt"
        shutil.copy2(sample.image, image_target)
        label_target.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
        counts[split]["images"] += 1
        counts[split]["boxes"] += len(label_lines)
        counts[split]["negative_images"] += int(not label_lines)
        for line in label_lines:
            class_counts[int(line.split()[0])] += 1
        rows.append({
            "generated_image": str(image_target.relative_to(target)).replace("\\", "/"),
            "generated_label": str(label_target.relative_to(target)).replace("\\", "/"),
            "split": split,
            "source_image": str(sample.image),
            "source_label": str(sample.label or ""),
            "source_group": sample.group,
            "source_dataset": sample.source,
            "sha1": image_hash,
            "box_count": str(len(label_lines)),
        })

    data_yaml = {
        "path": str(target).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: value for index, value in enumerate(class_names)},
    }
    (target / "data.yaml").write_text(yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
    with (target / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["generated_image"])
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "dataset": name,
        "category": category,
        "description": description,
        "classes": class_names,
        "counts": counts,
        "class_box_counts": {class_names[key]: value for key, value in class_counts.items()},
        "unique_images": len(rows),
        "warnings": warnings[:200],
        "warning_count": len(warnings),
    }
    (target / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def paired_samples(image_dir: Path, label_dir: Path, source: str, preferred_split: str | None = None) -> list[Sample]:
    output: list[Sample] = []
    if not image_dir.exists():
        return output
    for image in image_dir.iterdir():
        if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS:
            output.append(Sample(
                image=image,
                label=label_dir / f"{image.stem}.txt",
                group=video_group(image.stem),
                preferred_split=preferred_split,
                source=source,
            ))
    return output


def build_public_leak() -> dict:
    root = SOURCE / "water leakage.v4i.yolo26"
    samples: list[Sample] = []
    for source_split, target_split in (("train", "train"), ("valid", "val"), ("test", "test")):
        samples.extend(paired_samples(root / source_split / "images", root / source_split / "labels", root.name, target_split))
    return emit_dataset("漏水检测", "公共积水检测", ["water_leak"], samples, description="Roboflow Standing Water 单类检测集；保留原始划分。")


def build_newleak() -> dict:
    root = SOURCE / "leak_packages" / "newLeak"
    samples: list[Sample] = []
    samples.extend(paired_samples(root / "train" / "train_frames", root / "train" / "labels", "newLeak/train"))
    samples.extend(paired_samples(root / "tune" / "tune_frames", root / "tune" / "labels", "newLeak/tune"))
    yolo = root / "images" / "YOLODataset"
    samples.extend(paired_samples(yolo / "images" / "train", yolo / "labels" / "train", "newLeak/YOLODataset"))
    samples.extend(paired_samples(yolo / "images" / "val", yolo / "labels" / "val", "newLeak/YOLODataset"))
    return emit_dataset("漏水检测", "机房漏水域适配", ["water_leak"], samples, description="合并 newLeak 三处 YOLO 来源，按图像 SHA1 去重并按视频组重新划分。")


def read_split_lists(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for filename, split in (("train.txt", "train"), ("val.txt", "val"), ("test.txt", "test")):
        path = root / "lists" / filename
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            result[unquote(Path(line.strip()).name).lower()] = split
    return result


def build_leak_baseline() -> dict:
    baseline = SOURCE / "leak_packages" / "PJ_Baseline_03"
    split_map = read_split_lists(baseline)
    samples: list[Sample] = []
    for sample in paired_samples(baseline / "images", baseline / "labels", "PJ_Baseline_03"):
        sample.preferred_split = split_map.get(sample.image.name.lower())
        samples.append(sample)
    e2e = SOURCE / "leak_packages" / "PJ_TEST_E2E_20260317"
    samples.extend(paired_samples(e2e / "images", e2e / "labels", "PJ_TEST_E2E_20260317", "test"))
    return emit_dataset("漏水检测", "机房漏水基线回归", ["water_leak"], samples, description="PJ_Baseline 选用唯一 labels 版本；E2E 集锁定为 test，空标签保留为负样本。")


def build_phone() -> dict:
    root = SOURCE / "project-20"
    samples = paired_samples(root / "images", root / "labels", "project-20")
    return emit_dataset("人体检测", "手机使用状态检测", ["not_using_phone", "using_phone"], samples, description="project-20 两类人员手机使用状态框，按来源组划分。")


def build_behaviors() -> dict:
    root = SOURCE / "project-4"
    samples = paired_samples(root / "images", root / "labels", "project-4")
    return emit_dataset(
        "人体检测", "跌倒睡岗检测", ["fall", "sleep"], samples,
        remap={1: 0, 3: 1},
        description="project-4 仅保留可靠规模的 fall/sleep 框；climb/other 框转为负样本背景。",
    )


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reports = [build_public_leak(), build_newleak(), build_leak_baseline(), build_phone(), build_behaviors()]
    excluded = {
        "smart_eye_sh16_20260604": "预测框仅少量人工复核，保留为主动学习池，不混入真值集",
        "smart_eye_sh16_20260605": "预测框未人工复核，保留为主动学习池，不混入真值集",
        "人体算法实验数据_frames": "只有任务目录和图像，没有检测框，保留为待标注池",
        "leak_packages/hard_case": "只有少量图片且无检测框，保留为困难样本待标注池",
    }
    summary = {"output_root": str(OUTPUT), "datasets": reports, "excluded_sources": excluded}
    (OUTPUT / "curation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
