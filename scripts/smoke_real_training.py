"""End-to-end smoke test：装好 ultralytics 后跑一次真实训练全链路。

步骤：
  1. 用 PIL 合成 12 张 320x320 的 "person" 图（灰底 + 白色长矩形），写入 data/uploads/_smoke/
  2. 写 12 个 AutoLabelSample（box 坐标对齐合成图）
  3. snapshot DatasetVersion（val_ratio=0.25, holdout_ratio=0）
  4. export 到 data/agent_shared/dataset_exports/<dataset_id>/
  5. submit Trainer Job (dry_run=False, epochs=2, imgsz=160, batch=2, cpu)
  6. 轮询直到 succeeded / failed
  7. promote 成 ModelVersion，打印结果摘要

用法：
    .venv\\Scripts\\python scripts\\smoke_real_training.py
"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.app.models.autolabel import (  # noqa: E402
    AutoLabelSample,
    BoxXYXY,
    ImageAsset,
    LabelObject,
    QualityCheck,
)
from backend.app.models.training import TrainingHyperParams  # noqa: E402
from backend.app.services.datasets import (  # noqa: E402
    SnapshotRequest,
    export_dataset,
    snapshot_dataset,
)
from backend.app.services.trainer import (  # noqa: E402
    SubmitTrainingRequest,
    promote_job,
    submit_job,
)
from backend.app.services.trainer.trainer_runner import (  # noqa: E402
    is_ultralytics_installed,
)
from backend.app.stores import (  # noqa: E402
    autolabel_sample_store,
    training_job_store,
)

IMG_W = 320
IMG_H = 320
N_SAMPLES = 12
TASK = "person_detect"
SMOKE_PREFIX = "smoke_"


def synth_one_image(out_path: Path, rng: random.Random) -> tuple[int, int, int, int]:
    bg = (
        180 + rng.randint(-20, 20),
        180 + rng.randint(-20, 20),
        180 + rng.randint(-20, 20),
    )
    img = Image.new("RGB", (IMG_W, IMG_H), bg)
    draw = ImageDraw.Draw(img)
    pw = rng.randint(40, 80)
    ph = rng.randint(140, 220)
    x1 = rng.randint(20, IMG_W - pw - 20)
    y1 = rng.randint(20, IMG_H - ph - 20)
    x2, y2 = x1 + pw, y1 + ph
    body = (240, 240, 240)
    draw.rectangle([x1, y1, x2, y2], fill=body)
    head_r = pw // 3
    cx = (x1 + x2) // 2
    head_top = max(0, y1 - head_r * 2 - 4)
    draw.ellipse(
        [cx - head_r, head_top, cx + head_r, head_top + head_r * 2], fill=body
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="JPEG", quality=85)
    return x1, max(0, y1 - head_r * 2 - 4), x2, y2


def build_samples(uploads_dir: Path) -> list[AutoLabelSample]:
    rng = random.Random(2026)
    samples: list[AutoLabelSample] = []
    for i in range(N_SAMPLES):
        sample_id = f"{SMOKE_PREFIX}{i:03d}"
        rel_path = f"_smoke/{sample_id}.jpg"
        abs_path = uploads_dir / rel_path
        x1, y1, x2, y2 = synth_one_image(abs_path, rng)
        samples.append(
            AutoLabelSample(
                sample_id=sample_id,
                image_asset=ImageAsset(
                    image_id=f"{sample_id}_img",
                    image_uri=f"/uploads/{rel_path}",
                    width=IMG_W,
                    height=IMG_H,
                    source_type="generated",
                ),
                objects=[
                    LabelObject(
                        object_id=f"{sample_id}_obj_1",
                        object_type="person",
                        box=BoxXYXY(x1=x1, y1=y1, x2=x2, y2=y2),
                        geometry_source="manual",
                        quality_check=QualityCheck(qc_status="passed"),
                    )
                ],
            )
        )
    return samples


def cleanup_old_smoke() -> None:
    for s in autolabel_sample_store.list():
        if s.sample_id.startswith(SMOKE_PREFIX):
            autolabel_sample_store.delete(s.sample_id)


def main() -> int:
    print("=" * 70)
    print("[smoke] real-training end-to-end check")
    print(f"[smoke] ultralytics_installed={is_ultralytics_installed()}")
    print("=" * 70)

    uploads_dir = Path("data/uploads")
    cleanup_old_smoke()

    print(f"[1/6] generate {N_SAMPLES} synthetic images → {uploads_dir / '_smoke'}")
    samples = build_samples(uploads_dir)
    for s in samples:
        autolabel_sample_store.upsert(s)
    print(f"      written {len(samples)} samples to autolabel_sample_store")

    print("[2/6] snapshot DatasetVersion ...")
    dv = snapshot_dataset(
        SnapshotRequest(
            task=TASK,
            classes=["person"],
            val_ratio=0.25,
            holdout_ratio=0.0,
            sample_ids=[s.sample_id for s in samples],
            notes="smoke real-training",
            require_human_for_holdout=False,
        )
    )
    print(
        f"      dataset_id={dv.dataset_id} "
        f"sample_count={dv.sample_count} "
        f"train={len(dv.split.train_sample_ids)} "
        f"val={len(dv.split.val_sample_ids)}"
    )
    if not dv.split.val_sample_ids:
        print("      [ERROR] val split is empty (ultralytics 训练会失败)")
        return 1

    print("[3/6] export YOLO ...")
    result = export_dataset(dv.dataset_id)
    print(
        f"      export_root={result.export_root} "
        f"train={result.train_count} val={result.val_count} "
        f"missing={len(result.missing_images)} "
        f"skipped_no_box={len(result.skipped_no_box)} "
        f"skipped_qc_failed={len(result.skipped_qc_failed)}"
    )
    if result.missing_images:
        print(f"      [WARN] missing image example: {result.missing_images[0]}")

    print("[4/6] submit real training job (epochs=2, imgsz=160, batch=2, device=auto) ...")
    started = time.monotonic()
    job = submit_job(
        SubmitTrainingRequest(
            dataset_id=dv.dataset_id,
            task=TASK,
            model_name="yolov8n_smoke",
            dry_run=False,
            notes="smoke real-training script",
            hyper_params=TrainingHyperParams(
                base_weights="yolov8n.pt",
                epochs=2,
                imgsz=160,
                batch=2,
                lr0=0.01,
                patience=10,
                device="auto",
                seed=0,
                extra={"workers": 0, "plots": False, "amp": False},
            ),
        )
    )
    print(f"      job_id={job.job_id} status={job.status}")
    print(f"      log_path={job.log_path}")

    print("[5/6] poll until terminal ...")
    last_status = job.status
    deadline = time.monotonic() + 60 * 30  # 30min hard cap
    while time.monotonic() < deadline:
        current = training_job_store.get(job.job_id)
        if current is None:
            print("      [ERROR] job disappeared from store?")
            return 1
        if current.status != last_status:
            print(f"      status: {last_status} → {current.status}")
            last_status = current.status
        if current.status in ("succeeded", "failed"):
            job = current
            break
        time.sleep(3)
    else:
        print("      [ERROR] timeout after 30min, abort")
        return 1

    elapsed = time.monotonic() - started
    print(f"      final status={job.status} elapsed_wallclock={elapsed:.1f}s")
    print(f"      job.elapsed_ms={job.elapsed_ms} weights={job.weights_path}")
    if job.error:
        print(f"      error: {job.error}")
        print("      tail of log:")
        if job.log_path and Path(job.log_path).exists():
            tail = Path(job.log_path).read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            for line in tail:
                print("        " + line)
        return 2
    print(f"      result_metrics={job.result_metrics}")

    print("[6/6] promote → ModelVersion ...")
    try:
        version = promote_job(job.job_id, stage="staging")
    except ValueError as exc:
        print(f"      [ERROR] promote failed: {exc}")
        return 3
    print(f"      version_id={version.version_id} stage={version.stage}")
    print(f"      training_config.notes={version.training_config.notes}")

    print("=" * 70)
    print("[smoke] DONE — full pipeline went green")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
