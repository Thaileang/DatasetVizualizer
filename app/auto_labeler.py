"""Background YOLO dataset auto-labeling job manager powered by Magnitude."""

from __future__ import annotations

import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from app.auto_label_models import (
    AI_LABEL_CLASSES,
    ANNOTATED_DATASET_DIR,
    AutoLabelJob,
    DetectorFn,
    sanitize_output_name,
    write_dataset_yaml,
)
from app.magnitude_client import detect_objects_in_image, normalize_base_url
from app.yolo import (
    DatasetInfo,
    discover_datasets,
    list_split_images,
    write_yolo_label_file_atomic,
)

__all__ = [
    "AI_LABEL_CLASSES",
    "ANNOTATED_DATASET_DIR",
    "AutoLabelJob",
    "AutoLabelManager",
    "DetectorFn",
    "sanitize_output_name",
]


class AutoLabelManager:
    """Runs one background auto-labeling job at a time and tracks progress."""

    def __init__(
        self,
        datasets_root: Path,
        detector: DetectorFn = detect_objects_in_image,
    ) -> None:
        self._datasets_root = datasets_root.resolve()
        self._detector = detector
        self._lock = threading.Lock()
        self._current_job: AutoLabelJob | None = None
        self._cancel_event = threading.Event()
        self._worker: threading.Thread | None = None

    def get_status(self) -> dict[str, Any] | None:
        with self._lock:
            return self._current_job.to_dict() if self._current_job else None

    def cancel(self) -> dict[str, Any] | None:
        with self._lock:
            if self._current_job and self._current_job.status == "running":
                self._cancel_event.set()
            return self._current_job.to_dict() if self._current_job else None

    def start_job(
        self,
        *,
        source_dataset_id: str,
        base_url: str,
        model: str,
        api_key: str = "",
        reasoning_effort: str = "none",
        split: str = "all",
        output_name: str = "",
        max_images: int = 0,
        classes: list[str] | None = None,
        skip_existing: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if self._current_job and self._current_job.status == "running":
                raise RuntimeError("An AI labeling job is already running.")

            datasets = discover_datasets(self._datasets_root)
            dataset = datasets.get(source_dataset_id)
            if dataset is None:
                raise KeyError(f"Dataset not found: {source_dataset_id}")

            work_items, split_names = self._collect_work_items(dataset, split, max_images)
            if not work_items:
                raise ValueError("No images found in the selected dataset/split.")

            target_classes = list(classes) if classes else list(AI_LABEL_CLASSES)
            default_name = f"{Path(dataset.name).name}_ai"
            safe_name = sanitize_output_name(output_name or default_name, "ai_labeled")
            output_dir = (self._datasets_root / ANNOTATED_DATASET_DIR / safe_name).resolve()
            output_dataset_id = f"{ANNOTATED_DATASET_DIR}__{safe_name}"
            normalized_url = normalize_base_url(base_url)

            write_dataset_yaml(
                output_dir,
                split_names,
                target_classes,
                source_dataset_id=source_dataset_id,
                model=model,
                preserve_existing_splits=skip_existing,
            )

            job = AutoLabelJob(
                job_id=uuid.uuid4().hex[:12],
                source_dataset_id=source_dataset_id,
                output_name=safe_name,
                output_dataset_id=output_dataset_id,
                output_dir=str(output_dir),
                model=model,
                base_url=normalized_url,
                classes=target_classes,
                skip_existing=skip_existing,
                total=len(work_items),
            )
            self._current_job = job
            self._cancel_event = threading.Event()
            self._worker = threading.Thread(
                target=self._run_worker,
                args=(job, work_items, output_dir, api_key, reasoning_effort),
                daemon=True,
                name=f"auto-label-{job.job_id}",
            )
            self._worker.start()
            return job.to_dict()

    def _collect_work_items(
        self, dataset: DatasetInfo, split: str, max_images: int
    ) -> tuple[list[tuple[str, Path]], list[str]]:
        if split and split != "all":
            if split not in dataset.splits:
                raise KeyError(f"Split not found: {split}")
            target_splits = [dataset.splits[split]]
        else:
            target_splits = list(dataset.splits.values())

        work: list[tuple[str, Path]] = []
        used_splits: list[str] = []
        for split_dirs in target_splits:
            images = list_split_images(split_dirs)
            if not images:
                continue
            used_splits.append(split_dirs.name)
            for img_path in images:
                work.append((split_dirs.name, img_path))
                if max_images > 0 and len(work) >= max_images:
                    return work, used_splits
        return work, used_splits

    def _run_worker(
        self,
        job: AutoLabelJob,
        work_items: list[tuple[str, Path]],
        output_dir: Path,
        api_key: str,
        reasoning_effort: str,
    ) -> None:
        try:
            for split_name, img_path in work_items:
                if self._cancel_event.is_set():
                    with self._lock:
                        job.status = "cancelled"
                        job.current_image = ""
                        job.finished_at = time.time()
                    return

                dst_img = output_dir / split_name / "images" / img_path.name
                dst_lbl = output_dir / split_name / "labels" / f"{img_path.stem}.txt"

                if job.skip_existing and dst_lbl.is_file():
                    if not dst_img.is_file() and img_path.resolve() != dst_img.resolve():
                        dst_img.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(img_path, dst_img)
                    with self._lock:
                        job.skipped += 1
                        job.processed += 1
                    continue

                with self._lock:
                    job.current_image = f"{split_name}/{img_path.name}"

                dst_img.parent.mkdir(parents=True, exist_ok=True)
                if not dst_img.is_file() and img_path.resolve() != dst_img.resolve():
                    shutil.copy2(img_path, dst_img)

                try:
                    boxes = self._detector(
                        base_url=job.base_url,
                        model=job.model,
                        image_path=img_path,
                        classes=job.classes,
                        api_key=api_key,
                        reasoning_effort=reasoning_effort,
                    )
                    write_yolo_label_file_atomic(dst_lbl, boxes)
                    with self._lock:
                        job.succeeded += 1
                        job.total_boxes += len(boxes)
                except Exception as exc:  # noqa: BLE001
                    with self._lock:
                        job.failed += 1
                        if len(job.recent_errors) < 10:
                            job.recent_errors.append(f"{img_path.name}: {exc}")
                finally:
                    with self._lock:
                        job.processed += 1

            with self._lock:
                job.status = "completed"
                job.current_image = ""
                job.finished_at = time.time()
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.status = "failed"
                job.error = str(exc)
                job.current_image = ""
                job.finished_at = time.time()
