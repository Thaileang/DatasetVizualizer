"""Data models and filesystem helpers for background YOLO auto-labeling."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from app.yolo import YoloBox

ANNOTATED_DATASET_DIR = "annotated_dataset"

AI_LABEL_CLASSES: tuple[str, ...] = (
    "person",
    "wheelchair",
    "fallen_person",
    "white_cane",
    "cane",
    "crutches",
    "walker",
    "stroller",
    "guide_dog",
    "umbrella",
)

DetectorFn = Callable[..., list[YoloBox]]


def sanitize_output_name(raw_name: str, fallback: str) -> str:
    """Turn an arbitrary dataset/output name into a safe single directory name."""
    cleaned = re.sub(r"[^A-Za-z0-9._\-]+", "_", (raw_name or "").strip()).strip("._-")
    return cleaned or fallback


def write_dataset_yaml(
    output_dir: Path,
    split_names: list[str],
    classes: list[str],
    *,
    source_dataset_id: str,
    model: str,
    preserve_existing_splits: bool = False,
) -> None:
    """Write or update `data.yaml` for an AI-labeled YOLO output dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = output_dir / "data.yaml"

    existing: dict[str, Any] = {}
    if preserve_existing_splits and yaml_path.is_file():
        loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            existing = loaded

    yaml_data: dict[str, Any] = {}
    if "train" in split_names or "train" in existing:
        yaml_data["train"] = "train/images"
    if "valid" in split_names or "val" in existing:
        yaml_data["val"] = "valid/images"
    if "test" in split_names or "test" in existing:
        yaml_data["test"] = "test/images"
    yaml_data["nc"] = len(classes)
    yaml_data["names"] = list(classes)
    yaml_data["ai_labeler"] = {
        "provider": "magnitude",
        "model": model,
        "source_dataset": source_dataset_id,
    }
    yaml_path.write_text(yaml.safe_dump(yaml_data, sort_keys=False), encoding="utf-8")


@dataclass
class AutoLabelJob:
    job_id: str
    source_dataset_id: str
    output_name: str
    output_dataset_id: str
    output_dir: str
    model: str
    base_url: str
    classes: list[str]
    skip_existing: bool = True
    status: str = "running"  # running | completed | cancelled | failed
    total: int = 0
    processed: int = 0
    succeeded: int = 0
    skipped: int = 0
    failed: int = 0
    total_boxes: int = 0
    current_image: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    error: str | None = None
    recent_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "source_dataset_id": self.source_dataset_id,
            "output_name": self.output_name,
            "output_dataset_id": self.output_dataset_id,
            "output_dir": self.output_dir,
            "model": self.model,
            "base_url": self.base_url,
            "classes": self.classes,
            "skip_existing": self.skip_existing,
            "status": self.status,
            "total": self.total,
            "processed": self.processed,
            "succeeded": self.succeeded,
            "skipped": self.skipped,
            "failed": self.failed,
            "total_boxes": self.total_boxes,
            "current_image": self.current_image,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "recent_errors": list(self.recent_errors),
        }
