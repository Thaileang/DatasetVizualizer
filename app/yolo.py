"""YOLO detection dataset discovery, parsing, diagnostics, and atomic label editing."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)

SPLIT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "train": ("train",),
    "valid": ("valid", "val"),
    "test": ("test",),
}

TAGS_FILENAME = ".viz_tags.json"

SKIP_DISCOVERY_DIRS: frozenset[str] = frozenset(
    {
        "images",
        "labels",
        "train",
        "valid",
        "val",
        "test",
        "train2017",
        "val2017",
        "test2017",
        "annotations",
        "__pycache__",
        ".git",
        ".venv",
    }
)


@dataclass(frozen=True)
class YoloBox:
    """Single normalized YOLO bounding box (`class_id cx cy w h`)."""

    class_id: int
    cx: float
    cy: float
    w: float
    h: float

    def to_dict(self) -> dict[str, int | float]:
        return {
            "class_id": self.class_id,
            "cx": self.cx,
            "cy": self.cy,
            "w": self.w,
            "h": self.h,
        }

    def to_yolo_line(self) -> str:
        return f"{self.class_id} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"


@dataclass(frozen=True)
class SplitDirs:
    """Resolved images and labels directories for one dataset split."""

    name: str
    images_dir: Path
    labels_dir: Path


@dataclass
class DatasetInfo:
    """Loaded metadata and resolved split directories for a YOLO dataset."""

    id: str
    name: str
    root: Path
    yaml_path: Path
    classes: dict[int, str]
    splits: dict[str, SplitDirs]
    warnings: list[str] = field(default_factory=list)


def _ensure_within(base: Path, target: Path) -> Path:
    resolved_base = base.resolve()
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise ValueError(f"Path escapes root: {target}") from exc
    return resolved_target


def parse_class_names(raw_names: Any) -> dict[int, str]:
    """Parse `names` from `data.yaml` (supports list or mapping)."""
    if isinstance(raw_names, list):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        parsed: dict[int, str] = {}
        for key, value in raw_names.items():
            parsed[int(key)] = str(value)
        return dict(sorted(parsed.items()))
    return {}


def _resolve_labels_dir(images_dir: Path) -> Path:
    """Resolve sibling labels directory for an images directory."""
    if images_dir.name == "images":
        return images_dir.parent / "labels"
    if images_dir.parent.name == "images":
        return images_dir.parent.parent / "labels" / images_dir.name
    return images_dir.parent / "labels"


def _resolve_split_images_dir(
    dataset_dir: Path, split_name: str, yaml_value: Any
) -> tuple[Path | None, str | None]:
    """Resolve a split's images directory, falling back when Roboflow `../` paths break."""
    warning: str | None = None

    if isinstance(yaml_value, str) and yaml_value.strip():
        candidate = (dataset_dir / yaml_value.strip()).resolve()
        try:
            _ensure_within(dataset_dir, candidate)
        except ValueError:
            warning = (
                f"data.yaml path for '{split_name}' ({yaml_value}) escapes dataset folder; "
                "using local split folder instead."
            )
        else:
            if candidate.is_dir():
                return candidate, None

    for folder_name in SPLIT_CANDIDATES.get(split_name, (split_name,)):
        for candidate in (
            dataset_dir / folder_name / "images",
            dataset_dir / "images" / folder_name,
        ):
            if candidate.is_dir():
                return candidate, warning

    return None, warning


def _detect_duplicate_class_warnings(classes: dict[int, str]) -> list[str]:
    grouped: dict[str, list[tuple[int, str]]] = {}
    for cid, cname in classes.items():
        grouped.setdefault(cname.strip().lower(), []).append((cid, cname))

    warnings: list[str] = []
    for entries in grouped.values():
        if len(entries) > 1:
            joined = ", ".join(f"{cid}: '{name}'" for cid, name in entries)
            warnings.append(f"Case-duplicate class names in data.yaml: {joined}")
    return warnings


def load_dataset(
    dataset_dir: Path,
    *,
    dataset_id: str | None = None,
    display_name: str | None = None,
) -> DatasetInfo:
    """Load a single YOLO dataset directory containing `data.yaml`."""
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"data.yaml not found in {dataset_dir}")

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid data.yaml format in {yaml_path}")

    classes = parse_class_names(raw.get("names", {}))
    warnings: list[str] = _detect_duplicate_class_warnings(classes)

    yaml_split_keys: dict[str, tuple[str, ...]] = {
        "train": ("train",),
        "valid": ("val", "valid"),
        "test": ("test",),
    }

    splits: dict[str, SplitDirs] = {}
    for canonical_split, keys in yaml_split_keys.items():
        yaml_value = None
        for key in keys:
            if key in raw:
                yaml_value = raw[key]
                break
        images_dir, warn = _resolve_split_images_dir(dataset_dir, canonical_split, yaml_value)
        if warn:
            warnings.append(warn)
        if images_dir is not None:
            labels_dir = _resolve_labels_dir(images_dir)
            splits[canonical_split] = SplitDirs(
                name=canonical_split,
                images_dir=images_dir,
                labels_dir=labels_dir,
            )

    return DatasetInfo(
        id=dataset_id or dataset_dir.name,
        name=display_name or dataset_dir.name,
        root=dataset_dir.resolve(),
        yaml_path=yaml_path.resolve(),
        classes=classes,
        splits=splits,
        warnings=warnings,
    )


def discover_datasets(datasets_root: Path, max_depth: int = 3) -> dict[str, DatasetInfo]:
    """Discover YOLO datasets recursively under `datasets_root` (up to `max_depth`).

    Stops descending once a folder contains `data.yaml` and skips large image/label
    subdirectories (e.g. COCO `train2017/`, `images/`, `labels/`) so discovery stays fast.
    """
    datasets: dict[str, DatasetInfo] = {}
    if not datasets_root.is_dir():
        return datasets

    resolved_root = datasets_root.resolve()
    if (resolved_root / "data.yaml").is_file():
        info = load_dataset(resolved_root)
        datasets[info.id] = info
        return datasets

    def _walk(current: Path, depth: int) -> None:
        if depth > max_depth:
            return
        for child in sorted(current.iterdir(), key=lambda p: p.name.lower()):
            if not child.is_dir():
                continue
            if child.name in SKIP_DISCOVERY_DIRS or child.name.startswith("."):
                continue
            if (child / "data.yaml").is_file():
                rel = child.relative_to(resolved_root).as_posix()
                ds_id = rel.replace("/", "__")
                info = load_dataset(child, dataset_id=ds_id, display_name=rel)
                datasets[info.id] = info
                continue
            _walk(child, depth + 1)

    _walk(resolved_root, 1)
    return datasets


def list_split_images(split: SplitDirs) -> list[Path]:
    """Return sorted image file paths in a split."""
    if not split.images_dir.is_dir():
        return []
    return sorted(
        (
            p
            for p in split.images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda p: p.name.lower(),
    )


def label_path_for_image(split: SplitDirs, image_filename: str) -> Path:
    """Return the corresponding YOLO `.txt` path for an image filename."""
    stem = Path(image_filename).stem
    return split.labels_dir / f"{stem}.txt"


def parse_yolo_label_file(label_path: Path) -> tuple[list[YoloBox], list[str], str]:
    """Read a YOLO detection `.txt` file, returning `(boxes, parse_warnings, raw_text)`."""
    if not label_path.is_file():
        return [], [], ""

    raw_text = label_path.read_text(encoding="utf-8", errors="replace")
    boxes: list[YoloBox] = []
    warnings: list[str] = []

    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 5:
            warnings.append(f"Line {line_no}: expected at least 5 values, got {len(parts)}")
            continue
        try:
            class_id = int(float(parts[0]))
            cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            warnings.append(f"Line {line_no}: non-numeric annotation values")
            continue

        if len(parts) > 5:
            warnings.append(
                f"Line {line_no}: has {len(parts)} columns (segmentation/extra); "
                "using first 5 as bbox."
            )
        boxes.append(YoloBox(class_id=class_id, cx=cx, cy=cy, w=w, h=h))

    return boxes, warnings, raw_text


def clamp_box(class_id: int, cx: float, cy: float, w: float, h: float) -> YoloBox:
    """Clamp box coordinates strictly inside `[0.0, 1.0]` and ensure positive dimensions."""
    x1 = max(0.0, min(1.0, cx - w / 2.0))
    y1 = max(0.0, min(1.0, cy - h / 2.0))
    x2 = max(0.0, min(1.0, cx + w / 2.0))
    y2 = max(0.0, min(1.0, cy + h / 2.0))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Bounding box must have positive width and height inside image bounds.")
    clamped_w = x2 - x1
    clamped_h = y2 - y1
    clamped_cx = x1 + clamped_w / 2.0
    clamped_cy = y1 + clamped_h / 2.0
    return YoloBox(
        class_id=class_id,
        cx=round(clamped_cx, 6),
        cy=round(clamped_cy, 6),
        w=round(clamped_w, 6),
        h=round(clamped_h, 6),
    )


def write_yolo_label_file_atomic(label_path: Path, boxes: list[YoloBox]) -> str:
    """Atomically write YOLO boxes to `label_path` and return written content."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(box.to_yolo_line() for box in boxes)
    if content:
        content += "\n"

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{label_path.stem}.",
        suffix=".tmp",
        dir=str(label_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, label_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return content


def get_image_dimensions(image_path: Path) -> tuple[int, int]:
    """Return `(width, height)` without decoding full pixel buffers."""
    with Image.open(image_path) as img:
        return img.size


def load_dataset_tags(dataset: DatasetInfo) -> dict[str, list[str]]:
    """Load sidecar image tags from `<dataset>/.viz_tags.json`."""
    tags_path = dataset.root / TAGS_FILENAME
    if not tags_path.is_file():
        return {}
    try:
        data = json.loads(tags_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(data, dict):
        return {}
    cleaned: dict[str, list[str]] = {}
    for key, value in data.items():
        if isinstance(key, str) and isinstance(value, list):
            cleaned[key] = [str(tag).strip() for tag in value if str(tag).strip()]
    return cleaned


def save_image_tags(
    dataset: DatasetInfo, split_name: str, filename: str, tags: list[str]
) -> list[str]:
    """Update tags for one image in `<dataset>/.viz_tags.json` atomically."""
    normalized = sorted({t.strip() for t in tags if t.strip()})
    all_tags = load_dataset_tags(dataset)
    key = f"{split_name}/{filename}"
    if normalized:
        all_tags[key] = normalized
    else:
        all_tags.pop(key, None)

    tags_path = dataset.root / TAGS_FILENAME
    fd, tmp_name = tempfile.mkstemp(prefix=".viz_tags.", suffix=".tmp", dir=str(dataset.root))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(all_tags, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, tags_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return normalized


def summarize_dataset(dataset: DatasetInfo) -> dict[str, Any]:
    """Build dataset summary with per-split image counts and per-class box counts."""
    split_counts: dict[str, int] = {}
    class_counts: dict[int, int] = {cid: 0 for cid in dataset.classes}
    total_images = 0
    total_boxes = 0
    unlabeled_images = 0
    unknown_class_ids: set[int] = set()

    for split_name, split_dirs in dataset.splits.items():
        images = list_split_images(split_dirs)
        split_counts[split_name] = len(images)
        total_images += len(images)
        for img_path in images:
            boxes, _, _ = parse_yolo_label_file(label_path_for_image(split_dirs, img_path.name))
            if not boxes:
                unlabeled_images += 1
            for box in boxes:
                total_boxes += 1
                if box.class_id in class_counts:
                    class_counts[box.class_id] += 1
                else:
                    unknown_class_ids.add(box.class_id)
                    class_counts[box.class_id] = class_counts.get(box.class_id, 0) + 1

    warnings = list(dataset.warnings)
    if unknown_class_ids:
        warnings.append(f"Labels reference class IDs not in data.yaml: {sorted(unknown_class_ids)}")

    return {
        "id": dataset.id,
        "name": dataset.name,
        "root": str(dataset.root),
        "classes": [
            {
                "id": cid,
                "name": cname,
                "count": class_counts.get(cid, 0),
            }
            for cid, cname in dataset.classes.items()
        ],
        "splits": split_counts,
        "total_images": total_images,
        "total_boxes": total_boxes,
        "unlabeled_images": unlabeled_images,
        "warnings": warnings,
    }
