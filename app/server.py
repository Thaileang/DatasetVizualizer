"""FastAPI application serving the Roboflow-style YOLO dataset visualizer and editor."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from app.auto_label_routes import create_auto_label_router
from app.delete_routes import create_delete_router
from app.yolo import (
    DatasetInfo,
    SplitDirs,
    clamp_box,
    discover_datasets,
    get_image_dimensions,
    label_path_for_image,
    list_split_images,
    load_dataset_tags,
    parse_yolo_label_file,
    save_image_tags,
    summarize_dataset,
    write_yolo_label_file_atomic,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class BoxPayload(BaseModel):
    """Single bounding box submitted by the editor."""

    class_id: int = Field(ge=0)
    cx: float
    cy: float
    w: float
    h: float


class SaveAnnotationsRequest(BaseModel):
    """Full replacement list of bounding boxes for one image."""

    boxes: list[BoxPayload]


class SaveTagsRequest(BaseModel):
    """Replacement list of QA tags for one image."""

    tags: list[str]


def _safe_image_path(split: SplitDirs, filename: str) -> Path:
    if not filename or Path(filename).name != filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid image filename.")
    candidate = (split.images_dir / filename).resolve()
    images_root = split.images_dir.resolve()
    try:
        candidate.relative_to(images_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid image path.") from exc
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Image not found: {filename}")
    return candidate


def _resolve_dataset_and_split(
    datasets_root: Path, dataset_id: str, split_name: str
) -> tuple[DatasetInfo, SplitDirs]:
    datasets = discover_datasets(datasets_root)
    dataset = datasets.get(dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")
    split = dataset.splits.get(split_name)
    if split is None:
        raise HTTPException(status_code=404, detail=f"Split not found: {split_name}")
    return dataset, split


def create_app(datasets_root: Path) -> FastAPI:
    """Create a FastAPI app bound to `datasets_root`."""
    resolved_root = datasets_root.resolve()
    app = FastAPI(title="Local YOLO Dataset Visualizer", version="0.1.0")
    app.include_router(create_auto_label_router(resolved_root))
    app.include_router(create_delete_router(resolved_root))

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/datasets")
    def list_datasets() -> dict[str, Any]:
        datasets = discover_datasets(resolved_root)
        return {
            "datasets_root": str(resolved_root),
            "datasets": [summarize_dataset(ds) for ds in datasets.values()],
        }

    @app.get("/api/datasets/{dataset_id}/images")
    def list_images(
        dataset_id: str,
        split: str | None = Query(default=None),
        class_id: int | None = Query(default=None),
        unlabeled: bool = Query(default=False),
        tag: str | None = Query(default=None),
        q: str | None = Query(default=None),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=120, ge=1, le=1000),
    ) -> dict[str, Any]:
        datasets = discover_datasets(resolved_root)
        dataset = datasets.get(dataset_id)
        if dataset is None:
            raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")

        if split and split != "all":
            if split not in dataset.splits:
                raise HTTPException(status_code=404, detail=f"Split not found: {split}")
            target_splits = [dataset.splits[split]]
        else:
            target_splits = list(dataset.splits.values())

        all_tags_map = load_dataset_tags(dataset)
        available_tags = sorted({t for tags in all_tags_map.values() for t in tags})
        query_lower = q.strip().lower() if q else None

        items: list[dict[str, Any]] = []
        for split_dirs in target_splits:
            for img_path in list_split_images(split_dirs):
                filename = img_path.name
                if query_lower and query_lower not in filename.lower():
                    continue
                boxes, parse_warnings, _ = parse_yolo_label_file(
                    label_path_for_image(split_dirs, filename)
                )
                if unlabeled and boxes:
                    continue
                if class_id is not None and not any(b.class_id == class_id for b in boxes):
                    continue
                img_tags = all_tags_map.get(f"{split_dirs.name}/{filename}", [])
                if tag and tag not in img_tags:
                    continue

                items.append(
                    {
                        "split": split_dirs.name,
                        "filename": filename,
                        "box_count": len(boxes),
                        "boxes": [b.to_dict() for b in boxes],
                        "tags": img_tags,
                        "has_warnings": bool(parse_warnings),
                    }
                )

        total = len(items)
        page_items = items[offset : offset + limit]
        return {
            "dataset": summarize_dataset(dataset),
            "available_tags": available_tags,
            "total": total,
            "offset": offset,
            "limit": limit,
            "items": page_items,
        }

    @app.get("/api/datasets/{dataset_id}/splits/{split_name}/images/{filename}/meta")
    def get_image_meta(dataset_id: str, split_name: str, filename: str) -> dict[str, Any]:
        dataset, split = _resolve_dataset_and_split(resolved_root, dataset_id, split_name)
        image_path = _safe_image_path(split, filename)
        label_path = label_path_for_image(split, filename)
        boxes, parse_warnings, raw_label = parse_yolo_label_file(label_path)
        width, height = get_image_dimensions(image_path)
        all_tags_map = load_dataset_tags(dataset)
        img_tags = all_tags_map.get(f"{split_name}/{filename}", [])
        available_tags = sorted({t for tags in all_tags_map.values() for t in tags})

        return {
            "dataset_id": dataset.id,
            "split": split_name,
            "filename": filename,
            "width": width,
            "height": height,
            "file_size": image_path.stat().st_size,
            "image_path": str(image_path),
            "label_path": str(label_path),
            "label_exists": label_path.is_file(),
            "boxes": [b.to_dict() for b in boxes],
            "raw_label": raw_label,
            "parse_warnings": parse_warnings,
            "tags": img_tags,
            "available_tags": available_tags,
            "classes": [{"id": cid, "name": cname} for cid, cname in dataset.classes.items()],
        }

    @app.put("/api/datasets/{dataset_id}/splits/{split_name}/images/{filename}/annotations")
    def save_annotations(
        dataset_id: str,
        split_name: str,
        filename: str,
        payload: SaveAnnotationsRequest,
    ) -> dict[str, Any]:
        dataset, split = _resolve_dataset_and_split(resolved_root, dataset_id, split_name)
        _safe_image_path(split, filename)

        clamped_boxes = []
        for idx, box in enumerate(payload.boxes):
            if dataset.classes and box.class_id not in dataset.classes:
                raise HTTPException(
                    status_code=400,
                    detail=f"Box #{idx}: unknown class_id {box.class_id} not in data.yaml.",
                )
            try:
                clamped_boxes.append(clamp_box(box.class_id, box.cx, box.cy, box.w, box.h))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Box #{idx}: {exc}") from exc

        label_path = label_path_for_image(split, filename)
        raw_label = write_yolo_label_file_atomic(label_path, clamped_boxes)
        return {
            "saved": True,
            "label_path": str(label_path),
            "box_count": len(clamped_boxes),
            "boxes": [b.to_dict() for b in clamped_boxes],
            "raw_label": raw_label,
        }

    @app.put("/api/datasets/{dataset_id}/splits/{split_name}/images/{filename}/tags")
    def update_tags(
        dataset_id: str,
        split_name: str,
        filename: str,
        payload: SaveTagsRequest,
    ) -> dict[str, Any]:
        dataset, split = _resolve_dataset_and_split(resolved_root, dataset_id, split_name)
        _safe_image_path(split, filename)
        saved_tags = save_image_tags(dataset, split_name, filename, payload.tags)
        all_tags_map = load_dataset_tags(dataset)
        available_tags = sorted({t for tags in all_tags_map.values() for t in tags})
        return {"tags": saved_tags, "available_tags": available_tags}

    @app.get("/api/datasets/{dataset_id}/splits/{split_name}/images/{filename}/file")
    def get_image_file(dataset_id: str, split_name: str, filename: str) -> FileResponse:
        _, split = _resolve_dataset_and_split(resolved_root, dataset_id, split_name)
        image_path = _safe_image_path(split, filename)
        return FileResponse(image_path, headers={"Cache-Control": "public, max-age=3600"})

    @app.get("/api/datasets/{dataset_id}/splits/{split_name}/images/{filename}/thumb")
    def get_image_thumb(
        dataset_id: str,
        split_name: str,
        filename: str,
        w: int = Query(default=360, ge=64, le=1024),
    ) -> Response:
        _, split = _resolve_dataset_and_split(resolved_root, dataset_id, split_name)
        image_path = _safe_image_path(split, filename)
        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            img.thumbnail((w, w), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=82)
        return Response(
            content=buf.getvalue(),
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.get("/api/datasets/{dataset_id}/splits/{split_name}/images/{filename}/label")
    def download_label(dataset_id: str, split_name: str, filename: str) -> PlainTextResponse:
        _, split = _resolve_dataset_and_split(resolved_root, dataset_id, split_name)
        _safe_image_path(split, filename)
        label_path = label_path_for_image(split, filename)
        _, _, raw_label = parse_yolo_label_file(label_path)
        headers = {"Content-Disposition": f'attachment; filename="{Path(filename).stem}.txt"'}
        return PlainTextResponse(content=raw_label, headers=headers)

    return app
