"""FastAPI routes for deleting single or multiple dataset images and their YOLO labels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.yolo import (
    DatasetInfo,
    SplitDirs,
    discover_datasets,
    label_path_for_image,
    load_dataset_tags,
    save_image_tags,
)


class DeleteImageTarget(BaseModel):
    split: str
    filename: str


class BatchDeleteRequest(BaseModel):
    items: list[DeleteImageTarget] = Field(min_length=1)


def _safe_image_file(split: SplitDirs, filename: str) -> Path:
    if not filename or Path(filename).name != filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid image filename.")
    candidate = (split.images_dir / filename).resolve()
    images_root = split.images_dir.resolve()
    try:
        candidate.relative_to(images_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid image path.") from exc
    return candidate


def _delete_one(
    dataset: DatasetInfo, split: SplitDirs, filename: str, existing_tags: dict[str, list[str]]
) -> tuple[bool, bool]:
    """Delete one image, its YOLO label `.txt` (if present), and its tag entry.

    Returns `(image_deleted, label_deleted)`.
    """
    image_path = _safe_image_file(split, filename)
    if not image_path.is_file():
        return False, False

    image_path.unlink()

    label_path = label_path_for_image(split, filename)
    label_deleted = False
    if label_path.is_file():
        label_path.unlink()
        label_deleted = True

    key = f"{split.name}/{filename}"
    if key in existing_tags:
        save_image_tags(dataset, split.name, filename, [])
        existing_tags.pop(key, None)

    return True, label_deleted


def create_delete_router(datasets_root: Path) -> APIRouter:
    """Create API router for single and batch image deletion."""
    router = APIRouter()
    resolved_root = datasets_root.resolve()

    @router.delete("/api/datasets/{dataset_id}/splits/{split_name}/images/{filename}")
    def delete_single_image(
        dataset_id: str, split_name: str, filename: str
    ) -> dict[str, Any]:
        datasets = discover_datasets(resolved_root)
        dataset = datasets.get(dataset_id)
        if dataset is None:
            raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")
        split = dataset.splits.get(split_name)
        if split is None:
            raise HTTPException(status_code=404, detail=f"Split not found: {split_name}")

        tags_map = load_dataset_tags(dataset)
        img_deleted, lbl_deleted = _delete_one(dataset, split, filename, tags_map)
        if not img_deleted:
            raise HTTPException(status_code=404, detail=f"Image not found: {filename}")

        return {
            "deleted": True,
            "split": split_name,
            "filename": filename,
            "label_deleted": lbl_deleted,
        }

    @router.post("/api/datasets/{dataset_id}/images/batch-delete")
    def batch_delete_images(
        dataset_id: str, payload: BatchDeleteRequest
    ) -> dict[str, Any]:
        datasets = discover_datasets(resolved_root)
        dataset = datasets.get(dataset_id)
        if dataset is None:
            raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")

        tags_map = load_dataset_tags(dataset)
        deleted: list[dict[str, Any]] = []
        not_found: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()

        for target in payload.items:
            pair = (target.split, target.filename)
            if pair in seen:
                continue
            seen.add(pair)
            split = dataset.splits.get(target.split)
            if split is None:
                not_found.append({"split": target.split, "filename": target.filename})
                continue
            img_deleted, lbl_deleted = _delete_one(dataset, split, target.filename, tags_map)
            if img_deleted:
                deleted.append(
                    {
                        "split": target.split,
                        "filename": target.filename,
                        "label_deleted": lbl_deleted,
                    }
                )
            else:
                not_found.append({"split": target.split, "filename": target.filename})

        return {
            "deleted_count": len(deleted),
            "deleted": deleted,
            "not_found": not_found,
        }

    return router
