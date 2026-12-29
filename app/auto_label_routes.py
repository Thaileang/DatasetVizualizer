"""FastAPI routes for Magnitude connection settings and AI dataset auto-labeling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.auto_labeler import (
    AI_LABEL_CLASSES,
    ANNOTATED_DATASET_DIR,
    AutoLabelManager,
    DetectorFn,
)
from app.magnitude_client import (
    DEFAULT_MAGNITUDE_URL,
    MagnitudeError,
    detect_objects_in_image,
    list_models,
)


class MagnitudeConnectRequest(BaseModel):
    base_url: str = Field(default=DEFAULT_MAGNITUDE_URL)
    api_key: str = Field(default="")


class StartAutoLabelRequest(BaseModel):
    dataset_id: str
    base_url: str = Field(default=DEFAULT_MAGNITUDE_URL)
    model: str
    api_key: str = Field(default="")
    reasoning_effort: str = Field(default="none")
    split: str = Field(default="all")
    output_name: str = Field(default="")
    max_images: int = Field(default=0, ge=0)
    classes: list[str] | None = Field(default=None)
    skip_existing: bool = Field(default=True)


def create_auto_label_router(
    datasets_root: Path,
    *,
    detector: DetectorFn = detect_objects_in_image,
) -> APIRouter:
    """Create API router for Magnitude settings and background AI labeling."""
    router = APIRouter()
    manager = AutoLabelManager(datasets_root, detector=detector)

    @router.get("/api/auto-label/classes")
    def get_ai_label_classes() -> dict[str, Any]:
        return {
            "classes": list(AI_LABEL_CLASSES),
            "output_root": ANNOTATED_DATASET_DIR,
            "default_base_url": DEFAULT_MAGNITUDE_URL,
        }

    @router.post("/api/magnitude/connect")
    def connect_magnitude(payload: MagnitudeConnectRequest) -> dict[str, Any]:
        try:
            normalized_url, models = list_models(payload.base_url, api_key=payload.api_key)
        except MagnitudeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {
            "connected": True,
            "base_url": normalized_url,
            "models": models,
        }

    @router.post("/api/auto-label/start")
    def start_auto_label(payload: StartAutoLabelRequest) -> dict[str, Any]:
        if not payload.model.strip():
            raise HTTPException(status_code=400, detail="A Magnitude model must be selected.")
        selected_classes: list[str] | None = None
        if payload.classes is not None:
            deduped: list[str] = []
            for raw in payload.classes:
                name = raw.strip()
                if name and name not in deduped:
                    deduped.append(name)
            if not deduped:
                raise HTTPException(status_code=400, detail="Select at least one target class.")
            selected_classes = deduped
        try:
            return manager.start_job(
                source_dataset_id=payload.dataset_id,
                base_url=payload.base_url,
                model=payload.model.strip(),
                api_key=payload.api_key,
                reasoning_effort=payload.reasoning_effort,
                split=payload.split,
                output_name=payload.output_name,
                max_images=payload.max_images,
                classes=selected_classes,
                skip_existing=payload.skip_existing,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/auto-label/status")
    def get_auto_label_status() -> dict[str, Any]:
        return {"job": manager.get_status()}

    @router.post("/api/auto-label/cancel")
    def cancel_auto_label() -> dict[str, Any]:
        return {"job": manager.cancel()}

    return router
