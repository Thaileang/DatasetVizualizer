"""Tests for Magnitude client, detection parser, and YOLO auto-labeler."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from app.auto_label_routes import create_auto_label_router
from app.auto_labeler import AI_LABEL_CLASSES, ANNOTATED_DATASET_DIR, AutoLabelManager
from app.detection_parser import parse_detections_to_boxes
from app.magnitude_client import normalize_base_url
from app.yolo import YoloBox, discover_datasets, parse_yolo_label_file


def _make_source_dataset(root: Path) -> Path:
    ds_dir = root / "sample_src"
    for split in ("train", "valid"):
        (ds_dir / split / "images").mkdir(parents=True)
        (ds_dir / split / "labels").mkdir(parents=True)
    (ds_dir / "data.yaml").write_text(
        "train: train/images\nval: valid/images\nnc: 1\nnames: ['person']\n",
        encoding="utf-8",
    )
    Image.new("RGB", (640, 480), color=(30, 90, 180)).save(
        ds_dir / "train" / "images" / "img_1.jpg", format="JPEG"
    )
    Image.new("RGB", (640, 480), color=(180, 90, 30)).save(
        ds_dir / "valid" / "images" / "img_2.jpg", format="JPEG"
    )
    return ds_dir


def test_normalize_base_url() -> None:
    assert normalize_base_url("http://127.0.0.1:10100") == "http://127.0.0.1:10100/inference/v1"
    assert normalize_base_url("127.0.0.1:10100/") == "http://127.0.0.1:10100/inference/v1"
    assert (
        normalize_base_url("http://127.0.0.1:10100/inference/v1/")
        == "http://127.0.0.1:10100/inference/v1"
    )


def test_parse_detections_handles_0_to_1000_0_to_1_and_think_tags() -> None:
    raw = """<think>Analyzing scene...</think>
```json
{
  "detections": [
    {"label": "person", "bbox": [100, 200, 300, 800], "confidence": 0.92},
    {"label": "white cane", "bbox": [0.25, 0.5, 0.45, 0.9], "confidence": 0.85},
    {"label": "unknown_thing", "bbox": [10, 10, 50, 50], "confidence": 0.99},
    {"label": "umbrella", "bbox": [400, 100, 600, 300], "confidence": 0.10}
  ]
}
```"""
    boxes = parse_detections_to_boxes(raw, list(AI_LABEL_CLASSES), 640, 480)
    assert len(boxes) == 2
    assert boxes[0].class_id == AI_LABEL_CLASSES.index("person")
    assert round(boxes[0].cx, 3) == 0.2
    assert round(boxes[0].cy, 3) == 0.5
    assert round(boxes[0].w, 3) == 0.2
    assert round(boxes[0].h, 3) == 0.6
    assert boxes[1].class_id == AI_LABEL_CLASSES.index("white_cane")


def test_parse_detections_handles_double_json_blocks() -> None:
    raw = (
        '[{"label": "person", "bbox": [386, 100, 615, 638], "confidence": 0.95}, '
        '{"label": "white_cane", "bbox": [488, 333, 958, 708], "confidence": 0.93}]\n\n'
        '{"detections": [{"label": "person", "bbox": [386, 100, 615, 638], "confidence": 0.95}, '
        '{"label": "white_cane", "bbox": [488, 333, 958, 708], "confidence": 0.93}]}'
    )
    boxes = parse_detections_to_boxes(raw, list(AI_LABEL_CLASSES), 640, 480)
    assert len(boxes) == 2
    assert boxes[0].class_id == AI_LABEL_CLASSES.index("person")
    assert boxes[1].class_id == AI_LABEL_CLASSES.index("white_cane")


def test_mutually_exclusive_body_priority_dedupes_overlapping_boxes() -> None:
    classes = ["person", "wheelchair", "fallen_person", "white_cane"]
    raw = """{
      "detections": [
        {"label": "person", "bbox": [100, 100, 400, 800], "confidence": 0.95},
        {"label": "wheelchair", "bbox": [102, 98, 402, 804], "confidence": 0.88},
        {"label": "white_cane", "bbox": [350, 450, 700, 850], "confidence": 0.90},
        {"label": "person", "bbox": [650, 120, 850, 780], "confidence": 0.92}
      ]
    }"""
    boxes = parse_detections_to_boxes(raw, classes, 640, 480)
    labels = [classes[b.class_id] for b in boxes]
    assert labels == ["wheelchair", "person", "white_cane"]


def test_contained_seated_person_merges_into_wheelchair_but_keeps_pusher() -> None:
    classes = ["person", "wheelchair", "fallen_person"]
    # Seated person box is smaller (IoU ~0.46 < 0.65) but >70% inside wheelchair,
    # with head poking slightly above (y1=180 vs wheelchair y1=200).
    # Pusher stands behind to the right with minimal overlap.
    raw = """{
      "detections": [
        {"label": "wheelchair", "bbox": [100, 200, 500, 800], "confidence": 0.95},
        {"label": "person", "bbox": [180, 180, 420, 620], "confidence": 0.92},
        {"label": "person", "bbox": [460, 80, 680, 820], "confidence": 0.90}
      ]
    }"""
    boxes = parse_detections_to_boxes(raw, classes, 640, 480)
    labels = [classes[b.class_id] for b in boxes]
    assert labels == ["wheelchair", "person"]
    wc = boxes[0]
    # Wheelchair top expanded from 0.20 to 0.18 to include seated person's head
    assert round(wc.cy - wc.h / 2, 2) == 0.18


def test_auto_label_manager_writes_yolo_dataset_under_annotated_dataset(tmp_path: Path) -> None:
    _make_source_dataset(tmp_path)

    def fake_detector(**kwargs: object) -> list[YoloBox]:
        return [
            YoloBox(class_id=0, cx=0.5, cy=0.5, w=0.2, h=0.4),
            YoloBox(class_id=7, cx=0.6, cy=0.7, w=0.1, h=0.3),
        ]

    manager = AutoLabelManager(tmp_path, detector=fake_detector)
    job = manager.start_job(
        source_dataset_id="sample_src",
        base_url="http://127.0.0.1:10100/inference/v1",
        model="fake-vision-model",
        output_name="sample_src_ai",
    )
    assert job["output_dataset_id"] == f"{ANNOTATED_DATASET_DIR}__sample_src_ai"

    for _ in range(100):
        status = manager.get_status()
        if status and status["status"] != "running":
            break
        time.sleep(0.02)

    final = manager.get_status()
    assert final is not None
    assert final["status"] == "completed"
    assert final["processed"] == 2
    assert final["succeeded"] == 2
    assert final["failed"] == 0
    assert final["total_boxes"] == 4

    out_dir = tmp_path / ANNOTATED_DATASET_DIR / "sample_src_ai"
    assert (out_dir / "data.yaml").is_file()
    assert (out_dir / "train" / "images" / "img_1.jpg").is_file()
    assert (out_dir / "valid" / "images" / "img_2.jpg").is_file()

    boxes, warnings, _ = parse_yolo_label_file(out_dir / "train" / "labels" / "img_1.txt")
    assert not warnings
    assert len(boxes) == 2

    discovered = discover_datasets(tmp_path)
    assert f"{ANNOTATED_DATASET_DIR}__sample_src_ai" in discovered
    annotated_ds = discovered[f"{ANNOTATED_DATASET_DIR}__sample_src_ai"]
    assert list(annotated_ds.classes.values()) == list(AI_LABEL_CLASSES)
    assert annotated_ds.warnings == []


def test_auto_label_api_routes(tmp_path: Path) -> None:
    _make_source_dataset(tmp_path)

    def fake_detector(**kwargs: object) -> list[YoloBox]:
        return [YoloBox(class_id=0, cx=0.4, cy=0.6, w=0.3, h=0.3)]

    app = FastAPI()
    app.include_router(create_auto_label_router(tmp_path, detector=fake_detector))
    client = TestClient(app)

    cls_resp = client.get("/api/auto-label/classes")
    assert cls_resp.status_code == 200
    assert cls_resp.json()["classes"] == list(AI_LABEL_CLASSES)
    assert cls_resp.json()["classes"][:3] == ["person", "wheelchair", "fallen_person"]
    assert cls_resp.json()["output_root"] == ANNOTATED_DATASET_DIR

    bad_resp = client.post(
        "/api/auto-label/start",
        json={"dataset_id": "sample_src", "model": "test-vlm", "classes": []},
    )
    assert bad_resp.status_code == 400

    chosen = ["person", "wheelchair", "fallen_person", "white_cane"]
    start_resp = client.post(
        "/api/auto-label/start",
        json={
            "dataset_id": "sample_src",
            "model": "test-vlm",
            "split": "train",
            "output_name": "api_run",
            "classes": chosen,
        },
    )
    assert start_resp.status_code == 200
    assert start_resp.json()["total"] == 1
    assert start_resp.json()["classes"] == chosen

    for _ in range(100):
        st = client.get("/api/auto-label/status").json()["job"]
        if st["status"] != "running":
            break
        time.sleep(0.02)

    assert st["status"] == "completed"
    assert st["total_boxes"] == 1
    discovered = discover_datasets(tmp_path)
    api_ds = discovered[f"{ANNOTATED_DATASET_DIR}__api_run"]
    assert list(api_ds.classes.values()) == chosen


def test_auto_label_manager_skips_existing_labels_on_resume(tmp_path: Path) -> None:
    _make_source_dataset(tmp_path)
    out_dir = tmp_path / ANNOTATED_DATASET_DIR / "sample_src_ai"
    (out_dir / "train" / "labels").mkdir(parents=True)
    (out_dir / "train" / "labels" / "img_1.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    # Simulate an interrupted image: copied without a .txt label yet
    (out_dir / "valid" / "images").mkdir(parents=True)
    Image.new("RGB", (640, 480), color=(180, 90, 30)).save(
        out_dir / "valid" / "images" / "img_2.jpg", format="JPEG"
    )

    called: list[str] = []

    def tracking_detector(**kwargs: object) -> list[YoloBox]:
        img_path = kwargs["image_path"]
        assert isinstance(img_path, Path)
        called.append(img_path.name)
        return [YoloBox(class_id=0, cx=0.3, cy=0.3, w=0.2, h=0.2)]

    manager = AutoLabelManager(tmp_path, detector=tracking_detector)
    manager.start_job(
        source_dataset_id="sample_src",
        base_url="http://127.0.0.1:10100/inference/v1",
        model="fake-vision-model",
        output_name="sample_src_ai",
        skip_existing=True,
    )
    for _ in range(100):
        st = manager.get_status()
        if st and st["status"] != "running":
            break
        time.sleep(0.02)

    final = manager.get_status()
    assert final is not None
    assert final["status"] == "completed"
    assert final["processed"] == 2
    assert final["skipped"] == 1
    assert final["succeeded"] == 1
    assert called == ["img_2.jpg"]
    assert (out_dir / "train" / "images" / "img_1.jpg").is_file()
    assert (out_dir / "valid" / "labels" / "img_2.txt").is_file()

    # With skip_existing=False, both images are re-labeled
    called.clear()
    manager.start_job(
        source_dataset_id="sample_src",
        base_url="http://127.0.0.1:10100/inference/v1",
        model="fake-vision-model",
        output_name="sample_src_ai",
        skip_existing=False,
    )
    for _ in range(100):
        st = manager.get_status()
        if st and st["status"] != "running":
            break
        time.sleep(0.02)

    final2 = manager.get_status()
    assert final2 is not None
    assert final2["skipped"] == 0
    assert final2["succeeded"] == 2
    assert called == ["img_1.jpg", "img_2.jpg"]
