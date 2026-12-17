"""Unit and API tests for the local YOLO dataset visualizer."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.server import create_app
from app.yolo import clamp_box, load_dataset, parse_class_names, parse_yolo_label_file


def _create_sample_dataset(tmp_path: Path) -> Path:
    ds_dir = tmp_path / "sample_yolo"
    for split in ("train", "valid"):
        (ds_dir / split / "images").mkdir(parents=True)
        (ds_dir / split / "labels").mkdir(parents=True)

    # Mimic Roboflow's broken relative paths and case-duplicate class names
    (ds_dir / "data.yaml").write_text(
        "train: ../train/images\n"
        "val: ../valid/images\n"
        "nc: 2\n"
        "names:\n"
        "  0: 'Umbrella'\n"
        "  1: 'umbrella'\n",
        encoding="utf-8",
    )

    img1 = ds_dir / "train" / "images" / "frame_01.jpg"
    Image.new("RGB", (640, 480), color=(40, 120, 200)).save(img1, format="JPEG")
    (ds_dir / "train" / "labels" / "frame_01.txt").write_text(
        "1 0.500000 0.500000 0.250000 0.400000\n",
        encoding="utf-8",
    )

    img2 = ds_dir / "valid" / "images" / "frame_02.png"
    Image.new("RGB", (320, 240), color=(200, 80, 40)).save(img2, format="PNG")
    # Leave frame_02 unlabeled to test unlabeled filtering
    return ds_dir


def test_parse_class_names_supports_list_and_dict() -> None:
    assert parse_class_names(["person", "wheel"]) == {0: "person", 1: "wheel"}
    assert parse_class_names({1: "umbrella", 0: "Umbrella"}) == {0: "Umbrella", 1: "umbrella"}


def test_load_dataset_resolves_roboflow_paths_and_flags_duplicates(tmp_path: Path) -> None:
    ds_dir = _create_sample_dataset(tmp_path)
    ds = load_dataset(ds_dir)
    assert set(ds.splits.keys()) == {"train", "valid"}
    assert ds.splits["train"].images_dir == (ds_dir / "train" / "images").resolve()
    assert any("Case-duplicate" in w for w in ds.warnings)
    assert any("escapes dataset folder" in w for w in ds.warnings)


def test_clamp_box_clamps_and_rejects_degenerate() -> None:
    clamped = clamp_box(0, cx=0.95, cy=0.5, w=0.3, h=0.2)
    assert 0.0 <= clamped.cx <= 1.0
    assert clamped.cx + clamped.w / 2 <= 1.000001
    assert clamped.w == pytest.approx(0.2, abs=1e-5)

    with pytest.raises(ValueError):
        clamp_box(0, cx=1.5, cy=0.5, w=0.1, h=0.2)


def test_parse_yolo_label_file_handles_malformed_lines(tmp_path: Path) -> None:
    lbl = tmp_path / "bad.txt"
    lbl.write_text("0 0.5 0.5 0.2 0.2\nbad line\n1 0.3 0.3\n", encoding="utf-8")
    boxes, warnings, _ = parse_yolo_label_file(lbl)
    assert len(boxes) == 1
    assert len(warnings) == 2


def test_api_gallery_meta_edit_tags_and_thumbs(tmp_path: Path) -> None:
    _create_sample_dataset(tmp_path)
    app = create_app(tmp_path)
    client = TestClient(app)

    # List datasets
    resp = client.get("/api/datasets")
    assert resp.status_code == 200
    datasets = resp.json()["datasets"]
    assert len(datasets) == 1
    assert datasets[0]["total_images"] == 2
    assert datasets[0]["unlabeled_images"] == 1

    # Filter unlabeled
    resp = client.get("/api/datasets/sample_yolo/images", params={"unlabeled": "true"})
    assert resp.status_code == 200
    items = resp.json()["items"]
    assert [i["filename"] for i in items] == ["frame_02.png"]

    # Fetch image meta
    resp = client.get("/api/datasets/sample_yolo/splits/train/images/frame_01.jpg/meta")
    assert resp.status_code == 200
    meta = resp.json()
    assert meta["width"] == 640
    assert meta["height"] == 480
    assert len(meta["boxes"]) == 1

    # Edit & save annotations atomically
    save_resp = client.put(
        "/api/datasets/sample_yolo/splits/train/images/frame_01.jpg/annotations",
        json={
            "boxes": [
                {"class_id": 0, "cx": 0.25, "cy": 0.25, "w": 0.2, "h": 0.3},
                {"class_id": 1, "cx": 0.75, "cy": 0.75, "w": 0.2, "h": 0.2},
            ]
        },
    )
    assert save_resp.status_code == 200
    assert save_resp.json()["box_count"] == 2
    disk_text = (tmp_path / "sample_yolo" / "train" / "labels" / "frame_01.txt").read_text(
        encoding="utf-8"
    )
    assert len(disk_text.strip().splitlines()) == 2
    assert disk_text.startswith("0 0.250000 0.250000 0.200000 0.300000")

    # Reject unknown class_id
    bad_cls = client.put(
        "/api/datasets/sample_yolo/splits/train/images/frame_01.jpg/annotations",
        json={"boxes": [{"class_id": 99, "cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.2}]},
    )
    assert bad_cls.status_code == 400

    # Save & filter by tags
    tag_resp = client.put(
        "/api/datasets/sample_yolo/splits/train/images/frame_01.jpg/tags",
        json={"tags": ["needs-fix", "needs-fix", "blurry"]},
    )
    assert tag_resp.status_code == 200
    assert tag_resp.json()["tags"] == ["blurry", "needs-fix"]

    filtered = client.get("/api/datasets/sample_yolo/images", params={"tag": "needs-fix"})
    assert [i["filename"] for i in filtered.json()["items"]] == ["frame_01.jpg"]

    # Thumbnail endpoint returns valid JPEG
    thumb = client.get("/api/datasets/sample_yolo/splits/train/images/frame_01.jpg/thumb?w=160")
    assert thumb.status_code == 200
    assert thumb.headers["content-type"] == "image/jpeg"
    assert len(thumb.content) > 100

    # Path traversal blocked
    traversal = client.get("/api/datasets/sample_yolo/splits/train/images/..%5C..%5Cdata.yaml/file")
    assert traversal.status_code in (400, 404)


def test_discover_datasets_finds_nested_and_skips_coco_dirs(tmp_path: Path) -> None:
    nested_parent = tmp_path / "collected_data"
    nested_parent.mkdir()
    _create_sample_dataset(nested_parent)

    # Create a COCO-style folder without data.yaml (must be skipped cleanly)
    (nested_parent / "coco2017" / "train2017").mkdir(parents=True)

    app = create_app(tmp_path)
    client = TestClient(app)
    resp = client.get("/api/datasets")
    assert resp.status_code == 200
    datasets = resp.json()["datasets"]
    assert len(datasets) == 1
    assert datasets[0]["id"] == "collected_data__sample_yolo"
    assert datasets[0]["name"] == "collected_data/sample_yolo"

    imgs = client.get("/api/datasets/collected_data__sample_yolo/images")
    assert imgs.status_code == 200
    assert imgs.json()["total"] == 2


def test_real_workspace_dataset_loads_readonly() -> None:
    datasets_root = Path(__file__).resolve().parent.parent / "datasets"
    if not (datasets_root / "umbrella_peron_v1i_yolo26" / "data.yaml").is_file():
        pytest.skip("Workspace dataset not present")
    app = create_app(datasets_root)
    client = TestClient(app)
    resp = client.get("/api/datasets")
    assert resp.status_code == 200
    ds = next(d for d in resp.json()["datasets"] if d["id"] == "umbrella_peron_v1i_yolo26")
    assert ds["total_images"] == 87
    assert any("Case-duplicate" in w for w in ds["warnings"])
