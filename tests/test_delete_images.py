"""Tests for single-image delete and batch-delete endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.server import create_app


def _make_dataset(root: Path) -> Path:
    ds_dir = root / "clean_ds"
    for split in ("train", "valid"):
        (ds_dir / split / "images").mkdir(parents=True)
        (ds_dir / split / "labels").mkdir(parents=True)
    (ds_dir / "data.yaml").write_text(
        "train: train/images\nval: valid/images\nnc: 1\nnames: ['person']\n",
        encoding="utf-8",
    )
    for split, names in (("train", ["a.jpg", "b.jpg"]), ("valid", ["c.jpg"])):
        for name in names:
            Image.new("RGB", (64, 64), color=(10, 20, 30)).save(
                ds_dir / split / "images" / name, format="JPEG"
            )
            (ds_dir / split / "labels" / f"{Path(name).stem}.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )
    return ds_dir


def test_single_delete_removes_image_label_and_tags(tmp_path: Path) -> None:
    ds_dir = _make_dataset(tmp_path)
    client = TestClient(create_app(tmp_path))

    # Add a tag first to verify tag cleanup
    tag_resp = client.put(
        "/api/datasets/clean_ds/splits/train/images/a.jpg/tags",
        json={"tags": ["blurry"]},
    )
    assert tag_resp.status_code == 200

    del_resp = client.delete("/api/datasets/clean_ds/splits/train/images/a.jpg")
    assert del_resp.status_code == 200
    assert del_resp.json() == {
        "deleted": True,
        "split": "train",
        "filename": "a.jpg",
        "label_deleted": True,
    }
    assert not (ds_dir / "train" / "images" / "a.jpg").exists()
    assert not (ds_dir / "train" / "labels" / "a.txt").exists()

    # Deleting again returns 404
    assert client.delete("/api/datasets/clean_ds/splits/train/images/a.jpg").status_code == 404


def test_batch_delete_removes_multiple_across_splits(tmp_path: Path) -> None:
    ds_dir = _make_dataset(tmp_path)
    client = TestClient(create_app(tmp_path))

    resp = client.post(
        "/api/datasets/clean_ds/images/batch-delete",
        json={
            "items": [
                {"split": "train", "filename": "a.jpg"},
                {"split": "valid", "filename": "c.jpg"},
                {"split": "train", "filename": "missing.jpg"},
            ]
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["deleted_count"] == 2
    assert len(body["not_found"]) == 1
    assert not (ds_dir / "train" / "images" / "a.jpg").exists()
    assert not (ds_dir / "train" / "labels" / "a.txt").exists()
    assert not (ds_dir / "valid" / "images" / "c.jpg").exists()
    assert not (ds_dir / "valid" / "labels" / "c.txt").exists()
    assert (ds_dir / "train" / "images" / "b.jpg").exists()
