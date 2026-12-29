"""Prompt builder and JSON-to-YOLO bounding-box parser for VLM object detection."""

from __future__ import annotations

import json
import re
from typing import Any

from app.yolo import YoloBox, clamp_box

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

PERSON_PRIORITY: tuple[str, ...] = (
    "wheelchair",
    "fallen_person",
    "person",
)
AID_CLASSES: tuple[str, ...] = (
    "white_cane",
    "cane",
    "crutches",
    "walker",
    "stroller",
    "guide_dog",
    "umbrella",
)


def build_detection_prompt(classes: list[str]) -> str:
    """Build a strict JSON object-detection prompt for the target YOLO classes."""
    class_list = ", ".join(classes)
    class_set = set(classes)
    rules: list[str] = []

    active_body_classes = [c for c in PERSON_PRIORITY if c in class_set]
    if len(active_body_classes) > 1:
        priority_chain = " > ".join(active_body_classes)
        rules.append(
            f"- Assign EXACTLY ONE body class per individual using priority "
            f"({priority_chain}). Never output two body-class boxes for the same person."
        )

    if "person" in class_set:
        rules.append(
            "- Label every standing/walking pedestrian as 'person' (head to feet), even if "
            "holding a cane/crutch. For an open umbrella hiding >50% of the body, extend "
            "'person' from the top of the canopy down to the feet."
        )
    if "wheelchair" in class_set:
        rules.append(
            "- Label 'wheelchair' tightly around the wheelchair and seated user together "
            "(label any person pushing from behind as a separate 'person')."
        )
    if "fallen_person" in class_set:
        rules.append("- Label 'fallen_person' tightly around any person lying on the ground.")

    aid_classes = [c for c in AID_CLASSES if c in class_set]
    if aid_classes:
        joined = ", ".join(f"'{c}'" for c in aid_classes)
        rules.append(f"- Label {joined} tightly around the object/animal itself.")

    rules.append("- Ignore objects not in the list.")

    rules_block = "\n".join(rules)
    return (
        "Detect all visible objects from this exact class list:\n"
        f"[{class_list}]\n\n"
        f"Labeling rules:\n{rules_block}\n\n"
        "Return ONLY valid JSON with no markdown or commentary:\n"
        '{"detections": [{"label": "<class>", "bbox": [xmin, ymin, xmax, ymax], '
        '"confidence": 0.9}]}\n'
        "Use integer coordinates normalized to 0..1000 where [0, 0] is top-left "
        "and [1000, 1000] is bottom-right. "
        'If nothing is found, return {"detections": []}.'
    )


def _extract_json_payload(text: str) -> Any:
    cleaned = _THINK_RE.sub("", text or "").strip()
    fence = _FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Scan for all valid JSON objects/arrays (handles models emitting two JSON blocks
    # back-to-back or adding commentary before/after JSON).
    decoder = json.JSONDecoder()
    candidates: list[Any] = []
    idx = 0
    length = len(cleaned)
    while idx < length:
        ch = cleaned[idx]
        if ch in "{[":
            try:
                obj, end = decoder.raw_decode(cleaned, idx)
                candidates.append(obj)
                idx = end
                continue
            except json.JSONDecodeError:
                pass
        idx += 1

    if not candidates:
        return {"detections": []}

    for cand in candidates:
        if isinstance(cand, dict) and any(
            k in cand for k in ("detections", "objects", "boxes")
        ):
            return cand
    for cand in candidates:
        if isinstance(cand, list) and cand:
            return cand
    return candidates[0]


def _normalize_label_key(label: str) -> str:
    return re.sub(r"[\s\-]+", "_", label.strip().lower())


def _box_intersection(a: YoloBox, b: YoloBox) -> float:
    ax1, ay1, ax2, ay2 = a.cx - a.w / 2, a.cy - a.h / 2, a.cx + a.w / 2, a.cy + a.h / 2
    bx1, by1, bx2, by2 = b.cx - b.w / 2, b.cy - b.h / 2, b.cx + b.w / 2, b.cy + b.h / 2
    return max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))


def _box_iou(a: YoloBox, b: YoloBox) -> float:
    inter = _box_intersection(a, b)
    if inter <= 0.0:
        return 0.0
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0.0 else 0.0


def _box_containment(inner: YoloBox, outer: YoloBox) -> float:
    area = inner.w * inner.h
    return _box_intersection(inner, outer) / area if area > 0.0 else 0.0


def _box_union(a: YoloBox, b: YoloBox, class_id: int) -> YoloBox:
    x1 = min(a.cx - a.w / 2, b.cx - b.w / 2)
    y1 = min(a.cy - a.h / 2, b.cy - b.h / 2)
    x2 = max(a.cx + a.w / 2, b.cx + b.w / 2)
    y2 = max(a.cy + a.h / 2, b.cy + b.h / 2)
    w = x2 - x1
    h = y2 - y1
    return clamp_box(class_id, x1 + w / 2, y1 + h / 2, w, h)


def _dedupe_person_categories(
    boxes: list[YoloBox],
    classes: list[str],
    iou_threshold: float = 0.65,
    contain_threshold: float = 0.70,
) -> list[YoloBox]:
    """Enforce mutually exclusive body classes using `PERSON_PRIORITY`.

    Also merges/drops `person` boxes that are mostly contained inside a `wheelchair`
    box (seated-user duplicates) while preserving standing pushers.
    """
    priority_rank = {
        idx: PERSON_PRIORITY.index(name)
        for idx, name in enumerate(classes)
        if name in PERSON_PRIORITY
    }
    if len(priority_rank) < 2:
        return boxes

    wheelchair_id = classes.index("wheelchair") if "wheelchair" in classes else None
    person_id = classes.index("person") if "person" in classes else None

    person_boxes = [b for b in boxes if b.class_id in priority_rank]
    other_boxes = [b for b in boxes if b.class_id not in priority_rank]
    person_boxes.sort(key=lambda b: priority_rank[b.class_id])

    kept: list[YoloBox] = []
    for box in person_boxes:
        merged = False
        for i, prev in enumerate(kept):
            if _box_iou(box, prev) >= iou_threshold:
                merged = True
                break
            if (
                box.class_id == person_id
                and prev.class_id == wheelchair_id
                and _box_containment(box, prev) >= contain_threshold
            ):
                kept[i] = _box_union(prev, box, prev.class_id)
                merged = True
                break
        if not merged:
            kept.append(box)

    return kept + other_boxes


def parse_detections_to_boxes(
    raw_content: str,
    classes: list[str],
    image_width: int,
    image_height: int,
    min_confidence: float = 0.25,
) -> list[YoloBox]:
    """Parse VLM JSON detections into validated YOLO `YoloBox` objects."""
    parsed = _extract_json_payload(raw_content)
    if isinstance(parsed, dict):
        items = parsed.get("detections") or parsed.get("objects") or parsed.get("boxes") or []
    elif isinstance(parsed, list):
        items = parsed
    else:
        return []

    class_map = {_normalize_label_key(name): idx for idx, name in enumerate(classes)}
    boxes: list[YoloBox] = []

    for item in items:
        if not isinstance(item, dict):
            continue
        raw_label = str(item.get("label") or item.get("class") or item.get("name") or "")
        class_id = class_map.get(_normalize_label_key(raw_label))
        if class_id is None:
            continue

        conf = item.get("confidence", item.get("score", 1.0))
        try:
            if float(conf) < min_confidence:
                continue
        except (TypeError, ValueError):
            pass

        coords = item.get("bbox") or item.get("box_2d") or item.get("box")
        if not isinstance(coords, list) or len(coords) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(c) for c in coords)
        except (TypeError, ValueError):
            continue

        max_val = max(abs(x1), abs(y1), abs(x2), abs(y2))
        if max_val <= 1.05:
            nx1, ny1, nx2, ny2 = x1, y1, x2, y2
        elif max_val <= 1000.5:
            nx1, ny1, nx2, ny2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
        else:
            nx1 = x1 / max(image_width, 1)
            ny1 = y1 / max(image_height, 1)
            nx2 = x2 / max(image_width, 1)
            ny2 = y2 / max(image_height, 1)

        left, right = min(nx1, nx2), max(nx1, nx2)
        top, bottom = min(ny1, ny2), max(ny1, ny2)
        w = right - left
        h = bottom - top
        cx = left + w / 2.0
        cy = top + h / 2.0
        try:
            boxes.append(clamp_box(class_id, cx, cy, w, h))
        except ValueError:
            continue

    return _dedupe_person_categories(boxes, classes)
