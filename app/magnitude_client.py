"""OpenAI-compatible client for local Magnitude vision-language inference."""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from app.detection_parser import build_detection_prompt, parse_detections_to_boxes
from app.yolo import YoloBox

DEFAULT_MAGNITUDE_URL = "http://127.0.0.1:10100/inference/v1"
MAX_IMAGE_EDGE = 1024
RETRYABLE_HTTP_CODES = {429, 502, 503, 504}
RETRY_BACKOFF_SECONDS = (2.0, 4.0, 8.0, 15.0, 20.0)


class MagnitudeError(RuntimeError):
    """Raised when a Magnitude API call fails."""


def normalize_base_url(base_url: str) -> str:
    """Normalize a Magnitude endpoint URL, defaulting bare host:port to /inference/v1."""
    cleaned = (base_url or DEFAULT_MAGNITUDE_URL).strip().rstrip("/")
    if not cleaned:
        return DEFAULT_MAGNITUDE_URL
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"http://{cleaned}"
    scheme_sep = cleaned.find("://")
    after_scheme = cleaned[scheme_sep + 3 :]
    if "/" not in after_scheme:
        cleaned = f"{cleaned}/inference/v1"
    return cleaned


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    api_key: str = "",
    timeout: float = 15.0,
) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    raw = ""
    for attempt in range(len(RETRY_BACKOFF_SECONDS) + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            break
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:400]
            if exc.code in RETRYABLE_HTTP_CODES and attempt < len(RETRY_BACKOFF_SECONDS):
                time.sleep(RETRY_BACKOFF_SECONDS[attempt])
                continue
            raise MagnitudeError(f"HTTP {exc.code} from Magnitude: {body or exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise MagnitudeError(f"Cannot reach Magnitude at {url}: {exc.reason}") from exc
        except TimeoutError as exc:
            raise MagnitudeError(f"Request to Magnitude timed out after {timeout:.0f}s.") from exc

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise MagnitudeError(f"Non-JSON response from {url}: {raw[:200]}") from exc
    if not isinstance(parsed, dict):
        raise MagnitudeError(f"Unexpected response structure from {url}.")
    return parsed


def list_models(
    base_url: str, *, api_key: str = "", timeout: float = 8.0
) -> tuple[str, list[dict[str, Any]]]:
    """Query `/models` on Magnitude and return `(normalized_url, models)`."""
    normalized = normalize_base_url(base_url)
    data = _http_json(f"{normalized}/models", api_key=api_key, timeout=timeout)
    raw_models = data.get("data", [])
    if not isinstance(raw_models, list):
        raise MagnitudeError("Magnitude `/models` response did not contain a model list.")

    models: list[dict[str, Any]] = []
    for entry in raw_models:
        if not isinstance(entry, dict) or not entry.get("id"):
            continue
        arch = entry.get("architecture") or {}
        modalities = arch.get("input_modalities") if isinstance(arch, dict) else None
        supports_vision = True if not modalities else ("image" in modalities)
        supported_params = entry.get("supported_parameters") or []
        models.append(
            {
                "id": str(entry["id"]),
                "name": str(entry.get("name") or entry["id"]),
                "supports_vision": supports_vision,
                "supports_reasoning_effort": "reasoning_effort" in supported_params,
                "context_length": entry.get("context_length"),
            }
        )
    return normalized, models


def _encode_image_data_url(image_path: Path) -> tuple[str, int, int]:
    """Load, EXIF-orient, resize if large, and return `(data_url, width, height)`."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        orig_w, orig_h = img.size
        if max(orig_w, orig_h) > MAX_IMAGE_EDGE:
            img.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", orig_w, orig_h


def detect_objects_in_image(
    *,
    base_url: str,
    model: str,
    image_path: Path,
    classes: list[str],
    api_key: str = "",
    reasoning_effort: str = "none",
    timeout: float = 120.0,
) -> list[YoloBox]:
    """Run vision object detection on one image via Magnitude's chat-completions API."""
    normalized = normalize_base_url(base_url)
    data_url, img_w, img_h = _encode_image_data_url(image_path)
    prompt = build_detection_prompt(classes)

    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 2048,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a precise computer vision bounding-box annotator. "
                    "Respond with JSON only."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    try:
        resp = _http_json(
            f"{normalized}/chat/completions",
            method="POST",
            payload=payload,
            api_key=api_key,
            timeout=timeout,
        )
    except MagnitudeError as exc:
        if "HTTP 400" in str(exc):
            payload.pop("reasoning_effort", None)
            payload.pop("response_format", None)
            resp = _http_json(
                f"{normalized}/chat/completions",
                method="POST",
                payload=payload,
                api_key=api_key,
                timeout=timeout,
            )
        else:
            raise

    choices = resp.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return []
    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    return parse_detections_to_boxes(str(content), classes, img_w, img_h)
