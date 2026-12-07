"""Shared geometry, JSONL schema and deterministic randomness (no model imports)."""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any


class Reject(ValueError):
    """An individual sample is ineligible, rather than a failed model service."""


def stable_seed(seed: int, *parts: Any) -> int:
    payload = json.dumps([seed, *parts], sort_keys=True, ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")


def rng(seed: int, *parts: Any) -> random.Random:
    return random.Random(stable_seed(seed, *parts))


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield value


def write_row(stream, row: dict):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def box(value) -> list[float]:
    if isinstance(value, dict):
        value = [value.get(k) for k in ("xmin", "ymin", "xmax", "ymax")]
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise Reject("bbox_must_have_four_coordinates")
    try:
        result = [float(x) for x in value]
    except (TypeError, ValueError) as exc:
        raise Reject("bbox_coordinates_must_be_numeric") from exc
    if not all(math.isfinite(x) for x in result):
        raise Reject("bbox_coordinates_must_be_finite")
    if result[2] <= result[0] or result[3] <= result[1]:
        raise Reject("bbox_nonpositive_area")
    return result


def clip_box(value, width: int, height: int) -> list[float]:
    b = box(value)
    return box([max(0, min(width, b[0])), max(0, min(height, b[1])),
                max(0, min(width, b[2])), max(0, min(height, b[3]))])


def normalize_box(value, width: int, height: int) -> list[int]:
    if width <= 0 or height <= 0:
        raise Reject("invalid_image_dimensions")
    b = clip_box(value, width, height)
    normalized = [round(v / scale * 1000) for v, scale in zip(b, [width, height, width, height])]
    box(normalized)  # Rounding can collapse a valid pixel box. Reject it.
    return normalized


def iou(a, b) -> float:
    a, b = box(a), box(b)
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union


def horizontal_side(target, reference) -> str | None:
    target, reference = box(target), box(reference)
    delta = (target[0]+target[2]) - (reference[0]+reference[2])
    return "left" if delta < 0 else "right" if delta > 0 else None


def fmt_box(value) -> str:
    x1, y1, x2, y2 = value
    return f"<box>({x1},{y1}),({x2},{y2})</box>"


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().casefold())


def parse_json_response(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise Reject("model_response_not_json") from exc
    if not isinstance(value, dict):
        raise Reject("model_response_not_object")
    return value


def load_record(record: dict, input_dir: Path) -> dict:
    record = dict(record)
    image = record.get("image") or record.get("img_path") or (record.get("images") or [None])[0]
    if not isinstance(image, str):
        raise Reject("missing_image_path")
    path = Path(image).expanduser()
    if not path.is_absolute():
        path = input_dir / path
    path = path.resolve()
    record["image"] = str(path)
    record["id"] = str(record.get("id") or hashlib.sha256(str(path).encode()).hexdigest()[:20])
    annotations = []
    ids = set()
    for index, ann in enumerate(record.get("annotations", [])):
        ann = dict(ann)
        # Assign identity independently of captions, which need not be unique.
        ann["id"] = str(ann.get("id") or f"{record['id']}:object:{index}")
        if ann["id"] in ids:
            raise Reject("duplicate_object_id")
        ids.add(ann["id"])
        if "bbox" in ann:
            ann["bbox"] = box(ann["bbox"])
        extra = ann.get("extra") or {}
        for key in ("description", "facing", "is_human"):
            if key not in ann and key in extra:
                ann[key] = extra[key]
        annotations.append(ann)
    record["annotations"] = annotations
    return record
