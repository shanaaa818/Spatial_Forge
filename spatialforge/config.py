"""YAML settings inherit via extends; pipelines remain explicit in task files."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml


def merge(base: dict, update: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in update.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else copy.deepcopy(value)
    return result


def expand(value):
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, list):
        return [expand(item) for item in value]
    if isinstance(value, dict):
        return {key: expand(item) for key, item in value.items()}
    return value


def load_config(path: Path, seen=None) -> dict:
    path = path.resolve()
    seen = set() if seen is None else seen
    if path in seen:
        raise ValueError(f"Cyclic config inheritance: {path}")
    seen.add(path)
    with path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping: {path}")
    parent = cfg.pop("extends", None)
    result = merge(load_config(path.parent / parent, seen), cfg) if parent else cfg
    return expand(result)


def validate_config(cfg: dict, registry: dict):
    pipeline = cfg.get("pipeline")
    if not isinstance(pipeline, list) or not pipeline:
        raise ValueError("pipeline must be a nonempty list")
    seen = set()
    for entry in pipeline:
        if not isinstance(entry, dict) or entry.get("stage") not in registry:
            raise ValueError(f"Unknown or invalid pipeline stage: {entry}")
        name = entry.get("name", entry["stage"])
        if not isinstance(name, str) or not name.replace("_", "").isalnum() or name in seen:
            raise ValueError(f"Stage names must be unique simple identifiers: {name}")
        seen.add(name)
    if cfg.get("task") not in ("grounding", "referring", "counting", "near_far", "left_right", "perspective", "preprocess"):
        raise ValueError("Unsupported task")
    if not 0 <= cfg["settings"]["category_keep_ratio"] <= 1:
        raise ValueError("category_keep_ratio must be in [0, 1]")
    if not 0 <= cfg["settings"]["iou_threshold"] <= 1:
        raise ValueError("iou_threshold must be in [0, 1]")
    if not 0 <= cfg["settings"]["perspective_hint_fraction"] <= 1:
        raise ValueError("perspective_hint_fraction must be in [0, 1]")
    if cfg["settings"]["bbox_min_area"] <= 0:
        raise ValueError("bbox_min_area must be positive")
    if not 0 < cfg["settings"]["bbox_min_aspect"] <= cfg["settings"]["bbox_max_aspect"]:
        raise ValueError("Invalid bbox aspect limits")


def config_digest(cfg: dict) -> str:
    import hashlib
    import json
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
