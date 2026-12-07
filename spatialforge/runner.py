"""Streaming stage runner with explicit checkpoints and per-stage rejection files."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import logging
from pathlib import Path
import time

from .config import config_digest, load_config, validate_config
from .core import Reject, load_record, read_jsonl, write_row
from .stages import Context, REGISTRY

LOG = logging.getLogger("spatialforge")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_manifest(config):
    # Never persist endpoint credentials in resolved configs or manifests.
    if isinstance(config, dict):
        return {key: ("<redacted>" if key in ("api_key", "token", "password") else safe_manifest(value)) for key, value in config.items()}
    if isinstance(config, list):
        return [safe_manifest(item) for item in config]
    return config


def run_pipeline(cfg, input_path: Path, output: Path, resume=False, start_at=None, provider=None):
    validate_config(cfg, REGISTRY)
    input_path, output = input_path.resolve(), output.resolve()
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f"Output is nonempty: {output}. Use a new directory or --resume.")
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = config_digest(cfg)
    context = Context(cfg, output, provider)
    pipeline = cfg["pipeline"]
    if start_at:
        names = [entry.get("name", entry["stage"]) for entry in pipeline]
        if start_at not in names:
            raise ValueError(f"Unknown start stage: {start_at}")
        pipeline = pipeline[names.index(start_at):]
    source_digest = sha256_file(input_path)
    manifest = {"config": safe_manifest(cfg), "config_sha256": fingerprint,
                "input": str(input_path), "input_sha256": source_digest,
                "start_at": start_at, "stages": []}
    source = input_path
    for index, entry in enumerate(pipeline):
        name = entry.get("name", entry["stage"])
        folder = output / f"{index:02d}_{name}"
        folder.mkdir(exist_ok=True)
        cleaned, rejected, marker = folder / "cleaned.jsonl", folder / "rejected.jsonl", folder / "done.json"
        identity = {"config_sha256": fingerprint, "source_sha256": source_digest, "stage": name}
        if resume and marker.exists():
            saved = json.loads(marker.read_text())
            if any(saved.get(key) != val for key, val in identity.items()) or not cleaned.exists():
                raise ValueError(f"Resume mismatch at {name}; use a new output directory")
            if sha256_file(cleaned) != saved["output_sha256"]:
                raise ValueError(f"Checkpoint was modified: {cleaned}")
            manifest["stages"].append(saved)
            source, source_digest = cleaned, saved["output_sha256"]
            LOG.info("Resumed %s (%s records)", name, saved["outputs"])
            continue
        # A previous failed attempt cannot retain a completion marker.
        marker.unlink(missing_ok=True)
        stage = REGISTRY[entry["stage"]](context, entry.get("options", {}))
        counts, reasons = Counter(), Counter()
        started = time.monotonic()
        try:
            with cleaned.open("w", encoding="utf-8") as good, rejected.open("w", encoding="utf-8") as bad:
                for original in read_jsonl(source):
                    counts["inputs"] += 1
                    try:
                        row = load_record(original, input_path.parent) if index == 0 else original
                        outputs = stage(row)
                        if not outputs:
                            raise Reject("empty_stage_output")
                        for result in outputs:
                            write_row(good, result)
                            counts["outputs"] += 1
                    except Reject as exc:
                        reasons[str(exc)] += 1
                        counts["rejected"] += 1
                        write_row(bad, {"stage": name, "reason": str(exc), "record": original})
                    if counts["inputs"] % 1000 == 0:
                        LOG.info("%s: input=%d output=%d rejected=%d", name, counts["inputs"], counts["outputs"], counts["rejected"])
        finally:
            if hasattr(stage, "close"):
                stage.close()
            if hasattr(context.provider, "release"):
                context.provider.release()
        saved = dict(identity, inputs=counts["inputs"], outputs=counts["outputs"], rejected=counts["rejected"],
                     reasons=dict(reasons), seconds=round(time.monotonic()-started, 3), output_sha256=sha256_file(cleaned))
        marker.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n")
        manifest["stages"].append(saved)
        LOG.info("%s: %d → %d, rejected %d", name, counts["inputs"], counts["outputs"], counts["rejected"])
        source, source_digest = cleaned, saved["output_sha256"]
    manifest["result"] = str(source)
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    # A small pointer file avoids duplicating a potentially large final JSONL.
    (output / "RESULT.txt").write_text(str(source) + "\n")
    return source


def main():
    parser = argparse.ArgumentParser(description="Run a SpatialForge YAML pipeline")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--start-at", help="Start at this named stage using already prepared input")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and show stages; no models or network")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    validate_config(cfg, REGISTRY)
    if args.dry_run:
        print(json.dumps(safe_manifest(cfg), ensure_ascii=False, indent=2))
        return
    if args.input is None or args.output is None:
        parser.error("--input and --output are required unless --dry-run")
    result = run_pipeline(cfg, args.input, args.output, args.resume, args.start_at)
    print(result)
