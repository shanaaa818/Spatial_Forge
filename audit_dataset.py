#!/usr/bin/env python3
"""Audit final exported JSONL; report actual counts, never target claims."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sqlite3
import tempfile

from spatialforge.core import Reject, box, normalize_box, read_jsonl
from spatialforge.stages.generate import ranking_labels

BOX_RE = re.compile(r"<box>\(([-\d.]+),([-\d.]+)\),\(([-\d.]+),([-\d.]+)\)</box>")


def audit(paths):
    counts, errors, sources, directions = Counter(), Counter(), Counter(), Counter()
    hints = preserved = rankings = perspective = duplicates = 0
    with tempfile.TemporaryDirectory(prefix="spatialforge-audit-") as temp:
        db = sqlite3.connect(Path(temp) / "ids.sqlite")
        db.execute("CREATE TABLE ids(id TEXT PRIMARY KEY)")
        db.execute("CREATE TABLE images(path TEXT PRIMARY KEY)")
        for path in paths:
            for row in read_jsonl(Path(path)):
                task = row.get("type", "unknown")
                counts[task] += 1
                sources[str(row.get("source"))] += 1
                try:
                    db.execute("INSERT INTO ids VALUES (?)", (row["id"],))
                except sqlite3.IntegrityError:
                    duplicates += 1
                image = (row.get("images") or [None])[0]
                if image:
                    db.execute("INSERT OR IGNORE INTO images VALUES (?)", (image,))
                metadata = row.get("audit", {})
                if metadata.get("verification", {}).get("passed") is not True:
                    errors["unverified"] += 1
                try:
                    width, height = row["meta"]["width"], row["meta"]["height"]
                    for obj in metadata["objects"]:
                        normalize_box(obj["bbox"], width, height)
                    for message in row["messages"]:
                        for match in BOX_RE.finditer(message["content"]):
                            coords = box([float(v) for v in match.groups()])
                            if any(v < 0 or v > 1000 for v in coords):
                                raise Reject("normalized_box_out_of_range")
                except (KeyError, TypeError, Reject) as exc:
                    errors[f"geometry_or_schema:{exc}"] += 1
                generation = metadata.get("generation", {})
                if task == "near_far":
                    rankings += 1
                    displayed, ranked = generation.get("displayed_ids", []), generation.get("ranked_ids", [])
                    preserved += displayed == ranked
                    try:
                        if not ranked:
                            raise Reject("missing_rank_metadata")
                        expected = ", ".join(ranking_labels(ranked, displayed))
                        if row["messages"][1]["content"] != expected:
                            errors["incorrect_ranking_labels"] += 1
                    except (Reject, KeyError, IndexError):
                        errors["invalid_ranking_metadata"] += 1
                if task == "perspective":
                    perspective += 1
                    hints += generation.get("explicit_orientation") is True
                    directions[row["messages"][1]["content"]] += 1
        unique_images = db.execute("SELECT COUNT(*) FROM images").fetchone()[0]
        db.close()
    return {"qa_counts": dict(counts), "unique_images": unique_images, "source_counts": dict(sources),
            "duplicate_qa_ids": duplicates, "errors": dict(errors),
            "ranking_listed_order_preserved_fraction": preserved / rankings if rankings else None,
            "perspective_explicit_orientation_fraction": hints / perspective if perspective else None,
            "perspective_answer_counts": dict(directions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.inputs)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)
    if result["errors"] or result["duplicate_qa_ids"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
