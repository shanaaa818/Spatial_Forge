"""Explicit categorical confidence gate; no invented numeric confidence cutoff."""
from ..core import fmt_box, normalize_box


class Orientation:
    def __init__(self, context, options):
        self.provider = context.provider

    def __call__(self, row):
        width, height = row["meta"]["width"], row["meta"]["height"]
        for ann in row["annotations"]:
            if not ann.get("eligible", True) or not ann.get("is_human", False):
                continue
            target = fmt_box(normalize_box(ann["bbox"], width, height))
            result = self.provider.vlm("captioner", row["image"],
                f"Inspect the human at {target}; coordinates are normalized to 0–1000. "
                "Classify BODY facing direction relative to the camera. toward=clear front view; "
                "away=clear back view; side=profile; oblique=three-quarter view; unknown=ambiguous. "
                "Do not force a binary answer when the pose is uncertain. "
                'Return JSON {"facing": "toward|away|side|oblique|unknown", "confident": true or false}.')
            facing = result.get("facing")
            ann["orientation_eligible"] = facing in ("toward", "away") and result.get("confident") is True
            ann["facing"] = facing if ann["orientation_eligible"] else "unknown"
        return [row]
