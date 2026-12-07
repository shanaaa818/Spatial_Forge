"""Crop-conditioned appearance descriptions plus full-image spatial context."""
from ..core import Reject, fmt_box, normalize_box


class RegionCaption:
    def __init__(self, context, options):
        self.provider = context.provider

    def __call__(self, row):
        width, height = row["meta"]["width"], row["meta"]["height"]
        retained = []
        incomplete_categories = set(row.get("count_incomplete_categories", []))
        for ann in row["annotations"]:
            if not ann.get("eligible", True):
                retained.append(ann)
                continue
            appearance = self.provider.vlm("captioner", row["image"],
                f"Describe the visible {ann['category']} in this crop, its appearance and attributes. "
                'Return JSON {"description": "a concise identifying noun phrase", "is_human": true or false}. '
                "Do not infer left/right from crop coordinates.", crop=ann["bbox"])
            description = appearance.get("description")
            if not isinstance(description, str) or not description.strip() or type(appearance.get("is_human")) is not bool:
                incomplete_categories.add(ann["category"])
                continue
            norm = normalize_box(ann["bbox"], width, height)
            spatial = self.provider.vlm("captioner", row["image"],
                f"Identify only the target at {fmt_box(norm)} (coordinates normalized to 0–1000). "
                f"Crop appearance: {description}. Add visible spatial context to disambiguate this target. "
                'Return JSON {"description": "one identifying description"}.')
            if not isinstance(spatial.get("description"), str) or not spatial["description"].strip():
                incomplete_categories.add(ann["category"])
                continue
            retained.append(dict(ann, description=spatial["description"].strip(), is_human=appearance["is_human"]))
        if not any(a.get("eligible", True) and a.get("description") for a in retained):
            raise Reject("no_valid_region_captions")
        row["annotations"] = retained
        row["count_incomplete_categories"] = sorted(incomplete_categories)
        return [row]
