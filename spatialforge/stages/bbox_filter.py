"""Paper box thresholds and category subsampling without corrupting counts."""
from ..core import Reject, clip_box, rng


class BBoxFilter:
    def __init__(self, context, options):
        self.settings = dict(context.settings, **options)
        self.seed = context.seed

    def __call__(self, row):
        width, height = row["meta"]["width"], row["meta"]["height"]
        kept = []
        incomplete_categories = set()
        frequent = set(self.settings["frequent_categories"])
        for ann in row["annotations"]:
            try:
                bb = clip_box(ann["bbox"], width, height)
            except Reject:
                incomplete_categories.add(str(ann.get("category", "")).strip().lower())
                continue
            w, h = bb[2]-bb[0], bb[3]-bb[1]
            if w*h < self.settings["bbox_min_area"]:
                incomplete_categories.add(str(ann["category"]).strip().lower())
                continue
            if not self.settings["bbox_min_aspect"] <= w/h <= self.settings["bbox_max_aspect"]:
                incomplete_categories.add(str(ann["category"]).strip().lower())
                continue
            category = str(ann["category"]).strip().lower()
            # Select image/category groups together. Counting still sees every retained
            # instance in a selected group, rather than randomly losing 90% of its boxes.
            selected = category not in frequent or rng(self.seed, row["id"], category, "category").random() < self.settings["category_keep_ratio"]
            kept.append(dict(ann, bbox=bb, category=category, eligible=selected))
        if not any(a["eligible"] for a in kept):
            raise Reject("no_eligible_boxes")
        row["annotations"] = kept
        row["count_incomplete_categories"] = sorted(incomplete_categories)
        return [row]
