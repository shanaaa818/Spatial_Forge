"""Open-vocabulary Grounding DINO boxes, with stable instance identifiers."""
from ..core import Reject, box, iou


class Detect:
    def __init__(self, context, options):
        self.provider = context.provider
        self.duplicate_iou = context.settings["duplicate_box_iou"]

    def __call__(self, row):
        found = self.provider.detect(row["image"], row["categories"])
        found.sort(key=lambda a: (-float(a.get("confidence", 0)), str(a["category"]), tuple(a["bbox"])))
        annotations = []
        for detected in found:
            try:
                detected["bbox"] = box(detected["bbox"])
            except Reject:
                continue
            if any(a["category"] == detected["category"] and iou(a["bbox"], detected["bbox"]) >= self.duplicate_iou for a in annotations):
                continue
            annotations.append(dict(detected, id=f"{row['id']}:object:{len(annotations)}"))
        if not annotations:
            raise Reject("no_detections")
        row["annotations"] = annotations
        return [row]
