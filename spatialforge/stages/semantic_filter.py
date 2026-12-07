"""CLIP real-scene filtering, matching the original semantic anchors."""
from ..core import Reject

LABELS = ["a photo of an indoor scene", "a photo of an outdoor scene",
          "an asset displayed in front of a white background",
          "a screenshot of a graphics user interface", "a textual document"]


class SemanticFilter:
    def __init__(self, context, options):
        self.provider = context.provider

    def __call__(self, row):
        label = self.provider.semantic(row["image"], LABELS)
        if label not in (0, 1):
            raise Reject("nonphysical_scene")
        row["scene_type"] = "indoor" if label == 0 else "outdoor"
        return [row]
