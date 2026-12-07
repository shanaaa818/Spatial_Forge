"""Image decoding and low-level quality checks."""
from ..core import Reject


class ImageFilter:
    def __init__(self, context, options):
        self.cfg = dict(context.settings["image_quality"], **options)

    def __call__(self, row):
        import numpy as np
        from PIL import Image
        try:
            with Image.open(row["image"]) as source:
                picture = source.convert("L")
                width, height = picture.size
                gray = np.asarray(picture, dtype=np.float32)
        except (OSError, ValueError) as exc:
            raise Reject("image_unreadable") from exc
        if min(width, height) < self.cfg["min_short_side"]:
            raise Reject("image_too_small")
        if not self.cfg["min_aspect"] <= width / height <= self.cfg["max_aspect"]:
            raise Reject("image_extreme_aspect")
        laplacian = -4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
        sharpness = float(laplacian.var())
        if sharpness < self.cfg["laplacian_variance_min"]:
            raise Reject("image_blurred")
        tail = self.cfg["exposure_tail_bins"]
        if float((gray < tail).mean()) > self.cfg["underexposed_ratio_max"]:
            raise Reject("image_underexposed")
        if float((gray >= 256-tail).mean()) > self.cfg["overexposed_ratio_max"]:
            raise Reject("image_overexposed")
        row["meta"] = dict(row.get("meta", {}), width=width, height=height)
        row["quality"] = {"laplacian_variance": sharpness}
        return [row]
