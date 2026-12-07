"""Raw float depth, D=-D_raw, whole-box median/P90; no quantization."""
from ..core import Reject, clip_box, stable_seed


def region_statistics(raw, bbox):
    import numpy as np
    height, width = raw.shape
    x1, y1, x2, y2 = clip_box(bbox, width, height)
    # Include every raster pixel intersecting the box. No erosion or trimmed mean.
    patch = raw[int(np.floor(y1)):int(np.ceil(y2)), int(np.floor(x1)):int(np.ceil(x2))]
    if patch.size == 0 or not np.isfinite(patch).all():
        raise Reject("invalid_depth_region")
    oriented = -patch.astype(np.float32, copy=False)
    return {"median": float(np.median(oriented)), "p90": float(np.percentile(oriented, 90))}


def consistent_order(first: dict, second: dict):
    """Return -1 (first nearer), +1 (first farther), or None (tie/conflict)."""
    med = first["median"] - second["median"]
    p90 = first["p90"] - second["p90"]
    if med < 0 and p90 < 0:
        return -1
    if med > 0 and p90 > 0:
        return 1
    return None


class Depth:
    def __init__(self, context, options):
        self.provider = context.provider
        self.directory = context.output_dir / "raw_depth"
        self.directory.mkdir(exist_ok=True)

    def __call__(self, row):
        import numpy as np
        raw = self.provider.depth(row["image"])
        height, width = row["meta"]["height"], row["meta"]["width"]
        if raw.shape != (height, width) or raw.dtype.kind != "f" or not np.isfinite(raw).all():
            raise Reject("invalid_raw_depth_map")
        raw = raw.astype(np.float32, copy=False)
        path = self.directory / f"{stable_seed(0, row['id'], row['image']):016x}.npy"
        np.save(path, raw, allow_pickle=False)
        for ann in row["annotations"]:
            if ann.get("eligible", True):
                ann["depth"] = region_statistics(raw, ann["bbox"])
        row["raw_depth_path"] = str(path.resolve())
        row["depth_convention"] = "oriented_score=-raw_relative_inverse_depth"
        return [row]
