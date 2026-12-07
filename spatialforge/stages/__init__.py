"""Stages load expensive inference libraries only when executed."""

from .image_filter import ImageFilter
from .deduplicate import Deduplicate
from .semantic_filter import SemanticFilter
from .global_caption import GlobalCaption
from .detect import Detect
from .bbox_filter import BBoxFilter
from .region_caption import RegionCaption
from .depth import Depth
from .orientation import Orientation
from .generate import Generate
from .verify import Verify
from .export import Export

REGISTRY = {
    "image_filter": ImageFilter, "deduplicate": Deduplicate,
    "semantic_filter": SemanticFilter, "global_caption": GlobalCaption,
    "detect": Detect, "bbox_filter": BBoxFilter, "region_caption": RegionCaption,
    "depth": Depth, "orientation": Orientation, "generate": Generate,
    "verify": Verify, "export": Export,
}


class Context:
    def __init__(self, config, output_dir, provider=None):
        from ..providers import Providers
        self.config = config
        self.settings = config["settings"]
        self.seed = int(config.get("seed", 42))
        self.task = config["task"]
        self.output_dir = output_dir
        self.provider = provider if provider is not None else Providers(config["models"])
