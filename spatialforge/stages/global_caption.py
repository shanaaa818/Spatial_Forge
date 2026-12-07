"""Qwen3-VL-32B scene caption and open-vocabulary noun phrase extraction."""
from ..core import Reject

PROMPT = """Describe this real scene, including objects and spatial layout.
Return JSON {"caption": "a detailed scene description", "categories": ["noun phrase", ...]}.
List every distinct visible object category useful for spatial grounding; avoid duplicate synonyms.
Do not invent hidden objects. Category entries must be short noun phrases, not relations."""


class GlobalCaption:
    def __init__(self, context, options):
        self.provider = context.provider

    def __call__(self, row):
        result = self.provider.vlm("captioner", row["image"], PROMPT)
        categories = result.get("categories")
        if not isinstance(result.get("caption"), str) or not isinstance(categories, list):
            raise Reject("invalid_global_caption_schema")
        categories = list(dict.fromkeys(s.strip().lower() for s in categories if isinstance(s, str) and s.strip()))
        if not categories:
            raise Reject("no_object_categories")
        row.update(caption=result["caption"], categories=categories)
        return [row]
