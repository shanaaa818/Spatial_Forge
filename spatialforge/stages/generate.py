"""Six task families. Object IDs keep shuffled candidates and answers aligned."""
from __future__ import annotations

from itertools import combinations
import string

from ..core import Reject, clean_text, fmt_box, horizontal_side, normalize_box, rng, stable_seed
from .depth import consistent_order


def ranking_labels(ranked_ids, displayed_ids):
    if len(ranked_ids) != len(set(ranked_ids)) or set(ranked_ids) != set(displayed_ids) or len(ranked_ids) != len(displayed_ids):
        raise Reject("ranking_ids_must_be_a_permutation")
    labels = dict(zip(displayed_ids, string.ascii_uppercase))
    return [labels[object_id] for object_id in ranked_ids]


class Generate:
    def __init__(self, context, options):
        self.task = context.task
        self.seed = context.seed
        self.limit = int(options.get("max_qa_per_image", context.settings["max_qa_per_image"]))
        self.max_rank_objects = int(context.settings["max_rank_objects"])
        if not 2 <= self.max_rank_objects <= 26:
            raise ValueError("max_rank_objects must be in [2,26]")
        self.hint_fraction = context.settings["perspective_hint_fraction"]

    def base(self, row, question, answer, kind, objects, suffix, **metadata):
        return {
            "id": f"{row['id']}:{self.task}:{stable_seed(self.seed, suffix):016x}",
            "image_id": row["id"], "source": row.get("source"), "image": row["image"],
            "meta": row["meta"], "task": self.task, "question": question,
            "answer": answer, "answer_kind": kind,
            "objects": [{"id": a["id"], "category": a["category"], "bbox": a["bbox"],
                         "description": a.get("description", a["category"]),
                         **({"depth": a["depth"]} if "depth" in a else {})} for a in objects],
            "generation": metadata,
        }

    def __call__(self, row):
        objects = [a for a in row["annotations"] if a.get("eligible", True)]
        width, height = row["meta"]["width"], row["meta"]["height"]
        if not objects:
            raise Reject("no_eligible_objects")
        norm = {a["id"]: normalize_box(a["bbox"], width, height) for a in objects}
        ref = lambda a: f"{a.get('description', a['category'])} {fmt_box(norm[a['id']])}"
        result = []
        if self.task in ("grounding", "referring"):
            descriptions = [clean_text(a.get("description", "")) for a in objects]
            for ann, description in zip(objects, descriptions):
                if not description or descriptions.count(description) > 1:
                    continue  # A grounding description must uniquely identify one instance.
                if self.task == "grounding":
                    question = f"Locate {ann['description']}. Return its bounding box in normalized 0–1000 coordinates."
                    answer, kind = norm[ann["id"]], "bbox"
                else:
                    question = f"Describe the object inside {fmt_box(norm[ann['id']])}. Coordinates are normalized to 0–1000."
                    answer, kind = ann["description"], "text"
                result.append(self.base(row, question, answer, kind, [ann], ann["id"]))
        elif self.task == "counting":
            for category in sorted({a["category"] for a in objects}):
                if category in row.get("count_incomplete_categories", []):
                    continue  # Do not ask whole-image counts after dropping known instances.
                instances = [a for a in objects if a["category"] == category]
                question = f'How many objects of category "{category}" are visible in the image? Return an integer only.'
                result.append(self.base(row, question, len(instances), "integer", instances, category))
        elif self.task == "left_right":
            for first, second in combinations(objects, 2):
                side = horizontal_side(first["bbox"], second["bbox"])
                if side is None:
                    continue
                question = f"From the camera's perspective, is {ref(first)} to the left or right of {ref(second)}? Coordinates are normalized to 0–1000."
                result.append(self.base(row, question, side, "direction", [first, second], [first["id"], second["id"]]))
        elif self.task == "perspective":
            for human in objects:
                if not human.get("is_human") or not human.get("orientation_eligible") or human.get("facing") not in ("toward", "away"):
                    continue
                for target in objects:
                    if target["id"] == human["id"]:
                        continue
                    side = horizontal_side(target["bbox"], human["bbox"])
                    if side is None:
                        continue
                    if human["facing"] == "toward":
                        side = "right" if side == "left" else "left"
                    hint = rng(self.seed, row["id"], human["id"], target["id"], "hint").random() < self.hint_fraction
                    phrase = (f" This person is facing {human['facing']} the camera." if hint else "")
                    question = f"Imagine you are in the position and facing direction of {ref(human)}.{phrase} Is {ref(target)} on this person's left or right? Coordinates are normalized to 0–1000."
                    result.append(self.base(row, question, side, "direction", [human, target], [human["id"], target["id"]],
                                            explicit_orientation=hint, facing=human["facing"]))
        elif self.task == "near_far":
            valid = [a for a in objects if "depth" in a]
            # Build a mutually consistent group from each stable shuffled seed.
            # Every retained pair must agree, including pairs in the middle of a ranking.
            groups = set()
            candidates = sorted(valid, key=lambda a: a["id"])
            for anchor in candidates:
                rest = [a for a in candidates if a["id"] != anchor["id"]]
                rng(self.seed, row["id"], anchor["id"], "group").shuffle(rest)
                group = [anchor]
                for candidate in rest:
                    if all(consistent_order(candidate["depth"], a["depth"]) is not None for a in group):
                        group.append(candidate)
                    if len(group) >= self.max_rank_objects:
                        break
                if len(group) < 2:
                    continue
                key = tuple(sorted(a["id"] for a in group))
                if key in groups:
                    continue
                groups.add(key)
                group.sort(key=lambda a: a["depth"]["median"])
                for order in ("near_to_far", "far_to_near"):
                    ranked = group if order == "near_to_far" else list(reversed(group))
                    displayed = list(group)
                    rng(self.seed, row["id"], key, order, "display").shuffle(displayed)
                    labels = ranking_labels([a["id"] for a in ranked], [a["id"] for a in displayed])
                    choices = "; ".join(f"{label}: {ref(a)}" for label, a in zip(string.ascii_uppercase, displayed))
                    direction = "nearest to farthest" if order == "near_to_far" else "farthest to nearest"
                    question = f"Candidates: {choices}. Rank them from {direction} from the camera. Coordinates are normalized to 0–1000. Return only the ordered labels, separated by commas."
                    result.append(self.base(row, question, labels, "ranking", displayed, [key, order],
                                            order=order, displayed_ids=[a["id"] for a in displayed], ranked_ids=[a["id"] for a in ranked],
                                            listed_order_preserved=[a["id"] for a in displayed] == [a["id"] for a in ranked]))
        else:
            raise ValueError(f"Unsupported generation task: {self.task}")
        if not result:
            raise Reject("no_unambiguous_qa")
        rng(self.seed, row["id"], self.task, "select").shuffle(result)
        if self.limit > 0:
            result = result[:self.limit]
        return result
