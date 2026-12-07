"""Regression tests use explicit fake model adapters, never real model claims."""
import copy
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from spatialforge.config import load_config, validate_config
from spatialforge.core import Reject, horizontal_side, normalize_box, read_jsonl
from spatialforge.providers import Providers
from spatialforge.runner import run_pipeline
from spatialforge.stages import Context, REGISTRY
from spatialforge.stages.bbox_filter import BBoxFilter
from spatialforge.stages.depth import consistent_order, region_statistics
from spatialforge.stages.generate import Generate, ranking_labels
from spatialforge.stages.verify import Verify, canonical_answer
from spatialforge.stages.deduplicate import Deduplicate
from audit_dataset import audit

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("grounding", "referring", "counting", "near_far", "left_right", "perspective")
BOX_RE = re.compile(r"<box>\(([-\d.]+),([-\d.]+)\),\(([-\d.]+),([-\d.]+)\)</box>")


def example(image):
    return {"id": "fixture", "image": str(image), "source": "test_fixture", "meta": {"width": 800, "height": 600},
            "annotations": [
                {"id": "person", "category": "person", "description": "person in red", "bbox": [100, 100, 300, 400],
                 "is_human": True, "orientation_eligible": True, "facing": "toward", "depth": {"median": -800., "p90": -720.}},
                {"id": "chair", "category": "chair", "description": "blue chair", "bbox": [230, 130, 430, 330],
                 "is_human": False, "depth": {"median": -670., "p90": -590.}},
                {"id": "crate", "category": "crate", "description": "green crate", "bbox": [500, 150, 700, 350],
                 "is_human": False, "depth": {"median": -400., "p90": -320.}},
            ]}


class FakeProvider:
    """Ground truth fixture backend used only to test plumbing, not model accuracy."""
    def __init__(self, record):
        self.record = record
        self.requests = []

    def semantic(self, image, labels):
        return 0

    def detect(self, image, categories):
        return [{"category": a["category"], "bbox": a["bbox"], "confidence": .99} for a in self.record["annotations"]]

    def depth(self, image):
        return np.tile((1000-np.arange(800)).astype(np.float32), (600, 1))

    def vlm(self, role, image, prompt, crop=None):
        self.requests.append((role, prompt))
        annotations = self.record["annotations"]
        if role == "captioner":
            if '"categories"' in prompt:
                return {"caption": "A person and two objects indoors.", "categories": [a["category"] for a in annotations]}
            if crop:
                ann = next(a for a in annotations if list(crop) == a["bbox"])
                return {"description": ann["description"], "is_human": ann["is_human"]}
            if "BODY facing" in prompt:
                return {"facing": "toward", "confident": True}
            ann = next(a for a in annotations if a["description"] in prompt)
            return {"description": ann["description"]}
        if '"equivalent"' in prompt:
            return {"equivalent": True}
        if "Locate " in prompt:
            ann = next(a for a in annotations if a["description"] in prompt)
            return {"answer": normalize_box(ann["bbox"], 800, 600)}
        if "Describe the object inside" in prompt:
            coords = [float(v) for v in BOX_RE.search(prompt).groups()]
            ann = next(a for a in annotations if normalize_box(a["bbox"], 800, 600) == coords)
            return {"answer": ann["description"]}
        if "How many objects" in prompt:
            return {"answer": 1}
        if "Candidates:" in prompt:
            items = re.findall(r"([A-Z]): .*?<box>\(([-\d.]+),[-\d.]+\),\(([-\d.]+),[-\d.]+\)</box>", prompt)
            items.sort(key=lambda item: float(item[1])+float(item[2]), reverse="farthest to nearest" in prompt)
            return {"answer": [item[0] for item in items]}
        coords = [[float(v) for v in m.groups()] for m in BOX_RE.finditer(prompt)]
        if "Imagine you" in prompt:
            side = horizontal_side(coords[1], coords[0])
            side = "right" if side == "left" else "left"  # fixture human faces toward
        else:
            side = horizontal_side(coords[0], coords[1])
        return {"answer": side}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        image = self.path / "fixture.png"
        pixels = np.random.default_rng(42).integers(20, 235, (600, 800, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(image)
        self.record = example(image)

    def tearDown(self):
        self.tmp.cleanup()

    def context(self, task, provider=None):
        cfg = load_config(ROOT / "configs" / f"{task}.yaml")
        return Context(cfg, self.path, provider or FakeProvider(self.record))

    def test_all_yaml_configs_and_paper_constants(self):
        for task in TASKS:
            cfg = load_config(ROOT / "configs" / f"{task}.yaml")
            validate_config(cfg, REGISTRY)
            self.assertEqual(cfg["settings"]["iou_threshold"], .8)
            self.assertEqual(cfg["settings"]["bbox_min_area"], 10000)
            self.assertEqual(cfg["settings"]["perspective_hint_fraction"], .25)
            self.assertEqual(cfg["settings"]["category_keep_ratio"], .1)
            self.assertIn("235B", cfg["models"]["inspector"]["model"])

    def test_all_six_full_pipelines_and_resume(self):
        for task in TASKS:
            with self.subTest(task=task):
                cfg = load_config(ROOT / "configs" / f"{task}.yaml")
                source = self.path / f"{task}.jsonl"
                source.write_text(json.dumps({"id": "fixture", "image": self.record["image"]}) + "\n")
                out = self.path / task
                result = run_pipeline(cfg, source, out, provider=FakeProvider(self.record))
                rows = list(read_jsonl(result))
                self.assertGreater(len(rows), 0)
                self.assertTrue(all(r["type"] == task and r["audit"]["verification"]["passed"] for r in rows))
                self.assertTrue(all(r["messages"][1]["content"] for r in rows))
                resumed = run_pipeline(cfg, source, out, resume=True, provider=FakeProvider(self.record))
                self.assertEqual(result.read_bytes(), resumed.read_bytes())

    def test_resume_rejects_changed_input(self):
        cfg = load_config(ROOT / "configs" / "left_right.yaml")
        source = self.path / "prepared.jsonl"
        source.write_text(json.dumps(self.record) + "\n")
        out = self.path / "resume"
        run_pipeline(cfg, source, out, start_at="generate", provider=FakeProvider(self.record))
        source.write_text(source.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "Resume mismatch"):
            run_pipeline(cfg, source, out, resume=True, start_at="generate", provider=FakeProvider(self.record))

    def test_shuffled_labels_are_remapped(self):
        self.assertEqual(ranking_labels(["near", "mid", "far"], ["far", "mid", "near"]), ["C", "B", "A"])
        self.assertEqual(ranking_labels(["far", "mid", "near"], ["far", "mid", "near"]), ["A", "B", "C"])

    def test_all_generated_rankings_match_object_ids(self):
        gen = Generate(self.context("near_far"), {})
        rows = gen(copy.deepcopy(self.record))
        for row in rows:
            meta = row["generation"]
            self.assertEqual(row["answer"], ranking_labels(meta["ranked_ids"], meta["displayed_ids"]))
        self.assertTrue(any(r["answer"] != sorted(r["answer"]) for r in rows))

    def test_depth_conflicts_and_ties_are_excluded(self):
        self.assertIsNone(consistent_order({"median": 1, "p90": 4}, {"median": 2, "p90": 3}))
        self.assertIsNone(consistent_order({"median": 1, "p90": 2}, {"median": 1, "p90": 3}))
        record = copy.deepcopy(self.record)
        record["annotations"] = record["annotations"][:2]
        record["annotations"][1]["depth"] = {"median": -900, "p90": -100}
        with self.assertRaises(Reject):
            Generate(self.context("near_far"), {})(record)

    def test_depth_statistics_use_negative_raw_full_precision(self):
        raw = np.array([[1.234567, 2.0], [4.0, 10.0]], dtype=np.float32)
        result = region_statistics(raw, [0, 0, 2, 2])
        self.assertEqual(result["median"], float(np.median(-raw)))
        self.assertEqual(result["p90"], float(np.percentile(-raw, 90)))
        self.assertNotEqual(result["p90"], round(result["p90"], 2))

    def test_overlap_allowed_and_equal_centers_rejected(self):
        self.assertEqual(horizontal_side([0, 0, 200, 200], [100, 0, 300, 200]), "left")
        self.assertIsNone(horizontal_side([0, 0, 200, 200], [50, 0, 150, 200]))

    def test_direction_must_be_single_exact_enum(self):
        for invalid in ["left or right", "not left", "left.", ["left"], ""]:
            with self.subTest(invalid=invalid), self.assertRaises(Reject):
                canonical_answer(invalid, "direction")

    def test_ranking_must_include_all_labels_once(self):
        for invalid in [["A"], ["A", "A"], ["A", "C"]]:
            with self.assertRaises(Reject):
                canonical_answer(invalid, "ranking", ["A", "B"])

    def test_zero_area_and_rounding_collapse_rejected(self):
        for bb in [[10, 10, 10, 100], [100, 100, 101, 1000]]:
            with self.assertRaises(Reject):
                normalize_box(bb, 10000, 10000)

    def test_category_sampling_preserves_count_groups(self):
        context = self.context("counting")
        context.settings["frequent_categories"] = ["person"]
        context.settings["category_keep_ratio"] = 1.0
        record = copy.deepcopy(self.record)
        extra = copy.deepcopy(record["annotations"][0])
        extra["id"] = "person2"
        record["annotations"].append(extra)
        filtered = BBoxFilter(context, {})(record)[0]
        rows = Generate(context, {})(filtered)
        self.assertEqual(next(row["answer"] for row in rows if '"person"' in row["question"]), 2)

    def test_counting_excludes_category_with_filtered_instances(self):
        context = self.context("counting")
        record = copy.deepcopy(self.record)
        extra = copy.deepcopy(record["annotations"][0])
        extra.update(id="small_person", bbox=[10, 10, 20, 20])
        record["annotations"].append(extra)
        filtered = BBoxFilter(context, {})(record)[0]
        rows = Generate(context, {})(filtered)
        self.assertFalse(any('"person"' in row["question"] for row in rows))

    def test_phash_duplicates_are_rejected(self):
        stage = Deduplicate(self.context("grounding"), {})
        try:
            stage(copy.deepcopy(self.record))
            with self.assertRaisesRegex(Reject, "duplicate_image"):
                stage(dict(self.record, id="another_id"))
        finally:
            stage.close()

    def test_raw_depth_scores_above_65535_not_clipped(self):
        raw = np.array([[70.12345, 80.9999], [90.0, 100.0]], dtype=np.float32)
        self.assertLess(region_statistics(raw, [0, 0, 2, 2])["median"], -65.535)

    def test_audit_detects_wrong_rank_labels(self):
        cfg = load_config(ROOT / "configs" / "near_far.yaml")
        source = self.path / "prepared.jsonl"
        source.write_text(json.dumps(self.record) + "\n")
        result = run_pipeline(cfg, source, self.path / "audit_run", start_at="generate", provider=FakeProvider(self.record))
        self.assertEqual(audit([result])["errors"], {})
        rows = list(read_jsonl(result))
        rows[0]["messages"][1]["content"] = "WRONG"
        bad = self.path / "bad.jsonl"
        bad.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        self.assertEqual(audit([bad])["errors"]["incorrect_ranking_labels"], 1)

    def test_iou_threshold_rejects_bad_box(self):
        context = self.context("grounding")
        row = Generate(context, {})(copy.deepcopy(self.record))[0]
        context.provider.vlm = lambda *args, **kwargs: {"answer": [0, 0, 10, 10]}
        with self.assertRaisesRegex(Reject, "inspector_disagrees"):
            Verify(context, {})(row)

    def test_inspector_is_not_given_reference_answer(self):
        context = self.context("grounding")
        row = Generate(context, {})(copy.deepcopy(self.record))[0]
        Verify(context, {})(row)
        prompt = context.provider.requests[-1][1]
        self.assertNotIn(json.dumps(row["answer"]), prompt)

    def test_semantic_referring_equivalence(self):
        context = self.context("referring")
        row = Generate(context, {})(copy.deepcopy(self.record))[0]
        responses = iter([{"answer": "equivalent paraphrase"}, {"equivalent": True}])
        context.provider.vlm = lambda *a, **kw: next(responses)
        checked = Verify(context, {})(row)[0]
        self.assertEqual(checked["verification"]["method"], "semantic_equivalence")

    def test_duplicate_descriptions_not_merged_into_wrong_boxes(self):
        record = copy.deepcopy(self.record)
        for a in record["annotations"]:
            a["description"] = "an object"
        rows = Generate(self.context("left_right"), {})(record)
        self.assertGreater(len(rows), 0)
        for row in rows:
            self.assertEqual(len({a["id"] for a in row["objects"]}), 2)
        with self.assertRaises(Reject):
            Generate(self.context("grounding"), {})(record)

    def test_perspective_toward_flips_away_preserves(self):
        gen = Generate(self.context("perspective"), {})
        rows = gen(copy.deepcopy(self.record))
        self.assertTrue(all(r["answer"] == "left" for r in rows))
        away = copy.deepcopy(self.record)
        away["annotations"][0]["facing"] = "away"
        self.assertTrue(all(r["answer"] == "right" for r in gen(away)))

    def test_ambiguous_orientation_not_used(self):
        record = copy.deepcopy(self.record)
        record["annotations"][0]["orientation_eligible"] = False
        with self.assertRaises(Reject):
            Generate(self.context("perspective"), {})(record)

    def test_provider_http_schema_and_image_encoding(self):
        captured = {}
        class Response:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def read(self):
                return json.dumps({"choices": [{"message": {"content": '{"answer":"left"}'}}]}).encode()
        def urlopen(request, timeout):
            captured.update(json.loads(request.data))
            return Response()
        provider = Providers(load_config(ROOT / "configs" / "left_right.yaml")["models"])
        with patch("urllib.request.urlopen", side_effect=urlopen):
            self.assertEqual(provider.vlm("inspector", self.record["image"], "question"), {"answer": "left"})
        self.assertTrue(captured["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(captured["temperature"], 0.0)


if __name__ == "__main__":
    unittest.main()
