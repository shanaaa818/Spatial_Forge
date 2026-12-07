# Implementation notes

This refactor uses a shared dictionary record schema, a common stage interface, and explicit YAML pipelines. It removes the dependency on the incomplete `spatial_dp` package entry point from the source archive. Legacy, debug, and unresolved-conflict modules are not included in the execution path.

## Module mapping

Paths in the implementation column are relative to `spatialforge/`.

| Source component | Current implementation |
|---|---|
| `common/record.py`, `clip_irl_filter.py` | `stages/image_filter.py`, `stages/semantic_filter.py` |
| `phash_dedup_filter.py` | `stages/deduplicate.py`; disk-backed streaming index |
| Global captioning and category extraction | `stages/global_caption.py` |
| `grounding_dino_gen.py` | `stages/detect.py`; stable instance IDs |
| `dino_bbox_filter_pro.py`, `category_filter.py` | `stages/bbox_filter.py`; area, aspect ratio, and category sampling |
| Region captioning | `stages/region_caption.py`; crop appearance and full-image spatial context |
| `depth_generation*.py` and region depth statistics | `stages/depth.py`; raw float32 `.npy`, negation, full-box median/P90 |
| Dual-metric classification and ranking | `stages/generate.py`; pairwise consistency and ID-based label mapping |
| Left/right and perspective modules | `stages/generate.py`, `stages/orientation.py` |
| VLM and IoU verification | `stages/verify.py`; configured 235B inspector, IoU 0.8, strict parsing |
| Training format converters | `stages/export.py`; unified SFT schema and positive-area validation |
| Pipeline orchestration | `runner.py` and `run_pipeline.py`; YAML-defined execution order |

## Correctness changes

- Remap answer labels through stable object IDs after candidate shuffling.
- Derive near-to-far and far-to-near answers from a single internal ordering.
- Reject invalid geometry rather than exporting zero boxes after missing image-dimension recovery.
- Exclude depth relations with conflicting median and P90 orderings.
- Require a single exact left/right label; ambiguous responses such as `left or right` are rejected.
- Process every eligible QA instead of taking only the first verified item.
- Use deterministic hash-derived seeds instead of Python's process-dependent `hash()`.
- Keep object identity separate from descriptions, which may be duplicated.
- Use consistent coordinate conventions, task names, stage names, and box formatting.
- Record configuration, thresholds, stage counts, rejection reasons, and file fingerprints for resumable execution.

## Scope and interpretation

- The historical 22.3% candidate-order preservation rate is a measured statistic, not a sampling target.
- This refactor does not claim exact reproduction of the historical 10M dataset.
- Unspecified engineering choices, including deduplication thresholds, detector thresholds, and example serving parallelism, are identified as defaults rather than manuscript constants.
- No training metrics, benchmark scores, or human annotation results are synthesized by this repository.

Real inference requires model weights and configured services. The automated tests validate geometry, data rules, and pipeline orchestration with explicit test adapters.
