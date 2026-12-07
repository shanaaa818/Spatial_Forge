# Pipeline guide

A modular data synthesis pipeline for spatial reasoning from open-world images. Each processing stage is implemented in Python, and YAML files define the pipelines for six task families.

This implementation follows the method and detailed rules in the SpatialForge manuscript and supplement. It is a refactored implementation, not a byte-for-byte reproduction of the historical SpatialForge-10M generation code. See [implementation notes](../CHANGES.md) for implementation notes and [tests](../tests/test_pipeline.py) for local test results.

[Dataset on Hugging Face](https://huggingface.co/datasets/shana643/SpatialForge/tree/main/SpatialForge_relationship)

## Repository structure

```text
run_pipeline.py           Pipeline entry point
audit_dataset.py          Dataset statistics and validation
configs/
  common.yaml             Models, thresholds, and random seed
  grounding.yaml          Description-to-box grounding
  referring.yaml          Box-to-description referring
  counting.yaml           Object counting
  near_far.yaml           Depth ranking
  left_right.yaml         Camera-centric left/right relations
  perspective.yaml        Human-centric left/right relations
  preprocess.yaml         Reusable shared preprocessing
spatialforge/
  core.py                 Record schema, geometry, and randomness
  providers.py            CLIP, Grounding DINO, Depth Anything V2, and VLM adapters
  runner.py               Streaming execution, checkpoints, and rejection records
  stages/*.py             Individual processing stages
tests/test_pipeline.py    Regression and pipeline integration tests
examples/*.jsonl          Input schema examples; replace the image paths
```

Each task YAML contains a complete pipeline. Stage outputs become inputs to the next stage, and model dependencies are loaded only when needed.

## Method settings

| Component | Implementation |
|---|---|
| Captioning and human orientation | `Qwen/Qwen3-VL-32B-Instruct` |
| Independent quality inspector | `Qwen/Qwen3-VL-235B-A3B-Instruct` |
| Box verification | IoU between inspector prediction and pseudo-label reference must be at least 0.8 |
| Minimum box area | 10,000 pixels |
| Box aspect ratio | [1/3, 3] |
| Frequent categories | sky, tree, window, table, floor; image/category groups sampled with probability 0.1 |
| Depth representation | Raw float32 relative depth scores, stored as `.npy`; oriented scores use `D = -D_raw` |
| Region statistics | Full-box median and P90, without erosion, clipping, rounding, or additional gap thresholds |
| Depth consistency | Both statistics must give the same strict order for every pair in a ranking group |
| Camera-centric left/right | Strict horizontal box-center order; overlapping boxes are allowed |
| Human-centric relations | Confident toward/away orientations only; toward reverses left/right, away preserves it |
| Explicit orientation hints | Included with probability 0.25 using deterministic seeds |
| Candidate order | Random permutation with answer labels remapped through stable object IDs |
| Text verification | Strict direction, integer, and ranking comparison; exact or VLM-based semantic comparison for descriptions |
| Box validity | Positive area checked in pixel coordinates and again after normalization |

Left/right generation follows the supplement's explicit center-based definition. The reported 22.3% order-preservation rate is a historical dataset statistic, not a generation parameter. This implementation measures the resulting rate rather than forcing that percentage. The observed orientation-hint rate may also differ from 25% after finite sampling and quality filtering.

`configs/common.yaml` separates manuscript settings from engineering defaults. Image-quality thresholds, pHash distance, detector confidence thresholds, and per-image output limits are configurable defaults; they are not presented as fully specified historical experiment settings.

Frequent-category selection operates on complete image/category groups to avoid dropping individual instances before counting. If box or caption filtering removes a known instance of a category, whole-image counting questions for that category are skipped. Counts remain detector-derived pseudo-labels and require independent VLM verification.

## Installation

Use Python 3.10 or newer; Python 3.12 is recommended. Install a PyTorch build compatible with your GPU and CUDA environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For configuration checks and tests without model inference:

```bash
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

## Model services

The VLM adapter uses an OpenAI-compatible `/v1/chat/completions` endpoint. Start the captioner and inspector on suitable GPU hosts. For example, with a vLLM version that supports Qwen3-VL, in a separate serving environment:

```bash
# Adjust GPU allocation and parallelism to your hardware.
vllm serve Qwen/Qwen3-VL-32B-Instruct --port 8000 --tensor-parallel-size 4
vllm serve Qwen/Qwen3-VL-235B-A3B-Instruct --port 8001 --tensor-parallel-size 8
```

These parallelism values are examples, not hardware requirements or a memory-fit guarantee. The two services may run on different hosts. Set their `base_url`, model names, in `configs/common.yaml`. For authenticated endpoints, use a local, untracked config with `api_key: "${SPATIALFORGE_API_KEY}"` and export that environment variable; do not commit keys. The pipeline does not silently substitute a smaller model or simulated predictions.

CLIP, Grounding DINO, and Depth Anything V2 are loaded by local adapters. By default, model weights are obtained from their respective repositories. For offline use, configure local weights or populated model caches. The default device is `cuda`; it can be changed to `cpu` where supported.

Real model inference must be validated in the target deployment environment. The local tests exercise pipeline logic with explicit test adapters; they do not download model weights or validate GPU inference.

## Run a task

Run commands from this repository directory. The input is a JSONL file with at least an image path per record. Stable IDs and source names are recommended:

```json
{"id":"image-0001","source":"objects365","image":"/absolute/path/image.jpg"}
```

Relative image paths are resolved against the input JSONL directory. Replace the placeholder paths in `examples/images.jsonl` before using it.

```bash
python run_pipeline.py --config configs/grounding.yaml --input images.jsonl --output runs/grounding
python run_pipeline.py --config configs/referring.yaml --input images.jsonl --output runs/referring
python run_pipeline.py --config configs/counting.yaml --input images.jsonl --output runs/counting
python run_pipeline.py --config configs/near_far.yaml --input images.jsonl --output runs/near_far
python run_pipeline.py --config configs/left_right.yaml --input images.jsonl --output runs/left_right
python run_pipeline.py --config configs/perspective.yaml --input images.jsonl --output runs/perspective
```

Validate a configuration without loading models or contacting services:

```bash
python run_pipeline.py --config configs/near_far.yaml --dry-run
```

Each output directory contains:

- Stage directories with `cleaned.jsonl` and `rejected.jsonl`.
- A `done.json` per completed stage, recording counts, rejection reasons, runtime, and file SHA256 hashes.
- `manifest.json` with redacted configuration, input fingerprint, and stage summaries.
- `RESULT.txt` containing the absolute path to the final JSONL file.
- `raw_depth/*.npy` for depth pipelines.

Final records contain `messages` and `images` for training, plus `audit` metadata with object IDs, boxes, ranking mappings, predictions, and verification results. Select the fields required by your training framework when preparing its inputs.

To resume an interrupted run, repeat the command with `--resume`. Completed stages are reused only when configuration, input, and output fingerprints match. Service failures stop execution instead of being treated as ordinary sample rejections.

## Reuse shared preprocessing

Preprocess images once to avoid repeating captioning and detection for all six tasks:

```bash
python run_pipeline.py --config configs/preprocess.yaml --input images.jsonl --output runs/preprocess
```

Use the output path recorded in `runs/preprocess/RESULT.txt` as `prepared.jsonl` below:

```bash
python run_pipeline.py --config configs/grounding.yaml --input prepared.jsonl --output runs/grounding --start-at generate
python run_pipeline.py --config configs/referring.yaml --input prepared.jsonl --output runs/referring --start-at generate
python run_pipeline.py --config configs/counting.yaml --input prepared.jsonl --output runs/counting --start-at generate
python run_pipeline.py --config configs/left_right.yaml --input prepared.jsonl --output runs/left_right --start-at generate
python run_pipeline.py --config configs/near_far.yaml --input prepared.jsonl --output runs/near_far --start-at depth
python run_pipeline.py --config configs/perspective.yaml --input prepared.jsonl --output runs/perspective --start-at orientation
```

`--start-at` explicitly skips earlier stages; it does not infer whether preprocessing has been completed. `examples/prepared.jsonl` illustrates the prepared schema but does not include an actual image.

## Audit generated data

Use the final path in a run's `RESULT.txt`, for example:

```bash
python audit_dataset.py runs/grounding/09_export/cleaned.jsonl --output runs/grounding/audit.json
```

Multiple final files can be passed in one command. The audit reports QA counts, sources, unique images, duplicate QA IDs, box validity, ranking-label consistency, candidate order preservation, and the explicit orientation-hint rate. Invalid records produce a nonzero exit status.

Dataset sizes, percentages, and model performance are not hardcoded as generated results. This repository provides data synthesis and validation; model training, benchmark evaluation, and human annotation experiments are outside its current scope.
