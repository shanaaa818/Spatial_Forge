<div align="center">

# SpatialForge
### Bootstrapping 3D-Aware Spatial Reasoning from Open-World 2D Images

**Accepted at AAAI 2027**

Zishan Liu · Ruoxi Zang · Yanglin Zhang · Wei Liu · Yin Zhang · Jian Yao · Jiayin Zheng · Zhengzhe Liu

Lingnan University · XPENG Robotics

[🤗 Dataset](https://huggingface.co/datasets/shana643/SpatialForge/tree/main/SpatialForge_relationship) · [Project Page](docs/) · [Getting Started](#getting-started) · [Pipeline Guide](guides/pipeline.md)

</div>

SpatialForge transforms open-world 2D images into structured supervision for spatial reasoning. **SpatialForge-10M** contains approximately **10.2 million spatial QA pairs from 2.8 million images**, spanning six task families. The trained VLM uses images and text at inference without additional depth modules.

This repository provides a modular implementation of the data synthesis pipeline: Python files implement individual stages, and YAML files define their execution order. This public refactor follows the paper and supplement; it does not claim byte-for-byte reproduction of the historical 10M-data generation run. [Implementation notes](CHANGES.md) document its scope.

## Dataset and tasks

![SpatialForge task taxonomy and data-source distribution](docs/assets/dataset-overview.webp)

| Level | Task | Supervision | Pipeline |
|---|---|---|---|
| Spatial perception | Grounding | Object description → bounding box | [grounding.yaml](configs/grounding.yaml) |
| Spatial perception | Referring | Bounding box → object description | [referring.yaml](configs/referring.yaml) |
| Spatial perception | Counting | Category query → visible instance count | [counting.yaml](configs/counting.yaml) |
| Spatial relation | Near–Far | Object depth ordering | [near_far.yaml](configs/near_far.yaml) |
| Spatial relation | Left–Right | Camera-centric horizontal relations | [left_right.yaml](configs/left_right.yaml) |
| Spatial relation | Perspective | Human-centric left/right relations | [perspective.yaml](configs/perspective.yaml) |

![Question and answer examples for the six SpatialForge tasks](docs/assets/task-examples.webp)

Download the available data from [Hugging Face](https://huggingface.co/datasets/shana643/SpatialForge/tree/main/SpatialForge_relationship). Datasets and model weights are not included in this code repository.

## Data pipeline

<p align="center">
  <img src="docs/assets/pipeline.webp" alt="SpatialForge pipeline: image filtering, object-level preprocessing, task generation, and quality inspection" width="760">
</p>

The pipeline filters and deduplicates images, extracts object descriptions and boxes, estimates relative depth and human orientation as needed, generates task-specific QA pairs, and verifies the resulting answers. Model adapters support CLIP, Grounding DINO, Depth Anything V2, and OpenAI-compatible VLM services.

## Getting started

Use **Python 3.10+** (3.12 recommended). Install a PyTorch build suitable for your CUDA environment before installing the full dependencies.

```bash
git clone https://github.com/shanaaa818/Spatial_Forge.git
cd Spatial_Forge
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Configure the captioner and inspector endpoints in [configs/common.yaml](configs/common.yaml), then supply a JSONL input containing one image path per record:

```json
{"id":"image-0001","source":"objects365","image":"/absolute/path/image.jpg"}
```

Relative image paths are resolved from the input JSONL directory. Replace the placeholder image paths in `examples/` before running inference.

```bash
# Run one task.
python run_pipeline.py --config configs/grounding.yaml --input images.jsonl --output runs/grounding

# Use any of the other five task pipelines.
python run_pipeline.py --config configs/referring.yaml --input images.jsonl --output runs/referring
python run_pipeline.py --config configs/counting.yaml --input images.jsonl --output runs/counting
python run_pipeline.py --config configs/near_far.yaml --input images.jsonl --output runs/near_far
python run_pipeline.py --config configs/left_right.yaml --input images.jsonl --output runs/left_right
python run_pipeline.py --config configs/perspective.yaml --input images.jsonl --output runs/perspective
```

Each run writes accepted/rejected records, stage statistics, and a manifest. `RESULT.txt` points to the final training JSONL. Add `--resume` to reuse verified checkpoints. The [pipeline guide](guides/pipeline.md) covers model serving, thresholds, shared preprocessing, data auditing, and output schemas.

### Check the pipeline without downloading models

```bash
python -m pip install -r requirements-test.txt
python run_pipeline.py --config configs/perspective.yaml --dry-run
python -m unittest discover -s tests -v
```

Tests cover geometry, answer-label remapping, all six pipelines, verification, and resume behavior using explicit test adapters. They do not validate real GPU/model inference. Training and benchmark evaluation scripts are outside this release's current scope.

## Results

Scores below are reported in the paper, not produced by the tests in this repository.

| Model | RefCOCO | CV-Bench | SPAR | SpaCE10 | OmniSpatial Persp. | OmniSpatial Avg. | MindCube |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-2B | 84.5 | 78.6 | 36.5 | 35.6 | 41.2 | 35.7 | 32.2 |
| SpatialForge-2B | 85.3 | 79.7 | 50.6 | 38.0 | 44.2 | 43.1 | 42.3 |
| Improvement | +0.8 | +1.1 | +14.1 | +2.4 | +3.0 | +7.4 | +10.1 |

<details>
<summary>Full main comparison table</summary>

| Model | RefCOCO | CV-Bench | SPAR | SpaCE10 | OmniSpatial Persp. | OmniSpatial Avg. | MindCube |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemini-2.0-Flash-Thinking | — | — | — | 34.3 | 47.4 | 44.0 | 47.1 |
| GPT-4o | 87.0 | 75.4 | 38.1 | 58.3 | 51.7 | 47.8 | 44.4 |
| Claude-3.7-Sonnet | — | — | 21.8 | 46.0 | 48.3 | 47.5 | 43.7 |
| LLaVA-OneVision-7B | — | 58.3 | 31.2 | 45.2 | 40.2 | 35.7 | 47.4 |
| Qwen2.5-VL-3B | 83.7 | 70.6 | 24.6 | 31.7 | 41.2 | 40.3 | 33.2 |
| Qwen2.5-VL-7B | 85.7 | 79.0 | 33.1 | 37.4 | 45.0 | 39.2 | 38.8 |
| SpaceQwen2.5-VL-3B | 82.1 | 57.8 | 36.9 | 32.0 | 47.4 | 40.3 | 33.3 |
| SpatialLadder-3B | 30.8 | 73.7 | 34.4 | 27.1 | 27.5 | 26.9 | 32.5 |
| SpaceR-7B | 85.3 | 43.2 | 37.6 | 33.3 | 32.1 | 30.3 | 37.9 |
| SpaceMantis-8B | 15.7 | 60.9 | 41.0 | 26.3 | 42.3 | 36.4 | 22.8 |
| Qwen3-VL-2B | 84.5 | 78.6 | 36.5 | 35.6 | 41.2 | 35.7 | 32.2 |
| SpatialForge-2B | 85.3 | 79.7 | 50.6 | 38.0 | 44.2 | 43.1 | 42.3 |
| Improvement | +0.8 | +1.1 | +14.1 | +2.4 | +3.0 | +7.4 | +10.1 |

</details>

## Repository structure

```text
configs/                 Six task pipelines and shared settings
spatialforge/stages/      Individual processing stages
spatialforge/providers.py Model adapters
run_pipeline.py          Pipeline entry point
audit_dataset.py         Dataset statistics and validation
examples/                Input-schema examples
tests/                   Tests without model downloads
guides/                  Detailed usage documentation
docs/                    Project page and paper figures
```

## Citation

```bibtex
@misc{liu2026spatialforge,
  title  = {SpatialForge: Bootstrapping 3D-Aware Spatial Reasoning from Open-World 2D Images},
  author = {Liu, Zishan and Zang, Ruoxi and Zhang, Yanglin and Liu, Wei and Zhang, Yin and Yao, Jian and Zheng, Jiayin and Liu, Zhengzhe},
  year   = {2026},
  note   = {Accepted at AAAI 2027}
}
```

## License

The original code in this repository is licensed under [Apache-2.0](LICENSE). Third-party models, source datasets, and bundled fonts remain subject to their respective licenses.

## Acknowledgments

The pipeline builds on Qwen-VL, CLIP, Grounding DINO, and Depth Anything V2. Model weights and source images remain subject to their respective terms. The project-page layout was inspired by [SpaceVista](https://peiwensun2000.github.io/mm2km/); bundled fonts retain their license files.
