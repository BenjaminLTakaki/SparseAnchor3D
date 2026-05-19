# SparseAnchor3D

Single-image 3D indoor scene reconstruction using a sparse anchor latent representation.

## Method

Given a single RGB image of an indoor scene, SparseAnchor3D predicts a set of sparse 3D anchor points per detected object, each carrying a local feature embedding. A neural SDF decoder evaluates signed distances at arbitrary query points by aggregating the k-nearest anchors. Marching cubes extracts the final mesh.

**Pipeline:**
1. DINOv2-base extracts patch features (frozen).
2. A DETR-style scene decomposer detects K object slots with 3D bounding boxes and soft patch masks.
3. Per slot, a cross-attention anchor generator (attending to masked patch features) predicts N sparse anchors in object space.
4. A local SDF MLP decodes geometry from anchor features + positional offsets.

## Training

**Phase 1** — object-level pretraining on single-object samples:
```bash
accelerate launch train/train_objects.py --config configs/phase1_objects.yaml
```

**Phase 3** — end-to-end scene fine-tuning:
```bash
accelerate launch train/train_scene.py \
    --config configs/phase3_scene.yaml \
    --phase1_ckpt checkpoints/phase1/best
```

## Data Preparation

Render 3D-FRONT scenes:
```bash
python scripts/render_3dfront.py \
    --scene_dir /data/3D-FRONT \
    --furniture_dir /data/3D-FUTURE-model \
    --output_dir /data/renders \
    --n_workers 4
```

Build WebDataset shards:
```bash
python scripts/build_dataset.py \
    --render_dir /data/renders \
    --furniture_dir /data/3D-FUTURE-model \
    --output_dir /data/shards \
    --mode object --split train
```

## Inference

```bash
python scripts/export_glb.py \
    --image input.jpg \
    --checkpoint checkpoints/phase3/best \
    --output scene.glb
```

## Installation

```bash
pip install -r requirements.txt
# For silhouette loss (optional):
pip install git+https://github.com/NVlabs/nvdiffrast.git
```

## Repository Layout

```
sparseanchor/models/     — DINOv2 backbone, anchor generator, SDF decoder, scene decomposer
sparseanchor/losses/     — SDF, eikonal, normal, coverage, diversity, silhouette losses
sparseanchor/data/       — WebDataset loaders, SDF precomputation
sparseanchor/render/     — Headless Blender rendering script
sparseanchor/geometry/   — Marching cubes wrapper
sparseanchor/utils/      — Camera projection, mesh I/O
train/                   — Training scripts (Phase 1, Phase 3) and evaluation
scripts/                 — CLI tools for rendering, dataset building, GLB export
configs/                 — YAML hyperparameter files
```
