# Development

Pipeline and backends, reproduction commands, project rationale, hardware, quick start in full, repository layout, performance budgets and roadmap.

## Pipeline overview

```mermaid
graph LR
    A[RGB-D input] --> B[GPU TSDF<br/>reference, triton,<br/>sparse_feature, block_hash]
    B --> C[CLIP per-voxel features<br/>SAM-dense or LSeg]
    C --> D[Text grounding<br/>open-vocab query to 3D location]
    D --> E[ROS 2 node<br/>optional consumer]
```

## Backend taxonomy

All four mapping backends share the `TSDFVolume` protocol. They differ in geometry layout, feature layout, and the scale envelope they hold up under.

```mermaid
graph TD
    P[TSDFVolume protocol]
    R[reference<br/>dense PyTorch baseline,<br/>correctness reference]
    T[triton<br/>custom Triton kernel,<br/>4.4 kFPS at 320x240, 25 MB]
    S[sparse_feature<br/>dense geometry,<br/>voxel-slot sparse features]
    B[block_hash<br/>8^3-voxel block-hash geometry,<br/>scales past ~50 m^3 in VRAM]
    R --> P
    T --> P
    S --> P
    B --> P
```

## Reproducing the post-fix Replica numbers

Environment used for the 2026-04-16 regeneration:
- GPU: NVIDIA Blackwell consumer GPU (sm_120)
- Driver: `570.211.01` (CUDA 12.8 runtime line)
- PyTorch: `2.11.0+cu128` (not the default `+cu130` wheel, see "Driver / torch matrix" below)
- OpenCLIP `ViT-B-16 / laion2b_s34b_b88k`, fp16
- MobileSAM `vit_t`, fp32 PyTorch (TRT path not exercised in this rerun)

Exact rerun commands (run from the repo root, with the Replica scenes
present at `~/data/replica/Replica/<scene>/`):

```bash
# room0 SAM-dense
openvocab-tsdf encode -c configs/replica_room0_6cm_sam.yaml -o outputs/postfix_room0_6cm_sam.npz
python eval/eval_grounding.py --map outputs/postfix_room0_6cm_sam.npz \
  --spec eval/specs/replica_room0.yaml --out-dir benchmarks/results

# office0 SAM-dense
openvocab-tsdf encode -c configs/replica_office0_6cm_sam.yaml -o outputs/postfix_office0_6cm_sam.npz
python eval/eval_grounding.py --map outputs/postfix_office0_6cm_sam.npz \
  --spec eval/specs/replica_office0.yaml --out-dir benchmarks/results

# global baselines
openvocab-tsdf encode -c configs/replica_room0_global.yaml -o outputs/postfix_room0_global.npz
python eval/eval_grounding.py --map outputs/postfix_room0_global.npz \
  --spec eval/specs/replica_room0.yaml --out-dir benchmarks/results
openvocab-tsdf encode -c configs/replica_office0_6cm_sparse_global.yaml -o outputs/postfix_office0_global.npz
python eval/eval_grounding.py --map outputs/postfix_office0_global.npz \
  --spec eval/specs/replica_office0.yaml --out-dir benchmarks/results
```

The `eval/eval_grounding.py` invocations write timestamped JSONs to
`benchmarks/results/`, which are the source-of-truth referenced from
the headline tables in [RESULTS.md](RESULTS.md).

**Driver / torch matrix.** `pyproject.toml` pins `torch` /
`torchvision` to the **cu128** index by default
(`[tool.uv.sources] torch = { index = "pytorch-cu128" }`). cu128
wheels work on NVIDIA driver `>=525` and cover the 570.x line that
ships with stock Ubuntu LTS HWE kernels (the rerun above was on
driver `570.211.01`). Run:

```bash
uv sync --extra dev
uv run python -c "import torch; print(torch.cuda.is_available())"
```

Hosts on driver `>=580` who want the newer cu130 wheel can override
the source pin in their checkout (`uv lock --upgrade-package torch`
after pointing the source at `pytorch-cu130`); the default stays cu128
because it is the more portable choice for sm_120 hardware today.

## Why this project

- Modern 3D perception (TSDF / sparse voxel hashing), not another 2D detector repo.
- Serious GPU-first systems work, custom CUDA kernels, profiled, budgeted.
- Open-vocabulary grounding instead of closed-set detection.
- Benchmark-first discipline: every perf claim has a JSON file behind it.
- Clean offline pipeline with a ROS 2 wrapper, not a live-only demo.

The sibling project `go2-semantic-nav` (a separate repository) owns the Jetson / GO2 side and intentionally bans custom CUDA there. This project owns it here.

## Hardware expectations

- Linux, x86_64
- NVIDIA GPU, compute capability ≥ 7.5 (developed on an NVIDIA Blackwell consumer GPU, sm_120)
- CUDA 12.x runtime (via PyTorch) plus a matching toolkit if you build the CUDA extension
- 8+ GB VRAM works comfortably; less works with smaller voxel volumes and fp16

## Quick start

```bash
# 1. get the code
cd openvocab-tsdf

# 2. install the env (uv)
make sync

# 3. sanity check
make info              # prints Python, torch, CUDA, GPU

# 4. [phase 1] fuse a Replica scene
openvocab-tsdf fuse --config configs/replica_room0.yaml --output outputs/mesh.ply

# 5. [phase 2] encode CLIP features into voxels
openvocab-tsdf encode --config configs/replica_room0.yaml

# 6. [phase 3] text query
openvocab-tsdf ground --map outputs/map.npz --query "plant on the desk" --config configs/replica_room0.yaml

# 7. [phase 6] export per-query heatmap PLYs alongside the mesh
python scripts/export_heatmaps.py \
    --map outputs/map.npz \
    --query "a red chair" --query "the couch" \
    --out-dir outputs/heatmaps
```

Or try the fully self-contained demo (no dataset required):

```bash
python scripts/demo_synthetic.py
python scripts/export_heatmaps.py --map outputs/demo_map.npz \
    --query "a red ball" --query "a blue bar" --query "green grass floor" \
    --out-dir outputs/heatmaps
```

The ROS 2 node exposing `/openvocab/ground` as a service lives at `ros2_ws/`: see its dedicated README.

## Repository layout

```
openvocab-tsdf/
├── README.md
├── pyproject.toml
├── Makefile
├── configs/                  # YAML configs
├── docs/                     # architecture, decisions, design notes
├── src/openvocab_tsdf/
│   ├── data/                 # dataset loaders (Replica, ScanNet v2, NICE-SLAM demo, synthetic)
│   ├── mapping/              # TSDF backends: reference (PyTorch dense), triton
│   │                         # (sm_120 fast geometry), sparse_reference
│   │                         # (lazy per-voxel features), block_hash (sparse
│   │                         # geometry + features composed)
│   ├── semantics/            # OpenCLIP encoders + SAM-dense + TRT fast paths
│   ├── grounding/            # text-to-3D query engine + map_bundle loader
│   ├── viz/                  # mesh / heatmap PLY writers
│   ├── config.py
│   └── cli.py
├── ros2_ws/                  # ROS 2 service node (`openvocab_tsdf_node`)
├── tests/                    # unit + integration; markers: gpu, dataset, slow, benchmark
├── eval/                     # evaluation scripts (grounding accuracy, localization err)
├── benchmarks/               # named benchmarks + JSON result history
└── scripts/                  # one-shot helpers (download datasets, etc.)
```

## Performance budgets (contracts)

See [`docs/architecture.md`](architecture.md#performance-targets-desktop-nvidia-blackwell-consumer-gpu). Breaking a budget requires an entry in [`docs/decisions.md`](decisions.md).

## Roadmap

- Evaluate a task-trained dense semantic head (LSeg / OpenSeg) across the 8 Replica scenes.
- Reconstruct from a real GO2 bag using LiDAR-projected depth (the front camera is RGB-only).
