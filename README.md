# openvocab-tsdf

GPU open-vocabulary 3D mapping: fuse RGB-D frames into a TSDF (truncated signed distance field) voxel map, attach CLIP features to each voxel, and answer free-form language queries with ranked 3D targets and a confidence score. It runs offline first and has an optional ROS 2 service wrapper.

<p align="center">
  <img src="figures/go2_sim_bag_recon_readme.png" width="380" alt="Mesh reconstructed from a Gazebo-simulated GO2 rosbag">
</p>
<p align="center"><sub>Reconstruction from a Gazebo-simulated GO2 rosbag (simulated RGB-D camera plus odometry), not a real robot.</sub></p>

## Headline result

**GPU open-vocabulary 3D mapping: query a reconstructed scene with language instead of a closed class list.**<br><sub>Grounding evaluated on Replica scenes; the GO2 Gazebo-simulated bag is reconstruction only.</sub>

## What it does

- Ingests RGB-D frames and poses (Replica scenes, a synthetic scene, or a ROS 2 bag) and fuses them on the GPU.
- Writes CLIP features into the voxels, either per frame or per SAM mask.
- Answers queries such as "chair near the window" with an `(x, y, z)` location, a bounding box, a score and the supporting frames.
- Offers four mapping backends and an optional ROS 2 service, `/openvocab/ground`.

## Results

| Measure | Value | Basis |
|---|---|---|
| Grounding hit@1 (%), room0 | 55.6 | Replica, 9 queries, 6 cm voxels |
| Grounding hit@5 (%), room0 | 100.0 | Replica, 9 queries, 6 cm voxels |
| Grounding hit@1 (%), 8 scenes | 15.3 | Replica, mean of 8 scenes, 4 cm voxels |
| Grounding hit@5 (%), 8 scenes | 44.9 | Replica, mean of 8 scenes, 4 cm voxels |
| Triton TSDF fuse (FPS) | 4423 | Synthetic scene, 320x240, desktop GPU |
| Feature memory reduction (x) | 3.08 | Replica room0, sparse vs dense |
| Geometry memory reduction (x) | 63 | Synthetic 12 m cube, block-hash |
| GO2 sim-bag mesh (triangles) | 51,796 | Gazebo simulation, 26,049 vertices |

Replica numbers use hand-annotated query specs. The GO2 bag result is geometry only, with no grounding evaluation. Full tables: [docs/RESULTS.md](docs/RESULTS.md).

## Quick start

```bash
make sync                  # install the environment with uv
make info                  # print Python, torch, CUDA and GPU
uv run python scripts/demo_synthetic.py   # no dataset needed: fuse a 3-object scene and run a query
uv run openvocab-tsdf fuse --config configs/replica_room0.yaml --output outputs/mesh.ply
uv run openvocab-tsdf encode --config configs/replica_room0.yaml
uv run openvocab-tsdf ground --map outputs/map.npz --query "plant on the desk" --config configs/replica_room0.yaml
```

`configs/replica_room0.yaml` is the config for the Replica `room0` scene, which must be on disk. The heatmap export is in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#quick-start); the ROS 2 node is in [docs/getting-started.md](docs/getting-started.md); bag reconstruction is in [docs/go2_sim_bag_reconstruction.md](docs/go2_sim_bag_reconstruction.md).

## Architecture

- Input: RGB-D frames and poses.
- Geometry: GPU TSDF through one of four backends (reference, triton, sparse_feature, block_hash).
- Semantics: CLIP per-voxel features, from global, patch, SAM-dense or LSeg encoders.
- Grounding: text query to ranked 3D targets.
- Optional ROS 2 node serving the query.

Details and diagrams are in [docs/architecture.md](docs/architecture.md) and [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Validation

| Component | Evidence | Environment |
|---|---|---|
| Triton TSDF kernel | Parity-tested against the reference backend | Workstation GPU |
| Sparse-feature backend | Parity-tested, 3.08x less feature memory | Replica room0 |
| Grounding | JSON results per configuration | Replica, synthetic |
| ROS 2 service | Integration check with replayed frames | ROS 2 Humble |
| GO2 sim-bag reconstruction | Mesh with floor and wall at metric distance | Gazebo simulation |

The per-component list and the evidence index (result, map file, JSON, figures) are in [docs/VALIDATION.md](docs/VALIDATION.md).

## Limitations

- The GO2 bag is a Gazebo simulation. The robot mostly rotated in place (about 30 cm of translation), so the mesh is a local panoramic view with gray-washed colors.
- Grounding varies by scene: 8-scene hit@1 ranges from 0.0 % to 44.4 %. The CLIP features, not the mapping, limit accuracy at room scale.
- The query specs are hand-authored loose boxes, and room0 has 9 queries, so single-scene numbers are coarse.
- Throughput, memory and encode numbers are carried forward from earlier benchmark files; the LSeg comparison mixes voxel sizes.
- Block-hash grounding densifies the volume on load, which is fine at room scale and not at warehouse scale.

## Documentation

- [docs/RESULTS.md](docs/RESULTS.md): all benchmark and grounding tables, encoder comparisons, backend numbers.
- [docs/VALIDATION.md](docs/VALIDATION.md): evidence per component, evidence index, full limitations.
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): pipeline, reproduction commands, hardware, layout, roadmap.
- [docs/go2_sim_bag_reconstruction.md](docs/go2_sim_bag_reconstruction.md): the Gazebo bag reconstruction and how to reproduce it.
- [docs/architecture.md](docs/architecture.md), [docs/decisions.md](docs/decisions.md), [docs/getting-started.md](docs/getting-started.md), [docs/findings/](docs/findings/): design, decision log, setup, findings.

MIT license, see [LICENSE](LICENSE).
