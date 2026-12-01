# Validation

Evidence per component, the evidence index mapping each headline row to its map, eval JSON and figure directory, and the full limitations list.

## Evidence per component

- **0. Architecture + scaffold**: Evidence: `docs/architecture.md`, `docs/decisions.md`, env via `uv`; Environment: Workstation
- **1. RGB-D ingestion + reference TSDF**: Evidence: Replica loader, PyTorch dense backend (~1.5 kFPS @ 320×240), marching-cubes mesh; Environment: Workstation (NVIDIA Blackwell consumer GPU)
- **1b. Custom GPU TSDF kernel**: Evidence: **Triton** (sm_120-compatible), 4423 FPS @ 320×240, 25 MB VRAM, parity-tested; Environment: Workstation
- **1c. Sparse-feature backend**: Evidence: Lazy per-voxel slot allocation, **3.08× less feature memory on Replica room0** (1070 vs 3298 MB), parity-tested, same throughput; Environment: Replica room0, workstation
- **2. OpenCLIP features + 3D aggregation**: Evidence: ViT-B/16 per-frame global embedding, per-voxel weighted mean; end-to-end grounding pipeline; Environment: Replica, synthetic scene
- **2b. Patch / dense features**: Evidence: ViT patch tokens with the **MaskCLIP** last-block-attn-bypass, lifted into 3D with per-voxel patch lookup and a near-surface feature gate; Environment: Replica room0 + office0
- **3. Query engine + eval harness**: Evidence: Cosine-sim, connected-component cluster, YAML-driven eval producing JSON; surface-only filter on queries; Environment: Replica, synthetic scene
- **4. Optimization**: Evidence: Triton at ≥ 100× the 30-FPS fuse budget; Environment: Workstation
- **5. ROS 2 interface**: Evidence: `openvocab_tsdf_msgs` + `openvocab_tsdf_node` colcon-built; service `/openvocab/ground` returns ranked targets over DDS (integration check); Environment: Workstation, ROS 2 Humble
- **5b. Live RGB-D mapping**: Evidence: `grounding_node live_mode:=true` subscribes to color/depth/camera_info/TF and builds the feature map online; `live_rgbd_publisher` replays any `RGBDDataset` on topics; Environment: Workstation, replayed Replica frames
- **GO2 sim-bag reconstruction**: Evidence: 26,049 vertices / 51,796 triangles, fused in 1.5 s (245 FPS); Environment: Gazebo-simulated GO2 rosbag
- **6. Evidence pass (2026-04-16)**: Evidence: Grounding metrics regenerated from fresh JSONs, qualitative 3-panel figures + comparison grids re-rendered under `figures/postfix_*/`, evidence index maps every headline row to its map / JSON / figure directory; Environment: Workstation, Replica

## Evidence index (post-fix → everything)

- **room0 / 6 cm / sam_dense row**: map artifact: `outputs/postfix_room0_6cm_sam.npz`; eval JSON: `benchmarks/results/20260416T150054Z_eval_grounding.json`; figure dir: `figures/postfix_room0_sam/`
- **room0 / 6 cm / global row**: map artifact: `outputs/postfix_room0_global.npz`; eval JSON: `benchmarks/results/20260416T150504Z_eval_grounding.json`; figure dir: `figures/postfix_room0_global/`
- **room0 / 6 cm / patch row**: map artifact: `outputs/postfix_room0_patch.npz`; eval JSON: `benchmarks/results/20260416T150631Z_eval_grounding.json`; figure dir: , (no PNGs cited)
- **office0 / 6 cm / sam_dense row**: map artifact: `outputs/postfix_office0_6cm_sam.npz`; eval JSON: `benchmarks/results/20260416T150413Z_eval_grounding.json`; figure dir: `figures/postfix_office0_sam/`
- **office0 / 6 cm / global row**: map artifact: `outputs/postfix_office0_global.npz`; eval JSON: `benchmarks/results/20260416T150537Z_eval_grounding.json`; figure dir: `figures/postfix_office0_global/`
- **synthetic 3-object demo row**: map artifact: `outputs/postfix_demo_map.npz`; eval JSON: `benchmarks/results/20260416T150856Z_eval_grounding.json`; figure dir: , (synthetic; no mesh figures)
- **room0 / 4 cm / block_hash + sam row**: map artifact: `outputs/postfix_room0_4cm_block_hash_sam.npz`; eval JSON: `benchmarks/results/20260416T151324Z_eval_grounding.json`; figure dir: , (benchmark table only)
- **global-vs-SAM comparison grid**: map artifact: both `outputs/postfix_room0_{global,sam}.npz`; eval JSON: the two JSONs above; figure dir: `figures/postfix_comparison_room0/`

## Limitations

- **GO2 sim-bag reconstruction:** the robot mostly rotated in place during the bag (base translation ~30 cm), so the result is a local panoramic reconstruction of the surroundings. Vertex colors are washed toward gray because the scene is low-texture and the camera RGB is dim; geometry is consistent (floor plane and a wall at the correct metric distance). Grounding is evaluated on Replica scenes and the synthetic scene; the sim map is a geometry reconstruction. See `docs/go2_sim_bag_reconstruction.md`.
- **Cross-scene grounding:** on the 8-scene Replica aggregate, hit@1 = 15.3 % and hit@5 = 44.9 % (0.0 % to 44.4 % hit@1 per scene). The CLIP feature stack is the accuracy ceiling at room scale, so grounding results are scene-specific. The specs are hand-authored loose boxes. The likely next experiment is a stronger dense semantic head (LSeg / OpenSeg), not more tuning on these specs.
- **Gate fix is not uniformly positive:** `office0 / sam_dense` hit@5 moved 75.0 % to 62.5 % under the corrected gate, while `room0` hit@5 and office0 global hit@1 improved.
- **LSeg comparison:** LSeg ran at 6 cm voxels and the SAM-dense rows at 4 cm `block_hash`, so the hit@5 spread between them includes a voxel-size effect.
- **Carried-forward numbers:** throughput, VRAM, encode FPS, mesh counts, TRT rows and the full 8-config ablation come from pre-fix benchmark JSONs (the gate runs after the encoders and fuse kernels). The two TRT rows were measured before the gate fix.
- **Block-hash scale boundary:** load-side densification of `tsdf` and `weight` for grounding (`densify_block_pool`) materializes two full-volume fp32 tensors, which is fine at room scale (~MBs) and reaches memory limits at warehouse scale. The grounding score path and the features stay sparse.
