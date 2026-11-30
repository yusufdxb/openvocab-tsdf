# GO2 sim rosbag reconstruction

Reconstruction from a **Gazebo-simulated GO2 rosbag** (sim RGB-D plus odom/TF),
which exercises the ROS-bag ingestion path end to end. All pixels, depth, and
poses come from the Gazebo simulation. Output is a colored TSDF mesh.

> Correction (2026-10-05): an earlier version of this page described this bag
> as real robot data. It is a Gazebo simulation recording (its metadata has a
> `/clock` topic with the same message count as `/odom`, and a registered
> 32FC1 depth image that the real GO2 camera does not provide).

![GO2 sim-bag reconstruction](../figures/go2_sim_bag_recon.png)

## Result

- Source bag: `session_20260331_1957` (Gazebo sim, 74 s, `/go2/camera/image_raw` rgb8,
  `/go2/camera/depth/image_raw` 32FC1 metric depth, `/tf`, `/tf_static`, `/odom`).
- 370 frames (stride 3), 4 cm voxel, reference backend, fused in 1.5 s on an
  NVIDIA Blackwell consumer GPU (245 FPS).
- Mesh: **26,049 verts / 51,796 tris**, extent 5.22 x 6.75 x 1.48 m.
- The side view resolves a floor plane and a wall-like vertical structure at
  correct metric scale, confirming pose + depth + intrinsics are consistent.
- Re-run end to end on 2026-07-03 after rebasing this work onto current
  `main`, to confirm the pipeline still reproduces. Numbers above are from
  that run (a ~0.1 s / 7 FPS difference from the original run is normal
  timing variance, not a regression).

## Limitations

- The robot mostly rotated in place (base translation ~30 cm), so the result is a
  local panoramic reconstruction of the surroundings. A traversal map needs a bag with more base motion.
- Vertex colors are washed toward gray because the indoor scene is low-texture and the
  camera RGB is dim. Geometry is consistent (floor plane and wall-like structure at correct metric scale in the side view); coloring is dim.
- Depth beyond 8 m is dropped as spurious far returns.
- Validation covers geometry (pose, depth, and intrinsics consistency) in simulation. Open-vocab grounding (SAM-dense CLIP) is evaluated on Replica scenes.

## Reproduce

Two stages, deliberately decoupled so the fusion stays ROS-free (offline-first):

```bash
# 1. ROS side (needs a sourced ROS 2 Humble; reads the .db3, resolves pose via tf2)
source /opt/ros/humble/setup.bash
python scripts/bag_to_frames.py <bag_dir> <frames_out> 3   # stride 3

# 2. Torch side (project venv; no ROS needed)
python scripts/reconstruct_from_frames.py <frames_out> go2_room_recon.ply 0.04
```

`bag_to_frames.py` emits a Replica-style folder (`rgb/*.png`, `depth/*.npy`
float32 meters, `traj.txt` of 4x4 cam->odom poses, `intrinsics.txt`). Pose is a
tf2 lookup of `odom -> camera_color_optical_frame` at each color-image stamp;
depth is already registered to the color optical frame, so no alignment step.

## Roadmap

- Run open-vocab grounding (SAM-dense CLIP) on this sim map.
- Record a traversal bag with more base motion for a full map.
- Reconstruct from a real GO2 bag using LiDAR-projected depth (the real GO2 camera is RGB-only).
