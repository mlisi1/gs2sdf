# gs2sdf

Turns a Spirula Studio mesh of a scene into a Gazebo world with physics-ready collision geometry, in the same world frame gs_sensors uses to render the splat. See CLAUDE.md and pipeline.md.

## Input

A trained 2DGS run meshed by Spirula Studio with the ground split off:

```bash
spirula mesh <run> --method tsdf --ground-prompt "floor" --ground-model <sam.ggml> --output <base>
```

This writes `<base>_ground.ply` and `<base>_noground.ply` in the splat's training frame.

## Install

```bash
pip install --user -e .        # Ubuntu 24.04 system Python also needs --break-system-packages
```

Needs numpy, open3d, pillow and pyyaml, and Gazebo Harmonic (`gz`) for the world check.

## Building a world

One YAML file per scene in `configs/` (see `configs/crosslab.yaml`): `output_dir`, the
`inputs` (Spirula's ground / non-ground meshes and the splat), and one block per step
whose keys are that step's options. `assemble_world` lists the world files to write;
`visual_mesh: true` uses the step 4 mesh, `ground_split: true` passes the input split.

```bash
gs2sdf build configs/crosslab.yaml                       # steps 1-5, then the world check
gs2sdf build configs/crosslab.yaml --from decimate_mesh
gs2sdf build configs/crosslab.yaml --only assemble_world
gs2sdf build configs/crosslab.yaml --dry-run             # print the commands only
gs2sdf build configs/crosslab.yaml --inspect             # also the slow self-intersection report
gs2sdf build configs/crosslab.yaml --memory-limit 12     # GB per step
```

Each step and world load runs in a memory-capped scope (`systemd-run --user --scope`,
default cap: the memory available at start minus 2 GB), so running out of memory kills that
step only, not another program on the machine.

Each step runs as its own process, `python3 -m gs2sdf.mesh2sdf.<step> ...`, and the
command is printed, so a step can be rerun by hand. After `assemble_world`, each world is
checked with `gz sdf -k` and a 1000-iteration headless `gz sim -s` load (without the
gs_sensors plugin); any `[Err]` line fails the build.

## Pipeline stages (`gs2sdf/mesh2sdf/`)

- `fit_ground_frame.py` — fits the floor plane to the ground mesh (least squares, trimmed down to `--distance-threshold`) and defines the world frame (floor at z = 0, +Z up, origin at the floor's centre). Writes `gs_frame_transform.json` (gs_sensors' `gs_T_world`, world → model), `ground_plane.json` (floor size in metres), and the inspection meshes `world_preview.ply` / `floor_rect.ply`.

- `decimate_mesh.py` — quadric-error decimation of `<base>_noground.ply` to `--target-triangles` (whole scene as one mesh, training frame); also writes `decimated_self_intersections.ply` for inspection (`--no-self-intersection-check` skips it, most of the step's time).
- `export_collision_mesh.py` — moves the decimated mesh into the world frame (inverse of `gs_T_world`, scale included) and writes `collision_mesh.obj` with vertex normals, which Gazebo's DART requires.
- `export_visual_mesh.py` — moves the full, coloured `<base>_ground.ply` + `<base>_noground.ply` into the world frame and writes `visual_mesh.obj` + `.mtl` + `visual_mesh_palette.png`. Gazebo meshes carry no vertex colours, so each triangle gets the mean colour of its vertices, quantised to 64 levels per channel, as UVs pointing at one texel of a palette texture.
- `assemble_world.py` — writes `world.sdf` (SDF 1.9, gz-sim): the floor plane at z = 0, the scene mesh, and gs_sensors' `GsCameraSystem` block with absolute paths to the splat `.ply` and `gs_frame_transform.json` (`--scene-option KEY=VALUE` for scene options). Collision is always the floor plane plus `collision_mesh.obj`. Visuals, one of:
  - default: the collision geometry in plain materials;
  - `--visual-mesh visual_mesh.obj`: the coloured mesh for the whole scene, floor included (what the Gazebo GUI and Gazebo sensors such as the lidar see), unlit so the captured colours aren't shaded again by Gazebo's sun (`--lit` to shade them);
  - `--overlay`: no visuals on the scan, plus ambient light, for gs_camera `<overlay>` (Gazebo-rendered robots and objects merged into the splat images; any scan visual would be painted over the splats).

  `--ground-mesh` / `--noground-mesh` (Spirula's split, training frame) add gs_sensors' ground layer, so overlay objects stand on the floor. Every world has gz-sim's Sensors system (Ogre2 starts only for rendering sensors). `--output-name` picks the file name, e.g. `world_overlay.sdf` next to `world.sdf`.

## Viewing a world (`launch/`)

`launch/view_world.launch.py` starts the generated world with gs_sensors' camera robot and reuses gs_sensors' `gz_nav2.launch.py` for mapless Nav2, the decimated depth clouds and RViz. The RViz config is gs_sensors' `config/nav2/nav2.rviz.in` with a "Collision geometry (gs2sdf)" marker display added. By default the robot is `launch/lidar_robot.urdf.xacro`: gs_sensors' gs_robot, unchanged, plus a VLP-16-like Gazebo `gpu_lidar` on top of its mast (`/robot/lidar/points`, 16x1800 at 10 Hz, shown in RViz). The lidar is ray-cast by Gazebo against the world's *visual* geometry, not rendered from the splat; GS-LiDAR isn't wired into gs_sensors' Gazebo plugin yet. It also opens `teleop_twist_keyboard` in its own terminal window (konsole, gnome-terminal or xterm) and starts the Gazebo GUI. It is a plain launch file, not a package, so it is run by path:

```bash
source /opt/ros/jazzy/setup.bash
source ~/gs_sensors/install/setup.bash
ros2 launch ~/gs2sdf/launch/view_world.launch.py scene_dir:=<dir with world.sdf>
```

Drive the robot with the keys in the teleop window, or send a goal with RViz "2D Goal Pose" (Nav2). A teleop command overrides Nav2 while it is being sent.

Arguments:
- `x y` (default `auto`: the free spot nearest the origin, with no collision geometry between 3 cm and 1.6 m height within 0.5 m);
- `z yaw`;
- `front_profile` (default gs_sensors' `realsense_d435.yaml`);
- `sensor_noise` (default false; also adds 1 cm range noise to the lidar);
- `lidar` (default true; Gazebo's lidar sees only visuals, so in an overlay world it sees robots and spawned objects only);
- `world` (default `world.sdf`; e.g. `world_overlay.sdf`), `overlay` (default false; gs_camera `<overlay>`, for an `--overlay` world);
- `teleop`, `gz_gui`, `rviz`;
- `prime_offload` (`auto` renders both GUIs on the NVIDIA GPU of a hybrid laptop when `nvidia-smi` exists);
- `gz_ip` (default `127.0.0.1`: gz-transport on loopback; empty keeps your environment's `GZ_IP`);
- `verbose`.

Closing the Gazebo GUI ends the whole launch. RViz ignores the first SIGINT, so it closes about 5 s later.
