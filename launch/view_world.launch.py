"""Run a gs2sdf world with a gs_sensors camera robot (+ a Gazebo lidar), Nav2, keyboard teleop, the Gazebo GUI and RViz.

  source /opt/ros/jazzy/setup.bash && source <gs_sensors>/install/setup.bash
  ros2 launch ~/gs2sdf/launch/view_world.launch.py scene_dir:=<dir with world.sdf>

Starts the gz sim server and GUI, the /clock bridge, gs_sensors' gz_robot.launch.py
(with lidar:=true the robot is lidar_robot.urdf.xacro: gs_robot plus a VLP-16-like
gpu_lidar on /robot/lidar/points), the collision-geometry markers, keyboard teleop in its own terminal, and, once /clock
runs, gs_sensors' gz_nav2.launch.py (mapless Nav2 + the decimated depth cloud + RViz
with its config plus a "Collision geometry (gs2sdf)" display). Goals: RViz "2D Goal Pose".
"""

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription, LogInfo,
                            OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable, Shutdown)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

HERE = Path(__file__).resolve().parent

ARGS = [
    ("scene_dir", "", "Directory with the world, collision_mesh.obj and ground_plane.json (required)"),
    ("world", "world.sdf", "World file in scene_dir (e.g. world_overlay.sdf from assemble_world.py --overlay)"),
    ("front_profile", "", "Camera profile YAML; empty = gs_sensors' realsense_d435.yaml"),
    ("x", "auto", "Robot spawn x (world, m); auto = free spot nearest the origin (0.5 m clearance)"),
    ("y", "auto", "Robot spawn y; auto with x"),
    ("z", "0.05", "Robot spawn z"),
    ("yaw", "0.0", "Robot spawn yaw (rad)"),
    ("sensor_noise", "false", "gs_camera depth noise (and lidar range noise)"),
    ("lidar", "true", "Mount a Gazebo gpu_lidar (VLP-16-like) on the robot's mast"),
    ("overlay", "false", "gs_camera <overlay>: Gazebo-rendered robots/objects merged into the images "
                         "(needs an --overlay world)"),
    ("teleop", "true", "teleop_twist_keyboard in its own terminal window"),
    ("gz_gui", "true", "Start the Gazebo GUI"),
    ("rviz", "true", "Start RViz"),
    ("prime_offload", "auto", "Render the GUIs on the NVIDIA GPU (hybrid laptops): auto, true or false"),
    ("gz_ip", "127.0.0.1", "GZ_IP for every gz-transport process of this launch; empty = keep the environment's"),
    ("verbose", "false", "gz sim -v 4"),
]

COLLISION_DISPLAY = """  - Class: rviz_default_plugins/MarkerArray
    Enabled: true
    Name: Collision geometry (gs2sdf)
    Namespaces:
      gs2sdf: true
    Topic:
      Depth: 1
      Durability Policy: Transient Local
      History Policy: Keep Last
      Reliability Policy: Reliable
      Value: /gs2sdf/collision_markers
    Value: true
"""

LIDAR_DISPLAY = """  - Class: rviz_default_plugins/PointCloud2
    Color Transformer: AxisColor
    Axis: Z
    Enabled: true
    Name: Lidar (gpu_lidar)
    Size (Pixels): 2
    Style: Points
    Topic:
      Depth: 1
      Durability Policy: Volatile
      History Policy: Keep Last
      Reliability Policy: Best Effort
      Value: /robot/lidar/points
    Value: true
"""

TERMINALS = [["konsole", "-e"], ["gnome-terminal", "--"], ["xterm", "-e"]]


def default_profile():
    share = Path(get_package_share_directory("gs_sensors_ros"))
    profile = share.parents[3] / "config" / "camera_profiles" / "realsense_d435.yaml"
    if not profile.is_file():
        raise RuntimeError(f"view_world: no default camera profile at {profile}; pass front_profile:=")
    return str(profile)


def gs_sensors_plugin_found():
    for entry in os.environ.get("GZ_SIM_SYSTEM_PLUGIN_PATH", "").split(os.pathsep):
        if entry and any(Path(entry).glob("*gs_sensors_gz*")):
            return True
    return False


def free_spawn(scene_dir, clearance=0.5, z_min=0.03, z_max=1.6, step=0.1, spacing=0.05):
    """Free (x, y) nearest the world origin: no collision geometry between z_min and z_max within `clearance`."""
    vertices, faces = [], []
    for line in (scene_dir / "collision_mesh.obj").read_text().splitlines():
        if line.startswith("v "):
            vertices.append(line.split()[1:4])
        elif line.startswith("f "):
            faces.append([int(p.split("/")[0]) - 1 for p in line.split()[1:4]])
    tri = np.asarray(vertices, dtype=float)[np.asarray(faces)]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    counts = np.maximum(1, (area / spacing**2).astype(int))
    rng = np.random.default_rng(0)
    idx = np.repeat(np.arange(len(tri)), counts)
    u, v = rng.random(len(idx)), rng.random(len(idx))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[idx]
    points = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
    points = points[(points[:, 2] > z_min) & (points[:, 2] < z_max)]

    half = np.asarray(json.loads((scene_dir / "ground_plane.json").read_text())["size_m"]) / 2 - clearance
    gx, gy = np.meshgrid(np.arange(-half[0], half[0], step), np.arange(-half[1], half[1], step))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    free = grid[cKDTree(points[:, :2]).query(grid)[0] >= clearance]
    if not len(free):
        raise RuntimeError(f"view_world: no spot with {clearance} m clearance; pass x:= y:=")
    return free[np.argmin(np.linalg.norm(free, axis=1))]


def rviz_template(gs_share, lidar):
    text = (Path(gs_share) / "config" / "nav2" / "nav2.rviz.in").read_text()
    if "\n  Displays:\n" not in text:
        raise RuntimeError("view_world: unexpected layout of gs_sensors' nav2.rviz.in")
    text = text.replace("\n  Displays:\n", "\n  Displays:\n" + COLLISION_DISPLAY + (LIDAR_DISPLAY if lidar else ""), 1)
    path = Path(tempfile.gettempdir()) / "gs2sdf_view_world.rviz.in"
    path.write_text(text)
    return str(path)


def setup(context):
    arg = {name: context.launch_configurations[name] for name, _, _ in ARGS}
    if not arg["scene_dir"]:
        raise RuntimeError("view_world: scene_dir:= is required")
    scene_dir = Path(os.path.expanduser(arg["scene_dir"])).resolve()
    world = scene_dir / arg["world"]
    for path in (world, scene_dir / "collision_mesh.obj", scene_dir / "ground_plane.json"):
        if not path.is_file():
            raise RuntimeError(f"view_world: missing {path}")
    if not gs_sensors_plugin_found():
        raise RuntimeError("view_world: gs_sensors_gz plugin not on GZ_SIM_SYSTEM_PLUGIN_PATH; "
                           "source <gs_sensors>/install/setup.bash first")
    gs_share = get_package_share_directory("gs_sensors_ros")
    x, y = arg["x"], arg["y"]
    if "auto" in (x, y):
        x, y = (f"{c:.2f}" for c in free_spawn(scene_dir))

    offload = arg["prime_offload"].lower()
    gl_env = {}
    if offload == "true" or (offload == "auto" and shutil.which("nvidia-smi")):
        gl_env = {"__NV_PRIME_RENDER_OFFLOAD": "1", "__GLX_VENDOR_LIBRARY_NAME": "nvidia"}

    verbosity = "4" if arg["verbose"].lower() == "true" else "3"
    lidar = arg["lidar"].lower() == "true"
    robot_args = {
        "front_profile": arg["front_profile"] or default_profile(),
        "x": x, "y": y, "z": arg["z"], "yaw": arg["yaw"],
        "sensor_noise": arg["sensor_noise"],
        "overlay": arg["overlay"],
    }
    if lidar:
        robot_args["robot_xacro"] = str(HERE / "lidar_robot.urdf.xacro")
    has_visuals = "<visual" in world.read_text()
    actions = [
        *([SetEnvironmentVariable("GZ_IP", arg["gz_ip"])] if arg["gz_ip"] else []),
        *([LogInfo(msg=f"view_world: {world.name} has no visuals (an overlay world), so the lidar "
                       "only sees robots and spawned objects; use a --visual-mesh world for the room")]
          if lidar and not has_visuals else []),
        *([LogInfo(msg=f"view_world: overlay:=true in {world.name}, which has visuals; they will be "
                       "painted over the splats (use an assemble_world.py --overlay world)")]
          if arg["overlay"].lower() == "true" and has_visuals else []),
        LogInfo(msg=f"view_world: robot spawns at x={x} y={y} yaw={arg['yaw']}"),
        ExecuteProcess(cmd=["gz", "sim", "-s", "-r", "-v", verbosity, str(world)], additional_env=gl_env,
                       cwd=str(scene_dir), output="screen", name="gz_server"),
        Node(package="ros_gz_bridge", executable="parameter_bridge", name="clock_bridge",
             output="screen", arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"]),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(gs_share, "launch", "gz_robot.launch.py")),
            launch_arguments=robot_args.items()),
        ExecuteProcess(cmd=["python3", str(HERE / "collision_markers.py"),
                            str(scene_dir / "collision_mesh.obj"), str(scene_dir / "ground_plane.json")],
                       output="screen", name="collision_markers"),
    ]
    if lidar:
        actions.append(Node(package="ros_gz_bridge", executable="parameter_bridge", name="lidar_bridge",
                            output="screen", parameters=[{"use_sim_time": True}],
                            arguments=["/robot/lidar/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked"]))
    if arg["gz_gui"].lower() == "true":
        gz_gui = ExecuteProcess(cmd=["gz", "sim", "-g", "-v", verbosity], additional_env=gl_env,
                                output="screen", name="gz_gui")
        actions += [gz_gui, RegisterEventHandler(OnProcessExit(
            target_action=gz_gui, on_exit=[Shutdown(reason="Gazebo GUI closed")]))]

    wait_for_clock = ExecuteProcess(
        cmd=["ros2", "topic", "echo", "--once", "/clock", "rosgraph_msgs/msg/Clock"],
        output="log", name="wait_for_clock")
    nav2 = GroupAction(scoped=True, actions=[
        *[SetEnvironmentVariable(key, value) for key, value in gl_env.items()],
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(gs_share, "launch", "gz_nav2.launch.py")),
            launch_arguments={"rviz": arg["rviz"], "rviz_template": rviz_template(gs_share, lidar)}.items()),
    ])
    def start_nav2(event, context):
        if event.returncode == 0 and not context.is_shutdown:
            return [nav2]
        return []

    actions += [wait_for_clock, RegisterEventHandler(OnProcessExit(target_action=wait_for_clock, on_exit=start_nav2))]

    if arg["teleop"].lower() == "true":
        terminal = next((t for t in TERMINALS if shutil.which(t[0])), None)
        if terminal:
            actions.append(Node(package="teleop_twist_keyboard", executable="teleop_twist_keyboard",
                                name="teleop", prefix=" ".join(terminal), output="screen",
                                remappings=[("cmd_vel", "/robot/cmd_vel")]))
        else:
            actions.append(LogInfo(msg="view_world: no konsole/gnome-terminal/xterm for teleop; run "
                                       "ros2 run teleop_twist_keyboard teleop_twist_keyboard "
                                       "--ros-args -r cmd_vel:=/robot/cmd_vel"))
    return actions


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=default, description=doc) for name, default, doc in ARGS]
        + [OpaqueFunction(function=setup)])
