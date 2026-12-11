"""Assemble the Gazebo world: floor plane, static scene collider, gs_sensors plugin block.

Input: collision_mesh.obj (export_collision_mesh.py), ground_plane.json and
       gs_frame_transform.json (fit_ground_frame.py), the splat .ply,
       optionally visual_mesh.obj (export_visual_mesh.py) and Spirula's ground split
Output: <output_dir>/<--output-name, default world.sdf> (SDF 1.9, gz-sim)

Visuals, one of:
  default        the collision mesh and plane, in plain materials
  --visual-mesh  the coloured mesh for the whole scene (floor included); Gazebo sensors
                 such as gpu_lidar see it. Unlit (emissive): its colours as captured, without
                 Gazebo's lighting on top; --lit shades them with the sun instead
  --overlay      none on the scan geometry, plus ambient light: the world for gs_camera
                 <overlay>, where Gazebo-rendered objects are merged into the splat images
                 and any scan visual would be painted over the splats
"""

import argparse
import json
import os
from pathlib import Path
from xml.sax.saxutils import escape

MATERIAL = """<material>
            <ambient>{r} {g} {b} 1</ambient>
            <diffuse>{r} {g} {b} 1</diffuse>
            <specular>0.1 0.1 0.1 1</specular>
          </material>"""

OVERLAY_SCENE = """
    <scene>
      <ambient>0.55 0.55 0.55 1</ambient>
      <background>0.7 0.7 0.7 1</background>
      <grid>false</grid>
    </scene>"""

WORLD_TEMPLATE = """<?xml version="1.0"?>
<sdf version="1.9">
  <world name="{world_name}">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>{real_time_factor}</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gs_sensors_gz" name="gs_sensors_gz::GsCameraSystem">
      <model>{model}</model>
      <gs_frame_transform>{gs_frame_transform}</gs_frame_transform>{scene_options}
    </plugin>
{scene}
    <light type="directional" name="sun">
      <cast_shadows>{cast_shadows}</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.5 0.1 -0.9</direction>
    </light>

    <model name="floor">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>{floor_x} {floor_y}</size></plane></geometry>
        </collision>{floor_visual}
      </link>
    </model>

    <model name="scene">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><mesh><uri>{mesh_uri}</uri></mesh></geometry>
        </collision>{scene_visual}
      </link>
    </model>
  </world>
</sdf>
"""

FLOOR_VISUAL = """
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>{floor_x} {floor_y}</size></plane></geometry>
          {material}
        </visual>"""

UNLIT_MATERIAL = """
          <material>
            <ambient>0 0 0 1</ambient>
            <diffuse>0 0 0 1</diffuse>
            <specular>0 0 0 1</specular>
            <emissive>1 1 1 1</emissive>
            <pbr><metal>
              <emissive_map>{texture}</emissive_map>
              <metalness>0</metalness>
              <roughness>1</roughness>
            </metal></pbr>
          </material>"""

SCENE_VISUAL = """
        <visual name="visual">
          <geometry><mesh><uri>{uri}</uri></mesh></geometry>{material}
        </visual>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("collision_mesh", type=Path)
    parser.add_argument("ground_plane", type=Path)
    parser.add_argument("gs_frame_transform", type=Path)
    parser.add_argument("splat_ply", type=Path)
    parser.add_argument("output_dir", type=Path)
    visuals = parser.add_mutually_exclusive_group()
    visuals.add_argument("--visual-mesh", type=Path, help="coloured visual for the whole scene")
    visuals.add_argument("--overlay", action="store_true", help="no scan visuals, for gs_camera <overlay>")
    parser.add_argument("--lit", action="store_true",
                        help="with --visual-mesh: the OBJ's own lit material instead of the unlit emissive one")
    parser.add_argument("--ground-mesh", type=Path,
                        help="Spirula's <base>_ground.ply (training frame), for gs_sensors' ground layer "
                             "under overlay objects; goes with --noground-mesh")
    parser.add_argument("--noground-mesh", type=Path, help="Spirula's <base>_noground.ply (training frame)")
    parser.add_argument("--output-name", default="world.sdf")
    parser.add_argument("--world-name", default="gs_world")
    parser.add_argument("--real-time-factor", type=float, default=1.0)
    parser.add_argument("--scene-option", action="append", default=[], metavar="KEY=VALUE",
                        help="gs_sensors scene option, e.g. build_index=true; repeatable")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.lit and not args.visual_mesh:
        parser.error("--lit goes with --visual-mesh")
    if bool(args.ground_mesh) != bool(args.noground_mesh):
        parser.error("--ground-mesh and --noground-mesh go together")
    optional = [p for p in (args.visual_mesh, args.ground_mesh, args.noground_mesh) if p]
    for path in (args.collision_mesh, args.ground_plane, args.gs_frame_transform, args.splat_ply, *optional):
        if not path.is_file():
            parser.error(f"not a file: {path}")

    scene_options = ""
    for key, path in (("ground_mesh", args.ground_mesh), ("noground_mesh", args.noground_mesh)):
        if path:
            scene_options += f"\n      <{key}>{escape(str(path.resolve()))}</{key}>"
    for option in args.scene_option:
        key, sep, value = option.partition("=")
        if not sep or not key:
            parser.error(f"--scene-option must be KEY=VALUE: {option}")
        scene_options += f"\n      <{key}>{escape(value)}</{key}>"

    floor_x, floor_y = json.loads(args.ground_plane.read_text())["size_m"]

    def uri(path):
        return escape(os.path.relpath(path.resolve(), args.output_dir.resolve()))

    if args.overlay:
        floor_visual, scene_visual = "", ""
    elif args.visual_mesh:
        floor_visual = ""
        material = ""
        if not args.lit:
            mtl = args.visual_mesh.with_suffix(".mtl")
            texture = next(line.split(None, 1)[1].strip() for line in mtl.read_text().splitlines()
                           if line.startswith("map_Kd"))
            material = UNLIT_MATERIAL.format(texture=uri(mtl.parent / texture))
        scene_visual = SCENE_VISUAL.format(uri=uri(args.visual_mesh), material=material)
    else:
        floor_visual = FLOOR_VISUAL.format(floor_x=floor_x, floor_y=floor_y,
                                           material=MATERIAL.format(r=0.65, g=0.58, b=0.45))
        scene_visual = SCENE_VISUAL.format(uri=uri(args.collision_mesh),
                                           material="\n          " + MATERIAL.format(r=0.65, g=0.7, b=0.75))

    world = WORLD_TEMPLATE.format(
        world_name=args.world_name,
        real_time_factor=args.real_time_factor,
        model=escape(str(args.splat_ply.resolve())),
        gs_frame_transform=escape(str(args.gs_frame_transform.resolve())),
        scene_options=scene_options,
        scene=OVERLAY_SCENE if args.overlay else "",
        cast_shadows="false" if args.overlay else "true",
        floor_x=floor_x,
        floor_y=floor_y,
        floor_visual=floor_visual,
        mesh_uri=uri(args.collision_mesh),
        scene_visual=scene_visual,
    )

    path = args.output_dir / args.output_name
    path.write_text(world)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
