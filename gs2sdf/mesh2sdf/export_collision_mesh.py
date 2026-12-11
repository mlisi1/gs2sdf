"""Move the decimated mesh into the world frame and export it as the static collider.

Input: decimated_mesh.ply (decimate_mesh.py, training frame),
       gs_frame_transform.json (fit_ground_frame.py)
Output: <output_dir>/collision_mesh.obj (world frame, metres, vertex normals, no colours)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("decimated_mesh", type=Path)
    parser.add_argument("gs_frame_transform", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    gs_T_world = json.loads(args.gs_frame_transform.read_text())["gs_T_world"]
    R = np.array(gs_T_world["rotation"])
    t = np.array(gs_T_world["translation"])
    s = gs_T_world["scale"]

    mesh = o3d.io.read_triangle_mesh(str(args.decimated_mesh))
    model_points = np.asarray(mesh.vertices)
    collider = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector((model_points / s - t) @ R),
        mesh.triangles,
    )

    collider.compute_vertex_normals()
    collider.triangle_normals = o3d.utility.Vector3dVector()

    path = args.output_dir / "collision_mesh.obj"
    o3d.io.write_triangle_mesh(str(path), collider, write_vertex_colors=False)

    z = np.asarray(collider.vertices)[:, 2]
    print(f"Vertices: {len(collider.vertices)}, Triangles: {len(collider.triangles)}")
    print(f"World z range: {z.min():.3f} .. {z.max():.3f} m")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
