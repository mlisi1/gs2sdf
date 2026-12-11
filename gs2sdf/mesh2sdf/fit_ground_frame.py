"""Fit the floor plane to Spirula's ground mesh and define the world frame.

Input: <base>_ground.ply, <base>_noground.ply (spirula mesh --ground-prompt,
       training frame)
Output (in output_dir):
  gs_frame_transform.json  gs_T_world in gs_sensors' schema (world -> model)
  ground_plane.json        floor size in metres, fitted plane, fit statistics
  world_preview.ply        both meshes in the world frame, ground vertices
                           coloured by distance from the plane
  floor_rect.ply           the floor rectangle at z = 0
"""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from gs2sdf.common.frame import model_to_world


def least_squares_plane(points):
    centroid = points.mean(axis=0)
    offsets = points - centroid
    return centroid, np.linalg.eigh(offsets.T @ offsets)[1][:, 0]


def fit_plane(points, distance_threshold, max_rounds=20):
    """Least squares on all points, then refits on the points within a trim distance that halves
    from 10x distance_threshold down to distance_threshold, repeated there until the inliers stop changing."""
    centroid, normal = least_squares_plane(points)
    inliers = None
    trim = 10 * distance_threshold
    for _ in range(max_rounds):
        new = np.flatnonzero(np.abs((points - centroid) @ normal) < trim)
        if trim == distance_threshold and inliers is not None and np.array_equal(new, inliers):
            break
        inliers = new
        centroid, normal = least_squares_plane(points[inliers])
        trim = max(trim / 2, distance_threshold)
    return centroid, normal, inliers


def world_axes(normal):
    x = np.array([1.0, 0.0, 0.0])
    if abs(normal @ x) > 0.9:
        x = np.array([0.0, 1.0, 0.0])
    x = x - (x @ normal) * normal
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(normal, x), normal])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ground_mesh", type=Path)
    parser.add_argument("noground_mesh", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--model-units-per-metre", type=float, default=1.0)
    parser.add_argument("--distance-threshold", type=float, default=0.03,
                        help="final trim distance of the plane fit (inliers), model units")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    s = args.model_units_per_metre

    ground = o3d.io.read_triangle_mesh(str(args.ground_mesh))
    noground = o3d.io.read_triangle_mesh(str(args.noground_mesh))
    ground_vertices = np.asarray(ground.vertices, dtype=np.float64)

    centroid, normal, inliers = fit_plane(ground_vertices, args.distance_threshold)
    ground.compute_triangle_normals()
    if np.asarray(ground.triangle_normals).sum(axis=0) @ normal < 0:
        normal = -normal

    R = world_axes(normal)
    uv = (ground_vertices[inliers] - centroid) @ R[:, :2]
    uv_min, uv_max = uv.min(axis=0), uv.max(axis=0)
    origin = centroid + R[:, :2] @ ((uv_min + uv_max) / 2)
    size_m = (uv_max - uv_min) / s

    t = origin / s

    def to_world(points):
        return model_to_world(points, R, t, s)

    gs_T_world = {"rotation": R.tolist(), "translation": t.tolist(), "scale": s}
    (args.output_dir / "gs_frame_transform.json").write_text(json.dumps({"gs_T_world": gs_T_world}, indent=2))

    ground_z = to_world(ground_vertices)[:, 2]
    noground_z = to_world(np.asarray(noground.vertices))[:, 2]
    abs_residual_m = np.abs(ground_z)
    threshold_m = args.distance_threshold / s
    stats = {
        "inlier_fraction": float(len(inliers) / len(ground_vertices)),
        "abs_residual_m_p50_p90_p99": np.percentile(abs_residual_m, [50, 90, 99]).tolist(),
        "ground_fraction_above_0.1m": float((ground_z > 0.1).mean()),
        "ground_fraction_below_-0.1m": float((ground_z < -0.1).mean()),
        "noground_fraction_below_-0.1m": float((noground_z < -0.1).mean()),
        "noground_max_z_m": float(noground_z.max()),
    }
    plane = {
        "size_m": size_m.tolist(),
        "model_frame": {"point": origin.tolist(), "normal": normal.tolist()},
        "model_units_per_metre": s,
        "distance_threshold_model_units": args.distance_threshold,
        "stats": stats,
    }
    (args.output_dir / "ground_plane.json").write_text(json.dumps(plane, indent=2))

    redness = np.clip(abs_residual_m / (5 * threshold_m), 0.0, 1.0)[:, None]
    ground.vertices = o3d.utility.Vector3dVector(to_world(ground_vertices))
    ground.vertex_colors = o3d.utility.Vector3dVector((1 - redness) * [0.75, 0.75, 0.75] + redness * [0.9, 0.1, 0.1])
    ground.vertex_normals = o3d.utility.Vector3dVector()
    noground.vertices = o3d.utility.Vector3dVector(to_world(np.asarray(noground.vertices)))
    noground.vertex_normals = o3d.utility.Vector3dVector()
    if not noground.has_vertex_colors():
        noground.paint_uniform_color([0.5, 0.6, 0.8])
    o3d.io.write_triangle_mesh(str(args.output_dir / "world_preview.ply"), ground + noground)

    hx, hy = size_m / 2
    rect = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]]),
        o3d.utility.Vector3iVector([[0, 1, 2], [0, 2, 3]]),
    )
    rect.paint_uniform_color([0.2, 0.8, 0.2])
    o3d.io.write_triangle_mesh(str(args.output_dir / "floor_rect.ply"), rect)

    print(f"Floor normal (model frame): {np.round(normal, 4).tolist()}")
    print(f"Floor size: {size_m[0]:.2f} x {size_m[1]:.2f} m (model units per metre: {s})")
    for key, value in stats.items():
        print(f"{key}: {np.round(value, 4).tolist()}")
    print(f"Wrote {args.output_dir}")


if __name__ == "__main__":
    main()
