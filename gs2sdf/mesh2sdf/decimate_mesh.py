"""Quadric-error decimation of the non-ground mesh, whole scene as one mesh.

Input: <base>_noground.ply (spirula mesh --ground-prompt, training frame)
Output (training frame, in output_dir):
  decimated_mesh.ply
  decimated_self_intersections.ply  vertices of self-intersecting triangles red
                                    (skipped with --no-self-intersection-check)
"""

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def report(name, mesh):
    sizes = np.asarray(mesh.cluster_connected_triangles()[1])
    print(
        f"{name}: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles, "
        f"{len(sizes)} components (largest {sizes.max()}), "
        f"edge-manifold {mesh.is_edge_manifold()}, vertex-manifold {mesh.is_vertex_manifold()}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("noground_mesh", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--target-triangles", type=int, required=True)
    parser.add_argument("--boundary-weight", type=float, default=1.0)
    parser.add_argument("--no-self-intersection-check", action="store_true",
                        help="skip the self-intersection report, most of this step's run time")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mesh = o3d.io.read_triangle_mesh(str(args.noground_mesh))
    report("input", mesh)

    decimated = mesh.simplify_quadric_decimation(args.target_triangles, boundary_weight=args.boundary_weight)
    decimated.remove_unreferenced_vertices()
    report("decimated", decimated)

    path = args.output_dir / "decimated_mesh.ply"
    o3d.io.write_triangle_mesh(str(path), decimated)
    print(f"Wrote {path}")

    if args.no_self_intersection_check:
        print("self-intersection check skipped")
        return
    pairs = np.asarray(decimated.get_self_intersecting_triangles())
    n_triangles = len(np.unique(pairs)) if len(pairs) else 0
    print(f"self-intersecting: {len(pairs)} pairs, {n_triangles} triangles "
          f"({100 * n_triangles / len(decimated.triangles):.2f}%)")

    colors = np.full((len(decimated.vertices), 3), 0.75)
    if len(pairs):
        colors[np.asarray(decimated.triangles)[np.unique(pairs)].ravel()] = [0.9, 0.1, 0.1]
    decimated.vertex_colors = o3d.utility.Vector3dVector(colors)
    path = args.output_dir / "decimated_self_intersections.ply"
    o3d.io.write_triangle_mesh(str(path), decimated)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
