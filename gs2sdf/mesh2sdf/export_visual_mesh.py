"""Move the full coloured Spirula meshes into the world frame and export them as the scene's visual.

Input: <base>_ground.ply and <base>_noground.ply (Spirula, training frame, vertex colours),
       gs_frame_transform.json (fit_ground_frame.py)
Output: <output_dir>/visual_mesh.obj + visual_mesh.mtl + visual_mesh_palette.png
        (world frame, metres, vertex normals, one colour per triangle from a palette texture)
"""

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

from gs2sdf.common.frame import load_gs_T_world, model_to_world

LEVELS = 64
BLOCKS = 8
SIZE = LEVELS * BLOCKS


def palette_texel(q):
    """Texel (column, row) of a quantised colour: an r x g tile per blue level, BLOCKS x BLOCKS tiles."""
    return q[:, 0] + LEVELS * (q[:, 2] % BLOCKS), q[:, 1] + LEVELS * (q[:, 2] // BLOCKS)


def write_rows(f, fmt, rows, chunk=100_000):
    for i in range(0, len(rows), chunk):
        block = rows[i:i + chunk]
        f.write("".join(fmt % tuple(r) for r in block.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ground_mesh", type=Path)
    parser.add_argument("noground_mesh", type=Path)
    parser.add_argument("gs_frame_transform", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    R, t, s = load_gs_T_world(args.gs_frame_transform)

    mesh = o3d.geometry.TriangleMesh()
    for path in (args.ground_mesh, args.noground_mesh):
        part = o3d.io.read_triangle_mesh(str(path))
        if not part.has_vertex_colors():
            parser.error(f"no vertex colours in {path}")
        mesh += part
    del part
    mesh.vertices = o3d.utility.Vector3dVector(model_to_world(np.asarray(mesh.vertices), R, t, s))
    mesh.compute_vertex_normals()

    vertices = np.asarray(mesh.vertices).copy()
    normals = np.asarray(mesh.vertex_normals).copy()
    faces = np.asarray(mesh.triangles).astype(np.int32)
    vertex_colors = np.asarray(mesh.vertex_colors).copy()
    del mesh

    corner_colors = vertex_colors[faces]
    face_colors = corner_colors.mean(axis=1)
    spread = np.abs(corner_colors - face_colors[:, None]).max(axis=(1, 2)) * 255
    del corner_colors

    q = np.clip(np.rint(face_colors * (LEVELS - 1)), 0, LEVELS - 1).astype(np.int32)
    codes, face_texel = np.unique(q[:, 0] * LEVELS * LEVELS + q[:, 1] * LEVELS + q[:, 2], return_inverse=True)
    del q
    face_texel = face_texel.astype(np.int32)
    used = np.column_stack([codes // (LEVELS * LEVELS), codes // LEVELS % LEVELS, codes % LEVELS])
    col, row = palette_texel(used)

    image = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    every = np.stack(np.meshgrid(np.arange(LEVELS), np.arange(LEVELS), np.arange(LEVELS), indexing="ij"), -1)
    every = every.reshape(-1, 3)
    every_col, every_row = palette_texel(every)
    image[every_row, every_col] = np.rint(every * 255 / (LEVELS - 1)).astype(np.uint8)
    texture_path = args.output_dir / "visual_mesh_palette.png"
    Image.fromarray(image).save(texture_path)

    uv = np.column_stack([(col + 0.5) / SIZE, 1 - (row + 0.5) / SIZE])

    mtl_path = args.output_dir / "visual_mesh.mtl"
    mtl_path.write_text(f"newmtl scene\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd {texture_path.name}\n")

    obj_path = args.output_dir / "visual_mesh.obj"
    corners = np.column_stack([faces[:, 0], face_texel, faces[:, 0], faces[:, 1], face_texel, faces[:, 1],
                               faces[:, 2], face_texel, faces[:, 2]])
    corners += 1
    with obj_path.open("w") as f:
        f.write(f"mtllib {mtl_path.name}\n")
        write_rows(f, "v %.5f %.5f %.5f\n", vertices)
        write_rows(f, "vn %.4f %.4f %.4f\n", normals)
        write_rows(f, "vt %.7f %.7f\n", uv)
        f.write("usemtl scene\n")
        write_rows(f, "f %d/%d/%d %d/%d/%d %d/%d/%d\n", corners)

    quantised = used[face_texel] / (LEVELS - 1)
    quant_err = np.abs(quantised - face_colors).max(axis=1) * 255
    z = vertices[:, 2]
    print(f"Vertices: {len(vertices)}, Triangles: {len(faces)}, palette colours used: {len(codes)}")
    print(f"World z range: {z.min():.3f} .. {z.max():.3f} m")
    print(f"Quantisation error (0-255, max channel): mean {quant_err.mean():.2f}, max {quant_err.max():.2f}")
    print(f"Per-triangle colour spread lost to flat colour (0-255, max channel): "
          f"p50 {np.median(spread):.1f}, p90 {np.percentile(spread, 90):.1f}, p99 {np.percentile(spread, 99):.1f}")
    print(f"Wrote {obj_path}, {mtl_path}, {texture_path}")


if __name__ == "__main__":
    main()
