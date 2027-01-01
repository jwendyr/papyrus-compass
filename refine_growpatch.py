"""Refine a GrowPatch mesh and export the result without using benchmark labels."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import mesh_geometry as bench
from growpatch_guided import trace_guided
from mesh_geometry import write_mesh


def export_refinement(ct, m7, scan_anchor, growpatch_path, output):
    anchor = bench.ANCHOR
    if ct.shape != (384,) * 3 or m7.shape != ct.shape or scan_anchor.shape != (3,):
        raise ValueError("Expected aligned 384³ CT and M7 arrays and anchor_zyx in scan coordinates.")
    origin = scan_anchor - anchor
    native = bench.read_mesh(growpatch_path)
    coarse = np.where((native >= 0).all(-1)[..., None], native - origin, -1)
    grid = trace_guided(anchor, bench.ct_seed_plane(m7, anchor), coarse, ct, m7, refine=True)
    valid = ((grid >= 0) & (grid < 384)).all(-1)
    grid = np.where(valid[..., None], grid, -1)
    points, faces = bench.mesh_faces(grid)
    triangles = points[faces]
    lengths = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
    faces = faces[(lengths <= 6.7).all(axis=1)]
    bench.R = float("inf")
    components = bench.comps(points, faces)
    if not components:
        raise ValueError("Refinement yielded no connected mesh faces.")
    selected = min(components, key=lambda f: cKDTree(bench.samples(points, f)[0]).query(anchor)[0])

    output.mkdir(parents=True, exist_ok=False)
    scan_grid = np.where(valid[..., None], grid + origin, -1)
    write_mesh(output / "refined.tifxyz", scan_grid[..., ::-1], 0.25)
    used, inverse = np.unique(selected, return_inverse=True)
    xyz = (points[used] + origin)[..., ::-1]
    with (output / "refined-guarded.obj").open("w", encoding="ascii") as stream:
        stream.write("# Global scan XYZ in voxels. Anchor-nearest component with the benchmark edge guard.\n")
        np.savetxt(stream, xyz, fmt="v %.7f %.7f %.7f")
        np.savetxt(stream, inverse.reshape(-1, 3)+1, fmt="f %d %d %d")
    stats = {
        "anchor_scan_zyx": scan_anchor.tolist(),
        "grid_vertices": int(valid.sum()),
        "guarded_obj_faces": int(len(selected)),
        "guarded_obj_vertices": int(len(used)),
    }
    (output / "export.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--crop", type=Path, help="Aligned CT and M7 NPZ.")
    source.add_argument("--ct-zarr", help="Local path or HTTP URL to the level-0 CT Zarr v2 array.")
    cli.add_argument("--m7-zarr", help="Matching local path or URL to the level-0 M7 Zarr v2 array.")
    cli.add_argument("--anchor-zyx", nargs=3, type=int, metavar=("Z", "Y", "X"),
                     help="Crop center in global scan voxel coordinates when reading Zarr.")
    cli.add_argument("--growpatch", type=Path, required=True, help="Input mesh directory with x/y/z.tif.")
    cli.add_argument("--output", type=Path, required=True, help="Fresh directory for output meshes.")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output directory.")
    if args.crop:
        if args.m7_zarr or args.anchor_zyx is not None:
            cli.error("Do not supply Zarr options with --crop.")
        with np.load(args.crop) as crop:
            ct, m7, scan_anchor = crop["ct"], crop["m7"], crop["anchor_zyx"]
    else:
        if not args.m7_zarr or args.anchor_zyx is None:
            cli.error("--ct-zarr requires --m7-zarr and --anchor-zyx.")
        from zarr_inputs import read_roi

        scan_anchor = np.asarray(args.anchor_zyx)
        ct = read_roi(args.ct_zarr, scan_anchor, 384)
        m7 = read_roi(args.m7_zarr, scan_anchor, 384)
    export_refinement(ct, m7, scan_anchor, args.growpatch, args.output)


if __name__ == "__main__":
    main()
