"""Replay GrowPatch-guided refinement on aligned ATLAS inputs."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree

import mesh_geometry as bench
from growpatch_guided import trace_guided
from score_sample_crop import score_full_area, score_region
from render_guided_surface import sample_surface


def intersect(triangles, z):
    for face in triangles:
        hits = [
            a[1:][::-1] + ((z - a[0]) / (b[0] - a[0])) * (b[1:][::-1] - a[1:][::-1])
            for a, b in zip(face, np.roll(face, -1, axis=0))
            if min(a[0], b[0]) <= z < max(a[0], b[0])
        ]
        if len(hits) == 2:
            yield hits


def evaluate(case, mesh_path, crops, refs, panels, surface_panels, audit, annulus, show_reference, radius):
    anchor = bench.ANCHOR
    with np.load(crops / f"{case}.npz") as crop, np.load(refs / f"{case}.npz") as ref:
        ct, m7 = crop["ct"], crop["m7"]
        origin = crop["anchor_zyx"] - anchor
        voxel_um = float(crop["voxel_um"])
        if str(crop["id"]) != str(ref["id"]) or not np.array_equal(origin, ref["lower"]):
            raise ValueError(f"Crop and reference mismatch for {case}")
        if ct.shape != (384,) * 3 or m7.shape != ct.shape:
            raise ValueError(f"Expected aligned 384³ volumes for {case}")
        grid = ref["grid"].astype(float) - origin
        valid = ref["valid"].copy()

    normal = np.cross(*np.gradient(grid, axis=(0, 1)))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-9
    valid[1:-1, 1:-1] &= valid[2:, 1:-1] & valid[:-2, 1:-1] & valid[1:-1, 2:] & valid[1:-1, :-2]
    valid[[0, -1]] = False
    valid[:, [0, -1]] = False
    valid &= np.linalg.norm(grid - anchor, axis=-1) <= radius
    reference, normals = grid[valid], normal[valid]
    if not len(reference):
        raise ValueError(f"No reference samples in evaluation region for {case}")
    tree = cKDTree(reference)
    reference_lines = []
    if show_reference:
        ref_points, ref_faces = bench.mesh_faces(np.where(valid[..., None], grid, -1))
        reference_lines = list(intersect(ref_points[ref_faces], 192))

    native = bench.read_mesh(mesh_path)
    coarse = np.where((native >= 0).all(-1)[..., None], native - origin, -1)
    patch = bench.ct_seed_plane(m7, anchor)
    window = 80 if radius == 76 else 160
    lo_px, hi_px = 192 - window, 192 + window
    xy = ct[192, lo_px:hi_px, lo_px:hi_px]
    lo, hi = np.percentile(xy, [2, 98])
    results = {}
    rendered = []
    for panel, variant in zip(panels, ("VC3D normal grid", "VC3D resampled", "VC3D refined")):
        mesh = coarse
        if variant != "VC3D normal grid":
            mesh = trace_guided(anchor, patch, coarse, ct, m7, refine=variant == "VC3D refined",
                                extent=max(84, radius + 4))
        mesh = np.where(((mesh >= 0) & (mesh < 384)).all(-1)[..., None], mesh, -1)
        points, faces = bench.mesh_faces(mesh)
        if variant != "VC3D normal grid":
            triangles = points[faces]
            lengths = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
            faces = faces[(lengths <= 6.7).all(axis=1)]
        components = bench.comps(points, faces)
        scores = dict(f1=0., rec=0., prec=0., area=0., fine_sample_f1=0.)
        selected = faces[:0]
        if components:
            selected = min(components, key=lambda f: cKDTree(bench.samples(points, f)[0]).query(anchor)[0])
            scores = score_region(points, selected, reference, normals, tree, spacing=.75, radius=radius)
            scores["fine_sample_f1"] = score_region(points, selected, reference, normals, tree, spacing=.4,
                                                    radius=radius)["f1"]
        results[variant] = scores
        if audit is not None:
            audit[variant] = score_full_area(points, selected, reference, tree, radius=radius)
            annulus[variant] = score_full_area(points, selected, reference, tree, exclude_inner=30, radius=radius)
        rendered.append(sample_surface(ct, points, selected, patch, anchor, radius=radius))
        panel.imshow(xy, cmap="gray", vmin=lo, vmax=hi,
                     extent=(lo_px-.5, hi_px-.5, hi_px-.5, lo_px-.5))
        panel.add_collection(LineCollection(list(intersect(points[selected], 192)), colors="#56e0d3"))
        if show_reference:
            panel.add_collection(LineCollection(reference_lines, colors="#ffbf66", linewidths=.85,
                                                linestyles=(0, (2, 2))))
        panel.plot(192, 192, "+", color="white")
        panel.set(xlim=(lo_px, hi_px), ylim=(hi_px, lo_px), title=f"{case[2:]} | {variant} | F1 {scores['f1']:.3f}")
        panel.axis("off")
    pixel_values = np.concatenate([image[np.isfinite(image)] for image in rendered])
    low, high = np.percentile(pixel_values, [2, 98]) if pixel_values.size else (0, 255)
    scale_px = 250 / voxel_um
    labels = ("GrowPatch", "Resampling control", "GrowPatch + Compass")
    for panel, label, image in zip(surface_panels, labels, rendered):
        panel.set_facecolor("#162025")
        panel.imshow(image, cmap="gray", vmin=low, vmax=high)
        scale_y = 2 * radius - 9
        panel.plot([7, 7+scale_px], [scale_y, scale_y], color="#56e0d3", linewidth=2)
        panel.text(7, scale_y-6, "0.25 mm", color="#56e0d3", fontsize=8)
        panel.set_title(f"{case[2:]} | {label}")
        panel.set_xticks([])
        panel.set_yticks([])
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("crops", "references", "output"):
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("--case", nargs=2, metavar=("ID", "GROWPATCH_TIFXYZ"), action="append", required=True)
    cli.add_argument("--tolerance-audit", action="store_true", help="Score all sampled mesh area at 2 to 6 voxels.")
    cli.add_argument("--show-reference", action="store_true", help="Overlay ATLAS target labels on the XY figure.")
    cli.add_argument("--radius", type=int, choices=(76, 152), default=76,
                     help="Evaluation radius in voxels. The 152-voxel test needs the full 384³ Zarr crops.")
    args = cli.parse_args()
    bench.R = float("inf")
    args.output.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(len(args.case), 3, figsize=(12, 3 * len(args.case)), squeeze=False,
                             layout="constrained")
    surface_fig, surfaces = plt.subplots(len(args.case), 3, figsize=(12, 3.6 * len(args.case)),
                                          squeeze=False, layout="constrained")
    audit = {} if args.tolerance_audit else None
    annulus = {} if args.tolerance_audit else None
    results = {
        case: evaluate(case, Path(path), args.crops, args.references, row, surface_row,
                       audit.setdefault(case, {}) if audit is not None else None,
                       annulus.setdefault(case, {}) if annulus is not None else None,
                       args.show_reference, args.radius)
        for (case, path), row, surface_row in zip(args.case, axes, surfaces)
    }
    (args.output / "scores.json").write_text(json.dumps(results, indent=2) + "\n")
    if audit is not None:
        (args.output / "tolerance-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        (args.output / "annulus-audit.json").write_text(json.dumps(annulus, indent=2) + "\n")
    if args.show_reference:
        fig.suptitle("Same CT slice and anchor | Teal: reconstructed mesh · Gold dashed: ATLAS target", fontsize=13)
    fig.savefig(args.output / "ct-xy.png", dpi=150)
    surface_fig.suptitle("CT sampled on each reconstructed sheet in the same viewing plane", fontsize=14)
    surface_fig.savefig(args.output / "ct-surface.png", dpi=180)
    plt.close(fig)
    plt.close(surface_fig)


if __name__ == "__main__":
    main()
