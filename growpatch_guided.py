"""Refine GrowPatch on the Compass seed plane with bounded CT and M7 offsets."""
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree


def trace_guided(anchor, patch, coarse, ct, m7, refine, *, extent=84):
    u = (patch[2, 1] - patch[0, 1]) / 8
    v = (patch[1, 2] - patch[1, 0]) / 8
    normal = np.cross(u, v)
    basis = np.stack([u, v, normal])
    points = (coarse[(coarse >= 0).all(axis=-1)] - anchor) @ basis.T
    # Retain the depth closest to the anchor plane for duplicate projected nodes.
    points = points[np.argsort(np.abs(points[:, 2]))]
    _, unique = np.unique(np.round(points[:, :2], 3), axis=0, return_index=True)
    points = points[unique]
    span = np.arange(-extent, extent + 1, 4)
    uv = np.stack(np.meshgrid(span, span, indexing="ij"), axis=-1)
    depth = LinearNDInterpolator(points[:, :2], points[:, 2])(uv)
    ok = np.isfinite(depth) & (cKDTree(points[:, :2]).query(uv)[0] <= 18)
    xyz = anchor + uv @ basis[:2] + np.where(ok, depth, 0)[..., None] * normal
    if refine and ok.any():
        offsets = np.arange(-3, 3.1, .5)
        candidates = xyz[..., None, :] + offsets[:, None] * normal
        coords = np.moveaxis(candidates, -1, 0)
        surface = np.empty((*ok.shape, len(offsets)), dtype="f4")
        for volume, weight in ((m7,.7),(ct,.3)):
            cv = map_coordinates(gaussian_filter(volume.astype("f4"), .85), coords, order=1)
            cv -= gaussian_filter(cv, 2, axes=(2,))
            if weight == .7:
                surface[:] = weight * cv
            else:
                surface += weight * cv
        selected = offsets[np.argmax(surface - .6 * offsets**2, axis=2)]
        smooth = gaussian_filter(selected*ok, .8) / np.maximum(gaussian_filter(ok.astype(float), .8), 1e-6)
        xyz += smooth[..., None] * normal
    xyz[~ok] = -1
    return xyz
