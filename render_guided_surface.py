"""Sample real CT on the actual evaluated mesh faces in a common seed frame."""
import numpy as np
from scipy.ndimage import map_coordinates


def sample_surface(ct, points, faces, patch, anchor, radius=76):
    u = (patch[2, 1] - patch[0, 1]) / 8
    v = (patch[1, 2] - patch[1, 0]) / 8
    frame = np.stack([u, v, np.cross(u, v)])
    positions = (points - anchor) @ frame.T
    width = 2 * radius + 1
    depth = np.full((width, width), np.nan)
    for p, q, r in positions[faces]:
        lo = np.maximum(np.ceil(np.minimum(np.minimum(p[:2], q[:2]), r[:2])).astype(int), -radius)
        hi = np.minimum(np.floor(np.maximum(np.maximum(p[:2], q[:2]), r[:2])).astype(int), radius)
        if (hi < lo).any():
            continue
        e, f = q - p, r - p
        determinant = e[0]*f[1] - e[1]*f[0]
        if abs(determinant) < 1e-8:
            continue
        a, b = np.meshgrid(np.arange(lo[0], hi[0]+1), np.arange(lo[1], hi[1]+1), indexing="ij")
        dx, dy = a-p[0], b-p[1]
        s = (dx*f[1] - dy*f[0]) / determinant
        t = (e[0]*dy - e[1]*dx) / determinant
        z = p[2] + s*e[2] + t*f[2]
        inside = (s >= -1e-6) & (t >= -1e-6) & (s+t <= 1+1e-6)
        inside &= a*a + b*b + z*z <= radius*radius
        existing = depth[a+radius,b+radius]
        keep = inside & (~np.isfinite(existing) | (np.abs(z) < np.abs(existing)))
        depth[a[keep]+radius,b[keep]+radius] = z[keep]
    a, b = np.indices(depth.shape) - radius
    valid = np.isfinite(depth)
    xyz = anchor + a[valid,None]*u + b[valid,None]*v + depth[valid,None]*frame[2]
    image = np.full(depth.shape, np.nan)
    if valid.any():
        image[valid] = map_coordinates(ct, xyz.T, output=np.float32, order=1, mode="nearest")
    return image
