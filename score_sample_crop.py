"""Score surfaces using area-weighted quadrature clipped at the sample level."""
import numpy as np
from scipy.spatial import cKDTree
from mesh_geometry import samples


def sample_region(points, triangles, spacing, *, radius=76):
    vertices = points[triangles]
    lo = vertices.min(axis=1)
    hi = vertices.max(axis=1)
    outside = np.maximum(np.maximum(lo-192, 192-hi), 0)
    intersects = np.linalg.norm(outside, axis=1) <= radius
    if not intersects.any():
        return np.empty((0, 3)), np.empty(0)
    cloud, weights = samples(points, triangles[intersects], step=spacing)
    keep = np.linalg.norm(cloud-192, axis=1) <= radius
    return cloud[keep], weights[keep]


def score_region(points, triangles, reference, normals, ref_tree, *, spacing, radius=76):
    cloud, weights = sample_region(points, triangles, spacing, radius=radius)
    if not len(cloud):
        return dict(f1=0., rec=0., prec=0., area=0.)
    rec = float((cKDTree(cloud).query(reference)[0] <= 4).mean())
    distances, idx = ref_tree.query(cloud)
    normal_distance = np.abs(((cloud-reference[idx]) * normals[idx]).sum(1))
    tangential = np.sqrt(np.maximum(distances**2 - normal_distance**2, 0))
    comparable = tangential <= 4
    denom = weights[comparable].sum()
    prec = float(weights[comparable & (distances<=4)].sum()/denom) if denom else 0.
    f1 = 2*prec*rec/(prec+rec) if prec+rec else 0.
    return dict(f1=f1, rec=rec, prec=prec, area=float(weights.sum()))


def score_full_area(points, triangles, reference, ref_tree, *, spacing=.75, exclude_inner=0, radius=76):
    """Sweep distance tolerances using the entire in-radius sampled mesh area."""
    cloud, weights = sample_region(points, triangles, spacing, radius=radius)
    if exclude_inner:
        keep = np.linalg.norm(cloud - 192, axis=1) > exclude_inner
        cloud, weights = cloud[keep], weights[keep]
        reference = reference[np.linalg.norm(reference - 192, axis=1) > exclude_inner]
        ref_tree = cKDTree(reference)
    area = float(weights.sum())
    comparable = area > 0 and len(reference) > 0
    if comparable:
        reference_distance = cKDTree(cloud).query(reference)[0]
        surface_distance = ref_tree.query(cloud)[0]
    results = {}
    for tolerance in (2, 3, 4, 5, 6):
        overlap = float(weights[surface_distance <= tolerance].sum()) if comparable else 0.
        precision = overlap / area if area else 0.
        recall = float((reference_distance <= tolerance).mean()) if comparable else 0.
        f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.
        results[str(tolerance)] = dict(f1=f1, rec=recall, prec=precision, target_area=overlap, area=area)
    return results
