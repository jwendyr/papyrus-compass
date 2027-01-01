"""Load cropped level-0 Zarr arrays."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import numcodecs
import numpy as np
import requests

def read_roi(source, center, width):
    """Read one aligned ZYX crop from a local or HTTP Zarr v2 array."""
    source = str(source)
    remote = source.startswith(("https://", "http://"))

    def read_member(name, *, optional=False):
        if not remote:
            try:
                return (Path(source) / name).read_bytes()
            except FileNotFoundError:
                if optional:
                    return None
                raise
        url = source.rstrip("/") + "/" + name
        for attempt in range(3):
            try:
                response = requests.get(url, timeout=35)
                if optional and response.status_code == 404:
                    return None
                response.raise_for_status()
                return response.content
            except requests.RequestException:
                if attempt == 2:
                    raise

    header = json.loads(read_member(".zarray"))
    shape = np.asarray(header["shape"])
    steps = np.asarray(header["chunks"])
    dtype = np.dtype(header["dtype"])
    if header.get("zarr_format") != 2 or shape.shape != (3,) or header.get("filters"):
        raise ValueError(f"Expected a three-dimensional Zarr v2 array without filters: {source}")
    center = np.asarray(center)
    if center.shape != (3,) or not ((center >= 0) & (center < shape)).all():
        raise ValueError(f"Anchor is outside the ZYX volume: {source}")
    lo = center - width // 2
    hi = lo + width
    ranges = [range(max(0, a // c), (min(b, s) - 1) // c + 1)
              for a, b, c, s in zip(lo, hi, steps, shape)]
    codec = numcodecs.get_codec(header["compressor"]) if header["compressor"] else None
    view = np.full((width,) * 3, header["fill_value"] or 0, dtype)
    def read(index):
        key = header.get("dimension_separator", ".").join(map(str, index))
        encoded = read_member(key, optional=True)
        if encoded is None:
            return
        data = codec.decode(encoded) if codec else encoded
        block = np.frombuffer(data, dtype).reshape(tuple(steps), order=header["order"])
        origin = np.array(index) * steps
        a = np.maximum(origin, lo)
        b = np.minimum(origin + steps, hi)
        view[tuple(slice(p, q) for p, q in zip(a - lo, b - lo))] = block[
            tuple(slice(p, q) for p, q in zip(a - origin, b - origin))]
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(read, product(*ranges)))
    return view
