"""Fingerprint NPZ array contents independently of ZIP compression."""
import hashlib
import json
import numpy as np


def content_hash(path):
    digest = hashlib.sha256()
    with np.load(path, allow_pickle=False) as archive:
        for name in sorted(archive.files):
            array = archive[name]
            digest.update(json.dumps([name, array.dtype.str, array.shape]).encode("utf8"))
            digest.update(array.tobytes(order="C"))
    return digest.hexdigest()
