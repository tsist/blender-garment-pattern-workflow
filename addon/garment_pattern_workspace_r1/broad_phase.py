"""Optional order-preserving broad phase for the existing Windows contact kernel."""
import ctypes
from pathlib import Path
import sys
import numpy as np


def _load():
    if sys.platform != 'win32' or ctypes.sizeof(ctypes.c_void_p) != 8:
        return None
    try:
        dll = ctypes.CDLL(str(Path(__file__).with_name('garment_broad_x64.dll')))
        query = dll.gpw_swept_pairs
    except (OSError, AttributeError):
        return None
    rows = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    xyz = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    size = ctypes.c_int32
    query.argtypes = [xyz, xyz, size, rows, size, rows, size, size, rows, size, rows, size]
    query.restype = size
    return query


query = _load()


def candidates(crossing, old, proposed):
    if (query is None or old.ndim != 2 or old.shape[1] != 3 or proposed.shape != old.shape
            or old.dtype not in (np.float32, np.float64) or proposed.dtype not in (np.float32, np.float64)
            or max(len(old), len(crossing.faces), len(crossing.pairs)) > np.iinfo(np.int32).max // 3
            or not crossing.faces.flags.c_contiguous):
        return None
    cached = getattr(crossing, '_native_topology', None)
    if cached is None or cached[0] is not crossing.trees or cached[1] is not crossing.pairs:
        indices = {key: slot for slot, key in enumerate(crossing.trees)}
        leaves = np.stack([tree.ids for tree in crossing.trees.values()])
        pairs = np.array([(indices[a], indices[b]) for a, b in crossing.pairs], dtype=np.int32)
        crossing._native_topology = crossing.trees, crossing.pairs, leaves, pairs
    leaves, pairs = crossing._native_topology[2:]
    old = np.ascontiguousarray(old, dtype=np.float64)
    proposed = np.ascontiguousarray(proposed, dtype=np.float64)
    capacity = min(max(256, len(crossing.faces)), 1 << 20)
    while capacity <= 1 << 20:
        output = np.empty((capacity, 2), dtype=np.int32)
        used = query(old, proposed, len(old), crossing.faces, len(crossing.faces), leaves,
                     len(leaves), leaves.shape[1], pairs, len(pairs), output, capacity)
        if 0 <= used <= capacity:
            return output[:used]
        if used != -2:
            break
        capacity *= 4
    return None
