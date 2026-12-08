"""Optional in-process CPU geometry kernels; paper units and simulation stay in Python."""
import ctypes
from pathlib import Path
import sys

import numpy as np


def _load():
    if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
        return None
    library = Path(__file__).with_name("garment_contact_x64.dll")
    if not library.is_file():
        return None
    try:
        module = ctypes.CDLL(str(library))
    except OSError:
        return None
    matrices = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    indices = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    boolean = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    module.gpw_events.argtypes = [ctypes.c_int, indices, matrices, matrices, ctypes.c_int, matrices]
    module.gpw_events.restype = ctypes.c_int
    module.gpw_pierced.argtypes = [ctypes.c_int, indices, matrices, boolean]
    module.gpw_pierced.restype = None
    module.gpw_normal.argtypes = [matrices, matrices, matrices]
    module.gpw_normal.restype = ctypes.c_int
    return module


library = _load()


def _nodes(ids, size, width):
    if ids.size and (ids.min() < 0 or ids.max() >= size):
        raise ValueError("布面接触索引超出当前网格。")
    return np.ascontiguousarray(ids, dtype=np.int32).reshape(-1, width)


def unique_contact_rows(rows, vertex_count):
    """Return distinct valid four-index rows in lexicographic contact order."""
    if vertex_count <= 65536:
        base = rows.astype(np.uint64)
        keys = (base[:, 0] << 48) | (base[:, 1] << 32) | (base[:, 2] << 16) | base[:, 3]
        _, first = np.unique(keys, return_index=True)
        return rows[first]
    return np.unique(rows, axis=0)


def events(old, delta, ids, edge):
    old = np.ascontiguousarray(old, dtype=np.float64).reshape(-1, 3)
    delta = np.ascontiguousarray(delta, dtype=np.float64).reshape(old.shape)
    rows = unique_contact_rows(_nodes(ids, len(old), 4), len(old))
    max_rows = np.iinfo(np.int32).max // 3
    if len(rows) > max_rows:
        raise ValueError("布面接触候选超过当前内核容量。")
    out = np.empty((3*len(rows), 10))
    count = library.gpw_events(len(rows), rows, old, delta, int(edge), out)
    if not 0 <= count <= len(out):
        raise RuntimeError("布面接触计算返回了无效数量。")
    hits = out[:count]
    result = []
    # Keep the interval order of the NumPy reference before the caller's
    # stable sort on time. Several cloth features can meet simultaneously.
    for interval in range(3):
        selected = hits[hits[:, 9] == interval]
        if len(selected):
            result.append((rows[selected[:, 0].astype(np.intp)], selected[:, 2:6],
                           selected[:, 6:9], selected[:, 1]))
    return result


def pierced(x, faces):
    points = np.ascontiguousarray(x, dtype=np.float64).reshape(-1, 3)
    rows = _nodes(faces, len(points), 6)
    mask = np.empty(len(rows), dtype=np.uint8)
    library.gpw_pierced(len(rows), rows, points, mask)
    return mask.view(np.bool_)


def normal(old, current):
    previous = np.ascontiguousarray(old, dtype=np.float64).reshape(6, 3)
    proposed = np.ascontiguousarray(current, dtype=np.float64).reshape(6, 3)
    axis = np.empty(3)
    return axis if library.gpw_normal(previous, proposed, axis) else None
