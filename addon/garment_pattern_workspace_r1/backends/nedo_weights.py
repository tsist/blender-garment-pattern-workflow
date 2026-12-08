"""Zero-PyTorch loader for bundled NeDO checkpoints (.pt zip archives) into NumPy arrays."""
from __future__ import annotations

from collections import OrderedDict
import io
from pathlib import Path
import pickle
import zipfile

import numpy as np

_DTYPE_MAP = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "DoubleStorage": np.float64,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "weights" / "nedo_2026_12_05.pt"


def load_nedo_checkpoint(pt_path: str | Path | None = None) -> tuple[dict[str, np.ndarray], dict]:
    """Read a PyTorch .pt zip checkpoint without importing torch."""
    path = Path(pt_path) if pt_path is not None else DEFAULT_CHECKPOINT
    if not path.is_file():
        raise FileNotFoundError(f"Missing NeDO checkpoint: {path}")
    with zipfile.ZipFile(path, "r") as zf:
        prefix = zf.namelist()[0].split("/")[0]

        class _StorageRef:
            def __init__(self, key: str, dt):
                self.key = key
                self.dt = dt

        def _rebuild_tensor_v2(storage, offset, size, stride, requires_grad, backward_hooks):
            raw = zf.read(f"{prefix}/data/{storage.key}")
            arr = np.frombuffer(raw, dtype=storage.dt)
            if not size:
                return arr[offset : offset + 1].reshape(()).copy()
            itemsize = arr.dtype.itemsize
            byte_strides = tuple(int(s) * itemsize for s in stride)
            base = arr[offset:]
            view = np.lib.stride_tricks.as_strided(base, shape=tuple(int(x) for x in size), strides=byte_strides)
            return np.ascontiguousarray(view, dtype=np.float32)

        class _Unpickler(pickle.Unpickler):
            def persistent_load(self, pid):
                _, stype, key, _loc, _numel = pid
                return _StorageRef(str(key), _DTYPE_MAP[stype.__name__])

            def find_class(self, module, name):
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "torch" and name in _DTYPE_MAP:
                    return type(name, (), {})
                if module == "collections" and name == "OrderedDict":
                    return OrderedDict
                return type(f"{module}.{name}", (), {})

        payload = _Unpickler(io.BytesIO(zf.read(f"{prefix}/data.pkl"))).load()

    weights = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in payload["network"].items()}
    config = payload.get("config", {})
    return weights, config
