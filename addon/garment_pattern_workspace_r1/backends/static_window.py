"""Numeric stopping rule for headless static fitting, measured on authored cloth points."""
from math import ceil
import json
import numpy as np


def read_vertices(path, count):
    with path.open("rb") as stream:
        points = np.fromfile(stream, dtype="<f4", count=3 * count)
        if points.size != 3 * count or stream.read(1) or not np.isfinite(points).all():
            raise ValueError(f"原生布面文件无效：{path.name}")
    return points.reshape(count, 3)


def validate_observations(data):
    count = 21 * len(data["seam_names"])
    if not np.array_equal(data.get("obs_seam"), np.repeat(np.arange(len(data["seam_names"])), 21)):
        raise ValueError("无头判稳需要每道净缝各 21 个独立量站。")
    for side in ("a", "b"):
        i = np.asarray(data.get(f"obs_{side}_idx"))
        w = np.asarray(data.get(f"obs_{side}_w"))
        if (i.shape != (count, 2) or i.dtype.kind not in "iu" or w.shape != i.shape
                or np.any(i < 0) or np.any(i >= len(data["x0_m"])) or not np.isfinite(w).all()
                or np.any(w < 0) or not np.allclose(w.sum(axis=1), 1., atol=1e-7, rtol=0)):
            raise ValueError("净缝量站的材料点编号或沿边权重无效。")


class StaticWindow:
    """At 24 Hz, require half a second of quiet cloth with every observed seam closed."""

    def __init__(self, geometry, *, assembly_seconds=None):
        validate_observations(geometry)
        self.banks = [(geometry[f"obs_{s}_idx"], geometry[f"obs_{s}_w"]) for s in ("a", "b")]
        self.zipper_banks = []
        self.zipper_limits_mm = np.empty(0)
        if "zipper" in geometry.get("required_features", ()) and "construction_json" in geometry:
            raw_c = geometry["construction_json"]
            c = json.loads(raw_c.item() if hasattr(raw_c, "item") else str(raw_c))
            links = []
            for entry in (c.get("zippers") or {}).values():
                if not entry.get("closed"):
                    continue
                rest_m = float(entry.get("rest_length_m", 0.0))
                for st in (entry.get("stations") or []):
                    sa, sb = st.get("a") or {}, st.get("b") or {}
                    if sa.get("nodes") and sb.get("nodes"):
                        links.append((rest_m, sa["nodes"], sa["weights"], sb["nodes"], sb["weights"]))
            if links:
                self.zipper_limits_mm = np.array([max(2., 1000. * rest + 1.) for rest, *_ in links])
                for n_col, w_col in ((1, 2), (3, 4)):
                    ids = np.stack([np.pad(np.asarray(row[n_col], dtype=np.int32), (0, max(0, 3 - len(row[n_col]))), mode="edge")[:3] for row in links])
                    weights = np.stack([np.pad(np.asarray(row[w_col], dtype=float), (0, max(0, 3 - len(row[w_col]))))[:3] for row in links])
                    self.zipper_banks.append((ids, weights))
        pin_release = 1. if len(geometry["pin_idx"]) else 0.
        self.first_interval = ceil(24 * max(pin_release, assembly_seconds or 0.)) + 1
        self.previous = None
        self.last = -1
        self.streak = 0
        self.end = None
        self.motion_mm = 0.
        self.gap_mm = 0.
        self.zipper_gap_mm = 0.

    def push(self, points):
        if not np.isfinite(points).all():
            raise ValueError("原生布面出现非有限坐标。")
        self.last += 1
        if self.previous is not None:
            self.motion_mm = float(np.linalg.norm(points-self.previous, axis=1).max() * 1000)
        self.previous = points
        a, b = [np.einsum("ij,ijk->ik", w, points[i]) for i, w in self.banks]
        self.gap_mm = float(np.linalg.norm(a-b, axis=1).max(initial=0.) * 1000)
        quiet = self.last >= self.first_interval and self.motion_mm <= .2 and self.gap_mm <= 2.
        if self.zipper_banks:
            a, b = [np.einsum("ij,ijk->ik", w, points[i]) for i, w in self.zipper_banks]
            gaps = np.linalg.norm(a-b, axis=1) * 1000.
            self.zipper_gap_mm = float(gaps.max())
            quiet = quiet and bool(np.all(gaps <= self.zipper_limits_mm))
        self.streak = self.streak + 1 if quiet else 0
        if self.streak == 12 and self.end is None:
            self.end = self.last

    def next_hold(self, maximum):
        return min(maximum, max(self.last, self.first_interval - 1) + 12 - self.streak)

    def result(self):
        result = dict(outcome="numeric_window" if self.end is not None else "budget_exhausted",
                      window=[self.end-11, self.end] if self.end is not None else None,
                      first_eligible_interval=self.first_interval, last=self.last,
                      observation_count=len(self.banks[0][0]), displacement_mm=self.motion_mm,
                      seam_gap_mm=self.gap_mm)
        if self.zipper_banks:
            result.update(zipper_observation_count=len(self.zipper_limits_mm), zipper_gap_mm=self.zipper_gap_mm)
        return result

    def matches(self, recorded):
        """Allow for last-bit NumPy norm differences across the two runtimes."""
        if not isinstance(recorded, dict):
            return False
        actual = self.result()
        if recorded.keys() != actual.keys():
            return False
        for key in ("displacement_mm", "seam_gap_mm", "zipper_gap_mm"):
            if key not in actual:
                continue
            value = recorded[key]
            if type(value) not in (int, float) or not np.isclose(
                    actual.pop(key), value, rtol=1e-6, atol=2e-6):
                return False
        return all(recorded[key] == value for key, value in actual.items())


def wait_at_windows(process, window, raw, scene, remap, point_count, maximum, timeout, *, stride=1, retain=False):
    """PPF holds after a complete native frame. Poll only for the owned hold or exit."""
    from frontend import _rust

    deadline = time.monotonic() + timeout
    target = window.next_hold(maximum)
    stopping = False
    while process.poll() is None:
        if time.monotonic() >= deadline:
            raise TimeoutError("无头静立试算超过限时。")
        held = _rust.read_held_frame(str(raw)) if not stopping else None
        if held == target * stride:
            for index in range(window.last + 1, target + 1):
                vertices = read_vertices(raw / f"vert_{index * stride}.bin", point_count)
                window.push(vertices[remap])
            if retain and window.end is not None:
                return True
            if target == maximum:
                if retain:
                    return False
                target = maximum + 1
                _rust.write_hold_at_frame(str(raw), target * stride, 60.)
            elif window.end is not None:
                _rust.touch_save_and_quit(str(scene))
                stopping = True
            else:
                target = window.next_hold(maximum)
                _rust.write_hold_at_frame(str(raw), target * stride, 60.)
        time.sleep(.015)
    return stopping
