"""Batch boundary shared by Blender and the isolated Pure-Warp NeDO CUDA runtime.

Coordinates are in metres, Z up. Frame zero is the arranged garment.
The process handle lets a Blender timer poll without blocking the UI.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from math import isfinite
import os
from pathlib import Path
import subprocess

import numpy as np

from .backends.fabric_data import NEDO_SUPPORTED_FEATURES, check_capabilities


def contact_parameters(clearance_m, *, narrow_seams=False, fps=24.0, moving_avatar=False, friction=0.4):
    """Return normalized contact parameter dictionary recorded in NeDO static & motion receipts."""
    clearance = max(float(clearance_m), 0.002)
    return dict(
        clearance_m=round(clearance, 6),
        narrow_seams=bool(narrow_seams),
        fps=float(fps),
        moving_avatar=bool(moving_avatar),
        friction=float(friction),
    )


def validate_geometry(data):
    def points(key, width):
        a = data[key]
        if a.ndim != 2 or a.shape[1] != width or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key}")
        return a

    def indices(key, limit, width):
        a = points(key, width)
        if a.dtype.kind not in "iu" or np.any(a < 0) or np.any(a >= limit):
            raise ValueError(f"Invalid index in {key}")
        return a

    x = points("x0_m", 3)
    rest = points("rest_xy_m", 2)
    if not len(x) or len(rest) != len(x):
        raise ValueError("The paper chart and the initial mesh must share vertices")
    tri = indices("tri", len(x), 3)
    if not len(tri):
        raise ValueError("Empty garment")
    edge = rest[tri[:, 1:]] - rest[tri[:, :1]]
    if np.any(np.abs(edge[:, 0, 0] * edge[:, 1, 1] - edge[:, 0, 1] * edge[:, 1, 0]) < 1.e-14):
        raise ValueError("Degenerate paper triangle")
    parts = data["piece_id"]
    count = len(data["piece_names"])
    if (parts.shape != (len(x),) or parts.dtype.kind not in "iu" or np.any(parts < 0)
            or np.any(parts >= count) or np.any(parts[tri] != parts[tri[:, :1]])):
        raise ValueError("Inconsistent panel membership")
    grain = points("grain_xy", 2)
    if len(grain) != count or np.any(np.linalg.norm(grain, axis=1) == 0):
        raise ValueError("Missing panel grain")
    n_stations = len(data["station_seam"])
    seam = data["station_seam"]
    if (seam.shape != (n_stations,) or seam.dtype.kind not in "iu" or np.any(seam < 0)
            or np.any(seam >= len(data["seam_names"]))):
        raise ValueError("Invalid seam ownership")
    for key, width, rows in (("station_a", 2, n_stations), ("station_b", 2, n_stations),
                             ("pin", 3, len(points("pin_target_m", 3)))):
        i = indices(key + "_idx", len(x), width)
        w = points(key + "_w", width)
        if (len(i) != rows or w.shape != i.shape or np.any(w < -1.e-8)
                or not np.allclose(w.sum(axis=1), 1., atol=1.e-7, rtol=0)):
            raise ValueError(f"Invalid attachment weights for {key}")
    indices("body_tri", len(points("body_x_m", 3)), 3)
    density = float(data["density_kg_m2"].item())
    if not np.isfinite(density) or density <= 0:
        raise ValueError("Invalid fabric areal density")
    return len(x)


@dataclass(frozen=True)
class SolverJob:
    process: subprocess.Popen
    trajectory: Path
    diagnostics: Path
    log: Path
    vertex_count: int
    steps: int
    fps: float
    engine: str = "nedo"
    settles_motion: bool = False

    def cancel_motion(self):
        """Stop the owned batch NeDO solver process cleanly."""
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)

    def read(self):
        """Return original-order surfaces, timestamps and diagnostics after successful exit."""
        code = self.process.poll()
        if code is None:
            raise RuntimeError("Solver still running")
        if code:
            raise RuntimeError(f"Solver exited with {code}. See {self.log}")
        diagnostics = json.loads(self.diagnostics.read_text(encoding="utf-8"))
        with np.load(self.trajectory, allow_pickle=False) as result:
            p, t = result["positions"], result["frame_times_s"]
        if (p.ndim != 3 or p.shape[1:] != (self.vertex_count, 3) or not np.isfinite(p).all()
                or t.shape != (len(p),)):
            raise ValueError(f"Incomplete or invalid NeDO trajectory in {self.trajectory}")
        return p, t, diagnostics


@dataclass(frozen=True)
class SolverBackend:
    """Launch isolated Pure-Warp NeDO GPU batch jobs without importing Warp into Blender."""
    engine: str
    python: Path

    def start(self, geometry, output_dir, *, steps, fps=24, material=None,
              motion=None, settle_frames=None, assembly_seconds=None, preset="fine", **_unused):
        if type(steps) is not int or steps < 1 or type(fps) not in (int, float) or not isfinite(fps) or fps <= 0:
            raise ValueError("Expected positive steps and frame rate")
        if self.engine != "nedo":
            raise ValueError(f"已退役旧求解器 {self.engine!r}，请统一使用 Pure-Warp NeDO（engine='nedo'）。")
        geometry = Path(geometry).resolve(strict=True)
        interpreter = Path(self.python).resolve(strict=True)
        with np.load(geometry, allow_pickle=False) as data:
            vertex_count = validate_geometry(data)
            check_capabilities(data, "nedo", construction_features=NEDO_SUPPORTED_FEATURES)
        workspace = Path(output_dir).resolve()
        scripts = Path(__file__).parent / "backends"
        trajectory = workspace / "trajectory.npz"
        diagnostics = trajectory.with_suffix(".json")
        recipe = Path(material) if material is not None else geometry.with_name("material.json")
        eff_preset = preset or ("motion" if motion is not None else "fine")
        options = ["--output", trajectory, "--material", recipe.resolve(strict=True),
                   "--preset", str(eff_preset)]
        if assembly_seconds is not None:
            options.extend(["--assembly-seconds", str(float(assembly_seconds))])
        if motion is not None:
            clip = Path(motion).resolve(strict=True)
            sf = 48 if settle_frames is None else int(settle_frames)
            options.extend(["--motion", clip, "--settle-frames", str(sf)])
        else:
            options.extend(["--frames", str(steps + 1)])
        argv = [interpreter, "-B", scripts / "nedo_worker.py", "--input", geometry,
                "--fps", str(float(fps)), *options]
        workspace.mkdir(parents=True, exist_ok=False)
        log = workspace / "worker.log"
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONNOUSERSITE="1")
        for key in ("PYTHONHOME", "PYTHONPATH"):
            env.pop(key, None)
        with log.open("xb") as stream:
            process = subprocess.Popen(
                argv, stdout=stream, stderr=subprocess.STDOUT, env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        return SolverJob(process, trajectory, diagnostics, log, vertex_count, steps, float(fps), engine="nedo")
