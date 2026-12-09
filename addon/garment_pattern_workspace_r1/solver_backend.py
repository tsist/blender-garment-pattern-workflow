"""Batch boundary shared by Blender and the isolated Pure-Warp NeDO CUDA runtime.

Coordinates are in metres, Z up. Frame zero is the arranged garment.
The process handle lets a Blender timer poll without blocking the UI.
Supports a warm resident batch daemon (default enabled via G05R_RESIDENT_BATCH=1)
with automatic fallback to fresh per-job `nedo_worker.py` subprocesses.
"""
from __future__ import annotations

import atexit
from dataclasses import dataclass
import json
from math import isfinite
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Lock, Thread
from uuid import uuid4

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


def _worker_env(extra_pythonpath: str | None = None) -> dict[str, str]:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONNOUSERSITE="1")
    for key in ("PYTHONHOME", "PYTHONPATH"):
        env.pop(key, None)
    if extra_pythonpath:
        env["PYTHONPATH"] = extra_pythonpath
    return env


class _ResidentBatchDaemon:
    """Single-slot warm daemon keeping Warp + CUDA context hot across batch runs."""

    def __init__(self, interpreter: Path, scripts_dir: Path, extra_pythonpath: str | None = None):
        self.interpreter = Path(interpreter)
        self.scripts_dir = Path(scripts_dir)
        self.extra_pythonpath = extra_pythonpath
        self.proc: subprocess.Popen | None = None
        self.queue: Queue = Queue()
        self.reader: Thread | None = None
        self.busy = False
        self.ready = False

    def _read_loop(self, proc: subprocess.Popen, q: Queue):
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                s = line.strip()
                if s == "GPW_BATCH_READY":
                    q.put({"_ready": True})
                elif s.startswith("GPW_BATCH_RESP "):
                    try:
                        q.put(json.loads(s[len("GPW_BATCH_RESP "):]))
                    except json.JSONDecodeError:
                        q.put({"ok": False, "error": "Malformed daemon response"})
        except Exception:
            pass
        finally:
            q.put({"_eof": True})

    def ensure_started(self, timeout_s: float = 20.0) -> bool:
        if self.proc is not None and self.proc.poll() is None and self.ready:
            return True
        self.close()
        argv = [str(self.interpreter), "-B", str(self.scripts_dir / "nedo_batch_daemon.py")]
        self.queue = Queue()
        self.proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=_worker_env(self.extra_pythonpath),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.reader = Thread(target=self._read_loop, args=(self.proc, self.queue), daemon=True)
        self.reader.start()
        try:
            msg = self.queue.get(timeout=timeout_s)
            if msg.get("_ready"):
                self.ready = True
                return True
        except Empty:
            pass
        self.close()
        return False

    def submit(self, payload: dict) -> "_ResidentJobHandle | None":
        if self.busy or not self.ensure_started():
            return None
        assert self.proc is not None and self.proc.stdin is not None
        self.busy = True
        try:
            self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except OSError:
            self.busy = False
            self.close()
            return None
        return _ResidentJobHandle(self, payload["job_id"])

    def close(self):
        proc = self.proc
        self.proc = None
        self.ready = False
        self.busy = False
        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)


class _ResidentJobHandle:
    """subprocess.Popen-compatible handle for a single job submitted to _ResidentBatchDaemon."""

    def __init__(self, daemon: _ResidentBatchDaemon, job_id: str):
        self._daemon = daemon
        self._job_id = job_id
        self.returncode: int | None = None

    def poll(self) -> int | None:
        if self.returncode is not None:
            return self.returncode
        while True:
            try:
                msg = self._daemon.queue.get_nowait()
            except Empty:
                if self._daemon.proc is None or self._daemon.proc.poll() is not None:
                    self.returncode = 1
                    self._daemon.busy = False
                    self._daemon.close()
                return self.returncode
            if msg.get("_eof"):
                self.returncode = 1
                self._daemon.busy = False
                self._daemon.close()
                return self.returncode
            if msg.get("job_id") == self._job_id or "ok" in msg:
                self.returncode = 0 if msg.get("ok") else 1
                self._daemon.busy = False
                return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is not None:
            return self.returncode
        try:
            msg = self._daemon.queue.get(timeout=timeout)
            if msg.get("_eof"):
                self.returncode = 1
                self._daemon.busy = False
                self._daemon.close()
            else:
                self.returncode = 0 if msg.get("ok") else 1
                self._daemon.busy = False
        except Empty as exc:
            raise subprocess.TimeoutExpired("nedo_batch_daemon", timeout or 0.0) from exc
        return self.returncode

    def terminate(self):
        self._daemon.close()
        self.returncode = -15

    def kill(self):
        self._daemon.close()
        self.returncode = -9


_DAEMON_LOCK = Lock()
_DAEMONS: dict[tuple[str, str], _ResidentBatchDaemon] = {}


def shutdown_resident_batch():
    """Stop all warm resident NeDO batch daemons cleanly (called on exit & addon unregister)."""
    with _DAEMON_LOCK:
        for daemon in list(_DAEMONS.values()):
            daemon.close()
        _DAEMONS.clear()


atexit.register(shutdown_resident_batch)


@dataclass(frozen=True)
class SolverJob:
    process: object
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
    extra_pythonpath: str | None = None

    def start(self, geometry, output_dir, *, steps, fps=24, material=None,
              motion=None, settle_frames=None, assembly_seconds=None, preset="fine",
              sew_first: bool = True, sew_max_frames: int = 72, max_total_frames: int = 180,
              use_resident: bool | None = None, **_unused):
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
        recipe_resolved = recipe.resolve(strict=True)
        eff_preset = preset or ("motion" if motion is not None else "fine")
        eff_assembly = 0.6 if assembly_seconds is None else float(assembly_seconds)
        clip = Path(motion).resolve(strict=True) if motion is not None else None
        sf = 48 if settle_frames is None else int(settle_frames)

        workspace.mkdir(parents=True, exist_ok=False)
        log = workspace / "worker.log"

        want_resident = (
            bool(use_resident)
            if use_resident is not None
            else (os.environ.get("G05R_RESIDENT_BATCH", "1").strip().lower() not in ("0", "false", "no", "off"))
        )
        if want_resident:
            key = (str(interpreter), self.extra_pythonpath or "")
            with _DAEMON_LOCK:
                daemon = _DAEMONS.get(key)
                if daemon is None:
                    daemon = _ResidentBatchDaemon(interpreter, scripts, self.extra_pythonpath)
                    _DAEMONS[key] = daemon
                handle = daemon.submit(
                    {
                        "job_id": uuid4().hex,
                        "input": str(geometry),
                        "material": str(recipe_resolved),
                        "output": str(trajectory),
                        "log": str(log),
                        "frames": int(steps + 1),
                        "fps": float(fps),
                        "preset": str(eff_preset),
                        "motion": str(clip) if clip is not None else None,
                        "settle_frames": sf,
                        "assembly_seconds": eff_assembly,
                        "sew_first": bool(sew_first),
                        "sew_max_frames": int(sew_max_frames),
                        "max_total_frames": int(max_total_frames),
                    }
                )
            if handle is not None:
                return SolverJob(handle, trajectory, diagnostics, log, vertex_count, steps, float(fps), engine="nedo")

        # Fallback: isolated one-shot nedo_worker.py subprocess
        options = [
            "--output", trajectory,
            "--material", recipe_resolved,
            "--preset", str(eff_preset),
            "--assembly-seconds", str(eff_assembly),
            "--sew-max-frames", str(int(sew_max_frames)),
            "--max-total-frames", str(int(max_total_frames)),
        ]
        if not sew_first:
            options.append("--no-sew-first")
        if clip is not None:
            options.extend(["--motion", clip, "--settle-frames", str(sf)])
        else:
            options.extend(["--frames", str(steps + 1)])
        argv = [interpreter, "-B", scripts / "nedo_worker.py", "--input", geometry,
                "--fps", str(float(fps)), *options]
        env = _worker_env(self.extra_pythonpath)
        with log.open("xb") as stream:
            process = subprocess.Popen(
                argv, stdout=stream, stderr=subprocess.STDOUT, env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        return SolverJob(process, trajectory, diagnostics, log, vertex_count, steps, float(fps), engine="nedo")
