"""Non-blocking Pure-Warp NeDO GPU grab transport for worn static-review cloth adjustment."""
from __future__ import annotations

from hashlib import file_digest
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Thread
from time import perf_counter
from uuid import uuid4

import numpy as np


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _reader(proc, queue: Queue, log_path: Path):
    try:
        with log_path.open("w", encoding="utf-8") as stream:
            for line in proc.stdout:
                if line.startswith("GPW_GPU "):
                    queue.put(json.loads(line[len("GPW_GPU "):]))
                else:
                    stream.write(line)
                    stream.flush()
    finally:
        queue.put({"exited": proc.wait()})


class NedoGrabTransport:
    """Drive a persistent Pure-Warp NeDO child process from a worn garment state."""

    def __init__(
        self,
        geometry_path: Path | str,
        material_path: Path | str,
        work_dir: Path | str,
        python_path: Path | str,
        *,
        preset: str = "interactive",
        fps: float = 24.0,
        extra_pythonpath: str | None = None,
    ):
        self.geometry_path = Path(geometry_path).resolve(strict=True)
        self.material_path = Path(material_path).resolve(strict=True)
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.python_path = Path(python_path).resolve(strict=True)
        self.preset = str(preset)
        self.fps = float(fps)

        with np.load(self.geometry_path, allow_pickle=False) as data:
            self.x0 = np.ascontiguousarray(data["x0_m"], dtype=np.float32)
            self.rest_xy_m = np.ascontiguousarray(data["rest_xy_m"], dtype=np.float32)
            self.body_verts = int(len(data["body_x_m"]))
            self.body_tris = int(len(data["body_tri"]))
            pnames = [str(x) for x in data["piece_names"].tolist()]
            pf = data["piece_frozen"].tolist() if "piece_frozen" in data else [0] * len(pnames)
            self._frozen_pieces = {name for name, flag in zip(pnames, pf) if int(flag) != 0}
        self.input_sha256 = _file_sha256(self.geometry_path)
        self.current = self.x0.copy()
        self.history: list[np.ndarray] = [self.x0.copy()]
        self.frame = 0
        self.started_at = perf_counter()
        self.solve_s = 0.0
        self._active_brush: dict | None = None
        self._active_target: np.ndarray | None = None

        self._queue: Queue = Queue()
        self._events: Queue = Queue()
        self._pending_op: str | None = None
        self._pending_ticket: str | None = None
        self._remaining_steps = 0
        self._finished = False
        self._cancelled = False
        self.proc = None
        self.view = None
        self._thread = None

        self.view = np.memmap(
            self.work_dir / "frame.f32",
            mode="w+",
            dtype=np.float32,
            shape=(2, *self.x0.shape),
        )
        program = Path(__file__).with_name("nedo_session_entry.py")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONNOUSERSITE="1")
        for key in ("PYTHONHOME", "PYTHONPATH"):
            env.pop(key, None)
        if extra_pythonpath:
            env["PYTHONPATH"] = str(extra_pythonpath)
        self.proc = subprocess.Popen(
            [
                str(self.python_path),
                "-B",
                "-u",
                str(program),
                str(self.work_dir),
                str(self.geometry_path),
                str(self.material_path),
                self.preset,
                "0.0",  # assembly_seconds=0.0: garment is already worn & closed
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._thread = Thread(
            target=_reader,
            args=(self.proc, self._queue, self.work_dir / "worker.log"),
            daemon=True,
        )
        self._thread.start()
        # Submit 1 warm-up quiet step so Warp CUDA graph compiles and confirms readiness
        self._pending_op = "ready"
        self._remaining_steps = 1
        self._submit_one_step(brush=None)

    @property
    def done(self) -> bool:
        return self._finished or (self.proc is not None and self.proc.poll() is not None)

    def _error_tail(self) -> str:
        log = self.work_dir / "worker.log"
        if not log.is_file():
            return "NeDO 已穿拉布子进程异常退出"
        lines = [ln.strip() for ln in log.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        return "NeDO 已穿拉布子进程退出：" + (lines[-1][:300] if lines else "无回执")

    def _make_brush_payload(self) -> dict | None:
        if self._active_brush is None or self._active_target is None:
            return None
        b = self._active_brush
        support = np.asarray(b["support"], dtype=np.int32)
        bary = np.asarray(b["bary"], dtype=np.float64)
        contact = (bary[:, None] * self.current[support]).sum(axis=0)
        displacement = self._active_target - contact
        dist = float(np.linalg.norm(displacement))
        max_step = 0.95 / self.fps
        if dist > max_step and dist > 1e-12:
            displacement = displacement * (max_step / dist)
        paper_m = self.rest_xy_m[support]
        anchor_xy = (bary[:, None] * paper_m).sum(axis=0)
        return {
            "nodes": [int(i) for i in b["nodes"]],
            "support": [int(i) for i in support.tolist()],
            "bary": [float(w) for w in bary.tolist()],
            "paper_m": [float(anchor_xy[0]), float(anchor_xy[1])],
            "radius_m": max(float(b.get("radius_mm", 35.0)) * 0.001, 1e-4),
            "displacement": [float(displacement[0]), float(displacement[1]), float(displacement[2])],
        }

    def set_frozen(self, piece_names):
        self._frozen_pieces = set(piece_names or ())

    def _submit_one_step(self, brush: dict | None):
        if self.proc is None or self.proc.poll() is not None:
            self._events.put({"failure": self._error_tail()})
            return
        ticket = uuid4().hex
        cmd = {
            "ticket": ticket,
            "frame": self.frame + 1,
            "released": [],
            "frozen": sorted(self._frozen_pieces),
            "preset": self.preset,
        }
        if brush is not None:
            cmd["brush"] = brush
        try:
            self.proc.stdin.write(json.dumps(cmd) + "\n")
            self.proc.stdin.flush()
        except OSError:
            self._events.put({"failure": self._error_tail()})
            return
        self._pending_ticket = ticket

    def send(self, op: str, **kwargs) -> bool:
        if self._finished or self._cancelled or self._pending_op is not None:
            return False
        if op == "grab":
            self._active_brush = dict(kwargs["brush"])
            self._active_target = np.asarray(kwargs["target"], dtype=np.float64)
            self._pending_op = "grab"
            self._remaining_steps = 1
            self._submit_one_step(self._make_brush_payload())
            return True
        if op == "advance":
            frames = max(1, int(kwargs.get("frames", 1)))
            self._pending_op = "advance"
            self._remaining_steps = frames
            self._submit_one_step(self._make_brush_payload())
            return True
        if op == "release":
            self._active_brush = None
            self._active_target = None
            frames = max(1, int(kwargs.get("frames", 1)))
            self._pending_op = "release"
            self._remaining_steps = frames
            self._submit_one_step(None)
            return True
        if op == "finish":
            self._write_finish_event()
            return True
        return False

    def _write_finish_event(self):
        traj_path = self.work_dir / "trajectory.npz"
        pos_arr = np.asarray(self.history, dtype=np.float32)
        times = (np.arange(len(pos_arr), dtype=np.float64) / self.fps).astype(np.float64)
        np.savez(traj_path, positions=pos_arr, frame_times_s=times)
        wall_s = perf_counter() - self.started_at
        receipt = {
            "stage": "finished",
            "engine": "nedo_pure_warp",
            "preset": self.preset,
            "fps": self.fps,
            "frames_requested": int(len(pos_arr) - 1),
            "frames_written": int(len(pos_arr)),
            "input_sha256": self.input_sha256,
            "trajectory_sha256": _file_sha256(traj_path),
            "native_wall_s": round(self.solve_s, 3),
            "build_s": 0.0,
            "worker_wall_s": round(wall_s, 3),
            "material_limit": "anisotropic_per_piece_nedo",
            "weighted_pin_count": 0,
            "static_avatar": {
                "vertices": self.body_verts,
                "triangles": self.body_tris,
                "max_error_m": 0.0,
            },
        }
        self._stop_proc()
        self._finished = True
        self._events.put(
            {
                "op": "finish",
                "reply": {"frame": self.frame},
                "points": self.current.copy(),
                "trajectory": str(traj_path),
                "receipt": receipt,
            }
        )

    def poll(self):
        try:
            return self._events.get_nowait()
        except Empty:
            pass
        if self._pending_ticket is None:
            return None
        while True:
            try:
                msg = self._queue.get_nowait()
            except Empty:
                if self.proc is not None and self.proc.poll() is not None:
                    self._pending_ticket = None
                    self._pending_op = None
                    self._finished = True
                    return {"failure": self._error_tail()}
                return None
            if "exited" in msg:
                self._pending_ticket = None
                self._pending_op = None
                self._finished = True
                return {"failure": self._error_tail()}
            if msg.get("ticket") != self._pending_ticket:
                continue
            q = np.array(self.view[0], dtype=np.float32, copy=True)
            if not np.isfinite(q).all():
                self._pending_ticket = None
                self._pending_op = None
                self.cancel()
                return {"failure": "NeDO 已穿拉布返回非有限坐标"}
            self.frame += 1
            self.current = q
            self.history.append(q)
            self.solve_s += float(msg.get("compute_s", 0.0)) + float(msg.get("readback_s", 0.0))
            self._pending_ticket = None
            self._remaining_steps -= 1
            if self._remaining_steps > 0:
                brush = None if self._pending_op in ("ready", "release") else self._make_brush_payload()
                self._submit_one_step(brush)
                return None
            op = self._pending_op
            self._pending_op = None
            return {
                "op": op,
                "reply": {"frame": self.frame},
                "points": q.copy(),
            }

    def _stop_proc(self):
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    try:
                        self.proc.stdin.write("null\n")
                        self.proc.stdin.flush()
                    except OSError:
                        pass
                    try:
                        self.proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        self.proc.terminate()
                        try:
                            self.proc.wait(timeout=1.5)
                        except subprocess.TimeoutExpired:
                            self.proc.kill()
                            self.proc.wait(timeout=1.5)
            finally:
                for stream in (self.proc.stdin, self.proc.stdout):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
                if self._thread is not None:
                    self._thread.join(timeout=1.0)
                self.proc = None
        if self.view is not None:
            try:
                self.view._mmap.close()
            except Exception:
                pass
            self.view = None

    def cancel(self):
        self._cancelled = True
        self._pending_op = None
        self._pending_ticket = None
        self._stop_proc()
        self._finished = True
