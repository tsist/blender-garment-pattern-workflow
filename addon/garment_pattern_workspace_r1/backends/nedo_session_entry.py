"""Persistent local child process for live Blender GPU playback & 3D grabbing via Pure-Warp NeDO."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import compiler_paths as _compiler_paths

_compiler_paths.apply()
import warp as wp

from nedo_solver import PureWarpNeDOSolver


def main():
    start = perf_counter()
    root = Path(sys.argv[1])
    geom_path = Path(sys.argv[2])
    mat_path = Path(sys.argv[3])
    preset = sys.argv[4] if len(sys.argv) > 4 else "interactive"
    assembly_seconds = float(sys.argv[5]) if len(sys.argv) > 5 else 0.6

    with np.load(geom_path, allow_pickle=False) as f:
        data = dict(f)
    material = json.loads(mat_path.read_text(encoding="utf-8-sig"))

    solver = PureWarpNeDOSolver(
        data,
        material,
        fps=24.0,
        preset=preset,
        assembly_seconds=assembly_seconds,
        automatic_pin_release=False,
        ground=True,
    )
    wp.synchronize_device()
    built = perf_counter()

    view = np.memmap(root / "frame.f32", mode="r+", dtype=np.float32, shape=(2, *data["x0_m"].shape))
    last_pins = None
    last_frozen = None

    for line in sys.stdin:
        request = json.loads(line)
        if request is None:
            return
        if "preset" in request and request["preset"] != solver.preset_name:
            solver.set_preset(request["preset"])
        if "restore" in request:
            path = Path(request["restore"])
            with np.load(path, allow_pickle=False) as snap:
                solver.restore_state(snap["q"], snap["v"], int(request["frame"]) - 1)
            path.unlink(missing_ok=True)
        if solver.frame + 1 != int(request["frame"]):
            solver.frame = int(request["frame"]) - 1
        released = request.get("released", [])
        if last_pins != released:
            solver.set_released_pins(released)
            last_pins = list(released)
        if "frozen" in request:
            frozen = list(request.get("frozen") or ())
            if last_frozen != frozen:
                solver.set_frozen_pieces(frozen)
                last_frozen = frozen
        solver.set_brush(request.get("brush"))
        body_next = None
        if "body_next" in request:
            bpath = Path(request["body_next"])
            body_next = np.load(bpath).astype(np.float32)
            bpath.unlink(missing_ok=True)
        q, v = solver.step_frame(body_next_z=body_next)
        if not np.isfinite(q).all() or not np.isfinite(v).all():
            raise RuntimeError("NeDO GPU produced a non-finite cloth state")
        view[0] = q
        view[1] = v
        print(
            "GPW_GPU "
            + json.dumps(
                dict(
                    ticket=request["ticket"],
                    frame=solver.frame + 1,
                    setup_s=built - start,
                    capture_s=0.0,
                    compute_s=solver.last_compute_s,
                    readback_s=solver.last_readback_s,
                    preset=solver.preset_name,
                    construction=solver.construction_summary,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
