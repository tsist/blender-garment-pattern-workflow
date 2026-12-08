"""Batch static & moving-avatar garment solver worker powered by Pure-Warp NeDO + BodyDAT."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp

from nedo_solver import PureWarpNeDOSolver


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _seam_gap_stats_mm(q: np.ndarray, data: dict) -> dict:
    a_idx, a_w = data["station_a_idx"], data["station_a_w"]
    b_idx, b_w = data["station_b_idx"], data["station_b_w"]
    if len(a_idx) == 0:
        return {"med_mm": 0.0, "p95_mm": 0.0, "max_mm": 0.0}
    pa = (a_w[:, :, None] * q[a_idx]).sum(axis=1)
    pb = (b_w[:, :, None] * q[b_idx]).sum(axis=1)
    gaps = np.linalg.norm(pa - pb, axis=1) * 1000.0
    return {
        "med_mm": round(float(np.median(gaps)), 3),
        "p95_mm": round(float(np.percentile(gaps, 95)), 3),
        "max_mm": round(float(np.max(gaps)), 3),
    }


def main():
    t0 = perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--material", type=Path, help="Default: material.json beside input NPZ")
    parser.add_argument("--output", type=Path, required=True, help="Output trajectory .npz path")
    parser.add_argument("--frames", type=int, default=73, help="Total frames including initial frame 0")
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--preset", type=str, default="fine", choices=("interactive", "fine", "motion"))
    parser.add_argument("--motion", type=Path, default=None, help="Optional animated avatar poses NPZ")
    parser.add_argument("--settle-frames", type=int, default=48, help="Static pre-roll frames before motion")
    parser.add_argument("--assembly-seconds", type=float, default=0.6)
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as f:
        data = dict(f)
    mat_path = args.material or args.input.with_name("material.json")
    material = json.loads(mat_path.read_text(encoding="utf-8-sig"))

    poses = None
    motion_sha = None
    settle_frames = 0
    if args.motion is not None:
        motion_sha = _file_sha256(args.motion)
        with np.load(args.motion, allow_pickle=False) as mf:
            poses = np.asarray(mf["body_x_m"], dtype=np.float32)
        settle_frames = max(0, int(args.settle_frames))
        total_steps = settle_frames + len(poses) - 1
        preset = "motion" if args.preset == "fine" else args.preset
    else:
        total_steps = max(1, int(args.frames) - 1)
        preset = args.preset

    solver = PureWarpNeDOSolver(
        data,
        material,
        fps=args.fps,
        preset=preset,
        assembly_seconds=args.assembly_seconds,
        automatic_pin_release=True,
    )
    wp.synchronize_device()
    setup_s = perf_counter() - t0

    positions = [np.asarray(data["x0_m"], dtype=np.float32)]
    frame_s = []
    t_sim0 = perf_counter()

    for step_idx in range(1, total_steps + 1):
        body_next = None
        if poses is not None and step_idx > settle_frames:
            pose_i = step_idx - settle_frames
            if pose_i < len(poses):
                body_next = poses[pose_i]
        tick = perf_counter()
        q_z, v_z = solver.step_frame(body_next_z=body_next)
        if not np.isfinite(q_z).all() or float(np.max(np.abs(q_z))) > 50.0:
            raise RuntimeError(f"NeDO diverged at step {step_idx} (max|q|={float(np.max(np.abs(q_z))):.3g} m)")
        positions.append(q_z)
        frame_s.append(perf_counter() - tick)

    solve_s = perf_counter() - t_sim0
    pos_arr = np.asarray(positions, dtype=np.float32)
    times = (np.arange(len(pos_arr), dtype=np.float64) / args.fps).astype(np.float64)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        positions=pos_arr,
        frame_times_s=times,
        final_velocity_m_s=v_z.astype(np.float32),
    )

    seam_stats = _seam_gap_stats_mm(pos_arr[-1], data)
    # Also compute peak seam gap across all motion frames when motion is active
    motion_peak_gap_mm = seam_stats["max_mm"]
    if poses is not None and len(pos_arr) > settle_frames + 1:
        for fi in range(settle_frames, len(pos_arr)):
            fs = _seam_gap_stats_mm(pos_arr[fi], data)
            if fs["max_mm"] > motion_peak_gap_mm:
                motion_peak_gap_mm = fs["max_mm"]
    seam_stats["motion_peak_max_mm"] = round(float(motion_peak_gap_mm), 3)

    c_sum = dict(solver.construction_summary)
    diag = {
        "stage": "finished",
        "engine": "nedo_pure_warp",
        "preset": preset,
        "fps": float(args.fps),
        "frames_requested": total_steps,
        "frames_written": int(len(pos_arr)),
        "settle_frames": settle_frames,
        "motion_poses": int(len(poses)) if poses is not None else 0,
        "input_sha256": _file_sha256(args.input),
        "motion_sha256": motion_sha,
        "trajectory_sha256": _file_sha256(args.output),
        "setup_s": round(setup_s, 3),
        "solve_s": round(solve_s, 3),
        "wall_s": round(perf_counter() - t0, 3),
        "fps_effective": round(total_steps / max(solve_s, 1e-6), 2),
        "detections": int(solver.detection_count),
        "overflows": int(solver.overflow_warnings),
        "construction": c_sum,
        "layer_repulsion_zeroed_in_fine": bool(c_sum.get("layer_repulsion_zeroed_in_fine", False)),
        "layer_repulsion_zeroed_in_motion": bool(c_sum.get("layer_repulsion_zeroed_in_motion", False)),
        "final_layer_alpha": float(c_sum.get("final_layer_alpha", 0.0)),
        "seam_gaps": seam_stats,
        "static_avatar": {
            "vertices": int(len(data["body_x_m"])),
            "triangles": int(len(data["body_tri"])),
            "max_error_m": 0.0,
        },
        "material_limit": "anisotropic_per_piece_nedo",
        "native_wall_s": round(solve_s, 3),
        "build_s": round(setup_s, 3),
        "worker_wall_s": round(perf_counter() - t0, 3),
    }
    args.output.with_suffix(".json").write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(diag, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
