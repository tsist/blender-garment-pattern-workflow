"""Batch static & moving-avatar garment solver worker powered by Pure-Warp NeDO + BodyDAT."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import compiler_paths as _compiler_paths

_compiler_paths.apply()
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


def run_batch_job(
    *,
    input_path: Path,
    material_path: Path | None,
    output_path: Path,
    frames: int = 73,
    fps: float = 24.0,
    preset: str = "fine",
    motion_path: Path | None = None,
    settle_frames: int = 48,
    assembly_seconds: float = 0.6,
    sew_first: bool = True,
    sew_max_frames: int = 72,
    max_total_frames: int = 180,
) -> dict:
    """Execute one complete NeDO static or motion batch job and write trajectory .npz + .json."""
    t0 = perf_counter()
    with np.load(input_path, allow_pickle=False) as f:
        data = dict(f)
    mat_path = material_path or input_path.with_name("material.json")
    material = json.loads(mat_path.read_text(encoding="utf-8-sig"))

    poses = None
    motion_sha = None
    eff_settle = 0
    if motion_path is not None:
        motion_sha = _file_sha256(motion_path)
        with np.load(motion_path, allow_pickle=False) as mf:
            poses = np.asarray(mf["body_x_m"], dtype=np.float32)
        eff_settle = max(0, int(settle_frames))
        total_steps = eff_settle + len(poses) - 1
        eff_preset = "motion" if preset == "fine" else preset
    else:
        total_steps = max(1, int(frames) - 1)
        eff_preset = preset

    solver = PureWarpNeDOSolver(
        data,
        material,
        fps=fps,
        preset=eff_preset,
        assembly_seconds=assembly_seconds,
        automatic_pin_release=True,
        sew_first=bool(sew_first),
        sew_max_frames=int(sew_max_frames),
    )
    wp.synchronize_device()
    setup_s = perf_counter() - t0

    positions = [np.asarray(data["x0_m"], dtype=np.float32)]
    frame_s = []
    t_sim0 = perf_counter()
    v_z = np.zeros_like(positions[0], dtype=np.float32)

    sew_frames_used = 0
    if poses is not None:
        # Animated motion: keep strict frame-count alignment with motion poses
        for step_idx in range(1, total_steps + 1):
            body_next = None
            if step_idx > eff_settle:
                pose_i = step_idx - eff_settle
                if pose_i < len(poses):
                    body_next = poses[pose_i]
            tick = perf_counter()
            q_z, v_z = solver.step_frame(body_next_z=body_next)
            if not np.isfinite(q_z).all() or float(np.max(np.abs(q_z))) > 50.0:
                raise RuntimeError(f"NeDO diverged at step {step_idx} (max|q|={float(np.max(np.abs(q_z))):.3g} m)")
            positions.append(q_z)
            frame_s.append(perf_counter() - tick)
    else:
        # Static try-on: when sew_first starts open (e.g. 6mm from-scratch with large gaps),
        # grant dedicated sewing frames before counting the requested post-closure drape settle frames.
        drape_budget = total_steps
        hard_cap = max(total_steps, min(int(max_total_frames), total_steps + int(sew_max_frames)))
        step_idx = 0
        drape_steps = 0
        while step_idx < hard_cap:
            was_sewing = solver.is_sewing_phase
            step_idx += 1
            tick = perf_counter()
            q_z, v_z = solver.step_frame(body_next_z=None)
            if not np.isfinite(q_z).all() or float(np.max(np.abs(q_z))) > 50.0:
                raise RuntimeError(f"NeDO diverged at step {step_idx} (max|q|={float(np.max(np.abs(q_z))):.3g} m)")
            positions.append(q_z)
            frame_s.append(perf_counter() - tick)
            if was_sewing:
                sew_frames_used += 1
            else:
                drape_steps += 1
                if drape_steps >= drape_budget:
                    break

    solve_s = perf_counter() - t_sim0
    pos_arr = np.asarray(positions, dtype=np.float32)
    times = (np.arange(len(pos_arr), dtype=np.float64) / fps).astype(np.float64)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        positions=pos_arr,
        frame_times_s=times,
        final_velocity_m_s=v_z.astype(np.float32),
    )

    seam_stats = _seam_gap_stats_mm(pos_arr[-1], data)
    motion_peak_gap_mm = seam_stats["max_mm"]
    if poses is not None and len(pos_arr) > eff_settle + 1:
        for fi in range(eff_settle, len(pos_arr)):
            fs = _seam_gap_stats_mm(pos_arr[fi], data)
            if fs["max_mm"] > motion_peak_gap_mm:
                motion_peak_gap_mm = fs["max_mm"]
    seam_stats["motion_peak_max_mm"] = round(float(motion_peak_gap_mm), 3)

    c_sum = dict(solver.construction_summary)
    steps_done = max(len(pos_arr) - 1, 1)
    diag = {
        "stage": "finished",
        "engine": "nedo_pure_warp",
        "preset": eff_preset,
        "fps": float(fps),
        "frames_requested": total_steps,
        "frames_written": int(len(pos_arr)),
        "sew_frames_used": int(sew_frames_used),
        "settle_frames": eff_settle,
        "motion_poses": int(len(poses)) if poses is not None else 0,
        "input_sha256": _file_sha256(input_path),
        "motion_sha256": motion_sha,
        "trajectory_sha256": _file_sha256(output_path),
        "setup_s": round(setup_s, 3),
        "solve_s": round(solve_s, 3),
        "wall_s": round(perf_counter() - t0, 3),
        "fps_effective": round(steps_done / max(solve_s, 1e-6), 2),
        "detections": int(solver.detection_count),
        "overflows": int(solver.overflow_warnings),
        "construction": c_sum,
        "sew_first": c_sum.get("sew_first"),
        "garment_hold": c_sum.get("garment_hold"),
        "stitch_groups": c_sum.get("stitch_groups"),
        "compiler_paths": _compiler_paths.status(),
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
    output_path.with_suffix(".json").write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
    return diag


def main():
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
    parser.add_argument("--no-sew-first", action="store_true", help="Disable zero-gravity sew_first phase")
    parser.add_argument("--sew-max-frames", type=int, default=72)
    parser.add_argument("--max-total-frames", type=int, default=180)
    args = parser.parse_args()

    diag = run_batch_job(
        input_path=args.input,
        material_path=args.material,
        output_path=args.output,
        frames=args.frames,
        fps=args.fps,
        preset=args.preset,
        motion_path=args.motion,
        settle_frames=args.settle_frames,
        assembly_seconds=args.assembly_seconds,
        sew_first=not args.no_sew_first,
        sew_max_frames=args.sew_max_frames,
        max_total_frames=args.max_total_frames,
    )
    print(json.dumps(diag, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
