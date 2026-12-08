"""Identify a Newton state by the geometry, attachments and fabric used to compute it."""
import hashlib
import json

import numpy as np


def model_signature(data, material, two_stage):
    digest = hashlib.sha256()
    keys = ("x0_m", "rest_xy_m", "tri", "piece_id", "piece_names", "grain_xy", "body_x_m", "body_tri",
            "station_a_idx", "station_a_w", "station_b_idx", "station_b_w",
            "pin_idx", "pin_w", "pin_target_m", "density_kg_m2", "body_clearance_m",
            "piece_density_kg_m2", "piece_compliance")
    for name in keys:
        if name not in data:
            continue
        a = np.ascontiguousarray(data[name])
        digest.update(json.dumps([name, a.dtype.str, a.shape]).encode())
        digest.update(a.tobytes())
    params = {k: material[k] for k in ("model_baselines", "relative_compliance")}
    digest.update(json.dumps([params, bool(two_stage)], sort_keys=True, allow_nan=False).encode())
    return digest.hexdigest()


def released_state(archive, data, signature):
    p = archive["positions"]
    v = archive["final_velocity_m_s"]
    time = (archive["solver_time_s"].item() if "solver_time_s" in archive
            else archive["frame_times_s"][-1])
    if (p.ndim != 3 or not len(p) or p.shape[1:] != data["x0_m"].shape or v.shape != p.shape[1:]
            or not np.isfinite(p[-1]).all() or not np.isfinite(v).all() or not np.isfinite(time)):
        raise ValueError("Invalid cloth position, velocity or solver time in checkpoint")
    if time < 1.25:
        raise ValueError("Motion requires a completed assembly phase with released trial pins")
    if "model_signature" in archive:
        if str(archive["model_signature"].item()) != signature:
            raise ValueError("Checkpoint belongs to a different pattern, fabric, attachment set or solver mode")
        compatibility = "model_signature"
    else:
        if not np.allclose(p[0], data["x0_m"], atol=1.e-6, rtol=0):
            raise ValueError("Legacy checkpoint first frame does not match the supplied garment placement")
        compatibility = "legacy_arranged_geometry_only"
    body = archive["final_body_x_m"] if "final_body_x_m" in archive else data["body_x_m"]
    if body.shape != data["body_x_m"].shape or not np.isfinite(body).all():
        raise ValueError("Invalid final body surface in checkpoint")
    return p[-1], v, time, body, compatibility
