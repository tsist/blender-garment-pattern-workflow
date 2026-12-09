"""Unit tests: B-05 dart self-seam, B-06 hanging-arm torso exclusion, B-07 Chinese cuff exemption,
knit negative-ease exemption, Part-to-Seam, Move Outside, and 3-level garment diagnosis."""
from __future__ import annotations

import math
import bpy
import numpy as np


def _synthetic_apose_avatar() -> tuple[np.ndarray, np.ndarray]:
    """Build a clean closed A-pose humanoid (ellipsoidal torso + hanging left/right arms)."""
    verts = []
    tris = []

    def add_tube(cx_fn, cy_fn, rx_fn, ry_fn, z0, z1, nz=24, nt=24):
        base = len(verts)
        for iz in range(nz + 1):
            t = iz / nz
            z = z0 + (z1 - z0) * t
            cx, cy = cx_fn(t), cy_fn(t)
            rx, ry = rx_fn(t), ry_fn(t)
            for it in range(nt):
                a = 2.0 * math.pi * it / nt
                verts.append([cx + rx * math.cos(a), cy + ry * math.sin(a), z])
        for iz in range(nz):
            r0 = base + iz * nt
            r1 = base + (iz + 1) * nt
            for it in range(nt):
                itn = (it + 1) % nt
                tris.append([r0 + it, r0 + itn, r1 + itn])
                tris.append([r0 + it, r1 + itn, r1 + it])

    # Torso + legs + head (0.0 to 1.68 m; chest half-width ~0.140 m at z=1.20)
    add_tube(
        lambda t: 0.0,
        lambda t: 0.0,
        lambda t: 0.140 if 0.55 <= t <= 0.82 else (0.165 if 0.45 <= t < 0.55 else (0.065 if t > 0.85 else 0.13)),
        lambda t: 0.110 if 0.55 <= t <= 0.82 else (0.125 if 0.45 <= t < 0.55 else (0.070 if t > 0.85 else 0.10)),
        0.0, 1.68, nz=32, nt=28,
    )
    # Left hanging A-pose arm: shoulder (x=+0.175, z=1.34) -> wrist (x=+0.260, z=0.82), radius 0.042 m
    add_tube(
        lambda t: 0.260 + (0.175 - 0.260) * t,
        lambda t: -0.01,
        lambda t: 0.040 + 0.010 * t,
        lambda t: 0.040 + 0.010 * t,
        0.82, 1.34, nz=16, nt=16,
    )
    # Right hanging A-pose arm
    add_tube(
        lambda t: -0.260 + (-0.175 - (-0.260)) * t,
        lambda t: -0.01,
        lambda t: 0.040 + 0.010 * t,
        lambda t: 0.040 + 0.010 * t,
        0.82, 1.34, nz=16, nt=16,
    )
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def run_tests() -> dict:
    from garment_pattern_workspace_r1 import (
        api,
        garment_diagnosis,
        preflight_audit,
        universal_arrange,
    )

    results = {}

    # 1. B-06: Hanging-arm exclusion keeps chest/armpit torso half-width inside true ribcage (~140 mm, not ~250 mm)
    bx, bt = _synthetic_apose_avatar()
    bmap = universal_arrange.analyze_avatar(bx, body_tris=bt)
    armpit_hx = float(bmap.armpit_half_x) * 1000.0
    assert armpit_hx < 168.0, f"B-06 FAILED: torso armpit_half_x included hanging arm: {armpit_hx:.1f} mm"
    results["b06_arm_exclusion"] = f"PASS (armpit_half_x={armpit_hx:.1f} mm)"

    # 2. B-05: Bodice front piece with edge dart self-seam (p1 == p2) must NOT trigger 332-deg full-cylinder wrap
    # Create a 220x400 mm grid piece representing front-left bodice with a local 20 mm waist dart self-seam
    nx, ny = 8, 12
    xs = np.linspace(-0.11, 0.11, nx)
    ys = np.linspace(0.0, 0.40, ny)
    gx, gy = np.meshgrid(xs, ys)
    rest_xy = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float32)
    nv = len(rest_xy)
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v0 = j * nx + i
            tris.append([v0, v0 + 1, v0 + nx + 1])
            tris.append([v0, v0 + nx + 1, v0 + nx])
    tris = np.asarray(tris, dtype=np.int32)
    # Local waist dart: seam between col 3 and col 4 at bottom rows (2D distance = 31 mm << 0.45 * 220 mm)
    sa_idx = np.array([[3, 3 + nx], [3 + nx, 3 + 2 * nx]], dtype=np.int32)
    sb_idx = np.array([[4, 4 + nx], [4 + nx, 4 + 2 * nx]], dtype=np.int32)
    w = np.full((2, 2), 0.5, dtype=np.float32)
    data = {
        "x0_m": np.column_stack([rest_xy[:, 0], np.full(nv, -0.25), rest_xy[:, 1] + 0.90]).astype(np.float32),
        "rest_xy_m": rest_xy,
        "tri": tris,
        "piece_id": np.zeros(nv, dtype=np.int32),
        "piece_names": np.array(["front_bodice"]),
        "grain_xy": np.array([[0.0, 1.0]], dtype=np.float32),
        "station_seam": np.zeros(2, dtype=np.int32),
        "seam_names": np.array(["dart_waist"]),
        "station_a_idx": sa_idx,
        "station_a_w": w,
        "station_b_idx": sb_idx,
        "station_b_w": w,
        "body_x_m": bx.astype(np.float32),
        "body_tri": bt,
    }
    arranged, rep = universal_arrange.arrange_garment_data(
        data,
        piece_labels={"front_bodice": "前左衣身"},
        mode="full",
    )
    x_arr = arranged["x0_m"]
    # Front bodice must stay on front (-Y) side, NEVER wrap 332 deg onto +Y back!
    assert float(x_arr[:, 1].max()) < 0.05, f"B-05 FAILED: dart self-seam caused full wrap onto back! y_max={x_arr[:,1].max():.3f}"
    results["b05_dart_no_full_wrap"] = f"PASS (y_range=[{x_arr[:,1].min():.3f}, {x_arr[:,1].max():.3f}])"

    # 3. Non-physics Part-to-Seam & Move Outside
    # Two separate pieces: p0 (fixed anchor at y=-0.16) and p1 (displaced at y=-0.45) sewn along right/left edge
    rest_2 = np.vstack([rest_xy, rest_xy + np.array([0.25, 0.0], dtype=np.float32)])
    x0_p0 = np.column_stack([rest_xy[:, 0], np.full(nv, -0.16), rest_xy[:, 1] + 0.90]).astype(np.float32)
    x0_p1 = np.column_stack([rest_xy[:, 0] + 0.22, np.full(nv, -0.45), rest_xy[:, 1] + 0.90]).astype(np.float32)
    sa2 = np.array([[j * nx + (nx - 1), (j + 1) * nx + (nx - 1)] for j in range(ny - 1)], dtype=np.int32)
    sb2 = np.array([[nv + j * nx, nv + (j + 1) * nx] for j in range(ny - 1)], dtype=np.int32)
    w2 = np.full((ny - 1, 2), 0.5, dtype=np.float32)
    data2 = {
        "x0_m": np.vstack([x0_p0, x0_p1]),
        "rest_xy_m": rest_2,
        "tri": np.vstack([tris, tris + nv]),
        "piece_id": np.concatenate([np.zeros(nv, dtype=np.int32), np.ones(nv, dtype=np.int32)]),
        "piece_names": np.array(["p0", "p1"]),
        "grain_xy": np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float32),
        "station_seam": np.zeros(ny - 1, dtype=np.int32),
        "seam_names": np.array(["join_01"]),
        "station_a_idx": sa2,
        "station_a_w": w2,
        "station_b_idx": sb2,
        "station_b_w": w2,
        "body_x_m": bx.astype(np.float32),
        "body_tri": bt,
    }
    gap_before = float(np.linalg.norm(data2["x0_m"][sa2[:, 0]] - data2["x0_m"][sb2[:, 0]], axis=1).mean())
    snapped, snap_rep = universal_arrange.snap_piece_to_seam_data(data2, "p1")
    gap_after = float(np.linalg.norm(snapped["x0_m"][sa2[:, 0]] - snapped["x0_m"][sb2[:, 0]], axis=1).mean())
    assert gap_after < gap_before * 0.25, f"snap_piece_to_seam did not close gap: {gap_before:.3f} -> {gap_after:.3f}"

    # Move Outside: place p1 overlapping directly behind p0 (y=-0.16) and push p1 outward (-Y direction)
    data_ov = dict(data2)
    data_ov["x0_m"] = np.vstack([
        x0_p0,
        np.column_stack([rest_xy[:, 0], np.full(nv, -0.158), rest_xy[:, 1] + 0.90]).astype(np.float32),
    ])
    pushed, push_rep = universal_arrange.push_piece_outside_data(data_ov, ["p1"], clearance_mm=10.0)
    assert float(pushed["x0_m"][nv:, 1].mean()) < float(x0_p0[:, 1].mean()) - 0.005, (
        f"push_piece_outside failed to push p1 outside p0: {pushed['x0_m'][nv:, 1].mean():.4f} vs {x0_p0[:, 1].mean():.4f}"
    )
    results["snap_and_move_outside"] = f"PASS (snap {gap_before*1000:.1f}->{gap_after*1000:.1f} mm, push_ok)"

    # 4. B-07 Chinese cuff exemption ("左袖克夫" <-> "左袖") + knit negative-ease graded exemption
    sc = bpy.data.scenes.new("UT_Preflight")
    try:
        doc = api.view(sc)
        def _rect(pid, name, w_mm, h_mm, fabric_id="cotton_poplin"):
            return {
                "id": pid, "name": name, "fabric_id": fabric_id,
                "points": [
                    {"id": "p0", "x": 0, "y": 0}, {"id": "p1", "x": w_mm, "y": 0},
                    {"id": "p2", "x": w_mm, "y": h_mm}, {"id": "p3", "x": 0, "y": h_mm},
                ],
                "edges": [
                    {"id": "e0", "kind": "LINE"}, {"id": "e1", "kind": "LINE"},
                    {"id": "e2", "kind": "LINE"}, {"id": "e3", "kind": "LINE"},
                ],
            }
        api.commit(sc, {
            "expected_revision": doc["revision"],
            "put": [
                _rect("slv_l", "左袖", 230, 500, "cotton_poplin"),
                _rect("cuff_l", "左袖克夫", 210, 60, "cotton_poplin"),
                _rect("knit_body", "罗纹前片", 240, 400, "rib_knit_2x2"),
                _rect("knit_band", "领口罗纹", 212, 40, "rib_knit_2x2"),
            ],
            "seam_actions": [
                {
                    "op": "PUT",
                    "record": {
                        "id": "s_cuff_l",
                        "name": "左袖口接克夫",
                        "ease_confirmed": True,
                        "a": {"piece": "slv_l", "edge": "e0", "start_mm": 0, "end_mm": 230, "reverse": False},
                        "b": {"piece": "cuff_l", "edge": "e2", "start_mm": 0, "end_mm": 210, "reverse": True},
                    },
                },
                {
                    "op": "PUT",
                    "record": {
                        "id": "s_knit_neck",
                        "name": "罗纹领口负松量",
                        "ease_confirmed": True,
                        "a": {"piece": "knit_body", "edge": "e2", "start_mm": 0, "end_mm": 240, "reverse": False},
                        "b": {"piece": "knit_band", "edge": "e0", "start_mm": 0, "end_mm": 212, "reverse": True},
                    },
                },
            ],
        })
        audit = preflight_audit.audit_garment_preflight(sc)
        assert audit["ok"] and audit["error_count"] == 0, f"B-07/knit preflight failed: {audit}"
        assert len(audit["seam_length_issues"]) == 0, f"Unexpected length issues: {audit['seam_length_issues']}"
        ex_reasons = {n.get("exemption") for n in audit.get("exempted_ease_notes", ())}
        assert "cuff_gather_ease" in ex_reasons, f"B-07 cuff_gather_ease missing: {audit}"
        assert any("knit" in str(r) or "rib" in str(r) for r in ex_reasons), f"Knit negative-ease exemption missing: {ex_reasons}"
        results["b07_and_knit_preflight"] = f"PASS (exempted={sorted(ex_reasons)})"

        # 5. 3-level garment diagnosis schema check (before try-on -> unchecked_items honest report)
        diag = garment_diagnosis.diagnose_garment(sc)
        assert "confirmed_issues" in diag and "candidate_issues" in diag and "unchecked_items" in diag
        assert len(diag["unchecked_items"]) >= 1, "Expected honest unchecked_items when no try-on exists yet"
        results["diagnosis_3level"] = f"PASS (unchecked={len(diag['unchecked_items'])})"
    finally:
        bpy.data.scenes.remove(sc)

    return results
