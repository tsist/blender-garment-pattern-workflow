"""Unit tests: collision exclusion Union-Find, CSR symmetry, sew_first, GarmentHold, compiler_paths, hysteresis."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import numpy as np


def run_tests() -> dict:
    from garment_pattern_workspace_r1.backends import (
        compiler_paths,
        fabric_data,
        nedo_collision,
        sew_first,
    )

    results = {}

    # 1. Transitive stitch_group_pairs (dominant vertex only -> zero along-seam chaining) + strict EE CSR symmetry
    # Build two 10-vertex strips (20 verts) sewn together along 10 stations with interpolated weights (0.8, 0.2)
    n_verts = 20
    tris = []
    for i in range(4):
        # Strip A: 0..4 (top), 5..9 (bottom)
        tris.append([i, i + 1, i + 5])
        tris.append([i + 1, i + 6, i + 5])
        # Strip B: 10..14 (top), 15..19 (bottom)
        tris.append([10 + i, 10 + i + 1, 10 + i + 5])
        tris.append([10 + i + 1, 10 + i + 6, 10 + i + 5])
    tris = np.asarray(tris, dtype=np.int32)
    # 4 seam stations joining Strip A top edge (0..4) to Strip B top edge (10..14)
    sa_idx = np.array([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=np.int32)
    sa_w = np.array([[0.8, 0.2], [0.8, 0.2], [0.8, 0.2], [0.8, 0.2]], dtype=np.float32)
    sb_idx = np.array([[10, 11], [11, 12], [12, 13], [13, 14]], dtype=np.int32)
    sb_w = np.array([[0.8, 0.2], [0.8, 0.2], [0.8, 0.2], [0.8, 0.2]], dtype=np.float32)

    # Extract unique undirected mesh edges
    e_raw = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e_sorted = np.sort(e_raw, axis=1)
    edges = np.unique(e_sorted, axis=0).astype(np.int32)
    assert len(edges) > 0

    # Add a 3-way junction (vertex 0 also sewn to vertex 15) to verify transitive closure without along-seam chaining
    vt_off, vt_idx, ee_off, ee_idx, stats = nedo_collision.build_contact_exclusion_csr_with_stats(
        tris,
        edges,
        n_verts,
        sa_idx,
        sa_w,
        sb_idx,
        sb_w,
        extra_links=[(0, 15)],
        rings=1,
        transitive_stitches=True,
    )
    assert stats["too_big"] == 0, f"Unexpected chained stitch group: {stats}"
    assert stats["largest"] == 3, f"Expected 3-way junction largest=3, got {stats}"
    assert stats["ee_sym_added"] == 0 or len(ee_off) == len(edges) + 1
    assert len(vt_off) == n_verts + 1 and len(ee_off) == len(edges) + 1
    # Verify strict symmetry of EE CSR
    for e_i in range(len(edges)):
        nbrs = ee_idx[ee_off[e_i] : ee_off[e_i + 1]]
        for e_j in nbrs:
            back = ee_idx[ee_off[int(e_j)] : ee_off[int(e_j) + 1]]
            assert e_i in back, f"Asymmetric EE exclusion: {e_i} -> {e_j} missing reverse!"
    results["collision_csr_and_union_find"] = f"PASS (largest={stats['largest']}, sym_added={stats['ee_sym_added']})"

    # 2. PieceSewing (`together` & `per_piece`) + GarmentHold preserving user-frozen pieces
    # 4 vertices across 2 pieces (piece 0: v0, v1; piece 1: v2, v3), stitched (0, 2)
    vp = np.array([0, 0, 1, 1], dtype=np.int32)
    ps_tog = sew_first.PieceSewing(
        vp,
        n_pieces=2,
        stitches=np.array([[0, 2]], dtype=np.int32),
        gap_mm=3.5,
        max_frames=10,
        stall_frames=4,
    )
    # Feed positions with decreasing seam gaps (20 mm -> 8 mm -> 1.8 mm) -> closes at frame 3 in 'together' mode
    closed_at = None
    for f, g_mm in enumerate((20.0, 8.0, 1.8), 1):
        pos = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [g_mm * 0.001, 0.0, 0.0], [0.1, 0.1, 0.0]], dtype=np.float32)
        ps_tog.step(f, pos)
        if ps_tog.all_sewn():
            closed_at = f
            break
    assert closed_at == 3 and ps_tog.mode == "together" and ps_tog.all_closed_by == "widest", (
        f"Expected close at frame 3 together/widest, got {closed_at}, {ps_tog.summary()}"
    )

    # Per-piece mode: pieces 0 & 1 already closed (< 1 mm), piece 2 floating (20 mm away from piece 1)
    vp3 = np.array([0, 1, 2], dtype=np.int32)
    ps_pp = sew_first.PieceSewing(
        vp3,
        n_pieces=3,
        stitches=np.array([[0, 1], [1, 2]], dtype=np.int32),
        gap_mm=3.5,
        max_frames=10,
    )
    pos3 = np.array([[0.0, 0.0, 0.0], [0.0005, 0.0, 0.0], [0.025, 0.0, 0.0]], dtype=np.float32)
    ps_pp.step(0, pos3)
    fl = ps_pp.floating()
    assert ps_pp.mode == "per_piece" and (not fl[0]) and (not fl[1]) and bool(fl[2]), (
        f"Expected per_piece [False, False, True], got mode={ps_pp.mode} fl={fl.tolist()}"
    )

    # Regression check: pre-wrapped sleeve tube (closed self-seam 0<->1 on piece 0, open armscye 1<->2 to piece 1)
    # MUST stay in 'together' mode (never falsely mark sleeve sewn & freeze it via GarmentHold!)
    vp_slv = np.array([0, 0, 1], dtype=np.int32)
    ps_slv = sew_first.PieceSewing(
        vp_slv,
        n_pieces=2,
        stitches=np.array([[0, 1], [1, 2]], dtype=np.int32),
        gap_mm=3.5,
        max_frames=10,
    )
    pos_slv = np.array([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.150, 0.0, 0.0]], dtype=np.float32)
    ps_slv.step(0, pos_slv)
    assert ps_slv.mode == "together" and ps_slv.floating().tolist() == [True, True], (
        f"Closed self-seam sleeve must stay 'together' while cross-piece seam is open! got mode={ps_slv.mode} fl={ps_slv.floating()}"
    )

    # GarmentHold holds sewn piece 1 while piece 2 floats, NEVER touches user-frozen piece 0!
    gh = sew_first.GarmentHold(n_vertices=3, stall_frames=20)
    user_frozen = np.array([True, False, False], dtype=bool)
    res_hold = gh.update(0, fl, user_frozen, vp3, widest_mm=24.5)
    assert res_hold is not None
    held_p, on_v, back_v = res_hold
    assert held_p.tolist() == [False, True, False], f"GarmentHold should hold only piece 1 (not user-frozen 0): {held_p}"
    assert on_v.tolist() == [False, True, False]
    # Once piece 2 closes, piece 1 is released while user-frozen piece 0 stays untouched
    res_rel = gh.update(1, np.array([False, False, False]), user_frozen, vp3, widest_mm=1.0)
    assert res_rel is not None
    held_p2, on_v2, back_v2 = res_rel
    assert held_p2.tolist() == [False, False, False] and back_v2.tolist() == [False, True, False]
    results["sew_first_and_garment_hold"] = "PASS (together, per_piece, user_frozen preserved)"

    # 3. compiler_paths non-ASCII Windows path handling
    with tempfile.TemporaryDirectory(prefix="测试中文路径_") as td:
        p_cn = Path(td) / "缓存目录"
        p_cn.mkdir(parents=True, exist_ok=True)
        mapped = str(compiler_paths.ascii_alias(str(p_cn)))
        assert mapped.isascii(), f"Expected pure ASCII mapped path, got {mapped!r}"
        assert Path(mapped).exists(), f"Mapped ASCII path does not exist: {mapped!r}"
    results["compiler_paths_non_ascii"] = "PASS"

    # 4. KES hysteresis_parameters ordering across woven / knit / sheer
    dummy_data = {
        "piece_names": np.array(["woven", "knit", "sheer"]),
        "piece_density_kg_m2": np.array([0.28, 0.20, 0.06], dtype=np.float64),
        "piece_compliance": np.array(
            [
                [0.4, 0.4, 0.5, 0.4, 0.4],   # crisp heavy woven
                [2.5, 3.0, 2.5, 1.5, 1.5],   # knit
                [1.2, 1.2, 2.0, 8.0, 8.0],   # sheer/lining
            ],
            dtype=np.float64,
        ),
    }
    yld, hyst, comp = fabric_data.hysteresis_parameters(dummy_data, {})
    assert yld.shape == (3,) and hyst.shape == (3,) and comp.shape == (3,)
    assert float(hyst.max()) <= 0.55 + 1e-6, f"hyst_ratio exceeded 0.55 safety cap: {hyst}"
    assert yld[0] > yld[2], f"Expected crisp woven yield_angle > sheer: {yld}"
    assert 0.1 <= float(comp.min()) and float(comp.max()) <= 1.0
    results["hysteresis_parameters"] = f"PASS (yield={np.round(yld, 3).tolist()}, hyst={np.round(hyst, 3).tolist()})"

    return results
