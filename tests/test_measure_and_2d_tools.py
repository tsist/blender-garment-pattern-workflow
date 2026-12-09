"""Unit tests: ISO 8559-1 convex-hull tape vs surface perimeter, body measurement, and all 5 2D tailoring tools."""
from __future__ import annotations

import math
import bpy
import numpy as np


def _build_concave_mesh_obj(name: str, scene: bpy.types.Scene) -> bpy.types.Object:
    """Create a 1.66 m tall humanoid torso cylinder with a realistic chest/back cleavage groove."""
    verts = []
    faces = []
    nz, nt = 36, 48
    for iz in range(nz + 1):
        t = iz / nz
        z = 1.66 * t
        rx = 0.145 if 0.55 <= t <= 0.80 else (0.165 if 0.44 <= t < 0.55 else (0.065 if t > 0.86 else 0.125))
        ry = 0.115 if 0.55 <= t <= 0.80 else (0.125 if 0.44 <= t < 0.55 else (0.070 if t > 0.86 else 0.100))
        for it in range(nt):
            a = 2.0 * math.pi * it / nt
            # Add front (-Y) and back (+Y) anatomical groove so surface > convex-hull tape perimeter!
            groove = 0.014 * math.exp(-((math.cos(a)) ** 2) / 0.06) if 0.58 <= t <= 0.80 else 0.0
            x = rx * math.cos(a)
            y = (ry - groove) * math.sin(a)
            verts.append((x, y, z))
    for iz in range(nz):
        r0 = iz * nt
        r1 = (iz + 1) * nt
        for it in range(nt):
            itn = (it + 1) % nt
            faces.append((r0 + it, r0 + itn, r1 + itn, r1 + it))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


def run_tests() -> dict:
    from garment_pattern_workspace_r1 import (
        api,
        garment_measure,
        geometry,
        pattern_tools_2d,
        section_geometry,
    )

    results = {}

    # 1. Convex-hull tape vs concave surface perimeter
    # Star-like indented polygon -> tape perimeter strictly smaller than surface perimeter
    angles = np.linspace(0, 2 * math.pi, 64, endpoint=False)
    r = 100.0 - 20.0 * np.exp(-((np.cos(angles)) ** 2) / 0.05)
    pts2d = np.column_stack([r * np.cos(angles), r * np.sin(angles)])
    surf_p = float(np.linalg.norm(np.roll(pts2d, -1, axis=0) - pts2d, axis=1).sum())
    tape_p = section_geometry.tape_perimeter_mm(pts2d)
    assert tape_p < surf_p - 5.0, f"Expected convex-hull tape ({tape_p:.1f}) < concave surface ({surf_p:.1f})"
    results["tape_vs_surface_hull"] = f"PASS (tape={tape_p:.1f} mm < surface={surf_p:.1f} mm)"

    sc = bpy.data.scenes.new("UT_Measure_2D")
    try:
        # 2. ISO 8559-1 body measurement + 2D silhouette on synthetic mannequin
        av = _build_concave_mesh_obj("UT_Avatar", sc)
        sc.gpw_place.reference = av
        sc.gpw_place.avatar_collision_enabled = True
        iso_tape = garment_measure.measure_body_iso(sc, mode="tape")
        iso_surf = garment_measure.measure_body_iso(sc, mode="surface")
        m_t = iso_tape["measurements"]
        m_s = iso_surf["measurements"]
        assert "chest" in m_t and "waist" in m_t and "hip" in m_t and "height" in m_t
        assert abs(m_t["height"]["value_mm"] - 1660.0) < 5.0
        assert m_t["chest"]["value_mm"] < m_s["chest"]["value_mm"], (
            f"Expected chest tape ({m_t['chest']['value_mm']:.1f}) < surface ({m_s['chest']['value_mm']:.1f})"
        )
        sil = garment_measure.avatar_silhouette_2d(sc)
        assert len(sil) >= 16, f"Expected valid 2D silhouette contour, got {len(sil)} pts"
        results["iso_8559_body_measure"] = f"PASS (items={len(m_t)}, chest_tape={m_t['chest']['value_mm']:.1f} mm)"

        # 3. All 5 high-frequency 2D tailoring tools
        doc = api.view(sc)
        base_piece = {
            "id": "bodice", "name": "原型衣片",
            "points": [
                {"id": "p0", "x": 0.0, "y": 0.0},
                {"id": "p1", "x": 220.0, "y": 0.0},
                {"id": "p2", "x": 220.0, "y": 320.0},
                {"id": "p3", "x": 0.0, "y": 320.0},
            ],
            "edges": [
                {"id": "e0", "kind": "LINE"},
                {"id": "e1", "kind": "LINE"},
                {"id": "e2", "kind": "LINE"},
                {"id": "e3", "kind": "LINE"},
            ],
        }
        panel_b = {
            "id": "panel_b", "name": "邻接片",
            "points": [
                {"id": "q0", "x": 260.0, "y": 0.0},
                {"id": "q1", "x": 460.0, "y": 0.0},
                {"id": "q2", "x": 460.0, "y": 320.0},
                {"id": "q3", "x": 260.0, "y": 320.0},
            ],
            "edges": [
                {"id": "f0", "kind": "LINE"},
                {"id": "f1", "kind": "LINE"},
                {"id": "f2", "kind": "LINE"},
                {"id": "f3", "kind": "LINE"},
            ],
        }
        base_piece["darts"] = {
            "d_waist": {
                "id": "d_waist",
                "edge_id": "e0",
                "along_mm": 110.0,
                "width_mm": 24.0,
                "depth_mm": 110.0,
            }
        }
        api.commit(sc, {
            "expected_revision": doc["revision"],
            "put": [base_piece, panel_b],
            "seam_actions": [{
                "op": "PUT",
                "record": {
                    "id": "s_side", "name": "侧缝",
                    "a": {"piece": "bodice", "edge": "e1", "start_mm": 0, "end_mm": 320, "reverse": False},
                    "b": {"piece": "panel_b", "edge": "f3", "start_mm": 0, "end_mm": 320, "reverse": True},
                },
            }],
            "line_actions": [{
                "op": "put",
                "record": {
                    "id": "il_pocket",
                    "piece": "bodice",
                    "name": "贴袋框",
                    "closed": True,
                    "points": [
                        {"id": "lp0", "x": 60.0, "y": 120.0},
                        {"id": "lp1", "x": 160.0, "y": 120.0},
                        {"id": "lp2", "x": 160.0, "y": 230.0},
                        {"id": "lp3", "x": 60.0, "y": 230.0},
                    ],
                    "edges": [
                        {"id": "le0", "kind": "LINE"},
                        {"id": "le1", "kind": "LINE"},
                        {"id": "le2", "kind": "LINE"},
                        {"id": "le3", "kind": "LINE"},
                    ],
                },
            }],
        })
        doc = api.view(sc)
        dart_id = "d_waist"
        line_id = next(iter(doc["internal_lines"]))

        # Tool 1: true_dart_mouth (闭省修顺)
        r_dart = pattern_tools_2d.true_dart_mouth(sc, "bodice", dart_id)
        assert r_dart["cap_mm"] and len(r_dart["cap_mm"]) == 2
        assert dart_id in api.view(sc)["pieces"]["bodice"]["darts"]

        # Tool 2: blend_seam_corner (跨缝顺角 — before slashing panel_b so seam edge IDs stay live)
        seam_id = next(iter(api.view(sc)["seams"]))
        r_blend = pattern_tools_2d.blend_seam_corner(sc, seam_id, endpoint="end", span_mm=30.0)
        assert r_blend["seam_id"] == seam_id

        # Tool 3: slash_and_spread (剪展加摆/抽褶)
        w_before = geometry.edge_length(api.view(sc)["pieces"]["panel_b"], 0)
        r_spread = pattern_tools_2d.slash_and_spread(
            sc, "panel_b", (360.0, 320.0), (360.0, 0.0),
            spread_mm=45.0, mode="fan",
        )
        assert r_spread["spread_mm"] == 45.0
        pts_after = api.view(sc)["pieces"]["panel_b"]["points"]
        span_x = max(p["x"] for p in pts_after) - min(p["x"] for p in pts_after)
        assert span_x > w_before + 20.0, f"slash_and_spread did not widen panel: {span_x:.1f} vs {w_before:.1f}"

        # Tool 4: clone_internal_as_piece (一键克隆贴袋并缝合)
        r_clone = pattern_tools_2d.clone_internal_as_piece(sc, "bodice", line_id, open_top=True, auto_sew=True)
        new_pid = r_clone["new_piece_id"]
        assert new_pid in api.view(sc)["pieces"]
        assert r_clone["tacks_created"] >= 6, f"Expected >=6 sewn pocket tacks with open_top, got {r_clone}"

        # Tool 5: extend_outline_keep_internal (轮廓外扩保留内线)
        all_eids = [e["id"] for e in api.view(sc)["pieces"][new_pid]["edges"]]
        r_ext = pattern_tools_2d.extend_outline_keep_internal(sc, new_pid, all_eids, 15.0)
        assert r_ext["internal_line_id"] in api.view(sc)["internal_lines"]
        p_ext = api.view(sc)["pieces"][new_pid]
        ext_w = max(p["x"] for p in p_ext["points"]) - min(p["x"] for p in p_ext["points"])
        assert ext_w > 125.0, f"Expected extended pocket width > 125 mm, got {ext_w:.1f}"

        results["five_2d_tailor_tools"] = "PASS (all 5 tools verified)"
    finally:
        for ob in list(sc.objects):
            me = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if me and me.users == 0:
                bpy.data.meshes.remove(me)
        bpy.data.scenes.remove(sc)

    return results
