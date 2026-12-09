"""ISO 8559-1 Convex-Hull Tape Body Measurement, Post-Try-On Garment Ease Loop, and 2D Avatar Silhouette Overlay.

All coordinates are world millimetres (Z up, avatar facing -Y, left +X, right -X).
Supports both 'tape' (2D convex hull bridging hollows like a tailor's tape, default) and 'surface' modes.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from time import perf_counter

import bpy
import gpu
from gpu_extras.batch import batch_for_shader
import numpy as np

from . import api, avatar_reference, precise_tryon, section_geometry, universal_arrange


BODY_ISO_KEY = "gpw_body_iso_v1"
GARMENT_EASE_KEY = "gpw_garment_ease_v1"
_SILHOUETTE_CACHE: dict[tuple, list[tuple[float, float]]] = {}
_SIL_HANDLE = None

ISO_ITEMS = (
    ("height", "height", "身高"),
    ("neck_height", "height", "颈窝/颈根高"),
    ("crotch_height", "height", "裆高"),
    ("back_length", "length", "后背长"),
    ("neck", "girth", "颈根围"),
    ("chest", "girth", "胸围"),
    ("waist", "girth", "腰围"),
    ("hip", "girth", "臀围"),
    ("upper_arm_L", "girth", "左上臂围"),
    ("upper_arm_R", "girth", "右上臂围"),
    ("wrist_L", "girth", "左手腕围"),
    ("wrist_R", "girth", "右手腕围"),
    ("thigh_L", "girth", "左大腿围"),
    ("thigh_R", "girth", "右大腿围"),
    ("knee_L", "girth", "左膝围"),
    ("knee_R", "girth", "右膝围"),
)
ISO_LABELS = {k: zh for k, _, zh in ISO_ITEMS}
ISO_KINDS = {k: kind for k, kind, _ in ISO_ITEMS}


def _plane_frame(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = ref - float(np.dot(ref, n)) * n
    u /= max(float(np.linalg.norm(u)), 1e-12)
    v = np.cross(n, u)
    return u, v, n


def _slice_plane_points(verts_mm: np.ndarray, tris: np.ndarray, origin_mm: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Cut a triangle mesh with plane (origin_mm, normal) returning (all_2d_pts, list_of_2d_components)."""
    u, v, n = _plane_frame(normal)
    d = (verts_mm - origin_mm[None, :]) @ n
    d = np.where(np.abs(d) < 1e-6, 1e-6, d)
    dt = d[tris]
    hit = (dt.min(axis=1) < 0.0) & (dt.max(axis=1) > 0.0)
    ht = tris[hit]
    if len(ht) < 3:
        return np.zeros((0, 2), dtype=np.float64), []
    e_all = np.vstack([ht[:, [0, 1]], ht[:, [1, 2]], ht[:, [2, 0]]])
    da = d[e_all[:, 0]]
    db = d[e_all[:, 1]]
    cut = (da * db) < 0.0
    if not np.any(cut):
        return np.zeros((0, 2), dtype=np.float64), []
    ec = e_all[cut]
    t = da[cut] / (da[cut] - db[cut])
    p3 = verts_mm[ec[:, 0]] + t[:, None] * (verts_mm[ec[:, 1]] - verts_mm[ec[:, 0]])
    rel = p3 - origin_mm[None, :]
    p2 = np.column_stack([rel @ u, rel @ v])

    # Cluster into connected section loops using triangle adjacency + 0.5 mm quantized endpoints
    n_ht = len(ht)
    tri_ids = np.tile(np.arange(n_ht, dtype=np.int64), 3)[cut]
    order = np.argsort(tri_ids, kind="stable")
    tri_ids = tri_ids[order]
    p2_s = p2[order]
    q = np.round(p2_s * 2.0).astype(np.int64)
    same = np.flatnonzero(tri_ids[:-1] == tri_ids[1:])
    if len(same) < 3:
        return p2, [p2] if len(p2) >= 3 else []

    node_map: dict[tuple[int, int], int] = {}
    node_xy: list[np.ndarray] = []
    segs: list[tuple[int, int]] = []
    for ia, ib in zip(same.tolist(), (same + 1).tolist()):
        ka = (int(q[ia, 0]), int(q[ia, 1]))
        kb = (int(q[ib, 0]), int(q[ib, 1]))
        if ka not in node_map:
            node_map[ka] = len(node_xy)
            node_xy.append(p2_s[ia])
        if kb not in node_map:
            node_map[kb] = len(node_xy)
            node_xy.append(p2_s[ib])
        segs.append((node_map[ka], node_map[kb]))
    parent = list(range(len(node_xy)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in segs:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(node_xy)):
        groups[_find(i)].append(i)
    arr_xy = np.asarray(node_xy, dtype=np.float64)
    comps = [arr_xy[idxs] for idxs in groups.values() if len(idxs) >= 4]
    return arr_xy, comps


def _ordered_loop_perimeter(pts_2d: np.ndarray) -> float:
    if len(pts_2d) < 3:
        return 0.0
    c = pts_2d.mean(axis=0)
    ang = np.arctan2(pts_2d[:, 1] - c[1], pts_2d[:, 0] - c[0])
    ordered = pts_2d[np.argsort(ang)]
    closed = np.vstack([ordered, ordered[:1]])
    return float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())


def _point_in_poly(pt: np.ndarray, poly: np.ndarray) -> bool:
    x, y = float(pt[0]), float(pt[1])
    X, Y = poly[:, 0], poly[:, 1]
    X2, Y2 = np.roll(X, -1), np.roll(Y, -1)
    c = ((Y > y) != (Y2 > y)) & (x < (X2 - X) * (y - Y) / np.where(Y2 - Y == 0.0, 1e-12, Y2 - Y) + X)
    return bool(int(np.sum(c)) % 2)


def _best_ring_for_target(
    verts_mm: np.ndarray,
    tris: np.ndarray,
    origin_mm: np.ndarray,
    normal: np.ndarray,
    target_mm: np.ndarray | None = None,
    *,
    max_radius_mm: float = 260.0,
) -> dict | None:
    """Select the loop surrounding or nearest to target_mm and return both tape (convex hull) & surface girth."""
    _, comps = _slice_plane_points(verts_mm, tris, origin_mm, normal)
    if not comps:
        return None
    u, v, _ = _plane_frame(normal)
    tgt = origin_mm if target_mm is None else np.asarray(target_mm, dtype=np.float64)
    q = np.array([float(np.dot(tgt - origin_mm, u)), float(np.dot(tgt - origin_mm, v))], dtype=np.float64)

    best_comp = None
    best_score = 1e18
    for comp in comps:
        hull = section_geometry.convex_hull_2d(comp)
        if len(hull) < 3:
            continue
        ctr = hull.mean(axis=0)
        rad = float(np.max(np.linalg.norm(hull - ctr[None, :], axis=1)))
        if rad > max_radius_mm:
            continue
        inside = _point_in_poly(q, hull)
        dist = 0.0 if inside else float(np.min(np.linalg.norm(hull - q[None, :], axis=1))) + 1000.0
        # Prefer enclosing loop; tie-break by smaller perimeter
        score = dist + (section_geometry.tape_perimeter_mm(hull) * 1e-4 if inside else 0.0)
        if score < best_score:
            best_score = score
            best_comp = comp
    if best_comp is None:
        return None
    hull = section_geometry.convex_hull_2d(best_comp)
    tape_mm = section_geometry.tape_perimeter_mm(hull)
    surf_mm = _ordered_loop_perimeter(best_comp)
    return dict(
        tape_mm=round(float(tape_mm), 2),
        surface_mm=round(float(max(surf_mm, tape_mm)), 2),
        center_2d=hull.mean(axis=0).tolist(),
        radius_mm=round(float(np.max(np.linalg.norm(hull - hull.mean(axis=0)[None, :], axis=1))), 2),
        point_count=int(len(best_comp)),
    )


def _evaluate_avatar_mm(scene, reference=None) -> tuple[np.ndarray, np.ndarray, str, dict | None]:
    ref = reference or getattr(getattr(scene, "gpw_place", None), "reference", None)
    if ref is None or ref.type != "MESH":
        raise ValueError("当前场景缺少参考人台网格，无法执行 ISO 8559-1 自动量体。")
    matrix, pts, tris, _ = avatar_reference.evaluated_mesh(scene, ref)
    world_mm = (pts @ matrix[:3, :3].T + matrix[:3, 3]) * 1000.0
    bone_hints = universal_arrange.extract_armature_landmarks(ref)
    return world_mm.astype(np.float64), tris.astype(np.int32), ref.name, bone_hints


def measure_body_iso_data(
    body_verts_mm: np.ndarray,
    body_tris: np.ndarray,
    *,
    mode: str = "tape",
    bone_hints: dict | None = None,
) -> dict:
    """Pure-NumPy ISO 8559-1 anatomical body measurement returning values + exact cutting planes."""
    body_m = np.asarray(body_verts_mm, dtype=np.float64) * 0.001
    av = universal_arrange.analyze_avatar(body_m, bone_hints=bone_hints, body_tris=body_tris)
    z0_mm = av.z_min * 1000.0
    H_mm = av.height * 1000.0
    cx_mm, cy_mm = av.center_xy[0] * 1000.0, av.center_xy[1] * 1000.0

    # Refine bust / waist / hip Z from exact arm-excluded torso profile (av.torso_rx * av.torso_ry)
    tz_mm = av.torso_z * 1000.0
    area_proxy = av.torso_rx * av.torso_ry if (av.torso_rx is not None and av.torso_ry is not None) else np.mean(av.torso_radii, axis=1) ** 2
    zc_mm = av.z_crotch * 1000.0
    za_mm = av.z_armpit * 1000.0
    zn_mm = av.z_neck_base * 1000.0
    TL = max(zn_mm - zc_mm, 200.0)

    w_mask = (tz_mm >= zc_mm + 0.18 * TL) & (tz_mm <= za_mm - 0.12 * TL)
    z_waist = float(tz_mm[w_mask][int(np.argmin(area_proxy[w_mask]))]) if np.any(w_mask) else (av.z_waist * 1000.0)
    h_mask = (tz_mm >= zc_mm + 0.04 * TL) & (tz_mm <= z_waist - 0.04 * TL)
    ry_arr = av.torso_ry if av.torso_ry is not None else np.mean(av.torso_radii, axis=1)
    z_hip = float(tz_mm[h_mask][int(np.argmax(ry_arr[h_mask]))]) if np.any(h_mask) else (av.z_hip * 1000.0)
    b_mask = (tz_mm >= z_waist + 0.08 * TL) & (tz_mm <= za_mm - 0.03 * TL)
    z_chest = float(tz_mm[b_mask][int(np.argmax(area_proxy[b_mask]))]) if np.any(b_mask) else (av.z_chest * 1000.0)

    def _t_center(z_mm: float) -> np.ndarray:
        zc = np.clip(z_mm * 0.001, av.torso_z[0], av.torso_z[-1])
        return np.array([
            float(np.interp(zc, av.torso_z, av.torso_centers[:, 0])) * 1000.0,
            float(np.interp(zc, av.torso_z, av.torso_centers[:, 1])) * 1000.0,
            z_mm,
        ], dtype=np.float64)

    planes: dict[str, tuple[np.ndarray, np.ndarray, float]] = {
        "neck": (_t_center(zn_mm + 8.0), np.array([0.0, 0.0, 1.0]), 110.0),
        "chest": (_t_center(z_chest), np.array([0.0, 0.0, 1.0]), 260.0),
        "waist": (_t_center(z_waist), np.array([0.0, 0.0, 1.0]), 240.0),
        "hip": (_t_center(z_hip), np.array([0.0, 0.0, 1.0]), 280.0),
    }

    for key_prefix, limb in (("L", av.arm_L), ("R", av.arm_R)):
        # Upper arm at ~28% along arm axis; wrist at ~92% along arm axis
        s_ua = limb.s_samples[0] + 0.28 * limb.length
        s_wr = limb.s_samples[0] + 0.92 * limb.length
        o_ua = np.array([float(np.interp(s_ua, limb.s_samples, limb.centers[:, d])) for d in range(3)]) * 1000.0
        o_wr = np.array([float(np.interp(s_wr, limb.s_samples, limb.centers[:, d])) for d in range(3)]) * 1000.0
        planes[f"upper_arm_{key_prefix}"] = (o_ua, limb.axis.copy(), 110.0)
        planes[f"wrist_{key_prefix}"] = (o_wr, limb.axis.copy(), 80.0)

    for key_prefix, limb in (("L", av.leg_L), ("R", av.leg_R)):
        s_th = limb.s_samples[0] + 0.14 * limb.length
        s_kn = limb.s_samples[0] + 0.52 * limb.length
        o_th = np.array([float(np.interp(s_th, limb.s_samples, limb.centers[:, d])) for d in range(3)]) * 1000.0
        o_kn = np.array([float(np.interp(s_kn, limb.s_samples, limb.centers[:, d])) for d in range(3)]) * 1000.0
        planes[f"thigh_{key_prefix}"] = (o_th, np.array([0.0, 0.0, 1.0]), 150.0)
        planes[f"knee_{key_prefix}"] = (o_kn, np.array([0.0, 0.0, 1.0]), 110.0)

    use_tape = str(mode).lower() != "surface"
    measurements: dict[str, dict] = {
        "height": dict(label=ISO_LABELS["height"], kind="height", value_mm=round(H_mm, 1)),
        "neck_height": dict(label=ISO_LABELS["neck_height"], kind="height", value_mm=round(zn_mm - z0_mm, 1)),
        "crotch_height": dict(label=ISO_LABELS["crotch_height"], kind="height", value_mm=round(zc_mm - z0_mm, 1)),
        "back_length": dict(label=ISO_LABELS["back_length"], kind="length", value_mm=round(max(zn_mm - z_waist, 0.0), 1)),
    }
    plane_meta: dict[str, dict] = {}
    for key, (orig, nrm, max_r) in planes.items():
        ring = _best_ring_for_target(body_verts_mm, body_tris, orig, nrm, orig, max_radius_mm=max_r)
        if ring is None:
            continue
        val = ring["tape_mm"] if use_tape else ring["surface_mm"]
        measurements[key] = dict(
            label=ISO_LABELS[key],
            kind="girth",
            value_mm=round(val, 2),
            tape_mm=ring["tape_mm"],
            surface_mm=ring["surface_mm"],
            z_mm=round(float(orig[2]), 1),
        )
        plane_meta[key] = dict(
            origin_mm=[round(float(v), 2) for v in orig.tolist()],
            normal=[round(float(v), 6) for v in nrm.tolist()],
            body_radius_mm=ring["radius_mm"],
            body_tape_mm=ring["tape_mm"],
            body_surface_mm=ring["surface_mm"],
        )

    return dict(
        standard="ISO 8559-1",
        mode="tape" if use_tape else "surface",
        measurements=measurements,
        planes=plane_meta,
    )


def measure_body_iso(scene, reference=None, *, mode: str = "tape") -> dict:
    """Measure all 16 ISO 8559-1 landmarks/girths on the scene's avatar and cache on scene."""
    t0 = perf_counter()
    body_mm, body_tris, ref_name, bone_hints = _evaluate_avatar_mm(scene, reference)
    res = measure_body_iso_data(body_mm, body_tris, mode=mode, bone_hints=bone_hints)
    res["reference_name"] = ref_name
    res["elapsed_ms"] = round((perf_counter() - t0) * 1000.0, 2)
    scene[BODY_ISO_KEY] = json.dumps(res, ensure_ascii=False)
    return res


def measure_garment_ease(
    scene,
    *,
    target: str = "auto",
    mode: str = "tape",
    target_ease_mm: dict[str, float] | None = None,
    cover_gap_deg: float = 90.0,
) -> dict:
    """Cut the dressed garment on the exact ISO 8559-1 body planes and return Body / Cloth / Ease / Target Delta."""
    t0 = perf_counter()
    static_rev = scene.get(precise_tryon.STATIC_RESULT)
    motion_rev = scene.get(precise_tryon.RESULT)
    rev = static_rev if target == "static" else (motion_rev if target == "motion" else (static_rev or motion_rev))
    if rev is None:
        raise ValueError("尚未生成试穿审样场景，请先完成静立试穿后再核算成衣松量。")

    cloth_ob = next((o for o in rev.objects if o.type == "MESH" and o.name.startswith("精算布面")), None)
    body_ob = next((o for o in rev.objects if o.type == "MESH" and (o.name.startswith("静立人台") or o.name.startswith("动作人台"))), None)
    if cloth_ob is None:
        raise ValueError("审样场景中找不到「精算布面」。")

    # Read final raw cloth surface (un-solidified net cloth)
    sk = cloth_ob.data.shape_keys
    if sk is not None and len(sk.key_blocks) > 0:
        co = np.empty(len(sk.key_blocks[-1].data) * 3, dtype=np.float32)
        sk.key_blocks[-1].data.foreach_get("co", co)
    else:
        co = np.empty(len(cloth_ob.data.vertices) * 3, dtype=np.float32)
        cloth_ob.data.vertices.foreach_get("co", co)
    mw = np.asarray(cloth_ob.matrix_world, dtype=np.float64)
    cloth_mm = (co.reshape(-1, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]) * 1000.0
    cloth_ob.data.calc_loop_triangles()
    cloth_tris = np.array([list(lt.vertices) for lt in cloth_ob.data.loop_triangles], dtype=np.int32)

    if body_ob is not None and len(body_ob.data.vertices) > 0:
        sk_b = body_ob.data.shape_keys
        if sk_b is not None and len(sk_b.key_blocks) > 0:
            bco = np.empty(len(sk_b.key_blocks[-1].data) * 3, dtype=np.float32)
            sk_b.key_blocks[-1].data.foreach_get("co", bco)
        else:
            bco = np.empty(len(body_ob.data.vertices) * 3, dtype=np.float32)
            body_ob.data.vertices.foreach_get("co", bco)
        mw_b = np.asarray(body_ob.matrix_world, dtype=np.float64)
        body_mm = (bco.reshape(-1, 3).astype(np.float64) @ mw_b[:3, :3].T + mw_b[:3, 3]) * 1000.0
        body_ob.data.calc_loop_triangles()
        body_tris = np.array([list(lt.vertices) for lt in body_ob.data.loop_triangles], dtype=np.int32)
        bone_hints = universal_arrange.extract_armature_landmarks(getattr(getattr(scene, "gpw_place", None), "reference", None))
    else:
        body_mm, body_tris, _, bone_hints = _evaluate_avatar_mm(scene)

    body_iso = measure_body_iso_data(body_mm, body_tris, mode=mode, bone_hints=bone_hints)
    use_tape = str(mode).lower() != "surface"
    targets = target_ease_mm or {}

    rows = []
    by_key = {}
    for key, pmeta in body_iso["planes"].items():
        orig = np.asarray(pmeta["origin_mm"], dtype=np.float64)
        nrm = np.asarray(pmeta["normal"], dtype=np.float64)
        body_r = float(pmeta["body_radius_mm"])
        body_val = float(pmeta["body_tape_mm"] if use_tape else pmeta["body_surface_mm"])

        # Cut cloth on the exact same plane and select ONLY the cloth loop(s) surrounding this body section
        # (cleanly ignores hanging sleeves when measuring chest/waist/hip, and ignores torso when measuring upper arm!)
        all_2d, comps = _slice_plane_points(cloth_mm, cloth_tris, orig, nrm)
        if len(all_2d) < 6:
            continue
        is_torso = key in ("chest", "waist", "hip", "neck")
        # For seams that aren't welded across front/back panels, multiple open arcs may belong to the SAME ring:
        # collect every component whose median point lies around the body section (rejecting far separate limb loops!)
        chosen_parts = []
        # 1. Prefer a single connected loop enclosing the section center (0, 0) within realistic ease radius
        enclosing = []
        for comp in comps:
            h_c = section_geometry.convex_hull_2d(comp)
            if len(h_c) < 3:
                continue
            r_max_c = float(np.max(np.linalg.norm(h_c, axis=1)))
            if _point_in_poly(np.zeros(2), h_c) and r_max_c <= body_r + (95.0 if is_torso else 55.0):
                enclosing.append((section_geometry.tape_perimeter_mm(h_c), comp))
        if enclosing:
            enclosing.sort(key=lambda item: item[0])
            local_pts = enclosing[0][1]
        else:
            # 2. Multi-panel unwelded seam arcs (front arc + back arc): keep every component whose points
            # sit inside the body's local radial band AND exclude any closed separate loop that does NOT contain origin!
            max_band = body_r + (65.0 if is_torso else 38.0)
            for comp in comps:
                h_c = section_geometry.convex_hull_2d(comp)
                if len(h_c) >= 3 and not _point_in_poly(np.zeros(2), h_c):
                    # If this component is a compact closed loop strictly off to one side (e.g. a sleeve!), reject it!
                    c_mean = comp.mean(axis=0)
                    if float(np.linalg.norm(c_mean)) > body_r * 0.92:
                        # Check if it spans a narrow angle from origin (definitely an adjacent limb!)
                        angs_c = np.unwrap(np.arctan2(comp[:, 1], comp[:, 0]))
                        if float(np.ptp(angs_c)) < math.radians(72.0):
                            continue
                in_band = comp[np.linalg.norm(comp, axis=1) <= max_band]
                if len(in_band) >= 3:
                    chosen_parts.append(in_band)
            if not chosen_parts:
                continue
            local_pts = np.vstack(chosen_parts)
        if len(local_pts) < 6:
            continue
        # Angular coverage check: garment truly encloses this girth only if max angular gap <= cover_gap_deg
        angs = np.sort(np.arctan2(local_pts[:, 1], local_pts[:, 0]))
        gaps = np.diff(np.concatenate([angs, [angs[0] + 2.0 * math.pi]]))
        max_gap_deg = float(np.degrees(np.max(gaps)))
        if max_gap_deg > float(cover_gap_deg):
            continue
        cloth_tape = section_geometry.tape_perimeter_mm(local_pts)
        cloth_surf = _ordered_loop_perimeter(local_pts)
        cloth_val = cloth_tape if use_tape else max(cloth_surf, cloth_tape)
        ease_mm = cloth_val - body_val
        t_delta = (ease_mm - float(targets[key])) if key in targets else None
        row = dict(
            key=key,
            label=ISO_LABELS.get(key, key),
            body_mm=round(body_val, 2),
            cloth_mm=round(cloth_val, 2),
            ease_mm=round(ease_mm, 2),
            target_ease_mm=round(float(targets[key]), 2) if key in targets else None,
            target_delta_mm=round(float(t_delta), 2) if t_delta is not None else None,
            coverage_gap_deg=round(max_gap_deg, 1),
        )
        rows.append(row)
        by_key[key] = row

    elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)
    report = dict(
        standard="ISO 8559-1",
        mode="tape" if use_tape else "surface",
        review_scene=rev.name,
        elapsed_ms=elapsed_ms,
        body_measurements=body_iso["measurements"],
        ease_rows=rows,
        ease_by_key=by_key,
        summary=(
            f"成衣松量核算完成（{len(rows)} 项）："
            + " · ".join(f"{r['label']} {r['ease_mm']:+.1f} mm" for r in rows[:4])
            if rows else "当前成衣未覆盖标准量体围度截面。"
        ),
    )
    scene[GARMENT_EASE_KEY] = json.dumps(report, ensure_ascii=False)
    scene[BODY_ISO_KEY] = json.dumps(body_iso, ensure_ascii=False)
    return report


def latest_ease_report(scene) -> dict | None:
    raw = scene.get(GARMENT_EASE_KEY)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def avatar_silhouette_2d(scene) -> list[tuple[float, float]]:
    """Compute a clean front-projection (X, Z) mm contour of the avatar torso/limbs for 2D canvas overlay."""
    ref = getattr(getattr(scene, "gpw_place", None), "reference", None)
    if ref is None or ref.type != "MESH":
        return []
    key = (scene.session_uid, ref.session_uid, len(ref.data.vertices))
    if key in _SILHOUETTE_CACHE:
        return _SILHOUETTE_CACHE[key]
    try:
        body_mm, _, _, _ = _evaluate_avatar_mm(scene, ref)
    except Exception:
        return []
    # Slice horizontally in 48 bands and take left/right outer silhouette envelope in (X, Z)
    z_min, z_max = float(body_mm[:, 2].min()), float(body_mm[:, 2].max())
    if z_max - z_min < 100.0:
        return []
    zs = np.linspace(z_min + 20.0, z_max - 20.0, 48)
    half_band = (z_max - z_min) / 96.0
    left_pts, right_pts = [], []
    # Focus torso + shoulders + hips silhouette (exclude hands far out if needed? Keep full body outline!)
    for z in zs:
        sub = body_mm[np.abs(body_mm[:, 2] - z) <= half_band]
        if len(sub) < 4:
            continue
        x_lo = float(np.percentile(sub[:, 0], 2))
        x_hi = float(np.percentile(sub[:, 0], 98))
        left_pts.append((x_lo, float(z)))
        right_pts.append((x_hi, float(z)))
    contour = left_pts + list(reversed(right_pts))
    if contour:
        contour.append(contour[0])
    # Anchor silhouette bottom-center near the active piece or origin so it aligns cleanly with 2D paper patterns
    _SILHOUETTE_CACHE[key] = contour
    return contour


def _draw_2d_silhouette():
    from . import workspace
    ctx = bpy.context
    scene = getattr(ctx, "scene", None)
    if scene is None or not getattr(scene, "gpw_show_2d_silhouette", False):
        return
    if workspace.role(ctx) != "2D":
        return
    contour = avatar_silhouette_2d(scene)
    if len(contour) < 4:
        return
    # Center silhouette vertically around the average pattern Y or origin (mm -> m, X-Z plane in 2D view)
    doc = api.view(scene)
    offset_x, offset_y = 0.0, 0.0
    pid = scene.gpw_ui.active_id
    if pid and pid in doc.get("pieces", {}):
        lay = doc["pieces"][pid].get("layout") or (0.0, 0.0)
        pts = doc["pieces"][pid].get("points") or ()
        if pts:
            mx = sum(p["x"] for p in pts) / len(pts) + lay[0]
            my = sum(p["y"] for p in pts) / len(pts) + lay[1]
            # Align chest/waist center (~68% of height) to piece midpoint
            zs = [c[1] for c in contour]
            z_mid = min(zs) + 0.68 * (max(zs) - min(zs))
            offset_x = mx
            offset_y = my - z_mid
    coords = [((x + offset_x) * 0.001, 0.0, (z + offset_y) * 0.001) for x, z in contour]
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    batch = batch_for_shader(shader, "LINE_STRIP", {"pos": coords})
    gpu.state.blend_set("ALPHA")
    gpu.state.line_width_set(1.5)
    shader.bind()
    shader.uniform_float("color", (0.55, 0.78, 0.96, 0.36))
    batch.draw(shader)
    gpu.state.blend_set("NONE")


def _resolve_source_scene(scene):
    from . import precise_tryon
    src = scene.get(precise_tryon.SOURCE)
    return src if isinstance(src, bpy.types.Scene) else scene


class GPW_OT_measure_body_iso(bpy.types.Operator):
    bl_idname = "gpw.measure_body_iso"
    bl_label = "ISO 8559-1 软尺自动量体"
    bl_description = "使用二维凸包软尺模式自动量取人台 16 项标准身高与围度（胸/腰/臀/领/上臂/腕/大腿/膝）"
    mode: bpy.props.EnumProperty(
        name="量测方式",
        items=(("tape", "软尺凸包", "按真实软尺跨过胸沟/背沟的凸包周长"), ("surface", "贴面周长", "紧贴网格凹凸的原始截面周长")),
        default="tape",
        options={"SKIP_SAVE"},
    )

    def execute(self, context):
        try:
            res = measure_body_iso(_resolve_source_scene(context.scene), mode=self.mode)
            m = res["measurements"]
            parts = [f"{m[k]['label']} {m[k]['value_mm']:.1f}" for k in ("chest", "waist", "hip") if k in m]
            self.report({"INFO"}, f"ISO 8559-1 量体完成（{len(m)} 项，mm）：" + " / ".join(parts))
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_measure_garment_ease(bpy.types.Operator):
    bl_idname = "gpw.measure_garment_ease"
    bl_label = "核算成衣松量（Body/Cloth/Ease）"
    bl_description = "沿同一套 ISO 8559-1 人台截面切出试穿成衣围度，自动计算净体、成衣与松量对照表"

    def execute(self, context):
        try:
            res = measure_garment_ease(_resolve_source_scene(context.scene), target="auto", mode="tape")
            self.report({"INFO"}, res["summary"])
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_toggle_2d_silhouette(bpy.types.Operator):
    bl_idname = "gpw.toggle_2d_silhouette"
    bl_label = "2D 人台剪影参照"
    bl_description = "在 2D 制版视口叠加或隐藏半透明人台轮廓剪影，辅助判断衣长与围度比例"

    def execute(self, context):
        sc = _resolve_source_scene(context.scene)
        sc.gpw_show_2d_silhouette = not bool(sc.gpw_show_2d_silhouette)
        for win in context.window_manager.windows:
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
        self.report({"INFO"}, "已开启 2D 人台剪影参照" if sc.gpw_show_2d_silhouette else "已关闭 2D 人台剪影参照")
        return {"FINISHED"}


def draw_measure_card(layout, context):
    from . import ui_chrome
    scene = _resolve_source_scene(context.scene)
    ease = latest_ease_report(scene)
    card = layout.box()
    ui_chrome.draw_card_header(
        card,
        "ISO 8559-1 量体与成衣松量",
        icon="DRIVER_DISTANCE",
        badge=f"{len(ease['ease_rows'])} 项松量" if ease else "未核算",
    )
    row = card.row(align=True)
    row.scale_y = 1.15
    row.operator("gpw.measure_body_iso", text="自动量体", icon="OUTLINER_OB_ARMATURE")
    row.operator("gpw.measure_garment_ease", text="核算松量", icon="MOD_CLOTH")
    card.operator(
        "gpw.toggle_2d_silhouette",
        text="隐藏 2D 人台剪影" if getattr(scene, "gpw_show_2d_silhouette", False) else "显示 2D 人台剪影",
        icon="OUTLINER_DATA_ARMATURE",
        depress=bool(getattr(scene, "gpw_show_2d_silhouette", False)),
    )
    if ease and ease.get("ease_rows"):
        col = card.column(align=True)
        for r in ease["ease_rows"][:6]:
            line = f"{r['label']}：体 {r['body_mm']:.0f} / 衣 {r['cloth_mm']:.0f} / 松 {r['ease_mm']:+.1f} mm"
            col.label(text=line)


_CLASSES = (
    GPW_OT_measure_body_iso,
    GPW_OT_measure_garment_ease,
    GPW_OT_toggle_2d_silhouette,
)


def register():
    global _SIL_HANDLE
    bpy.types.Scene.gpw_show_2d_silhouette = bpy.props.BoolProperty(
        name="显示 2D 人台剪影",
        default=False,
        description="在 2D 制版视口叠加半透明人台轮廓剪影",
    )
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    if not bpy.app.background and _SIL_HANDLE is None:
        _SIL_HANDLE = bpy.types.SpaceView3D.draw_handler_add(_draw_2d_silhouette, (), "WINDOW", "POST_VIEW")


def unregister():
    global _SIL_HANDLE
    if _SIL_HANDLE is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_SIL_HANDLE, "WINDOW")
        _SIL_HANDLE = None
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    if hasattr(bpy.types.Scene, "gpw_show_2d_silhouette"):
        delattr(bpy.types.Scene, "gpw_show_2d_silhouette")
    _SILHOUETTE_CACHE.clear()
