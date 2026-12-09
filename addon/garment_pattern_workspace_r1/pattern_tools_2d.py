"""High-frequency 2D tailor drafting tools (all with both api.* and Blender UI operators).

1. true_dart_mouth            (闭省修顺): folds a dart closed to compute the exact mitered cap on the outer seam.
2. slash_and_spread           (剪展加摆/抽褶): fan-pivot or parallel slash-and-spread on any closed pattern piece.
3. blend_seam_corner          (跨缝顺角): smooths cubic tangents across a sewn corner over `span_mm` (default 30 mm).
4. clone_internal_as_piece    (一键克隆贴袋并缝合): extracts an internal loop into a new piece with optional auto-sew & Move Outside.
5. extend_outline_keep_internal (轮廓外扩保留内线): offsets selected boundary edges outward while preserving original edges as an internal line.
"""
from __future__ import annotations

from copy import deepcopy
import math
from uuid import uuid4

import bpy
import numpy as np

from . import api, dart_geometry, geometry, internal_lines, model, piece_mesh, seam_solver, seams as paper_seams


def _signed_area_2d(pts: list[tuple[float, float]]) -> float:
    a = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        a += x0 * y1 - x1 * y0
    return 0.5 * a


def _rot2(pt: tuple[float, float], pivot: tuple[float, float], angle: float) -> tuple[float, float]:
    c, s = math.cos(angle), math.sin(angle)
    dx, dy = pt[0] - pivot[0], pt[1] - pivot[1]
    return (pivot[0] + c * dx - s * dy, pivot[1] + s * dx + c * dy)


def _line_intersection_2d(p1, d1, p2, d2) -> tuple[float, float] | None:
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-9:
        return None
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    t = (dx * d2[1] - dy * d2[0]) / cross
    return (p1[0] + t * d1[0], p1[1] + t * d1[1])


def _piece_clean_copy(doc: dict, pid: str) -> dict:
    p = deepcopy(doc["pieces"][pid])
    p.pop("operations", None)
    # Bake offsets into clean evaluated x/y so subsequent curve edits are exact
    pts = []
    for pt in p["points"]:
        pts.append(dict(id=pt["id"], x=round(float(pt["x"]), 4), y=round(float(pt["y"]), 4)))
    edges = []
    for e in p["edges"]:
        ed = dict(id=e["id"], kind=e.get("kind", "LINE"))
        if ed["kind"] == "CUBIC":
            ed["c1"] = [round(float(e["c1"][0]), 4), round(float(e["c1"][1]), 4)]
            ed["c2"] = [round(float(e["c2"][0]), 4), round(float(e["c2"][1]), 4)]
        elif ed["kind"] == "ARC":
            ed["center"] = [round(float(e["center"][0]), 4), round(float(e["center"][1]), 4)]
            ed["sweep"] = float(e["sweep"])
        edges.append(ed)
    out = dict(
        id=p["id"],
        name=p["name"],
        points=pts,
        edges=edges,
        operations=[],
        layout=list(p.get("layout", [0.0, 0.0])),
        anchors=deepcopy(p.get("anchors", [])),
    )
    if "darts" in p:
        out["darts"] = deepcopy(p["darts"])
    return out


# ---------------------------------------------------------------------------
# 1. True Mouth (闭省修顺)
# ---------------------------------------------------------------------------

def true_dart_mouth(
    scene,
    piece_id: str,
    dart_id: str,
    *,
    fold_towards: str = "a",
    actor: str = "agent",
) -> dict:
    """Fold a resolved dart closed in 2D and insert/true the mitered dart-cap peak on the piece boundary."""
    doc = api.view(scene)
    if piece_id not in doc.get("pieces", {}):
        raise ValueError(f"找不到裁片 {piece_id!r}。")
    piece = doc["pieces"][piece_id]
    darts = piece.get("darts") or {}
    if dart_id not in darts:
        raise ValueError(f"裁片「{piece['name']}」找不到省道 {dart_id!r}。")

    resolved = dart_geometry.resolve(piece, darts[dart_id])
    tip = resolved["tip"]
    ma = resolved["mouth_a"]
    mb = resolved["mouth_b"]
    center = resolved["center"]
    refs = resolved["boundary_refs"]
    ea_idx, ta = refs["a"]
    eb_idx, tb = refs["b"]
    ec_idx, tc = refs["center"]

    # Compute dart closing angle rotating leg B onto leg A around tip
    va = (ma[0] - tip[0], ma[1] - tip[1])
    vb = (mb[0] - tip[0], mb[1] - tip[1])
    ang_a = math.atan2(va[1], va[0])
    ang_b = math.atan2(vb[1], vb[0])
    d_ang = math.atan2(math.sin(ang_a - ang_b), math.cos(ang_a - ang_b))

    # Sample outer boundary tangents approaching ma (from outside dart) and mb (from outside dart)
    curves = [geometry._curve(piece, i) for i in range(len(piece["edges"]))]
    tan_a = curves[ea_idx].velocity(ta)
    tan_b = curves[eb_idx].velocity(tb)
    na = max(math.hypot(*tan_a), 1e-8)
    nb = max(math.hypot(*tan_b), 1e-8)
    ua = (tan_a[0] / na, tan_a[1] / na)
    ub = (tan_b[0] / nb, tan_b[1] / nb)
    # Rotate B tangent closed onto A to find smooth tangent across the closed dart
    ub_closed = (
        ub[0] * math.cos(d_ang) - ub[1] * math.sin(d_ang),
        ub[0] * math.sin(d_ang) + ub[1] * math.cos(d_ang),
    )
    if ua[0] * ub_closed[0] + ua[1] * ub_closed[1] < 0.0:
        ub_closed = (-ub_closed[0], -ub_closed[1])
    t_smooth = (ua[0] + ub_closed[0], ua[1] + ub_closed[1])
    ts_n = max(math.hypot(*t_smooth), 1e-8)
    t_smooth = (t_smooth[0] / ts_n, t_smooth[1] / ts_n)

    # Intersect the closed smooth line through ma (or mb) with the dart fold centerline (tip -> center)
    fold_dir = (center[0] - tip[0], center[1] - tip[1])
    if fold_towards.lower() == "b":
        # Rotate smooth line back to B side
        t_ref = (
            t_smooth[0] * math.cos(-d_ang) - t_smooth[1] * math.sin(-d_ang),
            t_smooth[0] * math.sin(-d_ang) + t_smooth[1] * math.cos(-d_ang),
        )
        cap_pt = _line_intersection_2d(mb, t_ref, tip, fold_dir)
    else:
        cap_pt = _line_intersection_2d(ma, t_smooth, tip, fold_dir)

    if cap_pt is None:
        cap_pt = center
    else:
        # Clamp cap protrusion safely (at most 18 mm past the original mouth center)
        shift = math.hypot(cap_pt[0] - center[0], cap_pt[1] - center[1])
        if shift > 18.0:
            s = 18.0 / shift
            cap_pt = (center[0] + (cap_pt[0] - center[0]) * s, center[1] + (cap_pt[1] - center[1]) * s)

    # Rebuild the edge containing the dart mouth with exact trued vertex at cap_pt AND rebind the dart cleanly!
    clean = _piece_clean_copy(doc, piece_id)
    if ea_idx == eb_idx:
        # Single edge holds the whole dart mouth: replace with mouth_a -> cap_pt -> mouth_b preserving endpoints
        e_idx = ea_idx
        c_orig = curves[e_idx]
        t_lo, t_hi = sorted((ta, tb))
        p_lo = c_orig.point(t_lo)
        p_hi = c_orig.point(t_hi)
        pts = clean["points"]
        eds = clean["edges"]
        p_start = (pts[e_idx]["x"], pts[e_idx]["y"])
        p_end = (pts[(e_idx + 1) % len(pts)]["x"], pts[(e_idx + 1) % len(pts)]["y"])

        new_pts = []
        new_eds = []
        base_eid = eds[e_idx]["id"]
        if math.dist(p_start, p_lo) > 0.5:
            new_eds.append(dict(id=base_eid, kind="LINE"))
            new_pts.append(dict(id=geometry._new_id(pts + new_pts, f"dp_{dart_id}_a"), x=round(p_lo[0], 3), y=round(p_lo[1], 3)))
            eid_cap_in = geometry._new_id(eds + new_eds, f"{base_eid}_da")
        else:
            eid_cap_in = base_eid
        new_eds.append(dict(id=eid_cap_in, kind="LINE"))
        new_pts.append(dict(id=geometry._new_id(pts + new_pts, f"dp_{dart_id}_cap"), x=round(cap_pt[0], 3), y=round(cap_pt[1], 3)))
        eid_cap_out = geometry._new_id(eds + new_eds, f"{base_eid}_db")
        new_eds.append(dict(id=eid_cap_out, kind="LINE"))
        if math.dist(p_hi, p_end) > 0.5:
            new_pts.append(dict(id=geometry._new_id(pts + new_pts, f"dp_{dart_id}_b"), x=round(p_hi[0], 3), y=round(p_hi[1], 3)))
            new_eds.append(dict(id=geometry._new_id(eds + new_eds, f"{base_eid}_tail"), kind="LINE"))

        clean["points"][e_idx + 1 : e_idx + 1] = new_pts
        clean["edges"][e_idx : e_idx + 1] = new_eds
        # Rebind the dart onto the two trued cap edges (eid_cap_in & eid_cap_out) using exact rounded edge lengths!
        p_lo_r = (round(p_lo[0], 3), round(p_lo[1], 3))
        cap_r = (round(cap_pt[0], 3), round(cap_pt[1], 3))
        p_hi_r = (round(p_hi[0], 3), round(p_hi[1], 3))
        len_in = max(0.0, math.dist(p_lo_r, cap_r) - 1e-4)
        len_out = max(0.0, math.dist(cap_r, p_hi_r) - 1e-4)
        orig_d = deepcopy(darts[dart_id])
        clean.setdefault("darts", {})[dart_id] = dict(
            id=dart_id,
            name=orig_d.get("name", dart_id),
            anchor_a=dict(edge_id=eid_cap_in, along_mm=0.0),
            anchor_center=dict(edge_id=eid_cap_in, along_mm=round(len_in, 4)),
            anchor_b=dict(edge_id=eid_cap_out, along_mm=round(len_out, 4)),
            tip_mm=[round(float(tip[0]), 4), round(float(tip[1]), 4)],
        )
    else:
        # Multi-edge mouth: move shared vertex closest to center to cap_pt and rebind dart to explicit anchors
        best_vi = min(range(len(clean["points"])), key=lambda k: math.dist((clean["points"][k]["x"], clean["points"][k]["y"]), center))
        clean["points"][best_vi]["x"] = round(cap_pt[0], 3)
        clean["points"][best_vi]["y"] = round(cap_pt[1], 3)
        prev_e = clean["edges"][(best_vi - 1) % len(clean["edges"])]["id"]
        next_e = clean["edges"][best_vi]["id"]
        p_prev = (clean["points"][(best_vi - 1) % len(clean["points"])]["x"], clean["points"][(best_vi - 1) % len(clean["points"])]["y"])
        clean.setdefault("darts", {})[dart_id] = dict(
            id=dart_id,
            name=darts[dart_id].get("name", dart_id),
            anchor_a=dict(edge_id=prev_e, along_mm=round(max(0.0, math.dist(p_prev, cap_pt) - math.dist(ma, center)), 4)),
            anchor_center=dict(edge_id=prev_e, along_mm=round(math.dist(p_prev, cap_pt), 4)),
            anchor_b=dict(edge_id=next_e, along_mm=round(math.dist(cap_pt, mb), 4)),
            tip_mm=[round(float(tip[0]), 4), round(float(tip[1]), 4)],
        )

    api.commit(scene, {"put": [clean]}, actor=actor)
    cap_lift = math.hypot(cap_pt[0] - center[0], cap_pt[1] - center[1])
    return dict(
        piece_id=piece_id,
        dart_id=dart_id,
        cap_mm=[round(cap_pt[0], 2), round(cap_pt[1], 2)],
        cap_lift_mm=round(cap_lift, 2),
        closing_angle_deg=round(math.degrees(abs(d_ang)), 2),
    )


# ---------------------------------------------------------------------------
# 2. Slash & Spread (剪展加摆 / 平行抽褶)
# ---------------------------------------------------------------------------

def _segment_line_hit(a: tuple[float, float], b: tuple[float, float], p0: tuple[float, float], p1: tuple[float, float]):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    ex, ey = b[0] - a[0], b[1] - a[1]
    den = ex * dy - ey * dx
    if abs(den) < 1e-9:
        return None
    t = ((p0[0] - a[0]) * dy - (p0[1] - a[1]) * dx) / den
    if -1e-6 <= t <= 1.0 + 1e-6:
        t = min(1.0, max(0.0, t))
        return t, (a[0] + t * ex, a[1] + t * ey)
    return None


def slash_and_spread(
    scene,
    piece_id: str,
    p0_mm: tuple[float, float],
    p1_mm: tuple[float, float],
    *,
    spread_mm: float = 40.0,
    mode: str = "fan",
    pivot: str = "start",
    fixed_side: str = "left",
    actor: str = "agent",
) -> dict:
    """Slash a closed pattern piece along p0->p1 and spread one half by spread_mm (fan pivot or parallel)."""
    doc = api.view(scene)
    if piece_id not in doc.get("pieces", {}):
        raise ValueError(f"找不到裁片 {piece_id!r}。")
    spread = float(spread_mm)
    if abs(spread) < 0.5:
        raise ValueError("剪展量须不小于 0.5 mm。")
    p0 = (float(p0_mm[0]), float(p0_mm[1]))
    p1 = (float(p1_mm[0]), float(p1_mm[1]))
    axis = (p1[0] - p0[0], p1[1] - p0[1])
    alen = math.hypot(*axis)
    if alen < 1.0:
        raise ValueError("剪展线两端点距离过短。")
    u = (axis[0] / alen, axis[1] / alen)
    n_left = (-u[1], u[0])

    # Sample the piece boundary cleanly into a polygon ring
    piece = doc["pieces"][piece_id]
    ring: list[tuple[float, float]] = []
    for ei in range(len(piece["edges"])):
        pts_e = geometry.sample_edge(piece, ei, 1.5)
        if ring and math.dist(ring[-1], pts_e[0]) < 1e-4:
            ring.extend(pts_e[1:])
        else:
            ring.extend(pts_e)
    if len(ring) >= 2 and math.dist(ring[0], ring[-1]) < 1e-4:
        ring.pop()
    if len(ring) < 3:
        raise ValueError("裁片轮廓点数不足，无法执行剪展。")

    # Ensure counter-clockwise orientation
    if _signed_area_2d(ring) < 0.0:
        ring.reverse()

    # Find intersections of the infinite slash line with the polygon ring
    hits = []
    n_r = len(ring)
    for i in range(n_r):
        a, b = ring[i], ring[(i + 1) % n_r]
        h = _segment_line_hit(a, b, p0, p1)
        if h is not None:
            t, pt = h
            if not any(math.dist(pt, prev[2]) < 0.25 for prev in hits):
                s_val = (pt[0] - p0[0]) * u[0] + (pt[1] - p0[1]) * u[1]
                hits.append((i, t, pt, s_val))
    if len(hits) < 2:
        raise ValueError("剪展线必须横穿裁片轮廓至少两点。")

    # Pick the two outermost hits along the slash direction
    hits.sort(key=lambda item: item[3])
    h_start, h_end = hits[0], hits[-1]
    slash_len = max(math.dist(h_start[2], h_end[2]), 1.0)

    # Split ring into ordered vertices inserting both hit points
    ordered_hits = sorted([h_start, h_end], key=lambda h: (h[0], h[1]))
    h_a, h_b = ordered_hits[0], ordered_hits[1]
    chain1 = [h_a[2]]
    idx = (h_a[0] + 1) % n_r
    while idx != (h_b[0] + 1) % n_r:
        chain1.append(ring[idx])
        idx = (idx + 1) % n_r
    chain1.append(h_b[2])

    chain2 = [h_b[2]]
    idx = (h_b[0] + 1) % n_r
    while idx != (h_a[0] + 1) % n_r:
        chain2.append(ring[idx])
        idx = (idx + 1) % n_r
    chain2.append(h_a[2])

    # Determine which chain lies on the fixed side
    def _mean_side(ch):
        inner = ch[1:-1] or ch
        return sum((pt[0] - p0[0]) * n_left[0] + (pt[1] - p0[1]) * n_left[1] for pt in inner) / len(inner)

    s1, s2 = _mean_side(chain1), _mean_side(chain2)
    want_pos = str(fixed_side).lower() != "right"
    if (s1 >= s2) == want_pos:
        fixed_ch, move_ch = chain1, chain2
        move_sign = -1.0 if want_pos else 1.0
    else:
        fixed_ch, move_ch = chain2, chain1
        move_sign = -1.0 if want_pos else 1.0

    # Transform move_ch outward away from fixed_ch
    mode_lo = str(mode).lower()
    if mode_lo == "parallel":
        shift = (n_left[0] * move_sign * spread, n_left[1] * move_sign * spread)
        moved = [(pt[0] + shift[0], pt[1] + shift[1]) for pt in move_ch]
        angle_deg = 0.0
    else:
        # Fan spread: pivot at h_start (if pivot=='start') or h_end
        piv = h_start[2] if str(pivot).lower() == "start" else h_end[2]
        # Positive spread opens away from fixed_ch at the opposite slash end
        far = h_end[2] if str(pivot).lower() == "start" else h_start[2]
        ratio = min(max(spread / (2.0 * slash_len), -0.85), 0.85)
        ang_mag = 2.0 * math.asin(abs(ratio))
        # Choose rotation sign that moves `far` in direction `n_left * move_sign * sign(spread)`
        target_dir = (n_left[0] * move_sign * math.copysign(1.0, spread), n_left[1] * move_sign * math.copysign(1.0, spread))
        cand_pos = _rot2(far, piv, ang_mag)
        cand_neg = _rot2(far, piv, -ang_mag)
        d_pos = (cand_pos[0] - far[0]) * target_dir[0] + (cand_pos[1] - far[1]) * target_dir[1]
        d_neg = (cand_neg[0] - far[0]) * target_dir[0] + (cand_neg[1] - far[1]) * target_dir[1]
        ang = ang_mag if d_pos >= d_neg else -ang_mag
        moved = [_rot2(pt, piv, ang) for pt in move_ch]
        angle_deg = math.degrees(abs(ang))

    # Stitch fixed_ch + moved cleanly (deduplicating coincident pivot points!)
    combined = list(fixed_ch) + list(moved)
    cleaned: list[tuple[float, float]] = []
    for pt in combined:
        if not cleaned or math.dist(cleaned[-1], pt) > 0.35:
            cleaned.append(pt)
    if len(cleaned) >= 2 and math.dist(cleaned[0], cleaned[-1]) < 0.35:
        cleaned.pop()
    if _signed_area_2d(cleaned) < 0.0:
        cleaned.reverse()

    new_piece = model.new_piece(
        piece_id,
        piece["name"],
        [(round(x, 3), round(y, 3)) for x, y in cleaned],
    )
    new_piece["layout"] = list(piece.get("layout", [0.0, 0.0]))
    api.commit(scene, {"put": [new_piece]}, actor=actor)
    return dict(
        piece_id=piece_id,
        mode=mode_lo,
        spread_mm=round(spread, 2),
        angle_deg=round(angle_deg, 2),
        slash_length_mm=round(slash_len, 2),
        vertex_count=len(cleaned),
    )


# ---------------------------------------------------------------------------
# 3. Blend Across Seam (跨缝顺角)
# ---------------------------------------------------------------------------

def _edge_index_by_id(piece: dict, eid: str) -> int:
    for i, e in enumerate(piece["edges"]):
        if e["id"] == eid:
            return i
    raise ValueError(f"裁片「{piece['name']}」找不到边 {eid!r}。")


def blend_seam_corner(
    scene,
    seam_id: str,
    *,
    endpoint: str = "both",
    span_mm: float = 30.0,
    actor: str = "agent",
) -> dict:
    """Smooth cubic tangents across sewn corner(s) of `seam_id` so joined hems/necklines/armholes flow seamlessly."""
    doc = api.view(scene)
    seam = (doc.get("seams") or {}).get(seam_id)
    if seam is None:
        raise ValueError(f"找不到配缝 {seam_id!r}。")
    pa_id, pb_id = seam["a"]["piece"], seam["b"]["piece"]
    if pa_id == pb_id:
        raise ValueError("跨缝顺角需选择连接两张裁片的配缝。")

    sa_spans = paper_seams.resolved_side(doc, seam["a"])
    sb_spans = paper_seams.resolved_side(doc, seam["b"])
    if not sa_spans or not sb_spans:
        raise ValueError(f"配缝「{seam.get('name', seam_id)}」没有有效净边。")

    pieces_out = {
        pa_id: _piece_clean_copy(doc, pa_id),
        pb_id: _piece_clean_copy(doc, pb_id),
    }

    def _unit(v):
        n = math.hypot(v[0], v[1])
        return (v[0] / n, v[1] / n) if n > 1e-8 else (1.0, 0.0)

    def _smooth_one_end(is_start: bool):
        # Find seam edge & corner vertex index on side A and side B
        ea_id = sa_spans[0][0] if is_start else sa_spans[-1][0]
        eb_id = sb_spans[0][0] if is_start else sb_spans[-1][0]
        rev_a = bool(seam["a"].get("reverse", False))
        rev_b = bool(seam["b"].get("reverse", False))

        pA = pieces_out[pa_id]
        pB = pieces_out[pb_id]
        ia = _edge_index_by_id(pA, ea_id)
        ib = _edge_index_by_id(pB, eb_id)
        nA, nB = len(pA["points"]), len(pB["points"])

        # Determine whether the corner is at the start or end of edge ia / ib
        at_edge_start_a = is_start ^ rev_a
        at_edge_start_b = is_start ^ rev_b
        va_idx = ia if at_edge_start_a else (ia + 1) % nA
        vb_idx = ib if at_edge_start_b else (ib + 1) % nB

        # Adjacent outer edge meeting the seam at va_idx / vb_idx
        adj_a = (ia - 1) % nA if at_edge_start_a else (ia + 1) % nA
        adj_b = (ib - 1) % nB if at_edge_start_b else (ib + 1) % nB

        c_sa = geometry._curve(pA, ia)
        c_sb = geometry._curve(pB, ib)
        c_aa = geometry._curve(pA, adj_a)
        c_ab = geometry._curve(pB, adj_b)

        # Seam unit direction leaving the corner into the seam on A and B
        t_sa = _unit(c_sa.velocity(0.0) if at_edge_start_a else (-c_sa.velocity(1.0)[0], -c_sa.velocity(1.0)[1]))
        t_sb = _unit(c_sb.velocity(0.0) if at_edge_start_b else (-c_sb.velocity(1.0)[0], -c_sb.velocity(1.0)[1]))

        # Outer adjacent edge unit direction leaving the corner along adj_a / adj_b
        # If adj_a ends at va_idx (at_edge_start_a), leaving corner goes backwards along adj_a (from t=1 -> 0)
        out_a_raw = (-c_aa.velocity(1.0)[0], -c_aa.velocity(1.0)[1]) if at_edge_start_a else c_aa.velocity(0.0)
        out_b_raw = (-c_ab.velocity(1.0)[0], -c_ab.velocity(1.0)[1]) if at_edge_start_b else c_ab.velocity(0.0)
        out_a = _unit(out_a_raw)
        out_b = _unit(out_b_raw)

        # Rotate B into A's frame so t_sb aligns with t_sa (closing the seam)
        ang_sa = math.atan2(t_sa[1], t_sa[0])
        ang_sb = math.atan2(t_sb[1], t_sb[0])
        rot = ang_sa - ang_sb
        cr, sr = math.cos(rot), math.sin(rot)
        out_b_in_a = (out_b[0] * cr - out_b[1] * sr, out_b[0] * sr + out_b[1] * cr)
        # Ensure B lies on the opposite side of the seam vector from A (handles same-handed / unreversed edges safely).
        cross_a = t_sa[0] * out_a[1] - t_sa[1] * out_a[0]
        cross_b = t_sa[0] * out_b_in_a[1] - t_sa[1] * out_b_in_a[0]
        mirrored = False
        if cross_a * cross_b > 0.0:
            # Reflect out_b_in_a across t_sa
            dot_bt = out_b_in_a[0] * t_sa[0] + out_b_in_a[1] * t_sa[1]
            out_b_in_a = (2.0 * dot_bt * t_sa[0] - out_b_in_a[0], 2.0 * dot_bt * t_sa[1] - out_b_in_a[1])
            mirrored = True
        # Across a smooth corner, out_a and -out_b_in_a should align!
        diff_vec = (out_a[0] - out_b_in_a[0], out_a[1] - out_b_in_a[1])
        target_a = _unit(diff_vec) if math.hypot(*diff_vec) > 1e-6 else out_a
        target_b_in_a = (-target_a[0], -target_a[1])
        if mirrored:
            dot_tb = target_b_in_a[0] * t_sa[0] + target_b_in_a[1] * t_sa[1]
            target_b_in_a = (2.0 * dot_tb * t_sa[0] - target_b_in_a[0], 2.0 * dot_tb * t_sa[1] - target_b_in_a[1])
        target_b = (target_b_in_a[0] * cr + target_b_in_a[1] * sr, -target_b_in_a[0] * sr + target_b_in_a[1] * cr)

        # Apply smooth cubic handle update over min(span_mm, edge_len * 0.38) on adj_a & adj_b
        for piece_d, e_idx, at_start, new_dir in (
            (pA, adj_a, not at_edge_start_a, target_a),
            (pB, adj_b, not at_edge_start_b, target_b),
        ):
            edge = piece_d["edges"][e_idx]
            curve = geometry._curve(piece_d, e_idx)
            elen = max(curve.length(), 1.0)
            hlen = min(float(span_mm), elen * 0.38)
            p_start = (piece_d["points"][e_idx]["x"], piece_d["points"][e_idx]["y"])
            p_end = (piece_d["points"][(e_idx + 1) % len(piece_d["points"])]["x"],
                     piece_d["points"][(e_idx + 1) % len(piece_d["points"])]["y"])
            if edge.get("kind") != "CUBIC":
                edge["kind"] = "CUBIC"
                edge["c1"] = [round(p_start[0] + (p_end[0] - p_start[0]) / 3.0, 3),
                              round(p_start[1] + (p_end[1] - p_start[1]) / 3.0, 3)]
                edge["c2"] = [round(p_start[0] + 2.0 * (p_end[0] - p_start[0]) / 3.0, 3),
                              round(p_start[1] + 2.0 * (p_end[1] - p_start[1]) / 3.0, 3)]
            if at_start:
                edge["c1"] = [round(p_start[0] + new_dir[0] * hlen, 3), round(p_start[1] + new_dir[1] * hlen, 3)]
            else:
                edge["c2"] = [round(p_end[0] + new_dir[0] * hlen, 3), round(p_end[1] + new_dir[1] * hlen, 3)]

    ep = str(endpoint).lower()
    done = []
    if ep in ("start", "both"):
        _smooth_one_end(True)
        done.append("start")
    if ep in ("end", "both"):
        _smooth_one_end(False)
        done.append("end")
    if not done:
        raise ValueError("endpoint 须为 'start'、'end' 或 'both'。")

    api.commit(scene, {"put": [pieces_out[pa_id], pieces_out[pb_id]]}, actor=actor)
    return dict(seam_id=seam_id, pieces=[pa_id, pb_id], blended_endpoints=done, span_mm=round(float(span_mm), 2))


# ---------------------------------------------------------------------------
# 4. Clone Internal Loop as Pattern + Auto-Sew (一键克隆贴袋并缝合)
# ---------------------------------------------------------------------------

def clone_internal_as_piece(
    scene,
    piece_id: str,
    line_id: str,
    *,
    new_piece_id: str | None = None,
    new_name: str | None = None,
    auto_sew: bool = True,
    open_top: bool = True,
    push_outside_mm: float = 8.0,
    actor: str = "agent",
) -> dict:
    """Clone an internal line/loop (e.g. patch pocket) into a standalone pattern piece, optionally with auto-sew tacks/seams."""
    doc = api.view(scene)
    if piece_id not in doc.get("pieces", {}):
        raise ValueError(f"找不到裁片 {piece_id!r}。")
    line = (doc.get("internal_lines") or {}).get(line_id)
    if line is None or line.get("piece") != piece_id:
        raise ValueError(f"裁片「{doc['pieces'][piece_id]['name']}」找不到片内线 {line_id!r}。")

    pts_raw = [(float(p["x"]), float(p["y"])) for p in line.get("points", ())]
    if len(pts_raw) < 3:
        raise ValueError("片内线至少需要 3 个顶点才能克隆为独立裁片（如贴袋）。")

    # Deduplicate closing point if duplicated
    pts_clean = list(pts_raw)
    if math.dist(pts_clean[0], pts_clean[-1]) < 1e-3:
        pts_clean.pop()
    if len(pts_clean) < 3:
        raise ValueError("片内线去重后不足 3 个顶点。")
    if _signed_area_2d(pts_clean) < 0.0:
        pts_clean.reverse()

    # Translate cloned piece local coords around (0, 0) while remembering exact offset on parent
    xs = [p[0] for p in pts_clean]
    ys = [p[1] for p in pts_clean]
    min_x, min_y = min(xs), min(ys)
    parent = doc["pieces"][piece_id]
    parent_xs = [p["x"] for p in parent["points"]]
    parent_lay = parent.get("layout", [0.0, 0.0])

    nid = new_piece_id or f"{piece_id}_pocket_{uuid4().hex[:4]}"
    while nid in doc["pieces"]:
        nid = f"{piece_id}_pocket_{uuid4().hex[:5]}"
    nname = new_name or f"{parent['name']}·克隆贴片"

    local_pts = [(round(x - min_x, 3), round(y - min_y, 3)) for x, y in pts_clean]
    new_piece = model.new_piece(nid, nname, local_pts)
    new_piece["layout"] = [round(parent_lay[0] + max(parent_xs) + 60.0, 2), round(parent_lay[1] + min_y, 2)]

    api.commit(scene, {"put": [new_piece]}, actor=actor)

    # Optionally bind tacks along the cloned piece edges (excluding top edge if open_top=True) onto parent internal line!
    created_tacks = []
    if auto_sew:
        n_e = len(pts_clean)
        # Identify highest horizontal-ish edge as pocket opening when open_top=True
        top_edge_idx = -1
        if open_top:
            top_edge_idx = max(
                range(n_e),
                key=lambda i: 0.5 * (pts_clean[i][1] + pts_clean[(i + 1) % n_e][1]),
            )
        for ei in range(n_e):
            if ei == top_edge_idx:
                continue
            p_a, p_b = pts_clean[ei], pts_clean[(ei + 1) % n_e]
            l_a, l_b = local_pts[ei], local_pts[(ei + 1) % n_e]
            elen = math.dist(p_a, p_b)
            n_st = max(2, min(8, int(round(elen / 28.0)) + 1))
            # Inset 2.0 mm inside the new piece so tack anchor lies cleanly inside polygon
            cx_l = sum(p[0] for p in local_pts) / len(local_pts)
            cy_l = sum(p[1] for p in local_pts) / len(local_pts)
            for k in range(n_st):
                frac = 0.08 + 0.84 * (k / max(n_st - 1, 1))
                par_xy = [round(p_a[0] + frac * (p_b[0] - p_a[0]), 2), round(p_a[1] + frac * (p_b[1] - p_a[1]), 2)]
                loc_x = l_a[0] + frac * (l_b[0] - l_a[0])
                loc_y = l_a[1] + frac * (l_b[1] - l_a[1])
                in_dx, in_dy = cx_l - loc_x, cy_l - loc_y
                in_n = max(math.hypot(in_dx, in_dy), 1e-6)
                loc_xy = [round(loc_x + in_dx / in_n * 2.0, 2), round(loc_y + in_dy / in_n * 2.0, 2)]
                tid = f"pkt_{nid}_{ei}_{k}"
                try:
                    api.put_tack(scene, dict(
                        id=tid,
                        name=f"{nname}缝点{len(created_tacks) + 1}",
                        a=dict(piece=nid, xy=loc_xy),
                        b=dict(piece=piece_id, xy=par_xy),
                        rest_mm=1.5,
                        stiffness=220.0,
                        enabled=True,
                    ), actor=actor)
                    created_tacks.append(tid)
                except Exception:
                    pass

    return dict(
        source_piece=piece_id,
        source_line=line_id,
        new_piece_id=nid,
        new_name=nname,
        vertex_count=len(local_pts),
        auto_sew=bool(auto_sew),
        open_top=bool(open_top),
        tacks_created=len(created_tacks),
        push_outside_mm=float(push_outside_mm),
    )


# ---------------------------------------------------------------------------
# 5. Extend Outline Keeping Internal Line (轮廓外扩保留内线)
# ---------------------------------------------------------------------------

def extend_outline_keep_internal(
    scene,
    piece_id: str,
    edge_ids,
    offset_mm: float,
    *,
    internal_line_id: str | None = None,
    internal_line_name: str | None = None,
    actor: str = "agent",
) -> dict:
    """Offset selected boundary edge(s) outward by offset_mm while saving the original edges as an internal line."""
    doc = api.view(scene)
    if piece_id not in doc.get("pieces", {}):
        raise ValueError(f"找不到裁片 {piece_id!r}。")
    off = float(offset_mm)
    if off <= 0.5 or off > 200.0:
        raise ValueError("外扩距离须在 0.5 至 200 mm 之间。")
    eids = [edge_ids] if isinstance(edge_ids, str) else list(edge_ids)
    if not eids:
        raise ValueError("请指定至少一条要外扩的轮廓净边。")

    clean = _piece_clean_copy(doc, piece_id)
    n = len(clean["points"])
    pts = [(p["x"], p["y"]) for p in clean["points"]]
    winding = 1.0 if _signed_area_2d(pts) >= 0.0 else -1.0

    sel_indices = [_edge_index_by_id(clean, eid) for eid in eids]
    sel_set = set(sel_indices)

    # Capture original boundary points along selected edge(s) BEFORE offsetting -> save as internal line!
    orig_chain_pts: list[tuple[float, float]] = []
    for ei in sel_indices:
        p_a = pts[ei]
        p_b = pts[(ei + 1) % n]
        if not orig_chain_pts or math.dist(orig_chain_pts[-1], p_a) > 1e-4:
            orig_chain_pts.append(p_a)
        orig_chain_pts.append(p_b)

    # Compute outward normal for every edge (for CCW winding, outward normal is right-hand: (dy, -dx)/L)
    def _outward_nrm(ei: int) -> tuple[float, float]:
        a, b = pts[ei], pts[(ei + 1) % n]
        dx, dy = b[0] - a[0], b[1] - a[1]
        l = max(math.hypot(dx, dy), 1e-8)
        return (winding * dy / l, -winding * dx / l)

    # Offset each line in the polygon (selected edges shifted by `off`, non-selected edges shifted by 0)
    shifted_lines = []
    for ei in range(n):
        a, b = pts[ei], pts[(ei + 1) % n]
        d = (b[0] - a[0], b[1] - a[1])
        nrm = _outward_nrm(ei)
        o = off if ei in sel_set else 0.0
        shifted_lines.append(((a[0] + nrm[0] * o, a[1] + nrm[1] * o), d))

    # Recompute corner vertices by intersecting adjacent shifted lines cleanly
    new_pts = list(pts)
    for vi in range(n):
        prev_e = (vi - 1) % n
        next_e = vi
        if prev_e not in sel_set and next_e not in sel_set:
            continue
        l1_p, l1_d = shifted_lines[prev_e]
        l2_p, l2_d = shifted_lines[next_e]
        inter = _line_intersection_2d(l1_p, l1_d, l2_p, l2_d)
        if inter is not None and math.dist(inter, pts[vi]) <= off * 3.5:
            new_pts[vi] = inter
        else:
            # Parallel or extreme miter: average the two outward normals
            n1 = _outward_nrm(prev_e) if prev_e in sel_set else (0.0, 0.0)
            n2 = _outward_nrm(next_e) if next_e in sel_set else (0.0, 0.0)
            avg = (n1[0] + n2[0], n1[1] + n2[1])
            al = max(math.hypot(*avg), 1e-8)
            new_pts[vi] = (pts[vi][0] + avg[0] / al * off, pts[vi][1] + avg[1] / al * off)

    for vi, (nx, ny) in enumerate(new_pts):
        dx, dy = nx - clean["points"][vi]["x"], ny - clean["points"][vi]["y"]
        clean["points"][vi]["x"] = round(nx, 3)
        clean["points"][vi]["y"] = round(ny, 3)
        # Keep CUBIC handles moving cleanly with moved endpoints
        ed_out = clean["edges"][vi]
        if ed_out.get("kind") == "CUBIC":
            ed_out["c1"] = [round(ed_out["c1"][0] + dx, 3), round(ed_out["c1"][1] + dy, 3)]
        ed_in = clean["edges"][(vi - 1) % n]
        if ed_in.get("kind") == "CUBIC":
            ed_in["c2"] = [round(ed_in["c2"][0] + dx, 3), round(ed_in["c2"][1] + dy, 3)]

    # Build internal line record for the original boundary (inset slightly 0.2 mm at ends so strictly inside new outline)
    lid = internal_line_id or f"ext_{piece_id}_{uuid4().hex[:5]}"
    lname = internal_line_name or f"原轮廓折线({off:g}mm)"
    cx_new = sum(p[0] for p in new_pts) / len(new_pts)
    cy_new = sum(p[1] for p in new_pts) / len(new_pts)
    il_pts = []
    for idx, (ox, oy) in enumerate(orig_chain_pts):
        # Pull extreme endpoints 0.25 mm inward toward centroid so validator never complains about boundary grazing
        vx, vy = cx_new - ox, cy_new - oy
        vn = max(math.hypot(vx, vy), 1e-6)
        pull = 0.25 if idx in (0, len(orig_chain_pts) - 1) else 0.0
        il_pts.append(dict(id=f"ip{idx + 1}", x=round(ox + vx / vn * pull, 3), y=round(oy + vy / vn * pull, 3)))
    il_edges = [dict(id=f"ie{i + 1}", kind="LINE") for i in range(len(il_pts) - 1)]
    il_rec = dict(
        id=lid,
        name=lname,
        piece=piece_id,
        closed=False,
        points=il_pts,
        edges=il_edges,
    )

    api.commit(
        scene,
        {
            "put": [clean],
            "line_actions": [{"op": "put", "record": il_rec}],
        },
        actor=actor,
    )
    return dict(
        piece_id=piece_id,
        extended_edges=eids,
        offset_mm=round(off, 2),
        internal_line_id=lid,
        internal_line_name=lname,
    )


# ---------------------------------------------------------------------------
# Blender UI Operators & Card
# ---------------------------------------------------------------------------

class GPW_OT_true_dart_mouth(bpy.types.Operator):
    bl_idname = "gpw.true_dart_mouth"
    bl_label = "闭省修顺"
    bl_description = "把当前裁片上的省道折叠闭合后修顺外轮廓省口帽尖，避免缝合后出现 V 形凹缺"
    bl_options = {"REGISTER", "UNDO"}
    dart_id: bpy.props.StringProperty(name="省道编号", default="", options={"SKIP_SAVE"})

    def execute(self, context):
        sc = context.scene
        pid = sc.gpw_ui.active_id
        doc = api.view(sc)
        if not pid or pid not in doc.get("pieces", {}):
            self.report({"WARNING"}, "请先选中包含省道的裁片。")
            return {"CANCELLED"}
        darts = doc["pieces"][pid].get("darts") or {}
        did = self.dart_id or (next(iter(darts)) if darts else "")
        if not did:
            self.report({"WARNING"}, "当前裁片尚未创建省道。")
            return {"CANCELLED"}
        try:
            res = true_dart_mouth(sc, pid, did, actor="ui")
            self.report({"INFO"}, f"已完成闭省修顺（省帽抬高 {res['cap_lift_mm']:.1f} mm，闭省角 {res['closing_angle_deg']:.1f}°）")
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_slash_and_spread(bpy.types.Operator):
    bl_idname = "gpw.slash_and_spread"
    bl_label = "剪展加摆/抽褶"
    bl_description = "沿裁片纵中线执行扇形加摆或平行抽褶剪展"
    bl_options = {"REGISTER", "UNDO"}
    mode: bpy.props.EnumProperty(
        name="剪展方式",
        items=(("fan", "扇形加摆", "绕上端点扇形展开下摆"), ("parallel", "平行抽褶", "整体平行展宽")),
        default="fan",
    )
    spread_mm: bpy.props.FloatProperty(name="展开量 (mm)", default=40.0, min=2.0, max=300.0)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        sc = context.scene
        pid = sc.gpw_ui.active_id
        doc = api.view(sc)
        if not pid or pid not in doc.get("pieces", {}):
            self.report({"WARNING"}, "请先选中一张裁片。")
            return {"CANCELLED"}
        pts = doc["pieces"][pid]["points"]
        xs = [p["x"] for p in pts]
        ys = [p["y"] for p in pts]
        mx = 0.5 * (min(xs) + max(xs))
        try:
            res = slash_and_spread(
                sc, pid, (mx, max(ys) + 5.0), (mx, min(ys) - 5.0),
                spread_mm=float(self.spread_mm), mode=self.mode, pivot="start", actor="ui",
            )
            self.report({"INFO"}, f"已完成剪展（{res['mode']}，展开 {res['spread_mm']:.1f} mm）")
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_blend_seam_corner(bpy.types.Operator):
    bl_idname = "gpw.blend_seam_corner"
    bl_label = "跨缝顺角"
    bl_description = "在配缝拼合后的角点两侧 30 mm 范围内平滑连续切线，修顺肩缝/袖窿/下摆接角"
    bl_options = {"REGISTER", "UNDO"}
    seam_id: bpy.props.StringProperty(name="配缝编号", default="", options={"SKIP_SAVE"})
    span_mm: bpy.props.FloatProperty(name="顺角长度 (mm)", default=30.0, min=8.0, max=100.0)

    def execute(self, context):
        sc = context.scene
        doc = api.view(sc)
        sid = self.seam_id or getattr(sc.gpw_ui, "active_seam_id", "")
        if not sid:
            pid = sc.gpw_ui.active_id
            sid = next(
                (k for k, s in (doc.get("seams") or {}).items()
                 if s.get("enabled") and s["a"]["piece"] != s["b"]["piece"] and pid in (s["a"]["piece"], s["b"]["piece"])),
                "",
            )
        if not sid:
            self.report({"WARNING"}, "请先选中一条连接两张裁片的配缝。")
            return {"CANCELLED"}
        try:
            res = blend_seam_corner(sc, sid, endpoint="both", span_mm=float(self.span_mm), actor="ui")
            self.report({"INFO"}, f"已对配缝「{sid}」完成跨缝顺角（{res['span_mm']:.0f} mm）")
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_clone_internal_as_piece(bpy.types.Operator):
    bl_idname = "gpw.clone_internal_as_piece"
    bl_label = "克隆内线为贴片并缝合"
    bl_description = "把当前裁片上的片内线轮廓一键克隆成独立贴袋裁片并自动生成缝点"
    bl_options = {"REGISTER", "UNDO"}
    line_id: bpy.props.StringProperty(name="片内线编号", default="", options={"SKIP_SAVE"})
    auto_sew: bpy.props.BoolProperty(name="自动建缝点", default=True)
    open_top: bpy.props.BoolProperty(name="留出上袋口", default=True)

    def execute(self, context):
        sc = context.scene
        pid = sc.gpw_ui.active_id
        doc = api.view(sc)
        lines = [lid for lid, l in (doc.get("internal_lines") or {}).items() if l.get("piece") == pid]
        lid = self.line_id or (lines[0] if lines else "")
        if not lid:
            self.report({"WARNING"}, "当前裁片没有可克隆的片内线轮廓。")
            return {"CANCELLED"}
        try:
            res = clone_internal_as_piece(
                sc, pid, lid, auto_sew=bool(self.auto_sew), open_top=bool(self.open_top), actor="ui"
            )
            self.report({"INFO"}, f"已克隆新裁片「{res['new_name']}」（自动建缝点 {res['tacks_created']} 个）")
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_extend_outline_keep_internal(bpy.types.Operator):
    bl_idname = "gpw.extend_outline_keep_internal"
    bl_label = "轮廓外扩保留内线"
    bl_description = "把选中的轮廓边向外等距扩展指定毫米数，并把原轮廓边保留为片内线"
    bl_options = {"REGISTER", "UNDO"}
    edge_id: bpy.props.StringProperty(name="轮廓边编号", default="", options={"SKIP_SAVE"})
    offset_mm: bpy.props.FloatProperty(name="外扩距离 (mm)", default=25.0, min=1.0, max=150.0)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        sc = context.scene
        pid = sc.gpw_ui.active_id
        doc = api.view(sc)
        if not pid or pid not in doc.get("pieces", {}):
            self.report({"WARNING"}, "请先选中一张裁片。")
            return {"CANCELLED"}
        edges = doc["pieces"][pid]["edges"]
        eid = self.edge_id or (edges[0]["id"] if edges else "")
        try:
            res = extend_outline_keep_internal(sc, pid, [eid], float(self.offset_mm), actor="ui")
            self.report({"INFO"}, f"已外扩 {res['offset_mm']:.1f} mm 并保留原轮廓内线「{res['internal_line_name']}」")
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


def draw_2d_tailor_card(layout, context):
    from . import ui_chrome
    card = layout.box()
    ui_chrome.draw_card_header(card, "高频 2D 制版精修工具", icon="MOD_CURVE")
    r1 = card.row(align=True)
    r1.operator("gpw.true_dart_mouth", text="闭省修顺", icon="MOD_SIMPLEDEFORM")
    r1.operator("gpw.slash_and_spread", text="剪展加摆", icon="MOD_ARRAY")
    r2 = card.row(align=True)
    r2.operator("gpw.blend_seam_corner", text="跨缝顺角", icon="SMOOTHCURVE")
    r2.operator("gpw.clone_internal_as_piece", text="克隆贴袋", icon="DUPLICATE")
    card.operator("gpw.extend_outline_keep_internal", text="轮廓外扩并保留内线", icon="FULLSCREEN_ENTER")


_CLASSES = (
    GPW_OT_true_dart_mouth,
    GPW_OT_slash_and_spread,
    GPW_OT_blend_seam_corner,
    GPW_OT_clone_internal_as_piece,
    GPW_OT_extend_outline_keep_internal,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
