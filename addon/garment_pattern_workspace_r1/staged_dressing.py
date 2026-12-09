"""Guided inside-out staged freeze dressing orchestrator with open-front lining basting guard (P0-2).

Automates the Style3D / CLO / MD commercial multi-layer dressing rule:
  Stage 1 (innermost) -> settle -> capture draped 3D mesh -> freeze
  Stage 2..K (middle/outer) -> activate over frozen inner -> optional temporary strengthen -> settle -> capture -> freeze
  Final Stage -> unfreeze all, remove any temporary basting/strengthen/pressure -> fine settle with Layer -> 0 decay.

Crucially, detects unclosed open-front inner stages (e.g. jacket lining + facings when outer shell holding the
center-front zipper is deactivated) and automatically inserts reversible temporary center-front basting tacks
(`__gpw_temp_baste_*`) so the open-front lining never slips off the shoulders before being frozen.
"""
from __future__ import annotations

from collections import defaultdict
import json
import re
from time import perf_counter, sleep

import bpy
from mathutils import Matrix, Vector
import numpy as np

from . import api, craft_state, geometry, piece_mesh, pins, precise_tryon

TEMP_BASTE_PREFIX = "__gpw_temp_baste_"

_SIDE_SUFFIX_RE = re.compile(r"^(.*?)([._\-])(L|R|left|right)$", re.IGNORECASE)
_FRONT_HINTS = ("front", "facing", "placket", "lapel", "liner", "lining", "cf", "前", "挂面", "里")
_NON_FRONT_HINTS = ("back", "sleeve", "cuff", "collar", "stand", "yoke", "hem", "waist", "band", "pocket", "welt", "tab", "后", "袖", "领", "腰", "袋")


def _mirror_pair_key(pid: str) -> tuple[str, str] | None:
    """Return (base_name, 'L'|'R') if piece id ends with a left/right token."""
    m = _SIDE_SUFFIX_RE.match(pid)
    if not m:
        return None
    base, _sep, side = m.groups()
    tag = "L" if side.lower().startswith("l") else "R"
    return base.lower(), tag


def _is_front_candidate(pid: str, name: str) -> bool:
    low = f"{pid} {name}".lower()
    if any(tok in low for tok in _NON_FRONT_HINTS):
        return False
    return any(tok in low for tok in _FRONT_HINTS)


def infer_stages(document: dict) -> list[dict]:
    """Group pattern pieces into ordered inside-out dressing stages.

    Uses explicit `piece_states[pid].dressing_stage` (>0) when any piece defines it;
    otherwise falls back to `panel_layers` tiers (lowest layer first -> highest layer last).
    """
    pieces = document.get("pieces") or {}
    if not pieces:
        return []
    explicit = {pid: int(craft_state.piece_state(document, pid).get("dressing_stage", 0)) for pid in pieces}
    buckets: dict[int, list[str]] = defaultdict(list)
    if any(v > 0 for v in explicit.values()):
        max_s = max(explicit.values())
        for pid in sorted(pieces):
            stg = explicit[pid] if explicit[pid] > 0 else max_s
            buckets[stg].append(pid)
        source = "dressing_stage"
    else:
        layers = document.get("panel_layers") or {}
        if any(int(layers.get(pid, 0)) != 0 for pid in pieces):
            for pid in sorted(pieces):
                buckets[int(layers.get(pid, 0))].append(pid)
            source = "panel_layers"
        else:
            buckets[1] = sorted(pieces)
            source = "single_stage"
    stages = []
    for idx, key in enumerate(sorted(buckets), 1):
        stages.append(dict(
            stage_index=idx,
            source=source,
            source_key=int(key),
            pieces=sorted(buckets[key]),
        ))
    return stages


def _directly_bridged(document: dict, pid_a: str, pid_b: str, active_set: set[str]) -> bool:
    """Return True if pid_a and pid_b are already closed across center-front inside active_set."""
    for s in (document.get("seams") or {}).values():
        if not s.get("enabled", True) or not s.get("valid", True):
            continue
        pa, pb = s["a"]["piece"], s["b"]["piece"]
        if {pa, pb} == {pid_a, pid_b}:
            return True
    for z in (document.get("zippers") or {}).values():
        if not z.get("valid", True) or not z.get("closed", True) or float(z.get("slider_ratio", 1.0)) < 0.55:
            continue
        pa, pb = z["a"]["piece"], z["b"]["piece"]
        if {pa, pb} == {pid_a, pid_b}:
            return True
    for pair in (document.get("fastener_pairs") or {}).values():
        if not pair.get("closed", False):
            continue
        fb = (document.get("fasteners") or {}).get(pair.get("button", ""))
        fh = (document.get("fasteners") or {}).get(pair.get("hole", ""))
        if fb and fh and {fb.get("piece"), fh.get("piece")} == {pid_a, pid_b}:
            return True
    for tk in (document.get("tacks") or {}).values():
        if not tk.get("enabled", True) or not tk.get("valid", True):
            continue
        pa, pb = tk["a"]["piece"], tk["b"]["piece"]
        if {pa, pb} == {pid_a, pid_b}:
            return True
    # Also check if a third active center piece (e.g. a shared front-placket or continuous front) bridges them
    adj: dict[str, set[str]] = defaultdict(set)
    for s in (document.get("seams") or {}).values():
        if not s.get("enabled", True) or not s.get("valid", True):
            continue
        pa, pb = s["a"]["piece"], s["b"]["piece"]
        if pa in active_set and pb in active_set:
            if _is_front_candidate(pa, document["pieces"][pa]["name"]) and _is_front_candidate(pb, document["pieces"][pb]["name"]):
                adj[pa].add(pb)
                adj[pb].add(pa)
    # BFS strictly over front-candidate pieces (ignoring back/shoulder paths)
    seen = {pid_a}
    queue = [pid_a]
    while queue:
        cur = queue.pop(0)
        if cur == pid_b:
            return True
        for nxt in adj[cur]:
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return False


def _closest_facing_anchor_points(scene, document: dict, pid_l: str, pid_r: str, count: int = 3) -> list[tuple[list[float], list[float]]]:
    """Sample `count` matched interior 2D paper-mm coordinates near the closest facing edges of pid_l and pid_r."""
    pl = document["pieces"][pid_l]
    pr = document["pieces"][pid_r]
    obj_l = piece_mesh.object_for(scene, pid_l)
    obj_r = piece_mesh.object_for(scene, pid_r)

    def _edge_samples(piece: dict, obj):
        pts_world = []
        pts_paper = []
        edge_meta = []
        pose = document["placements"].get(piece["id"])
        for eidx, edge in enumerate(piece.get("edges") or ()):
            curve = geometry._curve(piece, eidx)
            # Filter out very short horizontal hem/neck segments; prefer tall vertical front opening edges
            p0 = curve.point(0.0)
            p1 = curve.point(1.0)
            seg_len = curve.length(0.0, 1.0)
            if seg_len < 80.0:
                continue
            mid_2d = curve.point(0.5)
            # Compute inward-shifted paper point (~6 mm inside net boundary)
            p_a = np.asarray(curve.point(0.45), dtype=np.float64)
            p_b = np.asarray(curve.point(0.55), dtype=np.float64)
            t_vec = p_b - p_a
            tn = float(np.linalg.norm(t_vec))
            if tn < 1e-6:
                continue
            t_vec /= tn
            n_left = np.array([-t_vec[1], t_vec[0]], dtype=np.float64)
            cand_in = (float(mid_2d[0] + n_left[0] * 6.0), float(mid_2d[1] + n_left[1] * 6.0))
            if not pins._contains(piece, cand_in):
                n_left = -n_left
            # Approximate world point of midpoint
            if obj is not None and obj.data is not None and piece_mesh.REST_ATTRIBUTE in obj.data.attributes:
                n_v = len(obj.data.vertices)
                rest = np.empty(n_v * 3, dtype=np.float32)
                obj.data.attributes[piece_mesh.REST_ATTRIBUTE].data.foreach_get("vector", rest)
                rest2 = rest.reshape(n_v, 3)[:, :2]
                co = np.empty(n_v * 3, dtype=np.float32)
                obj.data.vertices.foreach_get("co", co)
                co3 = co.reshape(n_v, 3)
                d2 = np.sum((rest2 - np.asarray(mid_2d, dtype=np.float32)) ** 2, axis=1)
                mid_w = co3[int(np.argmin(d2))]
            elif pose and pose.get("status") == "OK":
                from . import placement
                mid_w = np.asarray(placement.map_point(pose, mid_2d), dtype=np.float32) * 0.001
            else:
                mid_w = np.array([mid_2d[0] * 0.001, 0.0, mid_2d[1] * 0.001], dtype=np.float32)
            edge_meta.append((eidx, edge["id"], curve, n_left, mid_w, seg_len))
        return edge_meta

    em_l = _edge_samples(pl, obj_l)
    em_r = _edge_samples(pr, obj_r)
    if not em_l or not em_r:
        return []

    # Pick the pair of vertical edges whose 3D midpoints are closest to center-front (and to each other)
    best_pair = None
    best_score = 1e18
    for el in em_l:
        for er in em_r:
            d3 = float(np.linalg.norm(el[4] - er[4]))
            # Prefer front-facing edges (-Y in Blender standard front) and matching heights
            score = d3 + 0.15 * abs(el[5] - er[5]) * 0.001
            if score < best_score:
                best_score = score
                best_pair = (el, er)
    if best_pair is None or best_score > 0.28:
        return []

    el, er = best_pair
    curve_l, n_l = el[2], el[3]
    curve_r, n_r = er[2], er[3]

    # Align curve direction along 3D Z (or 2D Y) so t=0..1 goes bottom->top on both edges
    p_l0, p_l1 = curve_l.point(0.0), curve_l.point(1.0)
    p_r0, p_r1 = curve_r.point(0.0), curve_r.point(1.0)
    rev_r = (p_l1[1] - p_l0[1]) * (p_r1[1] - p_r0[1]) < 0.0

    fracs = np.linspace(0.15, 0.85, max(2, int(count))).tolist()
    pairs = []
    for f in fracs:
        fr = (1.0 - f) if rev_r else f
        ql = np.asarray(curve_l.point(f), dtype=np.float64) + n_l * 6.0
        qr = np.asarray(curve_r.point(fr), dtype=np.float64) + n_r * 6.0
        if not pins._contains(pl, (float(ql[0]), float(ql[1]))):
            ql = np.asarray(curve_l.point(f), dtype=np.float64) + n_l * 2.5
        if not pins._contains(pr, (float(qr[0]), float(qr[1]))):
            qr = np.asarray(curve_r.point(fr), dtype=np.float64) + n_r * 2.5
        if pins._contains(pl, (float(ql[0]), float(ql[1]))) and pins._contains(pr, (float(qr[0]), float(qr[1]))):
            pairs.append(([round(float(ql[0]), 2), round(float(ql[1]), 2)],
                          [round(float(qr[0]), 2), round(float(qr[1]), 2)]))
    return pairs


def check_open_front_stage(scene, stage_pieces: list[str], *, document: dict | None = None) -> dict:
    """Detect whether an isolated inner dressing stage has an unclosed open center-front.

    Such open-front inner layers (e.g. jacket facings/lining when outer zipper shell is deactivated)
    would otherwise slide off the avatar's shoulders during Stage 1 and freeze into a collapsed bundle.
    """
    doc = document if document is not None else api.view(scene)
    active_set = set(stage_pieces)
    pieces = doc.get("pieces") or {}

    # 1. Check whether any closed zipper or button-hole pair in the full garment is currently deactivated
    deactivated_closures = []
    for zid, z in (doc.get("zippers") or {}).items():
        if z.get("valid", True) and z.get("closed", True) and float(z.get("slider_ratio", 1.0)) >= 0.55:
            pa, pb = z["a"]["piece"], z["b"]["piece"]
            if pa not in active_set or pb not in active_set:
                deactivated_closures.append(f"zipper:{zid}({pa}<->{pb})")
    for pid_pair, pair in (doc.get("fastener_pairs") or {}).items():
        if pair.get("closed", False):
            fb = (doc.get("fasteners") or {}).get(pair.get("button", ""))
            fh = (doc.get("fasteners") or {}).get(pair.get("hole", ""))
            if fb and fh and (fb.get("piece") not in active_set or fh.get("piece") not in active_set):
                deactivated_closures.append(f"fastener_pair:{pid_pair}")

    # 2. Identify L/R front/facing/lining pairs inside this stage lacking a direct center-front bridge
    by_base: dict[str, dict[str, str]] = defaultdict(dict)
    for pid in sorted(active_set):
        if pid not in pieces:
            continue
        if not _is_front_candidate(pid, pieces[pid].get("name", "")):
            continue
        mp = _mirror_pair_key(pid)
        if mp is not None:
            by_base[mp[0]][mp[1]] = pid

    open_pairs = []
    # Prefer facing pairs over liner-front pairs when both exist (facings sit directly on center-front!)
    ordered_bases = sorted(by_base.keys(), key=lambda b: (0 if "facing" in b else 1, b))
    for base in ordered_bases:
        sides = by_base[base]
        if "L" in sides and "R" in sides:
            pl, pr = sides["L"], sides["R"]
            if not _directly_bridged(doc, pl, pr, active_set):
                anchors = _closest_facing_anchor_points(scene, doc, pl, pr, count=3)
                open_pairs.append(dict(
                    base=base,
                    piece_l=pl,
                    piece_r=pr,
                    suggested_baste_anchors=anchors,
                ))

    open_detected = bool(open_pairs)
    reason = ""
    if open_detected:
        pair_str = "、".join(f"{p['piece_l']}↔{p['piece_r']}" for p in open_pairs)
        reason = f"检测到前中开襟内层（{pair_str}）在当前分组缺少前中闭口约束，直接试穿易从肩头滑落；建议挂临时前中假缝后再落布。"
    return dict(
        open_front_detected=open_detected,
        stage_pieces=sorted(active_set),
        open_pairs=open_pairs,
        deactivated_closures=deactivated_closures,
        reason=reason,
    )


def apply_open_front_basting(scene, open_check: dict, *, actor: str = "agent") -> list[str]:
    """Create reversible temporary center-front basting tacks for an open-front inner stage."""
    created = []
    if not open_check.get("open_front_detected"):
        return created
    # Baste only the primary center-most open pair (e.g. facing-L <-> facing-R, else liner-front-L <-> liner-front-R)
    primary = next((p for p in open_check["open_pairs"] if p.get("suggested_baste_anchors")), None)
    if primary is None:
        return created
    pl, pr = primary["piece_l"], primary["piece_r"]
    for idx, (xy_l, xy_r) in enumerate(primary["suggested_baste_anchors"], 1):
        tid = f"{TEMP_BASTE_PREFIX}{pl}_{pr}_{idx}"
        api.put_tack(scene, dict(
            id=tid,
            name=f"临时前中防滑假缝{idx}",
            a=dict(piece=pl, xy=xy_l),
            b=dict(piece=pr, xy=xy_r),
            rest_mm=4.0,
            stiffness=220.0,
            enabled=True,
        ), actor=actor)
        created.append(tid)
    return created


def clear_temp_basting(scene, *, actor: str = "agent") -> list[str]:
    """Remove all temporary open-front basting tacks created by staged dressing."""
    doc = api.view(scene)
    removed = []
    for tid in sorted(list((doc.get("tacks") or {}).keys())):
        if tid.startswith(TEMP_BASTE_PREFIX):
            api.remove_tack(scene, tid, actor=actor)
            removed.append(tid)
    return removed


def capture_review_pose(scene, review_scene, piece_ids: list[str] | None = None) -> list[str]:
    """Copy draped 3D vertex coordinates from a published static review cloth onto authoring piece meshes.

    Reads the un-solidified simulation mesh (final shape key when present) directly so non-destructive
    SOLIDIFY thickness modifiers never alter vertex counts during staged capture.
    """
    cloth_obj = next((o for o in review_scene.objects if o.name.startswith("精算布面")), None)
    if cloth_obj is None:
        raise ValueError("审样场景中找不到「精算布面」对象。")
    sk = cloth_obj.data.shape_keys
    if sk is not None and len(sk.key_blocks) > 0:
        kb = sk.key_blocks[-1]
        eval_verts = np.empty(len(kb.data) * 3, dtype=np.float32)
        kb.data.foreach_get("co", eval_verts)
        eval_verts = eval_verts.reshape(-1, 3)
        mw = cloth_obj.matrix_world
        if (mw - Matrix.Identity(4)).median_scale > 1e-6:
            eval_verts = np.array([tuple(mw @ Vector(v)) for v in eval_verts], dtype=np.float32)
    else:
        review_scene.frame_set(review_scene.frame_end)
        # Temporarily bypass SOLIDIFY modifiers if reading evaluated mesh directly
        disabled_mods = []
        for m in cloth_obj.modifiers:
            if m.type == "SOLIDIFY" and m.show_viewport:
                m.show_viewport = False
                disabled_mods.append(m)
        try:
            with bpy.context.temp_override(scene=review_scene, view_layer=review_scene.view_layers[0]):
                deps = bpy.context.evaluated_depsgraph_get()
                eval_c = cloth_obj.evaluated_get(deps)
                eval_verts = np.empty(len(eval_c.data.vertices) * 3, dtype=np.float32)
                eval_c.data.vertices.foreach_get("co", eval_verts)
                eval_verts = eval_verts.reshape(-1, 3)
        finally:
            for m in disabled_mods:
                m.show_viewport = True

    doc = api.view(scene)
    active = [pid for pid in sorted(doc["pieces"]) if not craft_state.piece_state(doc, pid)["deactivated"]]
    target_set = set(piece_ids) if piece_ids is not None else set(active)
    records = json.loads(scene.get(piece_mesh.SCENE_KEY, "{}"))
    cursor = 0
    copied = []
    for pid in active:
        pobj = piece_mesh.object_for(scene, pid)
        if pobj is None or pobj.data is None:
            continue
        nv = len(pobj.data.vertices)
        if cursor + nv > len(eval_verts):
            raise ValueError(f"审样顶点总数与裁片「{pid}」不匹配（{cursor + nv} > {len(eval_verts)}）。")
        if pid in target_set:
            sl = eval_verts[cursor:cursor + nv]
            inv_mw = pobj.matrix_world.inverted()
            if (inv_mw - Matrix.Identity(4)).median_scale > 1e-6:
                local_co = np.array([tuple(inv_mw @ Vector(v)) for v in sl], dtype=np.float32)
            else:
                local_co = sl
            pobj.data.vertices.foreach_set("co", local_co.ravel())
            pobj.data.update()
            if pid in records:
                records[pid]["fingerprint"] = piece_mesh._digest(pobj.data, cache=False)
            copied.append(pid)
        cursor += nv
    if cursor != len(eval_verts):
        raise ValueError(f"审样顶点总数不一致：裁片合计 {cursor} vs 审样布面 {len(eval_verts)}。")
    scene[piece_mesh.SCENE_KEY] = piece_mesh._json(records)
    piece_mesh._record_cache.pop(scene.as_pointer(), None)
    return copied


def _run_precise_sync(scene, *, settle_frames: int, preset: str = "fine", assembly_seconds: float | None = None,
                      until_still: bool = False, timeout_s: float = 240.0) -> tuple[object, float]:
    prev_settle = scene.gpw_precise_settle
    prev_preset = getattr(scene, "gpw_nedo_preset", "fine")
    scene.gpw_precise_settle = int(settle_frames)
    if hasattr(scene, "gpw_nedo_preset"):
        scene.gpw_nedo_preset = preset
    t0 = perf_counter()
    try:
        precise_tryon.begin(
            scene,
            standing_only=True,
            assembly_seconds=assembly_seconds,
            until_still=until_still,
        )
        while precise_tryon.busy(scene) and (perf_counter() - t0) < timeout_s:
            rv = precise_tryon.finish(scene)
            if rv is not None:
                break
            sleep(0.15)
        if precise_tryon.busy(scene):
            precise_tryon.cancel(scene)
            raise TimeoutError(f"分步装衣阶段精算超时（>{timeout_s:.0f}s）。")
        review = scene.get(precise_tryon.STATIC_RESULT)
        if review is None:
            raise RuntimeError("分步装衣阶段未生成静立审样场景。")
        return review, perf_counter() - t0
    finally:
        scene.gpw_precise_settle = prev_settle
        if hasattr(scene, "gpw_nedo_preset"):
            scene.gpw_nedo_preset = prev_preset


def _piece_bbox_area_mm2(document: dict, pid: str) -> float:
    pts = (document.get("pieces") or {}).get(pid, {}).get("points") or ()
    if not pts:
        return 0.0
    xs = [float(p["x"]) for p in pts]
    ys = [float(p["y"]) for p in pts]
    return max(0.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))


def _border_pieces_shared_with(document: dict, group: list[str], later_pieces: set[str], max_trim_area_mm2: float = 55000.0) -> set[str]:
    """Identify narrow bagging-seam trim pieces (e.g. facings, stand-liner, cuff-liner; bbox area < 550 cm^2)
    in `group` that share an active edge-to-edge seam with `later_pieces`. Main body/sleeve panels stay frozen as inner obstacles."""
    g_set = set(group)
    border = set()
    for s in (document.get("seams") or {}).values():
        if not s.get("enabled", True) or not s.get("valid", True):
            continue
        pa, pb = s["a"]["piece"], s["b"]["piece"]
        if pa in g_set and pb in later_pieces:
            if _piece_bbox_area_mm2(document, pa) < max_trim_area_mm2:
                border.add(pa)
        elif pb in g_set and pa in later_pieces:
            if _piece_bbox_area_mm2(document, pb) < max_trim_area_mm2:
                border.add(pb)
    return border


def _prefold_collar_over_stand(scene, stand_pids: list[str], collar_pids: list[str], *, clearance_mm: float = 4.5, fold_deg: float = 152.0) -> int:
    """Geometrically roll turn-down collar leaf meshes outward & downward over the seated collar stand
    so the collar settles smoothly flat instead of buckling upward into wrinkles."""
    doc = api.view(scene)
    stand_set = set(stand_pids)
    stand_pts = []
    for sp in stand_pids:
        obj = piece_mesh.object_for(scene, sp)
        if obj is None or obj.data is None or not len(obj.data.vertices):
            continue
        co = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", co)
        stand_pts.append(co.reshape(-1, 3))
    if not stand_pts:
        return 0
    s_all = np.vstack(stand_pts)
    neck_xy = np.array([float(np.median(s_all[:, 0])), float(np.median(s_all[:, 1]))], dtype=np.float64)
    z_roll = float(np.percentile(s_all[:, 2], 88))
    rad_stand = float(np.percentile(np.linalg.norm(s_all[:, :2] - neck_xy[None, :], axis=1), 92))
    target_r = rad_stand + float(clearance_mm) * 0.001
    # Outward-downward slope angle alpha relative to straight down (always strictly in [15°, 75°] so sin/cos > 0!)
    alpha = np.radians(max(15.0, min(75.0, 180.0 - float(fold_deg))))
    sin_a, cos_a = float(np.sin(alpha)), float(np.cos(alpha))
    records = json.loads(scene.get(piece_mesh.SCENE_KEY, "{}"))
    modified = 0
    for idx_c, cp in enumerate(collar_pids):
        obj = piece_mesh.object_for(scene, cp)
        if obj is None or obj.data is None or not len(obj.data.vertices):
            continue
        nv = len(obj.data.vertices)
        co = np.empty(nv * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", co)
        pts = co.reshape(nv, 3).astype(np.float64)
        # Identify roll seam edge via actual seam graph against stand_pids so s_frac=0 is guaranteed on the stand seam!
        if piece_mesh.REST_ATTRIBUTE in obj.data.attributes:
            rest = np.empty(nv * 3, dtype=np.float32)
            obj.data.attributes[piece_mesh.REST_ATTRIBUTE].data.foreach_get("vector", rest)
            py = rest.reshape(nv, 3)[:, 1]
            y_min, y_max = float(py.min()), float(py.max())
            span_y = max(y_max - y_min, 1e-3)
            seam_ys = []
            piece_rec = (doc.get("pieces") or {}).get(cp)
            if piece_rec is not None:
                e_map = {e["id"]: i for i, e in enumerate(piece_rec.get("edges") or ())}
                for s in (doc.get("seams") or {}).values():
                    if not s.get("enabled", True) or not s.get("valid", True):
                        continue
                    for side_k, other_k in (("a", "b"), ("b", "a")):
                        if s[side_k]["piece"] == cp and s[other_k]["piece"] in stand_set:
                            eids = s[side_k].get("chain") or ([s[side_k]["edge"]] if s[side_k].get("edge") else [])
                            for eid in eids:
                                if eid in e_map:
                                    c = geometry._curve(piece_rec, e_map[eid])
                                    seam_ys.extend([c.point(0.0)[1], c.point(0.5)[1], c.point(1.0)[1]])
            if seam_ys:
                seam_at_low = abs(float(np.mean(seam_ys)) - y_min) <= abs(float(np.mean(seam_ys)) - y_max)
            else:
                d_lo = abs(float(pts[py <= np.percentile(py, 15), 2].mean()) - z_roll)
                d_hi = abs(float(pts[py >= np.percentile(py, 85), 2].mean()) - z_roll)
                seam_at_low = d_lo <= d_hi
            s_frac = np.clip((py - y_min) / span_y, 0.0, 1.0) if seam_at_low else np.clip((y_max - py) / span_y, 0.0, 1.0)
            leaf_h = span_y * 0.001
        else:
            z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())
            leaf_h = max(z_max - z_min, 0.045)
            s_frac = np.clip((pts[:, 2] - z_min) / leaf_h, 0.0, 1.0)

        rel_xy = pts[:, :2] - neck_xy[None, :]
        r_cur = np.maximum(np.linalg.norm(rel_xy, axis=1, keepdims=True), 1e-5)
        u_rad = rel_xy / r_cur
        # upper collar sits +1.8 mm outside under collar when both are folded down over the stand
        extra_layer = (0.0018 if ("upper" in cp.lower() or "outer" in cp.lower() or idx_c == 0) else 0.0)
        dist_along = s_frac * leaf_h
        # Gentle smooth roll arch over top of stand, then strictly monotone outward + downward fall along alpha!
        arch_r = 0.005 * np.sin(np.pi * np.minimum(s_frac * 2.0, 1.0))
        arch_z = 0.004 * np.sin(np.pi * np.minimum(s_frac * 2.2, 1.0))
        r_out = np.maximum(r_cur[:, 0], target_r + extra_layer) + arch_r + dist_along * sin_a
        z_out = z_roll + arch_z - np.maximum(0.0, dist_along - 0.005) * cos_a
        # Blend smoothly from exact seated roll-seam at s_frac=0 to folded leaf at s_frac>=0.16
        w_fold = np.clip(s_frac / 0.16, 0.0, 1.0)
        target_pts = np.empty_like(pts)
        target_pts[:, 0] = neck_xy[0] + u_rad[:, 0] * r_out
        target_pts[:, 1] = neck_xy[1] + u_rad[:, 1] * r_out
        target_pts[:, 2] = z_out
        new_pts = pts * (1.0 - w_fold[:, None]) + target_pts * w_fold[:, None]
        obj.data.vertices.foreach_set("co", new_pts.astype(np.float32).ravel())
        obj.data.update()
        if cp in records:
            records[cp]["fingerprint"] = piece_mesh._digest(obj.data, cache=False)
        modified += 1
    if modified:
        scene[piece_mesh.SCENE_KEY] = piece_mesh._json(records)
        piece_mesh._record_cache.pop(scene.as_pointer(), None)
    return modified


def run_staged_dressing(
    scene,
    stages: list[list[str]] | None = None,
    *,
    settle_per_stage: int = 28,
    final_settle: int = 36,
    strengthen_outer: bool = False,
    auto_baste_open_front: bool = True,
    freeze_skip_border: bool = True,
    inner_hug_pa: float = 0.0,
    outer_push_pa: float = 0.0,
    unfreeze_final: bool = True,
    collar_two_step: dict | None = None,
    timeout_s: float = 240.0,
    actor: str = "agent",
) -> dict:
    """Execute guided inside-out staged freeze dressing from Stage 1 -> Stage K -> final unfrozen fine settle.

    Parameters
    ----------
    stages : list[list[str]] | None
        Explicit ordered list of piece-ID groups from innermost to outermost.
        When None, inferred automatically from `dressing_stage` (or `panel_layers`).
    freeze_skip_border : bool
        When True (default), keep bagging-seam border pieces that stitch directly to the next stage
        (e.g. facings, stand-liner, cuff-liner) unfrozen while freezing core interior lining obstacles.
    inner_hug_pa : float
        Optional temporary inward suction pressure (e.g. -3.5 Pa) applied to Stage 1 core inner pieces, auto-restored afterward.
    outer_push_pa : float
        Optional temporary outward pressure (e.g. +3.5 Pa) applied to newly activated Stage 2+ unstiffened outer pieces, auto-restored afterward.
    collar_two_step : dict | None
        Optional dict `{'stand_pieces': [...], 'collar_pieces': [...], 'final_bond': 'COLLAR_CUFF', 'settle': 24}`
        to settle the garment onto shoulders first, freeze seated collar stand, drape unbonded collar along fold_angle_deg, then re-apply bond.
    """
    doc = api.view(scene)
    all_pids = sorted(doc.get("pieces") or ())
    if not all_pids:
        raise ValueError("当前场景没有裁片，无法执行分步装衣。")

    if stages is None:
        inferred = infer_stages(doc)
        stage_groups = [entry["pieces"] for entry in inferred]
    else:
        seen = set()
        stage_groups = []
        for grp in stages:
            clean = [pid for pid in grp if pid in doc["pieces"] and pid not in seen]
            if clean:
                stage_groups.append(clean)
                seen.update(clean)
        leftover = [pid for pid in all_pids if pid not in seen]
        if leftover:
            stage_groups.append(leftover)

    t_total0 = perf_counter()
    stage_reports = []
    frozen_so_far: list[str] = []
    temp_baste_ids: list[str] = []
    strengthened_temp: list[str] = []
    temp_pressure_restore: dict[str, float] = {}

    try:
        # Ensure all managed piece meshes exist before stage manipulation
        api.prepare_for_simulation(scene, all_pids, actor=actor, push_undo=False)

        if len(stage_groups) > 1:
            activated_so_far: list[str] = []
            for idx, group in enumerate(stage_groups):
                activated_so_far = sorted(set(activated_so_far) | set(group))
                inactive = [pid for pid in all_pids if pid not in activated_so_far]
                api.toggle_deactivate(scene, activated_so_far, deactivated=False, actor=actor)
                if inactive:
                    api.toggle_deactivate(scene, inactive, deactivated=True, actor=actor)
                if frozen_so_far:
                    api.toggle_freeze(scene, frozen_so_far, frozen=True, actor=actor)

                # Open-front protection on isolated inner stages; auto-remove once outer front closure activates
                open_info = check_open_front_stage(scene, activated_so_far)
                added_now = []
                removed_now = []
                if auto_baste_open_front:
                    if open_info["open_front_detected"] and inactive:
                        if not temp_baste_ids:
                            added_now = apply_open_front_basting(scene, open_info, actor=actor)
                            temp_baste_ids.extend(added_now)
                    elif temp_baste_ids:
                        removed_now = clear_temp_basting(scene, actor=actor)
                        temp_baste_ids.clear()

                # Compute non-border interior pieces of this group relative to remaining later stages
                cur_doc = api.view(scene)
                later_set = set(inactive)
                border_now = _border_pieces_shared_with(cur_doc, group, later_set) if (freeze_skip_border and later_set) else set()
                core_group = [pid for pid in group if pid not in border_now] or list(group)

                # Optional temporary inward hug on Stage 1 core inner pieces or outward push on Stage 2+ unstiffened outer pieces
                temp_pressure_restore = {}
                if idx == 0 and abs(float(inner_hug_pa)) > 1e-6:
                    p_updates = {}
                    for pid in core_group:
                        if craft_state.piece_state(cur_doc, pid)["bond_preset"] == "NONE":
                            temp_pressure_restore[pid] = float(craft_state.piece_state(cur_doc, pid)["pressure_pa"])
                            p_updates[pid] = dict(pressure_pa=float(inner_hug_pa))
                    if p_updates:
                        api.set_piece_states(scene, p_updates, actor=actor)
                elif idx > 0 and abs(float(outer_push_pa)) > 1e-6:
                    p_updates = {}
                    for pid in group:
                        if craft_state.piece_state(cur_doc, pid)["bond_preset"] in ("NONE", "LIGHT"):
                            temp_pressure_restore[pid] = float(craft_state.piece_state(cur_doc, pid)["pressure_pa"])
                            p_updates[pid] = dict(pressure_pa=float(outer_push_pa))
                    if p_updates:
                        api.set_piece_states(scene, p_updates, actor=actor)

                # Optionally strengthen soft unstiffened newly-activated outer pieces during rough fall
                strengthened_temp = []
                if strengthen_outer and idx > 0:
                    cur_doc = api.view(scene)
                    strengthened_temp = [
                        pid for pid in group
                        if craft_state.piece_state(cur_doc, pid)["bond_preset"] == "NONE"
                    ]
                    if strengthened_temp:
                        api.toggle_strengthen(scene, strengthened_temp, strengthened=True, actor=actor)

                rev_stage, dt_s = _run_precise_sync(
                    scene,
                    settle_frames=settle_per_stage,
                    preset="fine",
                    assembly_seconds=0.6 if idx == 0 else 0.45,
                    until_still=False,
                    timeout_s=timeout_s,
                )
                capture_targets = group if idx < len(stage_groups) - 1 else activated_so_far
                copied = capture_review_pose(scene, rev_stage, piece_ids=capture_targets)

                if strengthened_temp:
                    api.toggle_strengthen(scene, strengthened_temp, strengthened=False, actor=actor)
                    strengthened_temp = []
                if temp_pressure_restore:
                    api.set_piece_states(scene, {p: dict(pressure_pa=v) for p, v in temp_pressure_restore.items()}, actor=actor)
                    temp_pressure_restore = {}

                # Freeze newly settled inner/middle core pieces before activating the next outer group
                frozen_this_stage = []
                if idx < len(stage_groups) - 1:
                    frozen_this_stage = list(core_group)
                    api.toggle_freeze(scene, frozen_this_stage, frozen=True, actor=actor)
                    frozen_so_far = sorted(set(frozen_so_far) | set(frozen_this_stage))

                stage_reports.append(dict(
                    stage=idx + 1,
                    newly_activated=list(group),
                    frozen_added=frozen_this_stage,
                    border_left_free=sorted(border_now),
                    frozen_obstacles=list(frozen_so_far),
                    open_front_detected=open_info["open_front_detected"],
                    open_front_reason=open_info["reason"],
                    temp_basting_added=added_now,
                    temp_basting_removed=removed_now,
                    captured_pieces=len(copied),
                    solve_s=round(dt_s, 2),
                ))

        # Clean up any remaining temporary basting & ensure all pieces are active before collar shaping / final settle
        if temp_baste_ids:
            clear_temp_basting(scene, actor=actor)
            temp_baste_ids.clear()
        api.toggle_deactivate(scene, all_pids, deactivated=False, actor=actor)

        # Optional Style3D two-step collar shaping: seat garment onto shoulders first if single-stage,
        # then freeze seated collar stand -> drape unbonded collar outward along fold_angle_deg -> restore COLLAR_CUFF bond
        collar_report = None
        if collar_two_step:
            stand_pids = [p for p in collar_two_step.get("stand_pieces", ()) if p in doc["pieces"]]
            collar_pids = [p for p in collar_two_step.get("collar_pieces", ()) if p in doc["pieces"]]
            final_bond = collar_two_step.get("final_bond", "COLLAR_CUFF")
            c_settle = int(collar_two_step.get("settle", 24))
            if stand_pids and collar_pids:
                pre_seat_s = 0.0
                if len(stage_groups) <= 1:
                    rev_seat, pre_seat_s = _run_precise_sync(
                        scene, settle_frames=settle_per_stage, preset="fine",
                        assembly_seconds=0.6, until_still=False, timeout_s=timeout_s,
                    )
                    capture_review_pose(scene, rev_seat, piece_ids=all_pids)
                api.toggle_freeze(scene, stand_pids, frozen=True, actor=actor)
                prefolded = 0
                if bool(collar_two_step.get("pre_fold", True)):
                    prefolded = _prefold_collar_over_stand(
                        scene,
                        stand_pids,
                        collar_pids,
                        clearance_mm=float(collar_two_step.get("clearance_mm", 4.5)),
                        fold_deg=float(collar_two_step.get("fold_deg", 152.0)),
                    )
                api.set_piece_states(scene, {p: dict(bond_preset="NONE") for p in collar_pids}, actor=actor)
                rev_c, dt_c = _run_precise_sync(
                    scene, settle_frames=c_settle, preset="fine", assembly_seconds=0.0, until_still=False, timeout_s=timeout_s,
                )
                capture_review_pose(scene, rev_c, piece_ids=all_pids)
                api.set_piece_states(scene, {p: dict(bond_preset=final_bond) for p in collar_pids}, actor=actor)
                api.toggle_freeze(scene, stand_pids, frozen=False, actor=actor)
                collar_report = dict(
                    stand_pieces=stand_pids, collar_pieces=collar_pids, final_bond=final_bond,
                    pre_fold_applied=prefolded, pre_seat_s=round(pre_seat_s, 2), solve_s=round(dt_c, 2),
                )

        if unfreeze_final and frozen_so_far:
            api.toggle_freeze(scene, frozen_so_far, frozen=False, actor=actor)

        # Final natural `fine` settle (P0-1 automatically decays panel_layers repulsion -> 0.0!)
        already_seated = (len(stage_groups) > 1) or (collar_report is not None)
        final_rev, dt_final = _run_precise_sync(
            scene,
            settle_frames=final_settle,
            preset="fine",
            assembly_seconds=0.0 if already_seated else 0.6,
            until_still=True,
            timeout_s=timeout_s,
        )
        final_receipt = json.loads(final_rev.get("gpw_precise_receipt", "{}"))
        summary = dict(
            stage_count=len(stage_groups),
            stages=stage_reports,
            collar_two_step=collar_report,
            final_settle_s=round(dt_final, 2),
            total_wall_s=round(perf_counter() - t_total0, 2),
            unfrozen_final=bool(unfreeze_final),
            layer_repulsion_zeroed_in_fine=bool(final_receipt.get("layer_repulsion_zeroed_in_fine", False)),
            final_seam_gaps=final_receipt.get("seam_gaps"),
            sew_first=final_receipt.get("sew_first"),
            stitch_groups=final_receipt.get("stitch_groups"),
            sew_frames_used=final_receipt.get("sew_frames_used", 0),
        )
        scene["gpw_staged_dressing_last"] = json.dumps(summary, ensure_ascii=False)
        return summary
    except BaseException:
        # Always clean up temporary basting / strengthen / pressure on failure so the user's pattern stays pristine
        if strengthened_temp:
            try:
                api.toggle_strengthen(scene, strengthened_temp, strengthened=False, actor=actor)
            except Exception:
                pass
        if temp_pressure_restore:
            try:
                api.set_piece_states(scene, {p: dict(pressure_pa=v) for p, v in temp_pressure_restore.items()}, actor=actor)
            except Exception:
                pass
        if temp_baste_ids:
            try:
                clear_temp_basting(scene, actor=actor)
            except Exception:
                pass
        raise
