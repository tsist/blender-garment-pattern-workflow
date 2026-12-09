"""Three-level honest garment diagnosis (confirmed / candidate / unchecked) with 2D-3D hotspot linkage & visual overlays.

Strictly separates:
  - confirmed_issues (red): proven body penetrations, open dressed seams, strict cloth-cloth piercings, fatal preflight errors.
  - candidate_issues (yellow): high principal stretch zones (> 25%), tight skin pinch / excess floating gaps, preflight warnings.
  - unchecked_items (gray): honest list of checks skipped in the current garment state (never claims clean when unchecked).
"""
from __future__ import annotations

import json
import tempfile
from time import perf_counter

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

from . import api, cloth_crossing, gpu_scene, piece_mesh, precise_tryon, preflight_audit, strain_inspection


DIAGNOSIS_KEY = "gpw_diagnosis_report_v1"
HEATMAP_ATTR = "gpw_stretch_heatmap"


def _cluster_hotspots(
    pts_3d: np.ndarray,
    severity_vals: np.ndarray,
    piece_ids: np.ndarray,
    piece_names: list[str],
    rest_xy_mm: np.ndarray,
    *,
    radius_m: float = 0.045,
    max_clusters: int = 8,
) -> list[dict]:
    """Greedy peak-first spatial clustering returning representative 3D + 2D hotspots."""
    if len(pts_3d) == 0:
        return []
    order = np.argsort(-severity_vals)
    used = np.zeros(len(pts_3d), dtype=bool)
    out = []
    r2 = radius_m * radius_m
    for idx in order.tolist():
        if used[idx]:
            continue
        p = pts_3d[idx]
        d2 = np.sum((pts_3d - p[None, :]) ** 2, axis=1)
        members = np.flatnonzero((~used) & (d2 <= r2))
        used[members] = True
        pid_i = int(piece_ids[idx])
        pname = piece_names[pid_i] if 0 <= pid_i < len(piece_names) else ""
        out.append(dict(
            piece=pname,
            vertex_count=int(len(members)),
            peak_value=round(float(severity_vals[idx]), 3),
            world_m=[round(float(v), 5) for v in p.tolist()],
            paper_mm=[round(float(rest_xy_mm[idx, 0]), 2), round(float(rest_xy_mm[idx, 1]), 2)],
        ))
        if len(out) >= max_clusters:
            break
    return out


def diagnose_garment(
    scene,
    *,
    target: str = "auto",
    check_cloth_crossings: bool = True,
    penetration_tol_mm: float = 0.5,
    stretch_warn_ratio: float = 1.25,
) -> dict:
    """Run unified 3-level honest diagnosis on placed or dressed garment and store JSON report on scene."""
    t0 = perf_counter()
    doc = api.view(scene)
    confirmed: list[dict] = []
    candidates: list[dict] = []
    unchecked: list[dict] = []

    # 1. Always run preflight audit on 2D/3D authoring state
    pf = preflight_audit.audit_garment_preflight(scene)
    for item in pf.get("seam_length_issues", []):
        rec = dict(
            level="confirmed" if item["severity"] == "ERROR" else "candidate",
            category="seam_length",
            piece=item.get("piece_a", ""),
            seam_id=item.get("seam_id", ""),
            message=item["message"],
        )
        (confirmed if item["severity"] == "ERROR" else candidates).append(rec)
    for item in pf.get("seam_twist_issues", []):
        rec = dict(
            level="confirmed" if item["severity"] == "ERROR" else "candidate",
            category="seam_twist" if item.get("kind") == "TWISTED" else "seam_far_gap",
            piece=item.get("piece_a", ""),
            seam_id=item.get("seam_id", ""),
            message=item["message"],
        )
        (confirmed if item["severity"] == "ERROR" else candidates).append(rec)
    for item in pf.get("lining_size_issues", []):
        rec = dict(
            level="confirmed" if item["severity"] == "ERROR" else "candidate",
            category="lining_sizing",
            piece=item.get("lining_piece", ""),
            message=item["message"],
        )
        (confirmed if item["severity"] == "ERROR" else candidates).append(rec)
    for item in pf.get("workflow_warnings", []):
        candidates.append(dict(
            level="candidate",
            category="workflow",
            piece=(item.get("pieces") or [""])[0],
            message=item["message"],
        ))

    # 2. Locate target geometry (dressed review cloth vs placed authoring meshes)
    static_rev = scene.get(precise_tryon.STATIC_RESULT)
    motion_rev = scene.get(precise_tryon.RESULT)
    use_review = None
    if target == "static":
        use_review = static_rev
    elif target == "motion":
        use_review = motion_rev
    elif target == "auto":
        use_review = static_rev or motion_rev

    source_kind = "placed"
    verts_3d = None
    tris = None
    rest_xy_mm = None
    piece_ids = None
    piece_names = sorted(doc.get("pieces", {}).keys())
    body_verts = None
    body_tris = None
    sa_idx = sa_w = sb_idx = sb_w = sseam = None
    seam_names = []

    with tempfile.TemporaryDirectory(prefix="gpw-diag-") as folder:
        try:
            info = gpu_scene.export_scene(scene, folder, backend="nedo", prepared_only=False)
            with np.load(info["geometry"], allow_pickle=False) as g:
                rest_xy_mm = np.asarray(g["rest_xy_m"], dtype=np.float64) * 1000.0
                tris = np.asarray(g["tri"], dtype=np.int32)
                piece_ids = np.asarray(g["piece_id"], dtype=np.int32)
                piece_names = [str(p) for p in g["piece_names"].tolist()]
                verts_3d = np.asarray(g["x0_m"], dtype=np.float64)
                body_verts = np.asarray(g["body_x_m"], dtype=np.float64)
                body_tris = np.asarray(g["body_tri"], dtype=np.int32)
                sa_idx, sa_w = np.asarray(g["station_a_idx"], dtype=np.int32), np.asarray(g["station_a_w"], dtype=np.float64)
                sb_idx, sb_w = np.asarray(g["station_b_idx"], dtype=np.int32), np.asarray(g["station_b_w"], dtype=np.float64)
                sseam = np.asarray(g["station_seam"], dtype=np.int32)
                seam_names = [str(s) for s in g["seam_names"].tolist()]
        except Exception as exc:
            unchecked.append(dict(category="geometry_export", reason=f"未能导出三维几何网格进行深度检测：{exc}"))

    if use_review is not None and verts_3d is not None:
        cloth_ob = next((o for o in use_review.objects if o.type == "MESH" and o.name.startswith("精算布面")), None)
        body_ob = next((o for o in use_review.objects if o.type == "MESH" and (o.name.startswith("静立人台") or o.name.startswith("动作人台"))), None)
        if cloth_ob is not None:
            sk = cloth_ob.data.shape_keys
            if sk is not None and len(sk.key_blocks) > 0 and len(sk.key_blocks[-1].data) == len(verts_3d):
                co = np.empty(len(verts_3d) * 3, dtype=np.float32)
                sk.key_blocks[-1].data.foreach_get("co", co)
                mw = np.asarray(cloth_ob.matrix_world, dtype=np.float64)
                verts_3d = co.reshape(-1, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
                source_kind = "dressed_static" if use_review == static_rev else "dressed_motion"
            elif len(cloth_ob.data.vertices) == len(verts_3d):
                co = np.empty(len(verts_3d) * 3, dtype=np.float32)
                cloth_ob.data.vertices.foreach_get("co", co)
                mw = np.asarray(cloth_ob.matrix_world, dtype=np.float64)
                verts_3d = co.reshape(-1, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
                source_kind = "dressed_static" if use_review == static_rev else "dressed_motion"
        if body_ob is not None and len(body_ob.data.vertices) > 0:
            sk_b = body_ob.data.shape_keys
            if sk_b is not None and len(sk_b.key_blocks) > 0:
                bco = np.empty(len(sk_b.key_blocks[-1].data) * 3, dtype=np.float32)
                sk_b.key_blocks[-1].data.foreach_get("co", bco)
            else:
                bco = np.empty(len(body_ob.data.vertices) * 3, dtype=np.float32)
                body_ob.data.vertices.foreach_get("co", bco)
            mw_b = np.asarray(body_ob.matrix_world, dtype=np.float64)
            body_verts = bco.reshape(-1, 3).astype(np.float64) @ mw_b[:3, :3].T + mw_b[:3, 3]
            body_ob.data.calc_loop_triangles()
            body_tris = np.array([list(lt.vertices) for lt in body_ob.data.loop_triangles], dtype=np.int32)

    if source_kind == "placed":
        unchecked.append(dict(
            category="dressed_state",
            reason="当前尚未生成静立试穿审样，以下三维检测针对起摆形态；成衣垂坠穿体与贴体松量需在试穿后复查。",
        ))
    if motion_rev is None:
        unchecked.append(dict(
            category="motion_dynamics",
            reason="尚未运行骨骼动作试穿，未检测抬臂/转身等高速动作下的动态穿插。",
        ))

    metrics: dict = {"source_kind": source_kind}

    # 3. Body penetration & skin clearance check
    if verts_3d is not None and body_verts is not None and len(body_verts) > 0 and len(body_tris) > 0:
        bvh = BVHTree.FromPolygons(body_verts.tolist(), body_tris.tolist(), all_triangles=True)
        fn = np.cross(body_verts[body_tris[:, 1]] - body_verts[body_tris[:, 0]],
                      body_verts[body_tris[:, 2]] - body_verts[body_tris[:, 0]])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        sdist_mm = np.empty(len(verts_3d), dtype=np.float64)
        for i, p in enumerate(verts_3d):
            loc, _, fi, dist = bvh.find_nearest(Vector(p))
            if loc is None:
                sdist_mm[i] = 100.0
                continue
            v = p - np.asarray(loc, dtype=np.float64)
            sdist_mm[i] = (dist if float(np.dot(v, fn[int(fi)])) >= 0.0 else -dist) * 1000.0

        pen_mask = sdist_mm < -float(penetration_tol_mm)
        pinch_mask = (~pen_mask) & (sdist_mm < 0.8) & (sdist_mm >= -float(penetration_tol_mm))
        metrics["body_inside_count"] = int(np.count_nonzero(pen_mask))
        metrics["min_sdist_mm"] = round(float(sdist_mm.min()), 3)
        metrics["med_gap_mm"] = round(float(np.median(sdist_mm)), 3)

        if np.any(pen_mask):
            spots = _cluster_hotspots(
                verts_3d[pen_mask], -sdist_mm[pen_mask], piece_ids[pen_mask], piece_names, rest_xy_mm[pen_mask]
            )
            for sp in spots:
                confirmed.append(dict(
                    level="confirmed",
                    category="body_penetration",
                    piece=sp["piece"],
                    depth_mm=sp["peak_value"],
                    vertex_count=sp["vertex_count"],
                    world_m=sp["world_m"],
                    paper_mm=sp["paper_mm"],
                    message=f"裁片「{sp['piece']}」穿入人台 {sp['peak_value']:.2f} mm（局部 {sp['vertex_count']} 点）",
                ))
        if source_kind != "placed" and np.count_nonzero(pinch_mask) >= 12:
            spots = _cluster_hotspots(
                verts_3d[pinch_mask], 1.0 - sdist_mm[pinch_mask], piece_ids[pinch_mask], piece_names, rest_xy_mm[pinch_mask],
                max_clusters=3,
            )
            for sp in spots:
                candidates.append(dict(
                    level="candidate",
                    category="tight_skin_clearance",
                    piece=sp["piece"],
                    vertex_count=sp["vertex_count"],
                    world_m=sp["world_m"],
                    paper_mm=sp["paper_mm"],
                    message=f"裁片「{sp['piece']}」紧贴皮肤（间隙 < 0.8 mm，局部 {sp['vertex_count']} 点），动作中可能擦穿",
                ))
    else:
        unchecked.append(dict(category="body_penetration", reason="场景缺少人台碰撞网格，未检测布面与人台穿插。"))

    # 4. Dressed seam closure check
    if source_kind != "placed" and verts_3d is not None and sa_idx is not None and len(sa_idx) > 0:
        pa = (sa_w[:, :, None] * verts_3d[sa_idx]).sum(axis=1)
        pb = (sb_w[:, :, None] * verts_3d[sb_idx]).sum(axis=1)
        gaps_mm = np.linalg.norm(pa - pb, axis=1) * 1000.0
        metrics["seam_med_mm"] = round(float(np.median(gaps_mm)), 3)
        metrics["seam_max_mm"] = round(float(np.max(gaps_mm)), 3)
        open_mask = gaps_mm > 4.0
        if np.any(open_mask):
            for si in np.unique(sseam[open_mask]).tolist():
                sm = (sseam == si) & open_mask
                peak_i = int(np.flatnonzero(sm)[np.argmax(gaps_mm[sm])])
                p_world = 0.5 * (pa[peak_i] + pb[peak_i])
                v_a = int(sa_idx[peak_i, 0])
                pname = piece_names[int(piece_ids[v_a])]
                confirmed.append(dict(
                    level="confirmed",
                    category="open_seam",
                    piece=pname,
                    seam_id=seam_names[si],
                    gap_mm=round(float(gaps_mm[peak_i]), 2),
                    world_m=[round(float(v), 5) for v in p_world.tolist()],
                    paper_mm=[round(float(rest_xy_mm[v_a, 0]), 2), round(float(rest_xy_mm[v_a, 1]), 2)],
                    message=f"缝边「{seam_names[si]}」未完全合拢（最大缝隙 {gaps_mm[peak_i]:.1f} mm）",
                ))

    # 5. Principal membrane stretch check (using existing strain_inspection.Chart)
    if verts_3d is not None and tris is not None and len(tris) > 0:
        chart = strain_inspection.Chart(rest_xy_mm, tris)
        reading = chart.measure(verts_3d)
        valid_s = reading.stretch[np.isfinite(reading.stretch)]
        metrics["stretch_p95"] = round(float(np.percentile(valid_s, 95)), 3) if len(valid_s) else 1.0
        metrics["stretch_max"] = round(float(np.max(valid_s)), 3) if len(valid_s) else 1.0
        metrics["over_20pct_area_pct"] = round(100.0 * reading.over_mm2 / max(reading.area_mm2, 1e-6), 2)
        hi_faces = np.flatnonzero(np.isfinite(reading.stretch) & (reading.stretch > float(stretch_warn_ratio)))
        if len(hi_faces) >= 6:
            f_centers = verts_3d[tris[hi_faces]].mean(axis=1)
            f_rest = rest_xy_mm[tris[hi_faces]].mean(axis=1)
            f_pids = piece_ids[tris[hi_faces, 0]]
            spots = _cluster_hotspots(
                f_centers, (reading.stretch[hi_faces] - 1.0) * 100.0, f_pids, piece_names, f_rest, max_clusters=5
            )
            for sp in spots:
                candidates.append(dict(
                    level="candidate",
                    category="high_stretch",
                    piece=sp["piece"],
                    stretch_pct=sp["peak_value"],
                    face_count=sp["vertex_count"],
                    world_m=sp["world_m"],
                    paper_mm=sp["paper_mm"],
                    message=f"裁片「{sp['piece']}」存在高拉伸区（+{sp['peak_value']:.1f}%，约 {sp['vertex_count']} 面）",
                ))

    # 6. Strict cloth-cloth piercing check (excluding shared vertices & direct stitched edges)
    if check_cloth_crossings and verts_3d is not None and tris is not None and len(tris) > 0:
        bvh_c = BVHTree.FromPolygons(verts_3d.tolist(), tris.tolist(), all_triangles=True)
        raw_pairs = bvh_c.overlap(bvh_c)
        # Collect stitched vertex + 1-ring neighbor adjacency for accurate seam-junction exemption
        st_verts: set[int] = set()
        if sa_idx is not None and len(sa_idx) > 0:
            st_verts.update(sa_idx.ravel().tolist())
            st_verts.update(sb_idx.ravel().tolist())
        # Expand 1 mesh ring around stitched seam vertices so seam folds/tucks never false-alarm as crossings
        near_seam = set(st_verts)
        if st_verts:
            for t in tris.tolist():
                if (t[0] in st_verts) or (t[1] in st_verts) or (t[2] in st_verts):
                    near_seam.update(t)
        cand_pairs = []
        for fa, fb in raw_pairs:
            if fa >= fb:
                continue
            ta, tb = tris[fa], tris[fb]
            if (ta[0] == tb[0] or ta[0] == tb[1] or ta[0] == tb[2]
                    or ta[1] == tb[0] or ta[1] == tb[1] or ta[1] == tb[2]
                    or ta[2] == tb[0] or ta[2] == tb[1] or ta[2] == tb[2]):
                continue
            # Skip seam-joined / 1-ring seam-ridge faces (their contact is handled by seam exclusion)
            if (int(ta[0]) in near_seam or int(ta[1]) in near_seam or int(ta[2]) in near_seam) and (
                int(tb[0]) in near_seam or int(tb[1]) in near_seam or int(tb[2]) in near_seam
            ):
                continue
            cand_pairs.append((fa, fb))
            if len(cand_pairs) >= 12000:
                break
        pierce_hits = []
        if cand_pairs:
            cp = np.asarray(cand_pairs, dtype=np.int32)
            a_pts = verts_3d[tris[cp[:, 0]]]
            b_pts = verts_3d[tris[cp[:, 1]]]
            hit_mask = cloth_crossing._pierced(a_pts, b_pts) | cloth_crossing._pierced(b_pts, a_pts)
            pierce_hits = cp[hit_mask]
        metrics["cloth_piercing_pairs"] = int(len(pierce_hits))
        if len(pierce_hits) > 0:
            hc = 0.5 * (verts_3d[tris[pierce_hits[:, 0]]].mean(axis=1) + verts_3d[tris[pierce_hits[:, 1]]].mean(axis=1))
            hr = rest_xy_mm[tris[pierce_hits[:, 0]]].mean(axis=1)
            hp = piece_ids[tris[pierce_hits[:, 0], 0]]
            spots = _cluster_hotspots(hc, np.ones(len(hc)), hp, piece_names, hr, max_clusters=5)
            for sp in spots:
                confirmed.append(dict(
                    level="confirmed",
                    category="cloth_crossing",
                    piece=sp["piece"],
                    pair_count=sp["vertex_count"],
                    world_m=sp["world_m"],
                    paper_mm=sp["paper_mm"],
                    message=f"裁片「{sp['piece']}」检测到布料自穿/互穿（局部 {sp['vertex_count']} 处三角穿刺）",
                ))
    elif not check_cloth_crossings:
        unchecked.append(dict(category="cloth_crossing", reason="本次调用关闭了布间穿刺扫查（check_cloth_crossings=False）。"))

    elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)
    status = "RED" if confirmed else ("YELLOW" if candidates else "GREEN")
    report = dict(
        status=status,
        source_kind=source_kind,
        elapsed_ms=elapsed_ms,
        confirmed_issues=confirmed,
        candidate_issues=candidates,
        unchecked_items=unchecked,
        metrics=metrics,
        summary=(
            f"三级诊断完成（{elapsed_ms:.0f} ms）："
            f"确认问题 {len(confirmed)} 项 · 候选提醒 {len(candidates)} 项 · 未检项 {len(unchecked)} 项"
        ),
    )
    scene[DIAGNOSIS_KEY] = json.dumps(report, ensure_ascii=False)
    return report


def latest_report(scene) -> dict | None:
    raw = scene.get(DIAGNOSIS_KEY)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def apply_stretch_heatmap(scene, *, enable: bool = True) -> dict:
    """Bake per-face principal stretch bands onto a color attribute on the review cloth for 3D heatmap overlay."""
    rev = scene.get(precise_tryon.STATIC_RESULT) or scene.get(precise_tryon.RESULT)
    if rev is None:
        raise ValueError("尚未生成试穿审样场景，请先完成静立试穿再查看 3D 拉伸热力图。")
    cloth = next((o for o in rev.objects if o.type == "MESH" and o.name.startswith("精算布面")), None)
    if cloth is None:
        raise ValueError("审样场景中找不到「精算布面」。")
    mesh = cloth.data
    if not enable:
        if HEATMAP_ATTR in mesh.color_attributes:
            mesh.color_attributes.remove(mesh.color_attributes[HEATMAP_ATTR])
        return {"enabled": False, "object": cloth.name}

    with tempfile.TemporaryDirectory(prefix="gpw-heat-") as folder:
        info = gpu_scene.export_scene(scene, folder, backend="nedo", prepared_only=False)
        with np.load(info["geometry"], allow_pickle=False) as g:
            rest_mm = np.asarray(g["rest_xy_m"], dtype=np.float64) * 1000.0
            tris = np.asarray(g["tri"], dtype=np.int32)
    sk = cloth.data.shape_keys
    if sk is not None and len(sk.key_blocks) > 0:
        co = np.empty(len(sk.key_blocks[-1].data) * 3, dtype=np.float32)
        sk.key_blocks[-1].data.foreach_get("co", co)
    else:
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
    pts = co.reshape(-1, 3).astype(np.float64)
    if len(pts) != len(rest_mm):
        raise ValueError("审样布面顶点数与当前纸样不一致，请重新静立试穿。")
    reading = strain_inspection.Chart(rest_mm, tris).measure(pts)

    if HEATMAP_ATTR in mesh.color_attributes:
        attr = mesh.color_attributes[HEATMAP_ATTR]
    else:
        attr = mesh.color_attributes.new(name=HEATMAP_ATTR, type="BYTE_COLOR", domain="CORNER")
    palette = np.array([rgba for _, rgba in strain_inspection.BANDS], dtype=np.float32)
    poly_colors = palette[reading.bands]
    n_loops = len(mesh.loops)
    # Each polygon is a triangle in our managed simulation mesh (3 corners per face)
    if len(poly_colors) * 3 == n_loops:
        corner_rgba = np.repeat(poly_colors, 3, axis=0)
    else:
        corner_rgba = np.ones((n_loops, 4), dtype=np.float32)
        for pi, poly in enumerate(mesh.polygons):
            c = poly_colors[min(pi, len(poly_colors) - 1)]
            for li in poly.loop_indices:
                corner_rgba[li] = c
    attr.data.foreach_set("color", corner_rgba.ravel())
    mesh.color_attributes.active_color = attr
    mesh.color_attributes.render_color_index = mesh.color_attributes.find(HEATMAP_ATTR)

    # Switch 3D viewport shading in review window to show ATTRIBUTE colors when in GUI
    if not bpy.app.background:
        for win in bpy.context.window_manager.windows:
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    for space in area.spaces:
                        if space.type == "VIEW_3D":
                            space.shading.color_type = "ATTRIBUTE"
    return {
        "enabled": True,
        "object": cloth.name,
        "attribute": HEATMAP_ATTR,
        "over_20pct_area": strain_inspection.percent(reading.over_mm2, reading.area_mm2),
    }


def _resolve_source_scene(scene):
    src = scene.get(precise_tryon.SOURCE)
    return src if isinstance(src, bpy.types.Scene) else scene


class GPW_OT_diagnose_garment(bpy.types.Operator):
    bl_idname = "gpw.diagnose_garment"
    bl_label = "运行三级成衣诊断"
    bl_description = "区分确认问题（红）、候选提醒（黄）与未检项（灰），支持点击热点联动定位到 2D 与 3D"

    def execute(self, context):
        try:
            rep = diagnose_garment(_resolve_source_scene(context.scene))
            self.report({"INFO"}, rep["summary"])
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_focus_diagnosis_hotspot(bpy.types.Operator):
    bl_idname = "gpw.focus_diagnosis_hotspot"
    bl_label = "定位诊断热点"
    bl_description = "把 3D 游标与 2D 活动裁片同步切换到该问题点的准确位置"
    issue_level: bpy.props.EnumProperty(items=(("confirmed", "确认", ""), ("candidate", "候选", "")), default="confirmed")
    issue_index: bpy.props.IntProperty(default=0, min=0)

    def execute(self, context):
        scene = _resolve_source_scene(context.scene)
        rep = latest_report(scene)
        if not rep:
            self.report({"WARNING"}, "请先运行三级成衣诊断。")
            return {"CANCELLED"}
        items = rep.get("confirmed_issues" if self.issue_level == "confirmed" else "candidate_issues") or []
        if not (0 <= self.issue_index < len(items)):
            self.report({"WARNING"}, "诊断条目已更新，请重新运行诊断。")
            return {"CANCELLED"}
        item = items[self.issue_index]
        piece = item.get("piece")
        if piece and piece in api.view(scene).get("pieces", {}):
            scene.gpw_ui.active_id = piece
        w = item.get("world_m")
        if isinstance(w, list) and len(w) == 3:
            scene.cursor.location = Vector(w)
            rev = scene.get(precise_tryon.STATIC_RESULT) or scene.get(precise_tryon.RESULT)
            if rev is not None:
                rev.cursor.location = Vector(w)
        self.report({"INFO"}, f"已定位：{item.get('message', '')}")
        return {"FINISHED"}


class GPW_OT_toggle_stretch_heatmap(bpy.types.Operator):
    bl_idname = "gpw.toggle_stretch_heatmap"
    bl_label = "3D 拉伸热力图"
    bl_description = "在试穿成衣表面烘焙并切换主拉伸倍率热力图显示"
    enable: bpy.props.BoolProperty(default=True, options={"SKIP_SAVE"})

    def execute(self, context):
        try:
            res = apply_stretch_heatmap(_resolve_source_scene(context.scene), enable=bool(self.enable))
            msg = f"已开启拉伸热力图（>20% 面积占比 {res.get('over_20pct_area', '')}）" if res["enabled"] else "已关闭拉伸热力图"
            self.report({"INFO"}, msg)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_toggle_face_orientation(bpy.types.Operator):
    bl_idname = "gpw.toggle_face_orientation"
    bl_label = "正反面视图"
    bl_description = "切换 3D 视口的面朝向着色（蓝=正面、红=反面），便于核查裁片与折边法向"

    def execute(self, context):
        toggled = None
        for win in context.window_manager.windows:
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    for space in area.spaces:
                        if space.type == "VIEW_3D":
                            if toggled is None:
                                toggled = not space.overlay.show_face_orientation
                            space.overlay.show_face_orientation = toggled
        self.report({"INFO"}, "已开启正反面法向视图" if toggled else "已关闭正反面法向视图")
        return {"FINISHED"}


def draw_diagnosis_card(layout, context):
    from . import ui_chrome
    scene = _resolve_source_scene(context.scene)
    rep = latest_report(scene)
    card = layout.box()
    badge = "未诊断"
    if rep:
        badge = f"红 {len(rep['confirmed_issues'])} · 黄 {len(rep['candidate_issues'])}"
    ui_chrome.draw_card_header(card, "三级诚实诊断与视口叠加", icon="VIEWZOOM", badge=badge)
    row = card.row(align=True)
    row.scale_y = 1.2
    row.operator("gpw.diagnose_garment", text="运行三级诊断", icon="CHECKMARK")
    ov = card.row(align=True)
    ov.operator("gpw.toggle_stretch_heatmap", text="拉伸热力图", icon="COLOR").enable = True
    ov.operator("gpw.toggle_face_orientation", text="正反面视图", icon="NORMALS_FACE")
    if rep:
        for idx, item in enumerate(rep.get("confirmed_issues", [])[:4]):
            r = card.row(align=True)
            r.alert = True
            op = r.operator("gpw.focus_diagnosis_hotspot", text=item["message"][:34], icon="ERROR")
            op.issue_level = "confirmed"
            op.issue_index = idx
        for idx, item in enumerate(rep.get("candidate_issues", [])[:3]):
            r = card.row(align=True)
            op = r.operator("gpw.focus_diagnosis_hotspot", text=item["message"][:34], icon="INFO")
            op.issue_level = "candidate"
            op.issue_index = idx
        if rep.get("unchecked_items"):
            col = card.column(align=True)
            col.label(text=f"未检项（{len(rep['unchecked_items'])}）：{rep['unchecked_items'][0]['reason'][:28]}", icon="QUESTION")


_CLASSES = (
    GPW_OT_diagnose_garment,
    GPW_OT_focus_diagnosis_hotspot,
    GPW_OT_toggle_stretch_heatmap,
    GPW_OT_toggle_face_orientation,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
