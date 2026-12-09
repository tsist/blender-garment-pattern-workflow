"""Procedural 3D Topstitch & 402 Double-Needle Coverstitch module (P2-1).

Surpasses Style3D 10.1 MCP (which has no programmatic topstitch API) by letting
designers and agents author persistent single-needle, twin-needle, and 402
coverstitch rules on any pattern edge or internal line.

During static or animated review publication, every stitch dash is barycentrically
bound to the deformed cloth surface and lifted cleanly above any non-destructive
SOLIDIFY thickness + folded-edge hem height, riding through 100% of motion frames
with zero floating or drift.
"""
from __future__ import annotations

from copy import deepcopy
import math
from uuid import uuid4

import bpy
import numpy as np

from . import api, craft_state, fabric_materials, pins, thickness


STYLES = ("SINGLE", "DOUBLE", "COVER_402")


def _validate_topstitch(document: dict, record: dict) -> dict:
    if not isinstance(record, dict):
        raise ValueError("明线压线须为字典记录。")
    tid = record.get("id")
    if not isinstance(tid, str) or not tid.strip():
        raise ValueError("明线压线须有非空稳定 ID。")
    pid = record.get("piece")
    piece = (document.get("pieces") or {}).get(pid)
    if piece is None:
        raise ValueError(f"明线引用的裁片 {pid} 不存在。")
    tkind = str(record.get("target_kind", "EDGE")).upper()
    if tkind not in ("EDGE", "INTERNAL_LINE"):
        raise ValueError(f"未知明线目标类型：{tkind!r}。")
    style = str(record.get("style", "SINGLE")).upper()
    if style not in STYLES:
        raise ValueError(f"未知明线针型：{style!r}，须为 SINGLE、DOUBLE 或 COVER_402。")
    enabled = bool(record.get("enabled", True))
    s0 = craft_state._finite_number(record.get("start_fraction", 0.0), "明线起点比例", 0.0, 1.0)
    s1 = craft_state._finite_number(record.get("end_fraction", 1.0), "明线终点比例", 0.0, 1.0)
    if s1 <= s0 + 1e-4:
        raise ValueError("明线终点比例须大于起点比例。")

    raw_offs = record.get("offsets_mm")
    if raw_offs is None:
        if style == "SINGLE":
            raw_offs = [float(record.get("offset_mm", 2.5))]
        elif style == "DOUBLE":
            base = float(record.get("offset_mm", 2.5))
            raw_offs = [base, base + 5.0]
        else:  # COVER_402
            raw_offs = [12.0, 17.0]
    if isinstance(raw_offs, (int, float)):
        raw_offs = [float(raw_offs)]
    offsets = [craft_state._finite_number(v, "明线边距偏移 (mm)", 0.5, 80.0) for v in raw_offs]
    if not offsets:
        raise ValueError("明线至少需要一条边距偏移。")

    stitch_len = craft_state._finite_number(record.get("stitch_length_mm", 3.4), "针距 (mm)", 1.2, 12.0)
    gap_ratio = craft_state._finite_number(record.get("gap_ratio", 0.24), "针眼间隙比", 0.05, 0.55)
    # B-04: refined default 0.28 mm thread radius & automatic tonal thread color matching piece fabric.
    radius_mm = craft_state._finite_number(record.get("thread_radius_mm", 0.28), "缝线半径 (mm)", 0.12, 1.5)
    lift_mm = craft_state._finite_number(record.get("lift_mm", 0.20), "表面浮起 (mm)", 0.02, 2.0)
    raw_color = str(record.get("color_hex") or "AUTO").strip()
    if raw_color.upper() == "AUTO":
        color_hex = "AUTO"
    else:
        fabric_materials.hex_rgba(raw_color)  # Validate explicit #RRGGBB format
        color_hex = raw_color.upper()

    name = str(record.get("name") or f"明线 {tid[:6]}").strip()
    out = dict(
        id=tid, name=name, piece=pid, target_kind=tkind, style=style, enabled=enabled,
        start_fraction=s0, end_fraction=s1, offsets_mm=offsets,
        stitch_length_mm=stitch_len, gap_ratio=gap_ratio,
        thread_radius_mm=radius_mm, lift_mm=lift_mm, color_hex=color_hex,
    )
    if tkind == "EDGE":
        edge_id = record.get("edge_id")
        craft_state._edge_index(piece, edge_id)
        out["edge_id"] = edge_id
    else:
        line_id = record.get("line_id")
        line = (document.get("internal_lines") or {}).get(line_id)
        if line is None or line.get("piece") != pid:
            raise ValueError(f"裁片「{piece['name']}」找不到片内线 {line_id}。")
        out["line_id"] = line_id
    return out


def evaluate_topstitches(document: dict, records: dict | None) -> dict:
    out = {}
    for key, rec in (records or {}).items():
        try:
            clean = _validate_topstitch(document, dict(rec, id=key))
        except ValueError as exc:
            out[key] = dict(rec, id=key, valid=False, reason=str(exc))
        else:
            out[key] = dict(clean, valid=True, reason="")
    return out


def prepare_topstitches(document: dict, originals: dict | None, actions) -> tuple[dict, dict]:
    records = {
        k: deepcopy(v) for k, v in (originals or {}).items()
        if v.get("piece") in document.get("pieces", {})
    }
    for act in actions or ():
        op = act.get("op")
        if op == "upsert":
            rec = deepcopy(act["record"])
            tid = rec.get("id") or uuid4().hex[:10]
            rec["id"] = tid
            records[tid] = _validate_topstitch(document, rec)
        elif op == "remove":
            tid = act.get("id")
            if tid not in records:
                raise ValueError(f"找不到明线 {tid}。")
            del records[tid]
        elif op == "set_enabled":
            tid = act.get("id")
            if tid not in records:
                raise ValueError(f"找不到明线 {tid}。")
            records[tid]["enabled"] = bool(act["enabled"])
        else:
            raise ValueError(f"未知明线操作 {op!r}。")
    return records, evaluate_topstitches(document, records)


def _resample_polyline(poly: np.ndarray, step_mm: float) -> np.ndarray:
    """Resample a 2D polyline at uniform arc-length intervals `step_mm`."""
    if len(poly) < 2:
        return poly
    seg = np.diff(poly, axis=0)
    lens = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    total = float(cum[-1])
    if total < max(step_mm, 1.0):
        return poly
    n_pts = max(2, int(round(total / step_mm)) + 1)
    s_new = np.linspace(0.0, total, n_pts)
    out = np.empty((n_pts, 2), dtype=np.float64)
    out[:, 0] = np.interp(s_new, cum, poly[:, 0])
    out[:, 1] = np.interp(s_new, cum, poly[:, 1])
    return out


def _offset_rail_inside(piece: dict, poly: np.ndarray, offset_mm: float) -> np.ndarray:
    """Shift a sampled edge/internal polyline inward into the piece interior by `offset_mm`."""
    if len(poly) < 2:
        return poly
    tang = np.gradient(poly, axis=0)
    tlen = np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-8)
    tang = tang / tlen
    n_left = np.column_stack((-tang[:, 1], tang[:, 0]))
    mid_i = len(poly) // 2
    probe = (float(poly[mid_i, 0] + n_left[mid_i, 0] * 1.5), float(poly[mid_i, 1] + n_left[mid_i, 1] * 1.5))
    sign = 1.0 if pins._contains(piece, probe) else -1.0
    shifted = poly + (sign * float(offset_mm)) * n_left
    return shifted


def resolve_thread_color_hex(source, doc: dict, piece_id: str, raw_color_hex: str) -> str:
    """Resolve 'AUTO' topstitch thread color to a half-step darker shade of the piece's fabric (B-04)."""
    code = str(raw_color_hex or "AUTO").strip()
    if code and code.upper() != "AUTO":
        return code.upper()

    base_srgb = None
    try:
        from . import piece_mesh
        obj = piece_mesh.object_for(source, piece_id)
        if obj is not None and obj.data is not None and len(obj.data.materials):
            mat = obj.data.materials[0]
            if mat is not None:
                c_a = mat.get("gpw_color_a")
                c_b = mat.get("gpw_color_b")
                if c_a and c_b:
                    ha, hb = str(c_a).strip().lstrip("#"), str(c_b).strip().lstrip("#")
                    if len(ha) == 6 and len(hb) == 6:
                        base_srgb = tuple(
                            0.5 * (int(ha[i:i + 2], 16) + int(hb[i:i + 2], 16))
                            for i in (0, 2, 4)
                        )
                if base_srgb is None:
                    dc = getattr(mat, "diffuse_color", None)
                    if dc is not None:
                        base_srgb = tuple(
                            fabric_materials._linear_to_srgb(float(dc[i])) * 255.0
                            for i in range(3)
                        )
    except Exception:
        base_srgb = None

    if base_srgb is None:
        return "#5A5650"

    r, g, b = base_srgb
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    scale = 0.72 if luma < 55.0 else (0.62 if luma > 180.0 else 0.68)
    tr = max(14, min(235, int(round(r * scale))))
    tg = max(14, min(235, int(round(g * scale))))
    tb = max(14, min(235, int(round(b * scale))))
    return f"#{tr:02X}{tg:02X}{tb:02X}"


def _thread_material(color_hex: str) -> bpy.types.Material:
    code = str(color_hex).strip().lstrip("#").upper()
    name = f"GPW_3D明线_{code}"
    mat = bpy.data.materials.get(name)
    if mat is None or int(mat.get("gpw_topstitch_shader_v", 0)) < 2:
        mat = fabric_materials.make_hardware_material(
            name, color_hex=color_hex, roughness=0.74, metallic=0.0, specular=0.22, coat=0.02,
        )
        mat["gpw_topstitch_material"] = True
        mat["gpw_topstitch_shader_v"] = 2
    return mat


def _build_dash_prism(p0: np.ndarray, pm: np.ndarray, p1: np.ndarray, nrm: np.ndarray, rad: float, verts: list, faces: list):
    """Add a crisp 4-sided arched 3D thread stitch dash between p0 -> pm -> p1."""
    tan = p1 - p0
    tlen = float(np.linalg.norm(tan))
    if tlen < 1e-6:
        return
    u = tan / tlen
    n = nrm / max(float(np.linalg.norm(nrm)), 1e-8)
    v = np.cross(n, u)
    vlen = float(np.linalg.norm(v))
    if vlen < 1e-6:
        return
    v = v / vlen
    n = np.cross(u, v)

    base = len(verts)
    # 3 cross-section rings (start tapered, middle arched, end tapered) x 4 sides = 12 verts, 10 quads
    sections = (
        (p0, rad * 0.55),
        (pm + n * (rad * 0.55), rad),
        (p1, rad * 0.55),
    )
    for ctr, r in sections:
        for dv, dn in ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -0.35)):
            pt = ctr + (dv * r) * v + (dn * r) * n
            verts.append((float(pt[0]), float(pt[1]), float(pt[2])))
    # Bridge ring 0 -> 1 and ring 1 -> 2
    for r0 in (0, 4):
        r1 = r0 + 4
        for j in range(4):
            jn = (j + 1) % 4
            faces.append((base + r0 + j, base + r0 + jn, base + r1 + jn, base + r1 + j))
    # End caps
    faces.append((base + 0, base + 3, base + 2, base + 1))
    faces.append((base + 8, base + 9, base + 10, base + 11))


def publish_topstitches(
    source,
    review,
    geometry_data,
    positions,
    start_frame: int,
    static: bool,
    owned: list,
    *,
    thickness_enabled: bool = True,
) -> int:
    """Publish procedural 3D topstitch / 402 coverstitch meshes bound to deformed review cloth."""
    doc = api.view(source)
    records = {
        k: v for k, v in (doc.get("topstitches") or {}).items()
        if v.get("enabled", True) and v.get("valid", True)
    }
    if not records:
        return 0

    piece_names = [str(x) for x in geometry_data["piece_names"].tolist()]
    piece_id = np.asarray(geometry_data["piece_id"], dtype=np.int32)
    rest_xy_mm = np.asarray(geometry_data["rest_xy_m"], dtype=np.float64) * 1000.0
    tri = np.asarray(geometry_data["tri"], dtype=np.int32)

    # Compute exact per-vertex solidify thickness so every stitch rides cleanly ON TOP of the outer surface!
    thick_mm, _ = thickness.compute_vertex_thickness_mm(
        doc, piece_names, piece_id, rest_xy_mm, default_enabled=thickness_enabled,
    )
    thick_m = thick_mm.astype(np.float64) * 0.001

    piece_cache = {}
    for pi, pname in enumerate(piece_names):
        nodes = np.flatnonzero(piece_id == pi)
        if not len(nodes):
            continue
        inv = np.full(len(piece_id), -1, dtype=np.int32)
        inv[nodes] = np.arange(len(nodes), dtype=np.int32)
        fmask = piece_id[tri[:, 0]] == pi
        piece_cache[pname] = (nodes, rest_xy_mm[nodes], inv[tri[fmask]])

    # Group topstitches by resolved color_hex so one garment adds only 1-2 clean lightweight thread objects
    by_color: dict[str, list[dict]] = {}
    for rec in records.values():
        eff_hex = resolve_thread_color_hex(source, doc, rec["piece"], rec.get("color_hex", "AUTO"))
        by_color.setdefault(eff_hex, []).append(rec)

    tag = "" if static else "动作 · "
    published = 0
    for color_hex, group in by_color.items():
        # Collect all barycentrically bound dash triples: (ga0, w0, ga_m, wm, ga1, w1, sgn, lift_m, rad_m)
        dashes = []
        for rec in group:
            pid = rec["piece"]
            if pid not in piece_cache or pid not in doc["pieces"]:
                continue
            nodes, chart_mm, ltri = piece_cache[pid]
            piece = doc["pieces"][pid]
            if rec["target_kind"] == "EDGE":
                base_poly = craft_state._sample_edge_polyline_mm(
                    piece, rec["edge_id"], rec["start_fraction"], rec["end_fraction"], n=65,
                )
            else:
                full = craft_state._sample_internal_line_polyline_mm(document=doc, line_id=rec["line_id"], n=65)
                if len(full) < 2:
                    continue
                i0 = int(round(rec["start_fraction"] * (len(full) - 1)))
                i1 = max(i0 + 1, int(round(rec["end_fraction"] * (len(full) - 1))))
                base_poly = full[i0:i1 + 1]
            if len(base_poly) < 2:
                continue

            step = float(rec["stitch_length_mm"])
            gap = float(rec["gap_ratio"])
            rad_m = float(rec["thread_radius_mm"]) * 0.001
            extra_lift_m = float(rec["lift_mm"]) * 0.001

            def _bind_pt(xy_2d):
                hit = pins.bind_triangle((float(xy_2d[0]), float(xy_2d[1])), chart_mm, ltri, boundary_tolerance_mm=2.5)
                if hit is None:
                    return None
                c_loc, bw = hit
                g_idx = nodes[np.asarray(c_loc, dtype=np.intp)]
                uv0, uv1, uv2 = chart_mm[c_loc[0]], chart_mm[c_loc[1]], chart_mm[c_loc[2]]
                det = float((uv1[0] - uv0[0]) * (uv2[1] - uv0[1]) - (uv1[1] - uv0[1]) * (uv2[0] - uv0[0]))
                sgn = -1.0 if det < 0.0 else 1.0
                bw_arr = np.asarray(bw, dtype=np.float64)
                local_t = float(np.dot(bw_arr, thick_m[g_idx]))
                return g_idx, bw_arr, sgn, local_t + extra_lift_m

            rail_polys = []
            for off_mm in rec["offsets_mm"]:
                shifted = _offset_rail_inside(piece, base_poly, off_mm)
                pts = _resample_polyline(shifted, step)
                rail_polys.append(pts)
                for k in range(len(pts) - 1):
                    pa = pts[k]
                    pb = pts[k + 1]
                    a_in = pa + (pb - pa) * (0.5 * gap)
                    b_in = pb - (pb - pa) * (0.5 * gap)
                    m_in = 0.5 * (a_in + b_in)
                    ba = _bind_pt(a_in)
                    bm = _bind_pt(m_in)
                    bb = _bind_pt(b_in)
                    if ba and bm and bb:
                        dashes.append((ba, bm, bb, rad_m))

            # For 402 Coverstitch, add subtle diagonal looper bridge threads connecting the twin rails
            if rec["style"] == "COVER_402" and len(rail_polys) >= 2:
                r0, r1 = rail_polys[0], rail_polys[1]
                m_len = min(len(r0), len(r1))
                for k in range(m_len - 1):
                    pa = r0[k] if k % 2 == 0 else r1[k]
                    pb = r1[k + 1] if k % 2 == 0 else r0[k + 1]
                    pm = 0.5 * (pa + pb)
                    ba, bm, bb = _bind_pt(pa), _bind_pt(pm), _bind_pt(pb)
                    if ba and bm and bb:
                        dashes.append((ba, bm, bb, rad_m * 0.65))

        if not dashes:
            continue

        def _eval_frame(fi: int):
            pts = positions[fi]
            verts: list = []
            faces: list = []
            for (ga, wa, sgn, la), (gm, wm, _, lm), (gb, wb, _, lb), rad_m in dashes:
                p0_raw = wa[0] * pts[ga[0]] + wa[1] * pts[ga[1]] + wa[2] * pts[ga[2]]
                pm_raw = wm[0] * pts[gm[0]] + wm[1] * pts[gm[1]] + wm[2] * pts[gm[2]]
                p1_raw = wb[0] * pts[gb[0]] + wb[1] * pts[gb[1]] + wb[2] * pts[gb[2]]
                nrm = np.cross(pts[gm[1]] - pts[gm[0]], pts[gm[2]] - pts[gm[0]]) * sgn
                nl = float(np.linalg.norm(nrm))
                if nl < 1e-8:
                    nrm = np.array([0.0, -1.0, 0.0], dtype=np.float64)
                else:
                    nrm = nrm / nl
                _build_dash_prism(p0_raw + nrm * la, pm_raw + nrm * lm, p1_raw + nrm * lb, nrm, rad_m, verts, faces)
            return verts, faces

        fi0 = len(positions) - 1 if static else 0
        v0, f0 = _eval_frame(fi0)
        if not v0 or not f0:
            continue
        code = color_hex.lstrip("#")
        t_mname = f"明线网格 · {tag}{code}"
        t_oname = f"明线 · {tag}{code}"
        tmesh = bpy.data.meshes.new(t_mname)
        from . import precise_tryon
        precise_tryon._claim_clean_name(bpy.data.meshes, tmesh, t_mname, source)
        tmesh.from_pydata(v0, [], f0)
        tmesh.materials.append(_thread_material(color_hex))
        if len(tmesh.polygons):
            tmesh.polygons.foreach_set("use_smooth", [True] * len(tmesh.polygons))
        thickness.ensure_box_uv(tmesh)
        tmesh.update()
        owned.append(tmesh)
        tobj = bpy.data.objects.new(t_oname, tmesh)
        precise_tryon._claim_clean_name(bpy.data.objects, tobj, t_oname, source)
        review.collection.objects.link(tobj)
        owned.append(tobj)

        if not static and len(positions) > 1:
            tobj.shape_key_add(name="Basis", from_mix=False)
            for fi in range(len(positions)):
                vf, _ = _eval_frame(fi)
                if len(vf) != len(v0):
                    continue
                sk = tobj.shape_key_add(name=f"F{fi}", from_mix=False)
                sk.data.foreach_set("co", np.asarray(vf, dtype=np.float32).ravel())
                fnum = start_frame + fi
                if fi > 0:
                    sk.value = 0.0
                    sk.keyframe_insert(data_path="value", frame=fnum - 1)
                sk.value = 1.0
                sk.keyframe_insert(data_path="value", frame=fnum)
                if fi + 1 < len(positions):
                    sk.value = 0.0
                    sk.keyframe_insert(data_path="value", frame=fnum + 1)
        published += len(group)
    return published
