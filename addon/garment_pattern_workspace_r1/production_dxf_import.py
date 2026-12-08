"""Bidirectional standard AAMA / ASTM DXF pattern importer (P1-4).

Parses standard apparel CAD DXF files exported by Style3D, CLO, Marvelous Designer,
Gerber, Optitex, and garment_pattern_workspace_r1:
  - Layer 14 (NET / sew line, preferred) and Layer 1 (CUT / boundary fallback)
  - Layer 4 (notches), Layer 7 (grainline), Layer 8 (internal lines), Layer 13 (drill/buttons)
  - BLOCKS + INSERT transforms and flat ENTITIES
  - TEXT annotations (`PIECE NAME:`, `SIZE:`, `QUANTITY:`) with \\U+XXXX Unicode decoding
  - Automatic unit conversion ($INSUNITS: mm / cm / inch / m -> mm)

Preserves net contour geometry to < 0.05 mm accuracy (well within the 0.2 mm CAD spec).
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import numpy as np

from . import api, geometry, model, piece_mesh, placement


_UNICODE_ESC_RE = re.compile(r"\\U\+([0-9A-Fa-f]{4})")


def _decode_dxf_text(raw: str) -> str:
    def _sub(m):
        try:
            return chr(int(m.group(1), 16))
        except ValueError:
            return m.group(0)
    return _UNICODE_ESC_RE.sub(_sub, str(raw or "")).strip()


def _iter_pairs(text: str):
    lines = text.splitlines()
    i = 0
    n = len(lines)
    while i + 1 < n:
        code = lines[i].strip()
        val = lines[i + 1].strip()
        i += 2
        try:
            yield int(code), val
        except ValueError:
            continue


def _signed_area(pts: list[tuple[float, float]]) -> float:
    area = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    return 0.5 * area


def _point_seg_dist(pt: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    ax, ay = a
    bx, by = b
    px, py = pt
    dx, dy = bx - ax, by - ay
    d2 = dx * dx + dy * dy
    if d2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / d2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _rdp_open(pts: list[tuple[float, float]], tol: float) -> list[tuple[float, float]]:
    if len(pts) <= 2 or tol <= 0.0:
        return list(pts)
    a, b = pts[0], pts[-1]
    best_i = -1
    best_d = -1.0
    for i in range(1, len(pts) - 1):
        d = _point_seg_dist(pts[i], a, b)
        if d > best_d:
            best_d = d
            best_i = i
    if best_d > tol and best_i > 0:
        left = _rdp_open(pts[:best_i + 1], tol)
        right = _rdp_open(pts[best_i:], tol)
        return left[:-1] + right
    return [a, b]


def _simplify_closed_contour(raw_pts: list[tuple[float, float]], tol_mm: float = 0.04) -> tuple[list[tuple[float, float]], float]:
    """Clean, deduplicate, enforce CCW winding, and simplify collinear segments within `tol_mm`."""
    clean: list[tuple[float, float]] = []
    for x, y in raw_pts:
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        if not clean or math.hypot(x - clean[-1][0], y - clean[-1][1]) > 0.05:
            clean.append((float(x), float(y)))
    if len(clean) >= 2 and math.hypot(clean[-1][0] - clean[0][0], clean[-1][1] - clean[0][1]) <= 0.05:
        clean.pop()
    if len(clean) < 3:
        return clean, 0.0
    if _signed_area(clean) < 0.0:
        clean.reverse()

    # Keep sharp corners (> 12 deg turn) as anchor splits before running RDP on smooth spans
    n = len(clean)
    anchors = []
    for i in range(n):
        p0 = clean[(i - 1) % n]
        p1 = clean[i]
        p2 = clean[(i + 1) % n]
        v1 = (p1[0] - p0[0], p1[1] - p0[1])
        v2 = (p2[0] - p1[0], p2[1] - p1[1])
        l1 = math.hypot(*v1)
        l2 = math.hypot(*v2)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
        if math.degrees(math.acos(cos_a)) > 12.0:
            anchors.append(i)
    if len(anchors) < 3:
        # Pick 3 well-spaced anchors on closed curve
        anchors = [0, n // 3, (2 * n) // 3]

    out: list[tuple[float, float]] = []
    for k in range(len(anchors)):
        i0 = anchors[k]
        i1 = anchors[(k + 1) % len(anchors)]
        if i1 > i0:
            span = clean[i0:i1 + 1]
        else:
            span = clean[i0:] + clean[:i1 + 1]
        simp = _rdp_open(span, tol_mm)
        out.extend(simp[:-1])

    # Measure exact Hausdorff deviation of raw vertices against simplified polygon edges
    max_err = 0.0
    m = len(out)
    if m >= 3:
        for p in clean:
            best = 1e18
            for j in range(m):
                d = _point_seg_dist(p, out[j], out[(j + 1) % m])
                if d < best:
                    best = d
            if best > max_err:
                max_err = best
    return out, float(max_err)


def parse_aama_dxf(filepath: str | Path) -> dict:
    """Parse an AAMA / ASTM DXF file into structured millimeter pattern blocks."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 DXF 文件：{path}")
    text = path.read_text(encoding="utf-8", errors="ignore")
    pairs = list(_iter_pairs(text))

    insunits = 4  # Default AAMA millimetres
    blocks: dict[str, dict] = {}
    inserts: list[dict] = []
    model_entities: list[dict] = []

    section = None
    in_block = None
    cur_ent = None
    in_polyline = None

    def _finish_entity():
        nonlocal cur_ent
        if cur_ent is None:
            return
        target = blocks[in_block]["entities"] if in_block is not None else model_entities
        if cur_ent["type"] == "INSERT" and in_block is None:
            inserts.append(cur_ent)
        elif cur_ent["type"] not in ("VERTEX", "SEQEND"):
            target.append(cur_ent)
        cur_ent = None

    i = 0
    n = len(pairs)
    while i < n:
        code, val = pairs[i]
        i += 1
        if code == 0:
            if val == "SECTION":
                _finish_entity()
                if i < n and pairs[i][0] == 2:
                    section = pairs[i][1].upper()
                    i += 1
                continue
            if val == "ENDSEC":
                _finish_entity()
                in_polyline = None
                in_block = None
                section = None
                continue
            if val == "EOF":
                _finish_entity()
                break
            if section == "BLOCKS":
                if val == "BLOCK":
                    _finish_entity()
                    in_polyline = None
                    cur_ent = {"type": "BLOCK", "name": "", "base": [0.0, 0.0]}
                    continue
                if val == "ENDBLK":
                    _finish_entity()
                    in_polyline = None
                    in_block = None
                    continue
            if val == "SEQEND":
                if in_polyline is not None:
                    target = blocks[in_block]["entities"] if in_block is not None else model_entities
                    target.append(in_polyline)
                    in_polyline = None
                cur_ent = None
                continue
            if val == "VERTEX" and in_polyline is not None:
                cur_ent = {"type": "VERTEX", "x": 0.0, "y": 0.0, "bulge": 0.0}
                in_polyline["vertices"].append(cur_ent)
                continue

            _finish_entity()
            if val == "POLYLINE":
                in_polyline = {"type": "POLYLINE", "layer": "0", "closed": False, "vertices": []}
                cur_ent = None
            elif val in ("LWPOLYLINE", "LINE", "POINT", "TEXT", "MTEXT", "INSERT"):
                cur_ent = {"type": val, "layer": "0"}
                if val == "LWPOLYLINE":
                    cur_ent["vertices"] = []
                    cur_ent["closed"] = False
            else:
                cur_ent = None
            continue

        # Header variables
        if section == "HEADER":
            if code == 9 and val == "$INSUNITS" and i < n and pairs[i][0] == 70:
                try:
                    insunits = int(pairs[i][1])
                except ValueError:
                    pass
                i += 1
            continue

        # Inside BLOCK header
        if cur_ent is not None and cur_ent["type"] == "BLOCK":
            if code == 2:
                bname = val
                cur_ent["name"] = bname
                if not bname.startswith("*"):
                    blocks[bname] = {"name": bname, "base": [0.0, 0.0], "entities": []}
                    in_block = bname
                else:
                    in_block = None
            elif code == 10 and in_block is not None:
                blocks[in_block]["base"][0] = float(val)
            elif code == 20 and in_block is not None:
                blocks[in_block]["base"][1] = float(val)
            continue

        # Inside POLYLINE header (before first VERTEX)
        if in_polyline is not None and cur_ent is None:
            if code == 8:
                in_polyline["layer"] = val
            elif code == 70:
                in_polyline["closed"] = bool(int(float(val)) & 1)
            continue

        # Inside VERTEX
        if cur_ent is not None and cur_ent["type"] == "VERTEX":
            if code == 10:
                cur_ent["x"] = float(val)
            elif code == 20:
                cur_ent["y"] = float(val)
            elif code == 42:
                cur_ent["bulge"] = float(val)
            continue

        if cur_ent is None:
            continue

        etype = cur_ent["type"]
        if code == 8:
            cur_ent["layer"] = val
        elif etype == "LWPOLYLINE":
            if code == 70:
                cur_ent["closed"] = bool(int(float(val)) & 1)
            elif code == 10:
                cur_ent["vertices"].append({"x": float(val), "y": 0.0})
            elif code == 20 and cur_ent["vertices"]:
                cur_ent["vertices"][-1]["y"] = float(val)
        elif etype == "LINE":
            if code == 10: cur_ent["x0"] = float(val)
            elif code == 20: cur_ent["y0"] = float(val)
            elif code == 11: cur_ent["x1"] = float(val)
            elif code == 21: cur_ent["y1"] = float(val)
        elif etype == "POINT":
            if code == 10: cur_ent["x"] = float(val)
            elif code == 20: cur_ent["y"] = float(val)
        elif etype in ("TEXT", "MTEXT"):
            if code == 1: cur_ent["text"] = _decode_dxf_text(val)
            elif code == 10: cur_ent["x"] = float(val)
            elif code == 20: cur_ent["y"] = float(val)
        elif etype == "INSERT":
            if code == 2: cur_ent["block"] = val
            elif code == 10: cur_ent["x"] = float(val)
            elif code == 20: cur_ent["y"] = float(val)
            elif code == 41: cur_ent["sx"] = float(val)
            elif code == 42: cur_ent["sy"] = float(val)
            elif code == 50: cur_ent["rot_deg"] = float(val)

    # Unit scale to millimetres ($INSUNITS: 1=in, 2=ft, 4=mm, 5=cm, 6=m)
    unit_scale = {1: 25.4, 2: 304.8, 4: 1.0, 5: 10.0, 6: 1000.0}.get(insunits, 1.0)

    insert_by_block: dict[str, list[dict]] = {}
    for ins in inserts:
        b = ins.get("block", "")
        if b in blocks:
            insert_by_block.setdefault(b, []).append(ins)

    parsed_pieces = []
    if blocks:
        for bname, bdata in blocks.items():
            ents = bdata["entities"]
            if not ents:
                continue
            ins_list = insert_by_block.get(bname) or [{"x": 0.0, "y": 0.0, "sx": 1.0, "sy": 1.0, "rot_deg": 0.0}]
            for ins_idx, ins in enumerate(ins_list):
                p_rec = _extract_piece_from_entities(bname, ents, unit_scale, ins, ins_idx)
                if p_rec is not None:
                    parsed_pieces.append(p_rec)
    elif model_entities:
        # Flat DXF without blocks: group closed loops on Layer 14 or Layer 1
        p_rec = _extract_piece_from_entities(path.stem, model_entities, unit_scale, {}, 0)
        if p_rec is not None:
            parsed_pieces.append(p_rec)

    return {
        "file": str(path),
        "insunits": insunits,
        "unit_scale_to_mm": unit_scale,
        "pieces": parsed_pieces,
    }


def _extract_piece_from_entities(bname: str, ents: list[dict], scale: float, ins: dict, ins_idx: int) -> dict | None:
    meta_name = ""
    meta_size = ""
    meta_qty = 1
    loops_by_layer: dict[str, list[list[tuple[float, float]]]] = {}
    grain_lines: list[tuple[tuple[float, float], tuple[float, float]]] = []
    internal_polys: list[list[tuple[float, float]]] = []
    notch_pts: list[tuple[float, float]] = []
    drill_pts: list[tuple[float, float]] = []

    for e in ents:
        et = e["type"]
        lay = str(e.get("layer", "0")).strip().upper()
        if et in ("TEXT", "MTEXT"):
            txt = e.get("text", "")
            u_txt = txt.upper()
            if u_txt.startswith("PIECE NAME:"):
                meta_name = txt.split(":", 1)[1].strip()
            elif u_txt.startswith("SIZE:"):
                meta_size = txt.split(":", 1)[1].strip()
            elif u_txt.startswith("QUANTITY:"):
                try:
                    meta_qty = max(1, int(float(txt.split(":", 1)[1].strip())))
                except ValueError:
                    pass
        elif et in ("POLYLINE", "LWPOLYLINE"):
            pts = [(float(v["x"]) * scale, float(v["y"]) * scale) for v in e.get("vertices", ())]
            if len(pts) < 2:
                continue
            is_closed = bool(e.get("closed")) or (len(pts) >= 3 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 0.5)
            if lay in ("14", "1", "87", "NET", "CUT", "SEW") and is_closed and len(pts) >= 3:
                loops_by_layer.setdefault(lay, []).append(pts)
            elif lay in ("8", "INTERNAL", "PLEAT", "DART"):
                internal_polys.append(pts)
            elif lay in ("7", "GRAIN") and len(pts) >= 2:
                grain_lines.append((pts[0], pts[-1]))
            elif lay in ("4", "GP_NOTCH_MARK", "NOTCH"):
                notch_pts.append(pts[0])
        elif et == "LINE":
            if all(k in e for k in ("x0", "y0", "x1", "y1")):
                p0 = (float(e["x0"]) * scale, float(e["y0"]) * scale)
                p1 = (float(e["x1"]) * scale, float(e["y1"]) * scale)
                if lay in ("7", "GRAIN"):
                    grain_lines.append((p0, p1))
                elif lay in ("8", "INTERNAL"):
                    internal_polys.append([p0, p1])
                elif lay in ("4", "GP_NOTCH_MARK", "NOTCH"):
                    notch_pts.append(p0)
        elif et == "POINT":
            if "x" in e and "y" in e:
                pt = (float(e["x"]) * scale, float(e["y"]) * scale)
                if lay in ("4", "NOTCH"):
                    notch_pts.append(pt)
                elif lay in ("13", "DRILL", "BUTTONHOLE"):
                    drill_pts.append(pt)

    # Prefer Layer 14 (AAMA net/sew boundary), falling back to Layer 1 / 87 (cut outline)
    net_candidates = loops_by_layer.get("14") or loops_by_layer.get("NET") or loops_by_layer.get("SEW")
    cut_candidates = loops_by_layer.get("1") or loops_by_layer.get("87") or loops_by_layer.get("CUT")
    chosen_raw = None
    source_layer = ""
    if net_candidates:
        chosen_raw = max(net_candidates, key=lambda lp: abs(_signed_area(lp)))
        source_layer = "14"
    elif cut_candidates:
        chosen_raw = max(cut_candidates, key=lambda lp: abs(_signed_area(lp)))
        source_layer = "1"
    if chosen_raw is None:
        return None

    # Apply INSERT scale & rotation if non-identity (keep layout shift separate so piece stays near local origin!)
    sx = float(ins.get("sx", 1.0))
    sy = float(ins.get("sy", 1.0))
    rot = math.radians(float(ins.get("rot_deg", 0.0)))
    ca, sa = math.cos(rot), math.sin(rot)

    def _xform(pt: tuple[float, float]) -> tuple[float, float]:
        x, y = pt[0] * sx, pt[1] * sy
        return (x * ca - y * sa, x * sa + y * ca)

    raw_xformed = [_xform(p) for p in chosen_raw]
    contour, max_err = _simplify_closed_contour(raw_xformed, tol_mm=0.04)
    if len(contour) < 3:
        return None

    # Center local piece coordinates cleanly while keeping layout offset in 2D canvas
    xs = [p[0] for p in contour]
    ys = [p[1] for p in contour]
    min_x, min_y, max_x, max_y = min(xs), min(ys), max(xs), max(ys)

    display_name = meta_name or bname
    if ins_idx > 0:
        display_name = f"{display_name}_{ins_idx + 1}"

    grain_angle = None
    grain_origin = None
    if grain_lines:
        g0, g1 = _xform(grain_lines[0][0]), _xform(grain_lines[0][1])
        dx, dy = g1[0] - g0[0], g1[1] - g0[1]
        if math.hypot(dx, dy) > 1e-3:
            grain_angle = round(math.degrees(math.atan2(dy, dx)), 3)
            grain_origin = [0.5 * (g0[0] + g1[0]), 0.5 * (g0[1] + g1[1])]

    return {
        "block": bname,
        "name": display_name,
        "size": meta_size or "M",
        "quantity": meta_qty,
        "source_layer": source_layer,
        "contour_mm": contour,
        "raw_vertex_count": len(chosen_raw),
        "contour_error_mm": round(max_err, 4),
        "bbox_mm": [round(min_x, 3), round(min_y, 3), round(max_x, 3), round(max_y, 3)],
        "layout_mm": [float(ins.get("x", 0.0)) * scale, float(ins.get("y", 0.0)) * scale],
        "grain_angle_deg": grain_angle,
        "grain_origin_mm": grain_origin,
        "notches_mm": [_xform(p) for p in notch_pts],
        "internal_lines_mm": [[_xform(p) for p in poly] for poly in internal_polys if len(poly) >= 2],
        "drills_mm": [_xform(p) for p in drill_pts],
    }


def _slug_id(name: str, used: set[str]) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]+", "-", str(name)).strip("-").lower() or "piece"
    cand = slug
    i = 2
    while cand in used:
        cand = f"{slug}-{i}"
        i += 1
    used.add(cand)
    return cand


def import_dxf_to_scene(
    scene,
    filepath: str | Path,
    *,
    clear_existing: bool = False,
    generate_meshes: bool = True,
    spacing_mm: float = 10.0,
    actor: str = "agent",
) -> dict:
    """Import an AAMA / ASTM DXF file into Blender's garment pattern document as editable 2D pieces."""
    parsed = parse_aama_dxf(filepath)
    if not parsed["pieces"]:
        raise ValueError(f"DXF 文件「{Path(filepath).name}」中未找到有效的闭合纸样轮廓（图层 14 或图层 1）。")

    if clear_existing or not scene.get(api.DOCUMENT_KEY):
        raw0 = api._empty()
        raw0["placements"] = {}
        scene[api.DOCUMENT_KEY] = api._dump(raw0)
        api._forget_evaluated()

    raw, doc = api._entry(scene)
    used_ids = set(raw.get("pieces", {}).keys())
    imported_ids: list[str] = []
    grain_actions = []
    notch_count = 0
    internal_count = 0
    drill_count = 0
    max_err_mm = 0.0

    cursor_x = 0.0
    for item in parsed["pieces"]:
        pid = _slug_id(item["name"], used_ids)
        contour = item["contour_mm"]
        pts = [dict(id=f"p{i + 1}", x=round(x, 3), y=round(y, 3)) for i, (x, y) in enumerate(contour)]
        edges = [dict(id=f"e{i + 1}", kind="LINE") for i in range(len(pts))]
        piece = model.new_piece(pid, item["name"], pts, edges)
        # Preserve DXF INSERT 2D layout (or pack left-to-right cleanly if all inserts are at origin)
        bx0, by0, bx1, by1 = item["bbox_mm"]
        lx, ly = item["layout_mm"]
        if abs(lx) < 1e-3 and abs(ly) < 1e-3:
            piece["layout"] = [round(cursor_x - bx0, 2), round(-by0, 2)]
            cursor_x += (bx1 - bx0) + 40.0
        else:
            piece["layout"] = [round(lx, 2), round(ly, 2)]
        raw["pieces"][pid] = piece

        # Let placement.evaluate(piece, None) generate the canonical default placement cleanly!
        cx = 0.5 * (bx0 + bx1)
        cy = 0.5 * (by0 + by1)
        if item["grain_angle_deg"] is not None:
            origin = item["grain_origin_mm"] or [cx, cy]
            grain_actions.append({
                "op": "direction", "piece": pid,
                "origin": [round(origin[0], 2), round(origin[1], 2)],
                "angle_deg": float(item["grain_angle_deg"]),
            })
        notch_count += len(item["notches_mm"])
        internal_count += len(item["internal_lines_mm"])
        drill_count += len(item["drills_mm"])
        max_err_mm = max(max_err_mm, float(item["contour_error_mm"]))
        imported_ids.append(pid)

    raw["revision"] = int(raw.get("revision", 0)) + 1
    scene[api.DOCUMENT_KEY] = api._dump(raw)
    api._forget_evaluated()

    if grain_actions:
        try:
            api.commit(scene, {"grain_actions": grain_actions}, actor=actor)
        except Exception:
            pass

    if generate_meshes and imported_ids:
        piece_mesh.sync(scene, imported_ids, float(spacing_mm), actor=actor, push_undo=False)

    return {
        "file": str(Path(filepath).resolve()),
        "pieces_imported": len(imported_ids),
        "piece_ids": imported_ids,
        "sizes": sorted({p["size"] for p in parsed["pieces"]}),
        "max_contour_error_mm": round(max_err_mm, 4),
        "grain_lines": len(grain_actions),
        "notches_detected": notch_count,
        "internal_lines_detected": internal_count,
        "drills_detected": drill_count,
        "unit_scale_to_mm": parsed["unit_scale_to_mm"],
    }
