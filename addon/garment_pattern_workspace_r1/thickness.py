"""Non-destructive solid garment thickness, folded-edge thickening & optional [0, 1] UV packing.

Architecture invariant (avoiding Style3D's SeperateMesh material lock-in trap):
  - Thickness and folded-edge hem/cuff/collar swelling are applied strictly via
    a non-destructive Blender SOLIDIFY modifier driven by a vertex group
    (`gpw_thickness`) with `material_offset = 0` and `material_offset_rim = 0`.
  - Swapping any fabric color or PBR shader BEFORE or AFTER thickness creation
    live-inherits 100% onto both faces and folded rims with zero white-edge lock-in.
  - Uses `offset = +1.0` (outward along garment exterior normal) so the inner
    shell stays strictly on the solved cloth surface without introducing body overlaps.
"""
from __future__ import annotations

import math
import numpy as np
import bpy

from . import api, craft_state


THICKNESS_GROUP = "gpw_thickness"
THICKNESS_MODIFIER = "GPW_非破坏性厚度"


def default_fabric_thickness_mm(areal_density_g_m2: float | None, piece_id: str = "") -> float:
    """Map fabric weight (g/m²) to realistic garment render thickness (0.30 - 1.80 mm)."""
    pid_l = (piece_id or "").lower()
    if any(tok in pid_l for tok in ("liner", "lining", "里布", "里袖", "挂面")):
        # Keep hidden linings slim so they never swell outward into the shell
        return 0.30
    if areal_density_g_m2 is None or not math.isfinite(float(areal_density_g_m2)):
        return 0.65
    gsm = max(25.0, min(700.0, float(areal_density_g_m2)))
    if gsm <= 60.0:
        return 0.30
    if gsm <= 140.0:
        return round(0.45 + (gsm - 60.0) / 80.0 * 0.15, 2)
    if gsm <= 280.0:
        return round(0.60 + (gsm - 140.0) / 140.0 * 0.45, 2)
    if gsm <= 450.0:
        return round(1.05 + (gsm - 280.0) / 170.0 * 0.55, 2)
    return min(1.85, round(1.60 + (gsm - 450.0) / 250.0 * 0.25, 2))


def _piece_areal_density(document: dict, piece_id: str) -> float | None:
    grain_rec = (document.get("grains") or {}).get(piece_id) or {}
    fab_id = grain_rec.get("fabric")
    if fab_id:
        fab = (document.get("fabrics") or {}).get(fab_id) or {}
        if "areal_density_g_m2" in fab:
            return float(fab["areal_density_g_m2"])
    return None


def compute_vertex_thickness_mm(
    document: dict,
    piece_names: list[str],
    piece_id_arr: np.ndarray,
    rest_xy_mm: np.ndarray,
    *,
    default_enabled: bool = True,
) -> tuple[np.ndarray, dict]:
    """Compute per-vertex render thickness (mm) combining piece base thickness + smooth folded-edge bands."""
    n_verts = len(piece_id_arr)
    thick_mm = np.zeros(n_verts, dtype=np.float32)
    edge_crafts = [
        rec for rec in (document.get("edge_craft") or {}).values()
        if rec.get("enabled", True) and rec.get("valid", True) and float(rec.get("edge_thickness_mm", 0.0)) > 0.0
    ]
    crafts_by_piece: dict[str, list[dict]] = {}
    for rec in edge_crafts:
        crafts_by_piece.setdefault(rec["piece"], []).append(rec)

    folded_edge_count = 0
    piece_summary = {}
    for pi, pid in enumerate(piece_names):
        nodes = np.flatnonzero(piece_id_arr == pi)
        if not len(nodes):
            continue
        st = craft_state.piece_state(document, pid)
        explicit_t = st.get("render_thickness_mm")
        if explicit_t is not None:
            base_t = float(explicit_t)
        elif default_enabled:
            base_t = default_fabric_thickness_mm(_piece_areal_density(document, pid), pid)
        else:
            base_t = 0.0
        thick_mm[nodes] = base_t

        p_crafts = crafts_by_piece.get(pid) or ()
        if p_crafts and pid in (document.get("pieces") or {}):
            piece = document["pieces"][pid]
            pts_xy = np.asarray(rest_xy_mm[nodes, :2], dtype=np.float64)
            for rec in p_crafts:
                et_mm = float(rec.get("edge_thickness_mm", 0.0))
                ew_mm = max(3.0, float(rec.get("edge_thickness_width_mm", 14.0)))
                if et_mm <= 0.0:
                    continue
                if rec.get("target_kind", "EDGE") == "EDGE":
                    poly = craft_state._sample_edge_polyline_mm(
                        piece, rec["edge_id"], rec.get("start_fraction", 0.0), rec.get("end_fraction", 1.0), n=33,
                    )
                else:
                    poly = craft_state._sample_internal_line_polyline_mm(document, rec["line_id"], n=33)
                if len(poly) < 2:
                    continue
                dist = np.sqrt(craft_state._point_to_polyline_dist_sq(pts_xy, poly))
                # Smooth folded-hem profile: flat raised plateau over 0..75% of width, cosine taper to base at 100%
                u = np.clip((dist - 0.72 * ew_mm) / max(0.28 * ew_mm, 1.0), 0.0, 1.0)
                profile = 0.5 * (1.0 + np.cos(np.pi * u))
                profile[dist > ew_mm] = 0.0
                edge_t = base_t + (max(et_mm, base_t) - base_t) * profile
                thick_mm[nodes] = np.maximum(thick_mm[nodes], edge_t.astype(np.float32))
                folded_edge_count += 1
        piece_summary[pid] = round(float(thick_mm[nodes].max()), 3)

    return thick_mm, {
        "max_thickness_mm": round(float(thick_mm.max()) if len(thick_mm) else 0.0, 3),
        "min_nonzero_mm": round(float(thick_mm[thick_mm > 0].min()) if np.any(thick_mm > 0) else 0.0, 3),
        "folded_edge_zones": folded_edge_count,
        "piece_max_mm": piece_summary,
    }


def _orient_pieces_outward_from_body(cloth_obj: bpy.types.Object, geometry_data) -> int:
    """Flip any cloth piece whose polygon normals point inward toward the avatar so SOLIDIFY(offset=+1.0)
    ALWAYS extrudes strictly outward away from skin (0 added body overlaps!). Preserves UVs & shape keys."""
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    mesh = cloth_obj.data
    if mesh is None or not len(mesh.polygons):
        return 0
    body_x = np.asarray(geometry_data["body_x_m"], dtype=np.float64)
    body_tri = np.asarray(geometry_data["body_tri"], dtype=np.int32)
    piece_id = np.asarray(geometry_data["piece_id"], dtype=np.int32)
    if not len(body_x) or not len(body_tri) or len(piece_id) != len(mesh.vertices):
        return 0

    # Use final draped coordinates (last shape key when present) so orientation is tested on the actual worn drape!
    sk = mesh.shape_keys
    if sk is not None and len(sk.key_blocks) > 0:
        kb = sk.key_blocks[-1]
        co_arr = np.empty(len(kb.data) * 3, dtype=np.float32)
        kb.data.foreach_get("co", co_arr)
        pts = co_arr.reshape(-1, 3).astype(np.float64)
    else:
        co_arr = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co_arr)
        pts = co_arr.reshape(-1, 3).astype(np.float64)

    tb = BVHTree.FromPolygons([tuple(v) for v in body_x], [tuple(t) for t in body_tri])

    # Accumulate dot(cloth_tri_normal, nearest_body_normal) per piece_id
    piece_dots: dict[int, list[float]] = {}
    poly_piece = np.empty(len(mesh.polygons), dtype=np.int32)
    for pi_idx, poly in enumerate(mesh.polygons):
        vs = poly.vertices
        if len(vs) < 3:
            poly_piece[pi_idx] = -1
            continue
        p_id = int(piece_id[vs[0]])
        poly_piece[pi_idx] = p_id
        p0, p1, p2 = pts[vs[0]], pts[vs[1]], pts[vs[2]]
        nrm = np.cross(p1 - p0, p2 - p0)
        nl = float(np.linalg.norm(nrm))
        if nl < 1e-10:
            continue
        nrm /= nl
        ctr = (p0 + p1 + p2) / 3.0
        _loc, bnrm, _fi, _dist = tb.find_nearest(Vector((float(ctr[0]), float(ctr[1]), float(ctr[2]))))
        if bnrm is not None:
            piece_dots.setdefault(p_id, []).append(float(nrm[0] * bnrm.x + nrm[1] * bnrm.y + nrm[2] * bnrm.z))

    flip_pieces = {pid for pid, dots in piece_dots.items() if dots and float(np.mean(dots)) < 0.0}
    if not flip_pieces:
        return 0

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    to_flip = [bm.faces[i] for i in range(len(bm.faces)) if int(poly_piece[i]) in flip_pieces]
    if to_flip:
        bmesh.ops.reverse_faces(bm, faces=to_flip)
        bm.to_mesh(mesh)
        mesh.update()
    bm.free()
    return len(flip_pieces)


def apply_review_thickness(
    source_scene,
    cloth_obj: bpy.types.Object,
    geometry_data,
    *,
    default_enabled: bool = True,
) -> dict:
    """Attach non-destructive SOLIDIFY thickness + folded-edge vertex group onto a published cloth object."""
    doc = api.view(source_scene)
    piece_names = [str(x) for x in geometry_data["piece_names"].tolist()]
    piece_id = np.asarray(geometry_data["piece_id"], dtype=np.int32)
    rest_xy_mm = np.asarray(geometry_data["rest_xy_m"], dtype=np.float64) * 1000.0
    if len(piece_id) != len(cloth_obj.data.vertices):
        return {"applied": False, "reason": "vertex_count_mismatch"}

    flipped_pieces = _orient_pieces_outward_from_body(cloth_obj, geometry_data)

    thick_mm, info = compute_vertex_thickness_mm(
        doc, piece_names, piece_id, rest_xy_mm, default_enabled=default_enabled,
    )
    max_t = float(thick_mm.max()) if len(thick_mm) else 0.0
    if max_t <= 1e-4:
        return {"applied": False, "reason": "zero_thickness", "flipped_outward_pieces": flipped_pieces, **info}

    vg = cloth_obj.vertex_groups.get(THICKNESS_GROUP)
    if vg is None:
        vg = cloth_obj.vertex_groups.new(name=THICKNESS_GROUP)
    weights = np.clip(thick_mm / max_t, 0.0, 1.0)
    for vi, w in enumerate(weights.tolist()):
        if w > 1e-5:
            vg.add([vi], w, "REPLACE")

    mod = cloth_obj.modifiers.get(THICKNESS_MODIFIER)
    if mod is None:
        mod = cloth_obj.modifiers.new(name=THICKNESS_MODIFIER, type="SOLIDIFY")
    mod.solidify_mode = "EXTRUDE"
    mod.thickness = max_t * 0.001
    mod.offset = 1.0  # Strictly outward from body -> zero added skin overlaps!
    mod.vertex_group = THICKNESS_GROUP
    mod.thickness_vertex_group = 0.0
    mod.use_rim = True
    mod.use_rim_only = False
    mod.use_even_offset = False
    mod.thickness_clamp = 0.8
    mod.use_quality_normals = True
    if hasattr(mod, "bevel_convex"):
        mod.bevel_convex = 0.30
    # 0 = strictly inherit face material live on both inner/outer faces & folded rims!
    mod.material_offset = 0
    mod.material_offset_rim = 0
    mod.show_viewport = True
    mod.show_render = True
    return {
        "applied": True, "modifier": mod.name, "vertex_group": THICKNESS_GROUP,
        "flipped_outward_pieces": flipped_pieces, **info,
    }


def pack_uv_01_layer(
    mesh: bpy.types.Mesh,
    *,
    source_layer: str = "UVMap",
    target_layer: str = "UVMap_Packed01",
    margin: float = 0.015,
    make_active_render: bool = False,
) -> dict:
    """Create a secondary [0, 1] packed UV layer while keeping 1:1 true-scale metre UVMap intact."""
    if not len(mesh.loops):
        return {"packed": False, "layer": target_layer}
    src = mesh.uv_layers.get(source_layer) or mesh.uv_layers.active
    if src is None:
        return {"packed": False, "layer": target_layer}

    raw = np.empty((len(mesh.loops), 2), dtype=np.float32)
    src.uv.foreach_get("vector", raw.ravel())

    # Pack each disconnected UV island (grouped by material_index or overall bounding box with uniform aspect)
    u_min, v_min = float(raw[:, 0].min()), float(raw[:, 1].min())
    u_max, v_max = float(raw[:, 0].max()), float(raw[:, 1].max())
    span = max(u_max - u_min, v_max - v_min, 1e-6)
    usable = max(0.5, 1.0 - 2.0 * float(margin))
    scale = usable / span
    packed = np.empty_like(raw)
    packed[:, 0] = margin + (raw[:, 0] - u_min) * scale
    packed[:, 1] = margin + (raw[:, 1] - v_min) * scale

    dst = mesh.uv_layers.get(target_layer)
    if dst is None:
        dst = mesh.uv_layers.new(name=target_layer, do_init=False)
    dst.uv.foreach_set("vector", packed.ravel())
    if make_active_render:
        dst.active_render = True
    return {
        "packed": True,
        "layer": target_layer,
        "u_range": [round(float(packed[:, 0].min()), 4), round(float(packed[:, 0].max()), 4)],
        "v_range": [round(float(packed[:, 1].min()), 4), round(float(packed[:, 1].max()), 4)],
    }


def ensure_box_uv(mesh: bpy.types.Mesh, layer_name: str = "UVMap") -> None:
    """Ensure hardware meshes (3D buttons, 3D zippers, sliders) always carry clean [0, 1] UVs."""
    if mesh is None or not len(mesh.loops) or not len(mesh.vertices):
        return
    uv_layer = mesh.uv_layers.get(layer_name) or mesh.uv_layers.new(name=layer_name, do_init=False)
    vcos = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", vcos.ravel())
    lo = vcos.min(axis=0)
    hi = vcos.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    norm_v = (vcos - lo[None, :]) / span[None, :]
    lverts = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", lverts)
    uv = np.empty((len(mesh.loops), 2), dtype=np.float32)
    # Triplanar-like clean projection onto [0, 1]: use X and (0.7*Y + 0.3*Z)
    uv[:, 0] = np.clip(norm_v[lverts, 0], 0.0, 1.0)
    uv[:, 1] = np.clip(0.65 * norm_v[lverts, 1] + 0.35 * norm_v[lverts, 2], 0.0, 1.0)
    uv_layer.uv.foreach_set("vector", uv.ravel())
    uv_layer.active_render = True
