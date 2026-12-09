"""Parse full garment construction_json (darts, pleats, creases, fasteners, zippers, tacks, edge craft,
seam folds/taping, and layer_order) for Pure-Warp NeDO."""
from __future__ import annotations

from dataclasses import dataclass
import json
import numpy as np
if __package__:
    from . import compiler_paths as _compiler_paths
else:
    import compiler_paths as _compiler_paths

_compiler_paths.apply()
import warp as wp

wp.set_module_options({"enable_backward": False})


@dataclass
class ConstructionPlan:
    # General 6-node linear constraints: sum_{k=0..5} w[r,k] * x[idx[r,k]] = target_offset
    # Covers dart leg closures, pleat tacks, closed fasteners/zippers, cloth-to-cloth tacks,
    # and edge/seam elastic shrinkage or stay-taping segments.
    link_idx: np.ndarray            # (M, 6) int32
    link_w: np.ndarray              # (M, 6) float32
    link_rest: np.ndarray           # (M,) float32 (target distance m)
    link_k: np.ndarray              # (M,) float32
    link_ramp: np.ndarray           # (M,) int32 (1 = ramp during soft assembly, 0 = always active)
    link_tensile_only: np.ndarray   # (M,) int32 (1 = zero force when dist <= target, 0 = two-sided spring)

    # Cross-seam dihedral fold angle constraints (collar fold, lapel roll, hem crease)
    seam_fold_a: np.ndarray         # (K, 3) int32
    seam_fold_b: np.ndarray         # (K, 3) int32
    seam_fold_rest: np.ndarray      # (K,) float32
    seam_fold_w: np.ndarray         # (K,) float32

    # Per-hinge rest dihedral angles & stiffness boosts (creases & pleats)
    hinge_rest_angle: np.ndarray    # (nh,) float32
    hinge_bend_scale: np.ndarray    # (nh,) float32

    # Per-vertex body clearance radius & signed layer index (for directed cloth-cloth layering)
    vertex_body_radius: np.ndarray  # (nv,) float32
    vertex_layer: np.ndarray        # (nv,) int32
    piece_layers: np.ndarray        # (n_pieces,) int32

    # Extra vertex-vertex exclusion pairs for self-contact (darts, pleat tacks, zippers, tacks)
    extra_exclusion_links: list[tuple[int, int]]
    summary: dict


def parse_construction(
    data: dict,
    hinge_edge_map: dict[tuple[int, int], tuple[int, int]],
    num_hinges: int,
    base_body_radius: float = 0.003,
    layer_step_m: float = 0.0030,
    dart_k: float = 160.0,
    pleat_tack_k: float = 120.0,
    fastener_k: float = 180.0,
    zipper_k: float = 140.0,
    seam_fold_base_w: float = 0.015,
) -> ConstructionPlan:
    """Translate geometry.npz's construction_json into GPU-ready constraint arrays."""
    piece_names = [str(x) for x in data["piece_names"].tolist()]
    piece_id = np.asarray(data["piece_id"], dtype=np.int32)
    nv = len(piece_id)
    n_pieces = len(piece_names)

    hinge_rest = np.zeros(num_hinges, dtype=np.float32)
    hinge_scale = np.ones(num_hinges, dtype=np.float32)
    piece_layers = np.zeros(n_pieces, dtype=np.int32)
    signed_layers = np.zeros(n_pieces, dtype=np.int32)

    link_idx_rows: list[list[int]] = []
    link_w_rows: list[list[float]] = []
    link_rest_rows: list[float] = []
    link_k_rows: list[float] = []
    link_ramp_rows: list[int] = []
    link_tensile_rows: list[int] = []
    extra_links: list[tuple[int, int]] = []

    fold_a_rows: list[list[int]] = []
    fold_b_rows: list[list[int]] = []
    fold_rest_rows: list[float] = []
    fold_w_rows: list[float] = []

    counts = dict(
        darts=0, dart_rows=0, pleats=0, crease_hinges=0, pleat_tacks=0,
        fasteners_closed=0, zippers_closed=0, layers=0,
        tacks=0, edge_craft_segs=0, seam_folds=0, seam_taping_segs=0,
    )

    def _add_link(
        nodes_a, weights_a, nodes_b, weights_b,
        rest_m: float, stiffness: float,
        ramp: int = 1, tensile_only: int = 1, add_excl: bool = True,
    ):
        def _pack3(ns, ws):
            agg: dict[int, float] = {}
            for n, w in zip(ns, ws):
                wf = float(w)
                if wf > 1e-8:
                    agg[int(n)] = agg.get(int(n), 0.0) + wf
            items = sorted(agg.items(), key=lambda kv: -kv[1])[:3]
            tot = sum(w for _, w in items) or 1.0
            out_n = [0, 0, 0]
            out_w = [0.0, 0.0, 0.0]
            for ci, (ni, wi) in enumerate(items):
                out_n[ci] = ni
                out_w[ci] = wi / tot
            return out_n, out_w

        na, wa = _pack3(nodes_a, weights_a)
        nb, wb = _pack3(nodes_b, weights_b)
        link_idx_rows.append(na + nb)
        link_w_rows.append([wa[0], wa[1], wa[2], -wb[0], -wb[1], -wb[2]])
        link_rest_rows.append(float(rest_m))
        link_k_rows.append(float(stiffness))
        link_ramp_rows.append(int(ramp))
        link_tensile_rows.append(int(tensile_only))
        if add_excl:
            for va, wva in zip(na, wa):
                if wva <= 1e-6:
                    continue
                for vb, wvb in zip(nb, wb):
                    if wvb <= 1e-6:
                        continue
                    if va != vb:
                        extra_links.append((va, vb))

    raw = data.get("construction_json")
    if raw is not None:
        text = raw.item() if hasattr(raw, "item") else str(raw)
        if text:
            c = json.loads(text)

            # 1. Layer levels (per piece; signed preserved for directed cloth-cloth priority)
            levels = c.get("levels") or {}
            if levels:
                min_lvl = min(0, min(int(v) for v in levels.values()))
                if min_lvl < 0:
                    piece_layers[:] = -min_lvl
                for pid_name, lvl in levels.items():
                    if pid_name in piece_names:
                        idx = piece_names.index(pid_name)
                        signed_layers[idx] = int(lvl)
                        piece_layers[idx] = max(0, int(lvl) - min_lvl)
                counts["layers"] = int(np.count_nonzero(signed_layers))

            # 2. Darts
            for _pid, dmap in (c.get("darts") or {}).items():
                for _key, entry in (dmap or {}).items():
                    rec = entry.get("record") or {}
                    bind = entry.get("binding")
                    if not rec.get("enabled", True) or not bind:
                        continue
                    rows = bind.get("rows") or []
                    if not rows:
                        continue
                    counts["darts"] += 1
                    for r in rows:
                        la, lb, crease_v = int(r[0]), int(r[1]), int(r[2])
                        _add_link([la], [1.0], [lb], [1.0], 0.0, dart_k, ramp=1, tensile_only=0)
                        extra_links.append((la, crease_v))
                        extra_links.append((lb, crease_v))
                        counts["dart_rows"] += 1

            # 3. Pleats & Press Creases
            for _pid, pmap in (c.get("pleats") or {}).items():
                for _key, entry in (pmap or {}).items():
                    bind = entry.get("binding")
                    if not bind:
                        continue
                    counts["pleats"] += 1
                    for line in (bind.get("lines") or []):
                        u, v, turn, strength = int(line[0]), int(line[1]), float(line[2]), float(line[3])
                        hit = hinge_edge_map.get((u, v))
                        if hit is not None:
                            h_idx, sign = hit
                            hinge_rest[h_idx] = float(sign * turn)
                            hinge_scale[h_idx] = max(hinge_scale[h_idx], 1.0 + 28.0 * min(max(0.0, strength), 2.5))
                            counts["crease_hinges"] += 1
                    for tack in (bind.get("sewn") or []):
                        nodes, weights = tack[0], tack[1]
                        pos_n, pos_w, neg_n, neg_w = [], [], [], []
                        for ni, wi in zip(nodes, weights):
                            wf = float(wi)
                            if wf > 0.0:
                                pos_n.append(int(ni))
                                pos_w.append(wf)
                            elif wf < 0.0:
                                neg_n.append(int(ni))
                                neg_w.append(-wf)
                        if pos_n and neg_n:
                            _add_link(pos_n, pos_w, neg_n, neg_w, 0.0, pleat_tack_k, ramp=1, tensile_only=0)
                            counts["pleat_tacks"] += 1

            # 4. Fasteners / Button-Hole Pairs
            for _key, entry in (c.get("pairs") or {}).items():
                rec = entry.get("record") or {}
                bind = entry.get("binding")
                if not bind:
                    continue
                closed = bind.get("closed", rec.get("closed", False))
                if not closed:
                    continue
                btn = bind.get("button") or {}
                hole = bind.get("hole") or {}
                stem_m = float(bind.get("stem_m", 0.002))
                if btn.get("nodes") and hole.get("nodes"):
                    _add_link(btn["nodes"], btn["weights"], hole["nodes"], hole["weights"],
                              stem_m, fastener_k, ramp=1, tensile_only=1)
                    counts["fasteners_closed"] += 1

            # 5. Zippers (supports live partial slider_ratio: 0.0=fully open .. 1.0=fully closed!)
            for _key, entry in (c.get("zippers") or {}).items():
                closed = bool(entry.get("closed", False))
                slider_ratio = float(entry.get("slider_ratio", 1.0 if closed else 0.0))
                if not closed or slider_ratio <= 1e-4:
                    continue
                open_from_end = bool(entry.get("open_from_end", True))
                rest_m = float(entry.get("rest_length_m", 0.0))
                stations = entry.get("stations") or []
                n_st = len(stations)
                if n_st == 0:
                    continue
                active_st = 0
                for si, st in enumerate(stations):
                    frac = si / max(n_st - 1, 1)
                    engaged = (frac <= slider_ratio + 1e-6) if open_from_end else (frac >= (1.0 - slider_ratio) - 1e-6)
                    if not engaged:
                        continue
                    sa, sb = st.get("a") or {}, st.get("b") or {}
                    if sa.get("nodes") and sb.get("nodes"):
                        _add_link(sa["nodes"], sa["weights"], sb["nodes"], sb["weights"],
                                  rest_m, zipper_k, ramp=1, tensile_only=1)
                        active_st += 1
                if active_st > 0:
                    counts["zippers_closed"] += 1

            # 6. Cloth-to-Cloth Tacks (布对布暗针)
            for _key, entry in (c.get("tacks") or {}).items():
                sa, sb = entry.get("a") or {}, entry.get("b") or {}
                if sa.get("nodes") and sb.get("nodes"):
                    _add_link(
                        sa["nodes"], sa["weights"], sb["nodes"], sb["weights"],
                        float(entry.get("rest_m", 0.0015)),
                        float(entry.get("stiffness", 220.0)),
                        ramp=1, tensile_only=1, add_excl=True,
                    )
                    counts["tacks"] += 1

            # 7. Edge & Internal-Line Elastic / Shrinkage / Stay-Taping
            for _key, entry in (c.get("edge_craft") or {}).items():
                for seg in (entry.get("segments") or []):
                    sa, sb = seg.get("a") or {}, seg.get("b") or {}
                    if sa.get("nodes") and sb.get("nodes"):
                        _add_link(
                            sa["nodes"], sa["weights"], sb["nodes"], sb["weights"],
                            float(seg.get("rest_m", 0.01)),
                            float(seg.get("stiffness", 120.0)),
                            ramp=0,
                            tensile_only=int(seg.get("tensile_only", 0)),
                            add_excl=False,
                        )
                        counts["edge_craft_segs"] += 1

            # 8. Seam Stay-Taping
            for seg in (c.get("seam_taping") or []):
                sa, sb = seg.get("a") or {}, seg.get("b") or {}
                if sa.get("nodes") and sb.get("nodes"):
                    _add_link(
                        sa["nodes"], sa["weights"], sb["nodes"], sb["weights"],
                        float(seg.get("rest_m", 0.01)),
                        float(seg.get("stiffness", 360.0)),
                        ramp=0, tensile_only=1, add_excl=False,
                    )
                    counts["seam_taping_segs"] += 1

            # 9. Cross-Seam Dihedral Fold Angles (缝线翻折角)
            for sf in (c.get("seam_folds") or []):
                ta, tb = sf.get("tri_a"), sf.get("tri_b")
                if ta and tb and len(ta) == 3 and len(tb) == 3:
                    fold_a_rows.append([int(ta[0]), int(ta[1]), int(ta[2])])
                    fold_b_rows.append([int(tb[0]), int(tb[1]), int(tb[2])])
                    fold_rest_rows.append(float(sf.get("rest_angle", 0.0)))
                    fold_w_rows.append(float(seam_fold_base_w * min(max(0.0, float(sf.get("strength", 1.0))), 2.5)))
                    counts["seam_folds"] += 1

    vertex_body_radius = (base_body_radius + piece_layers[piece_id].astype(np.float32) * layer_step_m).astype(np.float32)
    vertex_layer = signed_layers[piece_id].astype(np.int32)

    m = len(link_idx_rows)
    if m > 0:
        link_idx = np.asarray(link_idx_rows, dtype=np.int32)
        link_w = np.asarray(link_w_rows, dtype=np.float32)
        link_rest = np.asarray(link_rest_rows, dtype=np.float32)
        link_k = np.asarray(link_k_rows, dtype=np.float32)
        link_ramp = np.asarray(link_ramp_rows, dtype=np.int32)
        link_tensile = np.asarray(link_tensile_rows, dtype=np.int32)
    else:
        link_idx = np.zeros((0, 6), dtype=np.int32)
        link_w = np.zeros((0, 6), dtype=np.float32)
        link_rest = np.zeros(0, dtype=np.float32)
        link_k = np.zeros(0, dtype=np.float32)
        link_ramp = np.zeros(0, dtype=np.int32)
        link_tensile = np.zeros(0, dtype=np.int32)

    k_folds = len(fold_a_rows)
    if k_folds > 0:
        seam_fold_a = np.asarray(fold_a_rows, dtype=np.int32)
        seam_fold_b = np.asarray(fold_b_rows, dtype=np.int32)
        seam_fold_rest = np.asarray(fold_rest_rows, dtype=np.float32)
        seam_fold_w = np.asarray(fold_w_rows, dtype=np.float32)
    else:
        seam_fold_a = np.zeros((0, 3), dtype=np.int32)
        seam_fold_b = np.zeros((0, 3), dtype=np.int32)
        seam_fold_rest = np.zeros(0, dtype=np.float32)
        seam_fold_w = np.zeros(0, dtype=np.float32)

    return ConstructionPlan(
        link_idx=link_idx,
        link_w=link_w,
        link_rest=link_rest,
        link_k=link_k,
        link_ramp=link_ramp,
        link_tensile_only=link_tensile,
        seam_fold_a=seam_fold_a,
        seam_fold_b=seam_fold_b,
        seam_fold_rest=seam_fold_rest,
        seam_fold_w=seam_fold_w,
        hinge_rest_angle=hinge_rest,
        hinge_bend_scale=hinge_scale,
        vertex_body_radius=vertex_body_radius,
        vertex_layer=vertex_layer,
        piece_layers=piece_layers,
        extra_exclusion_links=extra_links,
        summary=counts,
    )


@wp.kernel
def construction_links_gradient_kernel(
    x: wp.array[wp.vec3],
    link_idx: wp.array2d[wp.int32],
    link_w: wp.array2d[float],
    link_rest: wp.array[float],
    link_k: wp.array[float],
    link_ramp: wp.array[wp.int32],
    link_tensile: wp.array[wp.int32],
    link_offsets: wp.array[wp.vec3],
    offset_scale: float,
    ramp_scale: float,
    grad_out: wp.array[wp.vec3],
):
    row = wp.tid()
    k = link_k[row]
    if k <= 0.0:
        return
    if link_ramp[row] != 0:
        k *= ramp_scale
    diff = wp.vec3(0.0, 0.0, 0.0)
    for c in range(6):
        w = link_w[row, c]
        if w != 0.0:
            diff += w * x[link_idx[row, c]]
    rest = link_rest[row]
    if rest > 1.0e-6:
        if link_ramp[row] != 0:
            target_d = rest + offset_scale * wp.max(wp.length(link_offsets[row]) - rest, 0.0)
        else:
            target_d = rest
        dist = wp.length(diff)
        if dist <= 1.0e-9:
            return
        if link_tensile[row] != 0 and dist <= target_d:
            return
        force = (k * (dist - target_d) / dist) * diff
    else:
        gap = diff - (offset_scale * link_offsets[row] if link_ramp[row] != 0 else wp.vec3(0.0))
        force = k * gap
    for c in range(6):
        w = link_w[row, c]
        if w != 0.0:
            wp.atomic_add(grad_out, link_idx[row, c], w * force)


@wp.func
def _unit_normal_grad(n: wp.vec3, area2: float, g: wp.vec3) -> wp.vec3:
    return (g - n * wp.dot(n, g)) / area2


@wp.kernel
def seam_fold_gradient_kernel(
    x: wp.array[wp.vec3],
    tri_a: wp.array2d[wp.int32],
    tri_b: wp.array2d[wp.int32],
    rest_angle: wp.array[float],
    weight: wp.array[float],
    ramp_scale: float,
    grad_out: wp.array[wp.vec3],
):
    """Cross-seam dihedral bending between paired boundary triangles on stitched seams."""
    idx = wp.tid()
    w = weight[idx] * ramp_scale
    if w <= 0.0:
        return
    a0, a1, a2 = tri_a[idx, 0], tri_a[idx, 1], tri_a[idx, 2]
    b0, b1, b2 = tri_b[idx, 0], tri_b[idx, 1], tri_b[idx, 2]
    xa0, xa1, xa2 = x[a0], x[a1], x[a2]
    xb0, xb1, xb2 = x[b0], x[b1], x[b2]
    ea1, ea2 = xa1 - xa0, xa2 - xa0
    eb1, eb2 = xb1 - xb0, xb2 - xb0
    na_raw = wp.cross(ea1, ea2)
    nb_raw = wp.cross(eb1, eb2)
    la = wp.length(na_raw)
    lb = wp.length(nb_raw)
    if la < 1.0e-7 or lb < 1.0e-7:
        return
    na = na_raw / la
    nb = nb_raw / lb
    # Energy = 0.5 * w * (dot(na, nb) - cos(rest_angle))^2  (smooth, orientation-safe fold torque)
    target_cos = wp.cos(rest_angle[idx])
    err = wp.dot(na, nb) - target_cos
    ga_n = _unit_normal_grad(na, la, (w * err) * nb)
    gb_n = _unit_normal_grad(nb, lb, (w * err) * na)
    # d(ea1 x ea2) / d(xa1) = -ea2 x (.), d/d(xa2) = ea1 x (.)
    ga1 = wp.cross(ea2, ga_n)
    ga2 = wp.cross(ga_n, ea1)
    gb1 = wp.cross(eb2, gb_n)
    gb2 = wp.cross(gb_n, eb1)
    wp.atomic_add(grad_out, a0, -ga1 - ga2)
    wp.atomic_add(grad_out, a1, ga1)
    wp.atomic_add(grad_out, a2, ga2)
    wp.atomic_add(grad_out, b0, -gb1 - gb2)
    wp.atomic_add(grad_out, b1, gb1)
    wp.atomic_add(grad_out, b2, gb2)
