"""Convert the current Blender garment scene to immutable, metre-scale GPU inputs."""
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import numpy as np

from . import api, avatar_reference, craft_state, dart_physics, fastener_physics, grain_physics, live_cloth
from . import mesh_geometry, piece_mesh, pins, pleat_physics, seam_solver, seams as paper_seams, weighted_sewing, worked_holes, zippers
from .backends.fabric_data import area_weighted_density
from .solver_backend import validate_geometry


class UnsupportedScene(ValueError):
    """A valid garment contains an operation the GPU backends cannot reproduce yet."""


def _features(scene, doc, run=None):
    pieces = doc["pieces"]
    layers = dict(enabled=run.layer_enabled,levels=run.layer_levels) if run is not None else live_cloth.panel_layers(scene)
    return {
        "darts": [f"{pid}/{key}" for pid, piece in pieces.items() for key, row in piece.get("darts", {}).items() if row.get("enabled")],
        "pleats": [f"{pid}/{key}" for pid, piece in pieces.items() for key in piece.get("pleats", {})],
        "fasteners": list(doc.get("fasteners", {})), "fastener_pairs": list(doc.get("fastener_pairs", {})),
        "layers": dict(layers["levels"]) if layers["enabled"] else {},
    }


def _require_supported(features):
    labels = {"darts": "省道", "pleats": "褶裥", "fasteners": "扣件", "fastener_pairs": "扣合", "layers": "裁片层序"}
    found = [f"{labels[key]}（{len(rows)}）" for key, rows in features.items() if rows]
    if found:
        raise UnsupportedScene("当前 GPU 试衣尚未接入以下工艺：" + "、".join(found) + "。")


def _materials(doc, names):
    records = live_cloth._fabric_records(doc)
    presets = {}
    per_piece = {}
    properties = []
    axes = []
    for pid in names:
        arrow = doc.get("grains", {}).get(pid, {})
        direction, fabric = records.get(pid, (arrow.get("direction") or (0., 1.), {}))
        axis = np.asarray(direction, dtype=float)
        if axis.shape != (2,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1.e-12:
            raise ValueError(f"裁片「{pid}」的经向无效。")
        axes.append(axis / np.linalg.norm(axis))
        key = arrow.get("fabric")
        per_piece[pid] = key
        if key is not None:
            presets[key] = fabric
        # Presets without a stored density use the existing G05R default of 1000 g/m².
        properties.append(tuple(float(fabric.get(k, 1.)) for k in ("warp_stretch","weft_stretch","shear_ease","warp_bend","weft_bend"))
                       + (float(fabric.get("areal_density_g_m2",1000.)),))
    properties=np.asarray(properties,dtype=float)
    if not np.isfinite(properties).all() or properties.min()<=0.:
        raise ValueError("裁片面料的柔量和面密度须为有限正数。")
    ew,ev,shear,bw,bv,_=properties[0]
    return np.asarray(axes),properties[:,5]/1000.,properties[:,:5],dict(
        piece_fabric=per_piece, fabrics=presets, natural_shape="PAPER",
        relative_compliance=dict(warp_extension=ew, weft_extension=ev, warp_bend=bw, weft_bend=bv, shear=shear),
        model_baselines=dict(extension=grain_physics._EXTENSION, shear=grain_physics._SHEAR, bend=grain_physics._BENDING))


def _coincident_straight_sides(path):
    if path.get("stations"):
        return False
    first, second = (path[side].segments for side in ("a", "b"))
    if len(first) != 1 or len(second) != 1:
        return False
    a, b = first[0], second[0]
    return (a.curve.kind == b.curve.kind == "LINE"
            and np.allclose((a.curve.point(a.start), a.curve.point(a.end)),
                            (b.curve.point(b.start), b.curve.point(b.end)), rtol=0., atol=1.e-4))


def _point_support(bank, chart):
    a, b, weight = bank
    if a == b or weight <= 1.e-9:
        return ((a, 1.),)
    if weight >= 1. - 1.e-9:
        return ((b, 1.),)
    return sorted(((a, 1. - weight), (b, weight)), key=lambda point: tuple(chart[point[0]]))


def _matched_vertex_rows(rows, names, seams, paths, chart):
    """Keep full observation coverage while reducing same-chart third-ply force rows."""
    enabled = {seam["id"]: (seam["a"]["piece"], seam["b"]["piece"]) for seam in seams
               if seam.get("force_sampling") == "matched_vertices"
               and "base" in seam.get("third_ply", {})}
    candidates = defaultdict(list)
    for index, (owner, a, b) in enumerate(rows):
        name = names[owner]
        if name in enabled:
            candidates[enabled[name]].append((index, name, a, b))
    discard = set()
    for group in candidates.values():
        if not all(_coincident_straight_sides(paths[name]) for name in {r[1] for r in group}):
            continue
        supported = set()
        exact = set()
        sampled = []
        for index, _, bank_a, bank_b in group:
            a, b = _point_support(bank_a, chart), _point_support(bank_b, chart)
            if len(a) != len(b) or not all(
                abs(w - v) <= 1.e-9 and np.allclose(chart[i], chart[j], rtol=0., atol=1.e-7)
                for (i, w), (j, v) in zip(a, b)
            ):
                break
            pairs = {(i, j) for (i, _), (j, _) in zip(a, b, strict=True)}
            supported.update(pairs)
            if len(a) == 1:
                exact.update(pairs)
            else:
                sampled.append(index)
        else:
            # An interval boundary can lie inside a shared native edge. Its
            # endpoint pair may be an exact station on the adjacent interval.
            if supported and supported == exact:
                discard.update(sampled)
    return [row for index, row in enumerate(rows) if index not in discard]


def _sewing(groups, seams, offsets, *, paths=None, chart=None):
    """The frontend's groups number their vertices locally. Point supports need garment-global indices."""
    names = sorted(s["id"] for s in seams)
    owner_id = {key: i for i,key in enumerate(names)}
    rows = []
    for group in groups:
        if not group.lanes:
            continue
        mapping = np.empty(len(group.points),dtype=np.int32)
        for pid,start,n in group.pieces:
            mapping[start:start+n] = np.arange(offsets[pid],offsets[pid]+n)
        owners = {}
        for lane in group.lanes:
            for pair in seam_solver.station_pairs(lane):
                owners.setdefault(pair, owner_id[lane.seam_id])
        x = np.asarray(group.points)
        # Only constructs the native deduplicated geometric rows. No solver or time integration.
        blocks = weighted_sewing.build_blocks(group.lanes,x,np.ones(len(x)),())
        for block in blocks:
            for a,b in block.bindings:
                banks=[(mapping[i],mapping[j],w) for i,j,w in (a,b)]
                rows.append((owners[a,b],*banks))
    if paths is not None:
        rows = _matched_vertex_rows(rows, names, seams, paths, chart)
    arrays = dict(seam_names=np.asarray(names, dtype=str),station_seam=np.array([r[0] for r in rows],dtype=np.int32))
    for col,side in ((1,"a"),(2,"b")):
        banks=np.asarray([r[col] for r in rows], dtype=float).reshape((-1,3))
        arrays["station_"+side+"_idx"]=banks[:,:2].astype(np.int32)
        arrays["station_"+side+"_w"]=np.column_stack((1.-banks[:,2],banks[:,2]))
    return arrays


def _seam_observations(names, boundary, paths, offsets):
    """Bind 21 paper-arc observations per seam independently of the force rows."""
    count = len(names)
    result = {"obs_seam": np.repeat(np.arange(count, dtype=np.int32), 21)}
    samples = {"a": [], "b": []}
    for name in names:
        path = paths[name]
        stations = path.get("stations")
        for start in np.linspace(0., 1., 21):
            end = seam_solver.mapped_fraction(stations, start) if stations else start
            for side, position in (("a", start), ("b", end)):
                edge = path[side]
                piece_id = edge.piece_id
                i, j, weight = seam_solver.bind_path(edge, position, boundary[piece_id])
                offset = offsets[piece_id]
                samples[side].append((i + offset, j + offset, weight))
    for side, rows in samples.items():
        banks = np.asarray(rows, dtype=float).reshape((-1, 3))
        result[f"obs_{side}_idx"] = banks[:, :2].astype(np.int32)
        result[f"obs_{side}_w"] = np.column_stack((1. - banks[:, 2], banks[:, 2]))
    return result


def _body(scene):
    settings=getattr(scene,"gpw_place",None)
    if settings is None or not settings.avatar_collision_enabled:
        return "", np.empty((0,3)), np.empty((0,3),dtype=np.int32), 0.
    obj=settings.reference
    if obj is None:
        raise ValueError("已启用人台碰撞，请先指定人台网格。")
    matrix,x,t,_=avatar_reference.evaluated_mesh(scene,obj)
    return obj.name, x@matrix[:3,:3].T+matrix[:3,3], t, settings.avatar_clearance_mm*.001


def _construction(doc, features, sources, initial, charts, offsets, active_set=None):
    """Map authored construction IDs onto the same global cloth DOFs consumed by sewing."""
    active_set = set(initial) if active_set is None else set(active_set)
    levels = {pid: lvl for pid, lvl in (features.get("layers") or {}).items() if pid in active_set}
    output=dict(schema=2, index_space="global_cloth_vertices", darts={},pleats={},parts={},pairs={},
                levels=levels, tacks={}, edge_craft={}, seam_folds=[], seam_taping=[])
    for pid,piece in doc["pieces"].items():
        if pid not in active_set:
            continue
        for kind in ("darts","pleats"):
            for key,record in piece.get(kind,{}).items():
                if kind=="darts" and not record.get("enabled"):
                    continue
                single={"pieces":{pid:{kind:{key:record}}}}
                if kind=="darts":
                    items=dart_physics.collect(single,sources,initial,charts)
                else:
                    items=[p.bind(charts[pid],initial[pid][1]) for p in pleat_physics.collect(single,sources,charts)]
                output[kind].setdefault(pid,{})[key]=dict(record=record,
                    binding=asdict(items[0].shifted(offsets[pid])) if items else None)
    for key,part in doc.get("fasteners",{}).items():
        pid=part["piece"]
        if pid not in active_set:
            continue
        if pid not in initial or not part.get("valid",True):
            raise ValueError(f"扣件「{key}」失去材料定位。")
        anchors=[]
        for point in worked_holes.shores(part):
            bound=pins.bind_triangle(point,charts[pid],initial[pid][1],
                boundary_tolerance_mm=0. if part.get("worked") else mesh_geometry._BOUNDARY_ERROR)
            if bound is None:
                raise ValueError(f"扣件「{key}」未落在当前裁片网格。")
            ids,weights=bound
            anchors.append(dict(idx=[offsets[pid]+i for i in ids],w=weights))
        output["parts"][key]=dict(record=part,anchors=anchors)
    for pair in fastener_physics.collect(doc,charts,initial):
        rec = doc["fastener_pairs"][pair.key]
        pa = doc["fasteners"][rec["button"]]["piece"]
        pb = doc["fasteners"][rec["hole"]]["piece"]
        if pa in active_set and pb in active_set:
            output["pairs"][pair.key]=dict(record=rec,binding=asdict(pair.shifted(offsets)))
    # Cloth-to-cloth tacks
    output["tacks"] = craft_state.bind_tacks(doc, charts, initial, offsets)
    # Edge / internal-line elastic shrinkage and stay-taping
    for key, rec in (doc.get("edge_craft") or {}).items():
        if not rec.get("enabled", True) or not rec.get("valid", True):
            continue
        pid = rec["piece"]
        if pid not in active_set:
            continue
        segs = craft_state.bind_edge_craft_segments(doc, rec, charts[pid], initial[pid][1], offsets[pid])
        if segs:
            output["edge_craft"][key] = dict(record=rec, segments=segs)
    return output


def _seam_craft_bindings(doc, seams, groups, offsets, initial, charts):
    """Collect cross-seam fold dihedral hinges and seam stay-taping segments for enabled seams."""
    seam_map = {s["id"]: s for s in seams}
    folds = []
    taping_segs = []
    # Build per-piece edge->triangle lookup to find opposite vertices for boundary edges
    edge_tris = {}
    for pid, (_, tris) in initial.items():
        em = {}
        for t in tris:
            i0, i1, i2 = int(t[0]), int(t[1]), int(t[2])
            for u, v, opp in ((i0, i1, i2), (i1, i2, i0), (i2, i0, i1)):
                k = (u, v) if u < v else (v, u)
                em.setdefault(k, []).append((i0, i1, i2, opp))
        edge_tris[pid] = em
    for sid, s in seam_map.items():
        ang = float(s.get("fold_angle_deg", 180.0))
        strength = float(s.get("fold_strength", 0.0))
        want_fold = strength > 1e-6 and abs(ang - 180.0) > 1e-3
        want_tape = bool(s.get("taping", False))
        if not want_fold and not want_tape:
            continue
        pa, pb = s["a"]["piece"], s["b"]["piece"]
        if pa not in initial or pb not in initial:
            continue
        fracs = np.linspace(0.05, 0.95, 19).tolist()
        pts_a = paper_seams.sample_side_fractions(doc, s["a"], fracs)
        pts_b = paper_seams.sample_side_fractions(doc, s["b"], fracs)
        if want_tape:
            for pid_side, pts in ((pa, pts_a), (pb, pts_b)):
                anchors = []
                for pt in pts:
                    hit = pins.bind_triangle((float(pt[0]), float(pt[1])), charts[pid_side], initial[pid_side][1], boundary_tolerance_mm=2.5)
                    if hit is not None:
                        anchors.append((np.asarray(pt, dtype=float), [int(offsets[pid_side] + v) for v in hit[0]], [float(w) for w in hit[1]]))
                for k in range(len(anchors) - 1):
                    d_m = float(np.linalg.norm(anchors[k + 1][0] - anchors[k][0])) * 0.001
                    if d_m > 1e-5:
                        taping_segs.append(dict(
                            a=dict(nodes=anchors[k][1], weights=anchors[k][2]),
                            b=dict(nodes=anchors[k + 1][1], weights=anchors[k + 1][2]),
                            rest_m=d_m, stiffness=380.0, tensile_only=1,
                        ))
        if want_fold:
            # Build virtual cross-seam dihedral hinges from paired boundary triangles
            turn_rad = float(np.deg2rad(180.0 - ang))
            oa, ob = offsets[pa], offsets[pb]
            for pt_a, pt_b in zip(pts_a, pts_b):
                ha = pins.bind_triangle((float(pt_a[0]), float(pt_a[1])), charts[pa], initial[pa][1], boundary_tolerance_mm=2.5)
                hb = pins.bind_triangle((float(pt_b[0]), float(pt_b[1])), charts[pb], initial[pb][1], boundary_tolerance_mm=2.5)
                if ha is None or hb is None:
                    continue
                ta = [int(oa + v) for v in ha[0]]
                tb = [int(ob + v) for v in hb[0]]
                folds.append(dict(tri_a=ta, tri_b=tb, rest_angle=turn_rad, strength=strength))
    return folds, taping_segs


def _zipper_bindings(doc, paths, charts, initial, offsets):
    """Attach a separate closure to directed paper edges without changing the sewn outline."""
    result = {}
    for path in paths:
        record = zippers.bind(doc, path)
        key, count = record["id"], record["stations"]
        if key in result:
            raise ValueError(f"重复提交拉链「{key}」。")
        fractions = np.linspace(record["start_fraction"], record["end_fraction"], count).tolist()
        stations = [{} for _ in fractions]
        for side in ("a", "b"):
            interval = record[side]
            piece = interval["piece"]
            points = paper_seams.sample_side_fractions(doc, interval, fractions)
            for row, point in zip(stations, points, strict=True):
                anchor = pins.bind_triangle(point, charts[piece], initial[piece][1],
                                            boundary_tolerance_mm=mesh_geometry._BOUNDARY_ERROR)
                if anchor is None:
                    raise ValueError(f"拉链「{key}」在纸样上的沿边站点缺少当前材料网格。")
                nodes, weights = anchor
                row[side] = dict(piece=piece, nodes=[offsets[piece] + node for node in nodes], weights=weights)
        # Always orient zipper stations physically bottom-to-top (lowest Z -> highest Z) so
        # slider_ratio=0.25 consistently zips the bottom 25% closed and opens the top 75% toward the collar!
        if len(stations) >= 2:
            def _station_z(st):
                sa = st["a"]
                pid_a = sa["piece"]
                verts_a = initial[pid_a][0]
                off_a = offsets[pid_a]
                return sum(float(verts_a[n - off_a][2]) * float(w) for n, w in zip(sa["nodes"], sa["weights"]))
            if _station_z(stations[0]) > _station_z(stations[-1]) + 0.02:
                stations.reverse()
        result[key] = dict(
            closed=record["closed"],
            slider_ratio=float(record.get("slider_ratio", 1.0 if record["closed"] else 0.0)),
            open_from_end=bool(record.get("open_from_end", True)),
            rest_length_m=record["rest_length_mm"] * .001,
            stations=stations,
        )
    return result


def export_scene(scene, output_dir, *, run=None, backend="nedo", prepared_only=False,
                 include_seam_paths=False, include_seam_observations=False, zipper_paths=()):
    """Return geometry/material paths, piece ranges, body name and profiling for one prepared scene."""
    start = perf_counter()
    doc = api.view(scene)
    saved_zippers = doc.get("zippers", {})
    for key, record in saved_zippers.items():
        if not record["valid"]:
            raise ValueError(f"检查拉链「{key}」的两岸：{record['reason']}")
    zipper_paths = (*saved_zippers.values(), *zipper_paths)
    features = _features(scene,doc,run)
    if backend not in ("nedo","newton","neutral"):
        raise ValueError("请选择 NeDO、Newton 或中性场景导出。")
    if backend=="newton":
        _require_supported(features)
        if zipper_paths:
            raise UnsupportedScene("拉链的独立闭合路径需使用 NeDO 或中性场景导出。")
    live_cloth._preflight(doc)
    all_names = sorted(doc["pieces"])
    deactivated = sorted(p for p in all_names if craft_state.piece_state(doc, p)["deactivated"])
    names = [p for p in all_names if p not in deactivated]
    if not names:
        raise ValueError("所有裁片均已停用，请先至少激活一片裁片再开始试衣。")
    active_set = set(names)
    zipper_paths = tuple(
        z for z in zipper_paths
        if z["a"]["piece"] in active_set and z["b"]["piece"] in active_set
    )
    axes,density,compliance,material = _materials(doc,names)
    seams = [
        s for s in doc.get("seams",{}).values()
        if s.get("enabled") and s["a"]["piece"] in active_set and s["b"]["piece"] in active_set
    ]
    for seam in seams:
        if not seam.get("valid"):
            raise ValueError(f"配缝「{seam['name']}」无效：{seam.get('message','请检查两岸关联')}。")
    read_at=perf_counter()
    if run is None:
        if prepared_only:
            objects = []
            for name in names:
                status = piece_mesh.status(scene, name, read_appearance=True)
                if status["state"] != "ready":
                    raise ValueError(f"请先确认裁片「{name}」的摆位并更新网格。{status['message']}")
                objects.append(piece_mesh.object_for(scene, name))
        else:
            objects=api.prepare_for_simulation(scene,names,actor="ui",push_undo=False)
        sources={obj[piece_mesh.PIECE_ID]:obj for obj in objects}
        initial=live_cloth._source_geometry(doc,objects)
        charts=live_cloth._material_charts(sources)
        spacings={p:r["spacing"] for p,r in piece_mesh._records(scene).items()}
        mesh_at=perf_counter()
        groups, boundary, paths = (), {}, {}
        if seams:
            _, groups, boundary, paths = seam_solver.build(doc, sources, initial, seams, spacings)
        active_pins = {k: v for k, v in doc.get("pins", {}).items() if v.get("piece") in active_set}
        pin_bindings,skipped=live_cloth._pin_bindings(active_pins,charts,initial)
    else:
        if run.document.get("revision")!=doc.get("revision") or not active_set.issubset(set(run.surfaces)):
            raise ValueError("纸样或工艺已改变，请按当前裁片重新开始试衣。")
        groups=[group for _,group in run.groups]
        initial={p:(group.points[i:i+n],run.surfaces[p][1]) for group in groups for p,i,n in group.pieces if p in active_set}
        charts={p: run.material_charts[p] for p in names}
        sources={p:piece_mesh.object_for(scene,p) for p in names}
        pin_bindings={k: v for k, v in run.pin_bindings.items() if v[0] in active_set}
        skipped={k: v for k, v in run.skipped_pins.items() if doc.get("pins", {}).get(k, {}).get("piece") in active_set}
        mesh_at=perf_counter()
    counts=[len(initial[p][0]) for p in names]
    offsets=dict(zip(names,np.cumsum([0]+counts[:-1]).tolist()))
    if skipped:
        raise ValueError("临时针无法绑定："+"、".join(f"{k}（{v}）" for k,v in skipped.items()))
    pin_names=sorted(pin_bindings)
    anchors=[pin_bindings[k] for k in pin_names]
    mode_code = {"TEMP": 0, "PERMANENT": 1, "AVATAR": 2}
    pin_modes = np.asarray(
        [mode_code.get(doc.get("pins", {}).get(k, {}).get("mode", "TEMP"), 0) for k in pin_names],
        dtype=np.int32,
    )
    # Per-piece craft states (freeze, pressure, warp/weft shrinkage) & per-face bonding/strengthening
    run_frozen = set(run.frozen) if run is not None else set()
    piece_frozen = np.asarray(
        [1 if (craft_state.piece_state(doc, p)["frozen"] or p in run_frozen) else 0 for p in names],
        dtype=np.int32,
    )
    piece_strengthened = np.asarray(
        [1 if craft_state.piece_state(doc, p)["strengthened"] else 0 for p in names],
        dtype=np.int32,
    )
    piece_pressure = np.asarray(
        [float(craft_state.piece_state(doc, p)["pressure_pa"]) for p in names],
        dtype=np.float32,
    )
    piece_shrink = np.asarray(
        [[float(craft_state.piece_state(doc, p)["shrink_warp_pct"]) * 0.01,
          float(craft_state.piece_state(doc, p)["shrink_weft_pct"]) * 0.01] for p in names],
        dtype=np.float32,
    )
    f_mem_list, f_bend_list, f_mass_list = [], [], []
    for p in names:
        fm, fb, fma = craft_state.compute_piece_face_modifiers(doc, p, charts[p], initial[p][1])
        f_mem_list.append(fm)
        f_bend_list.append(fb)
        f_mass_list.append(fma)
    face_bond_mem = np.concatenate(f_mem_list) if f_mem_list else np.zeros(0, dtype=np.float32)
    face_bond_bend = np.concatenate(f_bend_list) if f_bend_list else np.zeros(0, dtype=np.float32)
    face_bond_mass = np.concatenate(f_mass_list) if f_mass_list else np.zeros(0, dtype=np.float32)

    arrays=dict(
        x0_m=np.concatenate([np.asarray(initial[p][0],dtype=float) for p in names]),
        tri=np.concatenate([np.asarray(initial[p][1],dtype=np.int32)+offsets[p] for p in names]),
        rest_xy_m=np.concatenate([np.asarray(charts[p],dtype=float)*.001 for p in names]),
        piece_id=np.repeat(np.arange(len(names),dtype=np.int32),counts),piece_names=np.asarray(names),
        grain_xy=axes,piece_density_kg_m2=density,piece_compliance=compliance,
        piece_frozen=piece_frozen,piece_strengthened=piece_strengthened,piece_pressure_pa=piece_pressure,piece_shrink_xy=piece_shrink,
        face_bond_mem_scale=face_bond_mem,face_bond_bend_scale=face_bond_bend,face_bond_mass_add=face_bond_mass,
        pin_names=np.asarray(pin_names,dtype=str),pin_mode=pin_modes,
        pin_idx=np.asarray([np.array(v)+offsets[p] for p,v,w in anchors],dtype=np.int32).reshape(-1,3),
        pin_w=np.asarray([w for p,v,w in anchors],dtype=float).reshape(-1,3),
        pin_target_m=np.asarray([live_cloth._pin_sample(initial,a) for a in anchors],dtype=float).reshape(-1,3))
    matched = backend in ("neutral", "nedo") and run is None and any(seam.get("force_sampling") for seam in seams)
    sewing_arrays = _sewing(groups, seams, offsets, paths=paths if matched else None, chart=arrays["rest_xy_m"])
    seam_stage_by_name = {s["id"]: int(s.get("stage", 0)) for s in seams}
    seam_names_list = sewing_arrays["seam_names"].tolist()
    station_seam = sewing_arrays["station_seam"]
    sewing_arrays["station_stage"] = np.asarray(
        [seam_stage_by_name.get(seam_names_list[int(si)], 0) for si in station_seam],
        dtype=np.int32,
    )
    arrays.update(sewing_arrays)
    required=[code for keys,code in ((("darts",),"dart"),
              (("fasteners","fastener_pairs"),"fastener"),(("layers",),"layer_order")) if any(features[k] for k in keys)]
    fold_features = {"crease" if record.get("kind") == "CREASE" else "pleat"
                     for pid, piece in doc["pieces"].items() if pid in active_set
                     for record in piece.get("pleats", {}).values()}
    required.extend(sorted(fold_features))
    has_craft = bool(
        (doc.get("tacks") or {}) or (doc.get("edge_craft") or {})
        or any(s.get("fold_strength") or s.get("taping") for s in seams)
    )
    if required or zipper_paths or has_craft:
        construction=_construction(doc,features,sources,initial,charts,offsets,active_set=active_set)
        if zipper_paths:
            construction["zippers"] = _zipper_bindings(doc, zipper_paths, charts, initial, offsets)
            required.append("zipper")
        seam_folds, seam_taping = _seam_craft_bindings(doc, seams, groups, offsets, initial, charts)
        if seam_folds:
            construction["seam_folds"] = seam_folds
            required.append("seam_fold")
        if seam_taping:
            construction["seam_taping"] = seam_taping
            required.append("seam_taping")
        if construction.get("tacks"):
            required.append("tack")
        if construction.get("edge_craft"):
            required.append("edge_craft")
        arrays["construction_json"]=np.asarray(json.dumps(construction, ensure_ascii=False,allow_nan=False,
            default=lambda value: value.item() if isinstance(value,np.generic) else value.tolist()))
    if not np.all(density==density[0]) or not np.all(compliance==compliance[0]):
        required.append("per_piece_material")
    if np.any(piece_frozen):
        required.append("freeze")
    arrays["density_kg_m2"]=np.asarray(area_weighted_density(arrays))
    arrays["required_features"]=np.asarray(required,dtype=str)
    body_name,arrays["body_x_m"],arrays["body_tri"],margin=_body(scene)
    arrays["body_clearance_m"]=np.asarray(margin)
    if include_seam_paths or include_seam_observations:
        if run is not None:
            boundary, paths = run.boundary, run.seam_paths
        if include_seam_observations:
            arrays.update(_seam_observations(arrays["seam_names"], boundary, paths, offsets))
    validate_geometry(arrays)
    bind_at=perf_counter()
    # A unique directory makes the live worker's input immutable, including concurrent/retried starts.
    parent=Path(output_dir).resolve()
    parent.mkdir(parents=True,exist_ok=True)
    folder=Path(mkdtemp(prefix="garment-input-",dir=parent))
    geometry=folder/"geometry.npz"
    recipe=folder/"material.json"
    try:
        np.savez(geometry,**arrays)
        recipe.write_text(json.dumps(material,ensure_ascii=False,allow_nan=False),encoding="utf8")
    except BaseException:
        for path in (geometry,recipe):
            path.unlink(missing_ok=True)
        folder.rmdir()
        raise
    end=perf_counter()
    result = dict(geometry=str(geometry),material=str(recipe),body_name=body_name,features=features,
        pieces=[dict(id=p,offset=offsets[p],count=n) for p,n in zip(names,counts)],
        deactivated_pieces=deactivated,
        timings_s=dict(read=read_at-start,mesh=mesh_at-read_at,bind=bind_at-mesh_at,pack=end-bind_at,total=end-start))
    if include_seam_paths:
        result["seam_paths"] = boundary, paths
    return result
