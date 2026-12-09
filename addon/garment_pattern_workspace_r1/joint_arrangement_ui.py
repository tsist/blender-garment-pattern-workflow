"""Generate, inspect and atomically commit a material-space joint placement."""
import hashlib
import atexit
import json
import base64
import io
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import bpy
import numpy as np
from bpy.app.handlers import persistent

from . import api, gpu_scene, joint_cut_charts, limb_fit, live_cloth, piece_mesh, universal_arrange
from .arrangement_wrap import _validate, _encloses_boundary
from .section_geometry import horizontal_loop

_jobs={}
_workers={}
_idle_seconds=60.
_draw_handle=None
_AUTHORITY="gpw_joint_material_placement_v1"
_AUTHORITY_PIECES="gpw_joint_material_placement_pieces"
_STALE="gpw_joint_placement_notice"
_UNIVERSAL_SLOTS="gpw_universal_slots_json"
_KNIT_PANELS=frozenset(("front","back","sleeve-L","sleeve-R","band"))
CLEAR_STALE_LABEL = "清除失效摆位"


def stored_slot_overrides(scene) -> dict:
    raw = scene.get(_UNIVERSAL_SLOTS)
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def set_slot_override(scene, piece_id: str, slot: dict | None):
    current = stored_slot_overrides(scene)
    if slot is None:
        current.pop(piece_id, None)
    else:
        current[piece_id] = dict(slot)
    if current:
        scene[_UNIVERSAL_SLOTS] = json.dumps(current, ensure_ascii=False)
    elif _UNIVERSAL_SLOTS in scene:
        del scene[_UNIVERSAL_SLOTS]
    scene.update_tag()


def _ensure_avatar_clearance(arranged: dict, min_gap_mm: float = 8.0) -> None:
    """Guarantee zero initial vertex/triangle penetration using coherent per-piece normal escape (zero tearing)."""
    from mathutils.bvhtree import BVHTree
    from . import avatar_surface

    body_x = np.asarray(arranged.get("body_x_m", np.zeros((0, 3))), dtype=np.float64)
    body_tri = np.asarray(arranged.get("body_tri", np.zeros((0, 3))), dtype=np.int32)
    if len(body_x) == 0 or len(body_tri) == 0:
        return
    surf = avatar_surface.Surface(body_x, body_tri, clearance_mm=max(float(min_gap_mm), 4.0))
    body_centroids = surf.faces.mean(axis=1)
    local = np.asarray(arranged["x0_m"], dtype=np.float64).copy() - surf.origin[None, :]
    tri = np.asarray(arranged["tri"], dtype=np.int32)
    pid = np.asarray(arranged["piece_id"], dtype=np.int32)
    n_pieces = len(arranged["piece_names"])

    def _outward_nrm(fi: int, loc_v: np.ndarray) -> np.ndarray:
        nrm = np.asarray(surf.normals[fi], dtype=np.float64)
        nl = float(np.linalg.norm(nrm))
        if nl > 1e-12:
            nrm = nrm / nl
        if surf._inside(loc_v + nrm * 0.002) and not surf._inside(loc_v - nrm * 0.002):
            nrm = -nrm
        return nrm

    for p_idx in range(n_pieces):
        v_ids = np.flatnonzero(pid == p_idx)
        if not len(v_ids):
            continue
        p_tris_mask = pid[tri[:, 0]] == p_idx
        p_tris = np.searchsorted(v_ids, tri[p_tris_mask])
        for _step in range(16):
            p_local = local[v_ids]
            ct = BVHTree.FromPolygons(p_local.tolist(), p_tris.tolist(), all_triangles=True)
            overlaps = ct.overlap(surf._bvh)
            has_in = any(surf._inside(pt) for pt in p_local)
            hit = None if overlaps else surf._face_hit(p_local, p_tris.astype(np.int64))
            if not overlaps and not has_in and hit is None:
                break
            vec = np.zeros(3, dtype=np.float64)
            for _cf, bf in overlaps:
                vec += _outward_nrm(int(bf), body_centroids[int(bf)])
            if has_in:
                for pt in p_local:
                    if surf._inside(pt):
                        hl, _, fi, _ = surf._bvh.find_nearest(pt)
                        if hl is not None:
                            vec += _outward_nrm(int(fi), np.asarray(hl, dtype=np.float64))
            if hit is not None:
                hl, _, fi, _ = surf._bvh.find_nearest(hit[1])
                if hl is not None:
                    vec += _outward_nrm(int(fi), np.asarray(hl, dtype=np.float64))
            vlen = float(np.linalg.norm(vec))
            if vlen > 1e-6:
                direction = vec / vlen
            else:
                c_pos = p_local.mean(axis=0)
                direction = np.array([c_pos[0], c_pos[1], -0.4], dtype=np.float64)
                direction /= max(float(np.linalg.norm(direction)), 1e-6)
            local[v_ids] = p_local + direction[None, :] * 0.004

    arranged["x0_m"] = (local + surf.origin[None, :]).astype(arranged["x0_m"].dtype)


def apply_universal_arrange(
    scene,
    *,
    mode: str = "smart",
    slot_overrides: dict | None = None,
    clearance_mm: float = 12.0,
    layer_step_mm: float = 8.0,
) -> dict:
    """Arrange ANY garment synchronously onto its collision avatar and commit into material-space authority."""
    from . import precise_tryon
    if live_cloth.state(scene) != "IDLE" or precise_tryon.busy(scene):
        raise ValueError("请先结束当前实时试衣或后台精算，再执行通用人体摆位。")
    doc = api.view(scene)
    if not doc.get("pieces"):
        raise ValueError("当前场景没有可摆位的裁片。")
    piece_labels = {pid: p.get("name", pid) for pid, p in doc["pieces"].items()}
    merged = stored_slot_overrides(scene)
    if slot_overrides:
        for pid, ov in slot_overrides.items():
            merged[pid] = dict(merged.get(pid) or {}, **ov)
    with tempfile.TemporaryDirectory(prefix="gpw-uarrange-") as folder:
        info = gpu_scene.export_scene(scene, folder, backend="nedo", prepared_only=False)
        with np.load(info["geometry"], allow_pickle=False) as archive:
            data = dict(archive)
    bone_hints = universal_arrange.extract_armature_landmarks(scene.gpw_place.reference)
    arranged, report = universal_arrange.arrange_garment_data(
        data,
        slot_overrides=merged,
        piece_labels=piece_labels,
        default_clearance_mm=clearance_mm,
        default_layer_step_mm=layer_step_mm,
        mode=mode,
        bone_hints=bone_hints,
    )
    _ensure_avatar_clearance(arranged, min_gap_mm=max(float(clearance_mm) * 0.65, 6.0))
    _store_committed(scene, arranged)
    _redraw()
    return report


def apply_snap_piece_to_seam(
    scene,
    piece_id: str,
    *,
    target_pieces: list[str] | None = None,
    max_stretch_ratio: float = 1.50,
    clearance_mm: float = 6.0,
) -> dict:
    """Non-physics Part-to-Seam: snap one piece to its sewn partners and commit into material authority."""
    from . import precise_tryon
    if live_cloth.state(scene) != "IDLE" or precise_tryon.busy(scene):
        raise ValueError("请先结束当前实时试衣或后台精算，再贴合目标缝边。")
    with tempfile.TemporaryDirectory(prefix="gpw-snap-") as folder:
        info = gpu_scene.export_scene(scene, folder, backend="nedo", prepared_only=False)
        with np.load(info["geometry"], allow_pickle=False) as archive:
            data = dict(archive)
    arranged, report = universal_arrange.snap_piece_to_seam_data(
        data,
        piece_id,
        target_pieces=target_pieces,
        max_stretch_ratio=max_stretch_ratio,
        clearance_mm=clearance_mm,
    )
    _store_committed(scene, arranged)
    _redraw()
    return report


def apply_push_piece_outside(
    scene,
    piece_ids,
    *,
    clearance_mm: float = 8.0,
    target_pieces: list[str] | None = None,
) -> dict:
    """Non-physics Move Outside: push selected piece(s) outward past neighboring cloth layers."""
    from . import precise_tryon
    if live_cloth.state(scene) != "IDLE" or precise_tryon.busy(scene):
        raise ValueError("请先结束当前实时试衣或后台精算，再执行叠层一键外移。")
    pids = [piece_ids] if isinstance(piece_ids, str) else list(piece_ids)
    with tempfile.TemporaryDirectory(prefix="gpw-outside-") as folder:
        info = gpu_scene.export_scene(scene, folder, backend="nedo", prepared_only=False)
        with np.load(info["geometry"], allow_pickle=False) as archive:
            data = dict(archive)
    arranged, report = universal_arrange.push_piece_outside_data(
        data,
        pids,
        clearance_mm=clearance_mm,
        target_pieces=target_pieces,
    )
    _store_committed(scene, arranged)
    _redraw()
    return report


def has_stale_placement(scene):
    return _AUTHORITY in scene and bool(scene.get(_STALE))


def committed_view_token(scene,pid):
    """Identity of the actual managed surface, including after remesh and undo."""
    if _AUTHORITY not in scene or pid not in scene.get(_AUTHORITY_PIECES,_KNIT_PANELS):return None
    record=piece_mesh._records(scene).get(pid)
    return record["fingerprint"] if record else None


def _stored(scene):
    raw=scene.get(_AUTHORITY)
    if not raw:return None
    with np.load(io.BytesIO(base64.b64decode(raw)),allow_pickle=False) as archive:
        return dict(archive)


def _encode_placement(scene,d):
    doc=api.view(scene)
    names=d["piece_names"].tolist()
    shapes,poses=zip(*(piece_mesh._targets(doc["pieces"][p],doc["placements"][p],1.,
                                          material_placement=True) for p in names))
    buf=io.BytesIO()
    np.savez_compressed(buf,piece_names=d["piece_names"],piece_id=d["piece_id"],rest_xy_m=d["rest_xy_m"],
                        tri=d["tri"],x0_m=d["x0_m"],shape=np.asarray(shapes),pose=np.asarray(poses))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def committed_coordinates(scene, piece, spatial, mesh):
    """Return the accepted material-space positions and whether confirmation became stale."""
    stored=_stored(scene)
    if stored is None or piece["id"] not in stored["piece_names"]:
        return None, False
    i=stored["piece_names"].tolist().index(piece["id"])
    signature = stored["shape"][i], stored["pose"][i]
    current = piece_mesh._targets(piece, spatial, 1., material_placement=True)
    if current != signature and piece_mesh._targets(piece, spatial, 1.) != signature:
        return None, True
    from mathutils.bvhtree import BVHTree
    ids=np.flatnonzero(stored["piece_id"]==i)
    u=stored["rest_xy_m"][ids]*1000
    f=np.searchsorted(ids,stored["tri"][stored["piece_id"][stored["tri"][:,0]]==i])
    rest=np.asarray(piece_mesh._rest(mesh),dtype=float).reshape(-1,3)[:,:2]
    if len(u)==len(rest) and np.allclose(u,rest,rtol=0,atol=1e-5):
        coords=stored["x0_m"][ids]
    else:
        tree=BVHTree.FromPolygons(np.column_stack([u,np.zeros(len(u))]).tolist(),f.tolist(),all_triangles=True)
        face_uv=u[f]
        inv=np.linalg.inv((face_uv[:,1:]-face_uv[:,:1]).transpose(0,2,1))
        nearest=[tree.find_nearest((p[0],p[1],0.)) for p in rest]
        faces=np.array([hit[2] for hit in nearest])
        sampled=np.array([hit[0][:2] for hit in nearest])
        w=np.einsum("ijk,ik->ij",inv[faces],sampled-face_uv[faces,0])
        w=np.column_stack([1-w.sum(1),w])
        coords=np.einsum("ij,ijk->ik",w,stored["x0_m"][ids[f[faces]]])
    if not np.isfinite(coords).all():raise ValueError("联合摆位的材料空间插值无效。")
    return np.ascontiguousarray(coords, dtype=np.float32).ravel(), False


def _fingerprint(d):
    h=hashlib.sha256()
    for key in sorted(d):
        a=np.ascontiguousarray(d[key])
        h.update(repr((key,a.shape,a.dtype.str)).encode());h.update(a.tobytes())
    return h.hexdigest()


def _export(scene,directory):
    doc=api.view(scene)
    roots,cuts=joint_cut_charts.layout(doc,_KNIT_PANELS)
    if live_cloth.state(scene)!="IDLE":
        raise ValueError("正在试衣，须先结束试衣再摆位。")
    info=gpu_scene.export_scene(scene,directory,include_seam_paths=True,include_seam_observations=True)
    with np.load(info["geometry"],allow_pickle=False) as packed:
        d=dict(packed)
    boundary,paths=info["seam_paths"]
    if not paths:
        raise ValueError("五片联合摆位需要先启用各片之间的配缝。")
    offsets={p["id"]:p["offset"] for p in info["pieces"]}
    joint_cut_charts.export_charts(d,roots,cuts,boundary,paths,offsets)
    for side in ("L","R"):
        role="sleeve-"+side
        cuffs=[p for p in offsets if roots.get(p,p)==role and "wrist" in boundary[p]]
        if len(cuffs)!=1:
            raise ValueError(f"{side} 袖口已改变，请先确认完整腕口净边。")
        p=cuffs[0]
        d["cuff_"+side+"_idx"]=np.array([offsets[p]+i for _,i in boundary[p]["wrist"]],dtype=np.int32)
    if scene.gpw_joint_use_wrists:
        reference=scene.gpw_place.reference
        rig=reference.find_armature() if reference else None
        if rig is None:
            raise ValueError("按人台双腕摆位需要带骨架的碰撞人台。可改用袖片原摆位。")
        depsgraph=bpy.context.evaluated_depsgraph_get()
        skeleton=rig.evaluated_get(depsgraph)
        from types import SimpleNamespace
        skin=SimpleNamespace(vertices=d["body_x_m"]*1000,triangles=d["body_tri"])
        if scene.gpw_joint_forearm_L==scene.gpw_joint_forearm_R:raise ValueError("两只袖口需要选不同的前臂骨。")
        for side in ("L","R"):
            name=getattr(scene,"gpw_joint_forearm_"+side)
            bone=skeleton.pose.bones.get(name)
            if bone is None:raise ValueError(f"人台上找不到前臂骨 {name}，请选肘到腕的骨骼。")
            elbow,wrist=(np.asarray(skeleton.matrix_world@point)*1000 for point in (bone.head,bone.tail))
            axis=limb_fit._unit(wrist-elbow)
            _,ring=limb_fit._slice(skin,wrist,axis,on_surface=False)
            d["wrist_section_"+side+"_m"]=ring*.001
        if d["wrist_section_L_m"][:,0].mean()<=d["wrist_section_R_m"][:,0].mean():
            raise ValueError("双腕与当前正面摆位的左右方向不符，请检查前臂骨和人台朝向。")
    return d


def _runtime(scene):
    from . import gpu_playback
    py = gpu_playback.interpreter()
    if py is None:
        raise ValueError("尚未找到 NeDO / Warp GPU 运行时，请安装内置 Warp 的完整扩展包，或在扩展偏好设置中选择包含 NVIDIA Warp 的 Python。")
    return py.resolve()


def _close_worker(owner):
    _workers.pop(owner, None)


def _dispose(scene):
    job = _jobs.pop(scene.as_pointer(), None)
    if job and "temp" in job:
        job["temp"].cleanup()
    _redraw()


def begin(scene):
    """Run unified local smart body-surface arrangement (and optional NeDO short pre-drape), zero PPF dependency."""
    from . import automatic_fit
    if automatic_fit.busy(scene):
        raise ValueError("正在自动试穿，请先取消试穿。")
    if scene.as_pointer() in _jobs:
        _dispose(scene)
    start = perf_counter()
    report = apply_universal_arrange(
        scene,
        mode="smart",
        clearance_mm=float(getattr(scene, "gpw_slot_clearance_mm", 12.0)),
        layer_step_mm=float(getattr(scene, "gpw_slot_layer_step_mm", 8.0)),
    )
    _jobs[scene.as_pointer()] = dict(
        scene=scene, owner=scene.session_uid, start=start,
        ready=True, seconds=perf_counter() - start, report=report,
        status="已完成本地智能包裹摆位",
    )
    _redraw()


def _quality(d):
    f = d["tri"]; uv = d["rest_xy_m"][f]; x = d["x0_m"][f]
    s = np.linalg.svd((x[:, 1:] - x[:, :1]).transpose(0, 2, 1) @ np.linalg.inv((uv[:, 1:] - uv[:, :1]).transpose(0, 2, 1)), compute_uv=False)[:, 0]
    area = np.abs(np.linalg.det(uv[:, 1:] - uv[:, :1]))
    return dict(stretch_p95=float(np.percentile(s, 95)), stretch_max=float(s.max()),
                area_above_20=float(area[s > 1.2].sum() / area.sum()))


def finish(scene):
    return _jobs.get(scene.as_pointer(), dict(ready=True, status="已完成本地智能包裹摆位"))


def apply(scene, *, expected_job=None):
    _jobs.pop(scene.as_pointer(), None)
    _redraw()


def prepared_placement_inputs(scene):
    """Read the current signed material point order for an agent's arrangement."""
    with tempfile.TemporaryDirectory(prefix="gpw-prepared-placement-") as folder:
        info = gpu_scene.export_scene(scene, folder, backend="nedo", prepared_only=True)
        with np.load(info["geometry"], allow_pickle=False) as archive:
            data = dict(archive)
    return data, _fingerprint(data)


def commit_prepared_placement(scene, positions, *, expected_fingerprint):
    """Confirm a checked detached placement against the current prepared paper mesh."""
    from . import automatic_fit, precise_tryon

    if (live_cloth.state(scene) != "IDLE" or scene.as_pointer() in _jobs
            or automatic_fit.busy(scene) or precise_tryon.busy(scene)):
        raise ValueError("请结束当前试衣或摆位预览，再提交已准备的联合摆位。")
    data, fingerprint = prepared_placement_inputs(scene)
    if fingerprint != expected_fingerprint:
        raise ValueError("人台、初摆、纸样或配缝已变化，请重新准备联合摆位。")
    positions = np.asarray(positions, dtype=np.float32).astype(float)
    if positions.shape != data["x0_m"].shape or not np.isfinite(positions).all() or not len(data["body_tri"]):
        raise ValueError("联合摆位需要有效的人台和与纸样点序一致的有限坐标。")
    data["x0_m"] = positions
    checks = _validate(data, [])
    if not checks["verified"] or checks["reasons"]:
        raise ValueError(" ".join(checks["reasons"]))
    _store_committed(scene, data)
    return checks


def _store_committed(scene,d):
    records=piece_mesh._records(scene);updates=[]
    names=d["piece_names"].tolist()
    for i,pid in enumerate(names):
        obj=piece_mesh.object_for(scene,pid);record=records[pid]
        piece_mesh._check_protected(obj,record)
        points=np.ascontiguousarray(d["x0_m"][d["piece_id"]==i],dtype=np.float32).ravel()
        if points.size!=3*len(obj.data.vertices):raise ValueError("裁片网格已更换。")
        updates.append(piece_mesh._Update(pid,obj,dict(record),coords=points,
                                         previous_coords=piece_mesh._coordinates(obj.data)))
    previous=scene.get(_AUTHORITY)
    scene[_AUTHORITY]=_encode_placement(scene,d)
    try:piece_mesh._apply(scene,records,updates,piece_mesh._requests(scene))
    except BaseException:
        if previous is None:del scene[_AUTHORITY]
        else:scene[_AUTHORITY]=previous
        raise
    scene[_AUTHORITY_PIECES]=names
    if _STALE in scene:del scene[_STALE]
    scene.update_tag()
    piece_mesh._push_history("提交联合摆位")


def clear_placement(scene):
    from . import automatic_fit, precise_tryon, worn_grab
    if automatic_fit.busy(scene):raise ValueError("正在自动试穿，请先取消试穿再清除摆位。")
    if precise_tryon.busy(scene) or worn_grab.active(scene):
        raise ValueError("请先结束后台精算或已穿拉布，再清除联合摆位。")
    stored=_stored(scene)
    if stored is None:raise ValueError("本场景没有已提交的联合摆位。")
    if live_cloth.state(scene)!="IDLE" or scene.as_pointer() in _jobs:
        raise ValueError("请先结束试衣或取消预览，再清除联合摆位。")
    doc=api.view(scene);records=piece_mesh._records(scene);updates=[]
    for name in stored["piece_names"].tolist():
        if name not in doc["pieces"] or name not in records:continue
        obj=piece_mesh.object_for(scene,name);record=records[name]
        piece_mesh._check_protected(obj,record)
        mesh=obj.data
        stations=json.loads(mesh[piece_mesh.PLEAT_MAP]) if piece_mesh.PLEAT_MAP in mesh else None
        coords=piece_mesh._world_coordinates(doc["placements"][name],piece_mesh._rest(mesh),
                                             piece_mesh._triangles(mesh),doc["pieces"][name],stations)
        updates.append(piece_mesh._Update(name,obj,dict(record),coords=coords,
                                          previous_coords=piece_mesh._coordinates(mesh)))
    piece_mesh._apply(scene,records,updates,piece_mesh._requests(scene))
    del scene[_AUTHORITY]
    if _AUTHORITY_PIECES in scene:del scene[_AUTHORITY_PIECES]
    if _STALE in scene:del scene[_STALE]
    scene.update_tag()
    piece_mesh._push_history("清除联合摆位")
    _redraw()


def _redraw():
    wm=bpy.context.window_manager
    if wm:
        for window in wm.windows:
            for area in window.screen.areas:
                if area.type=="VIEW_3D":area.tag_redraw()


def _poll():
    working=False
    for key,job in list(_jobs.items()):
        try:job["scene"].as_pointer()
        except ReferenceError:
            _close_worker(job["owner"])
            job["temp"].cleanup()
            del _jobs[key]
            continue
        if job["ready"] or job.get("error"):continue
        finish(job["scene"])
        working|=not job["ready"] and not job.get("error")
    now=perf_counter()
    for owner,worker in list(_workers.items()):
        idle=worker["idle_since"]
        if idle is not None and now-idle>=_idle_seconds:
            _close_worker(owner)
    if working:return .15
    return 1. if _workers else None


def _overlay():
    import gpu
    from gpu_extras.batch import batch_for_shader
    from . import workspace
    if workspace.role(bpy.context)!="3D":return
    scene=bpy.context.scene
    job=_jobs.get(scene.as_pointer()) if scene else None
    if not job or not job.get("ready"):return
    if "batch" not in job:
        d=job["data"]
        shader=gpu.shader.from_builtin("UNIFORM_COLOR")
        batch=batch_for_shader(shader,"TRIS",{"pos":d["x0_m"]},indices=d["tri"])
        job.update(shader=shader,batch=batch)
    shader=job["shader"]
    gpu.state.blend_set("ALPHA");gpu.state.depth_test_set("LESS_EQUAL")
    try:
        shader.bind();shader.uniform_float("color",(.15,.65,.72,.65));job["batch"].draw(shader)
    finally:gpu.state.depth_test_set("NONE");gpu.state.blend_set("NONE")


class GPW_OT_joint_preview(bpy.types.Operator):
    bl_idname="gpw.joint_arrange_preview";bl_label="针织联合摆位预览"
    bl_description="生成五片针织上衣的联合包裹预览，确认无穿插后再提交摆位"
    def execute(self,context):
        try:begin(context.scene)
        except Exception as exc:self.report({"ERROR"},str(exc));return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_joint_apply(bpy.types.Operator):
    bl_idname="gpw.joint_arrange_apply";bl_label="提交联合摆位"
    bl_description="确认并提交当前检查通过的联合摆位结果到三维裁片"
    def execute(self,context):
        try:apply(context.scene)
        except Exception as exc:self.report({"ERROR"},str(exc));return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_joint_cancel(bpy.types.Operator):
    bl_idname="gpw.joint_arrange_cancel";bl_label="取消联合预览"
    bl_description="放弃当前未提交的联合摆位预览或中止自动试穿流程"
    def execute(self,context):
        from . import automatic_fit
        if automatic_fit.busy(context.scene):
            automatic_fit.cancel(context.scene)
            self.report({'INFO'}, automatic_fit.status(context.scene))
        else:
            _dispose(context.scene)
        return {"FINISHED"}


class GPW_OT_joint_clear(bpy.types.Operator):
    bl_idname="gpw.joint_arrange_clear";bl_label="清除已提交的联合摆位"
    bl_description = "返回当前纸样的原摆位，可重新自动摆位试穿"
    stale_only: bpy.props.BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        scene = context.scene
        try:
            if self.stale_only and not has_stale_placement(scene):
                raise ValueError("当前联合摆位未失效，请重新选择试穿入口。")
            clear_placement(scene)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_universal_arrange(bpy.types.Operator):
    bl_idname = "gpw.universal_arrange"
    bl_label = "通用人体曲面摆位"
    bl_description = "自动识别人台部位与缝合关系，对未包裹裁片或全衣执行防穿模人体曲面包裹并提交摆位"
    mode: bpy.props.EnumProperty(
        name="摆位模式",
        items=(
            ("SMART", "智能补包", "保留已摆稳的躯干/裤裙片，自动包裹未合拢的袖管、袖口或平摆裁片"),
            ("FULL", "全衣重包", "忽略原摆位，按部位槽位从纸样重新包裹整件服装"),
        ),
        default="SMART",
        options={'SKIP_SAVE'},
    )

    def execute(self, context):
        scene = context.scene
        try:
            rep = apply_universal_arrange(
                scene,
                mode=self.mode.lower(),
                clearance_mm=float(scene.gpw_slot_clearance_mm),
                layer_step_mm=float(scene.gpw_slot_layer_step_mm),
            )
            gaps = rep.get("seam_chord_summary") or {}
            msg = f"已完成 {rep['piece_count']} 片通用摆位"
            if "after_med_mm" in gaps:
                msg += f"（缝距中位 {gaps['before_med_mm']:.1f}→{gaps['after_med_mm']:.1f} mm）"
            self.report({"INFO"}, msg)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_snap_piece_to_seam(bpy.types.Operator):
    bl_idname = "gpw.snap_piece_to_seam"
    bl_label = "贴合目标缝边"
    bl_description = "不跑物理，把当前裁片沿其已启用的跨片缝边刚体对齐并柔性贴合到相邻裁片上"
    bl_options = {"REGISTER", "UNDO"}
    piece_id: bpy.props.StringProperty(name="裁片编号", default="", options={"SKIP_SAVE"})

    def execute(self, context):
        scene = context.scene
        pid = self.piece_id or scene.gpw_ui.active_id
        doc = api.view(scene)
        if not pid or pid not in doc.get("pieces", {}):
            self.report({"WARNING"}, "请先选中一张要贴合的裁片。")
            return {"CANCELLED"}
        try:
            rep = apply_snap_piece_to_seam(scene, pid)
            mode_zh = "柔性贴合" if rep["mode"] == "bent_to_seam" else "刚体保形贴合"
            self.report(
                {"INFO"},
                f"已完成「{doc['pieces'][pid]['name']}」{mode_zh}（缝距 {rep['before_med_gap_mm']:.1f}→{rep['after_med_gap_mm']:.1f} mm）",
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_push_piece_outside(bpy.types.Operator):
    bl_idname = "gpw.push_piece_outside"
    bl_label = "叠层一键外移"
    bl_description = "不跑物理，把当前裁片沿相邻最外层布料外法向平滑推出指定间距（默认 8 mm）以消除叠层穿插"
    bl_options = {"REGISTER", "UNDO"}
    piece_id: bpy.props.StringProperty(name="裁片编号", default="", options={"SKIP_SAVE"})
    clearance_mm: bpy.props.FloatProperty(name="外移间距 (mm)", default=8.0, min=1.0, max=40.0, options={"SKIP_SAVE"})

    def execute(self, context):
        scene = context.scene
        pid = self.piece_id or scene.gpw_ui.active_id
        doc = api.view(scene)
        if not pid or pid not in doc.get("pieces", {}):
            self.report({"WARNING"}, "请先选中一张要外移的裁片。")
            return {"CANCELLED"}
        try:
            rep = apply_push_piece_outside(scene, [pid], clearance_mm=float(self.clearance_mm))
            self.report(
                {"INFO"},
                f"已将「{doc['pieces'][pid]['name']}」外移（最大偏移 {rep['max_shift_mm']:.1f} mm）",
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_universal_slot_save(bpy.types.Operator):
    bl_idname = "gpw.universal_slot_save"
    bl_label = "保存当前裁片部位槽位"
    bl_description = "为当前活动裁片固定指定的包裹部位、叠穿层序和偏移参数"
    reset: bpy.props.BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        scene = context.scene
        pid = scene.gpw_ui.active_id
        doc = api.view(scene)
        if not pid or pid not in doc.get("pieces", {}):
            self.report({"WARNING"}, "请先选中一张裁片。")
            return {"CANCELLED"}
        if self.reset:
            set_slot_override(scene, pid, None)
            self.report({"INFO"}, f"已恢复「{doc['pieces'][pid]['name']}」为自动识别部位")
        else:
            set_slot_override(scene, pid, {
                "region": scene.gpw_slot_region,
                "layer": int(scene.gpw_slot_layer),
                "clearance_mm": float(scene.gpw_slot_clearance_mm),
                "layer_step_mm": float(scene.gpw_slot_layer_step_mm),
                "wrap_scale": float(scene.gpw_slot_wrap_scale),
                "z_shift_mm": float(scene.gpw_slot_z_shift_mm),
            })
            self.report({"INFO"}, f"已保存「{doc['pieces'][pid]['name']}」的摆位部位覆盖")
        return {"FINISHED"}


class GPW_PT_universal_arrange(bpy.types.Panel):
    bl_idname = "GPW_PT_universal_arrange"
    bl_label = "通用摆位与安排点"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "服装打板"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        # Integrated directly into the unified 摆位 stage of GPW_PT_controls.
        return False

    def draw(self, context):
        draw(self.layout, context)


def draw(layout, context):
    from . import automatic_fit, ui_chrome
    scene = context.scene
    if automatic_fit.busy(scene):
        ui_chrome.draw_wrapped_labels(layout, automatic_fit.status(scene) or "正在自动摆位试穿…", max_units=33.0, icon="TIME")
        row = layout.row()
        row.scale_y = 1.2
        row.operator("gpw.automatic_fit", text="取消试穿", icon="CANCEL").mode = "CANCEL"
        return

    card = layout.box()
    ui_chrome.draw_card_header(
        card,
        "一键人体曲面包裹摆位",
        icon="MOD_CLOTH",
        badge="已提交" if _AUTHORITY in scene else "未包裹",
    )
    if scene.get(_STALE):
        ui_chrome.draw_wrapped_labels(card, str(scene[_STALE]), max_units=32.0, icon="ERROR", alert=True)

    cta = card.row(align=True)
    cta.scale_y = 1.3
    cta.operator("gpw.universal_arrange", text="智能包裹摆位", icon="MOD_CLOTH").mode = "SMART"
    cta.operator("gpw.universal_arrange", text="全衣重包", icon="FILE_REFRESH").mode = "FULL"
    pre_row = card.row(align=True)
    pre_row.scale_y = 1.15
    pre_row.operator("gpw.snap_piece_to_seam", text="贴合目标缝边", icon="SNAP_EDGE")
    pre_row.operator("gpw.push_piece_outside", text="叠层一键外移", icon="EXPORT")
    if _AUTHORITY in scene:
        card.operator("gpw.joint_arrange_clear", text="还原初始摆位", icon="LOOP_BACK")

    doc = api.view(scene)
    pid = scene.gpw_ui.active_id
    if pid and pid in doc.get("pieces", {}):
        slot_box = layout.box()
        overrides = stored_slot_overrides(scene)
        cur = overrides.get(pid)
        ui_chrome.draw_card_header(
            slot_box,
            f"单片槽位 · {doc['pieces'][pid]['name']}",
            icon="MESH_DATA",
            badge="已自定义" if cur else "自动识别",
        )
        props = slot_box.column(align=True)
        props.use_property_split = True
        props.use_property_decorate = False
        props.prop(scene, "gpw_slot_region", text="包裹部位")
        props.prop(scene, "gpw_slot_layer", text="叠穿层序")
        props.prop(scene, "gpw_slot_wrap_scale", text="包裹系数")
        props.prop(scene, "gpw_slot_clearance_mm", text="贴体留距 (mm)")
        props.prop(scene, "gpw_slot_layer_step_mm", text="层间留距 (mm)")
        props.prop(scene, "gpw_slot_z_shift_mm", text="高度微调 (mm)")
        r3 = slot_box.row(align=True)
        r3.scale_y = 1.15
        r3.operator("gpw.universal_slot_save", text="应用到本片", icon="CHECKMARK").reset = False
        if cur:
            r3.operator("gpw.universal_slot_save", text="恢复自动", icon="X").reset = True


@persistent
def _clear(*_):
    for job in list(_jobs.values()):
        try:_dispose(job["scene"])
        except ReferenceError:pass
    _jobs.clear()
    _close_workers()


def _close_workers():
    for owner in list(_workers):
        _close_worker(owner)


def register():
    from . import automatic_fit
    global _draw_handle
    bpy.types.Scene.gpw_joint_python=bpy.props.StringProperty(name="备用离线 Python",subtype="FILE_PATH")
    bpy.types.Scene.gpw_joint_use_wrists=bpy.props.BoolProperty(name="长袖对齐人台腕关节",default=False,
        description="用两根前臂骨的腕端和皮肤截面放置袖口；关闭时沿用袖片的初摆高度")
    for side,label in (("L","左前臂"),("R","右前臂")):
        setattr(bpy.types.Scene,"gpw_joint_forearm_"+side,bpy.props.StringProperty(name=label,default="DEF-forearm."+side))
    bpy.types.Scene.gpw_slot_region = bpy.props.EnumProperty(name="包裹部位", items=universal_arrange.REGION_ITEMS, default="AUTO")
    bpy.types.Scene.gpw_slot_layer = bpy.props.IntProperty(name="叠穿层序", default=1, min=0, max=6)
    bpy.types.Scene.gpw_slot_clearance_mm = bpy.props.FloatProperty(name="贴体留距 (mm)", default=12.0, min=4.0, max=60.0)
    bpy.types.Scene.gpw_slot_layer_step_mm = bpy.props.FloatProperty(name="层间留距 (mm)", default=8.0, min=2.0, max=30.0)
    bpy.types.Scene.gpw_slot_wrap_scale = bpy.props.FloatProperty(name="包裹系数", default=1.0, min=0.5, max=1.8)
    bpy.types.Scene.gpw_slot_z_shift_mm = bpy.props.FloatProperty(name="高度微调 (mm)", default=0.0, min=-200.0, max=200.0)
    for cls in (GPW_OT_joint_preview,GPW_OT_joint_apply,GPW_OT_joint_cancel,GPW_OT_joint_clear,
                GPW_OT_universal_arrange,GPW_OT_snap_piece_to_seam,GPW_OT_push_piece_outside,
                GPW_OT_universal_slot_save,GPW_PT_universal_arrange):
        bpy.utils.register_class(cls)
    bpy.app.handlers.load_pre.append(_clear)
    bpy.utils.register_class(automatic_fit.GPW_OT_automatic_fit)
    for handlers in (bpy.app.handlers.undo_pre,bpy.app.handlers.redo_pre,bpy.app.handlers.load_pre,bpy.app.handlers.exit_pre):
        handlers.insert(0,automatic_fit.reset)
    atexit.register(_close_workers)
    if not bpy.app.background:_draw_handle=bpy.types.SpaceView3D.draw_handler_add(_overlay,(),"WINDOW","POST_VIEW")


def unregister():
    from . import automatic_fit
    global _draw_handle
    automatic_fit.reset()
    for handlers in (bpy.app.handlers.undo_pre,bpy.app.handlers.redo_pre,bpy.app.handlers.load_pre,bpy.app.handlers.exit_pre):
        if automatic_fit.reset in handlers:handlers.remove(automatic_fit.reset)
    if bpy.app.timers.is_registered(automatic_fit._poll):bpy.app.timers.unregister(automatic_fit._poll)
    bpy.utils.unregister_class(automatic_fit.GPW_OT_automatic_fit)
    _clear()
    atexit.unregister(_close_workers)
    if bpy.app.timers.is_registered(_poll):bpy.app.timers.unregister(_poll)
    if _draw_handle is not None:bpy.types.SpaceView3D.draw_handler_remove(_draw_handle,"WINDOW");_draw_handle=None
    if _clear in bpy.app.handlers.load_pre:bpy.app.handlers.load_pre.remove(_clear)
    for cls in (GPW_PT_universal_arrange,GPW_OT_universal_slot_save,GPW_OT_push_piece_outside,
                GPW_OT_snap_piece_to_seam,GPW_OT_universal_arrange,
                GPW_OT_joint_clear,GPW_OT_joint_cancel,GPW_OT_joint_apply,GPW_OT_joint_preview):
        bpy.utils.unregister_class(cls)
    for prop in ("gpw_slot_region","gpw_slot_layer","gpw_slot_clearance_mm","gpw_slot_layer_step_mm",
                 "gpw_slot_wrap_scale","gpw_slot_z_shift_mm","gpw_joint_python","gpw_joint_use_wrists"):
        if hasattr(bpy.types.Scene, prop):
            delattr(bpy.types.Scene, prop)
    for side in ("L","R"):
        if hasattr(bpy.types.Scene, "gpw_joint_forearm_"+side):
            delattr(bpy.types.Scene, "gpw_joint_forearm_"+side)
