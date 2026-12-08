"""P1-3 Commercial Garment Productivity Generators:
  1. One-click `generate_lining_from_shell`: clone draped shell panels inward by 2-3 mm
     into nested lining pieces with automatic sleeve-cap reduction, shrinkage, panel_layers,
     dressing_stage, satin PBR material, and internal/bagging seams.
  2. One-click `generate_pleat_array`: generate alternating Knife or Box pleat arrays
     with automatic local fine meshing (`particle_spacing_mm`).
  3. Built-in `run_a_to_i_pose_review`: smooth 24-30 frame A-pose to relaxed I-pose
     arm-lowering transition from a settled static review for natural studio presentation.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from time import perf_counter, sleep

import bpy
from mathutils import Euler
import numpy as np

from . import (
    api, craft_state, fabric_presets, geometry, joint_arrangement_ui,
    piece_mesh, pleat_transaction, precise_tryon, seams,
)


def _offset_mesh_along_normals(obj: bpy.types.Object, offset_m: float) -> None:
    """Move a cloth piece mesh smoothly along its vertex normals (negative = inward toward body)."""
    mesh = obj.data
    if mesh is None or not len(mesh.vertices):
        return
    mesh.update()
    nv = len(mesh.vertices)
    co = np.empty(nv * 3, dtype=np.float32)
    nrm = np.empty(nv * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    mesh.vertices.foreach_get("normal", nrm)
    pts = co.reshape(nv, 3)
    ns = nrm.reshape(nv, 3)
    # Verify normal orientation relative to body centerline (X=0, Y=0)
    ctr = np.array([0.0, 0.0, float(pts[:, 2].mean())], dtype=np.float32)
    rad = pts - ctr[None, :]
    rad[:, 2] = 0.0
    if float(np.mean(np.sum(ns * rad, axis=1))) < 0.0:
        ns = -ns
    nlen = np.maximum(np.linalg.norm(ns, axis=1, keepdims=True), 1e-6)
    pts = pts + (ns / nlen) * float(offset_m)
    mesh.vertices.foreach_set("co", pts.astype(np.float32).ravel())
    mesh.update()


def generate_lining_from_shell(
    scene,
    shell_piece_ids: list[str] | tuple[str, ...],
    *,
    prefix: str = "liner-",
    inward_offset_mm: float = 2.5,
    cap_reduce_mm: float = 4.0,
    shrink_warp_pct: float = 95.0,
    shrink_weft_pct: float = 90.0,
    sleeve_shrink_pct: float = 86.0,
    fabric_preset_id: str = "preset_satin_lining_85",
    color_hex: str | None = "#B24E1E",
    auto_seams: bool = True,
    bagging_edge_keywords: tuple[str, ...] = ("hem", "cuff", "neck", "opening", "front", "collar", "下摆", "袖口", "领"),
    actor: str = "agent",
) -> dict:
    """Clone shell pieces into neatly nested lining pieces directly from the shell's 2D + draped 3D geometry."""
    doc = api.view(scene)
    pieces = doc.get("pieces") or {}
    valid_shells = [pid for pid in shell_piece_ids if pid in pieces]
    if not valid_shells:
        raise ValueError("请指定至少一片存在的表布裁片来生成里布。")

    raw = json.loads(scene[api.DOCUMENT_KEY])
    shell_to_liner: dict[str, str] = {}
    created_pieces: list[str] = []

    for spid in valid_shells:
        base_stem = spid
        for tok in ("shell-", "shell_", "表布-", "表布_"):
            if base_stem.startswith(tok):
                base_stem = base_stem[len(tok):]
                break
        lpid = f"{prefix}{base_stem}"
        if lpid in raw["pieces"]:
            i = 2
            while f"{lpid}_{i}" in raw["pieces"]:
                i += 1
            lpid = f"{lpid}_{i}"

        src_piece = deepcopy(raw["pieces"][spid])
        src_piece["id"] = lpid
        src_piece["name"] = f"{src_piece.get('name', spid)} · 里布"
        # Strip darts/pleats from lining copy if not needed, and slightly trim sleeve cap height
        is_sleeve = any(tok in spid.lower() for tok in ("sleeve", "arm", "袖"))
        if is_sleeve and cap_reduce_mm > 0.0 and src_piece.get("points"):
            ys = [float(pt["y"]) for pt in src_piece["points"]]
            y_min, y_max = min(ys), max(ys)
            span_y = max(y_max - y_min, 1.0)
            for pt in src_piece["points"]:
                frac = (float(pt["y"]) - y_min) / span_y
                if frac > 0.65:
                    pt["y"] = round(float(pt["y"]) - float(cap_reduce_mm) * ((frac - 0.65) / 0.35), 3)
        raw["pieces"][lpid] = src_piece
        if spid in (raw.get("placements") or {}):
            raw["placements"][lpid] = deepcopy(raw["placements"][spid])
        layers = raw.setdefault("panel_layers", {})
        layers[lpid] = 0
        layers.setdefault(spid, 2)
        if layers[spid] <= 0:
            layers[spid] = 2
        shell_to_liner[spid] = lpid
        created_pieces.append(lpid)

    raw["revision"] = int(raw.get("revision", 0)) + 1
    scene[api.DOCUMENT_KEY] = json.dumps(raw, ensure_ascii=False)
    api._forget_evaluated()

    # Generate meshes & copy draped 3D vertices from shell inward by `inward_offset_mm`!
    piece_mesh.sync(scene, created_pieces, actor=actor, push_undo=False)
    records = json.loads(scene.get(piece_mesh.SCENE_KEY, "{}"))
    inward_m = -abs(float(inward_offset_mm)) * 0.001
    for spid, lpid in shell_to_liner.items():
        sobj = piece_mesh.object_for(scene, spid)
        lobj = piece_mesh.object_for(scene, lpid)
        if sobj is None or lobj is None or sobj.data is None or lobj.data is None:
            continue
        if len(sobj.data.vertices) == len(lobj.data.vertices):
            co = np.empty(len(sobj.data.vertices) * 3, dtype=np.float32)
            sobj.data.vertices.foreach_get("co", co)
            lobj.data.vertices.foreach_set("co", co)
            lobj.data.update()
        _offset_mesh_along_normals(lobj, inward_m)
        if lpid in records:
            records[lpid]["fingerprint"] = piece_mesh._digest(lobj.data, cache=False)
    scene[piece_mesh.SCENE_KEY] = piece_mesh._json(records)
    piece_mesh._record_cache.pop(scene.as_pointer(), None)
    for k in (joint_arrangement_ui._STALE, getattr(joint_arrangement_ui, "_READY", "")):
        if k and k in scene:
            del scene[k]

    # Configure inside-out dressing stages, safe lining shrinkages & slim render thickness
    st_updates = {}
    for spid, lpid in shell_to_liner.items():
        is_sleeve = any(tok in spid.lower() for tok in ("sleeve", "arm", "袖"))
        st_updates[lpid] = dict(
            dressing_stage=1,
            shrink_warp_pct=float(sleeve_shrink_pct if is_sleeve else shrink_warp_pct),
            shrink_weft_pct=float(sleeve_shrink_pct if is_sleeve else shrink_weft_pct),
            render_thickness_mm=0.30,
        )
        cur_s = craft_state.piece_state(api.view(scene), spid)
        if int(cur_s.get("dressing_stage", 0)) < 2:
            st_updates[spid] = dict(dressing_stage=2)
    api.set_piece_states(scene, st_updates, actor=actor)

    # Bind satin lining physical + PBR preset
    if fabric_preset_id and fabric_preset_id in fabric_presets.PRESET_MAP:
        fabric_presets.apply_preset(
            scene, fabric_preset_id, piece_ids=created_pieces, color_hex=color_hex, bind_pbr=True, actor=actor,
        )

    # Automatically mirror internal shell-to-shell seams onto lining-to-lining + create bagging seams
    created_seams = []
    if auto_seams:
        cur_doc = api.view(scene)
        existing_seams = cur_doc.get("seams") or {}
        bagging_kw = tuple(k.lower() for k in bagging_edge_keywords)
        for sid, srec in list(existing_seams.items()):
            if not srec.get("enabled", True) or not srec.get("valid", True):
                continue
            pa, pb = srec["a"]["piece"], srec["b"]["piece"]
            if pa in shell_to_liner and pb in shell_to_liner:
                new_sid = f"liner_{sid}"
                if new_sid not in cur_doc.get("seams", {}):
                    def _clean_side(side_rec, new_pid):
                        out_s = dict(piece=new_pid, reverse=bool(side_rec.get("reverse", False)))
                        if side_rec.get("chain"):
                            out_s["chain"] = list(side_rec["chain"])
                        else:
                            out_s["edge"] = side_rec["edge"]
                        return out_s
                    try:
                        seams.put(scene, dict(
                            id=new_sid,
                            a=_clean_side(srec["a"], shell_to_liner[pa]),
                            b=_clean_side(srec["b"], shell_to_liner[pb]),
                            enabled=True,
                            ease_confirmed=True,
                        ), actor=actor)
                        created_seams.append(new_sid)
                    except ValueError:
                        pass
        # Create perimeter bagging seams along hem/cuff/neck/opening edges (or mirror onto adjacent trim if shell edge is occupied)
        cur_doc = api.view(scene)
        for spid, lpid in shell_to_liner.items():
            for edge in cur_doc["pieces"][spid].get("edges", ()):
                eid = edge["id"]
                if any(kw in eid.lower() for kw in bagging_kw):
                    bsid = f"bag_{lpid}_{eid}"
                    if bsid not in cur_doc.get("seams", {}):
                        try:
                            seams.put(scene, dict(
                                id=bsid,
                                a=dict(piece=spid, edge=eid, reverse=False),
                                b=dict(piece=lpid, edge=eid, reverse=False),
                                enabled=True,
                                ease_confirmed=True,
                            ), actor=actor)
                            created_seams.append(bsid)
                        except ValueError:
                            pass

    return {
        "shell_to_liner": shell_to_liner,
        "created_pieces": created_pieces,
        "created_seams": created_seams,
        "inward_offset_mm": float(inward_offset_mm),
        "cap_reduce_mm": float(cap_reduce_mm),
    }


def generate_pleat_array(
    scene,
    piece_id: str,
    *,
    start_edge_id: str,
    end_edge_id: str,
    kind: str = "KNIFE",
    count: int = 5,
    start_margin_mm: float = 10.0,
    end_margin_mm: float = 10.0,
    angle_deg: float = 72.0,
    stitch_start_mm: float = 55.0,
    strength: float = 1.8,
    fine_spacing_mm: float | None = 5.5,
    id_prefix: str = "pleat_arr",
    actor: str = "agent",
) -> dict:
    """One-click Knife or Box pleat array generator with alternating mountain/valley creases & fine local meshing."""
    doc = api.view(scene)
    piece = (doc.get("pieces") or {}).get(piece_id)
    if piece is None:
        raise ValueError(f"找不到裁片 {piece_id}，无法生成百褶/工字褶。")
    kind_u = str(kind).upper()
    if kind_u not in ("KNIFE", "BOX_IN", "BOX_OUT"):
        raise ValueError("褶型须为 KNIFE（刀褶）、BOX_IN（内工字褶）或 BOX_OUT（外工字褶）。")
    if count < 1 or count > 24:
        raise ValueError("褶数须在 1 至 24 之间。")

    def _edge_len(eid: str) -> float:
        for i, e in enumerate(piece["edges"]):
            if e["id"] == eid:
                return float(geometry._curve(piece, i).length(0.0, 1.0))
        raise ValueError(f"裁片「{piece['name']}」找不到边 {eid}。")

    len_s = _edge_len(start_edge_id)
    len_e = _edge_len(end_edge_id)
    usable_s = len_s - 2.0 * float(start_margin_mm)
    usable_e = len_e - 2.0 * float(end_margin_mm)
    if usable_s <= 4.0 or usable_e <= 4.0:
        raise ValueError("起止边扣除边距后过短，请缩小边距或改选更长的边。")

    # Build alternating mountain/valley crease stations
    n_lines = count * 2 if kind_u == "KNIFE" else count * 4
    s_positions = np.linspace(float(start_margin_mm), len_s - float(start_margin_mm), n_lines).tolist()
    e_positions = np.linspace(len_e - float(end_margin_mm), float(end_margin_mm), n_lines).tolist()
    ang_m = float(angle_deg)
    ang_v = 360.0 - float(angle_deg)

    created_ids = []
    for idx in range(n_lines):
        if kind_u == "KNIFE":
            ang = ang_m if (idx % 2 == 0) else ang_v
        elif kind_u == "BOX_OUT":
            ang = (ang_m, ang_v, ang_v, ang_m)[idx % 4]
        else:  # BOX_IN
            ang = (ang_v, ang_m, ang_m, ang_v)[idx % 4]
        rid = f"{id_prefix}_{idx + 1}"
        rec = dict(
            id=rid,
            name=f"{kind_u}褶线{idx + 1}",
            kind="CREASE",
            add_side="RIGHT",
            depth_mm=0.0,
            count=1,
            pitch_mm=20.0,
            angle_deg=ang,
            end_angle_deg=ang,
            strength=float(strength),
            reverse=False,
            arrange=False,
            stitch_start_mm=float(stitch_start_mm) if idx % 2 == 0 else 0.0,
            stitch_end_mm=0.0,
            start=dict(edge_id=start_edge_id, along_mm=round(s_positions[idx], 2)),
            end=dict(edge_id=end_edge_id, along_mm=round(e_positions[idx], 2)),
        )
        pleat_transaction.commit(scene, piece_id, rec, "upsert", actor)
        created_ids.append(rid)

    remeshed_spacing = None
    if fine_spacing_mm is not None and float(fine_spacing_mm) > 0:
        api.set_piece_spacings(scene, {piece_id: float(fine_spacing_mm)}, preserve_shape=True, actor=actor)
        remeshed_spacing = float(fine_spacing_mm)

    return {
        "piece_id": piece_id,
        "kind": kind_u,
        "pleat_count": int(count),
        "crease_lines_created": len(created_ids),
        "ids": created_ids,
        "fine_spacing_mm": remeshed_spacing,
    }


def _find_upper_arm_bones(arm_obj) -> tuple[object | None, object | None]:
    if arm_obj is None or arm_obj.pose is None:
        return None, None
    helper_prefixes = ("org-", "def-", "mch-", "vis_", "wgt-")
    fk_l = ("upper_arm_fk.l", "upperarm_fk.l", "upper_arm_fk_l")
    fk_r = ("upper_arm_fk.r", "upperarm_fk.r", "upper_arm_fk_r")
    l_toks = ("upper_arm.l", "upperarm_l", "mixamorig:leftarm", "l_upperarm", "leftarm", "arm.l", "arm_l")
    r_toks = ("upper_arm.r", "upperarm_r", "mixamorig:rightarm", "r_upperarm", "rightarm", "arm.r", "arm_r")

    def _pick(fk_toks, gen_toks):
        # Tier 1: Explicit Rigify / modular FK control bone
        for pb in arm_obj.pose.bones:
            low = pb.name.lower().replace(" ", "")
            if any(low == t or low.endswith(t) for t in fk_toks):
                return pb
        # Tier 2: Clean non-helper control bone
        for pb in arm_obj.pose.bones:
            low = pb.name.lower().replace(" ", "")
            if low.startswith(helper_prefixes):
                continue
            if any(low == t or low.endswith(t) or t in low for t in gen_toks):
                return pb
        # Tier 3: Fallback (for DEF-only skeletons without control rig)
        for pb in arm_obj.pose.bones:
            low = pb.name.lower().replace(" ", "")
            if any(low == t or low.endswith(t) or t in low for t in gen_toks):
                return pb
        return None

    return _pick(fk_l, l_toks), _pick(fk_r, r_toks)


def run_a_to_i_pose_review(
    scene,
    *,
    static_review=None,
    transition_frames: int = 24,
    settle_end_frames: int = 6,
    drop_angle_deg: float = 17.0,
    timeout_s: float = 300.0,
) -> dict:
    """Smoothly interpolate avatar arms from standing A-pose into a relaxed studio I-pose
    using worn-start NeDO motion simulation, then restore the avatar's original action."""
    avatar_obj = getattr(scene, "gpw_motion_source", None) or scene.gpw_place.reference
    if avatar_obj is None:
        raise ValueError("当前场景缺少人台对象，无法执行 A 姿转 I 姿审样。")
    arm_obj = avatar_obj.find_armature()
    if arm_obj is None and scene.gpw_place.reference is not None:
        avatar_obj = scene.gpw_place.reference
        arm_obj = avatar_obj.find_armature()
    if arm_obj is None:
        raise ValueError("当前人台未绑定骨架，无法自动生成 A 姿转 I 姿过渡动作。")
    bone_l, bone_r = _find_upper_arm_bones(arm_obj)
    if bone_l is None or bone_r is None:
        raise ValueError("未在骨架中找到左右上臂骨骼（upper_arm_fk.L / upper_arm.L），无法执行 A 转 I 姿。")

    if static_review is None:
        static_review = scene.get(precise_tryon.STATIC_RESULT)
    if static_review is None:
        raise ValueError("请先完成静立 A 姿试穿，再启动 A 姿转 I 姿过渡审样。")

    total_frames = max(12, int(transition_frames)) + max(2, int(settle_end_frames))
    if arm_obj.animation_data is None:
        arm_obj.animation_data_create()
    prev_action = arm_obj.animation_data.action
    prev_slot = getattr(arm_obj.animation_data, "action_slot", None)
    prev_use_nla = getattr(arm_obj.animation_data, "use_nla", True)
    prev_f0, prev_f1 = scene.frame_start, scene.frame_end
    prev_use_pr = scene.use_preview_range
    prev_cur = scene.frame_current
    prev_preset = getattr(scene, "gpw_nedo_preset", "fine")
    prev_win_scene = bpy.context.window.scene if getattr(bpy.context, "window", None) else None
    ik_fk_restore: list[tuple[object, object]] = []

    temp_action = bpy.data.actions.new(name="__gpw_a_to_i_pose_temp")
    try:
        if prev_win_scene is not None and prev_win_scene != scene:
            bpy.context.window.scene = scene
        # Ensure Rigify arm limbs are driven by FK controls during the transition
        for pname in ("upper_arm_parent.L", "upper_arm_parent.R"):
            pbone = arm_obj.pose.bones.get(pname)
            if pbone is not None and "IK_FK" in pbone:
                ik_fk_restore.append((pbone, pbone["IK_FK"]))
                pbone["IK_FK"] = 1.0

        # Capture starting A-pose rotations & world orientation at frame 1
        scene.frame_set(1)
        bpy.context.view_layer.update()
        orig_quats = (bone_l.rotation_quaternion.copy(), bone_r.rotation_quaternion.copy())
        orig_euls = (bone_l.rotation_euler.copy(), bone_r.rotation_euler.copy())
        world_mats = (
            (arm_obj.matrix_world @ bone_l.matrix).to_3x3(),
            (arm_obj.matrix_world @ bone_r.matrix).to_3x3(),
        )
        # Measure actual arm abduction angle from vertical (-Z) so arms never swing past vertical into torso
        h_l = arm_obj.matrix_world @ bone_l.head
        t_l = arm_obj.matrix_world @ bone_l.tail
        vec_l = t_l - h_l
        arm_abduct_deg = math.degrees(math.atan2(abs(float(vec_l.x)), max(abs(float(vec_l.z)), 1e-4)))
        effective_drop_deg = min(float(drop_angle_deg), max(6.0, arm_abduct_deg - 4.0)) if arm_abduct_deg > 10.0 else float(drop_angle_deg)
        drop_rad = math.radians(effective_drop_deg)

        arm_obj.animation_data.use_nla = False
        arm_obj.animation_data.action = temp_action
        if hasattr(arm_obj.animation_data, "action_slot"):
            arm_obj.animation_data.action_slot = None

        for fi in range(1, total_frames + 1):
            u = min(1.0, max(0.0, (fi - 1) / max(float(transition_frames), 1.0)))
            s = u * u * (3.0 - 2.0 * u)
            scene.frame_set(fi)
            for pb, sign, oq, oe, wm in (
                (bone_l, +1.0, orig_quats[0], orig_euls[0], world_mats[0]),
                (bone_r, -1.0, orig_quats[1], orig_euls[1], world_mats[1]),
            ):
                # Rotate around world +Y (sign=+1 lowers +X left arm toward torso, sign=-1 lowers -X right arm)
                rot_world_y = Euler((0.0, sign * drop_rad * s, 0.0), "XYZ").to_matrix()
                delta_local = (wm.inverted() @ rot_world_y @ wm).to_quaternion()
                if pb.rotation_mode == "QUATERNION":
                    pb.rotation_quaternion = oq @ delta_local
                    pb.keyframe_insert(data_path="rotation_quaternion", frame=fi)
                else:
                    q_new = oe.to_quaternion() @ delta_local
                    pb.rotation_euler = q_new.to_euler(pb.rotation_mode)
                    pb.keyframe_insert(data_path="rotation_euler", frame=fi)

        scene.frame_start = 1
        scene.frame_end = total_frames
        scene.use_preview_range = False
        scene.frame_set(1)
        bpy.context.view_layer.update()
        if hasattr(scene, "gpw_nedo_preset"):
            scene.gpw_nedo_preset = "motion"

        t0 = perf_counter()
        precise_tryon.begin(scene, standing_only=False, refit_from=static_review)
        while precise_tryon.busy(scene) and (perf_counter() - t0) < timeout_s:
            rv = precise_tryon.finish(scene)
            if rv is not None:
                break
            sleep(0.15)
        if precise_tryon.busy(scene):
            precise_tryon.cancel(scene)
            raise TimeoutError(f"A 姿转 I 姿过渡精算超时（>{timeout_s:.0f}s）。")
        review = scene.get(precise_tryon.RESULT)
        if review is not None:
            review.frame_set(review.frame_end)
        return {
            "review_scene": review.name if review else None,
            "frames": total_frames,
            "requested_drop_angle_deg": float(drop_angle_deg),
            "effective_drop_angle_deg": round(effective_drop_deg, 2),
            "start_arm_abduct_deg": round(arm_abduct_deg, 2),
            "wall_s": round(perf_counter() - t0, 2),
            "bones_used": [bone_l.name, bone_r.name],
        }
    finally:
        for pbone, orig_v in ik_fk_restore:
            pbone["IK_FK"] = orig_v
        arm_obj.animation_data.action = prev_action
        if hasattr(arm_obj.animation_data, "action_slot") and prev_slot is not None:
            try:
                arm_obj.animation_data.action_slot = prev_slot
            except Exception:
                pass
        arm_obj.animation_data.use_nla = prev_use_nla
        bpy.data.actions.remove(temp_action, do_unlink=True)
        scene.frame_start = prev_f0
        scene.frame_end = prev_f1
        scene.use_preview_range = prev_use_pr
        scene.frame_set(prev_cur)
        if hasattr(scene, "gpw_nedo_preset"):
            scene.gpw_nedo_preset = prev_preset
        if prev_win_scene is not None and prev_win_scene != scene:
            try:
                bpy.context.window.scene = prev_win_scene
            except Exception:
                pass
        bpy.context.view_layer.update()
