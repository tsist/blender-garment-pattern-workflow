"""Submit immutable evaluated Blender poses to PPF and publish a portable review scene."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import tomllib

import bpy
import numpy as np

from . import animated_tryon, api, avatar_reference, avatar_surface, gpu_scene, joint_arrangement_ui, live_cloth, piece_mesh
from . import refit_review, seam_display
from .backends.static_window import StaticWindow
from .solver_backend import SolverBackend, contact_parameters


RESULT = "gpw_precise_motion_review"
STATIC_RESULT = "gpw_precise_static_review"
SOURCE = "gpw_precise_motion_source"
STANDING = "gpw_precise_standing_step"
_jobs = {}
_notices = {}
_previews = {}
_visible_spaces = {}


def frame_range(scene):
    if scene.use_preview_range:
        return scene.frame_preview_start, scene.frame_preview_end
    return scene.frame_start, scene.frame_end


def scene_contact_parameters(scene, *, moving_avatar=True):
    return contact_parameters(scene.gpw_place.avatar_clearance_mm * .001,
                              narrow_seams=scene.gpw_precise_narrow_seams,
                              fps=scene.render.fps / scene.render.fps_base, moving_avatar=moving_avatar)


def busy(scene):
    return scene.session_uid in _jobs


def notice(scene):
    task = _jobs.get(scene.session_uid)
    return task["status"] if task else _notices.get(scene.session_uid, "")


def _capture_surface(obj, expected, indices):
    mesh = obj.data
    mesh.calc_loop_triangles()
    faces = mesh.loop_triangles
    corners = np.empty((len(faces), 3), dtype=np.int32)
    faces.foreach_get("vertices", corners.ravel())
    if not np.array_equal(corners, expected):
        raise ValueError(f"「{obj.name}」的渲染三角面与求解器三角面不一致。")
    source_faces = np.empty(len(faces), dtype=np.int32)
    faces.foreach_get("polygon_index", source_faces)
    polygon_slots = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", polygon_slots)
    smooth = np.empty(len(mesh.polygons), dtype=np.bool_)
    mesh.polygons.foreach_get("use_smooth", smooth)
    used, per_face = np.unique(polygon_slots[source_faces], return_inverse=True)
    materials = []
    for slot in used:
        mat = obj.material_slots[int(slot)].material if slot < len(obj.material_slots) else None
        materials.append(mat.original if mat else None)
    layer = next((layer for layer in mesh.uv_layers if layer.active_render), None)
    uv = None
    if layer is not None:
        faces.foreach_get("loops", corners.ravel())
        values = np.empty((len(mesh.loops), 2), dtype=np.float32)
        layer.uv.foreach_get("vector", values.ravel())
        uv = (layer.name, values[corners])
    return dict(name=obj.name, indices=indices, color=tuple(obj.color), materials=materials,
                per_face=per_face, uv=uv, smooth=smooth[source_faces])


def _capture_appearance(scene, geometry):
    panels = []
    tri, piece_id = geometry["tri"], geometry["piece_id"]
    for index, name in enumerate(geometry["piece_names"].tolist()):
        vertices = np.flatnonzero(piece_id == index)
        rows = np.flatnonzero(piece_id[tri[:, 0]] == index)
        obj = piece_mesh.object_for(scene, name)
        panel = _capture_surface(obj, np.searchsorted(vertices, tri[rows]), rows)
        # Preserve the same paper-space shader input as the editable cloth, in mm.
        panel["paper_vertices"] = vertices, np.asarray(piece_mesh._rest(obj.data), dtype=np.float32).reshape(-1, 3)
        panels.append(panel)
    layer = bpy.context.view_layer if bpy.context.scene == scene else scene.view_layers[0]
    with bpy.context.temp_override(scene=scene, view_layer=layer):
        body = scene.gpw_place.reference.evaluated_get(bpy.context.evaluated_depsgraph_get())
        faces = geometry["body_tri"]
        skin = _capture_surface(body, faces, np.arange(len(faces)))
    return panels, [skin]


def _apply_appearance(obj, parts, owned):
    mesh = obj.data
    slots = np.empty(len(mesh.polygons), dtype=np.int32)
    smooth = np.empty(len(mesh.polygons), dtype=np.bool_)
    paper = np.empty((len(mesh.vertices), 3), dtype=np.float32) if "paper_vertices" in parts[0] else None
    uv = np.zeros((len(mesh.polygons), 3, 2), dtype=np.float32)
    uv_names = []
    indices = {}
    for part in parts:
        smooth[part["indices"]] = part["smooth"]
        if paper is not None:
            vertices, xy = part["paper_vertices"]
            paper[vertices] = xy
        resolved = []
        for material in part["materials"]:
            key = material if material is not None else part["color"]
            if key not in indices:
                if material is None:
                    material = bpy.data.materials.new(part["name"] + " · 对象色")
                    owned.append(material)
                    material.diffuse_color = part["color"]
                    if material.node_tree is None:
                        material.use_nodes = True
                    shader = next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                    if shader is not None:
                        shader.inputs["Base Color"].default_value = part["color"]
                        shader.inputs["Alpha"].default_value = part["color"][3]
                        if paper is not None:
                            if "Roughness" in shader.inputs:
                                shader.inputs["Roughness"].default_value = 0.88
                            if "Specular IOR Level" in shader.inputs:
                                shader.inputs["Specular IOR Level"].default_value = 0.08
                            if "Sheen Weight" in shader.inputs:
                                shader.inputs["Sheen Weight"].default_value = 0.0
                indices[key] = len(mesh.materials)
                mesh.materials.append(material)
            resolved.append(indices[key])
        slots[part["indices"]] = np.asarray(resolved, dtype=np.int32)[part["per_face"]]
        if part["uv"] is not None:
            name, values = part["uv"]
            if name not in uv_names:
                uv_names.append(name)
            uv[part["indices"]] = values
    mesh.polygons.foreach_set("material_index", slots)
    if paper is not None:
        smooth[:] = True
    mesh.polygons.foreach_set("use_smooth", smooth)
    if paper is not None:
        attribute = mesh.attributes.new(piece_mesh.REST_ATTRIBUTE, 'FLOAT_VECTOR', 'POINT')
        attribute.data.foreach_set('vector', paper.ravel())
    # A combined mesh has one render UV. Its per-corner values come from each
    # source's render UV, or fall back to true-scale 1:1 pattern UV (metres) from paper coords.
    for name in uv_names:
        layer = mesh.uv_layers.new(name=name, do_init=False)
        layer.uv.foreach_set("vector", uv.ravel())
    if uv_names:
        mesh.uv_layers[uv_names[0]].active_render = True
    elif paper is not None and len(mesh.loops):
        loop_verts = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", loop_verts)
        uv_layer = mesh.uv_layers.new(name="UVMap", do_init=False)
        uv_coords = (paper[loop_verts, :2] * 0.001).astype(np.float32)
        uv_layer.uv.foreach_set("vector", uv_coords.ravel())
        uv_layer.active_render = True
    obj.color = parts[0]["color"]
    mesh.update()


def _motion_parent_review(scene):
    prior = scene.get(STATIC_RESULT)
    if prior is None:
        return None
    try:
        receipt = json.loads(prior.get("gpw_precise_receipt", "{}"))
    except (TypeError, ValueError):
        receipt = None
    refit = isinstance(receipt, dict) and bool(receipt.get("refit"))
    if prior.get("gpw_refit_parent_review") and not refit:
        raise ValueError("当前重稳审样的来源回执缺失或损坏。")
    signed = (refit_review.SNAPSHOT in prior
              or (isinstance(receipt, dict) and "refit_snapshot_sha256" in receipt))
    if not refit and (scene.render.fps / scene.render.fps_base != 24. or not signed):
        return None
    if not isinstance(receipt, dict) or type(receipt.get("revision")) is not int:
        raise ValueError("当前静立审样的来源回执缺失或损坏。")
    return prior if receipt["revision"] == api.view(scene)["revision"] else None


def begin_from_settings(scene, *, standing_only=False, review_window=None):
    """Submit the fitting policy selected in the pattern scene."""
    use_window = scene.gpw_precise_use_static_window
    worn = None if standing_only else _motion_parent_review(scene)
    return begin(scene, standing_only=standing_only, review_window=review_window,
                 until_still=use_window and standing_only,
                 settle_before_motion=use_window and not standing_only, refit_from=worn)


def begin(scene, *, standing_only=False, review_window=None, assembly_seconds=None, friction=0.,
          until_still=False, settle_before_motion=False, refit_from=None):
    try:
        job = _submit(scene, standing_only, assembly_seconds=assembly_seconds, friction=friction,
                      until_still=until_still, settle_before_motion=settle_before_motion, refit_from=refit_from)
        if standing_only and review_window is not None and not bpy.app.background:
            task = _jobs[scene.session_uid]
            task["review_request"] = (review_window, review_window.workspace.session_uid,
                                      review_window.screen.session_uid)
        return job
    except (OSError, RuntimeError, ValueError) as exc:
        _notices[scene.session_uid] = f"提交失败 · {exc}"
        raise


def _motion_clip(scene, source, first, last, fps, body, triangles, path):
    poses = np.empty((last - first + 1, *body.shape), dtype=np.float32)
    topology = avatar_reference.MotionTopology(triangles)
    for index, frame in enumerate(range(first, last + 1)):
        try:
            points, _ = animated_tryon._pose(scene, source, frame, motion_topology=topology)
        except ValueError as error:
            raise ValueError(f"动作第 {frame} 帧：{error}") from error
        if points.shape != body.shape:
            raise ValueError(f"动作第 {frame} 帧的人台点数与碰撞人台不一致。")
        poses[index] = points
    if np.max(np.linalg.norm(poses[0] - body, axis=1)) > 1.e-5:
        raise ValueError("动作范围首帧与已确认初摆的人台姿态不一致。")
    if all(np.array_equal(pose, poses[0]) for pose in poses[1:]):
        raise ValueError("所选范围内人台姿态没有变化。可点「仅算静立试穿」，或检查动作网格与时间范围。")
    np.savez(path, body_x_m=poses, body_tri=triangles, frame_times_s=np.arange(len(poses), dtype=float) / fps)
    return path


def _motion_inputs(scene, guard):
    source = scene.gpw_motion_source or scene.gpw_place.reference
    previous = scene.get(RESULT)
    return guard | dict(motion_source=source.session_uid, motion_range=frame_range(scene),
                        previous_result=previous.session_uid if previous else None)


def _submit(scene, standing_only, *, assembly_seconds=None, friction=0., until_still=False,
            settle_before_motion=False, refit_from=None):
    from . import worn_grab

    submitted_at = perf_counter()
    if worn_grab.active(scene):
        raise ValueError("请先完成或取消当前已穿拉布。")
    if busy(scene):
        raise ValueError("本场景已有后台精算。")
    if scene.get(SOURCE) or live_cloth.state(scene) == live_cloth.RUNNING:
        raise ValueError("请在制版场景暂停实时试衣后提交精算。")
    reference = scene.gpw_place.reference
    if reference is None or not scene.gpw_place.avatar_collision_enabled:
        raise ValueError("请指定参考人台并启用人台碰撞。")
    source = reference if standing_only else (scene.gpw_motion_source or reference)
    if refit_from is not None and ((standing_only and not until_still) or assembly_seconds is not None):
        raise ValueError("沿用已穿布面需要完成的静立审样，静立改版须启用连续判稳。")
    if refit_from is not None and friction != 0.:
        raise ValueError("沿用静稳布面须保留原静立接触的零摩擦设置。")
    if scene.get(joint_arrangement_ui._STALE) and refit_from is None:
        raise ValueError(scene[joint_arrangement_ui._STALE])
    first, last = (scene.frame_current, scene.frame_current) if standing_only else frame_range(scene)
    subframe = scene.frame_subframe if standing_only else 0.
    settle = scene.gpw_precise_settle
    if standing_only and settle < 1:
        raise ValueError("仅算静立试穿至少需要一个静立帧间隔。")
    if not standing_only and first >= last:
        raise ValueError("时间线或预览范围至少需要两个动作帧。")
    if type(until_still) is not bool or (until_still and not standing_only):
        raise ValueError("按首次穿稳停止仅用于静立试穿。")
    if type(settle_before_motion) is not bool or (settle_before_motion and standing_only):
        raise ValueError("静稳后启动仅用于动作试穿。")
    fps = scene.render.fps / scene.render.fps_base
    from . import gpu_playback
    python = gpu_playback.interpreter()
    if python is None:
        raise ValueError("尚未找到 NeDO / Warp GPU 运行时，请安装内置 Warp 的完整扩展包，或在扩展偏好设置中选择包含 NVIDIA Warp 的 Python。")
    engine = "nedo"
    preset = getattr(scene, "gpw_nedo_preset", "fine")
    if not standing_only and preset == "interactive":
        preset = "motion"
    elif standing_only and preset == "motion":
        preset = "fine"
    temp = TemporaryDirectory(prefix="gpw-precise-")
    root = Path(temp.name)
    try:
        clip = None
        motion_sampling_s = 0.
        seam_plan = None
        seam_reason = "当前纸样没有符合共边条件的同料双岸净缝。"
        refit_metadata = motion_parent = guard = pose = None
        solve_geometry = None
        eff_assembly = 0.6 if assembly_seconds is None else assembly_seconds
        eff_settle = settle
        with animated_tryon.at_frame(scene, None if standing_only else first):
            document = api.view(scene)
            has_seams = any(seam.get("enabled") for seam in document.get("seams", {}).values())
            capture_seams = has_seams and fps == 24 and (settle >= 12 or refit_from is not None)
            if has_seams and not capture_seams:
                seam_reason = "需要 24 帧/秒及至少 12 个静立间隔。"
            contact = scene_contact_parameters(scene, moving_avatar=not standing_only)
            info = gpu_scene.export_scene(scene, root, backend="nedo", prepared_only=False,
                                          include_seam_paths=capture_seams,
                                          include_seam_observations=True)
            authored = info["geometry"]
            solve_geometry = authored
            if standing_only:
                pose = refit_review.placement(scene)
            if refit_from is not None:
                if standing_only:
                    refit_path = root / "refit.npz"
                    refit_metadata = refit_review.prepare(scene, refit_from, authored, refit_path, contact)
                    guard = refit_review.publication_inputs(scene, refit_from, authored, contact)
                    refit_metadata["authored_sha256"] = guard["authored"]
                    solve_geometry = str(refit_path)
                    eff_assembly = 0.0
                    eff_settle = min(max(12, settle), 24)
                else:
                    worn_path = root / "worn.npz"
                    motion_parent = refit_review.prepare_worn(scene, refit_from, authored, worn_path, contact)
                    guard = _motion_inputs(scene, refit_review.publication_inputs(scene, refit_from, authored, contact))
                    solve_geometry = str(worn_path)
                    eff_assembly = 0.0
                    eff_settle = 2
            appearance_at = perf_counter()
            with np.load(solve_geometry, allow_pickle=False) as geo:
                body = geo["body_x_m"]
                triangles = geo["body_tri"]
                appearance = _capture_appearance(scene, geo)
                if capture_seams:
                    try:
                        seam_plan = seam_display.snapshot(document, info, geo, appearance[0])
                    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                        seam_reason = str(exc)
            appearance_s = perf_counter() - appearance_at
            if not len(body):
                raise ValueError("当前人台没有可用于精算的表面。")
            if not standing_only:
                motion_at = perf_counter()
                clip = _motion_clip(scene, source, first, last, fps, body, triangles, root / "motion.npz")
                motion_sampling_s = perf_counter() - motion_at
        solver = SolverBackend("nedo", python, extra_pythonpath=gpu_playback.extra_pythonpath())
        launch_at = perf_counter()
        job = solver.start(solve_geometry, root / "solve", steps=eff_settle + last - first,
                           fps=fps, material=info["material"], motion=clip,
                           settle_frames=None if standing_only else eff_settle,
                           assembly_seconds=eff_assembly, preset=preset)
    except BaseException:
        temp.cleanup()
        raise
    launched_at = perf_counter()
    submission_timing = dict(geometry=info["timings_s"], appearance_read_s=appearance_s,
                             motion_sampling_s=motion_sampling_s, launch_s=launched_at - launch_at,
                             total_s=launched_at - submitted_at)
    status_label = ("正在运行 NeDO 改版热重稳" if refit_metadata
                    else "正在运行 NeDO 动作精算" if clip is not None
                    else "正在运行 NeDO GPU 精算")
    _jobs[scene.session_uid] = dict(scene=scene, temp=temp, job=job, clip=clip, geometry=solve_geometry,
        first=first, last=last, subframe=subframe, settle=eff_settle, source=source.name, frame_count=0,
        revision=api.view(scene)["revision"], appearance=appearance, submission_timing=submission_timing,
        seam_plan=seam_plan, seam_reason=seam_reason, assembly_seconds=eff_assembly, contact=contact,
        refit=refit_metadata, motion_parent=motion_parent, refit_guard=guard, capture_seams=capture_seams, authored=authored,
        source_pose=pose, engine=engine, status=status_label)
    if not bpy.app.timers.is_registered(_poll):
        bpy.app.timers.register(_poll, first_interval=.2)
    return job


def _claim_clean_name(pool, item, desired_name: str, source):
    """Ensure newly published review datablocks claim their clean canonical name (B-02).

    If an older GPW review scene (e.g. a legacy v0.30 motion scene still named '精算布面')
    is squatting on `desired_name`, gracefully migrate that legacy review datablock to a
    descriptive suffix (' · 历史') so the freshly published scene never gets '.001'-'.005'.
    """
    if item.name == desired_name:
        return
    squatter = pool.get(desired_name)
    if squatter is None or squatter == item:
        item.name = desired_name
        return
    # Only rename a squatter that is owned by a GPW review scene (never touch arbitrary user assets).
    is_legacy_review = False
    if isinstance(squatter, bpy.types.Object):
        owners = [sc for sc in bpy.data.scenes if squatter.name in sc.objects]
        is_legacy_review = (not owners) or all(
            (sc.get(SOURCE) is not None) or (" · 精算动作" in sc.name) or (" · 静立试穿" in sc.name)
            for sc in owners
        )
    elif isinstance(squatter, bpy.types.Mesh):
        owners = [o for o in bpy.data.objects if o.data == squatter]
        is_legacy_review = (not owners) or all(
            o.name.startswith(_REVIEW_DATABLOCK_PREFIXES) for o in owners
        )
    if is_legacy_review:
        squatter.name = f"{desired_name} · 旧审样"
        item.name = desired_name


def _mesh_surface(scene, name, triangles, first, appearance, owned):
    mesh = bpy.data.meshes.new(name)
    _claim_clean_name(bpy.data.meshes, mesh, name, scene.get(SOURCE))
    owned.append(mesh)
    mesh.from_pydata(first.tolist(), [], triangles.tolist())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    _claim_clean_name(bpy.data.objects, obj, name, scene.get(SOURCE))
    owned.append(obj)
    scene.collection.objects.link(obj)
    _apply_appearance(obj, appearance, owned)
    return obj


def _surface(scene, name, triangles, frames, appearance, owned):
    """Bake absolute shape keys with one linear evaluation clock. No addon needed for playback."""
    first_time, first = next(frames)
    obj = _mesh_surface(scene, name, triangles, first, appearance, owned)
    mesh = obj.data
    obj.shape_key_add(name="起姿", from_mix=False)
    keys = mesh.shape_keys
    keys.use_relative = False
    clocks = [(first_time, 0.)]
    for frame, points in frames:
        block = obj.shape_key_add(name=str(frame), from_mix=False)
        block.interpolation = "KEY_LINEAR"
        block.data.foreach_set("co", np.ascontiguousarray(points, dtype=np.float32).ravel())
        clocks.append((frame, block.frame))
    keys.key_blocks[0].interpolation = "KEY_LINEAR"
    keys.eval_time = clocks[0][1]
    keys.keyframe_insert(data_path="eval_time", frame=clocks[0][0])
    action = keys.animation_data.action
    owned.append(action)
    curve = action.fcurve_ensure_for_datablock(keys, data_path="eval_time")
    coordinates = np.asarray(clocks, dtype=np.float32)
    if not np.isfinite(coordinates).all() or np.any(np.diff(coordinates, axis=0) <= 0.):
        raise ValueError("动作关键态的时间间隔超出 Blender 形态键的精度。")
    curve.keyframe_points.clear()
    curve.keyframe_points.add(len(clocks))
    curve.keyframe_points.foreach_set("co", coordinates.ravel())
    for key in curve.keyframe_points:
        key.interpolation = "LINEAR"
    # Blender merges nearby times in FCurve.update(). These keys are sorted,
    # with explicit linear interpolation, and close accepted states must survive.
    return obj


def _display_reference(task, positions, report, geometry):
    """Use the quiet closed surface that certifies the published seam display."""
    handoff = report.get("settled_action")
    if handoff is not None and handoff.get("outcome") != "action_complete":
        raise ValueError("静稳后启动未进入动作。")
    static = task["clip"] is None
    reference = len(positions) - 1 if static else min(task["settle"], len(positions) - 1)
    if not 0 <= reference < len(positions):
        raise ValueError("当前静立参考姿态不可读。")
    if report.get("engine") == "nedo_pure_warp":
        return reference
    if (task.get("motion_parent") or {}).get("source_kind") == "first_fit":
        # The parent supplied the verified quiet window; the action starts at its last sample.
        if reference != 0 or not np.array_equal(positions[0], geometry["x0_m"]):
            raise ValueError("动作净缝参考与静立审样的末态不符。")
        return reference
    window = report.get("static_window")
    if window is not None:
        interval = window.get("window")
        if window.get("outcome") != "numeric_window" or interval is None or interval[-1] != reference:
            raise ValueError("当前输出未达到静立及净缝条件。")
    else:
        detector = StaticWindow(geometry, assembly_seconds=task.get("assembly_seconds"))
        for state in positions[:reference + 1]:
            detector.push(state)
        if detector.streak < 12:
            raise ValueError("当前输出未达到静立及净缝条件。")
    return reference


def _publish_seam_display(task, report, start, positions, cloth, review, source_body, body_tri, cloth_tri, owned):
    if task.get("seam_plan") is None:
        return dict(status="skipped", reason=task.get("seam_reason", "当前作业没有缝边快照。"))
    auxiliary = []
    try:
        with np.load(task["geometry"], allow_pickle=False) as geometry:
            index = _display_reference(task, positions, report, geometry)
            reference = positions[index]
            contact = avatar_surface.Surface(source_body, body_tri, 0.)
            contact.preflight(cloth.name, reference, cloth_tri)
            banks = [np.einsum("vi,vik->vk", geometry[f"obs_{side}_w"],
                               reference[geometry[f"obs_{side}_idx"]]) for side in ("a", "b")]
            if any(contact.segment_hit(a, b) is not None for a, b in zip(*banks, strict=True)):
                raise ValueError("静立参考姿态仍有净缝连线穿过人台。")

        def create_surface(name, triangles, points, appearance, artifacts):
            contact.preflight(name, points, triangles)
            eff_name = name if task["clip"] is None else f"{name} · 动作"
            return _mesh_surface(review, eff_name, triangles, points, appearance, artifacts)

        frame = start + index
        display = seam_display.publish(task["seam_plan"], reference, cloth, frame, create_surface, auxiliary)
        owned.extend(auxiliary)
        return display | dict(reference_frame=frame)
    except (KeyError, TypeError, ValueError, RuntimeError, ReferenceError) as exc:
        if auxiliary:
            bpy.data.batch_remove(ids=auxiliary)
        return dict(status="skipped", reason=str(exc))


def _publish_fasteners(source, review, geometry, positions, start_frame, static, owned):
    """Publish renderable 3D buttons attached by exact paper-space barycentric coordinates."""
    from mathutils import Matrix, Vector
    from . import fastener_objects, pins

    doc = api.view(source)
    fasteners = doc.get("fasteners") or {}
    buttons = [(fid, rec) for fid, rec in sorted(fasteners.items()) if rec.get("kind") == "BUTTON"]
    if not buttons:
        return 0
    piece_names = list(geometry["piece_names"].tolist())
    piece_id = np.asarray(geometry["piece_id"], dtype=np.int32)
    tri_all = np.asarray(geometry["tri"], dtype=np.int32)
    rest_mm = np.asarray(geometry["rest_xy_m"], dtype=np.float64) * 1000.0

    # Cache per-piece local triangulation for barycentric binding
    piece_cache = {}
    for idx, pname in enumerate(piece_names):
        nodes = np.flatnonzero(piece_id == idx)
        if not len(nodes):
            continue
        tmask = piece_id[tri_all[:, 0]] == idx
        ltri = np.searchsorted(nodes, tri_all[tmask])
        piece_cache[pname] = (nodes, rest_mm[nodes], ltri)

    btn_mesh_template = fastener_objects._mesh("BUTTON")
    published = 0
    frame_indices = [len(positions) - 1] if static else list(range(len(positions)))
    for fid, rec in buttons:
        pname = rec.get("piece")
        if pname not in piece_cache:
            continue
        nodes, chart_mm, ltri = piece_cache[pname]
        xy = rec.get("xy")
        if not xy or len(xy) != 2:
            continue
        bound = pins.bind_triangle(xy, chart_mm, ltri)
        if bound is None:
            # Fallback to nearest vertex triangle if right on seam margin
            d2 = np.sum((chart_mm - np.asarray(xy, dtype=np.float64)) ** 2, axis=1)
            nv_i = int(np.argmin(d2))
            hit_rows = np.flatnonzero(np.any(ltri == nv_i, axis=1))
            if not len(hit_rows):
                continue
            corners = tuple(int(c) for c in ltri[hit_rows[0]])
            bary = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        else:
            corners, bary = bound
        g_idx = nodes[np.asarray(corners, dtype=np.intp)]
        bw = np.asarray(bary, dtype=np.float64)
        # Build a standalone copy of button mesh with baked diameter scale (avoids unapplied scale warnings!)
        diameter = max(float(rec.get("size_mm", 11.0)) * 0.001, 0.004)
        foot = max(float(rec.get("stem_mm", 1.5)) * 0.001, 0.0008)
        tag = "" if static else "动作 · "
        b_mname = f"纽扣网格 · {tag}{rec.get('name', fid)}"
        b_oname = f"纽扣 · {tag}{rec.get('name', fid)}"
        bmesh = btn_mesh_template.copy()
        bmesh.name = b_mname
        _claim_clean_name(bpy.data.meshes, bmesh, b_mname, source)
        bmesh.transform(Matrix.Diagonal((diameter, diameter, diameter, 1.0)))
        if len(bmesh.polygons):
            bmesh.polygons.foreach_set("use_smooth", [True] * len(bmesh.polygons))
        from . import thickness
        thickness.ensure_box_uv(bmesh)
        bmesh.update()
        owned.append(bmesh)
        obj = bpy.data.objects.new(b_oname, bmesh)
        _claim_clean_name(bpy.data.objects, obj, b_oname, source)
        obj.rotation_mode = "QUATERNION"
        review.collection.objects.link(obj)
        owned.append(obj)

        # Compute local orthonormal surface frame per keyframe (+Z_paper exterior normal)
        c0, c1, c2 = g_idx[0], g_idx[1], g_idx[2]
        uv0, uv1, uv2 = chart_mm[corners[0]], chart_mm[corners[1]], chart_mm[corners[2]]
        paper_det = float((uv1[0] - uv0[0]) * (uv2[1] - uv0[1]) - (uv1[1] - uv0[1]) * (uv2[0] - uv0[0]))
        normal_sign = -1.0 if paper_det < 0.0 else 1.0
        for fi in frame_indices:
            pts = positions[fi]
            p0, p1, p2 = pts[c0], pts[c1], pts[c2]
            origin = bw[0] * p0 + bw[1] * p1 + bw[2] * p2
            e1 = p1 - p0
            e2 = p2 - p0
            nrm = np.cross(e1, e2) * normal_sign
            nlen = float(np.linalg.norm(nrm))
            if nlen < 1e-10:
                continue
            z_ax = nrm / nlen
            x_raw = e1 - np.dot(e1, z_ax) * z_ax
            xlen = float(np.linalg.norm(x_raw))
            if xlen < 1e-10:
                continue
            x_ax = x_raw / xlen
            y_ax = np.cross(z_ax, x_ax)
            rot = Matrix((
                (float(x_ax[0]), float(y_ax[0]), float(z_ax[0]), 0.0),
                (float(x_ax[1]), float(y_ax[1]), float(z_ax[1]), 0.0),
                (float(x_ax[2]), float(y_ax[2]), float(z_ax[2]), 0.0),
                (0.0, 0.0, 0.0, 1.0),
            ))
            pos_out = origin + z_ax * (foot + 0.0005)
            obj.location = Vector(pos_out.tolist())
            obj.rotation_quaternion = rot.to_quaternion()
            if not static:
                fnum = start_frame + fi
                obj.keyframe_insert(data_path="location", frame=fnum)
                obj.keyframe_insert(data_path="rotation_quaternion", frame=fnum)
        published += 1
    return published


def _publish_zippers(source, review, geometry_data, positions, start_frame, static, owned):
    """Attach physical 3D metallic zipper teeth & puller slider meshes onto the published review cloth."""
    from . import fastener_objects, pins, seams as paper_seams
    doc = api.view(source)
    zips = doc.get("zippers") or {}
    if not zips:
        return 0
    piece_names = [str(x) for x in geometry_data["piece_names"].tolist()]
    piece_id = np.asarray(geometry_data["piece_id"], dtype=np.int32)
    rest_xy_mm = np.asarray(geometry_data["rest_xy_m"], dtype=np.float64) * 1000.0
    tri = np.asarray(geometry_data["tri"], dtype=np.int32)
    piece_cache = {}
    for pi, pname in enumerate(piece_names):
        nodes = np.flatnonzero(piece_id == pi)
        if not len(nodes):
            continue
        inv = np.full(len(piece_id), -1, dtype=np.int32)
        inv[nodes] = np.arange(len(nodes), dtype=np.int32)
        fmask = piece_id[tri[:, 0]] == pi
        piece_cache[pname] = (nodes, rest_xy_mm[nodes], inv[tri[fmask]])
    zmat = fastener_objects._zipper_metal_material()
    published = 0
    for zid, zrec in zips.items():
        if not zrec.get("valid", True):
            continue
        pa, pb = zrec["a"]["piece"], zrec["b"]["piece"]
        if pa not in piece_cache or pb not in piece_cache:
            continue
        na, ca, ta = piece_cache[pa]
        nb, cb, tb = piece_cache[pb]
        s0, s1 = float(zrec.get("start_fraction", 0.0)), float(zrec.get("end_fraction", 1.0))
        n_teeth = max(16, min(96, int(zrec.get("stations", 21)) * 2))
        fracs = np.linspace(s0, s1, n_teeth).tolist()
        pts_a_2d = paper_seams.sample_side_fractions(doc, zrec["a"], fracs)
        pts_b_2d = paper_seams.sample_side_fractions(doc, zrec["b"], fracs)
        binds_a, binds_b = [], []
        for p2a, p2b in zip(pts_a_2d, pts_b_2d):
            ha = pins.bind_triangle((float(p2a[0]), float(p2a[1])), ca, ta, boundary_tolerance_mm=3.0)
            hb = pins.bind_triangle((float(p2b[0]), float(p2b[1])), cb, tb, boundary_tolerance_mm=3.0)
            if ha is None or hb is None:
                continue
            ga = na[np.asarray(ha[0], dtype=np.intp)]
            gb = nb[np.asarray(hb[0], dtype=np.intp)]
            uv0, uv1, uv2 = ca[ha[0][0]], ca[ha[0][1]], ca[ha[0][2]]
            det = float((uv1[0] - uv0[0]) * (uv2[1] - uv0[1]) - (uv1[1] - uv0[1]) * (uv2[0] - uv0[0]))
            binds_a.append((ga, np.asarray(ha[1], dtype=np.float64), -1.0 if det < 0.0 else 1.0))
            binds_b.append((gb, np.asarray(hb[1], dtype=np.float64)))
        if len(binds_a) < 2:
            continue
        # Match gpu_scene._zipper_bindings: always orient stations physically bottom-to-top (lowest Z -> highest Z)!
        pts0 = positions[0]
        z_first = float(np.dot(binds_a[0][1], pts0[binds_a[0][0], 2]))
        z_last = float(np.dot(binds_a[-1][1], pts0[binds_a[-1][0], 2]))
        if z_first > z_last + 0.02:
            binds_a.reverse()
            binds_b.reverse()

        def _eval_frame(fi):
            pts = positions[fi]
            wa, wb, wn = [], [], []
            for (ga, bwa, sgn), (gb, bwb) in zip(binds_a, binds_b):
                wa.append(bwa[0] * pts[ga[0]] + bwa[1] * pts[ga[1]] + bwa[2] * pts[ga[2]])
                wb.append(bwb[0] * pts[gb[0]] + bwb[1] * pts[gb[1]] + bwb[2] * pts[gb[2]])
                nrm = np.cross(pts[ga[1]] - pts[ga[0]], pts[ga[2]] - pts[ga[0]]) * sgn
                nl = float(np.linalg.norm(nrm))
                wn.append(nrm / nl if nl > 1e-8 else np.array([0.0, -1.0, 0.0]))
            return fastener_objects.build_zipper_geometry(
                wa, wb, wn,
                closed=bool(zrec.get("closed", True)),
                slider_ratio=zrec.get("slider_ratio"),
                open_from_end=bool(zrec.get("open_from_end", True)),
                surface_lift_m=0.0012 if bool(getattr(source, "gpw_publish_thickness", True)) else 0.0004,
            )

        fi0 = len(positions) - 1 if static else 0
        v0, f0 = _eval_frame(fi0)
        if not v0 or not f0:
            continue
        tag = "" if static else "动作 · "
        z_mname = f"拉链网格 · {tag}{zid}"
        z_oname = f"拉链 · {tag}{zid}"
        zmesh = bpy.data.meshes.new(z_mname)
        _claim_clean_name(bpy.data.meshes, zmesh, z_mname, source)
        zmesh.from_pydata(v0, [], f0)
        zmesh.materials.append(zmat)
        from . import thickness
        thickness.ensure_box_uv(zmesh)
        zmesh.update()
        owned.append(zmesh)
        zobj = bpy.data.objects.new(z_oname, zmesh)
        _claim_clean_name(bpy.data.objects, zobj, z_oname, source)
        review.collection.objects.link(zobj)
        owned.append(zobj)
        if not static and len(positions) > 1:
            zobj.shape_key_add(name="Basis", from_mix=False)
            for fi in range(len(positions)):
                vf, _ = _eval_frame(fi)
                if len(vf) != len(v0):
                    continue
                sk = zobj.shape_key_add(name=f"F{fi}", from_mix=False)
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
        published += 1
    return published


_REVIEW_DATABLOCK_PREFIXES = (
    "精算布面", "静立人台", "动作人台", "成衣 · 缝边展示", "试穿缝边 · 原生净边",
    "纽扣 · ", "纽扣网格 · ", "拉链 · ", "拉链网格 · ", "明线 · ", "明线网格 · ",
)


def _cleanup_stale_review_scenes(source, static):
    """Remove superseded review scenes & orphaned datablocks so repeated publishes never emit .001 suffixes (B-02)."""
    suffix = " · 静立试穿" if static else " · 精算动作"
    prefix = source.name + suffix
    key = STATIC_RESULT if static else RESULT
    prev = source.get(key)
    stale = []
    for sc in list(bpy.data.scenes):
        if sc == source:
            continue
        is_owned = (
            (sc == prev)
            or (sc.get(SOURCE) == source and sc.name.startswith(prefix))
            or sc.name.startswith(prefix + ".")
        )
        if is_owned:
            stale.append(sc)
    if key in source:
        del source[key]
    stale_set = set(stale)
    for sc in list(bpy.data.scenes):
        if sc not in stale_set and sc.get("gpw_refit_parent_review") in stale_set:
            del sc["gpw_refit_parent_review"]

    objs, meshes, actions, node_groups, mats = [], [], [], [], []
    for sc in stale:
        for window in bpy.context.window_manager.windows:
            if window.scene == sc:
                window.scene = source
        sc_objs = list(sc.objects)
        objs.extend(sc_objs)
        for o in sc_objs:
            if o.data is not None:
                meshes.append(o.data)
                if getattr(o.data, "shape_keys", None) is not None and o.data.shape_keys.animation_data is not None:
                    act = o.data.shape_keys.animation_data.action
                    if act is not None:
                        actions.append(act)
                for mt in getattr(o.data, "materials", ()):
                    if mt is not None and mt.name.endswith(" · 对象色"):
                        mats.append(mt)
            if o.animation_data is not None and o.animation_data.action is not None:
                actions.append(o.animation_data.action)
            for mod in getattr(o, "modifiers", ()):
                if mod.type == "NODES" and mod.node_group is not None:
                    node_groups.append(mod.node_group)
        for o in list(sc.collection.objects):
            try:
                sc.collection.objects.unlink(o)
            except RuntimeError:
                pass
        try:
            bpy.data.scenes.remove(sc)
        except ReferenceError:
            pass

    for bucket in (objs, meshes, actions, node_groups, mats):
        for item in bucket:
            try:
                if item.users == 0:
                    bpy.data.batch_remove(ids=[item])
            except ReferenceError:
                pass

    # Purge any zero-user leftover review datablocks so new objects take clean canonical names.
    for pool in (bpy.data.objects, bpy.data.meshes, bpy.data.node_groups):
        orphans = [
            it for it in list(pool)
            if it.users == 0 and it.name.startswith(_REVIEW_DATABLOCK_PREFIXES)
        ]
        if orphans:
            try:
                bpy.data.batch_remove(ids=orphans)
            except ReferenceError:
                pass


def _publish(task, positions, report, substeps):
    source = task["scene"]
    with np.load(task["geometry"], allow_pickle=False) as data:
        cloth_tri, body_tri, rest = data["tri"], data["body_tri"], data["body_x_m"]
    static = task["clip"] is None
    is_nedo = report.get("engine") == "nedo_pure_warp"
    # Preserve source action numbers when Blender's timeline has room for pre-roll.
    start = max(0, task["first"] - task["settle"])
    join = start + task["settle"]
    frames = enumerate(positions, start)
    coalesced = 0.0
    playback = {"status": "clear", "engine": "nedo_pure_warp"}
    _cleanup_stale_review_scenes(source, static)
    review = bpy.data.scenes.new(source.name + (" · 静立试穿" if static else " · 精算动作"))
    owned = [review]
    try:
        review.frame_start = start
        review.frame_end = start + len(positions) - 1
        review.render.fps = int(report["fps"])
        review.render.fps_base = 1.
        cloth_look, skin_look = task["appearance"]
        cloth_name = "精算布面" if static else "精算布面 · 动作"
        cloth = _surface(review, cloth_name, cloth_tri, iter(frames), cloth_look, owned)
        review[SOURCE] = source
        receipt = dict(source=task["source"], revision=task["revision"],
            first=task["first"], last=task["last"], settle_frames=task["settle"],
            geometry_sha256=report["input_sha256"], trajectory_sha256=report["trajectory_sha256"],
            frames=len(positions), native_s=report["native_wall_s"], material_limit=report["material_limit"])
        if "runtime_timing" in report:
            receipt["runtime_timing"] = dict(report["runtime_timing"], scene_build_s=report["build_s"],
                                             worker_wall_s=report["worker_wall_s"])
        if "submission_timing" in task:
            receipt["submission_timing"] = task["submission_timing"]
        handoff = report.get("settled_action")
        if handoff is not None:
            receipt.update(settled_action=handoff, settle_budget=report["settle_frames"],
                           static_window=report["static_window"])
        if static:
            _mesh_surface(review, "静立人台", body_tri, rest, skin_look, owned)
            source_body = rest
            speed = np.linalg.norm(positions[-1] - positions[-2], axis=1) * 1000. * report["fps"]
            static_avatar = report.get("static_avatar")
            if handoff is not None:
                static_avatar = dict(vertices=len(rest), triangles=len(body_tri),
                                     max_error_m=max(report["avatar_tracking_error_m"]))
                receipt.update(motion_sha256=report["motion_sha256"], requested_action=[task["first"], task["last"]])
            receipt.update(mode="static", source_subframe=task["subframe"], static_avatar=static_avatar,
                           final_speed_mm_s=dict(p95=float(np.percentile(speed, 95)), max=float(speed.max())))
            if "static_window" in report:
                receipt["static_window"] = report["static_window"]
            if task.get("refit"):
                receipt["refit"] = task["refit"] | dict(active_pins=report.get("weighted_pin_count", 0))
            if "worn_grab" in report:
                receipt["worn_grab"] = report["worn_grab"]
                review.timeline_markers.new("已穿起点 · 拉布", frame=start)
            else:
                review.timeline_markers.new("改版已穿布面" if task.get("refit") else "散片起摆", frame=start)
            review.timeline_markers.new("静立采样末帧", frame=review.frame_end)
        else:
            with np.load(task["clip"], allow_pickle=False) as data:
                poses = data["body_x_m"]
            source_body = poses[0]
            def body_frames():
                if task["settle"]:
                    yield start, rest
                    if task["settle"] > 1 and not np.array_equal(rest.astype(np.float32), poses[0]):
                        yield join - 1, rest
                yield from enumerate(poses, join)
            _surface(review, "动作人台", body_tri, body_frames(), skin_look, owned)
            if parent := task.get("motion_parent"):
                if source.get(STATIC_RESULT) is not None:
                    review["gpw_refit_parent_review"] = source[STATIC_RESULT]
                label = {"first_fit": "首穿", "refit": "改版", "worn_grab": "拉布复稳"}[parent["source_kind"]]
                review.timeline_markers.new(f"{label}静稳末态 · 静止起步", frame=start)
                settle_policy = "nedo_worn_start" if is_nedo else ("numeric_window" if report.get("settled_action") else "fixed_frames")
                if not is_nedo and parent["source_kind"] == "first_fit":
                    settle_policy = "signed_static"
                receipt["motion_refit"] = parent | dict(
                    initial_velocity="zero", active_pins=report.get("weighted_pin_count", 0),
                    native_solve_count=report.get("native_solve_count", 1), static_intervals=task["settle"],
                    native_action_start_index=task["settle"], review_action_start_frame=join,
                    settle_policy=settle_policy)
            review.timeline_markers.new(f"动作起点 · 源帧 {task['first']}", frame=join)
            review.timeline_markers.new(f"动作终点 · 源帧 {task['last']}", frame=review.frame_end)
            if is_nedo:
                receipt.update(engine="nedo_pure_warp", preset=report.get("preset"),
                               motion_sha256=report.get("motion_sha256"), seam_gaps=report.get("seam_gaps"))
            else:
                receipt.update(motion_sha256=report["motion_sha256"], max_avatar_error_m=max(report["avatar_tracking_error_m"]),
                               playback=playback,
                               motion_substeps=report["motion_substeps"] | dict(blender_keys=len(frames),
                                                                                coalesced_delta_m=coalesced))
        if is_nedo:
            receipt["engine"] = "nedo_pure_warp"
            receipt["preset"] = report.get("preset")
            if "seam_gaps" in report:
                receipt["seam_gaps"] = report["seam_gaps"]
            for lk in (
                "layer_repulsion_zeroed_in_fine",
                "layer_repulsion_zeroed_in_motion",
                "final_layer_alpha",
                "sew_frames_used",
                "frames_written",
                "setup_s",
                "solve_s",
                "compiler_paths",
            ):
                if lk in report:
                    receipt[lk] = report[lk]
        if "contact" in report:
            receipt["contact"] = report["contact"]
        elif task.get("contact") is not None:
            receipt["contact"] = task["contact"]
        construction = report.get("construction", {})
        zippers = construction.get("zippers")
        if zippers:
            receipt["zippers"] = zippers
        if not is_nedo and construction.get("creases"):
            receipt["creases"] = {piece: item | {"native_hinges": report["native_crease_hinges"][piece]}
                                  for piece, item in construction["creases"].items()}
        elif is_nedo and construction:
            receipt["construction"] = construction
        materials = report.get("material", {})
        if "fabric_assignments" in materials:
            receipt["ppf_material"] = dict(fabric_assignments=materials["fabric_assignments"],
                                           native_shell_parameters=materials["native_shell_parameters"])
        receipt["seam_display"] = _publish_seam_display(
            task, report, start, positions, cloth, review, source_body, body_tri, cloth_tri, owned,
        )
        with np.load(task["geometry"], allow_pickle=False) as g_fast:
            from . import thickness, topstitch
            default_thick = bool(getattr(source, "gpw_publish_thickness", True))
            receipt["thickness"] = thickness.apply_review_thickness(
                source, cloth, g_fast, default_enabled=default_thick,
            )
            receipt["packed_uv01"] = thickness.pack_uv_01_layer(cloth.data, make_active_render=False)
            receipt["published_buttons"] = _publish_fasteners(
                source, review, g_fast, positions, start, static, owned,
            )
            receipt["published_zippers"] = _publish_zippers(
                source, review, g_fast, positions, start, static, owned,
            )
            receipt["published_topstitches"] = topstitch.publish_topstitches(
                source, review, g_fast, positions, start, static, owned,
                thickness_enabled=default_thick,
            )
        can_save_snapshot = (
            static
            and task.get("source_pose")
            and (is_nedo or receipt.get("static_window", {}).get("outcome") == "numeric_window")
        )
        if can_save_snapshot:
            if task.get("refit"):
                refit_review.capture(review, receipt, task["geometry"], positions, task["source_pose"],
                                     authored=task["authored"])
            else:
                try:
                    refit_review.capture(review, receipt, task["geometry"], positions, task["source_pose"])
                except (ValueError, KeyError, TypeError) as exc:
                    receipt["refit_source_unavailable"] = str(exc)
        review["gpw_precise_receipt"] = json.dumps(receipt, ensure_ascii=False)
        review.frame_set(review.frame_end if static else join)
        source[STATIC_RESULT if static else RESULT] = review
        if static:
            try:
                from . import garment_measure
                ease_rep = garment_measure.measure_garment_ease(source, target="static", mode="tape")
                receipt["garment_ease"] = ease_rep.get("ease_by_key")
                review["gpw_precise_receipt"] = json.dumps(receipt, ensure_ascii=False)
            except Exception as _ease_exc:
                receipt["garment_ease_error"] = str(_ease_exc)
                review["gpw_precise_receipt"] = json.dumps(receipt, ensure_ascii=False)
        return review
    except BaseException:
        bpy.data.batch_remove(ids=owned)
        raise


def _progress(task):
    job = task["job"]
    task["status"] = f"NeDO GPU 精算中 · 共 {job.steps + 1} 帧"
    return


def standing_step(scene):
    task = _jobs.get(scene.session_uid)
    return task["settle"] if task and "standing" in task else None


def standing_running(scene):
    tracked = _previews.get(scene.session_uid)
    source = scene.get(SOURCE)
    return bool(tracked and source and _jobs.get(source.session_uid) is tracked[0])


def show_standing(window):
    source = window.scene
    task = _jobs.get(source.session_uid)
    if not task or "standing" not in task:
        raise ValueError("当前制版场景尚无同次精算的完整静立帧。")
    if api.view(source)["revision"] != task["revision"]:
        raise ValueError("纸样已修改。请从当前修订重新提交精算。")
    review = task.get("preview")
    if review is None:
        review = bpy.data.scenes.new(source.name + " · 静立预览")
        owned = [review]
        try:
            cloth, p95, peak = task["standing"]
            with np.load(task["geometry"], allow_pickle=False) as data, np.load(task["clip"], allow_pickle=False) as clip:
                _mesh_surface(review, "静立布面", data["tri"], cloth, task["appearance"][0], owned)
                _mesh_surface(review, "静立人台", data["body_tri"], clip["body_x_m"][0], task["appearance"][1], owned)
            review[SOURCE] = source
            review[STANDING] = task["settle"]
            review["gpw_standing_revision"] = task["revision"]
            review["gpw_standing_speed_mm_s"] = [p95, peak]
        except BaseException:
            bpy.data.batch_remove(ids=owned)
            raise
        task["preview"] = review
        _previews[review.session_uid] = (task, review, owned)
    switch_review(window, review)
    return review


def _sync_review_views():
    from . import workspace
    visible = set()
    active = set()
    for window in bpy.context.window_manager.windows:
        scene = window.scene
        active.add(scene.session_uid)
        if not scene.get(SOURCE) or not workspace._is_workspace(window.workspace):
            continue
        for area in window.screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            if space.region_3d.lock_rotation:
                continue
            pointer = space.as_pointer()
            visible.add(pointer)
            if not space.show_object_viewport_mesh and pointer not in _visible_spaces:
                _visible_spaces[pointer] = space
                space.show_object_viewport_mesh = True
                area.tag_redraw()
    for pointer in _visible_spaces.keys() - visible:
        space = _visible_spaces.pop(pointer)
        try:
            space.show_object_viewport_mesh = False
        except ReferenceError:
            pass
    for uid in _previews.keys() - active:
        task, review, owned = _previews.pop(uid)
        task.pop("preview", None)
        # Remove only our links. A user may have linked a mesh or material elsewhere.
        try:
            for obj in list(review.collection.objects):
                review.collection.objects.unlink(obj)
            bpy.data.scenes.remove(review)
        except ReferenceError:
            pass
        for item_type in (bpy.types.Object, bpy.types.Mesh, bpy.types.Material):
            for item in owned[1:]:
                if not isinstance(item, item_type):
                    continue
                try:
                    if item.users == 0:
                        bpy.data.batch_remove(ids=[item])
                except ReferenceError:
                    pass


def switch_review(window, target):
    window.scene = target
    _sync_review_views()
    if not bpy.app.timers.is_registered(_poll):
        bpy.app.timers.register(_poll, first_interval=.25)


def _leave_standing(task):
    preview = task.get("preview")
    if preview is not None:
        source = preview.get(SOURCE)
        if source is not None:
            for window in bpy.context.window_manager.windows:
                if window.scene == preview:
                    window.scene = source
        _sync_review_views()


def _requested_window(task):
    request = task.get("review_request")
    if request is None:
        return None
    window, workspace_uid, screen_uid = request
    scene = task["scene"]
    try:
        if (window in bpy.context.window_manager.windows[:] and window.scene == scene
                and window.workspace.session_uid == workspace_uid and window.screen.session_uid == screen_uid
                and not window.screen.is_animation_playing and scene.frame_current == task["first"]
                and scene.frame_subframe == task["subframe"] and api.view(scene)["revision"] == task["revision"]):
            return window
    except ReferenceError:
        pass  # Blender has already disposed of the requesting window or screen.
    task.pop("review_request", None)
    return None


def _check_worn_publication(task, positions, receipt):
    scene = task["scene"]
    moving = task.get("motion_parent") is not None
    history = task["motion_parent"] if moving else task["refit"]
    is_nedo = receipt.get("engine") == "nedo_pure_warp"
    if not np.isfinite(positions).all():
        raise ValueError("精算结果包含非有限布面坐标，已保留上次审样。")
    if not is_nedo:
        if moving and receipt.get("settled_action", {}).get("outcome") == "no_action":
            raise ValueError("静立预算内未达到动作起步条件。已保留静立和上次动作审样，可以调整预算后重试。")
        if not moving and receipt["static_window"]["outcome"] != "numeric_window":
            raise ValueError("改版未在静立预算内达到连续静稳。已保留上次审样。")
        if (receipt.get("contact") != task["refit_guard"]["contact"]
                or receipt.get("refit_source_geometry_sha256") != history["source_geometry_sha256"]
                or receipt.get("refit_source_trajectory_sha256") != history["source_trajectory_sha256"]
                or receipt.get("refit_source_frame") != history["source_frame"]
                or receipt.get("weighted_pin_count") != 0):
            raise ValueError("原生回执中的接触、父穿着或释针状态与提交时不符，已保留上次审样。")
    directory = Path(task["temp"].name) / "publication-check"
    with animated_tryon.at_frame(scene, task["first"] if moving else None):
        exported = gpu_scene.export_scene(scene, directory,
                                          backend="nedo" if is_nedo else "neutral",
                                          prepared_only=not is_nedo,
                                          include_seam_paths=task["capture_seams"], include_seam_observations=True)
        current = refit_review.publication_inputs(scene, scene.get(STATIC_RESULT), exported["geometry"],
                                                  scene_contact_parameters(scene, moving_avatar=moving))
        if moving:
            current = _motion_inputs(scene, current)
        if current != task["refit_guard"]:
            raise ValueError("来源、纸样、人台、摆位、时间线或接触设置已更改。")
        if moving:
            with np.load(task["geometry"], allow_pickle=False) as data:
                if not np.allclose(positions[0], data["x0_m"], atol=1e-5, rtol=0):
                    raise ValueError("动作初态与静立审样的末态不符。")
                motion = _motion_clip(scene, scene.gpw_motion_source or scene.gpw_place.reference,
                                      task["first"], task["last"], task["job"].fps, data["body_x_m"],
                                      data["body_tri"], directory / "motion.npz")
            with motion.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != receipt["motion_sha256"]:
                    raise ValueError("精算期间人台动作轨迹已改变。")


def finish(scene):
    """Poll once from either an agent or Blender's timer; publish only a complete, verified job."""
    task = _jobs.get(scene.session_uid)
    if task is None:
        return scene.get(RESULT)
    window = _requested_window(task)
    job = task["job"]
    if job.process.poll() is None:
        try:
            _progress(task)
        except (OSError, EOFError, KeyError, ValueError):
            # Worker may currently be replacing its diagnostics or writing a frame.
            pass
        return None
    try:
        if job.process.returncode:
            receipt = json.loads(job.diagnostics.read_text(encoding="utf-8")) if job.diagnostics.is_file() else {}
            with job.log.open("rb") as stream:
                stream.seek(max(0, job.log.stat().st_size - 2048))
                tail = stream.read().decode("utf-8", errors="replace").strip().splitlines()
            raise RuntimeError(receipt.get("error") or (tail[-1] if tail else f"子进程退出 {job.process.returncode}"))
        positions, _, receipt = job.read()
        if task.get("refit") or task.get("motion_parent"):
            try:
                _check_worn_publication(task, positions, receipt)
            except (ValueError, RuntimeError, KeyError, TypeError, ReferenceError) as exc:
                raise ValueError(f"未发布本次精算。{exc}") from exc
        review_task = task
        if getattr(job, "settles_motion", False) and "settled_action" in receipt:
            review_task = task | {"settle": receipt["settle_frames_actual"]}
            if receipt["settled_action"]["outcome"] == "no_action":
                review_task["clip"] = None
        result = _publish(review_task, positions, receipt, None)
        if task.get("preview") is not None and review_task["clip"] is not None:
            task["preview"][RESULT] = result
        label = "静立" if review_task["clip"] is None else "动作"
        _notices[scene.session_uid] = f"{label}完成 · {len(positions)} 帧 · 原生求解 {receipt['native_wall_s']:.1f} 秒"
        if "static_window" in receipt:
            reached = receipt["static_window"]["outcome"] == "numeric_window"
            _notices[scene.session_uid] += " · 已达位移和缝隙条件" if reached else " · 已到预算，尚未穿稳"
            if getattr(job, "settles_motion", False) and not reached:
                _notices[scene.session_uid] += "，动作未启动"
        if window is not None:
            try:
                switch_review(window, result)
            except (ReferenceError, RuntimeError, ValueError):
                _notices[scene.session_uid] += " · 可点「回看静立」打开末帧"
        return result
    except Exception as exc:
        if task.get("motion_parent"):
            _leave_standing(task)
        _notices[scene.session_uid] = f"精算失败 · {exc}"
        raise
    finally:
        _jobs.pop(scene.session_uid, None)
        task["temp"].cleanup()


def cancel(scene):
    task = _jobs.get(scene.session_uid)
    if task is None:
        raise ValueError("本场景没有运行中的精算。")
    task["job"].cancel_motion()
    _leave_standing(task)
    _jobs.pop(scene.session_uid)
    task["temp"].cleanup()
    _notices[scene.session_uid] = "已取消本次精算"


def _poll():
    had_jobs = bool(_jobs)
    for uid, task in list(_jobs.items()):
        if not any(scene.session_uid == uid for scene in bpy.data.scenes):
            task["job"].cancel_motion()
            task["temp"].cleanup()
            del _jobs[uid]
            continue
        try:
            finish(task["scene"])
        except Exception as exc:
            _notices[uid] = f"精算失败 · {exc}"
    _sync_review_views()
    if had_jobs:
        joint_arrangement_ui._redraw()
    return .25 if _jobs or _previews or _visible_spaces else None


def prepare_save():
    for task, _, _owned in list(_previews.values()):
        _leave_standing(task)
    for space in _visible_spaces.values():
        try:
            space.show_object_viewport_mesh = False
        except ReferenceError:
            pass
    _visible_spaces.clear()


def restore_review_views():
    _sync_review_views()
    if _visible_spaces and not bpy.app.timers.is_registered(_poll):
        bpy.app.timers.register(_poll, first_interval=.25)


def clear():
    prepare_save()
    for task in list(_jobs.values()):
        try:
            task["job"].cancel_motion()
        except Exception:
            pass
        try:
            task["temp"].cleanup()
        except OSError:
            pass
    _jobs.clear()
    _notices.clear()
    if bpy.app.timers.is_registered(_poll):
        bpy.app.timers.unregister(_poll)
