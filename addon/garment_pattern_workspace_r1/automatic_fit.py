"""One source-owned transaction from loose pattern panels to static fitting."""
import bpy
from bpy.app.handlers import persistent

from . import api, joint_arrangement_ui as joint, live_cloth, precise_tryon as precise


_runs = {}


def busy(scene):
    return scene.session_uid in _runs


def toolbar_rows(scene):
    from . import worn_grab

    if busy(scene):
        return (("AUTO_FIT_CANCEL", "取消试穿"),)
    if (scene.get(precise.SOURCE) or precise.busy(scene) or scene.as_pointer() in joint._jobs
            or live_cloth.state(scene) != "IDLE" or worn_grab.active(scene)):
        return ()
    if scene.get(joint._STALE):
        return (("CLEAR_STALE_PLACEMENT", joint.CLEAR_STALE_LABEL),) if joint.has_stale_placement(scene) else ()
    if joint._AUTHORITY not in scene:
        doc = api.view(scene)
        if not doc.get("pieces") or not scene.gpw_place.avatar_collision_enabled or scene.gpw_place.reference is None:
            return ()
    start = ("AUTO_FIT_STATIC", "静立试穿") if joint._AUTHORITY in scene else ("AUTO_FIT_ARRANGE", "自动摆位试穿")
    if precise.notice(scene).startswith("试穿停止"):
        return (start, ("AUTO_FIT_INFO", "查看停止原因"))
    return (start,)


def status(scene):
    run = _runs.get(scene.session_uid)
    if run and run.get("preview") is not None:
        return "正在生成联合摆位，检查通过后自动提交并试穿"
    return precise.notice(scene)


def _settings(scene):
    return (scene.gpw_place.reference, scene.gpw_place.avatar_collision_enabled,
            scene.gpw_place.avatar_clearance_mm, scene.gpw_precise_narrow_seams,
            scene.gpw_precise_settle, scene.gpw_precise_use_static_window,
            scene.gpw_joint_python, scene.gpw_joint_use_wrists,
            scene.gpw_joint_forearm_L, scene.gpw_joint_forearm_R,
            scene.render.fps, scene.render.fps_base)


def _context(run):
    scene = run["scene"]
    if run["window"] is not None:
        return bpy.context.temp_override(window=run["window"], scene=scene, view_layer=run["layer"])
    return bpy.context.temp_override(scene=scene, view_layer=run["layer"])


def _submit_static(run):
    scene = run["scene"]
    window = run["window"] if run["open_result"] else None
    precise.begin_from_settings(scene, standing_only=True, review_window=window)
    run["solver"] = precise._jobs[scene.session_uid]


def begin(scene, *, window=None, expect_placed=None):
    """Start from the existing placement when present. Omit window for scripted submissions."""
    from . import worn_grab

    if worn_grab.active(scene):
        raise ValueError("请先完成或取消当前已穿拉布。")
    if busy(scene) or precise.busy(scene) or scene.as_pointer() in joint._jobs:
        raise ValueError("本场景已有摆位预览或精算，请先完成或取消。")
    if scene.get(precise.SOURCE) or live_cloth.state(scene) != "IDLE":
        raise ValueError("请先在制版场景结束实时试衣。")
    if scene.get(joint._STALE):
        raise ValueError(str(scene[joint._STALE]))
    placed = joint._AUTHORITY in scene
    if expect_placed is not None and placed != expect_placed:
        raise ValueError("联合摆位状态已改变，请重新选择当前试穿入口。")
    if not scene.gpw_place.avatar_collision_enabled or scene.gpw_place.reference is None:
        raise ValueError("请先在人台碰撞中选择碰撞人台并启用碰撞。")
    if scene.gpw_precise_settle < 1:
        raise ValueError("静立试穿至少需要一个静立帧间隔。")
    if window is not None and (window.scene != scene or window.screen.is_animation_playing):
        raise ValueError("请在发起试穿的制版窗口暂停播放后重试。")
    if bpy.app.background:
        window = None
    layer = window.view_layer if window else (bpy.context.view_layer if bpy.context.scene == scene else scene.view_layers[0])
    run = dict(scene=scene, window=window, layer=layer, open_result=scene.gpw_precise_open_static,
               first=scene.frame_current, subframe=scene.frame_subframe, revision=api.view(scene)["revision"],
               settings=_settings(scene), placed=placed)
    if window is not None:
        run["review_request"] = (window, window.workspace.session_uid, window.screen.session_uid)
    with _context(run):
        if not placed:
            joint.apply_universal_arrange(
                scene,
                mode="smart",
                clearance_mm=float(getattr(scene, "gpw_slot_clearance_mm", 12.0)),
                layer_step_mm=float(getattr(scene, "gpw_slot_layer_step_mm", 8.0)),
            )
            run["placed"] = True
        _submit_static(run)
    _runs[scene.session_uid] = run
    if not bpy.app.timers.is_registered(_poll):
        bpy.app.timers.register(_poll, first_interval=.1)


def _stop(scene, reason):
    run = _runs.pop(scene.session_uid)
    if run.get("preview") is not None and joint._jobs.get(scene.as_pointer()) is run["preview"]:
        joint._dispose(scene)
    if run.get("solver") is not None and precise._jobs.get(scene.session_uid) is run["solver"]:
        precise.cancel(scene)
    suffix = "已提交的联合摆位保留" if run["placed"] else "未提交联合摆位"
    precise._notices[scene.session_uid] = f"{reason} · {suffix}"
    joint._redraw()


def cancel(scene):
    if not busy(scene):
        raise ValueError("本场景没有运行中的自动试穿。")
    _stop(scene, "已取消试穿")


def advance(scene):
    """Poll this scene only. A background caller can drive the same transaction explicitly."""
    uid = scene.session_uid
    run = _runs.get(uid)
    if run is None:
        return
    try:
        if "solver" in run:
            if bpy.app.background and precise._jobs.get(uid) is run["solver"]:
                precise.finish(scene)
            if precise._jobs.get(uid) is not run["solver"]:
                _runs.pop(uid)
            return
        if joint._jobs.get(scene.as_pointer()) is not run["preview"]:
            raise ValueError("原预览已结束或被替换")
        if run["window"] is not None and precise._requested_window(run) is None:
            raise ValueError("请求窗口、场景、工作区、帧或纸样已经改变")
        if (scene.frame_current != run["first"] or scene.frame_subframe != run["subframe"]
                or api.view(scene)["revision"] != run["revision"] or _settings(scene) != run["settings"]
                or joint._AUTHORITY in scene or precise.busy(scene)):
            raise ValueError("纸样、人台、帧、试穿参数、摆位或精算状态已经改变")
        with _context(run):
            preview = joint.finish(scene)
            if preview.get("error"):
                raise ValueError(preview["error"])
            if not preview["ready"]:
                return
            joint.apply(scene, expected_job=preview)
            run.pop("preview")
            run["placed"] = True
            _submit_static(run)
    except Exception as exc:
        _stop(scene, f"试穿停止 · {exc}")


def _poll():
    for uid, run in list(_runs.items()):
        scene = run["scene"]
        try:
            if scene.session_uid == uid:
                advance(scene)
            else:
                _runs.pop(uid, None)
        except ReferenceError:
            _runs.pop(uid, None)
    return .1 if _runs else None


@persistent
def reset(*_):
    for uid, run in list(_runs.items()):
        try:
            _stop(run["scene"], "场景历史或工程已切换，试穿已结束")
        except ReferenceError:
            _runs.pop(uid, None)


class GPW_OT_automatic_fit(bpy.types.Operator):
    bl_idname = "gpw.automatic_fit"
    bl_label = "自动摆位试穿"
    bl_description = "用当前纸样工单生成并校验联合摆位，再按当前碰撞和静立设置试穿；已有摆位可直接试穿"
    mode: bpy.props.EnumProperty(items=[(v, v, "") for v in ("AUTO", "ARRANGE", "STATIC", "CANCEL")],
                                 default="AUTO", options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, _event):
        return self._run(context, context.window)

    def execute(self, context):
        return self._run(context, None)

    def _run(self, context, window):
        try:
            if self.mode == "CANCEL":
                cancel(context.scene)
                self.report({'INFO'}, status(context.scene))
            else:
                begin(context.scene, window=window, expect_placed={"ARRANGE": False, "STATIC": True}.get(self.mode))
        except (ValueError, RuntimeError, OSError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}
