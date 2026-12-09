"""Static avatar setup and collision diagnostics for the garment viewport."""

import json

import bpy
from bpy.app.handlers import persistent
from bpy.props import EnumProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

from . import api, live_cloth, placement_handles, placement_view, precise_tryon, workspace


SETTINGS = 'AVATAR_SETTINGS'
FOCUS = 'AVATAR_FOCUS'
RESTART = 'AVATAR_RESTART'
_DIRTY_HINT = '当前显示参考物的新姿势或设置，布面仍停在上轮。请从原摆位重算。'
_INK = (.11, .025, .02, 1.)
_ISSUE_COLOR = (1., .41, .26, 1.)
_pressed = {}
_keys = []
_classes = []


def paper_hints(context, hints):
    """Use the same evaluated reference for display in every right-pane tool."""
    settings = context.scene.gpw_place
    reference = settings.reference
    if reference is None or not settings.show_reference:
        return hints
    return dict(hints, reference=reference.name, show_reference=True)


def _piece_name(scene, issue):
    ident = issue.get('piece_id')
    piece = api.view(scene)['pieces'].get(ident)
    return piece['name'] if piece is not None else ''


def needs_restart(issue):
    return issue is not None and issue.get('code') == 'AVATAR_CHANGED'


def notice(scene, previous):
    issue = live_cloth.avatar_issue(scene)
    lines = []
    if needs_restart(issue):
        lines.append(_DIRTY_HINT)
    elif issue is not None:
        name = _piece_name(scene, issue)
        if name and name not in issue['message']:
            lines.append(f'人台碰撞 · {name}')
        lines.append(issue['message'])
    if previous and (issue is None or previous != issue.get('message')):
        lines.append(previous)
    return '\n'.join(line for line in lines if line)


def draw_issue(context, region, view, label):
    """Project the solver's actual problem sample into the shared 3D view."""
    issue = live_cloth.avatar_issue(context.scene)
    if issue is None or issue.get('world') is None:
        return
    world = Vector(issue['world'])
    x, y, z, w = view.perspective_matrix @ Vector((*world, 1.))
    if not (w > 0 and -w <= z <= w):
        return
    point = location_3d_to_region_2d(region, view, world)
    clear = placement_handles.visible_area(region, context.area)
    if point is None or not clear(point, 14):
        return
    placement_view._screen_ring(point, 12, _INK, 4.5)
    placement_view._screen_ring(point, 12, _ISSUE_COLOR, 2.25)
    placement_view._screen_lines(
        ((point + Vector((-6, 0)), point + Vector((6, 0))),
         (point + Vector((0, -6)), point + Vector((0, 6)))), _ISSUE_COLOR, 2.0)
    name = _piece_name(context.scene, issue)
    if name:
        x, y = point[0] + 17, point[1] + 14
        label(name, x, y, color=_ISSUE_COLOR, background=True,
              limit=placement_view.overlay_width(context, region, y))


def _action(layout, action, label, icon):
    layout.operator('gpw.avatar_command', text=label, icon=icon).action = action


def _receipt(review):
    try:
        receipt = json.loads(review["gpw_precise_receipt"])
        return receipt if isinstance(receipt, dict) else {}
    except (KeyError, ValueError, TypeError):
        return {}


def _review_label(layout, source, review):
    from . import ui_chrome

    receipt = _receipt(review)
    revision = receipt.get("revision")
    if revision is None:
        layout.label(text="历史精算 · 纸样修订未知", icon="INFO")
        return
    current = api.view(source)["revision"]
    badge = f"修订 {revision}" + (f"（当前 {current}）" if current != revision else "（最新）")
    layout.label(text=f"精算纸样 · {badge}", icon="CHECKMARK" if current == revision else "INFO")
    if receipt.get("mode") == "static" and "final_speed_mm_s" in receipt:
        speed = receipt["final_speed_mm_s"]
        ui_chrome.draw_wrapped_labels(
            layout,
            f"末步布速：P95 {speed['p95']:.1f} mm/s · 峰值 {speed['max']:.1f} mm/s",
            max_units=34.0,
        )


def draw_review_card(layout, context):
    """Clean review-mode card shown when inspecting a completed static/motion fitting scene."""
    from . import ui_chrome

    scene = context.scene
    source = scene.get(precise_tryon.SOURCE)
    box = layout.box()
    ui_chrome.draw_card_header(box, "精算结果审看模式", icon="HIDE_OFF", badge="只读")
    if precise_tryon.STANDING in scene:
        step = scene[precise_tryon.STANDING]
        box.label(text=f"静立预览 · 第 {step} 步 · 修订 {scene['gpw_standing_revision']}", icon="CHECKMARK")
        p95, peak = scene["gpw_standing_speed_mm_s"]
        ui_chrome.draw_wrapped_labels(box, f"末步布速：P95 {p95:.1f} · 峰值 {peak:.1f} mm/s", max_units=34.0)
        if precise_tryon.standing_running(scene):
            ui_chrome.draw_wrapped_labels(box, precise_tryon.notice(source), max_units=34.0, icon="TIME")
            row = box.row()
            row.scale_y = 1.2
            row.operator("gpw.cancel_precise_tryon", text="取消本次精算并返回", icon="CANCEL")
        elif scene.get(precise_tryon.RESULT):
            row = box.row()
            row.scale_y = 1.25
            row.operator("gpw.view_precise_tryon", text="查看本次完整动作", icon="PLAY").completed = True
    else:
        _review_label(box, source, scene)
        if source is not None and source.get(precise_tryon.STATIC_RESULT) and scene != source.get(precise_tryon.STATIC_RESULT):
            row = box.row()
            row.scale_y = 1.15
            row.operator("gpw.view_precise_tryon", text="切换查看静立末帧", icon="HIDE_OFF").standing_only = True
        if source is not None and source.get(precise_tryon.RESULT) and scene != source.get(precise_tryon.RESULT):
            row = box.row()
            row.scale_y = 1.15
            row.operator("gpw.view_precise_tryon", text="切换查看完整动作", icon="PLAY").completed = True

    box.separator(factor=0.5)
    cta = box.row()
    cta.scale_y = 1.4
    cta.operator("gpw.view_precise_tryon", text="返回制版场景继续编辑", icon="BACK")
    from . import garment_diagnosis, garment_measure
    garment_diagnosis.draw_diagnosis_card(layout, context)
    garment_measure.draw_measure_card(layout, context)
    ui_chrome.draw_wrapped_labels(
        layout,
        "提示：当前场景仅用于观察静立与动作试穿成衣；点击上方按钮可立刻切回制版场景改版或实时拉布。",
        max_units=34.0,
        icon="INFO",
    )


def draw_avatar_box(layout, context):
    """Clean Blender 5.3 collision avatar configuration box (used in 摆位 stage and popup)."""
    from . import ui_chrome

    scene = context.scene
    settings = scene.gpw_place
    mode = live_cloth.state(scene)
    issue = live_cloth.avatar_issue(scene)

    box = layout.box()
    ready = bool(settings.reference and settings.avatar_collision_enabled)
    ui_chrome.draw_card_header(
        box,
        "碰撞人台与贴体留距",
        icon="OUTLINER_OB_MESH",
        badge="已就绪" if ready else "未指定",
    )
    props = box.column(align=True)
    props.use_property_split = True
    props.use_property_decorate = False
    props.prop(settings, 'reference', text='碰撞人台')

    toggles = box.row(align=True)
    toggles.prop(settings, 'show_reference', text='显示参考人台', toggle=True, icon='HIDE_OFF' if settings.show_reference else 'HIDE_ON')
    toggles.prop(settings, 'avatar_collision_enabled', text='启用碰撞', toggle=True, icon='PHYSICS')

    clearance = box.column(align=True)
    clearance.use_property_split = True
    clearance.use_property_decorate = False
    clearance.enabled = settings.avatar_collision_enabled
    clearance.prop(settings, 'avatar_clearance_mm', text='表面留距 (mm)')

    if settings.avatar_collision_enabled and settings.reference is None:
        ui_chrome.draw_wrapped_labels(box, "请先在上方「碰撞人台」中选择场景中的人体网格。", max_units=33.0, icon="INFO")

    if issue is not None:
        name = _piece_name(scene, issue)
        warn = box.box()
        warn.alert = True
        if name:
            warn.label(text=f"碰撞提醒 · {name}", icon="ERROR")
        if issue.get("message"):
            ui_chrome.draw_wrapped_labels(warn, issue["message"], max_units=32.0)
        if issue.get('world') is not None:
            _action(warn, 'FOCUS', '镜头对焦问题点', 'VIEWZOOM')

    restart = needs_restart(issue)
    if restart:
        note = box.box()
        ui_chrome.draw_wrapped_labels(note, "人台姿势或留距已更新，布面仍停在上轮，请点下方从原摆位重算。", max_units=32.0, icon="INFO")
    if mode != 'RUNNING' and (restart or mode == 'PAUSED'):
        _action(box, 'RESTART', '按当前人台从原摆位重算', 'FILE_REFRESH')


def draw_tryon_box(layout, context):
    """High-precision GPU static & animated try-on box (used in 试衣 stage and popup)."""
    from . import automatic_fit, gpu_playback, joint_arrangement_ui as joint, ui_chrome

    scene = context.scene
    box = layout.box()
    py_ready = gpu_playback.interpreter() is not None
    ui_chrome.draw_card_header(
        box,
        "高精度试穿计算（GPU）",
        icon="PHYSICS",
        badge="GPU 就绪" if py_ready else "需配置",
    )

    if not py_ready:
        err = box.box()
        err.alert = True
        ui_chrome.draw_wrapped_labels(
            err,
            "尚未配置 GPU 试衣 Python，请前往「偏好设置 → 插件 → 服装打板工作台」完成检测。",
            max_units=32.0,
            icon="ERROR",
        )

    if automatic_fit.busy(scene):
        ui_chrome.draw_wrapped_labels(box, automatic_fit.status(scene) or "正在运行自动试穿…", max_units=33.0, icon="TIME")
        row = box.row()
        row.scale_y = 1.25
        row.operator("gpw.automatic_fit", text="取消当前试穿", icon="CANCEL").mode = "CANCEL"
    elif precise_tryon.busy(scene):
        step = precise_tryon.standing_step(scene)
        if step is not None:
            row = box.row()
            row.scale_y = 1.2
            row.operator("gpw.view_standing_tryon", text=f"静立预览 · 第 {step} 步", icon="HIDE_OFF")
        row = box.row()
        row.scale_y = 1.2
        row.operator("gpw.cancel_precise_tryon", text="取消后台精算", icon="CANCEL")
    else:
        props = box.column(align=True)
        props.use_property_split = True
        props.use_property_decorate = False
        props.prop(scene, "gpw_nedo_preset", text="求解档位")
        props.prop(scene, "gpw_precise_settle", text="静立帧数")
        box.prop(scene, "gpw_precise_open_static")

        box.separator(factor=0.35)
        fit_rows = dict(automatic_fit.toolbar_rows(scene))
        if "CLEAR_STALE_PLACEMENT" in fit_rows:
            row = box.row()
            row.alert = True
            row.scale_y = 1.2
            row.operator("gpw.joint_arrange_clear", text=fit_rows["CLEAR_STALE_PLACEMENT"], icon="ERROR").stale_only = True
        elif "AUTO_FIT_ARRANGE" in fit_rows:
            row = box.row()
            row.scale_y = 1.25
            row.operator_context = 'INVOKE_DEFAULT'
            row.operator("gpw.automatic_fit", text="一键自动摆位并静立试穿", icon="MOD_CLOTH").mode = "ARRANGE"

        act = box.row(align=True)
        act.scale_y = 1.25
        act.enabled = not scene.get(joint._STALE) and py_ready
        act.operator_context = 'INVOKE_DEFAULT'
        submit = act.operator("gpw.start_precise_tryon", text="仅算静立试穿", icon="OUTLINER_OB_MESH")
        submit.standing_only = True
        submit.open_static = scene.gpw_precise_open_static
        act.operator("gpw.start_precise_tryon", text="后台精算动作", icon="RENDER_ANIMATION").standing_only = False

        first, last = precise_tryon.frame_range(scene)
        ui_chrome.draw_wrapped_labels(box, f"动作帧范围：第 {first}–{last} 帧（跟随场景时间线或预览范围）", max_units=34.0)

        prior = scene.get(precise_tryon.STATIC_RESULT)
        if prior:
            from . import worn_grab
            from .refit_review import SNAPSHOT, can_capture
            if SNAPSHOT in prior:
                r_refit = box.row(align=True)
                r_refit.scale_y = 1.15
                r_refit.operator("gpw.refit_static_review", text="改版后热重稳", icon="FILE_REFRESH").operation = "REFIT"
                if worn_grab.eligible(scene) and not worn_grab.active(scene):
                    r_refit.operator("gpw.cloth_grab_action", text="已穿审样拉布", icon="HAND").action = "ENTER"
            elif can_capture(_receipt(prior)):
                box.operator("gpw.refit_static_review", text="改版前记录重穿来源", icon="FILE_TICK").operation = "CAPTURE"

        # Animated skin continuation (advanced)
        run = live_cloth._session(scene)
        motion = getattr(run, 'animated_tryon', None)
        if motion is not None:
            box.label(text=f"实时接续动作：第 {motion.frame} / {motion.end} 帧 · {motion.source.name}", icon="ARMATURE_DATA")
        else:
            m_col = box.column(align=True)
            m_col.use_property_split = True
            m_col.use_property_decorate = False
            m_col.prop(scene, 'gpw_motion_source', text='动作蒙皮')
            if scene.gpw_motion_source is not None:
                box.operator('gpw.start_animated_tryon', text='从当前暂停态接续试衣', icon='ARMATURE_DATA')

    status = automatic_fit.status(scene)
    if status:
        ui_chrome.draw_wrapped_labels(box, status, max_units=33.0, icon="INFO")

    # Completed results review cards
    has_static = isinstance(scene.get(precise_tryon.STATIC_RESULT), bpy.types.Scene)
    has_motion = isinstance(scene.get(precise_tryon.RESULT), bpy.types.Scene)
    if has_static or has_motion:
        res_box = layout.box()
        ui_chrome.draw_card_header(res_box, "已完成的精算结果", icon="CHECKMARK")
        if has_static:
            _review_label(res_box, scene, scene[precise_tryon.STATIC_RESULT])
            r = res_box.row()
            r.scale_y = 1.15
            r.operator("gpw.view_precise_tryon", text="查看静立试穿结果", icon="HIDE_OFF").standing_only = True
        if has_motion:
            if has_static:
                res_box.separator(factor=0.4)
            _review_label(res_box, scene, scene[precise_tryon.RESULT])
            r = res_box.row()
            r.scale_y = 1.15
            r.operator("gpw.view_precise_tryon", text="播放动作试穿动画", icon="PLAY").completed = True


def _draw_settings(layout, context):
    scene = context.scene
    if scene.get(precise_tryon.SOURCE):
        draw_review_card(layout, context)
        return
    draw_avatar_box(layout, context)
    draw_tryon_box(layout, context)


def arm_popup(context):
    _pressed[context.window.as_pointer()] = context.area.as_pointer()


def _right(context):
    return workspace.role(context) == '3D' and context.mode == 'OBJECT'


class GPW_PT_avatar_collision(bpy.types.Panel):
    bl_idname = 'GPW_PT_avatar_collision'
    bl_label = '人台碰撞与精算'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = '服装打板'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        # Integrated directly into the unified 摆位 & 试衣 stages of GPW_PT_controls.
        return False

    def draw(self, context):
        _draw_settings(self.layout, context)


class GPW_OT_avatar_settings(bpy.types.Operator):
    bl_idname = 'gpw.avatar_settings'
    bl_label = '人台与试穿精算'
    bl_description = '弹出碰撞人台设置、表面留距、静立试穿与动态动作 GPU 精算卡片'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return _right(context)

    def invoke(self, context, _event):
        return context.window_manager.invoke_popup(self, width=380)

    def execute(self, _context):
        return {'FINISHED'}

    def draw(self, context):
        _draw_settings(self.layout, context)


class GPW_OT_avatar_popup_release(bpy.types.Operator):
    bl_idname = 'gpw.avatar_popup_release'
    bl_label = '打开人台与试穿设置'
    bl_description = '松开鼠标后弹出人台碰撞与高精度试穿计算面板'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return _right(context) and context.region is not None and context.region.type == 'WINDOW'

    def invoke(self, context, event):
        from . import spatial_toolbar

        if _pressed.pop(context.window.as_pointer(), None) != context.area.as_pointer():
            return {'PASS_THROUGH'}
        region = context.region
        pixel = event.mouse_x - region.x, event.mouse_y - region.y
        rects = (rect for action, _, rect in spatial_toolbar.rows(context) if action == SETTINGS)
        if not spatial_toolbar.in_rectangles(pixel, rects):
            return {'PASS_THROUGH'}
        bpy.ops.gpw.avatar_settings('INVOKE_DEFAULT')
        return {'FINISHED'}


class GPW_OT_start_animated_tryon(bpy.types.Operator):
    bl_idname = 'gpw.start_animated_tryon'
    bl_label = '接续动作试衣'
    bl_description = '将已穿稳布面接入同拓扑动作蒙皮，当前时间线帧须与人台中立起姿一致'

    @classmethod
    def poll(cls,context):
        return (live_cloth.state(context.scene) == live_cloth.PAUSED and
                context.scene.gpw_motion_source is not None)

    def execute(self,context):
        from . import animated_tryon
        try:
            animated_tryon.attach(context.scene,context.scene.gpw_motion_source)
        except (ValueError,RuntimeError,ReferenceError) as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class GPW_OT_avatar_command(bpy.types.Operator):
    bl_idname = 'gpw.avatar_command'
    bl_label = '人台碰撞操作'
    bl_description = '对焦人台碰撞问题点，或按最新人台姿势从初始摆位重新计算试衣'
    bl_options = {'INTERNAL'}

    action: EnumProperty(items=(('FOCUS', '查看问题点', ''), ('RESTART', '从原摆位重算', '')))

    @classmethod
    def poll(cls, context):
        return _right(context)

    def execute(self, context):
        if self.action == 'FOCUS':
            issue = live_cloth.avatar_issue(context.scene)
            if issue is None or issue.get('world') is None:
                return {'CANCELLED'}
            context.area.spaces.active.region_3d.view_location = issue['world']
            context.area.tag_redraw()
            return {'FINISHED'}
        region = next((entry for entry in context.area.regions if entry.type == 'WINDOW'), None)
        if region is None:
            return {'CANCELLED'}
        with context.temp_override(region=region):
            return bpy.ops.gpw.sim_restart_avatar()


class GPW_OT_start_precise_tryon(bpy.types.Operator):
    bl_idname = "gpw.start_precise_tryon"
    bl_label = "后台精算动作"
    bl_description = "从当前已确认裁片、碰撞人台和时间线动作范围提交一次高精度 GPU 物理试衣计算"

    standing_only: bpy.props.BoolProperty(default=False, options={'SKIP_SAVE', 'HIDDEN'})
    open_static: bpy.props.BoolProperty(default=False, options={'SKIP_SAVE', 'HIDDEN'})

    @classmethod
    def description(cls, context, properties):
        if properties.standing_only:
            if properties.open_static:
                return "计算当前人台姿态的静立试穿；完成后在本窗口打开末帧。切换场景、工作区或改版、改帧后可手动回看"
            return "计算当前人台姿态的静立试穿并留在制版。完成后可点「回看静立」"
        return cls.bl_description

    def invoke(self, context, _event):
        window = context.window if self.standing_only and self.open_static and not bpy.app.background else None
        return self._start(context, window)

    def execute(self, context):
        return self._start(context, None)

    def _start(self, context, window):
        from . import automatic_fit
        try:
            if automatic_fit.busy(context.scene):
                raise ValueError("本场景正在自动试穿，请先完成或取消。")
            precise_tryon.begin_from_settings(context.scene, standing_only=self.standing_only, review_window=window)
        except (OSError, RuntimeError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_refit_static_review(bpy.types.Operator):
    bl_idname = "gpw.refit_static_review"
    bl_label = "改版重穿"
    bl_description = "在修改纸样前保存已穿合体状态，改版后直接从已穿形态继续重稳而无需重新落布"
    operation: bpy.props.EnumProperty(items=(("CAPTURE", "建立重穿来源", "在改版前核对现有静立审样"),
                                              ("REFIT", "改版重稳", "从已穿末态求解当前纸样")), default="REFIT")

    def execute(self, context):
        try:
            if self.operation == "CAPTURE":
                api.prepare_refit_source(context.scene)
                self.report({"INFO"}, "已核对静立来源，可以修改纸样。")
            else:
                window = context.window if context.scene.gpw_precise_open_static else None
                api.start_refit(context.scene, review_window=window)
        except (OSError, ValueError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_cancel_precise_tryon(bpy.types.Operator):
    bl_idname = "gpw.cancel_precise_tryon"
    bl_label = "取消后台精算"
    bl_description = "中止当前正在后台运行的静立或动作 GPU 试穿精算任务"

    def execute(self, context):
        from . import automatic_fit
        try:
            scene = context.scene
            if automatic_fit.busy(scene):
                automatic_fit.cancel(scene)
                self.report({'INFO'}, automatic_fit.status(scene))
                return {'FINISHED'}
            if precise_tryon.STANDING in scene:
                if not precise_tryon.standing_running(scene):
                    return {"CANCELLED"}
                scene = scene[precise_tryon.SOURCE]
            precise_tryon.cancel(scene)
        except (OSError, RuntimeError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_view_standing_tryon(bpy.types.Operator):
    bl_idname = "gpw.view_standing_tryon"
    bl_label = "查看本次精算的静立预览"
    bl_description = "查看本次已写完的静立步，后台继续计算后续动作"

    def execute(self, context):
        try:
            precise_tryon.show_standing(context.window)
        except (OSError, RuntimeError, ValueError, ReferenceError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_view_precise_tryon(bpy.types.Operator):
    bl_idname = "gpw.view_precise_tryon"
    bl_label = "切换精算回看"
    bl_description = "切换到已完成的独立布面与人台动画，或返回制版场景"

    completed: bpy.props.BoolProperty(default=False, options={'SKIP_SAVE', 'HIDDEN'})
    standing_only: bpy.props.BoolProperty(default=False, options={'SKIP_SAVE', 'HIDDEN'})

    def execute(self, context):
        scene = context.scene
        if self.standing_only:
            target = scene.get(precise_tryon.STATIC_RESULT)
        else:
            target = scene.get(precise_tryon.RESULT) if self.completed else (scene.get(precise_tryon.SOURCE) or scene.get(precise_tryon.RESULT))
        if not isinstance(target, bpy.types.Scene):
            return {"CANCELLED"}
        precise_tryon.switch_review(context.window, target)
        return {"FINISHED"}


@persistent
def _clear(*_):
    _pressed.clear()
    precise_tryon.clear()


@persistent
def _before_save(*_):
    precise_tryon.prepare_save()


@persistent
def _after_save_or_load(*_):
    precise_tryon.restore_review_views()


def _handlers():
    return ((bpy.app.handlers.load_pre, _clear), (bpy.app.handlers.exit_pre, _clear),
            (bpy.app.handlers.save_pre, _before_save), (bpy.app.handlers.save_post, _after_save_or_load),
            (bpy.app.handlers.save_post_fail, _after_save_or_load), (bpy.app.handlers.load_post, _after_save_or_load))


def register():
    try:
        bpy.types.Scene.gpw_motion_source = bpy.props.PointerProperty(
            name='动作蒙皮',type=bpy.types.Object,poll=lambda _,obj: obj.type=='MESH')
        bpy.types.Scene.gpw_precise_settle = bpy.props.IntProperty(name="静立帧数", default=72, min=1)
        bpy.types.Scene.gpw_nedo_preset = bpy.props.EnumProperty(
            name="NeDO 求解档位",
            items=(
                ("interactive", "交互档（最快）", "4 子步 × 4 迭代，适合 15 mm 粗摆、双窗实时拖拽与快速拉布理顺"),
                ("fine", "精细档（成衣）", "6 子步 × 5 迭代，适合 8–10 mm 细网格的褶皱、省道与合体定型"),
                ("motion", "动作档（跟身）", "8 子步 × 6 迭代 + 每步动态人台截断，适合抬臂走动等动作试穿"),
            ),
            default="fine",
        )
        bpy.types.Scene.gpw_precise_use_static_window = bpy.props.BoolProperty(
            name="按连续静稳结束静立", default=False, options=set(),
            description="24 帧/秒下连续 12 个间隔满足位移与净缝条件后结束静立或开始动作。预算耗尽则保留静立结果")
        bpy.types.Scene.gpw_precise_open_static = bpy.props.BoolProperty(
            name="完成后打开静立末帧", default=True, options=set(),
            description="在发起试穿的制版窗口显示结果；关闭可继续制版并稍后回看")
        bpy.types.Scene.gpw_precise_narrow_seams = bpy.props.BoolProperty(
            name="精查窄缝（1 mm）", default=False, options=set(),
            description="将布布屏障起效距离和自动缝线原长改为 1 mm，按人台表面留距设置布体起效距离；精算可能更慢")
        bpy.types.Scene.gpw_publish_thickness = bpy.props.BoolProperty(
            name="发布非破坏性厚度与回折厚边", default=True, options=set(),
            description="审样发布时自动为布面挂载实时继承材质的非破坏性实体厚度与回折边线加厚")
        for cls in (GPW_OT_start_animated_tryon, GPW_OT_start_precise_tryon, GPW_OT_refit_static_review, GPW_OT_cancel_precise_tryon,
                    GPW_OT_view_standing_tryon, GPW_OT_view_precise_tryon, GPW_OT_avatar_settings, GPW_OT_avatar_popup_release,
                    GPW_OT_avatar_command, GPW_PT_avatar_collision):
            bpy.utils.register_class(cls)
            _classes.append(cls)
        config = bpy.context.window_manager.keyconfigs.addon
        if config is not None:
            keymap = config.keymaps.new(name='3D View', space_type='VIEW_3D')
            item = keymap.keymap_items.new(GPW_OT_avatar_popup_release.bl_idname, 'LEFTMOUSE', 'RELEASE', head=True)
            _keys.append((keymap, item))
        for handlers, func in _handlers():
            handlers.append(func)
    except Exception:
        unregister()
        raise


def unregister():
    if hasattr(bpy.types.Scene, 'gpw_precise_use_static_window'):
        del bpy.types.Scene.gpw_precise_use_static_window
    if hasattr(bpy.types.Scene, 'gpw_precise_open_static'):
        del bpy.types.Scene.gpw_precise_open_static
    if hasattr(bpy.types.Scene, 'gpw_publish_thickness'):
        del bpy.types.Scene.gpw_publish_thickness
    if hasattr(bpy.types.Scene, 'gpw_precise_narrow_seams'):
        del bpy.types.Scene.gpw_precise_narrow_seams
    if hasattr(bpy.types.Scene, 'gpw_nedo_preset'):
        del bpy.types.Scene.gpw_nedo_preset
    if hasattr(bpy.types.Scene, 'gpw_precise_settle'):
        del bpy.types.Scene.gpw_precise_settle
    if hasattr(bpy.types.Scene,'gpw_motion_source'):
        del bpy.types.Scene.gpw_motion_source
    for handlers, func in _handlers():
        if func in handlers:
            handlers.remove(func)
    while _keys:
        keymap, item = _keys.pop()
        keymap.keymap_items.remove(item)
    while _classes:
        bpy.utils.unregister_class(_classes.pop())
    _clear()
