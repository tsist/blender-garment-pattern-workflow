"""Operate the live cloth traction handle from the garment workspace."""
from dataclasses import dataclass
from math import dist

import bpy
from bpy.props import EnumProperty, FloatProperty, FloatVectorProperty
from bpy_extras import view3d_utils
from mathutils import Vector

from . import api, live_cloth, spatial_select, spatial_toolbar, surface_pen_core, workspace, worn_grab

PREFIX = 'CLOTH_GRAB_'
MENU = 'GPW_MT_cloth_grab'
_states = {}


@dataclass
class Interaction:
    armed: bool = False
    hover: object = None
    selected: object = None
    holding: bool = False
    started_paused: bool = False
    axis: str = 'FREE'
    snap: bool = True
    radius: float = 35.
    notice: str = ''
    alignment: str = ''
    previous_lock: bool = False
    grab_id: str = ''
    target_frame: int | None = None
    solved_target: tuple | None = None
    release_pending: bool = False
    last_actual_mm: float = 0.
    worn: bool = False


def state(scene):
    return _states.setdefault(scene.session_uid, Interaction())


def sync_selection(scene):
    st = state(scene)
    if not st.holding and st.selected is not None and scene.gpw_ui.active_id != st.selected.piece_id:
        st.selected = st.hover = None
        st.notice = ''
    return st


def clear(scene=None):
    if scene is None:
        for item in bpy.data.scenes:
            if item.session_uid in _states:
                clear(item)
        _states.clear()
    else:
        st = _states.pop(scene.session_uid, None)
        if st and st.holding:
            api.set_edit_lock(scene, st.previous_lock)
        if st and st.worn and worn_grab.active(scene):
            worn_grab.cancel(scene)


def available(context):
    from . import body_section_ui, cut_ui, design_reference_ui
    return (context.scene.gpw_ui.tool in {'SELECT', 'SELECT_PICK'}
            and (live_cloth.state(context.scene) in {'PAUSED', 'RUNNING'} or worn_grab.active(context.scene))
            and not (cut_ui.pending(context) or body_section_ui.active(context) or design_reference_ui.active(context)))


def enabled(scene):
    st = _states.get(scene.session_uid)
    if st and scene.gpw_ui.tool != 'SELECT_PICK':
        st.armed = False
    return bool(st and st.armed)


def redraw(scene):
    from . import simulation_controls
    simulation_controls._redraw(scene)


def grab_info(scene):
    return worn_grab.info(scene) if worn_grab.active(scene) else live_cloth.grab_info(scene)


def visible_point(context, doc, pid, xy):
    if worn_grab.active(context.scene):
        return worn_grab.visible_point(context, pid, xy) if worn_grab.ready(context.scene) else None
    return surface_pen_core.visible_point(context, doc, pid, xy, allow_running=True)


def pick(context, pixel):
    if not available(context) or spatial_toolbar.blocks(context.region, context.area, pixel):
        return None
    if worn_grab.active(context.scene):
        return worn_grab.pick_view(context, pixel) if worn_grab.ready(context.scene) else None
    hit = surface_pen_core.pick_view(context, api.view(context.scene), pixel, allow_running=True)
    return hit if hit.status == 'HIT' else None


def observe(context, pixel):
    st = state(context.scene)
    if st.holding:
        return
    hit = pick(context, pixel) if pixel is not None else None
    if hit != st.hover:
        st.hover = hit
        redraw(context.scene)


def select(context, hit):
    st = state(context.scene)
    st.selected = hit
    st.notice = ''
    spatial_select.set_ids(context, (hit.piece_id,), active=hit.piece_id)
    redraw(context.scene)


def begin(context, hit):
    from . import simulation_controls
    scene = context.scene
    st = state(scene)
    if st.release_pending:
        raise ValueError('上一笔拉布还在计算。可等待布面更新，或取消这次抓取。')
    using_worn = worn_grab.active(scene)
    backend = worn_grab if using_worn else live_cloth
    was_paused = not using_worn and live_cloth.state(scene) == 'PAUSED'
    handle = backend.grab_begin(scene, hit.piece_id, hit.paper, st.radius, expected_frame=backend.frame(scene))
    st.worn = using_worn
    st.grab_id = handle['grab_id']
    st.holding = True
    st.target_frame = None
    st.solved_target = None
    st.release_pending = False
    st.last_actual_mm = 0.
    st.previous_lock = api.is_edit_locked(scene)
    api.set_edit_lock(scene, True)
    st.started_paused = was_paused
    try:
        if was_paused:
            live_cloth.resume(scene)
        if not using_worn:
            simulation_controls.ensure_playback(scene)
    except (RuntimeError, ValueError):
        finish(scene, cancel=True)
        raise
    st.alignment = ''
    select(context, hit)


def update_target(scene, target):
    st = state(scene)
    if not owns_grab(scene):
        raise ValueError('抓布会话已经变更，请重新选择落点。')
    if st.release_pending:
        raise ValueError('已松开鼠标，正在计算最后一次牵引。')
    old = grab_info(scene)['target_world']
    backend = worn_grab if st.worn else live_cloth
    backend.grab_update(scene, tuple(target))
    if st.target_frame is None or tuple(old) != tuple(target):
        st.target_frame = backend.frame(scene)


def owns_grab(scene):
    st = _states.get(scene.session_uid)
    if not st or not st.holding:
        return False
    info = grab_info(scene)
    return info is not None and info['grab_id'] == st.grab_id


def release_waiting(scene):
    st = _states.get(scene.session_uid)
    return bool(st and st.release_pending)


def after_published(scene, target):
    st = _states.get(scene.session_uid)
    if st and st.holding:
        st.solved_target = target
        if st.release_pending and owns_grab(scene):
            if tuple(live_cloth.grab_info(scene)['target_world']) == target:
                finish(scene, immediate=True)


def after_failed_step(scene, exc):
    st = _states.get(scene.session_uid)
    if st and st.holding:
        finish(scene, immediate=True)
        st.notice = str(exc)


def worn_finished(scene, message):
    """Main-thread completion of an owned PPF gesture, including failed or cancelled work."""
    st = _states.get(scene.session_uid)
    if not st or not st.worn:
        return
    if st.holding:
        api.set_edit_lock(scene, st.previous_lock)
    st.holding = st.release_pending = st.worn = False
    st.grab_id = st.alignment = ''
    st.notice = message
    redraw(scene)


def finish(scene, *, cancel=False, immediate=False):
    from . import simulation_controls
    st = state(scene)
    if st.worn:
        if cancel:
            if worn_grab.active(scene):
                worn_grab.cancel(scene)
            worn_finished(scene, '已取消，已恢复抓取前状态')
        elif st.holding and not st.release_pending and owns_grab(scene):
            info = grab_info(scene)
            st.last_actual_mm = dist(info['origin_world'], info['actual_world']) * 1000.
            st.release_pending = True
            try:
                worn_grab.grab_release(scene)
            except (RuntimeError, ValueError):
                st.release_pending = False
                raise
            redraw(scene)
        return
    if st.holding:
        if owns_grab(scene):
            if cancel:
                simulation_controls.discard_pending(scene)
                live_cloth.grab_cancel(scene)
            else:
                info = live_cloth.grab_info(scene)
                if not immediate and st.target_frame is not None and live_cloth.state(scene) == 'RUNNING':
                    if simulation_controls.interactive_step(scene):
                        if tuple(info['target_world']) != st.solved_target:
                            simulation_controls.finish_at_target(scene)
                            st.release_pending = True
                            redraw(scene)
                            return
                    elif live_cloth.frame(scene) == st.target_frame:
                        try:
                            live_cloth.step(scene)
                        except (ValueError, RuntimeError) as exc:
                            live_cloth.pause(scene)
                            st.notice = str(exc)
                            live_cloth.grab_release(scene)
                            api.set_edit_lock(scene, st.previous_lock)
                            st.holding = False
                            redraw(scene)
                            raise
                simulation_controls.discard_pending(scene)
                info = live_cloth.grab_info(scene)
                if info is not None:
                    st.last_actual_mm = dist(info['origin_world'], info['actual_world']) * 1000.
                live_cloth.grab_release(scene)
                st.release_pending = False
                if st.started_paused and live_cloth.state(scene) == 'RUNNING':
                    live_cloth.pause(scene)
        st.holding = False
        st.release_pending = False
        api.set_edit_lock(scene, st.previous_lock)
        st.notice = '已取消，已恢复抓取前状态' if cancel else f'松手位移 {st.last_actual_mm:.2f} mm'
    st.alignment = ''
    redraw(scene)


def constrain(delta, axis):
    return Vector(tuple(value if axis == 'FREE' or axis == 'XYZ'[i] else 0.
                        for i, value in enumerate(delta)))


def _snap_point(context, pixel):
    doc = api.view(context.scene)
    hit = pick(context, pixel)
    if hit is None:
        return None
    best = 10.
    snap = None
    points = doc['pieces'][hit.piece_id]['points']
    using_worn = worn_grab.active(context.scene)
    for point in sorted(points, key=lambda p: dist(hit.paper, (p['x'], p['y'])))[:3]:
        xy = (point['x'], point['y'])
        world = (visible_point(context, doc, hit.piece_id, xy) if using_worn else
                 surface_pen_core.paper_to_world(context.scene, doc, hit.piece_id, xy, context=context, allow_running=True))
        if world is None:
            continue
        projected = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, Vector(world))
        if projected is not None and dist(projected, pixel) < best:
            if not using_worn and visible_point(context, doc, hit.piece_id, xy) is None:
                continue
            best = dist(projected, pixel)
            snap = Vector(world), doc['pieces'][hit.piece_id]['name']
    return snap


def _target(context, origin, start_pixel, pixel, axis):
    region, rv3d = context.region, context.region_data
    project = view3d_utils.region_2d_to_location_3d
    delta = project(region, rv3d, pixel, origin) - project(region, rv3d, start_pixel, origin)
    if axis != 'FREE':
        # The projection of a chosen world axis can be arbitrarily short.
        # When it faces the camera, vertical mouse movement controls depth.
        direction = constrain((1., 1., 1.), axis)
        normal = rv3d.view_rotation @ Vector((0., 0., 1.))
        planar = direction - normal * direction.dot(normal)
        if planar.length_squared > .01:
            delta = direction * (delta.dot(planar) / planar.length_squared)
        else:
            up = rv3d.view_rotation @ Vector((0., 1., 0.))
            delta = direction * delta.dot(up)
    return origin + delta


class PointerDrag:
    """Keep the original gpw.interact PRESS and its exact visible material pick."""

    def __init__(self, context, pixel, hit):
        self.hit = hit
        self.start_pixel = tuple(pixel)
        self.started = False
        self.scene_ref = context.scene
        self.area_ref = context.area
        self.region_ref = context.region
        self.axis = state(context.scene).axis

    def cancel(self, context):
        if self.started:
            finish(self.scene_ref, cancel=True)

    def modal(self, context, event):
        from . import canvas
        scene = self.scene_ref
        st = state(scene)
        if (context.scene != scene or self.area_ref not in tuple(context.screen.areas)
                or not workspace._is_workspace(context.workspace) or not available(context)):
            self.cancel(context)
            return {'CANCELLED'}
        if self.started and not owns_grab(scene):
            finish(scene)
            return {'FINISHED'}
        if event.type in {'WINDOW_DEACTIVATE', 'ESC', 'RIGHTMOUSE'}:
            self.cancel(context)
            return {'CANCELLED'}
        try:
            released = event.type == 'LEFTMOUSE' and event.value == 'RELEASE'
            if released:
                pixel = canvas._mouse(event, self.region_ref)
                if not self.started and dist(pixel, self.start_pixel) < max(3, context.preferences.inputs.drag_threshold_mouse):
                    select(context, self.hit)
                    return {'FINISHED'}
            if event.type == 'SPACE' and event.value == 'PRESS':
                if self.started:
                    finish(scene, immediate=True)
                    if live_cloth.state(scene) == 'RUNNING':
                        live_cloth.pause(scene)
                return {'FINISHED'} if self.started else {'FINISHED', 'PASS_THROUGH'}
            if event.type in {'X', 'Y', 'Z'} and event.value == 'PRESS':
                self.axis = 'FREE' if event.type == self.axis else event.type
            elif event.type != 'MOUSEMOVE' and not released:
                return {'PASS_THROUGH'}
            with context.temp_override(area=self.area_ref, region=self.region_ref):
                pixel = canvas._mouse(event, self.region_ref)
                if not canvas._inside_canvas(event, self.area_ref, self.region_ref) or spatial_toolbar.blocks(self.region_ref, self.area_ref, pixel):
                    if released and self.started:
                        finish(scene)
                    return {'FINISHED'} if released else {'RUNNING_MODAL'}
                if not self.started:
                    threshold = max(3, context.preferences.inputs.drag_threshold_mouse)
                    if dist(pixel, self.start_pixel) < threshold:
                        return {'RUNNING_MODAL'}
                    begin(context, self.hit)
                    self.started = True
                origin = Vector(grab_info(scene)['origin_world'])
                target = _target(context, origin, self.start_pixel, pixel, self.axis)
                pull_through = bool(event.ctrl and event.alt)
                untangle = bool(event.ctrl and event.shift and not event.alt)
                run_s = live_cloth._session(scene) if not st.worn else None
                if run_s is not None and run_s.grab_solver is not None and run_s.grab_solver.grab is not None:
                    run_s.grab_solver.grab.pull_through = pull_through
                    run_s.grab_solver.grab.untangle = untangle
                st.alignment = '' if self.axis == 'FREE' else self.axis + ' 轴'
                if pull_through:
                    st.alignment = (st.alignment + ' · ' if st.alignment else '') + '穿层拉布(Ctrl+Alt)'
                elif untangle:
                    st.alignment = (st.alignment + ' · ' if st.alignment else '') + '保长解缠(Ctrl+Shift)'
                snap = _snap_point(context, pixel) if st.snap and not event.alt and not event.ctrl else None
                if snap:
                    target = origin + constrain(snap[0] - origin, self.axis)
                    st.alignment = (st.alignment + ' · ' if st.alignment else '') + '对齐 ' + snap[1]
                update_target(scene, target)
                redraw(scene)
                if released:
                    finish(scene)
                    return {'FINISHED'}
        except (RuntimeError, ValueError) as exc:
            self.cancel(context)
            st.notice = str(exc)
            redraw(scene)
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}


class GPW_OT_cloth_grab_action(bpy.types.Operator):
    bl_idname = 'gpw.cloth_grab_action'
    bl_label = '拉布操作'
    bl_description = '在试衣运行或暂停状态下开启、松手、冻结或退出三维拉布理顺工具'
    bl_options = {'INTERNAL'}
    action: bpy.props.StringProperty()

    def execute(self, context):
        scene = context.scene
        st = state(scene)
        try:
            if self.action == 'ENTER':
                workspace.set_tool(context, 'SELECT_PICK')
                if scene.gpw_ui.tool != 'SELECT_PICK':
                    return {'CANCELLED'}
                if worn_grab.active(scene):
                    st.worn = True
                elif live_cloth.state(scene) == 'IDLE' and worn_grab.eligible(scene):
                    if bpy.app.background:
                        worn_grab.start(scene)
                    else:
                        worn_grab.start(scene, window=context.window)
                    st.worn = True
                    st.notice = ''
                elif live_cloth.state(scene) == 'IDLE':
                    from . import simulation_controls
                    simulation_controls._start(context)
                    live_cloth.pause(scene)
                st.armed = True
            elif self.action in {'RELEASE', 'CANCEL', 'EXIT'}:
                finish(scene, cancel=self.action != 'RELEASE')
                if self.action == 'EXIT':
                    st.armed = False
                    st.hover = st.selected = None
                    workspace.set_tool(context, 'SELECT')
            elif self.action == 'FREEZE':
                pid = scene.gpw_ui.active_id
                if not pid:
                    raise ValueError('请先单击要冻结或解冻的裁片。')
                if worn_grab.active(scene):
                    frozen = pid not in worn_grab.frozen_pieces(scene)
                    worn_grab.freeze_piece(scene, pid, frozen=frozen)
                else:
                    frozen = pid not in live_cloth.frozen_pieces(scene)
                    if live_cloth.state(scene) != live_cloth.IDLE:
                        live_cloth.freeze_piece(scene, pid, frozen=frozen)
                try:
                    api.toggle_freeze(scene, pid, frozen=frozen, actor='ui')
                except Exception:
                    pass
                st.notice = '已冻结所选裁片（已保存）' if frozen else '已解冻所选裁片（已保存）'
            elif self.action == 'SOLO':
                bpy.ops.gpw.spatial_action(action='SOLO')
            elif self.action == 'SHOW':
                bpy.ops.gpw.spatial_action(action='RESTORE_VISIBLE')
            redraw(scene)
        except (RuntimeError, ValueError) as exc:
            st.notice = str(exc)
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class GPW_OT_cloth_grab_settings(bpy.types.Operator):
    bl_idname = 'gpw.cloth_grab_settings'
    bl_label = '拉布范围与精确位移'
    bl_description = '设置拉布作用半径（mm）或输入精确毫米位移微调局部布面'
    radius: FloatProperty(name='作用半径 (mm)', min=.1, default=35., precision=2)
    offset: FloatVectorProperty(name='世界位移 (mm)', size=3, precision=2)
    axis: EnumProperty(name='拖动方向', items=[(k, v, '') for k,v in
                      [('FREE','观察平面'),('X','世界 X'),('Y','世界 Y'),('Z','世界 Z')]])
    snapping: bpy.props.BoolProperty(name='吸附可见纸样角点（Alt 暂停）', default=True)
    move: bpy.props.BoolProperty(name='从所选落点开始精确拉布')

    def invoke(self, context, event):
        st = state(context.scene)
        self.radius, self.axis, self.snapping = st.radius, st.axis, st.snap
        self.move = False
        self.offset = (0., 0., 0.)
        return context.window_manager.invoke_props_dialog(self, width=330)

    def draw(self, context):
        layout = self.layout
        st = state(context.scene)
        row = layout.row()
        row.enabled = not st.holding
        row.prop(self, 'radius')
        layout.prop(self, 'axis')
        layout.prop(self, 'snapping')
        layout.prop(self, 'move')
        if self.move:
            for index, axis in enumerate('XYZ'):
                layout.prop(self, 'offset', index=index, text=f'世界 {axis} (mm)')
            layout.label(text='确认后持续牵引；使用“松手”结束。')

    def execute(self, context):
        scene = context.scene
        st = state(scene)
        st.axis, st.snap = self.axis, self.snapping
        if not st.holding:
            st.radius = self.radius
        if self.move:
            try:
                if not st.holding:
                    hit = st.selected
                    if not hit or hit.piece_id != scene.gpw_ui.active_id:
                        raise ValueError('请先在可见布面上单击一个材料点。')
                    if visible_point(context, api.view(scene), hit.piece_id, hit.paper) is None:
                        raise ValueError('所选落点已遮挡，请先独显或重新点选。')
                    begin(context, hit)
                origin = Vector(grab_info(scene)['origin_world'])
                update_target(scene, origin + constrain(self.offset, st.axis) * .001)
            except (ValueError, RuntimeError) as exc:
                if st.holding:
                    finish(scene, cancel=True)
                st.notice = str(exc)
                self.report({'WARNING'}, str(exc))
                return {'CANCELLED'}
        redraw(scene)
        return {'FINISHED'}


class GPW_MT_cloth_grab(bpy.types.Menu):
    bl_idname = MENU
    bl_label = '拉布操作'

    def draw(self, context):
        self.layout.operator_context = 'INVOKE_DEFAULT'
        self.layout.operator('gpw.cloth_grab_settings', icon='PREFERENCES')
        for action, label in [('FREEZE','冻结／解冻所选'),('SOLO','独显所选'),('SHOW','恢复显示'),
                              ('RELEASE','松手'),('CANCEL','取消本次抓取'),('EXIT','退出拉布')]:
            self.layout.operator('gpw.cloth_grab_action', text=label).action = action


def dispatch(context, mode):
    action = mode.removeprefix(PREFIX)
    if action == 'MENU':
        bpy.ops.wm.call_menu(name=MENU)
    elif action == 'SETTINGS':
        bpy.ops.gpw.cloth_grab_settings('INVOKE_DEFAULT')
    else:
        bpy.ops.gpw.cloth_grab_action(action=action)


_classes = (GPW_OT_cloth_grab_action, GPW_OT_cloth_grab_settings, GPW_MT_cloth_grab)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    clear()
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
