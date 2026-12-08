"""Right-viewport playback and handoff to the isolated native cloth solver."""

from dataclasses import dataclass
from time import monotonic

import bpy
from bpy.app.handlers import persistent

from . import api, canvas, gpu_playback, live_cloth, placement_ui, spatial_inspect, spatial_surface, workspace


@dataclass
class Playback:
    scene: object
    pending_token: object = None
    changed_at: float = 0
    failed: bool = False
    next_step: float = 0
    job: object = None
    used_worker: bool = False
    target: tuple | None = None
    paused_since: float = 0.


_playing = {}
_notices = {}
_keys = []
_SETTLE = .2


def message(scene):
    notice = _notices.get(scene.session_uid, ('', 0, None))[0]
    return notice or getattr(live_cloth._session(scene), 'engine_notice', '')


def pending_frame(scene):
    playback = _playing.get(scene.session_uid)
    if playback and playback.job is not None:
        return live_cloth.frame(scene) + 1
    return None


def discard_pending(scene):
    """Stop a proposal without modifying the last published frame."""
    playback = _playing.get(scene.session_uid)
    if playback and playback.job is not None:
        from . import async_worker
        job, playback.job = playback.job, None
        (gpu_playback if getattr(job,'gpu',False) else async_worker).cancel(job)


def finish_at_target(scene):
    playback = _playing.get(scene.session_uid)
    if playback and playback.job is not None:
        info = live_cloth.grab_info(scene)
        if info is not None and playback.target != tuple(info['target_world']):
            discard_pending(scene)


def _forget(scene):
    discard_pending(scene)
    playback = _playing.pop(scene.session_uid, None)
    gpu_playback.close(scene)
    if playback and playback.used_worker:
        from . import async_worker
        async_worker.close(scene)


def interactive_step(scene):
    if bpy.app.background:
        return False
    from . import async_worker
    return getattr(live_cloth._session(scene),'gpu_playback',False) or async_worker.supports(scene)


def _advance_display(playback, now):
    from . import async_worker, cloth_grab_ui
    scene = playback.scene
    backend = gpu_playback if getattr(live_cloth._session(scene),'gpu_playback',False) else async_worker
    if playback.job is not None:
        backend = gpu_playback if getattr(playback.job,'gpu',False) else async_worker
        status = backend.poll(playback.job, scene, allow_moving_grab=playback.target is not None)
        if status == 'PENDING':
            return
        playback.job = None
        if status == 'APPLIED':
            cloth_grab_ui.after_published(scene, playback.target)
        _redraw(scene)
        if backend is gpu_playback:
            return
    elif interactive_step(scene):
        info = live_cloth.grab_info(scene)
        playback.target = tuple(info['target_world']) if info is not None else None
        playback.used_worker = True
        playback.job = backend.submit(scene)
        _redraw(scene)
    else:
        info = live_cloth.grab_info(scene)
        target = tuple(info['target_world']) if info is not None else None
        live_cloth.step(scene)
        cloth_grab_ui.after_published(scene, target)
        _redraw(scene)
    playback.next_step = now + 1 / live_cloth.FPS


def ground_lift_mm(scene):
    notice = _notices.get(scene.session_uid)
    if notice and notice[1] and notice[2] == live_cloth.input_token(scene):
        return notice[1]
    return 0.


def _remember(scene, exc):
    clearance = getattr(exc, 'clearance_mm', {})
    lift = (max(clearance.values()) + 5.) if clearance else 0.
    _notices[scene.session_uid] = str(exc), lift, live_cloth.input_token(scene) if lift else None


def _redraw(scene):
    for win in bpy.context.window_manager.windows:
        if win.scene == scene and workspace._is_workspace(win.workspace):
            for area in win.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()


def _in_workspace(scene):
    return any(win.scene == scene and workspace._is_workspace(win.workspace)
               for win in bpy.context.window_manager.windows)


def _tick():
    now = monotonic()
    for uid, run in tuple(_playing.items()):
        try:
            scene = run.scene
            mode = live_cloth.state(scene)
            if mode == 'IDLE' or not _in_workspace(scene):
                from . import cloth_grab_ui
                cloth_grab_ui.clear(scene)
                if mode != 'IDLE':
                    live_cloth.reset(scene)
                _forget(scene)
                continue
            if mode == 'PAUSED' or live_cloth.inputs_changed(scene):
                discard_pending(scene)
                from . import cloth_grab_ui
                if cloth_grab_ui.release_waiting(scene):
                    cloth_grab_ui.finish(scene, immediate=True)
                # A paused GPU cloth is still an interactive target for the next drag.
                # Reset, workspace exit, and host shutdown own its lifetime.
                if mode == 'PAUSED' and run.used_worker and not getattr(live_cloth._session(scene), 'gpu_playback', False):
                    run.paused_since = run.paused_since or now
                    if now - run.paused_since >= 30.:
                        from . import async_worker
                        async_worker.close(scene)
                        run.used_worker = False
                try:
                    live_cloth.require_material_unchanged(scene)
                    live_cloth.require_avatar_unchanged(scene)
                except live_cloth.LiveClothError as exc:
                    if not run.failed:
                        _remember(scene, exc)
                        _redraw(scene)
                    run.failed = True
                    continue
            if live_cloth.inputs_changed(scene):
                token = live_cloth.input_token(scene)
                if token != run.pending_token:
                    run.pending_token, run.changed_at, run.failed = token, now, False
                if run.failed or now - run.changed_at < _SETTLE:
                    continue
                try:
                    live_cloth.start(scene)
                    if mode == 'PAUSED':
                        live_cloth.pause(scene)
                    _notices.pop(uid, None)
                except (ValueError, RuntimeError) as exc:
                    run.failed = True
                    live_cloth.pause(scene)
                    _remember(scene, exc)
                _redraw(scene)
            else:
                run.pending_token, run.failed = None, False
                if mode == 'RUNNING' and (now >= run.next_step or getattr(run.job,'gpu',False)):
                    run.paused_since = 0.
                    _advance_display(run, now)
            if not run.failed:
                run.pending_token = None
        except ReferenceError:
            gpu_playback.close(uid)
            if run.used_worker:
                from . import async_worker
                async_worker.close(uid)
            _playing.pop(uid, None)
        except (ValueError, RuntimeError) as exc:
            from . import cloth_grab_ui
            discard_pending(scene)
            current = live_cloth._session(scene)
            if (getattr(current,'gpu_playback',False) and current.frame==1
                    and not hasattr(current,'gpu_first_frame')):
                live_cloth.reset(scene)
                _forget(scene)
            else:
                live_cloth.pause(scene)
            cloth_grab_ui.after_failed_step(scene, exc)
            _remember(scene, exc)
            _redraw(scene)
    if not _playing:
        return None
    # Yield to input and redraw between steps. Solver time already counts
    # towards the frame interval, especially for fine sewn meshes.
    now = monotonic()
    return min((.004 if getattr(r.job,'gpu',False) else .025 if r.job is not None else .016 if r.pending_token is not None else max(.004, r.next_step - now)
                for r in _playing.values() if live_cloth.state(r.scene) == 'RUNNING'), default=.10)


def _editable(context):
    from . import cut_ui, internal_ui, seam_ui
    if cut_ui.pending(context):
        raise ValueError('请先确认或取消分片预览。')
    if internal_ui.pending(context):
        raise ValueError('请先完成或取消片内线草稿，再开始模拟。')
    if seam_ui.pending(context.scene):
        raise ValueError('请先完成当前配缝，或按 Esc 取消，再开始模拟。')
    if canvas.has_draft(context) or placement_ui.pending(context) or spatial_surface.active(context):
        raise ValueError('请先完成或取消当前的轮廓或试摆，再开始模拟。')


def before_seam_edit(scene):
    if live_cloth.state(scene) == 'RUNNING':
        raise ValueError('请按空格暂停，再编辑这条缝。')


def after_seam_edit(scene, *, enabled_here=()):
    """Refresh playback feedback after a paper edit or an activation on paused cloth."""
    uid = scene.session_uid
    if enabled_here:
        names = '、'.join(enabled_here)
        _notices[uid] = f'第 {live_cloth.frame(scene)} 帧已启用「{names}」，按空格继续收缝。', 0, None
        _redraw(scene)
        return
    if live_cloth.state(scene) == 'PAUSED' and live_cloth.material_issue(scene) is None:
        live_cloth.reset(scene)
        _forget(scene)
    # A rejected start has no active simulation. Its diagnostic still belongs
    # to the previous seam configuration; keep a separate ground-lift request.
    notice = _notices.get(uid)
    if notice and not notice[1]:
        _notices.pop(uid, None)
    _redraw(scene)


def _start(context):
    from . import precise_tryon
    scene = context.scene
    if scene.get(precise_tryon.SOURCE):
        raise ValueError('当前为精算结果审看场景，请先点击「返回制版场景」再启动实时试衣。')
    if not api.view(scene).get('pieces'):
        raise ValueError('当前场景还没有裁片，请先在左侧画布点击「画轮廓」绘制首张裁片。')
    _editable(context)
    discard_pending(scene)
    live_cloth.start(scene)
    _forget(scene)
    spatial_inspect.cancel_measure(context)
    ensure_playback(scene)


def ensure_playback(scene):
    if scene.session_uid not in _playing:
        _playing[scene.session_uid] = Playback(scene, next_step=monotonic() + 1 / 24)
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=.04)


def _right_canvas(context):
    return (workspace.role(context) == '3D' and context.region is not None
            and context.region.type == 'WINDOW' and context.mode == 'OBJECT')


def _simulation_canvas(context):
    if _right_canvas(context):
        return True
    return (workspace.role(context) == '2D' and context.region is not None
            and context.region.type == 'WINDOW' and context.mode == 'OBJECT'
            and context.scene.gpw_ui.tool == 'FASTENER')


def _pending_fastener(scene):
    if scene.gpw_ui.tool != 'FASTENER':
        return False
    from . import fastener_ui
    return fastener_ui.state(scene).mode != 'SELECT'


def playback_label(scene, *, shortcut=False):
    state = live_cloth.state(scene)
    failed = live_cloth.retry_frame(scene)
    if failed is not None:
        return f'重试 F{failed}' + ('  空格' if shortcut else '')
    if state == 'PAUSED' and live_cloth.motion_finished(scene):
        if live_cloth.inputs_changed(scene):
            return '从摆位重算'
        return '动作已结束'
    label = {'IDLE':'模拟', 'RUNNING':'暂停', 'PAUSED':'继续'}[state]
    return label + '  空格' if shortcut else label


class GPW_OT_sim_toggle(bpy.types.Operator):
    bl_idname = 'gpw.sim_toggle'
    bl_label = '模拟／暂停／继续'
    bl_description = '从确认的裁片摆位开始，空格暂停，再按空格继续'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return _simulation_canvas(context)

    def execute(self, context):
        from . import cut_ui, surface_pen_ui
        scene = context.scene
        mode = live_cloth.state(scene)
        if surface_pen_ui.pending(context):
            return bpy.ops.gpw.resolve_draft('INVOKE_DEFAULT', intent='PLAY')
        try:
            if mode != 'RUNNING' and _pending_fastener(scene):
                raise ValueError('请先完成或取消当前扣件操作，再开始试衣。')
            if cut_ui.pending(context):
                raise ValueError('请先确认或取消分片预览。')
            if mode == 'RUNNING':
                from . import cloth_grab_ui
                if cloth_grab_ui.state(scene).holding:
                    cloth_grab_ui.finish(scene, immediate=True)
                live_cloth.pause(scene)
            elif mode == 'PAUSED':
                live_cloth.require_material_unchanged(scene)
                live_cloth.require_avatar_unchanged(scene)
                retry = live_cloth.retry_frame(scene) is not None
                if not retry and live_cloth.inputs_changed(scene):
                    _start(context)
                else:
                    if live_cloth.resume(scene, retry=retry) == 'RUNNING':
                        ensure_playback(scene)
                    elif live_cloth.motion_finished(scene):
                        self.report({'INFO'}, '动作已结束。可检查末姿、保存试衣帧或还原摆位。')
            else:
                _start(context)
            if live_cloth.state(scene) == 'RUNNING' and scene.gpw_ui.tool == 'SURFACE_PEN':
                workspace.set_tool(context, 'SELECT')
        except (ValueError, RuntimeError) as exc:
            _remember(scene, exc)
            self.report({'WARNING'}, str(exc))
            _redraw(scene)
            return {'CANCELLED'}
        _notices.pop(scene.session_uid, None)
        _redraw(scene)
        return {'FINISHED'}


class GPW_OT_sim_reset(bpy.types.Operator):
    bl_idname = 'gpw.sim_reset'
    bl_label = '还原模拟前摆位'
    bl_description = '结束本轮模拟，回到已确认的裁片摆位与预弯'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return _simulation_canvas(context)

    def execute(self, context):
        from . import cut_ui, surface_pen_ui
        scene = context.scene
        if surface_pen_ui.pending(context):
            return bpy.ops.gpw.resolve_draft('INVOKE_DEFAULT', intent='RESET_SIM')
        if cut_ui.pending(context):
            self.report({'WARNING'}, '请先确认或取消分片预览。')
            return {'CANCELLED'}
        from . import cloth_grab_ui
        cloth_grab_ui.clear(scene)
        _forget(scene)
        live_cloth.reset(scene)
        _notices.pop(scene.session_uid, None)
        _redraw(scene)
        return {'FINISHED'}


def _restart(operator, context):
    try:
        _start(context)
    except (ValueError, RuntimeError) as exc:
        _remember(context.scene, exc)
        operator.report({'WARNING'}, str(exc))
        _redraw(context.scene)
        return {'CANCELLED'}
    _notices.pop(context.scene.session_uid, None)
    _redraw(context.scene)
    return {'FINISHED'}


class GPW_OT_sim_restart_avatar(bpy.types.Operator):
    bl_idname = 'gpw.sim_restart_avatar'
    bl_label = '从原摆位重算'
    bl_description = '采用当前人台姿势、裁片摆位与固定点，重新开始本轮模拟'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return workspace.role(context) == '3D' and context.mode == 'OBJECT'

    def execute(self, context):
        return _restart(self, context)


class GPW_OT_sim_restart_material(bpy.types.Operator):
    bl_idname = 'gpw.sim_restart_material'
    bl_label = '从原摆位重算面料'
    bl_description = '从已确认摆位重新模拟所有裁片，采用各片当前经向和面料参数'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return workspace._is_workspace(context.workspace) and context.mode == 'OBJECT' and live_cloth.material_issue(context.scene) is not None

    def execute(self, context):
        return _restart(self, context)


class GPW_OT_sim_lift_start(bpy.types.Operator):
    bl_idname = 'gpw.sim_lift_start'
    bl_label = '抬高整组并模拟'
    bl_description = '将全部裁片等量上移至地面上方，确认新摆位后开始模拟；摆位可撤销'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return _right_canvas(context) and ground_lift_mm(context.scene) > 0

    def execute(self, context):
        scene = context.scene
        try:
            _editable(context)
            shift = ground_lift_mm(scene)
            if shift <= 0:
                raise ValueError('摆位已改变，请重新开始模拟。')
            doc = api.view(scene)
            actions = []
            for pid, pose in doc['placements'].items():
                if workspace.is_locked(context, pid, '3D'):
                    raise ValueError('整组抬高涉及锁定的裁片，请先解锁或手动调整摆位。')
                x, y, z = pose['position']
                actions.append(dict(piece=pid, op='placement_transform', position=[x, y, z + shift]))
            api.commit(scene, {'actions':actions}, actor='ui')
            _start(context)
        except (ValueError, RuntimeError) as exc:
            _remember(scene, exc)
            self.report({'WARNING'}, str(exc))
            _redraw(scene)
            return {'CANCELLED'}
        _notices.pop(scene.session_uid, None)
        _redraw(scene)
        return {'FINISHED'}


@persistent
def _clear(*args):
    from . import cloth_grab_ui
    from . import async_worker
    async_worker.close()
    gpu_playback.close()
    cloth_grab_ui.clear()
    _playing.clear()
    _notices.clear()
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)


class GPW_OT_cancel_released_grab(bpy.types.Operator):
    bl_idname = 'gpw.cancel_released_grab'
    bl_label = '取消这次拉布'
    bl_description = '撤销刚刚松手但尚未稳定完成的本次拉布操作'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        from . import cloth_grab_ui
        return _right_canvas(context) and cloth_grab_ui.release_waiting(context.scene)

    def execute(self, context):
        from . import cloth_grab_ui
        cloth_grab_ui.finish(context.scene, cancel=True)
        return {'FINISHED'}


_classes = (gpu_playback.GPW_OT_check_gpu_runtime, gpu_playback.GPW_OT_fill_default_gpu_python,
            gpu_playback.GPWPreferences, GPW_OT_sim_toggle, GPW_OT_sim_reset, GPW_OT_sim_restart_avatar,
            GPW_OT_sim_restart_material, GPW_OT_sim_lift_start, GPW_OT_cancel_released_grab)
_hooks = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre,
          bpy.app.handlers.save_pre)


def register():
    from . import cloth_grab_ui
    cloth_grab_ui.register()
    for cls in _classes:
        bpy.utils.register_class(cls)
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc is not None:
        # Blender binds Space to Frames (playback) or Window (tool/search).
        # Poll also permits either drawing pane while the fastener tool is selected.
        for name in ('Frames', 'Window'):
            km = kc.keymaps.new(name=name, space_type='EMPTY')
            for op, shift in (('gpw.sim_toggle', False), ('gpw.sim_reset', True)):
                item = km.keymap_items.new(op, 'SPACE', 'PRESS', shift=shift, head=True, repeat=False)
                _keys.append((km, item))
        km = kc.keymaps.new(name='3D View', space_type='VIEW_3D')
        item = km.keymap_items.new('gpw.cancel_released_grab', 'ESC', 'PRESS', head=True, repeat=False)
        _keys.append((km, item))
    for hook in _hooks:
        hook.append(_clear)


def unregister():
    _clear()
    for hook in _hooks:
        if _clear in hook:
            hook.remove(_clear)
    while _keys:
        km, item = _keys.pop()
        km.keymap_items.remove(item)
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
    from . import cloth_grab_ui
    cloth_grab_ui.unregister()
