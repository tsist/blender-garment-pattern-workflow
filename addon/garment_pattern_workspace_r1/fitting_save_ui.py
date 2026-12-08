"""Save a verified garment frame with its paper pattern and reopen it paused."""
import bpy
from bpy.app.handlers import persistent

from . import async_worker, cloth_grab_ui, live_cloth, saved_tryon, simulation_controls, workspace

_OPEN_PAUSED = 'gpw_saved_tryon_open_paused'
_after_save = set()
_warnings = {}


def _message(scene, detail):
    simulation_controls._notices[scene.session_uid] = (detail, 0, None)
    simulation_controls._redraw(scene)


def busy_reason(scene):
    if live_cloth.grab_info(scene) is not None or cloth_grab_ui.release_waiting(scene):
        return '请先松手并等布面更新，或点「取消这次拉布」，再保存试衣位置。'
    return ''


def can_save_from_workspace(scene):
    """Keep the active fitting available if the user first needs to resolve a change."""
    try:
        reason = busy_reason(scene)
        if reason:
            raise ValueError(reason)
        if saved_tryon.supports(scene):
            run = live_cloth._session(scene)
            if run.blocked and live_cloth.retry_frame(scene) is None:
                raise ValueError(str(run.blocked))
            async_worker._check_inputs(scene, run)
            if run.blocked:
                saved_tryon.verified_inputs(scene, run)
    except (ValueError, RuntimeError) as error:
        _message(scene, f'{error} 要单独保存纸样，可先还原摆位。')
        return False
    return True


def action(scene):
    """A cheap label for the normal viewport, without unpacking a saved frame."""
    if live_cloth.state(scene) != 'IDLE':
        if saved_tryon.supports(scene):
            if live_cloth.retry_frame(scene) is not None:
                return ('TRYON_SAVE', f'保存 F{live_cloth.frame(scene)} 现场')
            return ('TRYON_SAVE', '保存试衣')
    elif saved_tryon.KEY in scene:
        entry = saved_tryon.info(scene)
        if entry['available']:
            title = f"恢复 F{entry['frame']}" if entry['frame'] is not None else '检查试衣记录'
            return ('TRYON_RESTORE', title)
    return None


def _restore(scene):
    saved_tryon.restore(scene)
    simulation_controls.ensure_playback(scene)
    run = live_cloth._session(scene)
    if run.blocked is None:
        simulation_controls._notices.pop(scene.session_uid, None)
    else:
        simulation_controls._remember(scene, run.blocked)
    simulation_controls._redraw(scene)


class GPW_OT_save_fitting(bpy.types.Operator):
    bl_idname = 'gpw.save_fitting'
    bl_label = '保存试衣'
    bl_description = '保存最后一次成功算出的布面和速度；试衣受阻时一并保留失败原因与问题位置'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return workspace.role(context) == '3D' and saved_tryon.supports(context.scene)

    def invoke(self, context, event):
        reason = busy_reason(context.scene)
        if reason:
            self.report({'WARNING'}, reason)
            return {'CANCELLED'}
        if workspace._has_pending(context):
            return bpy.ops.gpw.resolve_draft('INVOKE_DEFAULT', intent='SAVE')
        return workspace._save(False)


class GPW_OT_restore_fitting(bpy.types.Operator):
    bl_idname = 'gpw.restore_fitting'
    bl_label = '恢复已保存的试衣帧'
    bl_description = '找回文件里的穿着状态、已放的针和运动速度，停在保存时的帧'

    def execute(self, context):
        try:
            if live_cloth.state(context.scene) != 'IDLE':
                raise ValueError('请先还原摆位，再恢复已保存的试衣。')
            if workspace._has_pending(context):
                raise ValueError('请先完成或放弃当前编辑，再恢复试衣。')
            simulation_controls._editable(context)
            _restore(context.scene)
        except (ValueError, RuntimeError) as error:
            _message(context.scene, str(error))
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


def _source_scenes():
    return tuple(scene for scene in bpy.data.scenes if not live_cloth.is_private_scene(scene)
                 and not (scene.library and not scene.override_library))


@persistent
def _before_save(_filepath):
    # The existing save handlers remove transient preview IDs. Capture every
    # running source before those handlers. Background callers record explicitly.
    _after_save.clear()
    _warnings.clear()
    if bpy.app.background:
        return
    for scene in _source_scenes():
        uid = scene.session_uid
        if live_cloth.state(scene) == 'IDLE':
            if scene.get(_OPEN_PAUSED):
                del scene[_OPEN_PAUSED]
            continue
        try:
            reason = busy_reason(scene)
            if reason:
                raise ValueError(reason)
            saved_tryon.record(scene)
        except (ValueError, RuntimeError, OSError) as error:
            if scene.get(_OPEN_PAUSED):
                del scene[_OPEN_PAUSED]
            _warnings[uid] = str(error)
        else:
            scene[_OPEN_PAUSED] = True
            _after_save.add(uid)


def _restore_visible(scenes):
    # One source can be open in more than one native window.
    for win in bpy.context.window_manager.windows:
        scene = win.scene
        if scene.session_uid not in scenes or not workspace._is_workspace(win.workspace):
            continue
        scenes.discard(scene.session_uid)
        if live_cloth.state(scene) != 'IDLE':
            continue
        try:
            with bpy.context.temp_override(window=win):
                _restore(scene)
        except (ValueError, RuntimeError, OSError) as error:
            _message(scene, f'试衣帧未恢复。{error}')


@persistent
def _after_native_save(_filepath):
    if _after_save:
        _restore_visible(_after_save)
    _after_save.clear()
    for scene in _source_scenes():
        reason = _warnings.pop(scene.session_uid, '')
        if reason:
            _message(scene, reason)
    _warnings.clear()


@persistent
def _opened(_filepath):
    if not bpy.app.background and not bpy.app.timers.is_registered(_open_saved):
        bpy.app.timers.register(_open_saved, first_interval=.05)


def _open_saved():
    scenes = {scene.session_uid for scene in _source_scenes() if scene.get(_OPEN_PAUSED)}
    if scenes:
        _restore_visible(scenes)
    return None


_classes = (GPW_OT_save_fitting, GPW_OT_restore_fitting)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.app.handlers.save_pre.insert(0, _before_save)
    bpy.app.handlers.save_post.append(_after_native_save)
    bpy.app.handlers.save_post_fail.append(_after_native_save)
    bpy.app.handlers.load_post.append(_opened)
    _opened(None)


def unregister():
    for hook, func in ((bpy.app.handlers.save_pre, _before_save),
                       (bpy.app.handlers.save_post, _after_native_save),
                       (bpy.app.handlers.save_post_fail, _after_native_save),
                       (bpy.app.handlers.load_post, _opened)):
        if func in hook:
            hook.remove(func)
    if bpy.app.timers.is_registered(_open_saved):
        bpy.app.timers.unregister(_open_saved)
    _after_save.clear()
    _warnings.clear()
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
