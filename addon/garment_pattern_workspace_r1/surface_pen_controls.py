"""Workspace buttons shared by the surface pen shelf, sidebar and Blender menu."""

import bpy
from bpy.app.handlers import persistent
from bpy.props import StringProperty

from . import workspace


TOOL = 'SURFACE_PEN'
PREFIX = 'SURFACE_PEN_'
TITLES = {
    'BEGIN': '新画款式线', 'SELECT': '选线／修点', 'STRAIGHT': '直段', 'SMOOTH': '平滑弧段',
    'FINISH': '完成', 'CANCEL': '放弃本笔', 'INSERT': '在线上补点', 'UNBIND': '解除绑定',
    'REBIND': '改选净边', 'EXIT': '退出布面画笔',
}


def actions(context):
    from . import surface_pen_ui as pen
    state = pen.draft(context)
    record = state.record or state.repair or pen.current_line(context.scene)
    selected = next((point for point in record['points'] if point['id'] == state.point), None) if record else None
    binding = ()
    if selected:
        binding = ('REBIND', 'UNBIND') if selected.get('bind') else ('REBIND',)
    if state.mode == 'DRAW' or pen.pending(context):
        record = state.record or state.repair
        insertion = ('INSERT',) if record and record['edges'] else ()
        if record is None:
            return ('STRAIGHT', 'SMOOTH', 'SELECT', 'EXIT')
        return ('STRAIGHT', 'SMOOTH', 'FINISH', 'CANCEL', *insertion, *binding)
    edit = ('INSERT',) if state.line else ()
    return ('BEGIN', 'SELECT', *edit, *binding, 'EXIT')


def perform(context, command):
    from . import surface_pen_ui as pen
    if command == 'ENTER':
        workspace.set_tool(context, TOOL)
        return {'FINISHED'}
    if command == 'EXIT':
        workspace.set_tool(context, 'SELECT')
        return {'FINISHED'}
    return pen.action(context, command)


class GPW_OT_surface_pen_action(bpy.types.Operator):
    bl_idname = 'gpw.surface_pen_action'
    bl_label = '布面款式线'
    bl_description = '在三维布面上绘制、闭合或确认款式分割线并自动映射回二维纸样'
    bl_options = {'INTERNAL'}

    action: StringProperty(default='ENTER', options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return workspace.role(context) is not None

    def execute(self, context):
        try:
            return perform(context, self.action)
        except (ValueError, KeyError) as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}


def sidebar(layout, context):
    from . import surface_pen_ui as pen
    state = pen.draft(context)
    box = layout.box()
    box.label(text='三维布面款式线', icon='GREASEPENCIL')
    if state.line:
        line = pen.current_line(context.scene)
        if line:
            box.label(text=line['name'], icon='CURVE_DATA')
    for name in actions(context):
        button = box.operator('gpw.surface_pen_action', text=TITLES[name],
                              depress=pen.button_active(context, name))
        button.action = name


class _SurfaceHistory:
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        from . import surface_pen_ui as pen
        return (workspace.role(context) is not None and context.region is not None and
                context.region.type == 'WINDOW' and pen.has_history(context, cls.redo))

    def execute(self, context):
        from . import surface_pen_ui as pen
        return {'FINISHED'} if pen.history(context, self.redo) else {'PASS_THROUGH'}


class GPW_OT_surface_undo(_SurfaceHistory, bpy.types.Operator):
    bl_idname = 'gpw.surface_undo'
    bl_label = '撤销布面草稿'
    bl_description = '撤销三维布面款式线的上一步落点'
    redo = False


class GPW_OT_surface_redo(_SurfaceHistory, bpy.types.Operator):
    bl_idname = 'gpw.surface_redo'
    bl_label = '重做布面草稿'
    bl_description = '重做三维布面款式线刚刚撤销的落点步骤'
    redo = True


@persistent
def _after_work_history(*_):
    from . import surface_pen_ui
    surface_pen_ui.forget_histories()


_classes = (GPW_OT_surface_pen_action, GPW_OT_surface_undo, GPW_OT_surface_redo)
_keymaps = []


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    config = bpy.context.window_manager.keyconfigs.addon
    if config:
        view = config.keymaps.new(name='3D View', space_type='VIEW_3D')
        for key, shift in [('gpw.surface_undo', False), ('gpw.surface_redo', True)]:
            item = view.keymap_items.new(key, 'Z', 'PRESS', ctrl=True, shift=shift, head=True)
            _keymaps.append((view, item))
    bpy.app.handlers.undo_post.append(_after_work_history)
    bpy.app.handlers.redo_post.append(_after_work_history)


def unregister():
    for hooks in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _after_work_history in hooks:
            hooks.remove(_after_work_history)
    while _keymaps:
        view, item = _keymaps.pop()
        view.keymap_items.remove(item)
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
