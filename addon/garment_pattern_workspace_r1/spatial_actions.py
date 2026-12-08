"""Right-viewport commands shared by the shelf, native menus and keyboard."""

import bpy

from . import placement_ui, spatial_inspect, spatial_select, spatial_surface, workspace


VIEW_ACTIONS = {'FIT_ALL', 'FIT_SELECTED', 'FRONT', 'BACK', 'LEFT', 'RIGHT', 'TOP', 'BOTTOM',
                'ISO', 'TOGGLE_PROJECTION', 'ORTHO', 'PERSPECTIVE', 'MEASURE', 'CLEAR_MEASURE'}
PLACEMENT_ACTIONS = {'SELECT_MOVE', 'SELECT_ROTATE', 'SELECT_BEND', 'PICK_BASE', 'PICK_PIECE_AXIS',
                     'PICK_REFERENCE_AXIS', 'CLEAR_BEND', 'RESTORE', 'SPREAD', 'FLIP', 'APPLY', 'CANCEL'}


def _switch(context, tool):
    if context.scene.gpw_ui.tool != tool:
        workspace.set_tool(context, tool)
    return context.scene.gpw_ui.tool == tool


def run(context, action):
    from . import live_cloth, pin_ui
    uses_placement = action in PLACEMENT_ACTIONS or action in {'PLACE_ON_REFERENCE', 'BOX', 'FLAT', 'MEASURE'}
    if uses_placement and live_cloth.state(context.scene) != 'IDLE':
        raise ValueError('请先还原模拟前摆位，再使用这项工具。')
    if action == 'PLACE_ON_REFERENCE':
        spatial_inspect.cancel_measure(context)
        return spatial_surface.start(context) if _switch(context, 'PLACE') else {'CANCELLED'}
    if action in {'APPLY', 'CANCEL'} and spatial_surface.active(context):
        resolved = spatial_surface.confirm(context) if action == 'APPLY' else spatial_surface.cancel(context)
        return {'FINISHED'} if resolved else {'CANCELLED'}
    if action in VIEW_ACTIONS:
        if action == 'MEASURE' and pin_ui.active(context) and not _switch(context, 'SELECT_PICK'):
            return {'CANCELLED'}
        return bpy.ops.gpw.spatial_inspect(action=action)
    if action == 'DETAILS':
        workspace.toggle_shelf(context, '3D')
        return {'FINISHED'}
    if action in {'SELECT_PICK', 'BOX', 'ALL', 'CLEAR'}:
        spatial_inspect.cancel_measure(context)
        if not _switch(context, 'SELECT_PICK'):
            return {'CANCELLED'}
        if action == 'SELECT_PICK':
            return {'FINISHED'}
        return bpy.ops.gpw.spatial_select('INVOKE_DEFAULT' if action == 'BOX' else 'EXEC_DEFAULT', action=action)
    if action in {'HIDE', 'SOLO', 'RESTORE_VISIBLE', 'LOCK', 'UNLOCK'}:
        if placement_ui.pending(context) and action in {'HIDE', 'SOLO', 'LOCK'}:
            raise ValueError('请先确认或取消试摆，再更改所选裁片的可见性或锁定。')
        pieces = spatial_select.ids(context)
        if not pieces and action not in {'RESTORE_VISIBLE', 'UNLOCK'}:
            raise ValueError('请先在三维视口选择裁片。')
        workspace.change_group_visibility(context, pieces, 'RESTORE' if action == 'RESTORE_VISIBLE' else action, '3D')
        workspace._redraw(context)
        return {'FINISHED'}
    if action == 'TOGGLE_REFERENCE':
        settings = context.scene.gpw_place
        if settings.reference is None:
            context.space_data.show_region_ui = True
            raise ValueError('请在右侧「参考物」一栏选择一个网格。')
        settings.show_reference = not settings.show_reference
        return {'FINISHED'}
    if action == 'FLAT':
        if context.scene.gpw_ui.tool not in {'PLACE', 'SELECT_PICK'} and not _switch(context, 'SELECT_PICK'):
            return {'CANCELLED'}
        if len(spatial_select.ids(context)) != 1:
            raise ValueError('暂看平片需要选择一张裁片。')
        settings = context.scene.gpw_place
        settings.flat = not settings.flat
        return {'FINISHED'}
    if action in PLACEMENT_ACTIONS:
        spatial_inspect.cancel_measure(context)
        if not _switch(context, 'PLACE'):
            return {'CANCELLED'}
        return bpy.ops.gpw.placement_command(action=action)
    raise ValueError('三维视口中没有这项操作。')


class GPW_OT_spatial_action(bpy.types.Operator):
    bl_idname = 'gpw.spatial_action'
    bl_label = '三维裁片操作'
    bl_description = '执行三维视口选片、视角切换、显隐锁定、摆位还原与直距测量操作'
    action: bpy.props.StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return workspace.role(context) == '3D'

    def execute(self, context):
        region = next((r for r in context.area.regions if r.type == 'WINDOW'), None)
        if region is None:
            return {'CANCELLED'}
        try:
            with context.temp_override(region=region):
                result = run(context, self.action)
        except (ValueError, RuntimeError) as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        # A nested modal (box selection) owns its own event handler.
        return {'FINISHED'} if 'RUNNING_MODAL' in result else result
