"""Per-piece dressing order while retaining selection, camera and the current cloth frame."""

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty

from . import api

_pressed = {}
_keys = []


def title(level):
    if level == 0:
        return '普通 0'
    return f'{"外" if level > 0 else "内"}层 {level:+d}'


def colors(level):
    """Distinct front and back colors for a piece with an assigned layer."""
    if level > 0:
        return (.38, .68, .27, 1.), (.45, .52, .22, 1.)
    return (.22, .58, .40, 1.), (.39, .45, .28, 1.)


def toolbar_rows(scene):
    doc = api.view(scene)
    pid = scene.gpw_ui.active_id
    level = doc.get('panel_layers', {}).get(pid, 0)
    button = ('LAYER_TOGGLE', f'叠穿层次 {level:+d}' if level else '叠穿层次  0')
    if not scene.gpw_layers_expanded:
        return (button,)
    if pid not in doc['pieces']:
        return (button, ('LAYER_HINT', '请先点选裁片'))
    return (button, ('LAYER_IN', '往里一层  −'), ('LAYER_OUT', '往外一层  +'),
            ('LAYER_ZERO', '恢复普通 0'), ('LAYER_VALUE', '输入层次…'))


def draw_properties(layout, scene, piece):
    level = api.view(scene).get('panel_layers', {}).get(piece['id'], 0)
    box = layout.column(align=True)
    row = box.row(align=True)
    row.operator('gpw.panel_layer_value', text=f'叠穿层次　{title(level)}')
    for action, icon in (('IN', 'REMOVE'), ('OUT', 'ADD')):
        row.operator('gpw.panel_layer_step', text='', icon=icon).action = action
    if level:
        box.operator('gpw.panel_layer_step', text='恢复普通接触  0').action = 'ZERO'


class GPW_OT_panel_layer_step(bpy.types.Operator):
    bl_idname = 'gpw.panel_layer_step'
    bl_label = '调整所选裁片的叠穿层次'
    bl_description = '层号大的片在接触区趋向外侧。回到 0 后继续普通接触'
    bl_options = {'INTERNAL'}

    action: EnumProperty(items=[('IN', '往里一层', ''), ('OUT', '往外一层', ''),
                                ('ZERO', '恢复普通接触', '')])

    def execute(self, context):
        scene = context.scene
        doc = api.view(scene)
        pid = scene.gpw_ui.active_id
        if pid not in doc['pieces']:
            self.report({'INFO'}, '请先在任一窗点选需要调整的裁片。')
            return {'CANCELLED'}
        level = doc.get('panel_layers', {}).get(pid, 0)
        target = {'IN': level-1, 'OUT': level+1, 'ZERO': 0}[self.action]
        try:
            api.set_panel_layers(scene, {pid:target}, actor='ui', expected_revision=doc['revision'])
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f'{doc["pieces"][pid]["name"]} · {title(target)}')
        return {'FINISHED'}


class GPW_OT_panel_layer_value(bpy.types.Operator):
    bl_idname = 'gpw.panel_layer_value'
    bl_label = '设置所选裁片的叠穿层次'
    bl_description = '输入具体层级数字指定选中裁片的内外叠穿顺序（正数向外、0 为普通接触）'
    bl_options = {'INTERNAL'}

    level: IntProperty(name='层次', min=-100, max=100, description='较大层号放在外侧；普通接触设为 0')
    piece: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    revision: IntProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        doc = api.view(context.scene)
        self.piece = context.scene.gpw_ui.active_id
        if self.piece not in doc['pieces']:
            self.report({'INFO'}, '请先在任一窗点选需要调整的裁片。')
            return {'CANCELLED'}
        self.revision = doc['revision']
        self.level = doc.get('panel_layers', {}).get(self.piece, 0)
        return context.window_manager.invoke_props_dialog(self, width=265)

    def draw(self, context):
        name = api.view(context.scene)['pieces'].get(self.piece, {}).get('name', self.piece)
        self.layout.label(text=name, icon='MOD_CLOTH')
        self.layout.prop(self, 'level')
        self.layout.label(text='负数向内，正数向外，0 为普通接触。')

    def execute(self, context):
        try:
            api.set_panel_layers(context.scene, {self.piece:self.level}, expected_revision=self.revision, actor='ui')
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


def dispatch(context, mode):
    _pressed[context.window.as_pointer()] = (context.area.as_pointer(), context.scene.session_uid,
                                            context.scene.gpw_ui.active_id, mode)


class GPW_OT_panel_layer_release(bpy.types.Operator):
    bl_idname = 'gpw.panel_layer_release'
    bl_label = '完成层次按钮操作'
    bl_description = '松开鼠标后执行所选裁片的叠穿层次切换操作'
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        from . import spatial_toolbar
        press = _pressed.pop(context.window.as_pointer(), None)
        if not press or context.region is None or context.region.type != 'WINDOW':
            return {'PASS_THROUGH'}
        area, scene_id, piece, mode = press
        scene = context.scene
        if (area, scene_id, piece) != (context.area.as_pointer(), scene.session_uid, scene.gpw_ui.active_id):
            return {'PASS_THROUGH'}
        rects = [rect for action, _, rect in spatial_toolbar.rows(context) if action == mode]
        pixel = (event.mouse_x-context.region.x, event.mouse_y-context.region.y)
        if not spatial_toolbar.in_rectangles(pixel, rects):
            return {'PASS_THROUGH'}
        if mode == 'LAYER_TOGGLE':
            scene.gpw_layers_expanded = not scene.gpw_layers_expanded
            api._redraw(scene)
        elif mode == 'LAYER_VALUE':
            bpy.ops.gpw.panel_layer_value('INVOKE_DEFAULT')
        elif mode != 'LAYER_HINT':
            bpy.ops.gpw.panel_layer_step(action=mode.removeprefix('LAYER_'))
        return {'FINISHED'}


def register():
    bpy.utils.register_class(GPW_OT_panel_layer_step)
    bpy.utils.register_class(GPW_OT_panel_layer_value)
    bpy.utils.register_class(GPW_OT_panel_layer_release)
    config = bpy.context.window_manager.keyconfigs.addon
    if config:
        keymap = config.keymaps.new(name='3D View', space_type='VIEW_3D')
        item = keymap.keymap_items.new(GPW_OT_panel_layer_release.bl_idname, 'LEFTMOUSE', 'RELEASE', head=True)
        _keys.append((keymap,item))
    bpy.types.Scene.gpw_layers_expanded = BoolProperty(default=False, options={'SKIP_SAVE'})


def unregister():
    _pressed.clear()
    while _keys:
        keymap, item = _keys.pop()
        keymap.keymap_items.remove(item)
    del bpy.types.Scene.gpw_layers_expanded
    bpy.utils.unregister_class(GPW_OT_panel_layer_release)
    bpy.utils.unregister_class(GPW_OT_panel_layer_value)
    bpy.utils.unregister_class(GPW_OT_panel_layer_step)
