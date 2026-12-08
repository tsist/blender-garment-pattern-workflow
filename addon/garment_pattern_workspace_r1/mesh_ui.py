"""Viewport controls and a shared two-pane overlay for generated piece meshes."""

from array import array
from math import isfinite

import bpy
import gpu
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix

from . import api, placement, placement_view, piece_mesh, spatial_select, workspace


_COARSE = 15.
_FINE = 5.
_COLOR = (.70, .92, .93, .52)
_SECONDARY = (.59, .79, .84, .36)
_HIDDEN = (.47, .70, .74, .14)
_STATUSES = {
    'missing': ('尚未生成', 'MESH_DATA'),
    'ready': ('已就绪', 'CHECKMARK'),
    'stale': ('待更新', 'FILE_REFRESH'),
    'error': ('需处理', 'ERROR'),
    'frozen': ('已保留上次网格', 'LOCKED'),
}
_edges = {}
_errors = {}
_shader = None
_registered = []


def _redraw(context=None):
    from . import canvas

    canvas.redraw(context)


def _targets(context):
    role = workspace.role(context)
    scene = context.scene
    if role is None or scene is None:
        return ()
    selected = spatial_select.ids(context)
    if role == '2D' and not selected:
        active = scene.gpw_ui.active_id
        selected = (active,) if active else ()
    pieces = api.view(scene)['pieces']
    return tuple(pid for pid in selected if pid in pieces and workspace.is_visible(context, pid, role)
                 and not workspace.is_locked(context, pid, role))


def _active_target(context):
    selected = _targets(context)
    return selected[-1] if selected else ''


def _scene_key(scene, pid):
    return scene.as_pointer(), pid


def _ready_for_write(context):
    from . import canvas, placement_ui

    return not canvas.has_draft(context) and not placement_ui.pending(context)


def _get_current(settings):
    context = bpy.context
    if context.scene != settings.id_data:
        return _COARSE
    pid = _active_target(context)
    if not pid:
        return _COARSE
    info = piece_mesh.status(context.scene, pid)
    return float(info.get('requested_spacing_mm') or info['spacing_mm'] or _COARSE)


def _set_current(settings, spacing):
    context = bpy.context
    if context.scene != settings.id_data or not _ready_for_write(context):
        return
    pid = _active_target(context)
    if not pid or not isfinite(spacing) or spacing <= 0:
        return
    scene = context.scene
    key = _scene_key(scene, pid)
    try:
        piece_mesh.request_spacing(scene, [pid], spacing, actor='ui')
    except ValueError as error:
        _errors[key] = str(error)
    else:
        _errors.pop(key, None)
    _redraw(context)


def _line_update(_settings, context):
    _redraw(context)


class GPW_MeshSettings(bpy.types.PropertyGroup):
    show_strain: BoolProperty(name='伸长图', description='按纸样面积显示当前布面的最大主伸长',
                              default=False, options={'SKIP_SAVE'}, update=_line_update)
    wire_2d: BoolProperty(name='二维三角线', default=True, update=_line_update)
    wire_3d: BoolProperty(name='三维三角线', default=True, update=_line_update)
    spacing_mm: FloatProperty(name='本片间距 (mm)', description='停止修改后自动生成或更新本片',
                              default=_COARSE, min=.01, soft_min=1., soft_max=50., precision=2,
                              get=_get_current, set=_set_current)


def _selected_draw_action(layout, label, preset, target='SELECTED', icon='NONE'):
    button = layout.operator('gpw.mesh_generate', text=label, icon=icon)
    button.preset, button.target = preset, target
    return button


def _draw_panel(layout, context):
    from . import ui_chrome

    settings = context.scene.gpw_mesh_ui
    disp = layout.row(align=True)
    disp.prop(settings, 'wire_2d', text='二维网格', toggle=True, icon='MESH_GRID')
    disp.prop(settings, 'wire_3d', text='三维网格', toggle=True, icon='MESH_DATA')
    disp.prop(settings, 'show_strain', text='伸长图', toggle=True, icon='COLOR')

    selected = _targets(context)
    if not selected:
        ui_chrome.draw_wrapped_labels(layout, '请先点选一张或多张裁片，查看并调节网格间距。', max_units=34.0, icon='INFO')
    else:
        pid = selected[-1]
        piece = api.view(context.scene)['pieces'][pid]
        info = piece_mesh.status(context.scene, pid)
        title, icon = _STATUSES.get(info['state'], _STATUSES['error'])
        key = _scene_key(context.scene, pid)
        pending = info.get('requested_spacing_mm')
        request_error = _errors.get(key)

        card = layout.box()
        badge = '待更新' if (pending is not None and info['state'] == 'stale') else ('异常' if request_error else title)
        ui_chrome.draw_card_header(card, piece['name'], icon='MESH_DATA', badge=badge)
        if info['managed'] and info['faces']:
            card.label(text=f"当前密度：{info['spacing_mm']:g} mm · {info['vertices']} 顶点 · {info['faces']} 三角面", icon=icon)
        message = request_error or info.get('message')
        if message and (request_error or info['state'] != 'ready'):
            ui_chrome.draw_wrapped_labels(card, str(message), max_units=33.0, icon='ERROR' if request_error else 'INFO', alert=bool(request_error))

        enabled = _ready_for_write(context)
        if not enabled:
            ui_chrome.draw_wrapped_labels(card, '请先完成或取消当前的草稿或摆位预览。', max_units=33.0, icon='INFO')
        operations = card.column(align=True)
        operations.enabled = enabled
        if len(selected) > 1:
            operations.label(text=f'已同时选中 {len(selected)} 张裁片', icon='OBJECT_DATA')
        sp = operations.row(align=True)
        sp.use_property_split = True
        sp.use_property_decorate = False
        sp.prop(settings, 'spacing_mm', text='本片间距 (mm)')
        if len(selected) > 1:
            single = operations.row(align=True)
            _selected_draw_action(single, '仅本片 15 mm', 'COARSE', 'ACTIVE')
            _selected_draw_action(single, '仅本片 5 mm', 'FINE', 'ACTIVE')
        row = operations.row(align=True)
        _selected_draw_action(row, '设为 15 mm 粗网', 'COARSE')
        _selected_draw_action(row, '设为 5 mm 极细网', 'FINE')
        gen_row = operations.row()
        gen_row.scale_y = 1.15
        _selected_draw_action(gen_row, '立即生成／更新裁片网格', 'KEEP', icon='FILE_REFRESH')

    # Whole-garment shape-preserving tier switch (always accessible whenever garment has pieces)
    if api.view(context.scene).get('pieces'):
        tier_box = layout.box()
        ui_chrome.draw_card_header(tier_box, '整衣保形粗细切换', icon='MOD_REMESH')
        ui_chrome.draw_wrapped_labels(
            tier_box,
            '粗摆交互优先 15 mm（速度快）；定型出褶切换 10 mm，自动保留当前三维垂坠形态。',
            max_units=34.0,
        )
        tier_row = tier_box.row(align=True)
        tier_row.scale_y = 1.25
        b15 = tier_row.operator('gpw.switch_mesh_tier', text='15 mm 粗摆交互', icon='MESH_GRID')
        b15.spacing_mm = 15.0
        b10 = tier_row.operator('gpw.switch_mesh_tier', text='10 mm 保形细网', icon='MOD_SUBSURF')
        b10.spacing_mm = 10.0


class GPW_OT_mesh_tools(bpy.types.Operator):
    bl_idname = 'gpw.mesh_tools'
    bl_label = '裁片网格'
    bl_description = '弹出裁片三角网格密度、伸长图显示及 15 mm／10 mm 整衣保形切换面板'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return workspace.role(context) in {'2D', '3D'}

    def invoke(self, context, _event):
        return context.window_manager.invoke_popup(self, width=368)

    def execute(self, _context):
        return {'FINISHED'}

    def draw(self, context):
        _draw_panel(self.layout, context)


class GPW_OT_mesh_generate(bpy.types.Operator):
    bl_idname = 'gpw.mesh_generate'
    bl_label = '生成或更新裁片网格'
    bl_description = '按当前间距设置重新剖分所选裁片的二维与三维布料三角网格'
    bl_options = {'INTERNAL'}

    preset: EnumProperty(items=(('KEEP', '沿用各片间距', ''), ('COARSE', '粗 15 mm', ''),
                                ('FINE', '细 5 mm', '')), default='KEEP', options={'SKIP_SAVE'})
    target: EnumProperty(items=(('SELECTED', '所选裁片', ''), ('ACTIVE', '活动裁片', '')),
                         default='SELECTED', options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return workspace.role(context) in {'2D', '3D'}

    def execute(self, context):
        ids = _targets(context)
        if self.target == 'ACTIVE':
            ids = ids[-1:]
        if not ids or not _ready_for_write(context):
            self.report({'WARNING'}, '请选中裁片，并先处理未完成的编辑。')
            return {'CANCELLED'}
        scene = context.scene
        requested = {'COARSE': _COARSE, 'FINE': _FINE}.get(self.preset)
        for pid in ids:
            _errors.pop(_scene_key(scene, pid), None)
        try:
            total = len(piece_mesh.sync(scene, ids, requested, actor='ui'))
        except ValueError as error:
            for pid in ids:
                _errors[_scene_key(scene, pid)] = str(error)
            _redraw(context)
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        _redraw(context)
        self.report({'INFO'}, f'已检查 {total} 张裁片网格')
        return {'FINISHED'}


class GPW_OT_switch_mesh_tier(bpy.types.Operator):
    bl_idname = 'gpw.switch_mesh_tier'
    bl_label = '整衣保形切换网格密度'
    bl_description = '先固化当前实时模拟或摆位后的三维布形，再将整件服装按 15 mm 或 8–10 mm 重划分网格并无损保留垂坠形态'
    bl_options = {'INTERNAL'}

    spacing_mm: FloatProperty(name='目标网格间距 (mm)', default=10.0, min=4.0, max=30.0, options={'SKIP_SAVE'})
    preserve_shape: BoolProperty(name='保留当前三维布形', default=True, options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return workspace.role(context) in {'2D', '3D'}

    def execute(self, context):
        scene = context.scene
        try:
            count = api.switch_mesh_tier(scene, float(self.spacing_mm), preserve_shape=bool(self.preserve_shape))
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        _redraw(context)
        self.report({'INFO'}, f'已将 {count} 张裁片保形切换至 {self.spacing_mm:g} mm 网格')
        return {'FINISHED'}


class GPW_PT_piece_mesh(bpy.types.Panel):
    bl_idname = 'GPW_PT_piece_mesh'
    bl_label = '裁片网格'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = '服装打板'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        # Integrated directly into the unified 缝合 stage of GPW_PT_controls and gpw.mesh_tools popup.
        return False

    def draw(self, context):
        _draw_panel(self.layout, context)


def _line_program():
    global _shader
    if _shader is not None:
        return _shader
    info = gpu.types.GPUShaderCreateInfo()
    info.push_constant('MAT4', 'viewProjection')
    info.push_constant('VEC4', 'wireColor')
    info.push_constant('VEC4', 'chart')
    info.push_constant('FLOAT', 'radiusMm')
    info.push_constant('FLOAT', 'bendSign')
    info.push_constant('FLOAT', 'depthBias')
    info.vertex_in(0, 'VEC2', 'restMm')
    info.fragment_out(0, 'VEC4', 'fragColor')
    info.vertex_source('''
        void main()
        {
            vec2 delta = restMm - chart.xy;
            vec3 point = vec3(delta, 0.0);
            if (radiusMm > 0.0) {
                float t = dot(delta, chart.zw);
                float theta = dot(delta, vec2(-chart.w, chart.z)) / radiusMm;
                float halfSine = sin(theta * 0.5);
                point = vec3(t, radiusMm * sin(theta), bendSign * 2.0 * radiusMm * halfSine * halfSine);
            }
            gl_Position = viewProjection * vec4(point * 0.001, 1.0);
            gl_Position.z -= depthBias * gl_Position.w;
        }
    ''')
    info.fragment_source('void main() { fragColor = wireColor; }')
    _shader = gpu.shader.create_from_info(info)
    return _shader


def _wire(scene, pid):
    obj = piece_mesh.object_for(scene, pid)
    if obj is None or obj.type != 'MESH':
        return None
    mesh = obj.data
    key = _scene_key(scene, pid)
    token = mesh.as_pointer(), mesh.get(piece_mesh.MESH_TOKEN)
    cached = _edges.get(key)
    if cached is not None and cached[0] == token:
        return cached[1]
    attr = mesh.attributes.get(piece_mesh.REST_ATTRIBUTE)
    if attr is None or attr.domain != 'POINT' or attr.data_type != 'FLOAT_VECTOR' or not mesh.edges:
        return None
    rest = array('f', [0.0]) * (3 * len(mesh.vertices))
    indices = array('i', [0]) * (2 * len(mesh.edges))
    attr.data.foreach_get('vector', rest)
    mesh.edges.foreach_get('vertices', indices)
    batch = batch_for_shader(_line_program(), 'LINES',
                             {'restMm': list(zip(rest[::3], rest[1::3]))},
                             indices=list(zip(indices[::2], indices[1::2])))
    _edges[key] = token, batch
    return batch


def _model_matrix(origin, first, second, third):
    return Matrix(tuple((first[i], second[i], third[i], origin[i] * .001) for i in range(3))
                  + ((0., 0., 0., 1.),))


def _wire_pose(layout=None, evaluation=None, flat=False):
    """Return static chart-to-local shader parameters for the current view pose."""
    if evaluation is None:
        x, y = layout
        model = _model_matrix((x, 0., y), (1., 0., 0.), (0., 0., 1.), (0., -1., 0.))
        return model, (0., 0., 1., 0.), 0., 1.
    if not flat and evaluation['bend_frame'] is not None:
        origin, tangent, across, front = evaluation['bend_frame']
        return (_model_matrix(origin, tangent, across, front),
                (*evaluation['axis_xy'], *evaluation['axis_uv']),
                evaluation['bend']['radius'], evaluation['bend']['direction'])
    x, y, z = evaluation['rotation_columns']
    return _model_matrix(evaluation['position'], x, z, y), (*evaluation['anchor_xy'], 1., 0.), 0., 1.


def _packed_draw(shader, batch, pose, color, projection, bias):
    model, chart, radius, direction = pose
    shader.uniform_float('viewProjection', projection @ model)
    shader.uniform_float('wireColor', color)
    shader.uniform_float('chart', chart)
    shader.uniform_float('radiusMm', radius)
    shader.uniform_float('bendSign', direction)
    shader.uniform_float('depthBias', bias)
    batch.draw(shader)


def draw_world(context, role, document, drag=None):
    """Draw an indexed rest chart without reading or rebuilding geometry on pose updates."""
    scene = context.scene
    settings = scene.gpw_mesh_ui
    if role not in {'2D', '3D'} or not (settings.wire_2d if role == '2D' else settings.wire_3d):
        return
    mapped = piece_mesh.managed_ids(scene)
    if not mapped:
        return
    hint = placement_view.view_hints(context) if role == '3D' else None
    preview = placement_view.preview_tuple(hint) if hint is not None else None
    spatial = role == '3D' and placement_view.needs_placement_view(document, hint)
    active = scene.gpw_ui.active_id
    group = frozenset(spatial_select.ids(context))
    drawing, folded = [], []
    for pid in mapped:
        piece = document['pieces'].get(pid)
        if piece is None or not workspace.is_visible(context, pid, role):
            continue
        moving = drag is not None and drag.piece['id'] == pid and drag.moved
        if moving and drag.mode != 'LAYOUT':
            # A committed topology can no longer be shown on a changing seam.
            continue
        layout = piece['layout']
        if moving:
            layout = tuple(a + b for a, b in zip(layout, drag.delta))
        if role == '2D':
            pose = _wire_pose(layout)
        else:
            evaluation = document.get('placements', {}).get(pid)
            evaluating = preview and preview[0] == pid
            if evaluating and preview[1] is not None:
                evaluation = preview[1]
            elif preview and len(preview) > 3 and pid in preview[3]:
                evaluation = preview[3][pid]
            if evaluation is None:
                evaluation = placement.evaluate(piece)
            if moving and not evaluation.get('placed'):
                evaluation = placement.evaluate(dict(piece, layout=layout))
            flat = bool(evaluating and preview[2])
            material_piece = evaluation.get('piece') or piece
            from . import joint_arrangement_ui
            committed = (not flat and evaluation is document.get('placements', {}).get(pid)
                         and joint_arrangement_ui.committed_view_token(scene, pid) is not None)
            if not flat and (committed or evaluation.get('wrap') or any(r['arrange'] for r in material_piece.get('pleats',{}).values())):
                from . import canvas
                _,shapes,_ = canvas._cached(context)
                surface = placement_view._surface(scene,pid,shapes[pid],evaluation,False)
                folded.append((surface.wire_batch(),_COLOR if pid == active or pid in group else _SECONDARY))
                continue
            pose = _wire_pose(evaluation=evaluation, flat=flat)
        batch = _wire(scene, pid)
        if batch is not None:
            drawing.append((batch, pose, _COLOR if pid == active or pid in group else _SECONDARY))
    if not drawing and not folded:
        return
    shader = _line_program()
    projection = gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix()
    blend, depth, mask = gpu.state.blend_get(), gpu.state.depth_test_get(), gpu.state.depth_mask_get()
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_mask_set(False)
    gpu.state.depth_test_set('NONE')
    try:
        shader.bind()
        if spatial:
            for batch, pose, _ in drawing:
                _packed_draw(shader, batch, pose, _HIDDEN, projection, 0.)
            gpu.state.depth_test_set('LESS_EQUAL')
        for batch, pose, color in drawing:
            _packed_draw(shader, batch, pose, color, projection, .000012 if spatial else 0.)
        for batch,color in folded:
            placement_view._stroke(batch,color,1.)
    finally:
        gpu.state.depth_mask_set(mask)
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)


@persistent
def _drop_runtime(*_):
    _edges.clear()
    _errors.clear()


_HOOKS = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)


def register():
    try:
        for cls in (GPW_MeshSettings, GPW_OT_mesh_tools, GPW_OT_mesh_generate, GPW_OT_switch_mesh_tier, GPW_PT_piece_mesh):
            bpy.utils.register_class(cls)
            _registered.append(cls)
        bpy.types.Scene.gpw_mesh_ui = PointerProperty(type=GPW_MeshSettings)
        for handlers in _HOOKS:
            handlers.append(_drop_runtime)
    except Exception:
        unregister()
        raise


def unregister():
    global _shader
    for handlers in _HOOKS:
        if _drop_runtime in handlers:
            handlers.remove(_drop_runtime)
    _drop_runtime()
    _shader = None
    if hasattr(bpy.types.Scene, 'gpw_mesh_ui'):
        del bpy.types.Scene.gpw_mesh_ui
    while _registered:
        bpy.utils.unregister_class(_registered.pop())
