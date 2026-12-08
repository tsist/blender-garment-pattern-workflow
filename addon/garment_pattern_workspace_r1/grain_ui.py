"""Author paper grainlines, inspect deformed grain, and edit shared fabric."""

from dataclasses import dataclass, field
from math import atan2, cos, degrees, hypot, radians, sin
from uuid import uuid4

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

from . import api, grain, live_cloth, pins, placement_handles, placement_view, snapping, workspace


TOOL = 'GRAIN'
ANGLE = 'GRAIN_ANGLE'
FABRIC = 'GRAIN_FABRIC'
SHOW = 'GRAIN_SHOW'
RESTART = 'GRAIN_RESTART'
_WARP = (1., .77, .32, 1.)
_WEFT = (.45, .97, 1., 1.)
_INK = (.06, .078, .096, 1.)
_ERROR = (1., .41, .26, 1.)
_VALUES = ('warp_stretch', 'weft_stretch', 'warp_bend', 'weft_bend', 'shear_ease')
_SAMPLE_FRACTIONS = ((.28, .27), (.74, .33), (.30, .72), (.72, .73), (.5, .5))
_MARK_SPACING_PX = 62
_states = {}
_popup = {}
_jobs = {}
_keys = []
_registered = []


@dataclass
class _State:
    piece: str = ''
    anchor: tuple | None = None
    hover: tuple | None = None
    message: str = ''
    binding: dict = field(default_factory=dict)
    metrics_message: str = ''


@dataclass
class _Measurement:
    scene: object
    fabric_id: str
    signature: str
    steps: object
    progress: float = 0.
    popups: set = field(default_factory=set)

    def refresh_popups(self):
        # A temporary popup may close while the timer runs. Blender's bundled
        # extensions notifier validates it through the context before either tag.
        for region in tuple(self.popups):
            try:
                with bpy.context.temp_override(region=region):
                    region.tag_redraw()
                    region.tag_refresh_ui()
            except (ReferenceError, TypeError):
                self.popups.discard(region)


def _state(scene):
    return _states.setdefault(scene.session_uid, _State())


def _redraw(context=None):
    from . import canvas

    canvas.redraw(context)


def _eligible(context, pid):
    return (pid in api.view(context.scene)['pieces'] and workspace.is_visible(context, pid, '2D')
            and not workspace.is_locked(context, pid, '2D'))


def _active(context):
    pid = context.scene.gpw_ui.active_id
    return pid if _eligible(context, pid) else ''


def _clear_stroke(state):
    state.piece, state.anchor, state.hover = '', None, None
    state.message = ''


def leave(context):
    _clear_stroke(_state(context.scene))


def _issue(scene):
    return live_cloth.material_issue(scene)


def restart_required(scene):
    issue = _issue(scene)
    return issue is not None and issue['code'] == 'MATERIAL_CHANGED'


def notice(scene, previous):
    issue = _issue(scene)
    if issue is None or issue['message'] in previous:
        return previous
    return '\n'.join(part for part in (previous, issue['message']) if part)


def _inside_center(shape):
    faces = placement_view._flat_topology(shape.boundary)
    if not faces:
        return None
    triangles = [tuple(shape.boundary[i] for i in face) for face in faces]
    a, b, c = max(triangles, key=lambda abc: abs(snapping.cross(snapping.subtract(abc[1], abc[0]),
                                                                 snapping.subtract(abc[2], abc[0]))))
    return tuple((a[d] + b[d] + c[d]) / 3 for d in range(2))


def _angle(vector):
    return degrees(atan2(vector[1], vector[0]))


def _direction(angle):
    return cos(radians(angle)), sin(radians(angle))


def _candidate(context, event, pixel):
    from . import canvas

    region, view = context.region, context.region_data
    point = canvas._paper(region, view, pixel)
    if point is None or not canvas._mark_gutter(context, region.width, region.height)(pixel):
        return None
    _, shapes, index = canvas._cached(context)
    radius = canvas._pick_radius(region, view, pixel, point)
    state = _state(context.scene)
    anchored = state.anchor is not None
    if anchored:
        pid = state.piece
        if not _eligible(context, pid):
            return None
    else:
        _, _, pieces = canvas._pick_pieces(context, point, radius)
        current = context.scene.gpw_ui.active_id
        pid = current if current in pieces else pieces[-1] if pieces else ''
        if not pid:
            return None
    shape = shapes[pid]
    layout = shape.piece['layout']
    local = snapping.subtract(point, layout)
    if event.alt:
        return (pid, local, '') if anchored or canvas.contains_or_boundary(local, shape, 1e-6) else None
    targets = index.candidates(point, radius, lambda piece, edge, t: canvas._edge_world(shapes, piece, edge, t),
                               lambda piece: piece == pid)
    targets = [target for target in targets if target.kind in {'POINT', 'MID', 'EDGE'}]
    if targets:
        target = snapping.sort_targets(targets, point)[0]
        exact = snapping.subtract(target.point, layout)
        if not anchored or snapping.distance(exact, state.anchor) > 1e-5:
            return pid, exact, {'POINT': '点', 'MID': '中点', 'EDGE': '边'}[target.kind]
    if anchored:
        delta = snapping.subtract(local, state.anchor)
        angle = round(_angle(delta) / 45.) * 45
        direction = _direction(angle)
        projected = snapping.add(state.anchor, snapping.scale(direction, max(0., snapping.dot(delta, direction))))
        if snapping.distance(projected, local) <= radius:
            return pid, projected, '水平' if angle % 180 == 0 else '竖直' if angle % 180 == 90 else '45°'
    return (pid, local, '') if anchored or canvas.contains_or_boundary(local, shape, 1e-6) else None


def click(context, event, pixel):
    state = _state(context.scene)
    target = _candidate(context, event, pixel)
    if target is None:
        state.message = '请在可见且未锁定的裁片上取起点。' if state.anchor is None else '当前裁片不能编辑。'
    else:
        pid, local, _ = target
        if state.anchor is None:
            if workspace.request_selection(context, pid):
                state.piece, state.anchor, state.hover, state.message = pid, local, None, ''
        else:
            delta = snapping.subtract(local, state.anchor)
            if hypot(*delta) <= 1e-5:
                state.message = '第二点须和起点分开。'
            else:
                try:
                    grain.set_direction(context.scene, pid, state.anchor, _angle(delta), actor='ui')
                    _clear_stroke(state)
                except (ValueError, RuntimeError) as exc:
                    state.message = str(exc)
    _redraw(context)
    return {'FINISHED'}


def observe(context, event, inside):
    from . import canvas

    state = _state(context.scene)
    target = _candidate(context, event, canvas._mouse(event, context.region)) if inside else None
    if target != state.hover:
        state.hover = target
        context.area.tag_redraw()


def cancel(context):
    state = _state(context.scene)
    if state.anchor is not None:
        _clear_stroke(state)
        _redraw(context)
    else:
        workspace.set_tool(context, 'SELECT')
    return True


def _arrow(first, second, color, *, width=2., outline=True):
    offset = second - first
    if offset.length < 3.:
        return
    unit = offset.normalized()
    size = min(7., offset.length * .38)
    across = Vector((-unit.y, unit.x)) * size * .55
    tip_base = second - unit * size
    segments = ((first, second), (second, tip_base + across), (second, tip_base - across))
    if outline:
        placement_view._screen_lines(segments, _INK, width + 2)
    placement_view._screen_lines(segments, color, width)


def _paper_pixel(region, view, shape, point):
    from . import canvas

    return canvas._pixel(region, view, snapping.add(shape.piece['layout'], point))


def draw_2d(context, region, view, doc, shapes, label):
    from . import canvas

    state = _state(context.scene)
    editing = context.scene.gpw_ui.tool == TOOL
    clear = canvas._mark_gutter(context, region.width, region.height)
    for pid, record in doc['grains'].items():
        if record['direction'] is None or pid not in shapes or not workspace.is_visible(context, pid, '2D'):
            continue
        shape = shapes[pid]
        origin = record['origin']
        shifted = not canvas.contains_or_boundary(origin, shape, .001)
        display_origin = _inside_center(shape) if shifted else origin
        if display_origin is None:
            continue
        first = _paper_pixel(region, view, shape, display_origin)
        guide = _paper_pixel(region, view, shape, snapping.add(display_origin, record['direction']))
        if first is None or guide is None or not clear(first) or (guide - first).length < 1e-5:
            continue
        second = first + (guide - first).normalized() * 42
        if not clear(second):
            continue
        _arrow(first, second, _WARP)
        text = '经'
        if editing and pid == context.scene.gpw_ui.active_id:
            text += f' · {_angle(record["direction"]):.2f}°' + (' · 原起点已在净样外' if shifted else '')
        label(text, first.x + 8, first.y - 21, size=12, color=_WARP, background=True, limit=region.width)
    if not editing:
        return
    if state.hover is not None:
        pid, point, kind = state.hover
        shape = shapes.get(pid)
        if shape is not None:
            end = _paper_pixel(region, view, shape, point)
            start = _paper_pixel(region, view, shape, state.anchor) if state.anchor is not None else None
            if end is not None and clear(end):
                placement_view._screen_ring(end, 5., _WEFT)
                if start is not None and clear(start):
                    _arrow(start, end, _WEFT)
                    angle = _angle(snapping.subtract(point, state.anchor))
                    text = f'{angle:.2f}°' + (f' · {kind}' if kind else '')
                else:
                    text = kind
                label(text, end.x + 9, end.y + 9, size=12, color=_WEFT, background=True, limit=region.width)
    if state.anchor is not None and state.piece in shapes:
        start = _paper_pixel(region, view, shapes[state.piece], state.anchor)
        if start is not None and clear(start):
            placement_view._screen_ring(start, 6., _WARP)
    help_text = ('点第二点定方向 · Esc 取消' if state.anchor is not None
                 else '点裁片起点，再点方向 · 角度从纸样 +X 逆时针')
    label(state.message or help_text, 12, 12, color=_ERROR if state.message else _WARP,
          background=True, limit=region.width)


def _weights(chart, vertices, point):
    a, b, c = (tuple(chart[i][:2]) for i in vertices)
    u, v = snapping.subtract(b, a), snapping.subtract(c, a)
    delta = snapping.subtract(point, a)
    determinant = snapping.cross(u, v)
    if abs(determinant) <= 1e-14:
        return None
    y, z = snapping.cross(delta, v) / determinant, snapping.cross(u, delta) / determinant
    return 1. - y - z, y, z


def _sample_bindings(chart, faces, direction):
    xmin, ymin = (min(point[i] for point in chart) for i in range(2))
    xmax, ymax = (max(point[i] for point in chart) for i in range(2))
    width, height = xmax - xmin, ymax - ymin
    if min(width, height) <= 1e-7:
        return ()
    candidates = [(xmin + u * width, ymin + v * height) for u, v in _SAMPLE_FRACTIONS]
    for face in faces[:12]:
        candidates.append(tuple(sum(chart[i][axis] for i in face) / 3 for axis in range(2)))
    step = min(width, height) * .15
    warp = snapping.scale(direction, step)
    weft = (-warp[1], warp[0])
    output = []
    for point in candidates:
        if any(snapping.distance(point, other) < step for other, *_ in output):
            continue
        bound = pins.bind_triangle(point, chart, faces)
        if bound is None:
            continue
        vertices, center = bound
        warp_weights = _weights(chart, vertices, snapping.add(point, warp))
        weft_weights = _weights(chart, vertices, snapping.add(point, weft))
        if warp_weights is None or weft_weights is None:
            continue
        output.append((point, vertices, center, warp_weights, weft_weights))
        if len(output) >= 4:
            break
    return tuple(output)


def _bound_world(points, vertices, weights):
    return Vector(tuple(sum(points[i][axis] * weight for i, weight in zip(vertices, weights)) for axis in range(3)))


def _glyph_direction(region, view, point, tip, text, color, clear, label, captions, reserved=()):
    direction = location_3d_to_region_2d(region, view, tip)
    if direction is None or (direction - point).length < .18:
        return False
    unit = (direction - point).normalized()
    across = Vector((-unit.y, unit.x))
    segment = point + unit * 18
    if not clear(segment, 3):
        return False
    if captions is None:
        _arrow(point, segment, color, width=1.75)
        return True
    near = segment + unit * 9
    for offset in (0., 13., -13., 22., -22.):
        caption = near + across * offset
        if (not clear(caption, 12)
                or any(bottom < caption.y + 12. and caption.y - 9. < top for _, bottom, _, top in reserved)
                or any(abs(caption.x - other.x) < 23. and abs(caption.y - other.y) < 20. for other in captions)):
            continue
        _arrow(point, segment, color, width=1.75)
        label(text, caption.x - 5., caption.y - 5., size=11, color=color, background=True,
              limit=placement_view.overlay_width(bpy.context, region, caption.y))
        captions.append(caption)
        return True
    if reserved:
        _arrow(point, segment, color, width=1.75)
        return True
    return False


def draw_3d(context, region, view, label, *, doc=None, shapes=None, hints=None):
    scene = context.scene
    if not scene.gpw_grain_ui.show_3d and scene.gpw_ui.tool != TOOL:
        return
    doc = doc if doc is not None else api.view(scene)
    running = live_cloth.state(scene) != 'IDLE'
    focus = set()
    if running:
        from . import cloth_grab_ink
        hits, reserved = cloth_grab_ink.visible_label_focus(context, doc)
        focus = {pid for pid, _ in hits}
    else:
        reserved = ()
    surfaces = live_cloth.surfaces(scene) if running else {}
    preview = placement_view.preview_tuple(hints or {})
    cache = _state(scene).binding
    clear = placement_handles.visible_area(region, context.area)
    drawn, captions = [], []
    for pid, record in doc['grains'].items():
        if record['direction'] is None or not workspace.is_visible(context, pid, '3D'):
            continue
        if running:
            points, faces = surfaces.get(pid, ((), ()))
            chart = live_cloth.material_chart(scene, pid)
        else:
            shape = shapes.get(pid)
            if shape is None:
                continue
            pose, flat = placement_view._evaluated_piece(doc, pid, shape, preview)
            surface = placement_view._surface(scene, pid, shape, pose, flat)
            points, faces, chart = surface.world, surface.triangles, surface.paper
        if not len(points) or not len(faces) or chart is None or len(chart) != len(points):
            continue
        direction = tuple(record['direction'])
        binding = cache.get(pid)
        if binding is None or binding[0] is not chart or binding[1] is not faces or binding[2] != direction:
            binding = cache[pid] = chart, faces, direction, _sample_bindings(chart, faces, direction)
        legend_shown = False
        for _, indices, center, warp, weft in binding[3]:
            world = _bound_world(points, indices, center)
            point = location_3d_to_region_2d(region, view, world)
            if (point is None or not clear(point, 8)
                    or any((point - other).length_squared < _MARK_SPACING_PX**2 for other in drawn)):
                continue
            legend = captions if (not running or scene.gpw_ui.tool == 'GRAIN'
                                  or (pid in focus and not legend_shown)) else None
            prior_captions = len(captions)
            drawn_warp = _glyph_direction(region, view, point, _bound_world(points, indices, warp),
                                          '经', _WARP, clear, label, legend, reserved)
            drawn_weft = _glyph_direction(region, view, point, _bound_world(points, indices, weft),
                                          '纬', _WEFT, clear, label, legend, reserved)
            if drawn_warp or drawn_weft:
                drawn.append(point)
                if len(captions) > prior_captions:
                    legend_shown = True
    for pid in cache.keys() - doc['grains'].keys():
        del cache[pid]


def _selected_fabric(scene, document):
    pid = scene.gpw_ui.active_id
    record = document['grains'].get(pid, {})
    selected = scene.gpw_grain_ui.fabric_id or record.get('fabric')
    fabrics = document['fabrics']
    return fabrics.get(selected) or next(iter(fabrics.values()), None)


def _display_measurement(layout, fabric):
    measurement = fabric.get('measurement')
    if not measurement:
        return
    stale = measurement['signature'] != grain.fabric_signature(fabric)
    result = measurement['result']
    layout.label(text='实测已过期' if stale else '当前参数的实测', icon='ERROR' if stale else 'CHECKMARK')
    for axis, text in (('warp', '经'), ('weft', '纬')):
        extend, drop = result.get(f'{axis}_extension_mm'), result.get(f'{axis}_drop_mm')
        if extend is not None and drop is not None:
            layout.label(text=f'{text} · 拉伸 {extend:.2f} mm  · 垂落 {drop:.2f} mm')
    frame = result.get('shear_frame')
    if frame is None:
        layout.label(text='重新测量可查看面内剪切力')
    else:
        layout.label(text=f'剪切 5° · 边框拉力 {frame["horizontal_force_n"]:.3f} N')


def draw_panel(layout, context):
    layout.operator_context = 'INVOKE_DEFAULT'
    scene = context.scene
    document = api.view(scene)
    pid = _active(context)
    assigned = None
    if pid:
        record = document['grains'][pid]
        assigned = document['fabrics'].get(record['fabric'])
        layout.label(text=f"当前裁片：{document['pieces'][pid]['name']}", icon='MESH_DATA')
        row = layout.row(align=True)
        row.operator('gpw.grain_angle', text='数值角度', icon='DRIVER_ROTATIONAL_DIFFERENCE')
        if record['direction'] is None:
            row.operator('gpw.grain_command', text='取纸样竖直方向', icon='EMPTY_SINGLE_ARROW').action = 'VERTICAL'
        if record['fabric'] is not None and record['direction'] is None:
            layout.label(text='已应用面料，模拟前请设置经向。', icon='ERROR')
        elif record['fabric'] is not None and assigned is None:
            layout.label(text='本片面料已失效，请重新分配。', icon='ERROR')
        elif assigned is not None and assigned.get('ppf_coefficients') is not None:
            layout.label(text=f'物理面料 · {assigned["name"]}', icon='MATERIAL')
        elif assigned is not None:
            layout.label(text=f'当前面料 · {assigned["name"]}', icon='MATERIAL')
        else:
            layout.label(text='当前面料 · 默认标准布料', icon='INFO')
    else:
        layout.label(text='请先选中一张可编辑裁片。', icon='INFO')
    panel = layout.box()
    fabric = _selected_fabric(scene, document)
    preset_row = panel.row(align=True)
    preset_row.menu('GPW_MT_fabric_presets', text='一键套用常用面料预设', icon='PRESET')
    row = panel.row(align=True)
    row.menu('GPW_MT_grain_fabrics', text=fabric['name'] if fabric else '选择面料', icon='MATERIAL')
    row.operator('gpw.grain_fabric_form', text='新建', icon='ADD').action = 'CREATE'
    if fabric is None:
        return
    natural = '二维纸样' if fabric.get('rest_shape') == 'PAPER' else '三维初始摆位'
    density = fabric.get('areal_density_g_m2')
    details = f'自然形：{natural}'
    if density is not None:
        details += f' · {density:g} g/m²'
    panel.label(text=details)
    if assigned is not fabric and fabric.get('ppf_coefficients') is not None:
        panel.label(text='含高精度物理布料参数', icon='CHECKMARK')
    row = panel.row(align=True)
    row.operator('gpw.grain_fabric_form', text='编辑', icon='PREFERENCES').action = 'EDIT'
    row.operator('gpw.grain_fabric_form', text='复制', icon='DUPLICATE').action = 'COPY'
    row = panel.row(align=True)
    apply = row.row(align=True)
    apply.enabled = bool(pid)
    apply.operator('gpw.grain_command', text='应用至本片').action = 'ASSIGN'
    apply_all = row.row(align=True)
    apply_all.enabled = bool(document['pieces'])
    apply_all.operator('gpw.grain_command', text='应用至全衣').action = 'ASSIGN_ALL'
    stop = panel.row(align=True)
    stop.enabled = bool(pid and document['grains'][pid]['fabric'])
    stop.operator('gpw.grain_command', text='关闭本片面料').action = 'DETACH'
    job = _jobs.get(scene.session_uid)
    if job is None:
        panel.operator('gpw.grain_command', text='测这块面料', icon='DRIVER_DISTANCE').action = 'MEASURE'
    else:
        panel.progress(factor=job.progress, type='BAR', text='面料夹具测量中')
    _display_measurement(panel, fabric)
    message = _state(scene).metrics_message
    if message:
        panel.label(text=message, icon='INFO')


def _measure_tick():
    for uid, job in tuple(_jobs.items()):
        try:
            step = next(job.steps)
            previous = job.progress
            job.progress = step['progress']
            result = step.get('result')
            if result is None:
                if int(job.progress * 20) != int(previous * 20):
                    job.refresh_popups()
                continue
            fabric = api.view(job.scene)['fabrics'].get(job.fabric_id)
            state = _state(job.scene)
            if fabric is not None and grain.fabric_signature(fabric) == job.signature:
                grain.store_measurement(job.scene, job.fabric_id, job.signature, result, actor='ui')
                state.metrics_message = ''
            else:
                state.metrics_message = '测量时参数已更改，请重新测量。'
        except (ValueError, RuntimeError, ArithmeticError, KeyError, ReferenceError, StopIteration) as exc:
            if isinstance(exc, ReferenceError):
                _jobs.pop(uid, None)
                continue
            _state(job.scene).metrics_message = str(exc) or '面料测量未返回结果。'
        _jobs.pop(uid, None)
        job.refresh_popups()
    _redraw()
    return .01 if _jobs else None


def _measure(scene, fabric):
    from . import fabric_test

    uid = scene.session_uid
    if uid in _jobs:
        return
    _state(scene).metrics_message = ''
    _jobs[uid] = _Measurement(scene, fabric['id'], grain.fabric_signature(fabric),
                              fabric_test.measure_steps(fabric, spacing_mm=15.))
    if not bpy.app.timers.is_registered(_measure_tick):
        bpy.app.timers.register(_measure_tick, first_interval=.01)


def arm_popup(context, action):
    _popup[context.window.as_pointer()] = context.area.as_pointer(), action


class GPW_Grain_UI(bpy.types.PropertyGroup):
    fabric_id: StringProperty(options={'SKIP_SAVE'})
    show_3d: BoolProperty(
        name='显示三维经纬标记',
        description='在三维布面上叠加经纬纱向箭头标记（关闭可保持成衣画面清爽）',
        default=False,
        update=lambda _self, context: _redraw(context),
    )


class GPW_PT_grain_fabric(bpy.types.Panel):
    bl_idname = 'GPW_PT_grain_fabric'
    bl_label = '布纹与面料'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = '服装打板'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return workspace.role(context) in {'2D', '3D'} and context.scene.gpw_ui.tool == TOOL

    def draw(self, context):
        draw_panel(self.layout, context)


class GPW_OT_grain_settings(bpy.types.Operator):
    bl_idname = 'gpw.grain_settings'
    bl_label = '布纹与面料'
    bl_description = '弹出布纹方向与物理面料参数设置卡片'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return workspace.role(context) in {'2D', '3D'}

    def invoke(self, context, _event):
        return context.window_manager.invoke_popup(self, width=330)

    def execute(self, _context):
        return {'FINISHED'}

    def draw(self, context):
        job = _jobs.get(context.scene.session_uid)
        if job is not None and context.region_popup is not None:
            job.popups.add(context.region_popup)
        draw_panel(self.layout, context)


class GPW_MT_grain_fabrics(bpy.types.Menu):
    bl_idname = 'GPW_MT_grain_fabrics'
    bl_label = '选用面料'

    def draw(self, context):
        for ident, fabric in api.view(context.scene)['fabrics'].items():
            button = self.layout.operator('gpw.grain_command', text=fabric['name'], icon='MATERIAL')
            button.action, button.fabric_id = 'PICK', ident


class GPW_MT_fabric_presets(bpy.types.Menu):
    bl_idname = 'GPW_MT_fabric_presets'
    bl_label = '常用物理面料预设'

    def draw(self, context):
        from . import fabric_presets
        for item in fabric_presets.PRESETS:
            op = self.layout.operator('gpw.apply_fabric_preset', text=f"{item['name']}（{item['category']}）", icon='PRESET')
            op.preset_id = item['id']
            op.scope = 'ACTIVE' if _active(context) else 'ALL'


class GPW_OT_apply_fabric_preset(bpy.types.Operator):
    bl_idname = 'gpw.apply_fabric_preset'
    bl_label = '套用物理面料预设'
    bl_description = '一键载入已标定的常用物理面料参数（克重、经纬弹力、弯曲与剪切）并应用到当前裁片或整衣'
    bl_options = {'INTERNAL'}

    preset_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    scope: EnumProperty(
        name='应用范围',
        items=(('ACTIVE', '当前裁片', '仅应用到当前选中的裁片'),
               ('ALL', '整件服装', '一键应用到全部裁片并自动补齐竖直经向')),
        default='ACTIVE',
        options={'SKIP_SAVE'},
    )

    @classmethod
    def poll(cls, context):
        return workspace.role(context) in {'2D', '3D'}

    def execute(self, context):
        from . import fabric_presets
        try:
            res = fabric_presets.apply_preset(
                context.scene,
                self.preset_id,
                scope=self.scope,
                piece_id=_active(context),
                actor='ui',
            )
        except (ValueError, RuntimeError, KeyError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        _redraw(context)
        self.report({'INFO'}, f"已套用「{res['preset']}」到 {res['assigned_count']} 张裁片")
        return {'FINISHED'}


class GPW_OT_grain_popup_release(bpy.types.Operator):
    bl_idname = 'gpw.grain_popup_release'
    bl_label = '打开布纹设置'
    bl_description = '松开鼠标后弹出布纹角度或面料设置面板'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return workspace.role(context) in {'2D', '3D'} and context.region is not None and context.region.type == 'WINDOW'

    def invoke(self, context, event):
        armed = _popup.pop(context.window.as_pointer(), None)
        if armed is None or armed[0] != context.area.as_pointer():
            return {'PASS_THROUGH'}
        x, y = event.mouse_x - context.region.x, event.mouse_y - context.region.y
        for action, _, (left, bottom, width, height) in workspace._toolbar_rows(context):
            if action == armed[1] and left <= x < left + width and bottom <= y < bottom + height:
                if action == FABRIC:
                    bpy.ops.gpw.grain_settings('INVOKE_DEFAULT')
                else:
                    bpy.ops.gpw.grain_angle('INVOKE_DEFAULT')
                return {'FINISHED'}
        return {'PASS_THROUGH'}


class GPW_OT_grain_angle(bpy.types.Operator):
    bl_idname = 'gpw.grain_angle'
    bl_label = '布纹数值角度'
    bl_description = '直接输入精确角度（度）设定当前裁片的经向布纹方向'
    bl_options = {'INTERNAL'}

    angle_deg: FloatProperty(name='纸样 +X 逆时针 (°)', precision=3)
    piece_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return workspace.role(context) in {'2D', '3D'} and bool(_active(context))

    def invoke(self, context, _event):
        self.piece_id = _active(context)
        record = api.view(context.scene)['grains'][self.piece_id]
        self.angle_deg = _angle(record['direction']) if record['direction'] is not None else 90.
        return context.window_manager.invoke_props_dialog(self, title=self.bl_label, confirm_text='应用')

    def execute(self, context):
        pid = self.piece_id or _active(context)
        try:
            _set_angle(context, pid, self.angle_deg)
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


def _set_angle(context, pid, angle):
    from . import canvas

    if not _eligible(context, pid):
        raise ValueError('请选择一张可编辑裁片。')
    scene = context.scene
    document, shapes, _ = canvas._cached(context)
    record = document['grains'][pid]
    state = _state(scene)
    origin = state.anchor if state.piece == pid else record['origin']
    if origin is None:
        origin = _inside_center(shapes[pid])
    if origin is None:
        raise ValueError('此裁片没有可用净样内部。')
    grain.set_direction(scene, pid, origin, angle, actor='ui')
    _clear_stroke(state)
    _redraw(context)


class GPW_OT_grain_fabric_form(bpy.types.Operator):
    bl_idname = 'gpw.grain_fabric_form'
    bl_label = '共享面料参数'
    bl_description = '设置共用面料的自然形、面密度和经纬柔量'
    bl_options = {'INTERNAL'}

    action: EnumProperty(items=(('CREATE', '新建', ''), ('EDIT', '编辑', ''), ('COPY', '复制', '')))
    fabric_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    fabric_name: StringProperty(name='名称')
    warp_stretch: FloatProperty(name='经向拉伸', default=1., min=.1, max=10., precision=3)
    weft_stretch: FloatProperty(name='纬向拉伸', default=1., min=.1, max=10., precision=3)
    warp_bend: FloatProperty(name='经向弯曲柔量', description='数值越大越容易弯曲', default=1., min=.1, soft_max=10., precision=3)
    weft_bend: FloatProperty(name='纬向弯曲柔量', description='数值越大越容易弯曲', default=1., min=.1, soft_max=10., precision=3)
    shear_ease: FloatProperty(name='面内剪切柔量', description='经纬线改变夹角的难易。1 为基准，越大越容易斜变形',
                              default=1., min=.1, max=10., precision=3)
    areal_density_g_m2: FloatProperty(name='面密度 (g/m²)', default=1000., min=.001, soft_max=1500., precision=2)
    rest_shape: EnumProperty(
        name='布料自然形', description='选择布料自由回弹时采用的自然形状',
        items=(('PAPER', '二维纸样', '以二维净样的尺寸和平面为准，三维预弯只用于起摆'),
               ('PLACEMENT', '三维初始摆位', '以开算时的三维摆位为自然形状，沿用旧工程的材料行为')),
        default='PAPER', options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return workspace.role(context) in {'2D', '3D'}

    def invoke(self, context, _event):
        doc = api.view(context.scene)
        fabric = _selected_fabric(context.scene, doc)
        if self.action != 'CREATE' and fabric is None:
            return {'CANCELLED'}
        self.fabric_id = fabric['id'] if self.action != 'CREATE' else ''
        self.fabric_name = (f'面料 {len(doc["fabrics"]) + 1}' if self.action == 'CREATE'
                            else fabric['name'] + (' 副本' if self.action == 'COPY' else ''))
        for name in _VALUES:
            setattr(self, name, fabric.get(name, 1.) if self.action == 'EDIT' else 1.)
        self.areal_density_g_m2 = fabric.get('areal_density_g_m2', 1000.) if self.action == 'EDIT' else 1000.
        self.rest_shape = fabric.get('rest_shape', 'PLACEMENT') if self.action == 'EDIT' else 'PAPER'
        return context.window_manager.invoke_props_dialog(self, title=self.bl_label, confirm_text='应用')

    def draw(self, context):
        self.layout.prop(self, 'fabric_name')
        if self.action != 'COPY':
            self.layout.label(text='布料松弛时的参考形状')
            self.layout.prop(self, 'rest_shape', expand=True)
            if self.action == 'EDIT':
                doc = api.view(context.scene)
                original = doc['fabrics'].get(self.fabric_id, {})
                count = sum(row['fabric'] == self.fabric_id for row in doc['grains'].values())
                if count:
                    changed = self.rest_shape != original.get('rest_shape', 'PLACEMENT')
                    message = '试穿需从摆位重算' if changed else '编辑会应用到这些裁片'
                    self.layout.label(text=f'{count} 张裁片共用，{message}。', icon='INFO')
            self.layout.prop(self, 'areal_density_g_m2')
            self.layout.label(text='以上面密度与五项柔量直接驱动 NeDO GPU 试衣。', icon='INFO')
            self.layout.label(text='数值越大表示越柔软或越容易拉伸。')
            for prop in _VALUES:
                self.layout.prop(self, prop)

    def execute(self, context):
        ident = self.fabric_id if self.action == 'EDIT' else uuid4().hex
        scene = context.scene
        try:
            if self.action == 'COPY':
                grain.copy_fabric(scene, self.fabric_id, ident, self.fabric_name, actor='ui')
            else:
                existing = api.view(scene)['fabrics'].get(ident, {})
                density = self.areal_density_g_m2
                if self.action == 'EDIT' and (not self.properties.is_property_set('areal_density_g_m2') or
                        ('areal_density_g_m2' not in existing and density == 1000.)):
                    density = None
                settings = {key: getattr(self, key) for key in _VALUES
                            if self.action == 'CREATE' or self.properties.is_property_set(key)}
                if self.action == 'CREATE' or (self.properties.is_property_set('rest_shape') and
                        self.rest_shape != existing.get('rest_shape', 'PLACEMENT')):
                    settings['rest_shape'] = self.rest_shape
                grain.put_fabric(scene, ident, self.fabric_name, actor='ui', areal_density_g_m2=density,
                                 **settings)
        except (ValueError, RuntimeError, KeyError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        scene.gpw_grain_ui.fabric_id = ident
        _redraw(context)
        return {'FINISHED'}


class GPW_OT_grain_command(bpy.types.Operator):
    bl_idname = 'gpw.grain_command'
    bl_label = '布纹与面料操作'
    bl_description = '切换经纬标记显示、分配物理面料或实测当前面料垂坠参数'
    bl_options = {'INTERNAL'}

    action: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    fabric_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return workspace.role(context) in {'2D', '3D'}

    def execute(self, context):
        scene = context.scene
        role = workspace.role(context)
        if role == '3D' and self.action == 'SHOW':
            scene.gpw_grain_ui.show_3d = not scene.gpw_grain_ui.show_3d
            return {'FINISHED'}
        if role == '3D' and self.action == 'RESTART':
            region = next((region for region in context.area.regions if region.type == 'WINDOW'), None)
            if region is None:
                return {'CANCELLED'}
            with context.temp_override(region=region):
                return bpy.ops.gpw.sim_restart_material()
        if role not in {'2D', '3D'}:
            return {'CANCELLED'}
        doc = api.view(scene)
        pid, fabric = _active(context), _selected_fabric(scene, doc)
        try:
            if self.action == 'VERTICAL':
                _set_angle(context, pid, 90.)
            elif self.action == 'MEASURE' and fabric is not None:
                _measure(scene, fabric)
                if context.region_popup is not None:
                    _jobs[scene.session_uid].popups.add(context.region_popup)
            elif self.action == 'PICK' and self.fabric_id in doc['fabrics']:
                scene.gpw_grain_ui.fabric_id = self.fabric_id
                _state(scene).metrics_message = ''
            elif self.action == 'DETACH' and pid:
                grain.assign(scene, pid, None, actor='ui')
            elif self.action == 'ASSIGN' and pid and fabric is not None:
                grain.assign(scene, pid, fabric['id'], actor='ui')
            elif self.action == 'ASSIGN_ALL' and fabric is not None:
                actions = []
                for pkey, piece in doc['pieces'].items():
                    grec = doc['grains'].get(pkey, {})
                    if grec.get('direction') is None:
                        pts = piece['points']
                        cx = sum(p['x'] for p in pts) / max(len(pts), 1)
                        cy = sum(p['y'] for p in pts) / max(len(pts), 1)
                        actions.append({'op': 'direction', 'piece': pkey, 'origin': [cx, cy], 'angle_deg': 90.0})
                    actions.append({'op': 'assign', 'piece': pkey, 'fabric': fabric['id']})
                if actions:
                    api.commit(scene, {'grain_actions': actions}, actor='ui')
            else:
                return {'CANCELLED'}
        except (ValueError, RuntimeError, KeyError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        _redraw(context)
        return {'FINISHED'}


@persistent
def _clear(*_):
    _states.clear()
    _popup.clear()
    _jobs.clear()
    if bpy.app.timers.is_registered(_measure_tick):
        bpy.app.timers.unregister(_measure_tick)


_HOOKS = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)


def register():
    classes = (GPW_Grain_UI, GPW_MT_grain_fabrics, GPW_MT_fabric_presets, GPW_OT_apply_fabric_preset,
               GPW_OT_grain_angle, GPW_OT_grain_fabric_form,
               GPW_OT_grain_command, GPW_OT_grain_settings, GPW_OT_grain_popup_release, GPW_PT_grain_fabric)
    try:
        for cls in classes:
            bpy.utils.register_class(cls)
            _registered.append(cls)
        bpy.types.Scene.gpw_grain_ui = PointerProperty(type=GPW_Grain_UI)
        config = bpy.context.window_manager.keyconfigs.addon
        if config is not None:
            keymap = config.keymaps.new(name='3D View', space_type='VIEW_3D')
            key = keymap.keymap_items.new(GPW_OT_grain_popup_release.bl_idname, 'LEFTMOUSE', 'RELEASE', head=True)
            _keys.append((keymap, key))
        for hook in _HOOKS:
            hook.append(_clear)
    except Exception:
        unregister()
        raise


def unregister():
    _clear()
    for hook in _HOOKS:
        if _clear in hook:
            hook.remove(_clear)
    while _keys:
        keymap, key = _keys.pop()
        keymap.keymap_items.remove(key)
    if hasattr(bpy.types.Scene, 'gpw_grain_ui'):
        del bpy.types.Scene.gpw_grain_ui
    while _registered:
        bpy.utils.unregister_class(_registered.pop())
