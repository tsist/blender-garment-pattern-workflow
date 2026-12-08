"""Right-pane framing, orientation and world-space distance inspection."""

from dataclasses import dataclass
from math import cos, hypot, sin, tau

import bpy
import gpu
from bpy.app.handlers import persistent
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from . import placement, placement_ui, placement_view, workspace


_DIRECTIONS = {
    'FRONT': ((0, -1, 0), (0, 0, 1)), 'BACK': ((0, 1, 0), (0, 0, 1)),
    'LEFT': ((-1, 0, 0), (0, 0, 1)), 'RIGHT': ((1, 0, 0), (0, 0, 1)),
    'TOP': ((0, 0, 1), (0, 1, 0)), 'BOTTOM': ((0, 0, -1), (0, -1, 0)),
    'ISO': ((1, -1, .78), (0, 0, 1)),
}
_ACTIONS = (
    ('FIT_ALL', '框显全部', '适配右窗框显全部可见裁片'),
    ('FIT_SELECTED', '框显所选', '适配右窗框显当前选择'),
    ('FRONT', '正视', ''), ('BACK', '后视', ''), ('LEFT', '左视', ''), ('RIGHT', '右视', ''),
    ('TOP', '顶视', ''), ('BOTTOM', '底视', ''), ('ISO', '初始斜视', ''),
    ('TOGGLE_PROJECTION', '正交／透视', ''), ('ORTHO', '正交', ''), ('PERSPECTIVE', '透视', ''),
    ('MEASURE', '测量直距', '在可见裁片或已显示参考物上拾取两次'),
    ('CLEAR_MEASURE', '清除测量', '清除右窗里的测量位置和读数并退出测距，也可按 Delete'),
)
_COLOR = (.40, .90, .99, .98)
_MUTED = (.48, .79, .85, .62)
_WARN = (1., .68, .40, .98)
_measurements = {}
_shader = None


@dataclass(frozen=True)
class Point:
    world: tuple
    source: str
    source_kind: str
    source_id: str


@dataclass
class Measure:
    active: bool = False
    start: Point | None = None
    hover: Point | None = None
    finished: tuple | None = None
    error: str = ''


def _target(context):
    area = context.area
    if not context.window or workspace.role(context) != '3D':
        return None
    region = next((entry for entry in area.regions if entry.type == 'WINDOW'), None)
    return None if region is None else (area, region, area.spaces.active.region_3d)


def _key(context):
    return context.window.as_pointer(), context.screen.as_pointer(), context.area.as_pointer()


def _state(context):
    return _measurements.get(_key(context)) if _target(context) else None


def active(context):
    """Whether this right-pane view is waiting for measurement points."""
    state = _state(context)
    return state is not None and state.active


def _components(points):
    delta = tuple(1000. * (b - a) for a, b in zip(points[0].world, points[1].world))
    return hypot(*delta), delta


def measure_state(context):
    """Return detached world-millimetre observations for controls and tests."""
    state = _state(context)
    if state is None:
        return {'active': False, 'phase': 'IDLE', 'points': (), 'distance_mm': None, 'delta_mm': None}
    def point_data(point):
        return {'world_mm': tuple(1000. * v for v in point.world), 'source': point.source,
                'source_kind': point.source_kind, 'source_id': point.source_id}
    distance, delta = _components(state.finished) if state.finished is not None else (None, None)
    phase = ('PICK_END' if state.start else 'PICK_START') if state.active else ('COMPLETE' if state.finished else 'IDLE')
    return {'active': state.active, 'phase': phase, 'points': tuple(point_data(point) for point in state.finished or ()),
            'start': point_data(state.start) if state.start else None, 'hover': point_data(state.hover) if state.hover else None,
            'distance_mm': distance, 'delta_mm': delta, 'error': state.error}


def cancel_measure(context):
    """Exit unfinished picking and keep the previous completed observation."""
    state = _state(context)
    if state is None or not state.active:
        return False
    state.active = False
    state.start = state.hover = None
    state.error = ''
    context.area.tag_redraw()
    return True


def _clear_measure(context):
    state = _measurements.pop(_key(context), None)
    context.area.tag_redraw()
    return state is not None and (state.active or state.finished is not None)


def clear_measure_key(context):
    """Consume Delete only for a live or completed right-pane measurement."""
    if _target(context) is None or context.region is None or context.region.type != 'WINDOW':
        return False
    state = _state(context)
    if state is None or not (state.active or state.finished is not None):
        return False
    return _clear_measure(context)


def _usable(area, region, pad=True):
    x0, y0, x1, y1 = 6., 36., region.width - 6., region.height - 22.
    space = area.spaces.active
    for other in area.regions:
        if ((other.type == 'UI' and space.show_region_ui) or (other.type == 'TOOLS' and space.show_region_toolbar)) and other.width > 1:
            a = other.x - region.x
            if a + other.width / 2 < region.width / 2:
                x0 = max(x0, a + other.width + 8)
            else:
                x1 = min(x1, a - 8)
    if pad:
        from . import spatial_toolbar
        shelf_end = spatial_toolbar._BUTTON_X + spatial_toolbar._BUTTON_WIDTH + 6
        if x1 - max(x0, shelf_end) >= 100 and region.height >= spatial_toolbar._MIN_HEIGHT:
            x0 = max(x0, shelf_end)
        horizontal = min(36., max(12., (x1 - x0) * .075))
        vertical = min(42., max(14., (y1 - y0) * .075))
        x0, y0, x1, y1 = x0 + horizontal, y0 + vertical, x1 - horizontal, y1 - vertical
    return x0, y0, x1, y1


def _visible_surfaces(context, chosen=None):
    from . import canvas

    document, shapes, _ = canvas._cached(context)
    preview = placement_view.preview_tuple(placement_view.view_hints(context))
    drag = canvas._drags.get(context.scene.as_pointer())
    for pid, shape in shapes.items():
        if (chosen is not None and pid not in chosen) or not workspace.is_visible(context, pid, '3D'):
            continue
        evaluation, flat = placement_view._evaluated_piece(document, pid, shape, preview)
        if drag and drag.moved and drag.piece['id'] == pid and preview is None:
            if drag.mode == 'LAYOUT' and not evaluation.get('placed'):
                dx, dy = drag.delta
                x, y = shape.piece['layout']
                evaluation = placement.evaluate(dict(shape.piece, layout=[x + dx, y + dy]))
            elif drag.shape is not None:
                shape = drag.shape
                evaluation = placement.evaluate_preview(evaluation, shape.piece, prior_piece=drag.piece)
        surface = placement_view._surface(context.scene, pid, shape, evaluation, flat)
        if surface.bounds is not None:
            yield pid, shape.piece['name'], surface


def _selected(context):
    from . import api, spatial_select

    chosen = tuple(spatial_select.ids(context))
    current = context.scene.gpw_ui.active_id
    if not chosen and current in api.view(context.scene)['pieces'] and workspace.is_visible(context, current, '3D'):
        return (current,)
    return chosen


def _projected_rectangle(region, usable):
    x0, y0, x1, y1 = usable
    return (2. * x0 / region.width - 1, 2. * x1 / region.width - 1,
            2. * y0 / region.height - 1, 2. * y1 / region.height - 1)


def _fit_orthographic(coords, limits, view):
    matrix = view.window_matrix
    correct_matrix = abs(matrix[3][3]) > .5
    if correct_matrix:
        px, py = abs(matrix[0][0]) * view.view_distance, abs(matrix[1][1]) * view.view_distance
        dx, dy = matrix[0][3], matrix[1][3]
    else:
        # A projection toggle can run one UI frame ahead of Blender's cached matrix.
        px, py = abs(matrix[0][0]) / 2., abs(matrix[1][1]) / 2.
        dx = dy = 0.
    px, py = max(px, 1e-4), max(py, 1e-4)
    left, right, bottom, top = limits
    lo_x, hi_x = min(c.x for c in coords), max(c.x for c in coords)
    lo_y, hi_y = min(c.y for c in coords), max(c.y for c in coords)
    distance = max(px * (hi_x - lo_x) / (right - left), py * (hi_y - lo_y) / (top - bottom), .012)
    center = ((lo_x + hi_x) / 2 - ((left + right) / 2 - dx) * distance / px,
              (lo_y + hi_y) / 2 - ((top + bottom) / 2 - dy) * distance / py, 0.)
    return distance, center


def _fit_perspective(coords, limits, view, area):
    matrix = view.window_matrix
    if abs(matrix[3][3]) < .5:
        px, py, dx, dy = abs(matrix[0][0]), abs(matrix[1][1]), matrix[0][2], matrix[1][2]
    else:
        px, py = abs(matrix[0][0]) * view.view_distance * 2., abs(matrix[1][1]) * view.view_distance * 2.
        dx = dy = 0.
    left, right, bottom, top = limits
    x_slope = ((left + dx) / max(px, 1e-4), (right + dx) / max(px, 1e-4))
    y_slope = ((bottom + dy) / max(py, 1e-4), (top + dy) / max(py, 1e-4))

    def targets(axis, slopes):
        lower, upper = slopes
        low = max(c[axis] + upper * c.z for c in coords)
        high = min(c[axis] + lower * c.z for c in coords)
        return lower, upper, low, high, (low - high) / (upper - lower)

    x, y = targets(0, x_slope), targets(1, y_slope)
    near = max(.012, area.spaces.active.clip_start * 1.5)
    distance = max(x[-1], y[-1], max(c.z for c in coords) + near)
    centers = tuple((low - upper * distance + high - lower * distance) / 2 for lower, upper, low, high, _ in (x, y))
    return distance, (*centers, 0.)


def _fit(context, area, region, view, selected):
    from . import live_cloth

    bounds = _usable(area, region)
    if bounds[2] - bounds[0] < 65 or bounds[3] - bounds[1] < 75:
        raise ValueError('右窗可绘区域过窄，请收起属性栏后再框显。')
    chosen = _selected(context) if selected else None
    if live_cloth.state(context.scene) == 'IDLE':
        data = [point for _, _, surface in _visible_surfaces(context, chosen) for point in surface.world]
    else:
        data = [Vector(point) for pid, (points, _) in live_cloth.surfaces(context.scene).items()
                if (chosen is None or pid in chosen) and workspace.is_visible(context, pid, '3D')
                for point in points]
    if not data:
        raise ValueError('当前没有可框显的所选裁片。' if selected else '当前没有可框显的可见裁片。')
    origin = Vector(tuple((min(point[i] for point in data) + max(point[i] for point in data)) * .5 for i in range(3)))
    rotation = view.view_rotation.copy()
    inverse = rotation.inverted()
    coords = [inverse @ (point - origin) for point in data]
    limits = _projected_rectangle(region, bounds)
    if view.view_perspective == 'PERSP':
        distance, center = _fit_perspective(coords, limits, view, area)
    else:
        distance, center = _fit_orthographic(coords, limits, view)
    view.view_location = origin + rotation @ Vector(center)
    view.view_distance = distance


def _orient(view, direction):
    normal, help_up = (Vector(item) for item in _DIRECTIONS[direction])
    normal.normalize()
    right = help_up.cross(normal).normalized()
    up = normal.cross(right)
    view.view_rotation = Matrix((right, up, normal)).transposed().to_quaternion()


def _pick(context, region, view, pixel):
    data = list(_visible_surfaces(context))
    origin, ray = placement_view._ray(region, view, pixel, (surface.bounds for _, _, surface in data))
    hits = []
    for pid, name, surface in data:
        hit = surface.cast(pid, origin, ray)
        if hit is not None:
            hits.append(Point(hit.world, name, 'PIECE', pid))
    hints = placement_view.view_hints(context)
    if hints.get('show_reference'):
        name = hints.get('reference')
        hit = placement_view.pick_reference(context, region, view, pixel, name)
        if hit is not None:
            hits.append(Point(hit.world, name, 'REFERENCE', name))
    # In orthographic mode the paper and reference ray builders can use different
    # near origins. Compare against one world-space direction instead.
    return min(hits, key=lambda point: ray.dot(Vector(point.world)), default=None)


def _event_coordinates(context, event):
    from . import canvas

    target = _target(context)
    if target is None or not canvas._inside_canvas(event, target[0], target[1]):
        return None
    _, region, view = target
    return (region, view, (event.mouse_x - region.x, event.mouse_y - region.y))


def observe_measure(context, event):
    """Update hover only while actively inspecting a surface in the right pane."""
    state = _state(context)
    if state is None or not state.active or placement_ui.pending(context):
        return
    values = _event_coordinates(context, event)
    picked = _pick(context, *values) if values else None
    if picked != state.hover:
        state.hover = picked
        context.area.tag_redraw()


def measure_click(context, event):
    """Consume an unmodified right-pane click only when the measurement tool owns it."""
    state = _state(context)
    if (state is None or not state.active or placement_ui.pending(context) or event.type != 'LEFTMOUSE' or
            event.value != 'PRESS' or event.ctrl or event.alt or event.shift or event.oskey):
        return False
    values = _event_coordinates(context, event)
    if values is None:
        return False
    hit = _pick(context, *values)
    if hit is None:
        state.error = '没有点到可见裁片或已显示的参考表面。'
    elif state.start is None:
        state.start = hit
        state.error = ''
    else:
        state.finished = (state.start, hit)
        cancel_measure(context)
    context.area.tag_redraw()
    return True


def _line_strip(points, color):
    global _shader
    if not points:
        return
    if _shader is None:
        _shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    batch = batch_for_shader(_shader, 'LINE_STRIP', {'pos': [(x, y, 0.) for x, y in points]})
    _shader.bind()
    _shader.uniform_float('color', color)
    batch.draw(_shader)


def _circle(point, radius, color):
    _line_strip([(point[0] + radius * cos(tau * i / 20), point[1] + radius * sin(tau * i / 20))
                 for i in range(21)], color)


def _clip_line(a, b, rect):
    if a is None or b is None:
        return ()
    start, end = 0., 1.
    delta = b - a
    for axis, lo, hi in ((0, rect[0], rect[2]), (1, rect[1], rect[3])):
        if abs(delta[axis]) < 1e-12:
            if not lo <= a[axis] <= hi:
                return ()
        else:
            low, high = sorted(((lo - a[axis]) / delta[axis], (hi - a[axis]) / delta[axis]))
            start, end = max(start, low), min(end, high)
            if end < start:
                return ()
    return a + start * delta, a + end * delta


def _draw_points(region, view, points, rect, color):
    pixels = [view3d_utils.location_3d_to_region_2d(region, view, point.world) for point in points]
    if len(pixels) == 2:
        _line_strip(_clip_line(*pixels, rect), color)
    for index, pixel in enumerate(pixels):
        if pixel is not None and rect[0] + 8 < pixel.x < rect[2] - 8 and rect[1] + 8 < pixel.y < rect[3] - 8:
            _circle(pixel, 6. if index == 0 else 8., color)


def _readout(points):
    distance, (dx, dy, dz) = _components(points)
    return f'世界直距 {distance:.2f} mm', f'ΔX {dx:+.2f}   ΔY {dy:+.2f}   ΔZ {dz:+.2f} mm'


def draw_measure(context, region, rv3d, label):
    """Draw the point markers, visible segment and readable world snapshot in POST_PIXEL."""
    state = _state(context)
    if state is None or (not state.active and state.finished is None):
        return
    rect = _usable(context.area, region, pad=False)
    x = max(rect[0] + 6, 12)
    width = max(x + 35, rect[2])
    blend = gpu.state.blend_get()
    gpu.state.blend_set('ALPHA')
    gpu.state.line_width_set(1.75)
    try:
        if state.finished is not None:
            _draw_points(region, rv3d, state.finished, rect, _MUTED if state.active else _COLOR)
            start, end = state.finished
            distance, components = _readout(state.finished)
            label(distance, x, 106, color=_COLOR, background=True, min_x=x, limit=width)
            label(components, x, 128, color=_COLOR, background=True, min_x=x, limit=width)
            label(f'世界快照  ① {start.source}  →  ② {end.source}', x, 150, color=_MUTED,
                  background=True, min_x=x, limit=width)
        if state.active:
            live = tuple(point for point in (state.start, state.hover) if point is not None)
            _draw_points(region, rv3d, live, rect, _COLOR)
            message = '拾取第 2 点' if state.start else '拾取第 1 点'
            baseline = 172 if state.finished else 106
            hint = baseline + 22
            if state.start is not None and state.hover is not None:
                distance, components = _readout(live)
                message += ' · ' + distance
                label(components, x, baseline + 22, color=_COLOR, background=True, min_x=x, limit=width)
                hint += 22
            label(state.error or message, x, baseline,
                  color=_WARN if state.error else _COLOR, background=True, min_x=x, limit=width)
            label('Delete 清除测量 · Esc 取消本次', x, hint, size=12, color=_MUTED,
                  background=True, min_x=x, limit=width)
        else:
            label('Delete 清除测量 · 三维工具 ＞ 测量 ＞ 清除测量', x, 172, size=12, color=_MUTED,
                  background=True, min_x=x, limit=width)
    finally:
        gpu.state.line_width_set(1.)
        gpu.state.blend_set(blend)


class GPW_OT_spatial_inspect(bpy.types.Operator):
    bl_idname = 'gpw.spatial_inspect'
    bl_label = '三维裁片查看'
    bl_description = '在三维视口中切换标准视角、框显所选裁片或进行两点直线测距'
    bl_options = {'INTERNAL'}

    action: bpy.props.EnumProperty(items=_ACTIONS, options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return _target(context) is not None

    def execute(self, context):
        area, region, view = _target(context)
        action = self.action
        try:
            if action == 'MEASURE':
                if placement_ui.pending(context):
                    raise ValueError('请先处理当前三维试摆，再开始测距。')
                if not cancel_measure(context):
                    state = _measurements.setdefault(_key(context), Measure())
                    state.active = True
            elif action == 'CLEAR_MEASURE':
                _clear_measure(context)
                return {'FINISHED'}
            elif action in {'FIT_ALL', 'FIT_SELECTED'}:
                with context.temp_override(region=region):
                    _fit(context, area, region, view, action == 'FIT_SELECTED')
            elif action in _DIRECTIONS:
                _orient(view, action)
            else:
                view.view_perspective = ('ORTHO' if view.view_perspective == 'PERSP' else 'PERSP') if action == 'TOGGLE_PROJECTION' else (
                    'ORTHO' if action == 'ORTHO' else 'PERSP')
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        area.tag_redraw()
        return {'FINISHED'}


@persistent
def clear_runtime(*_):
    global _shader
    _measurements.clear()
    _shader = None


def register():
    bpy.utils.register_class(GPW_OT_spatial_inspect)
    if clear_runtime not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(clear_runtime)


def unregister():
    if clear_runtime in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(clear_runtime)
    clear_runtime()
    bpy.utils.unregister_class(GPW_OT_spatial_inspect)
