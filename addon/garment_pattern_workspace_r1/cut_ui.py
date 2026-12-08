"""Interactive preview and decisions for cutting a piece along an open style line."""

from copy import deepcopy
from dataclasses import dataclass, field
import math
from uuid import uuid4

import bpy
from bpy.app.handlers import persistent
from bpy.props import IntProperty, PointerProperty, StringProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector
from mathutils.geometry import tessellate_polygon

from . import api, geometry, internal_line_binding, internal_surface, live_cloth, placement
from . import placement_view, seam_ui, seams, snapping, workspace


CATEGORY = '切片预览'
SEW = 'CUT_SEW'
ONLY = 'CUT_ONLY'
DONE = 'CUT_DONE'
CANCEL = 'CUT_CANCEL'
DETAILS = 'CUT_DETAILS'
CONDITIONS = 'CUT_CONDITIONS'
_INK = (.04, .07, .10, 1.)
_COLORS = {'A': (.35, .85, 1., 1.), 'B': (1., .72, .28, 1.)}
_OTHER = (.78, .66, 1., 1.)
_ALERT = (1., .37, .29, 1.)
_states = {}
_registered = []


@dataclass
class Side:
    record: dict
    paths: tuple
    triangles: tuple
    center: tuple


@dataclass
class Preview:
    scene: object
    request: dict
    revision: int
    acquired_lock: bool = False
    result: dict = field(default_factory=dict)
    sides: dict = field(default_factory=dict)
    error: str = ''
    focus: dict | None = None
    decisions: dict = field(default_factory=dict)
    reset_anchors: set = field(default_factory=set)
    pick: tuple | None = None
    hover: object = None
    shelf: tuple | None = None
    shelf_activated: bool = False
    views: dict = field(default_factory=dict)
    material_chart: object = None
    material_bindings: dict = field(default_factory=dict)


def current(scene):
    return _states.get(scene.session_uid)


def pending(context):
    return context.scene is not None and current(context.scene) is not None


def _notice(context):
    from . import canvas

    canvas.redraw(context)


def _source_line(context):
    from . import internal_ui, surface_pen_ui

    if context.scene.gpw_ui.tool == 'SURFACE_PEN':
        return surface_pen_ui.current_line(context.scene)
    return internal_ui.selected_line(context.scene)


def available(context, line=None):
    role = workspace.role(context)
    if role not in {'2D', '3D'} or pending(context):
        return False
    line = line if line is not None else _source_line(context)
    if role == '3D' or context.scene.gpw_ui.tool == 'SURFACE_PEN':
        from . import surface_pen_ui
        if not line or surface_pen_ui.pending(context) or _surface_cut_issue(context.scene, line):
            return False
    return bool(line and not line['closed'] and live_cloth.state(context.scene) != 'RUNNING'
                and workspace.is_visible(context, line['piece'], '2D')
                and not workspace.is_locked(context, line['piece'], '2D')
                and (role == '2D' or (workspace.is_visible(context, line['piece'], role)
                                      and not workspace.is_locked(context, line['piece'], role))))


_surface_cut_cache = {}


def _surface_cut_issue(scene, line):
    """Reuse the exact cut checks to explain why a selected surface line cannot split the piece."""
    if line['closed']:
        return '这是一条闭环。请选择两端接到净边的开放款式线。'
    if not line.get('valid'):
        return line.get('message') or '请先修好这条款式线。'
    from . import cut_geometry
    piece = api.view(scene)['pieces'][line['piece']]
    uid = scene.session_uid
    cached = _surface_cut_cache.get(uid)
    if cached is not None and cached[0] is piece and cached[1] is line:
        return cached[2]
    issues = []
    ends = [cut_geometry._end(piece, line, end, {}, issues)[0] for end in ('start', 'end')]
    if issues:
        message = ' '.join(issue['message'] for issue in issues).replace('请预览贴边', '请将端点吸到净边')
    elif math.dist(ends[0]['xy'], ends[1]['xy']) <= cut_geometry._HIT * 5:
        message = '起点和终点重合，请分别接到两个不同的净边位置。'
    else:
        problem = cut_geometry._validate_cut(piece, line, ends)
        message = problem['message'] if problem else ''
    _surface_cut_cache[uid] = (piece, line, message)
    return message


def right_rows(context):
    from . import surface_pen_ui
    if context.scene.gpw_ui.tool not in {'SURFACE_PEN', 'INTERNAL_LINE', 'SELECT', 'SELECT_PICK'}:
        return ()
    if pending(context) or live_cloth.state(context.scene) == 'RUNNING' or surface_pen_ui.pending(context):
        return ()
    line = _source_line(context)
    if (not line or line['piece'] != context.scene.gpw_ui.active_id
            or any(not workspace.is_visible(context, line['piece'], role) or workspace.is_locked(context, line['piece'], role)
                   for role in ('2D', '3D'))):
        return ()
    if _surface_cut_issue(context.scene, line):
        return ((CONDITIONS, '查看切片条件'),)
    return ((SEW, '切开并配缝'), (ONLY, '仅切开'))


def _rows(side):
    piece = side['piece']
    paths = tuple(tuple(geometry.sample_edge(piece, i)) for i in range(len(piece['edges'])))
    boundary = [point for row in paths for point in row[:-1]]
    triangles = tuple(tuple(boundary[index] for index in triangle)
                      for triangle in tessellate_polygon([[Vector(point) for point in boundary]]))
    if triangles:
        biggest = max(triangles, key=lambda tri: abs(geometry._cross(geometry._sub(tri[1], tri[0]),
                                                                     geometry._sub(tri[2], tri[0]))))
        center = tuple(sum(values) / 3. for values in zip(*biggest))
    else:
        center = boundary[0]
    return Side(side, paths, triangles, center)


def _preview_with_current_anchors(state):
    request = deepcopy(state.request)
    anchors = request.get('anchor')
    try:
        return api.preview_cut(state.scene, request, actor='ui')
    except placement.PlacementError as error:
        if not anchors or error.code != 'REFERENCE_LOST':
            raise
        defaults = api.preview_cut(state.scene, dict(request, anchor={}), actor='ui')
        vanished = {
            name for name, point_id in anchors.items()
            if name in defaults['children']
            and not any(point['id'] == point_id for point in defaults['children'][name]['piece']['points'])
        }
        if not vanished:
            raise
        remaining = {name: point_id for name, point_id in anchors.items() if name not in vanished}
        result = (api.preview_cut(state.scene, dict(request, anchor=remaining), actor='ui')
                  if remaining else defaults)
        if remaining:
            state.request['anchor'] = remaining
        else:
            state.request.pop('anchor', None)
        state.reset_anchors.update(vanished)
        return result


def _anchor_notice(state):
    if not state.reset_anchors:
        return ''
    sides = '、'.join(sorted(state.reset_anchors))
    return f'{sides} 片原选基点失效，已使用默认基点。可重新选择。'


def _refresh(state, context=None):
    if api.view(state.scene)['revision'] != state.revision:
        state.error = '纸样已发生变化，请取消本次预览并重新选线。'
        state.sides.clear()
        state.result = {}
    else:
        try:
            state.result = _preview_with_current_anchors(state)
            state.sides = {name: _rows(side) for name, side in state.result.get('children', {}).items()}
            state.error = ''
        except ValueError as exc:
            state.result, state.sides, state.error = {}, {}, str(exc)
        state.material_chart = None
        state.material_bindings.clear()
    if context is not None:
        _notice(context)


def _install(scene, request, revision):
    locked = api.is_edit_locked(scene)
    state = Preview(scene, request, revision, not locked)
    _states[scene.session_uid] = state
    if not locked:
        api.set_edit_lock(scene, True)
    scene.gpw_cut_ui.name = request.get('name', '')
    _refresh(state)
    return state


def _left(window):
    return next((area for area in window.screen.areas if area.type == 'VIEW_3D'
                 and area.spaces.active.region_3d.lock_rotation), None) if window else None


def _shelf_region(area):
    return next((region for region in area.regions if region.type == 'UI'), None)


def show_panel(context):
    state, window = current(context.scene), context.window
    area = _left(window)
    if state is None or area is None:
        return
    region = _shelf_region(area)
    if state.shelf is None:
        state.shelf = area, area.spaces.active.show_region_ui, getattr(region, 'active_panel_category', '')
    area.spaces.active.show_region_ui = True
    area.tag_redraw()
    attempts = 0

    def activate():
        nonlocal attempts
        attempts += 1
        try:
            if current(state.scene) is not state:
                return None
            if not any(item.as_pointer() == area.as_pointer() for item in window.screen.areas):
                return None
            region = _shelf_region(area)
            if region is not None and not region.is_property_readonly('active_panel_category'):
                region.active_panel_category = CATEGORY
                area.tag_redraw()
                if region.active_panel_category == CATEGORY:
                    state.shelf_activated = True
                    return None
        except (ReferenceError, TypeError):
            pass
        return .1 if attempts < 8 else None

    bpy.app.timers.register(activate, first_interval=.1)


def start(context, sew):
    from . import spatial_surface

    line = _source_line(context)
    if not available(context, line):
        raise ValueError('请暂停模拟，选中两端接到净边的开放款式线。')
    if workspace._has_pending(context) or seam_ui.pending(context.scene) or spatial_surface.active(context):
        raise ValueError('请先完成或放弃当前编辑。')
    request = dict(line=line['id'], operation_id='cut-' + uuid4().hex, sew=sew, choices={})
    state = _install(context.scene, request, api.view(context.scene)['revision'])
    show_panel(context)
    _notice(context)
    return state


def export_pending(scene):
    state = current(scene)
    return (dict(request=deepcopy(state.request), revision=state.revision, decisions=deepcopy(state.decisions),
                 reset_anchors=sorted(state.reset_anchors))
            if state is not None else None)


def restore_pending(context, payload):
    doc = api.view(context.scene)
    if (payload['revision'] != doc['revision'] or payload['request']['line'] not in doc['internal_lines']
            or live_cloth.state(context.scene) == 'RUNNING'):
        return False
    state = _install(context.scene, deepcopy(payload['request']), doc['revision'])
    state.decisions = deepcopy(payload.get('decisions', {}))
    state.reset_anchors.update(payload.get('reset_anchors', ()))
    show_panel(context)
    _notice(context)
    return True


def _view_pose(view):
    return tuple(view.view_location), float(view.view_distance)


def _close(state, restore_focus):
    if restore_focus:
        for area, before, last in state.views.values():
            try:
                view = area.spaces.active.region_3d
                if _view_pose(view) == last:
                    view.view_location, view.view_distance = before
                    area.tag_redraw()
            except (AttributeError, ReferenceError):
                continue
    if state.shelf is not None:
        area, shown, category = state.shelf
        try:
            region = _shelf_region(area)
            selected = getattr(region, 'active_panel_category', '')
            if (area.spaces.active.show_region_ui and region is not None
                    and (selected == CATEGORY or not state.shelf_activated and selected == category)):
                if not shown:
                    area.spaces.active.show_region_ui = False
                elif category and category != CATEGORY and not region.is_property_readonly('active_panel_category'):
                    region.active_panel_category = category
        except (AttributeError, ReferenceError, TypeError):
            pass
    if state.acquired_lock:
        api.set_edit_lock(state.scene, False)
    _states.pop(state.scene.session_uid, None)


def cancel(context):
    state = current(context.scene)
    if state is not None:
        _close(state, True)
        workspace.clear_session_recovery(context.scene)
        _notice(context)


def finish(context):
    state = current(context.scene)
    if state is None:
        return False
    if not state.result.get('ready') or state.error:
        return False
    if live_cloth.state(context.scene) == 'RUNNING':
        state.error = '请先暂停模拟再确认切片。'
        _notice(context)
        return False
    request = dict(state.request, expected_revision=state.result['revision'],
                   expected_signature=state.result['signature'])
    try:
        result = api.commit_cut(context.scene, request, actor='ui')
    except (RuntimeError, ValueError) as exc:
        state.error = str(exc)
        _notice(context)
        return False
    from . import internal_ui

    source = state.result.get('source_piece')
    _close(state, False)
    workspace.clear_session_recovery(context.scene)
    internal_ui.clear_selection(context.scene, request['line'])
    if source in api.view(context.scene)['pieces']:
        workspace.request_selection(context, source)
    new_seam = result.get('new_seam') or state.result.get('new_seam')
    if new_seam and new_seam in api.view(context.scene)['seams']:
        bpy.ops.gpw.seam_action(action='SELECT', seam_id=new_seam)
        context.scene.gpw_seams_show = True
    _notice(context)
    return True


def _changed_name(self, context):
    state = current(self.id_data)
    if state is None:
        return
    name = self.name.strip()
    if name == state.request.get('name', ''):
        return
    if name:
        state.request['name'] = name
    else:
        state.request.pop('name', None)
    _refresh(state, context)


def _world(scene, doc, role, pid, xy):
    if role == '2D':
        x, y = snapping.add(xy, doc['pieces'][pid]['layout'])
        return x * .001, 0., y * .001
    point = internal_surface.point(scene, doc, pid, xy)
    if point is not None:
        return point
    return tuple(value * .001 for value in placement.map_point(doc['placements'][pid], xy))


def _point(context, role, doc, pid, xy):
    if xy is None or pid not in doc['pieces']:
        return None
    world = _world(context.scene, doc, role, pid, xy)
    pixel = location_3d_to_region_2d(context.region, context.region_data, Vector(world))
    return tuple(pixel) if pixel is not None else None


def _highlight_positions(state):
    if not state.focus:
        return ()
    row = state.focus
    return ((row.get('piece', state.result.get('source_piece')), row.get('xy'), _ALERT),
            (row.get('other_piece'), row.get('other_xy'), _OTHER))


def _focus(context, state, issue):
    from . import canvas

    state.focus = issue
    scene, doc = context.scene, api.view(context.scene)
    for area in context.window.screen.areas if context.window else ():
        if area.type != 'VIEW_3D':
            continue
        view = area.spaces.active.region_3d
        role = '2D' if view.lock_rotation else '3D'
        region = next((item for item in area.regions if item.type == 'WINDOW'), None)
        if region is None:
            continue
        positions = [Vector(_world(scene, doc, role, pid, xy)) for pid, xy, _ in _highlight_positions(state)
                     if pid in doc['pieces'] and xy is not None]
        if not positions:
            continue
        center = sum(positions, Vector((0., 0., 0.))) / len(positions)
        before = _view_pose(view)
        radius = max((point - center).length for point in positions)
        distance = max(.07, radius * 4., before[1] * .58)
        if role == '2D' and area.spaces.active.show_region_ui:
            shelf = _shelf_region(area)
            usable = min(region.width, shelf.x - region.x) if shelf is not None else region.width
            if 120. < usable < region.width and before[1] > 1e-9:
                mid = canvas._paper(region, view, (region.width / 2., region.height / 2.))
                left = canvas._paper(region, view, (usable * .6, region.height / 2.))
                if mid is not None and left is not None:
                    center.x += (mid[0] - left[0]) * .001 * distance / before[1]
        view.view_location, view.view_distance = center, distance
        previous = state.views.get(area.as_pointer())
        original = previous[1] if previous is not None and previous[2] == before else before
        state.views[area.as_pointer()] = area, original, _view_pose(view)
        area.tag_redraw()
    _notice(context)


def _issue(state, key):
    return next((row for row in state.result.get('issues', ()) if row['key'] == key), None)


def _choose(context, state, issue, value):
    state.request['choices'][issue['key']] = value
    state.decisions[issue['key']] = deepcopy(issue)
    state.pick, state.hover, state.focus = None, None, issue
    _refresh(state, context)


def observe(context, event, inside):
    from . import canvas

    state = current(context.scene)
    if state is None or state.pick is None or state.pick[0] != 'edge' or workspace.role(context) != '2D':
        return
    issue = _issue(state, state.pick[1])
    if issue is None:
        return
    pid = state.result.get('source_piece')
    source = api.view(context.scene)['pieces'].get(pid)
    allowed = {(pid, edge['id']) for edge in source['edges']} if source else set()
    hit = seam_ui._pick(context, '2D', canvas._mouse(event, context.region), allowed=allowed) if inside else None
    edge = hit.edge if hit else None
    if state.hover != edge:
        state.hover = edge
        _notice(context)


def click(context, event, pixel):
    state = current(context.scene)
    if state is None:
        return None
    if workspace.role(context) != '2D' or event.value != 'PRESS' or event.type != 'LEFTMOUSE':
        return {'FINISHED'}
    if state.pick is None:
        return {'FINISHED'}
    kind, key = state.pick
    doc = api.view(context.scene)
    source = state.result.get('source_piece')
    if kind == 'edge':
        issue = _issue(state, key)
        piece = doc['pieces'].get(source)
        allowed = {(source, edge['id']) for edge in piece['edges']} if issue and piece else set()
        hit = seam_ui._pick(context, '2D', pixel, allowed=allowed) if allowed else None
        if hit is not None:
            _choose(context, state, issue, hit.edge)
        else:
            state.error = '请点原片上可用于这个端点的净边。'
    else:
        side = state.sides.get(key)
        if side and source in doc['pieces']:
            choices = [(snapping.distance(pixel, at), index) for index, p in enumerate(side.record['piece']['points'])
                       if (at := _point(context, '2D', doc, source, (p['x'], p['y']))) is not None]
            gap, index = min(choices, default=(float('inf'), -1))
            if gap <= 10.:
                point = side.record['piece']['points'][index]['id']
                state.request.setdefault('anchor', {})[key] = point
                state.pick, state.hover = None, None
                _refresh(state, context)
                if not state.error and state.request.get('anchor', {}).get(key) == point:
                    state.reset_anchors.discard(key)
            else:
                state.error = f'请点击 {key} 片外轮廓上的一个顶点。'
    _notice(context)
    return {'FINISHED'}


def key(context, event):
    state = current(context.scene)
    if state is None:
        return False
    if event.type == 'ESC':
        if state.pick:
            state.pick, state.hover, state.error = None, None, ''
            _notice(context)
        else:
            cancel(context)
        return True
    if event.type in {'RET', 'NUMPAD_ENTER'} and workspace.role(context) == '2D':
        finish(context)
        return True
    return False


def _screen(context, world):
    at = location_3d_to_region_2d(context.region, context.region_data, Vector(world))
    return tuple(at) if at is not None else None


def _project_paths(context, role, doc, pid, paths):
    if pid not in doc['pieces']:
        return ()
    if role == '3D':
        lines = internal_surface.paths(context.scene, doc, dict(piece=pid, paths=paths))
        if lines:
            return tuple(tuple(_screen(context, point) for point in line) for line in lines)
    return tuple(tuple(_point(context, role, doc, pid, point) for point in path) for path in paths)


def _clip_halfspace(polygon, axis):
    """Clip a projected paper polygon along one barycentric inside boundary."""
    result = []
    previous = polygon[-1]
    for point in polygon:
        keep_previous = previous[axis] >= -1e-8
        keep = point[axis] >= -1e-8
        if keep != keep_previous:
            t = previous[axis] / (previous[axis] - point[axis])
            result.append(tuple(a + (b - a) * t for a, b in zip(previous, point)))
        if keep:
            result.append(point)
        previous = point
    return result


def _material_fill(chart, triangles):
    """Clip candidate paper triangles into the original mesh's material faces."""
    result = []
    for triangle in triangles:
        xs, ys = zip(*triangle)
        for i in chart._candidates((min(xs), min(ys)), (max(xs), max(ys))):
            face = chart.faces[i]
            corners = [chart.paper[index] for index in face]
            polygon = [internal_surface._weights(point, *corners) for point in triangle]
            if polygon[0] is None:
                continue
            for axis in range(3):
                polygon = _clip_halfspace(polygon, axis)
                if len(polygon) < 3:
                    break
            if len(polygon) >= 3:
                bindings = [internal_surface._binding(face, weights) for weights in polygon]
                for first, last in zip(bindings[1:], bindings[2:]):
                    result.append((bindings[0], first, last))
    return result


def _project_fill(context, role, doc, state, pid, name, side):
    surface = internal_surface._surface(context.scene, doc, pid) if role == '3D' else None
    if surface is None:
        return [tuple(_point(context, role, doc, pid, point) for point in triangle) for triangle in side.triangles]
    vertices, chart, _ = surface
    if state.material_chart is not chart:
        state.material_chart = chart
        state.material_bindings.clear()
    if name not in state.material_bindings:
        state.material_bindings[name] = _material_fill(chart, side.triangles)
    return [tuple(_screen(context, internal_surface._world(vertices, binding)) for binding in triangle)
            for triangle in state.material_bindings[name]]


def _segments(paths):
    return [(a, b) for row in paths for a, b in zip(row, row[1:]) if a is not None and b is not None]


def _lines(paths, color, width=2.6):
    lines = _segments(paths)
    if lines:
        placement_view._screen_lines(lines, _INK, width + 3.)
        placement_view._screen_lines(lines, color, width)


def _marker(at, color, clear, radius=8.):
    if at is not None and clear(at):
        placement_view._screen_ring(at, radius, _INK, 5.)
        placement_view._screen_ring(at, radius, color, 2.6)


def _draw_side(context, role, doc, state, pid, name, side, clear, label):
    from . import canvas

    color = _COLORS[name]
    faces = _project_fill(context, role, doc, state, pid, name, side)
    verts = [(point[0], point[1], 0.) for triangle in faces if all(point is not None for point in triangle)
             for point in triangle]
    if verts:
        canvas._paint(canvas._batch('TRIS', verts), (*color[:3], .31 if role == '3D' else .27))
    paths = _project_paths(context, role, doc, pid, side.paths)
    _lines(paths, color)
    at = _point(context, role, doc, pid, side.center)
    if at is not None and clear(at):
        label(f'{name} · {side.record["name"]}', at[0] + 7., at[1] + 7., size=15, color=color,
              background=True, limit=placement_view.overlay_width(context, context.region, at[1] + 7.))


def _draw_anchors(context, role, doc, state, pid, clear, label):
    anchors = []
    for name, side in state.sides.items():
        if state.pick == ('anchor', name) and role == '2D':
            for point in side.record['piece']['points']:
                at = _point(context, role, doc, pid, (point['x'], point['y']))
                _marker(at, _COLORS[name], clear, 5.)
        anchor = side.record.get('anchor_xy')
        if anchor is None:
            anchor = side.record.get('placement', {}).get('anchor_xy')
        at = _point(context, role, doc, pid, anchor)
        if at is not None and clear(at):
            anchors.append((name, at))
    overlap = len(anchors) == 2 and snapping.distance(anchors[0][1], anchors[1][1]) <= 20.
    for index, (name, at) in enumerate(anchors):
        radius = (10., 4.5)[index] if overlap else 6.
        _marker(at, _COLORS[name], clear, radius)
    for index, (name, at) in enumerate(anchors):
        title = f'{name} 默认基点' if name in state.reset_anchors else f'{name} 基点'
        y = at[1] + ((16., -19.)[index] if overlap else 7.)
        label(title, at[0] + 11., y, size=11, color=_COLORS[name], background=True,
              limit=placement_view.overlay_width(context, context.region, y))


def _seam_arrows(paths, clear, lanes=None):
    if lanes is None:
        lanes = ((_COLORS['A'], 7.), (_COLORS['B'], -7.))
    segments = _segments(paths)
    if not segments:
        return
    lengths = [snapping.distance(a, b) for a, b in segments]
    total = sum(lengths)
    if total < 18.:
        return
    for fraction in (.25, .5, .75):
        along = total * fraction
        for (a, b), length in zip(segments, lengths):
            if length > 1e-6 and along <= length:
                tangent = snapping.scale(snapping.subtract(b, a), 1. / length)
                normal = -tangent[1], tangent[0]
                center = snapping.add(a, snapping.scale(tangent, along))
                for color, offset in lanes:
                    tip = snapping.add(center, snapping.scale(normal, offset))
                    if not clear(tip):
                        continue
                    rear = snapping.subtract(tip, snapping.scale(tangent, 9.))
                    tails = [snapping.add(rear, snapping.scale(normal, offset)) for offset in (-3.7, 3.7)]
                    _lines(((tails[0], tip, tails[1]),), color, 2.4)
                break
            along -= length


def _counterparts(doc, state, pid):
    child_sides = {side.record['id']: name for name, side in state.sides.items()}
    migrated = []
    for group in state.result.get('old_seams', ()):
        for row in group['parts']:
            for index, name, other in ((0, 'a', 'b'), (1, 'b', 'a')):
                side, child = row[name], row[other]
                if side['piece'] in doc['pieces'] and side['piece'] not in child_sides and child['piece'] in child_sides:
                    migrated.append((row, side, index, _COLORS[child_sides[child['piece']]]))
    if migrated:
        yield from migrated
        return
    for row in doc['seams'].values():
        if not row.get('valid', True):
            continue
        a, b = row['a'], row['b']
        if a['piece'] == pid and b['piece'] != pid:
            yield row, b, 1, _OTHER
        if b['piece'] == pid and a['piece'] != pid:
            yield row, a, 0, _OTHER


def _draw_counterparts(context, role, doc, state, pid, clear, label):
    for row, side, coast, color in _counterparts(doc, state, pid):
        if not workspace.is_visible(context, side['piece'], role):
            continue
        try:
            paths = internal_line_binding.DirectedEdge(doc, side).paths()
        except ValueError:
            continue
        projected = _project_paths(context, role, doc, side['piece'], paths)
        _lines(projected, color, 2.1)
        _seam_arrows(projected, clear, lanes=((color, 0.),))
        for location in row.get('stations', ()):
            if 0. < location[coast] < 1.:
                xy = seams.sample_side(doc, side, location[coast])
                _marker(_point(context, role, doc, side['piece'], xy), _OTHER, clear, 5.5)
        for path in projected:
            edges = _segments((path,))
            if not edges:
                continue
            a, b = edges[len(edges) // 2]
            at = snapping.scale(snapping.add(a, b), .5)
            if clear(at):
                label(f'原对岸 · {row["name"]}', at[0] + 8., at[1] + 7., size=12, color=color, background=True,
                      limit=placement_view.overlay_width(context, context.region, at[1] + 7.))
                break


def _draw_focus(context, role, doc, state, clear, label):
    source = state.result.get('source_piece')
    issue_points = _highlight_positions(state)
    if not issue_points:
        issue_points = tuple((row.get('piece', source), row.get('xy'), _ALERT)
                             for row in state.result.get('issues', ()) if row.get('xy') is not None)
    for pid, xy, color in issue_points:
        if pid not in doc['pieces'] or not workspace.is_visible(context, pid, role):
            continue
        at = _point(context, role, doc, pid, xy)
        _marker(at, color, clear, 11.)
        if at is not None and clear(at) and state.focus is not None:
            title = '原对岸' if color == _OTHER else '问题位置'
            label(title, at[0] + 11., at[1] + 11., size=12, color=color, background=True,
                  limit=placement_view.overlay_width(context, context.region, at[1] + 11.))
    if source not in doc['pieces']:
        return
    piece = doc['pieces'][source]
    for gap in state.result.get('issues', ()):
        if gap.get('kind') != 'endpoint_gap' or not gap.get('candidate'):
            continue
        candidate = gap['candidate']
        index = candidate['edge_index']
        if 0 <= index < len(piece['edges']):
            _lines(_project_paths(context, role, doc, source, (tuple(geometry.sample_edge(piece, index)),)), _OTHER, 2.)
        a = _point(context, role, doc, source, gap['xy'])
        b = _point(context, role, doc, source, candidate['xy'])
        _marker(b, _OTHER, clear, 6.)
        if a is not None and b is not None and clear(a) and clear(b):
            _lines(((a, b),), _OTHER, 1.6)
            label(f"{gap['distance_mm']:.3f} mm", (a[0] + b[0]) / 2. + 8., (a[1] + b[1]) / 2. + 8.,
                  size=12, color=_OTHER, background=True, limit=context.region.width)
    if state.pick is None or state.pick[0] != 'edge':
        return
    issue = _issue(state, state.pick[1])
    if issue is None:
        return
    piece = doc['pieces'][source]
    options = {entry.get('edge', entry['value']): entry for entry in issue['options']}
    for index, edge in enumerate(piece['edges']):
        if edge['id'] not in options and edge['id'] != state.hover:
            continue
        color = _COLORS['B'] if edge['id'] == state.hover else _OTHER
        paths = (tuple(geometry.sample_edge(piece, index)),)
        _lines(_project_paths(context, role, doc, source, paths), color, 3.)
        if edge['id'] == state.hover:
            at = _point(context, role, doc, source, options.get(edge['id'], {}).get('xy'))
            _marker(at, color, clear, 7.)


def draw(context, role, label):
    from . import internal_ui

    state = current(context.scene)
    if state is None:
        return
    doc = api.view(context.scene)
    pid = state.result.get('source_piece') or (doc['internal_lines'].get(state.request['line']) or {}).get('piece')
    clear = internal_ui._clear_area(context, role)
    if pid in doc['pieces'] and workspace.is_visible(context, pid, role):
        for name, side in state.sides.items():
            _draw_side(context, role, doc, state, pid, name, side, clear, label)
        _draw_counterparts(context, role, doc, state, pid, clear, label)
        cut = state.result.get('cut')
        if cut:
            paths = tuple(tuple(geometry.sample_edge(cut, i)) for i in range(len(cut['edges'])))
            projected = _project_paths(context, role, doc, pid, paths)
            if state.request['sew'] and state.sides:
                _seam_arrows(projected, clear)
            elif not state.sides or any(key.startswith('endpoint:') for key in state.request['choices']):
                _lines(projected, _COLORS['B'])
        _draw_anchors(context, role, doc, state, pid, clear, label)
        _draw_focus(context, role, doc, state, clear, label)
    if state.pick is not None and role == '2D':
        kind, key = state.pick
        text = '点高亮净边预览端点移动 · Esc 返回' if kind == 'edge' else f'点 {key} 片的高亮顶点设为基点 · Esc 返回'
    elif live_cloth.state(context.scene) == 'PAUSED':
        text = '沿暂停布面预览 · 确认后从已确认摆位重算'
    else:
        text = '切片预览 · 处理问题后确认 · Esc 取消'
    label(state.error or text, 12, 31, color=_ALERT if state.error else _COLORS['A'], background=True,
          limit=placement_view.overlay_width(context, context.region, 31))
    hint = _anchor_notice(state)
    if hint:
        label(hint, 12, 51, color=_COLORS['B'], background=True,
              limit=placement_view.overlay_width(context, context.region, 51))


def rows(context):
    if pending(context):
        return [(DETAILS, '切片预览'), (DONE, '确认切片'), (CANCEL, '取消切片')]
    return [(SEW, '切开并配缝'), (ONLY, '仅切开')] if available(context) else []


def dispatch(context, mode):
    actions = {SEW: 'START_SEW', ONLY: 'START_ONLY', DONE: 'CONFIRM', CANCEL: 'CANCEL', DETAILS: 'PANEL',
               CONDITIONS: 'CONDITIONS'}
    bpy.ops.gpw.cut_action(action=actions[mode])


def _button(layout, action, title, *, key='', index=-1, icon='NONE', depress=False):
    button = layout.operator('gpw.cut_action', text=title, icon=icon, depress=depress)
    button.action, button.key, button.index = action, key, index


def entry_controls(layout, context, line=None):
    if not available(context, line):
        return
    row = layout.row(align=True)
    _button(row, 'START_SEW', '切开并配缝')
    _button(row, 'START_ONLY', '仅切开')


def _old_rows(layout, state):
    groups = state.result.get('old_seams') or ()
    if not groups:
        return
    group = layout.box()
    group.label(text='原缝迁移与对岸')
    for row in groups:
        for part in row.get('parts', ()):
            pane = group.column(align=True)
            pane.label(text=part['name'], icon='CHECKMARK' if part.get('enabled', True) else 'HIDE_ON')
            a, b = part.get('length_a_mm'), part.get('length_b_mm')
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                pane.label(text=f'A {a:.2f} mm · B {b:.2f} mm · 差 {b - a:+.2f} mm')
            for section in part.get('segments') or ():
                if isinstance(section, dict):
                    diff = section.get('difference_mm')
                    if isinstance(diff, (int, float)):
                        name = section.get('name') or '分段'
                        pane.label(text=f'{name} · 吃势 {diff:+.2f} mm')


def preview_controls(layout, context):
    state = current(context.scene)
    if state is None:
        return
    result = state.result
    layout.label(text='切开并配缝' if state.request['sew'] else '仅切开')
    if live_cloth.state(context.scene) == 'PAUSED':
        layout.label(text='确认后从已确认摆位重算。', icon='INFO')
    if state.error:
        layout.label(text=state.error, icon='ERROR')
    hint = _anchor_notice(state)
    if hint:
        layout.label(text=hint, icon='INFO')
    if state.sides:
        box = layout.box()
        box.label(text='新片名称与沿用原片的一侧')
        box.prop(context.scene.gpw_cut_ui, 'name')
        row = box.row(align=True)
        for name, side in state.sides.items():
            _button(row, 'RETAIN', f'{name} 沿用原片', key=name, depress=result.get('retained') == name)
        for name, side in state.sides.items():
            row = box.row(align=True)
            row.label(text=f'{name} · {side.record["name"]}')
            _button(row, 'ANCHOR', '换基点', key=name, depress=state.pick == ('anchor', name))
    for issue in result.get('issues', ()):
        key = issue['key']
        box = layout.box()
        already = state.request['choices'].get(key)
        active = state.focus is not None and state.focus['key'] == key
        _button(box, 'FOCUS', issue['message'], key=key, icon='CHECKMARK' if already is not None else 'ERROR', depress=active)
        if issue.get('other_piece') in api.view(context.scene)['pieces']:
            name = api.view(context.scene)['pieces'][issue['other_piece']]['name']
            box.label(text=f'原对岸 · {name}')
        if issue.get('kind') == 'endpoint_gap' and issue.get('options'):
            _button(box, 'EDGE', '在画布选目标净边', key=key, depress=state.pick == ('edge', key))
        column = box.column(align=True)
        for i, option in enumerate(issue.get('options') or ()):
            _button(column, 'CHOOSE', option['label'], key=key, index=i, depress=already == option['value'])
    open_keys = {issue['key'] for issue in result.get('issues', ())}
    for key, row in state.decisions.items():
        if key in open_keys or key not in state.request['choices']:
            continue
        value = state.request['choices'][key]
        option = next((entry['label'] for entry in row.get('options', ()) if entry['value'] == value), str(value))
        box = layout.box()
        controls = box.row(align=True)
        _button(controls, 'FOCUS', f'已选 · {option}', key=key, icon='CHECKMARK')
        _button(controls, 'REOPEN', '重选', key=key)
    for summary in result.get('summaries', ()):
        layout.label(text=str(summary))
    _old_rows(layout, state)
    row = layout.row(align=True)
    accept = row.row(align=True)
    accept.enabled = result.get('ready', False) and not state.error
    _button(accept, 'CONFIRM', '确认切片', icon='CHECKMARK')
    _button(row, 'CANCEL', '取消预览', icon='X')


class GPW_CutSettings(bpy.types.PropertyGroup):
    name: StringProperty(name='新片名称', options={'SKIP_SAVE'}, update=_changed_name)


class GPW_OT_cut_action(bpy.types.Operator):
    bl_idname = 'gpw.cut_action'
    bl_label = '沿款式线切片'
    bl_description = '沿片内线或款式线预览并确认裁片分片切片，自动生成衔接配缝'
    bl_options = {'INTERNAL'}

    action: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    key: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    index: IntProperty(default=-1, options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return workspace.role(context) is not None

    def execute(self, context):
        state = current(context.scene)
        action = self.action
        try:
            if action in {'START_SEW', 'START_ONLY'}:
                start(context, action == 'START_SEW')
            elif action == 'CONDITIONS':
                line = _source_line(context)
                message = _surface_cut_issue(context.scene, line) if line else '请先选择款式线。'
                if message:
                    context.window_manager.popup_menu(lambda menu, ctx: menu.layout.label(text=message),
                                                      title='切开并配缝', icon='INFO')
            elif state is None:
                return {'CANCELLED'}
            elif action == 'CONFIRM':
                return {'FINISHED'} if finish(context) else {'CANCELLED'}
            elif action == 'CANCEL':
                cancel(context)
            elif action == 'PANEL':
                show_panel(context)
            elif action == 'RETAIN' and self.key in state.sides:
                state.request['retain'] = self.key
                state.pick, state.hover = None, None
                _refresh(state, context)
            elif action == 'ANCHOR' and self.key in state.sides:
                state.pick, state.hover, state.error = ('anchor', self.key), None, ''
            else:
                issue = _issue(state, self.key) or state.decisions.get(self.key)
                if issue is None:
                    return {'CANCELLED'}
                if action == 'FOCUS':
                    _focus(context, state, issue)
                elif action == 'REOPEN':
                    state.request['choices'].pop(self.key, None)
                    state.pick, state.hover = None, None
                    _refresh(state, context)
                    if _issue(state, self.key) is not None:
                        _focus(context, state, _issue(state, self.key))
                elif action == 'EDGE' and issue.get('kind') == 'endpoint_gap':
                    state.pick, state.hover, state.error = ('edge', self.key), None, ''
                    _focus(context, state, issue)
                elif action == 'CHOOSE' and 0 <= self.index < len(issue.get('options') or ()):
                    _choose(context, state, issue, issue['options'][self.index]['value'])
                else:
                    return {'CANCELLED'}
        except (KeyError, ValueError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        _notice(context)
        return {'FINISHED'}


class GPW_PT_cut_preview(bpy.types.Panel):
    bl_idname = 'GPW_PT_cut_preview'
    bl_label = '沿款式线分片'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY

    @classmethod
    def poll(cls, context):
        return workspace.role(context) == '2D' and pending(context)

    def draw(self, context):
        preview_controls(self.layout, context)


@persistent
def _clear(*_):
    _surface_cut_cache.clear()
    for state in tuple(_states.values()):
        try:
            _close(state, False)
        except ReferenceError:
            continue
    _states.clear()


def register():
    try:
        for cls in (GPW_CutSettings, GPW_OT_cut_action, GPW_PT_cut_preview):
            bpy.utils.register_class(cls)
            _registered.append(cls)
        bpy.types.Scene.gpw_cut_ui = PointerProperty(type=GPW_CutSettings, options={'SKIP_SAVE'})
        for hook in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
            hook.append(_clear)
    except Exception:
        unregister()
        raise


def unregister():
    _clear()
    for hook in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if _clear in hook:
            hook.remove(_clear)
    if hasattr(bpy.types.Scene, 'gpw_cut_ui'):
        del bpy.types.Scene.gpw_cut_ui
    while _registered:
        bpy.utils.unregister_class(_registered.pop())
