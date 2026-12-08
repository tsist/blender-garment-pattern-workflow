"""Interactive piece-local construction lines for the two paper viewports."""

from copy import deepcopy
from dataclasses import dataclass, field
from math import cos, sin, tau
from uuid import uuid4

import blf
import bpy
import gpu
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, FloatProperty, PointerProperty, StringProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import api, geometry, gestures, internal_line_binding, internal_lines, internal_surface, live_cloth
from . import placement_handles, placement_view, seam_ui, seams, snapping, workspace


TOOL = 'INTERNAL_LINE'
NEW = 'INTERNAL_LINE_NEW'
PANEL = 'INTERNAL_LINE_PANEL'
DONE = 'INTERNAL_LINE_DONE'
DISCARD = 'INTERNAL_LINE_DISCARD'
_INK = (.045, .071, .10, 1.)
_LIGHT = (.90, .96, 1., 1.)
_NORMAL = (.32, .82, .71, 1.)
_ACTIVE = (1., .85, .40, 1.)
_BAD = (1., .36, .23, 1.)
_DRAFT = (.69, .88, 1., 1.)
_BIND_CANDIDATE = (.37, .79, 1., 1.)
POSITION_CATEGORY = '片内定位'
_LABEL_SIZE = 13
_DRAG = 5.
_states = {}
_panel_presses = {}
_registered = []
_keymaps = []
_paper_line_draw_cache = {}
_DISK = tuple((cos(tau * i / 24), sin(tau * i / 24)) for i in range(24))


@dataclass
class Draft:
    identifier: str
    piece: str
    name: str
    revision: int
    knots: list = field(default_factory=list)
    closed: bool = False
    invalid: bool = False
    history: list = field(default_factory=list)
    redo: list = field(default_factory=list)


@dataclass
class State:
    line: str = ''
    point: str = ''
    edge: str = ''
    mode: str = ''
    draft: Draft | None = None
    repair: dict | None = None
    repair_revision: int | None = None
    preview: tuple | None = None
    cursor: tuple | None = None
    error: str = ''
    issue: tuple | None = None
    issue_piece: str = ''
    binding: object = None
    bind_hover: object = None
    aim: object = None
    aim_piece: str = ''
    drag: dict | None = None
    drag_aim: object = None
    reference: object = None
    temporary_lock: object = None
    choose_draft_exit: bool = False


@dataclass
class BindingDraft:
    record: dict
    index: int
    revision: int
    side: dict
    length: float
    ready: bool = False
    shelf: tuple | None = None
    shelf_activated: bool = False


@dataclass
class Glyph:
    line: dict
    paths: list
    points: list
    handles: list
    active: bool
    caption: tuple | None = None


def _state(scene):
    return _states.setdefault(scene.as_pointer(), State())


def _redraw(context):
    from . import canvas

    canvas.redraw(context)


def _id(prefix):
    return f'{prefix}-{uuid4().hex[:12]}'


def _editing(context, piece=''):
    return workspace.role(context) == '2D' and _can_write(context, piece)


def _can_write(context, piece=''):
    return (live_cloth.state(context.scene) != 'RUNNING'
            and (not piece or (workspace.is_visible(context, piece, '2D')
                               and not workspace.is_locked(context, piece, '2D'))))


def pending(context):
    state = _states.get(context.scene.as_pointer())
    return bool(state and ((state.draft is not None and state.draft.knots)
                           or state.repair is not None or state.binding is not None))


def _clear_error(state):
    state.error = ''
    state.issue = None
    state.issue_piece = ''


def leave(context):
    state = _state(context.scene)
    state.mode, state.preview, state.cursor = '', None, None
    state.aim, state.aim_piece, state.reference, state.bind_hover = None, '', None, None
    state.choose_draft_exit = False
    end_drag(state.drag)
    _clear_error(state)
    _redraw(context)


def cancel(context):
    if pending(context):
        workspace.clear_session_recovery(context.scene)
    state = _state(context.scene)
    if state.binding is not None:
        _close_position(context)
    state.draft, state.repair, state.repair_revision = None, None, None
    _release_state_lock(context.scene, state)
    leave(context)


def _release_state_lock(scene, state):
    if state.temporary_lock:
        state.temporary_lock = None
        if scene.gpw_ui.tool in {'SELECT', 'SELECT_PICK'}:
            api.set_edit_lock(scene, False)


def _track_drag(context, drag):
    state = _state(context.scene)
    drag['scene'] = context.scene
    state.drag, state.drag_aim = drag, None
    state.cursor = None
    _redraw(context)
    return {'RUNNING_MODAL'}, drag


def end_drag(drag):
    if drag is None:
        return
    ownership = drag.pop('temporary_lock', None)
    scene = drag.pop('scene', None)
    if scene is None and ownership is not None:
        scene = ownership[0]
    if scene is None:
        return
    try:
        state = _states.get(scene.as_pointer())
        if state is None:
            return
        if state.drag is drag:
            state.drag, state.drag_aim = None, None
            state.preview = None
            if drag.get('draft') is not None:
                state.cursor, state.aim = None, None
        if ownership is not None and state.temporary_lock is ownership[1]:
            if state.repair is None or scene.gpw_ui.tool not in {'SELECT', 'SELECT_PICK'}:
                _release_state_lock(scene, state)
    except ReferenceError:
        pass


def _commit(context, action, revision):
    from . import mirror_ui

    return mirror_ui.commit_edit(context, {'expected_revision': revision,
                                           'line_actions': [mirror_ui.local_line_action(context, action)]})


def _source(scene, identifier):
    return api.read_source(scene).get('internal_lines', {}).get(identifier)


def _line(doc, identifier):
    return doc.get('internal_lines', {}).get(identifier)


def selected_line(scene):
    state = _states.get(scene.as_pointer())
    return _line(api.view(scene), state.line) if state is not None else None


def clear_selection(scene, identifier):
    state = _states.get(scene.as_pointer())
    if state is not None and state.line == identifier:
        state.line, state.point, state.edge = '', '', ''


def _xy(point):
    return point['x'], point['y']


def _draft_record(draft, cursor=None):
    knots = draft.knots if cursor is None else [*draft.knots, gestures.Knot(cursor)]
    drawing = gestures.stroke_piece(knots, draft.identifier, draft.name, draft.closed)
    return {**{key: drawing[key] for key in ('id', 'name', 'points', 'edges')},
            'piece': draft.piece, 'closed': draft.closed}


def _error(state, text, line=None):
    state.error = text
    state.issue = line.get('issue_xy') if line is not None else None
    state.issue_piece = line['piece'] if line is not None else ''


def _evaluate(doc, record):
    return internal_lines.evaluate(doc, {record['id']: record})[record['id']]


def _publish(context, record, revision):
    state, doc = _state(context.scene), api.view(context.scene)
    evaluated = _evaluate(doc, record)
    if not evaluated['valid']:
        _error(state, evaluated['message'], evaluated)
        return False, evaluated
    try:
        _commit(context, {'op': 'put', 'record': record}, revision)
    except (KeyError, ValueError, RuntimeError) as exc:
        _error(state, str(exc))
        return False, evaluated
    _clear_error(state)
    return True, evaluated


def _update(context, record, revision):
    state, doc = _state(context.scene), api.view(context.scene)
    ok, evaluated = _publish(context, record, revision)
    if ok:
        if state.repair is not None:
            workspace.clear_session_recovery(context.scene)
        state.repair, state.repair_revision = None, None
        _release_state_lock(context.scene, state)
    elif not evaluated['valid'] and not _line(doc, record['id'])['valid'] and doc['revision'] == revision:
        state.repair, state.repair_revision = record, revision
    _redraw(context)
    return ok


def finish(context):
    state = _state(context.scene)
    if state.binding is not None:
        return _confirm_position(context)
    if state.repair is not None:
        return _can_write(context, state.repair['piece']) and _update(context, state.repair, state.repair_revision)
    draft = state.draft
    if draft is None or not draft.knots:
        cancel(context)
        return True
    if not _can_write(context, draft.piece):
        _error(state, '请先暂停模拟并解锁这片裁片。')
        _redraw(context)
        return False
    if len(draft.knots) < (3 if draft.closed else 2):
        _error(state, '闭合片内线至少需要三点。' if draft.closed else '开放片内线至少需要两点。')
        _redraw(context)
        return False
    ok, _ = _publish(context, _draft_record(draft), draft.revision)
    if ok:
        workspace.clear_session_recovery(context.scene)
        state.line, state.point, state.edge = draft.identifier, '', ''
        state.draft, state.mode, state.cursor = None, '', None
        state.aim, state.aim_piece, state.reference = None, '', None
        state.choose_draft_exit = False
    else:
        draft.invalid = True
    _redraw(context)
    return ok


def _snapshot(draft):
    return draft.knots[:], draft.closed


def _checkpoint(draft):
    draft.history.append(_snapshot(draft))
    draft.redo.clear()


def has_history(context, *, redo_only=False):
    state = _states.get(context.scene.as_pointer())
    draft = state.draft if state is not None else None
    return bool(draft is not None and (draft.redo or (not redo_only and draft.knots)))


def history(context, redo):
    state = _state(context.scene)
    draft = state.draft
    if draft is None or not (draft.knots or draft.redo):
        return False
    action, other = (draft.redo, draft.history) if redo else (draft.history, draft.redo)
    if action:
        other.append(_snapshot(draft))
        draft.knots, draft.closed = action.pop()
        draft.invalid = False
        _clear_error(state)
        _redraw(context)
    return True


def export_pending(scene):
    state = _states.get(scene.as_pointer())
    if state is None:
        return None
    if state.binding is not None:
        edit = state.binding
        return {'revision': edit.revision, 'position': _position_candidate(scene, edit), 'index': edit.index}
    if state.repair is not None:
        return {'revision': state.repair_revision, 'repair': state.repair}
    draft = state.draft
    if draft is None or not draft.knots:
        return None
    return {'revision': draft.revision, 'id': draft.identifier, 'piece': draft.piece, 'name': draft.name,
            'closed': draft.closed, 'knots': [{'point': knot.point, 'handle': knot.handle}
                                              for knot in draft.knots]}


def restore_pending(scene, data):
    doc = api.view(scene)
    if data['revision'] != doc['revision']:
        return False
    state = _state(scene)
    record = data.get('repair')
    if 'position' in data:
        source, index = data['position'], data['index']
        point = source['points'][index]
        if _line(doc, source['id']) is None or not point.get('bind'):
            return False
        state.line, state.point = source['id'], point['id']
        _set_position(scene, doc, source, index, point['bind'])
    elif record is not None:
        if _line(doc, record['id']) is None:
            return False
        state.line, state.repair, state.repair_revision = record['id'], record, data['revision']
    else:
        if data['piece'] not in doc['pieces'] or _line(doc, data['id']) is not None:
            return False
        knots = [gestures.Knot(tuple(knot['point']), handle=tuple(knot['handle'])) for knot in data['knots']]
        state.draft = Draft(data['id'], data['piece'], data['name'], data['revision'], knots, data['closed'])
        state.mode = 'DRAW'
    scene.gpw_ui.tool = TOOL
    if state.binding is not None and bpy.context.scene == scene:
        show_position_shelf(bpy.context)
    return True


def _local(context, pixel, piece):
    from . import canvas

    position = canvas._paper(context.region, context.region_data, pixel)
    return snapping.subtract(position, piece['layout']) if position is not None else None


def _paper_pixel(context, piece, xy):
    from . import canvas

    position = canvas._pixel(context.region, context.region_data, snapping.add(piece['layout'], xy))
    return tuple(position) if position is not None else None


def _clear_area(context, role, *, button_margin=0):
    from . import canvas

    region = context.region
    if role == '3D':
        return placement_handles.visible_area(region, context.area)
    gutter = canvas._mark_gutter(context, region.width, region.height, button_margin=button_margin)
    return lambda p: gutter(p) and p[0] <= placement_view.overlay_width(context, region, p[1]) - 8.


def _projector(context, doc, line, role):
    if role == '2D':
        piece = doc['pieces'][line['piece']]
        return lambda xy: (_paper_pixel(context, piece, xy), 0.)

    def project(xy):
        return _world_pixel(context, internal_surface.point(context.scene, doc, line['piece'], xy))

    return project


def _warning_positions(context, role, doc):
    state = _state(context.scene)
    targets = []
    selected = _line(doc, state.line)
    if (selected and selected.get('issue_xy') is not None and selected['piece'] in doc['pieces']
            and workspace.is_visible(context, selected['piece'], role)):
        targets.append((selected['piece'], selected['issue_xy']))
    if (role == '2D' and state.issue is not None
            and state.issue_piece in doc['pieces']):
        targets.append((state.issue_piece, state.issue))
    return [_projector(context, doc, {'piece': pid}, role)(xy)[0] for pid, xy in targets]


def _world_pixel(context, position):
    if position is None:
        return None, 0.
    world = Vector(position)
    pixel = location_3d_to_region_2d(context.region, context.region_data, world)
    return (tuple(pixel), (context.region_data.view_matrix @ world).z) if pixel is not None else (None, 0.)


def _paths(line):
    """Use the control polygon fallback to keep an invalid retained line findable."""
    if line.get('paths'):
        return line['paths']
    points = [_xy(point) for point in line['points']]
    return [(points[i], points[(i + 1) % len(points)]) for i in range(len(line['edges']))] if points else ()


def _screen_paths(context, doc, line, role, project):
    if role == '2D':
        return [[project(xy) for xy in path] for path in _paths(line)]
    return [[_world_pixel(context, position) for position in path]
            for path in internal_surface.paths(context.scene, doc, line)]


def _caption(context, clear, text, anchors, occupied):
    font = 0
    blf.size(font, _LABEL_SIZE)
    available = max(60., min(280., context.region.width * .42))
    if blf.dimensions(font, text)[0] > available:
        while len(text) > 1 and blf.dimensions(font, text + '…')[0] > available:
            text = text[:-1]
        text += '…'
    width = blf.dimensions(font, text)[0]
    offsets = [(dx, dy) for distance in (0., 16., 32., 48.)
               for dy in (12. + distance, -25. - distance) for dx in (11., -width - 11.)]
    for x, y in anchors:
        for dx, dy in offsets:
            p = x + dx, y + dy
            a, b, c, d = box = (p[0] - 5., p[1] - 4., p[0] + width + 5., p[1] + _LABEL_SIZE + 3.)
            if not all(clear(corner) for corner in ((a, b), (a, d), (c, b), (c, d))):
                continue
            if any(max(a, l) < min(c, r) and max(b, t) < min(d, u) for l, t, r, u in occupied):
                continue
            occupied.append(box)
            return text, p, box
    return None


def _name_anchors(screen_paths, points, viewport):
    segments = []
    for path in screen_paths:
        for (a, az), (b, bz) in zip(path, path[1:]):
            if a is not None and b is not None:
                midpoint = snapping.scale(snapping.add(a, b), .5)
                segments.append((midpoint, min(az, bz)))
    center = viewport.width * .55, viewport.height * .55
    segments.sort(key=lambda item: (snapping.distance(center, item[0]), -item[1]))
    return [position for position, _ in segments[:12]] + [position for _, position, _ in points if position is not None]


def _glyphs(context, role, doc):
    from . import mirror_ui

    state = _state(context.scene)
    clear, glyphs = _clear_area(context, role), []
    # Captions leave breathing room. Points on exposed canvas beside a button remain pickable.
    caption_clear = _clear_area(context, role, button_margin=7) if role == '2D' else clear
    # Keep the active name first in crowded views and draw it last over the other lines.
    originals = sorted(doc.get('internal_lines', {}).values(), key=lambda line: line['id'] != state.line)
    tools_open = role == '2D' and context.scene.gpw_ui.tool in {TOOL, 'SELECT', 'SELECT_PICK'}
    for original in originals:
        pid, identifier = original['piece'], original['id']
        if pid not in doc['pieces'] or not workspace.is_visible(context, pid, role):
            continue
        active = identifier == state.line
        line = original
        if active:
            repair = state.preview
            if repair is None and role == '2D' and state.repair is not None:
                repair = state.repair, _evaluate(doc, state.repair)
            if repair is not None and repair[0]['id'] == identifier:
                line = repair[1]
        project = _projector(context, doc, line, role)
        paths = _screen_paths(context, doc, line, role, project)
        points = [(point, *project(_xy(point))) for point in line['points']]
        handles = []
        if active and tools_open:
            for i, edge in enumerate(line['edges']):
                if edge['kind'] == 'CUBIC':
                    a, b = points[i][1], points[(i + 1) % len(points)][1]
                    handles.extend((edge['id'], key, origin, project(edge[key])[0])
                                   for key, origin in (('c1', a), ('c2', b)))
        glyphs.append(Glyph(line, paths, points, handles, active))
    occupied = [(x - 15., y - 15., x + 15., y + 15.) for at in _warning_positions(context, role, doc)
                if at is not None and clear(at) for x, y in (at,)]
    for glyph in glyphs:
        picks = [(at, 10.) for _, at, _ in glyph.points] + [(at, 9.) for _, _, _, at in glyph.handles]
        for at, radius in picks:
            if at is not None and clear(at):
                x, y = at
                occupied.append((x - radius, y - radius, x + radius, y + radius))
    fitting = role == '3D' and live_cloth.state(context.scene) != 'IDLE'
    focus = []
    if fitting:
        from . import cloth_grab_ink
        focus, reserved = cloth_grab_ink.visible_label_focus(context, doc)
        occupied.extend(reserved)
    show_all_labels = bool(getattr(context.scene.gpw_ui, 'show_notch_labels', False))
    for glyph in glyphs:
        line = glyph.line
        if not show_all_labels and line['valid'] and not glyph.active and context.scene.gpw_ui.tool != TOOL:
            if not fitting:
                continue
        if fitting and line['valid'] and not glyph.active and context.scene.gpw_ui.tool != TOOL:
            # Keep the line and its control points visible. Its local caption
            # follows the same visible cloth hit that normal selection uses.
            if not any(pid == line['piece'] and any(
                    a is not None and b is not None and
                    snapping.distance(pixel, snapping.nearest_on_segment(pixel, a, b)[0]) <= 8.
                    for path in glyph.paths for (a, _), (b, _) in zip(path, path[1:]))
                    for pid, pixel in focus):
                continue
        name = ('待修 · ' if not line['valid'] else '') + line['name']
        if mirror_ui.line_is_local(doc, line):
            name += ' · 仅本片'
        anchors = _name_anchors(glyph.paths, glyph.points, context.region)
        if glyph.active or not line['valid']:
            anchors += [(context.region.width * x, context.region.height - y)
                        for y in (56., 86., 112., 144.) for x in (.32, .52, .7)]
        glyph.caption = _caption(context, caption_clear, name, anchors, occupied)
    return glyphs, clear


def _hit(context, role, doc, pixel, insert=False):
    glyphs, clear = _glyphs(context, role, doc)
    if not clear(pixel):
        return None
    for glyph in glyphs:
        if insert or glyph.caption is None or workspace.is_locked(context, glyph.line['piece'], role):
            continue
        x0, y0, x1, y1 = glyph.caption[2]
        if x0 - 1. <= pixel[0] <= x1 + 1. and y0 - 1. <= pixel[1] <= y1 + 1.:
            return glyph.line['id'], 'NAME', '', ''
    ranked = []
    for glyph in glyphs:
        line = glyph.line
        if workspace.is_locked(context, line['piece'], role) or (insert and not glyph.active):
            continue
        identifier = line['id']
        if not insert:
            for point, at, depth in glyph.points:
                if at is not None and clear(at) and (gap := snapping.distance(at, pixel)) <= 8.:
                    ranked.append((0, round(gap / 2.), -depth, not glyph.active, gap, identifier, 'POINT', point['id'], ''))
            for eid, handle, _, at in glyph.handles:
                if at is not None and clear(at) and (gap := snapping.distance(at, pixel)) <= 7.:
                    ranked.append((0, round(gap / 2.), 0., False, gap, identifier, 'HANDLE', eid, handle))
        hits = ((edge['id'], path) for edge, path in zip(line['edges'], glyph.paths)) if role == '2D' else (('', path) for path in glyph.paths)
        for eid, path in hits:
            for (a, az), (b, bz) in zip(path, path[1:]):
                if a is None or b is None:
                    continue
                near, fraction = snapping.nearest_on_segment(pixel, a, b)
                gap = snapping.distance(pixel, near)
                if gap <= 7.:
                    depth = az + (bz - az) * fraction
                    ranked.append((1, round(gap / 2.), -depth, not glyph.active, gap, identifier, 'EDGE', eid, ''))
    return min(ranked)[-4:] if ranked else None


def _select(context, doc, hit):
    state = _state(context.scene)
    identifier, kind, component, _ = hit
    line = _line(doc, identifier)
    if line is None:
        return
    if identifier != state.line:
        _clear_error(state)
    state.line = identifier
    state.point = component if kind == 'POINT' else ''
    state.edge = component if kind in {'EDGE', 'HANDLE'} else ''
    if not pending(context):
        workspace.request_selection(context, line['piece'])
    _redraw(context)


def quick_select(context, event, pixel):
    if event.type != 'LEFTMOUSE' or event.value != 'PRESS' or event.alt or event.ctrl or event.shift or event.oskey:
        return False
    scene, role = context.scene, workspace.role(context)
    doc = api.view(scene)
    if not doc.get('internal_lines') or pending(context):
        return False
    if role == '3D':
        from . import spatial_inspect

        if spatial_inspect.active(context):
            return False
    hit = _hit(context, role, doc, pixel)
    if hit is None:
        return False
    _select(context, doc, hit)
    return True



def _move_point(record, index, xy):
    point = record['points'][index]
    delta = snapping.subtract(xy, _xy(point))
    point['x'], point['y'] = xy
    edges = record['edges']
    for adjacent, handle in ((index, 'c1'), (index - 1, 'c2')):
        if record['closed'] or 0 <= adjacent < len(edges):
            edge = edges[adjacent]
            if edge['kind'] == 'CUBIC':
                edge[handle] = list(snapping.add(edge[handle], delta))


def _point_index(line, identifier):
    return next((i for i, point in enumerate(line['points']) if point['id'] == identifier), None)


def _edge_index(line, identifier):
    return next((i for i, edge in enumerate(line['edges']) if edge['id'] == identifier), None)


def _remove_point(record, index):
    points, edges = record['points'], record['edges']
    if not record['closed'] and index in (0, len(points) - 1):
        edges.pop(0 if index == 0 else -1)
    else:
        previous, outgoing = edges[index - 1], edges[index]
        if previous['kind'] == 'CUBIC' or outgoing['kind'] == 'CUBIC':
            a, b = _xy(points[index - 1]), _xy(points[(index + 1) % len(points)])
            replacement = dict(id=previous['id'], kind='CUBIC',
                               c1=previous.get('c1', list(snapping.add(a, snapping.scale(snapping.subtract(b, a), 1. / 3.)))),
                               c2=outgoing.get('c2', list(snapping.add(a, snapping.scale(snapping.subtract(b, a), 2. / 3.)))))
        else:
            replacement = dict(id=previous['id'], kind='LINE')
        edges[index - 1] = replacement
        edges.pop(index)
    points.pop(index)


def _editable_record(context, doc):
    state = _state(context.scene)
    evaluated = _line(doc, state.line)
    if evaluated is None or not _editing(context, evaluated['piece']):
        raise ValueError('请在左窗选择未锁定的片内线，并暂停模拟。')
    if state.repair is not None:
        if state.repair_revision != doc['revision']:
            raise ValueError('纸样已变更，请先取消这次修复，再重新选择片内线。')
        return deepcopy(state.repair), _evaluate(doc, state.repair)
    return _source(context.scene, state.line), evaluated


def _nearest_t(line, index, xy):
    curve = geometry._curve(line, index)
    if line['edges'][index]['kind'] == 'LINE':
        return snapping.nearest_on_segment(xy, curve.a, curve.b)[1]
    count = 40
    params = [i / count for i in range(count + 1)]
    samples = [curve.point(t) for t in params]
    def distance_on(a, b):
        return snapping.distance(xy, snapping.nearest_on_segment(xy, a, b)[0])
    first = min(range(count), key=lambda i: distance_on(samples[i], samples[i + 1]))
    lo, hi = max(0., params[first] - 1. / count), min(1., params[first + 1] + 1. / count)
    for _ in range(28):
        a, b = (2. * lo + hi) / 3., (lo + 2. * hi) / 3.
        if snapping.distance(xy, curve.point(a)) < snapping.distance(xy, curve.point(b)):
            hi = b
        else:
            lo = a
    return (lo + hi) / 2.


def _insert(context, doc, hit, pixel):
    state = _state(context.scene)
    record, evaluated = _editable_record(context, doc)
    eid = hit[2]
    point_id, new_edge = _id('lp'), _id('le')
    xy = _local(context, pixel, doc['pieces'][record['piece']])
    if xy is None:
        return
    t = _nearest_t(evaluated, _edge_index(evaluated, eid), xy)
    if not .001 < t < .999:
        raise ValueError('请在线段两端之间点击补点。')
    candidate = internal_lines.split(record, evaluated, eid, t, point_id, new_edge)
    if _update(context, candidate, doc['revision']) or state.repair is not None:
        state.point, state.edge, state.mode = point_id, '', ''


def _piece_at(context, doc, pixel):
    from . import canvas

    paper = canvas._paper(context.region, context.region_data, pixel)
    if paper is None:
        return None
    active = context.scene.gpw_ui.active_id
    radius = canvas._pick_radius(context.region, context.region_data, pixel, paper)
    _, _, hits = canvas._pick_pieces(context, paper, radius)
    chosen = active if active in hits else next(iter(reversed(hits)), active)
    return doc['pieces'].get(chosen) if chosen and _editing(context, chosen) else None


def _picked_boundary(context, doc, state, pixel):
    line = _line(doc, state.line)
    if line is None:
        return None
    allowed = {(line['piece'], edge['id']) for edge in doc['pieces'][line['piece']]['edges']}
    return seam_ui._pick(context, '2D', pixel, allowed=allowed)


def _position_candidate(scene, edit):
    values = scene.gpw_line_ui
    record = deepcopy(edit.record)
    record['points'][edit.index]['bind'] = dict(side=dict(edit.side, reverse=values.reverse),
                                               distance_mm=values.distance_mm, inset_mm=values.inset_mm)
    return record


def _refresh_position(scene, context=None):
    state = _state(scene)
    edit = state.binding
    if edit is None or not edit.ready:
        return
    values = scene.gpw_line_ui
    if edit.side['reverse'] != values.reverse:
        edit.side = dict(edit.side, reverse=values.reverse)
        edit.ready = False
        values.distance_mm = max(0., edit.length - values.distance_mm)
        edit.ready = True
    doc = api.view(scene)
    if doc['revision'] != edit.revision:
        state.preview = None
        _error(state, '纸样已变更，请取消这次定位后重新选择。')
    else:
        record = _position_candidate(scene, edit)
        evaluated = _evaluate(doc, record)
        state.preview = (record, evaluated) if evaluated['valid'] else None
        if evaluated['valid']:
            _clear_error(state)
        else:
            _error(state, evaluated['message'], evaluated)
    if context is not None:
        _redraw(context)


def _position_prop_changed(self, context):
    _refresh_position(self.id_data, context)


def _set_position(scene, doc, record, index, bind):
    side = seams._bind(doc, bind['side'])
    _, length = seams._resolve(doc, side)
    state = _state(scene)
    edit = BindingDraft(record, index, doc['revision'], side, length)
    state.binding = edit
    state.mode, state.bind_hover = 'POSITION', None
    values = scene.gpw_line_ui
    values.distance_mm, values.inset_mm, values.reverse = bind['distance_mm'], bind['inset_mm'], side['reverse']
    edit.ready = True
    _refresh_position(scene)


def wants_position_shelf(scene):
    state = _states.get(scene.as_pointer())
    return state is not None and state.binding is not None


def show_position_shelf(context):
    window, scene = context.window, context.scene
    area = next((item for item in window.screen.areas if item.type == 'VIEW_3D'
                 and item.spaces.active.region_3d.lock_rotation), None) if window else None
    if area is None:
        return
    edit = _state(scene).binding
    if edit is None:
        return
    region = next((item for item in area.regions if item.type == 'UI'), None)
    if edit.shelf is None:
        edit.shelf = area, area.spaces.active.show_region_ui, getattr(region, 'active_panel_category', '')
    area.spaces.active.show_region_ui = True
    area.tag_redraw()
    attempts = 0

    def activate():
        nonlocal attempts
        attempts += 1
        try:
            if (_state(scene).binding is not edit
                    or not any(item.as_pointer() == area.as_pointer() for item in window.screen.areas)):
                return None
            region = next((item for item in area.regions if item.type == 'UI'), None)
            if region is not None and not region.is_property_readonly('active_panel_category'):
                region.active_panel_category = POSITION_CATEGORY
                area.tag_redraw()
                if region.active_panel_category == POSITION_CATEGORY:
                    edit.shelf_activated = True
                    return None
        except (ReferenceError, TypeError):
            pass
        return .1 if attempts < 5 else None

    bpy.app.timers.register(activate, first_interval=.1)


def _open_position(context, doc, target=None):
    state = _state(context.scene)
    record, _ = _editable_record(context, doc)
    index = _point_index(record, state.point)
    if index is None:
        raise ValueError('请先选中片内线点。')
    stored = record['points'][index].get('bind')
    if target is None:
        if not stored:
            raise ValueError('这个点尚未绑定净边。')
        bind = stored
    else:
        bind = dict(side=target.whole(), distance_mm=target.length - target.mm if target.reverse else target.mm,
                    inset_mm=stored['inset_mm'] if stored else 5.)
    _set_position(context.scene, doc, record, index, bind)
    show_position_shelf(context)
    _redraw(context)


def _close_position(context):
    state = _state(context.scene)
    edit = state.binding
    shelf = edit.shelf if edit is not None else None
    if shelf is not None:
        area, visible, category = shelf
        try:
            region = next((item for item in area.regions if item.type == 'UI'), None)
            current = getattr(region, 'active_panel_category', '')
            owns_category = current == POSITION_CATEGORY or (not edit.shelf_activated and current == category)
            if area.spaces.active.show_region_ui and region is not None and owns_category:
                if not visible:
                    area.spaces.active.show_region_ui = False
                elif category and category != POSITION_CATEGORY and not region.is_property_readonly('active_panel_category'):
                    region.active_panel_category = category
        except (AttributeError, ReferenceError, TypeError):
            pass
    state.binding, state.preview, state.bind_hover, state.mode = None, None, None, ''
    _clear_error(state)
    _redraw(context)


def _confirm_position(context):
    scene = context.scene
    state = _state(scene)
    edit = state.binding
    if edit is None or not _can_write(context, edit.record['piece']):
        return False
    ok, _ = _publish(context, _position_candidate(scene, edit), edit.revision)
    if ok:
        state.repair, state.repair_revision = None, None
        workspace.clear_session_recovery(scene)
        _close_position(context)
    else:
        _redraw(context)
    return ok


def _binding_paths(context, doc, role):
    state = _state(context.scene)
    line = state.repair or _line(doc, state.line)
    if not line or not workspace.is_visible(context, line['piece'], role):
        return
    index = _point_index(line, state.point)
    bound = line['points'][index].get('bind') if index is not None else None
    choices = [(bound['side'], _ACTIVE)] if bound else []
    if state.binding is not None:
        choices.append((state.binding.side, _BIND_CANDIDATE))
    elif state.bind_hover is not None:
        choices.append((state.bind_hover.whole(), _BIND_CANDIDATE))
    for side, color in choices:
        try:
            paths = internal_line_binding.DirectedEdge(doc, side).paths()
        except (ValueError, KeyError):
            continue
        overlay = dict(piece=side['piece'], paths=paths)
        project = _projector(context, doc, overlay, role)
        yield _screen_paths(context, doc, overlay, role, project), color


def _aim(context, pixel, piece_id, state, event=None, *, draft=None):
    from . import canvas, internal_line_snap

    knots = draft.knots if draft is not None and not draft.closed else ()
    no_snap, force = canvas._guide_modifiers(event) if event is not None else (False, False)
    return internal_line_snap.aim(context, pixel, piece_id, knots=knots,
                                  reference=state.reference if state.aim_piece == piece_id else None,
                                  no_snap=no_snap, force=force)


def _draft_piece(context, doc, state, pixel):
    if state.draft is not None:
        return doc['pieces'].get(state.draft.piece)
    if state.reference is not None and state.aim_piece in doc['pieces']:
        return doc['pieces'][state.aim_piece]
    return _piece_at(context, doc, pixel)


def _begin_draft(context, doc, pixel, event):
    state = _state(context.scene)
    draft = state.draft
    if draft is None:
        piece = _draft_piece(context, doc, state, pixel)
        if piece is None or not _editing(context, piece['id']):
            raise ValueError('先选一片未锁定的裁片，再在片内落下第一点。')
        workspace.request_selection(context, piece['id'])
        names = {line['name'] for line in doc['internal_lines'].values() if line['piece'] == piece['id']}
        number = 1
        while f'片内线 {number}' in names:
            number += 1
        draft = Draft(_id('line'), piece['id'], f'片内线 {number}', doc['revision'])
        state.draft = draft
    piece = doc['pieces'][draft.piece]
    press = _local(context, pixel, piece)
    aim = _aim(context, pixel, draft.piece, state, event, draft=draft)
    if press is None or aim is None:
        return None
    marks = [(snapping.distance(pixel, at), index) for index, knot in enumerate(draft.knots)
             if (at := _paper_pixel(context, piece, knot.point)) is not None]
    gap, index = min(marks, default=(float('inf'), -1))
    if gap > 9.:
        index = -1
    close = aim.target is not None and aim.target.kind == 'CLOSE'
    if close:
        index = 0
    if draft.closed and index < 0:
        raise ValueError('这条草稿已经闭合。拖动已有点修正，再按 Enter 提交。')
    state.aim, state.aim_piece = aim, draft.piece
    origin = draft.knots[index].point if index >= 0 else aim.xy
    return {'kind': 'DRAFT', 'draft': draft, 'pixel': pixel, 'xy': press, 'origin': origin,
            'landing': aim.xy, 'index': index, 'close': close, 'original': _snapshot(draft), 'piece': draft.piece}


def _begin_edit(context, doc, hit, pixel):
    identifier, kind, component, handle = hit
    if kind not in {'POINT', 'HANDLE', 'EDGE'}:
        return None
    record, evaluated = _editable_record(context, doc)
    xy = _local(context, pixel, doc['pieces'][record['piece']])
    if xy is None:
        return None
    index = _point_index(record, component) if kind == 'POINT' else _edge_index(record, component)
    if kind == 'POINT':
        origin = _xy(evaluated['points'][index])
        exclude = component
    elif kind == 'HANDLE':
        origin = evaluated['edges'][index][handle]
        adjacent = index if handle == 'c1' else (index + 1) % len(evaluated['points'])
        exclude = evaluated['points'][adjacent]['id']
    else:
        origin = geometry.point_at(evaluated, index, _nearest_t(evaluated, index, xy))
        exclude = None
    drag = dict(kind=kind, index=index, handle=handle, record=record, evaluated=evaluated, bindings={},
                piece=evaluated['piece'], pixel=pixel, xy=xy, origin=origin,
                exclude=exclude, revision=doc['revision'])
    scene = context.scene
    if not api.is_edit_locked(scene):
        api.set_edit_lock(scene, True)
        token = object()
        _state(scene).temporary_lock = token
        drag['temporary_lock'] = scene, token
    return drag


def start_selection(context, event, pixel):
    role = workspace.role(context)
    if event.shift or event.ctrl or event.oskey:
        return None, None
    if role != '2D':
        return ({'FINISHED'}, None) if quick_select(context, event, pixel) else (None, None)
    scene = context.scene
    doc, state = api.view(scene), _state(scene)
    if not doc.get('internal_lines'):
        return None, None
    hit = _hit(context, role, doc, pixel)
    if hit is None:
        return None, None
    if pending(context) and (state.repair is None or hit[0] != state.line):
        return {'FINISHED'}, None
    _select(context, doc, hit)
    if not _editing(context, _line(doc, hit[0])['piece']):
        return {'FINISHED'}, None
    try:
        drag = _begin_edit(context, doc, hit, pixel)
    except (ValueError, KeyError) as exc:
        _error(state, str(exc))
        _redraw(context)
        return {'FINISHED'}, None
    return _track_drag(context, drag) if drag is not None else ({'FINISHED'}, None)


def start(context, event, pixel):
    scene, role = context.scene, workspace.role(context)
    doc, state = api.view(scene), _state(scene)
    drawing = role == '2D' and state.mode == 'DRAW'
    if event.ctrl or event.oskey or (not drawing and event.shift) or (event.alt and (role != '2D' or state.mode not in {'', 'DRAW'})):
        return {'PASS_THROUGH'}, None
    if role == '3D' or not _editing(context):
        quick_select(context, event, pixel)
        return {'FINISHED'}, None
    try:
        if state.mode == 'DRAW':
            if state.choose_draft_exit:
                return {'FINISHED'}, None
            drag = _begin_draft(context, doc, pixel, event)
        elif state.mode == 'BIND':
            target = _picked_boundary(context, doc, state, pixel)
            if target is None:
                raise ValueError('请在同一片裁片的净边上点击。')
            drag = dict(kind='BIND', piece=target.piece, pixel=pixel, target=target)
        elif state.mode == 'POSITION':
            return {'FINISHED'}, None
        else:
            hit = _hit(context, '2D', doc, pixel, state.mode == 'INSERT')
            if state.mode == 'INSERT':
                if hit is None:
                    raise ValueError('请在线段两端之间点击补点。')
                _insert(context, doc, hit, pixel)
                return {'FINISHED'}, None
            if hit is None:
                return {'FINISHED'}, None
            if state.repair is not None and hit[0] != state.line:
                raise ValueError('请先修好当前片内线，或按 Esc 放弃本次修复。')
            _select(context, doc, hit)
            drag = _begin_edit(context, doc, hit, pixel)
    except (ValueError, KeyError) as exc:
        _error(state, str(exc))
        _redraw(context)
        return {'FINISHED'}, None
    return _track_drag(context, drag) if drag is not None else ({'FINISHED'}, None)


def _update_draft(drag, delta, moved, released):
    draft, index = drag['draft'], drag['index']
    knots, closed = drag['original']
    delay_close = drag['close'] and not closed and not moved and released
    if released and (index < 0 or moved or delay_close):
        draft.knots, draft.closed = knots[:], closed
        _checkpoint(draft)
    draft.knots, draft.closed = knots[:], closed or delay_close
    if index < 0:
        draft.knots.append(gestures.Knot(drag['landing'], handle=delta))
    elif moved:
        knot = knots[index]
        draft.knots[index] = gestures.Knot(snapping.add(knot.point, delta), handle=knot.handle)
    return delay_close


def _move_edit(doc, drag, delta):
    record, evaluated = deepcopy(drag['record']), drag['evaluated']
    index = drag['index']
    if drag['kind'] == 'HANDLE':
        handle = drag['handle']
        record['edges'][index][handle] = list(snapping.add(record['edges'][index][handle], delta))
        return record
    indices = (index,) if drag['kind'] == 'POINT' else range(len(record['points']))
    for i in indices:
        point = record['points'][i]
        target = snapping.add(_xy(evaluated['points'][i]), delta)
        if point.get('bind'):
            edges = drag['bindings']
            if i not in edges:
                edges[i] = internal_line_binding.DirectedEdge(doc, point['bind']['side'])
            point['bind'] = edges[i].locate(target, point['bind'])
        else:
            _move_point(record, i, target)
    return record


def _drag_delta(context, event, pixel, state, drag, xy):
    from . import canvas, internal_line_snap

    no_snap, force = canvas._guide_modifiers(event)
    origin = drag['origin']
    raw_delta = snapping.subtract(xy, drag['xy'])
    if drag['kind'] == 'EDGE':
        points = [origin, *(_xy(point) for point in drag['evaluated']['points'])]
        result = internal_line_snap.translate(context, pixel, drag['piece'], grabbed=drag['xy'], points=points,
                                              exclude_line=drag['record']['id'], no_snap=no_snap, force=force)
        state.drag_aim = result.aim if result is not None else None
        return result.delta if result is not None else raw_delta
    draft = drag.get('draft')
    record = drag.get('record')
    aim = internal_line_snap.aim(context, pixel, drag['piece'], knots=drag['original'][0] if draft else (),
                                reference=state.reference if draft else None, no_snap=no_snap, force=force,
                                operation_xy=snapping.add(origin, raw_delta), origin=origin,
                                exclude_line=record['id'] if record else None, exclude_point=drag.get('exclude'),
                                exclude_knot=drag['index'] if draft and drag['index'] >= 0 else None)
    state.drag_aim = aim
    return snapping.subtract(aim.xy, origin) if aim is not None else raw_delta


def modal(context, event, pixel, inside, drag):
    from . import canvas

    scene = context.scene
    state, doc = _state(scene), api.view(scene)
    draft = drag.get('draft')
    edit = drag['kind'] in {'POINT', 'EDGE', 'HANDLE'}
    tools = {TOOL, 'SELECT', 'SELECT_PICK'} if edit else {TOOL}
    # The mouse release may go to another window after Blender loses focus.
    cancelled_by_input = event.type in {'ESC', 'WINDOW_DEACTIVATE'}
    cancelled = (state.drag is not drag or scene.gpw_ui.tool not in tools or not _editing(context, drag['piece'])
                 or cancelled_by_input or drag['piece'] not in doc['pieces'])
    released = event.type == 'LEFTMOUSE' and event.value == 'RELEASE'
    if cancelled or (released and not inside):
        if draft is not None:
            draft.knots, draft.closed = drag['original']
        if edit and event.type == 'ESC':
            _clear_error(state)
        end_drag(drag)
        _redraw(context)
        return {'CANCELLED'}
    if not released and (event.type not in canvas._GUIDE_EVENTS or not inside):
        if not inside and state.drag_aim is not None:
            state.drag_aim = None
            _redraw(context)
        return {'PASS_THROUGH'}
    moved = drag['moved'] = (drag.get('moved', False) or snapping.distance(pixel, drag['pixel']) >= _DRAG)
    if drag['kind'] == 'BIND':
        if not released:
            return {'RUNNING_MODAL'}
        end_drag(drag)
        if not moved:
            try:
                _open_position(context, doc, drag['target'])
            except (ValueError, KeyError) as exc:
                _error(state, str(exc))
                _redraw(context)
        return {'FINISHED'}
    xy = _local(context, pixel, doc['pieces'][drag['piece']])
    if draft is not None and xy is not None:
        delta = _drag_delta(context, event, pixel, state, drag, xy) if moved else (0., 0.)
        close = _update_draft(drag, delta, moved, released)
        if released:
            _clear_error(state)
            if close or draft.invalid:
                finish(context)
    elif edit and moved and xy is not None:
        try:
            if doc['revision'] != drag['revision']:
                raise ValueError('纸样已变更，请重新开始拖动。')
            delta = _drag_delta(context, event, pixel, state, drag, xy)
            if snapping.distance(delta, (0., 0.)) <= 1e-9:
                state.preview = None
                _clear_error(state)
            else:
                record = _move_edit(doc, drag, delta)
                if released:
                    _update(context, record, drag['revision'])
                else:
                    evaluated = _evaluate(doc, record)
                    state.preview = (record, evaluated) if evaluated['valid'] else None
                    if evaluated['valid']:
                        _clear_error(state)
                    else:
                        _error(state, evaluated['message'], evaluated)
        except (ValueError, KeyError) as exc:
            state.preview = None
            issue = getattr(exc, 'issue_xy', None)
            _error(state, str(exc), {'piece': drag['piece'], 'issue_xy': issue} if issue is not None else None)
    if released:
        end_drag(drag)
    _redraw(context)
    return {'FINISHED'} if released else {'RUNNING_MODAL'}


def observe(context, pixel, inside, event=None):
    scene = context.scene
    state, doc = _state(scene), api.view(scene)
    if state.drag is not None:
        return
    if state.mode == 'BIND':
        hover = _picked_boundary(context, doc, state, pixel) if inside else None
        if hover != state.bind_hover:
            state.bind_hover = hover
            _redraw(context)
        return
    if state.mode != 'DRAW' or state.choose_draft_exit:
        return
    draft = state.draft
    piece = _draft_piece(context, doc, state, pixel) if inside else None
    piece_id = piece['id'] if piece is not None else ''
    if piece_id and piece_id != state.aim_piece:
        state.reference = None
    aim = _aim(context, pixel, piece_id, state, event, draft=draft) if inside and piece_id else None
    if aim != state.aim or (piece_id and piece_id != state.aim_piece):
        state.aim = aim
        if piece_id:
            state.aim_piece = piece_id
        state.cursor = aim.xy if aim is not None else None
        _redraw(context)


def key(context, event):
    state = _state(context.scene)
    if event.type in {'RET', 'NUMPAD_ENTER'} and pending(context):
        finish(context)
    elif event.type == 'ESC' and state.binding is not None:
        _close_position(context)
    elif event.type == 'ESC' and (state.mode or pending(context)):
        cancel(context)
    elif event.type == 'G' and state.mode == 'DRAW' and not state.choose_draft_exit:
        from . import canvas, internal_line_snap

        pixel = canvas._mouse(event, context.region)
        draft = state.draft
        active = context.scene.gpw_ui.active_id
        known = api.view(context.scene)['pieces']
        piece_id = draft.piece if draft is not None else active if active in known else state.aim_piece
        if not piece_id:
            return True
        if piece_id != state.aim_piece:
            state.reference = None
        state.aim_piece = piece_id
        knots = draft.knots if draft is not None and not draft.closed else ()
        state.reference = internal_line_snap.pin(context, pixel, piece_id, knots=knots, reference=state.reference)
        observe(context, pixel, True, event)
        _redraw(context)
    else:
        return False
    return True


def _fill(box, color, margin=0.):
    from . import canvas

    x0, y0, x1, y1 = box
    a, b = (x0 - margin, y0 - margin, 0.), (x1 + margin, y0 - margin, 0.)
    c, d = (x1 + margin, y1 + margin, 0.), (x0 - margin, y1 + margin, 0.)
    canvas._paint(canvas._batch('TRIS', (a, b, c, a, c, d)), color)


def _path_lines(paths, color, heavy=False):
    lines = [(a, b) for path in paths for (a, _), (b, _) in zip(path, path[1:]) if a is not None and b is not None]
    if lines:
        placement_view._screen_lines(lines, _INK, 6.3 if heavy else 4.8)
        placement_view._screen_lines(lines, color, 3.4 if heavy else 2.)


def _draw_warning(at, clear):
    if at is None or not clear(at):
        return
    x, y = at
    segments = (((x - 8., y - 8.), (x + 8., y + 8.)), ((x - 8., y + 8.), (x + 8., y - 8.)))
    placement_view._screen_ring(at, 12., _INK, 5.)
    placement_view._screen_ring(at, 12., _BAD, 2.5)
    placement_view._screen_lines(segments, _INK, 5.)
    placement_view._screen_lines(segments, _BAD, 2.5)


def _draw_marks(glyph, state, clear, color):
    lines = [(a, b) for _, _, a, b in glyph.handles if a is not None and b is not None and clear(b)]
    if lines:
        placement_view._screen_lines(lines, _INK, 3.7)
        placement_view._screen_lines(lines, _DRAFT, 1.3)
    for eid, _, _, at in glyph.handles:
        if at is not None and clear(at):
            size = 4. if eid == state.edge else 3.
            _fill((at[0] - size, at[1] - size, at[0] + size, at[1] + size), _DRAFT, .5)
    for point, at, _ in glyph.points:
        if at is None or not clear(at):
            continue
        selected = glyph.active and point['id'] == state.point
        if point.get('bind'):
            size = 4.5 if selected else 3.2
            box = at[0] - size, at[1] - size, at[0] + size, at[1] + size
            _fill(box, _INK, 2.)
            _fill(box, _LIGHT if selected else color)
        else:
            placement_view._screen_disk(at, 7. if selected else 4.5, _INK)
            placement_view._screen_disk(at, 4.5 if selected else 2.6, _LIGHT if selected else color)


def _draw_one(glyph, state, clear, label):
    color = _ACTIVE if glyph.active else _NORMAL if glyph.line['valid'] else _BAD
    _path_lines(glyph.paths, color, glyph.active)
    _draw_marks(glyph, state, clear, color)
    if glyph.caption is None:
        return
    text, position, box = glyph.caption
    _fill(box, _BAD if not glyph.line['valid'] else _INK, 1.5)
    _fill(box, color if glyph.active else _INK)
    label(text, *position, size=_LABEL_SIZE, color=_INK if glyph.active else _LIGHT)


def _paper_line_batches(glyphs, clear):
    """Prepare the ordinary, valid lines together while keeping active/invalid lines on top."""
    segments, positions, colors, captions, foreground = [], [], [], [], []

    def polygon(vertices, color):
        for a, b in zip(vertices[1:-1], vertices[2:]):
            positions.extend((vertices[0], a, b))
            colors.extend((color, color, color))

    def box(x0, y0, x1, y1, color):
        polygon(((x0, y0, 0.), (x1, y0, 0.), (x1, y1, 0.), (x0, y1, 0.)), color)

    def disk(x, y, radius, color):
        polygon(tuple((x + radius * dx, y + radius * dy, 0.) for dx, dy in _DISK), color)

    for glyph in reversed(glyphs):
        if glyph.active or not glyph.line['valid']:
            foreground.append(glyph)
            continue
        segments.extend((x, y, 0.) for path in glyph.paths
                        for (a, _), (b, _) in zip(path, path[1:]) if a is not None and b is not None
                        for x, y in (a, b))
        for point, at, _ in glyph.points:
            if at is None or not clear(at):
                continue
            x, y = at
            if point.get('bind'):
                box(x - 5.2, y - 5.2, x + 5.2, y + 5.2, _INK)
                box(x - 3.2, y - 3.2, x + 3.2, y + 3.2, _NORMAL)
            else:
                disk(x, y, 4.5, _INK)
                disk(x, y, 2.6, _NORMAL)
        if glyph.caption is not None:
            text, position, (x0, y0, x1, y1) = glyph.caption
            box(x0 - 1.5, y0 - 1.5, x1 + 1.5, y1 + 1.5, _INK)
            captions.append((text, position))
    shader = gpu.shader.from_builtin('SMOOTH_COLOR') if positions else None
    marks = batch_for_shader(shader, 'TRIS', {'pos': positions, 'color': colors}) if shader else None
    return placement_view._line_batch('LINES', segments), shader, marks, captions, foreground


def _paper_line_layout(context, doc, state):
    region, space = context.region, context.area.spaces.active
    pane = context.scene.gpw_ui.pane_2d
    view = tuple(value for row in context.region_data.perspective_matrix for value in row)
    buttons = tuple(bounds for _, _, bounds in workspace._toolbar_rows(context))
    sidebar = tuple((item.x, item.y, item.width, item.height)
                    for item in context.area.regions if item.type == 'UI')
    signature = (region.x, region.y, region.width, region.height, view, buttons,
                 space.show_region_ui, sidebar, pane.hidden, pane.solo,
                 state.line, state.point, state.edge, state.issue, state.issue_piece,
                 bool(getattr(context.scene.gpw_ui, 'show_notch_labels', False)),
                 context.scene.gpw_ui.tool == TOOL)
    key = context.scene.session_uid, region.as_pointer()
    cached = _paper_line_draw_cache.get(key)
    if cached is None or cached[0] is not doc or cached[1] != signature:
        glyphs, clear = _glyphs(context, '2D', doc)
        cached = doc, signature, _paper_line_batches(glyphs, clear)
        if key not in _paper_line_draw_cache and len(_paper_line_draw_cache) >= 8:
            del _paper_line_draw_cache[next(iter(_paper_line_draw_cache))]
        _paper_line_draw_cache[key] = cached
    return cached[2]


def _draw_draft(context, doc, state, clear):
    draft = state.draft
    if draft is None or not draft.knots or draft.piece not in doc['pieces']:
        return
    piece = doc['pieces'][draft.piece]
    cursor = state.cursor if not draft.closed else None
    line = _draft_record(draft, cursor)
    project = _projector(context, doc, line, '2D')
    paths = [[project(xy) for xy in geometry.sample_edge(line, i)] for i in range(len(line['edges']))]
    _path_lines(paths, _DRAFT if not draft.invalid else _BAD)
    for i, knot in enumerate(draft.knots):
        at, _ = project(knot.point)
        if at is not None and clear(at):
            placement_view._screen_disk(at, 6.4 if i == 0 else 4.6, _INK)
            placement_view._screen_disk(at, 3.6 if i == 0 else 2.5, _DRAFT)
            if i == 0 and len(draft.knots) >= 3:
                placement_view._screen_ring(at, 8.7, _DRAFT, 2.)


def _reference_name(doc, target):
    source, identifier = target.key
    if source == 'draft':
        return f'草稿第 {identifier + 1} 点'
    if source == 'origin':
        return '拖动起点'
    if source[0] == 'outline':
        piece = doc['pieces'].get(source[1])
        name = piece['name'] + '净样' if piece else '净样'
        index = _point_index(piece, identifier) if piece else None
    else:
        line = _line(doc, source[1])
        name = line['name'] if line else '片内线'
        index = _point_index(line, identifier) if line else None
    return f'{name}第 {index + 1} 点' if index is not None else f'{name}点'


def _draw_aim(context, doc, piece_id, aim, clear, label):
    piece = doc['pieces'].get(piece_id)
    if aim is None or piece is None:
        return
    at = _paper_pixel(context, piece, aim.xy)
    if at is None or not clear(at):
        return
    guides = aim.alignment.guides if aim.alignment is not None else ()
    strokes, captions, origins = [], [], set()
    directions = {'H': '水平', 'V': '垂直', '+45': '+45°', '-45': '−45°'}
    for i, guide in enumerate(guides):
        origin = _paper_pixel(context, piece, guide.origin.point)
        if origin is None:
            continue
        origins.add(origin)
        if snapping.distance(origin, at) > 2.:
            strokes.append((origin, at))
        midpoint = snapping.scale(snapping.add(origin, at), .5)
        x, y = midpoint if clear(midpoint) else at
        text = f'{directions.get(guide.axis, guide.axis)} · {_reference_name(doc, guide.origin)}'
        captions.append((text, x + 8., y + 7. + 17. * i))
    if strokes:
        placement_view._screen_lines(strokes, _INK, 3.8)
        placement_view._screen_lines(strokes, _BIND_CANDIDATE, 1.6)
    if aim.reference is not None:
        fixed = _paper_pixel(context, piece, aim.reference.point)
        if fixed is not None and clear(fixed):
            origins.add(fixed)
            captions.append((f'固定参考 · {_reference_name(doc, aim.reference)}', fixed[0] + 11., fixed[1] + 8.))
    if (aim.target is not None and aim.target.kind in {'POINT', 'CLOSE'}
            and all(guide.origin.key != aim.target.key for guide in guides)):
        cue = '闭合' if aim.target.kind == 'CLOSE' else '捕捉'
        captions.append((f'{cue} · {_reference_name(doc, aim.target)}', at[0] + 11., at[1] + 8. + 17. * len(guides)))
    for origin in origins:
        if clear(origin):
            placement_view._screen_ring(origin, 8., _INK, 4.5)
            placement_view._screen_ring(origin, 8., _BIND_CANDIDATE, 2.)
    radius = 7. if aim.target is not None else 4.2
    color = _ACTIVE if aim.target is not None else _DRAFT
    placement_view._screen_ring(at, radius, _INK, 4.)
    placement_view._screen_ring(at, radius, color, 1.6)
    for text, x, y in captions:
        limit = placement_view.overlay_width(context, context.region, y)
        label(text, x, y, size=12, color=_DRAFT, background=True, limit=limit)


def _guidance(state):
    if state.mode == 'INSERT':
        return '在选中线段上点补点位置 · Esc 退出'
    if state.mode == 'BIND':
        return '在同片净边上点定位 · 可选择从另一端起算'
    if state.mode == 'POSITION':
        return '侧栏数值即时预览 · Enter 确认 · Esc 取消'
    if state.mode == 'DRAW':
        if state.choose_draft_exit:
            return '草稿未提交 · 点完成或放弃 · 再点新画继续'
        return '点击落点 · 自动对齐点 · Alt 暂停吸附 · Enter 开线 · 回首点闭合 · G 定参考'
    return '点线、点或名称可选 · 拖线身或控制点 · 用新画片内线起笔'


def draw(context, role, label):
    state, doc = _state(context.scene), api.view(context.scene)
    editing = role == '2D' and context.scene.gpw_ui.tool == TOOL
    if not doc.get('internal_lines') and not editing:
        return
    surface_paper = (role == '2D' and context.scene.gpw_ui.tool == 'SURFACE_PEN'
                     and state.preview is None and state.repair is None)
    if surface_paper:
        segments, shader, marks, captions, foreground = _paper_line_layout(context, doc, state)
        clear = _clear_area(context, role)
    else:
        glyphs, clear = _glyphs(context, role, doc)
        foreground = reversed(glyphs)
    for paths, color in _binding_paths(context, doc, role):
        _path_lines(paths, color, True)
    if surface_paper:
        placement_view._stroke(segments, _INK, 4.8)
        placement_view._stroke(segments, _NORMAL, 2.)
        if marks is not None:
            shader.bind()
            marks.draw(shader)
        for text, position in captions:
            label(text, *position, size=_LABEL_SIZE, color=_LIGHT)
    for glyph in foreground:
        _draw_one(glyph, state, clear, label)
    if editing:
        _draw_draft(context, doc, state, clear)
    if role == '2D':
        if state.drag is not None and state.drag_aim is not None:
            _draw_aim(context, doc, state.drag['piece'], state.drag_aim, clear, label)
        elif editing and state.mode == 'DRAW' and (state.drag is None or not state.drag.get('moved')):
            _draw_aim(context, doc, state.aim_piece, state.aim, clear, label)
    for at in _warning_positions(context, role, doc):
        _draw_warning(at, clear)
    if not editing and not (role == '2D' and state.error):
        return
    label(state.error or _guidance(state), 12, 12, color=_BAD if state.error else _DRAFT,
          background=True, limit=context.region.width)


def rows(context):
    state = _state(context.scene)
    result = [(NEW, '新画片内线'), (PANEL, '片内线清单')]
    if state.binding is not None:
        result.extend(((DONE, '确认定位'), (DISCARD, '取消定位')))
    elif state.draft is not None and state.draft.knots:
        result.extend(((DONE, '完成草稿'), (DISCARD, '放弃草稿')))
    elif state.mode == 'BIND':
        result.append((DISCARD, '取消选边'))
    return result


def shelf_selected(context, mode):
    return mode == NEW and _state(context.scene).mode == 'DRAW'


def dispatch(context, mode, *, pointer=False):
    if mode == PANEL:
        if pointer:
            _panel_presses[context.window.as_pointer()] = context.area.as_pointer()
        else:
            bpy.ops.wm.call_panel(name='GPW_PT_internal_lines', keep_open=False)
        return
    if mode in {NEW, DONE, DISCARD}:
        bpy.ops.gpw.line_action(action={NEW: 'NEW', DONE: 'FINISH', DISCARD: 'CANCEL'}[mode])


def _button(layout, action, text, *, identifier='', icon='NONE', depress=False):
    widget = layout.operator('gpw.line_action', text=text, icon=icon, depress=depress)
    widget.action, widget.identifier = action, identifier


def _details(layout, action, label, icon='NONE'):
    popup = layout.operator('gpw.line_details', text=label, icon=icon)
    popup.action = action


class GPW_LinePosition(bpy.types.PropertyGroup):
    distance_mm: FloatProperty(name='沿净边 (mm)', min=0., precision=3, update=_position_prop_changed,
                               options={'SKIP_SAVE'})
    inset_mm: FloatProperty(name='向内偏距 (mm)', min=0., precision=3, update=_position_prop_changed,
                            options={'SKIP_SAVE'})
    reverse: BoolProperty(name='从净边另一端起算', update=_position_prop_changed, options={'SKIP_SAVE'})


class GPW_OT_line_details(bpy.types.Operator):
    bl_idname = 'gpw.line_details'
    bl_label = '片内线参数'
    bl_description = '修改选中片内线的名称、沿净边距离或内缩定位参数'
    bl_options = {'INTERNAL'}

    action: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    name: StringProperty(name='名称', options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return context.scene is not None and _editing(context)

    def invoke(self, context, event):
        doc = api.view(context.scene)
        try:
            if self.action != 'RENAME':
                workspace.set_tool(context, TOOL)
                if context.scene.gpw_ui.tool != TOOL:
                    return {'CANCELLED'}
                _open_position(context, doc)
                return {'FINISHED'}
            self.record, _ = _editable_record(context, doc)
            self.revision = doc['revision']
            self.name = self.record['name']
        except (KeyError, ValueError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self, width=330, confirm_text='改名')

    def draw(self, context):
        self.layout.prop(self, 'name')

    def execute(self, context):
        state, doc = _state(context.scene), api.view(context.scene)
        if not hasattr(self, 'record') or not _editing(context, self.record['piece']) or self.revision != doc['revision']:
            return {'CANCELLED'}
        if not self.name.strip():
            self.report({'WARNING'}, '请输入片内线名称。')
            return {'CANCELLED'}
        record = dict(self.record, name=self.name.strip())
        if not _update(context, record, self.revision):
            if state.error:
                self.report({'WARNING'}, state.error)
            return {'CANCELLED'}
        state.mode = ''
        return {'FINISHED'}


class GPW_OT_line_action(bpy.types.Operator):
    bl_idname = 'gpw.line_action'
    bl_label = '片内线操作'
    bl_description = '在裁片内部新建、选择、沿边定位或删除结构线与明线'
    bl_options = {'INTERNAL'}

    action: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    identifier: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return workspace.role(context) is not None

    def invoke(self, context, event):
        if self.action == 'DELETE_LINE':
            return context.window_manager.invoke_confirm(self, event)
        return self.execute(context)

    def execute(self, context):
        state, doc = _state(context.scene), api.view(context.scene)
        if self.action == 'PANEL':
            dispatch(context, PANEL)
            return {'FINISHED'}
        if self.action == 'SELECT':
            target = _line(doc, self.identifier)
            if (pending(context) or target is None or not workspace.is_visible(context, target['piece'])
                    or workspace.is_locked(context, target['piece'])):
                return {'CANCELLED'}
            _select(context, doc, (self.identifier, 'NAME', '', ''))
            return {'FINISHED'}
        if not _editing(context):
            return {'CANCELLED'}
        try:
            self._edit(context, doc, state)
        except (KeyError, ValueError, RuntimeError) as exc:
            _error(state, str(exc))
            self.report({'WARNING'}, str(exc))
            _redraw(context)
            return {'CANCELLED'}
        _redraw(context)
        return {'FINISHED'}

    def _edit(self, context, doc, state):
        action = self.action
        if action == 'TOOL':
            workspace.set_tool(context, TOOL)
            return
        if action == 'NEW':
            if state.mode == 'DRAW':
                if state.draft is not None and state.draft.knots:
                    state.choose_draft_exit = not state.choose_draft_exit
                    state.aim, state.cursor = None, None
                else:
                    cancel(context)
            elif pending(context):
                raise ValueError('请先完成或取消手里的片内线。')
            else:
                workspace.set_tool(context, TOOL)
                if context.scene.gpw_ui.tool == TOOL:
                    state.mode = 'DRAW'
            return
        if action == 'FINISH':
            finish(context)
            return
        if action == 'CANCEL':
            if state.binding is not None:
                _close_position(context)
            else:
                cancel(context)
            return
        if action == 'BACK':
            history(context, False)
            return
        if state.draft is not None and state.draft.knots:
            raise ValueError('先完成或放弃新画的片内线。')
        workspace.set_tool(context, TOOL)
        if context.scene.gpw_ui.tool != TOOL:
            return
        record, evaluated = _editable_record(context, doc)
        index = _point_index(record, state.point)
        if action == 'DELETE_LINE':
            _commit(context, {'op': 'remove', 'id': state.line}, doc['revision'])
            state.line, state.point, state.edge = '', '', ''
            cancel(context)
        elif action == 'INSERT':
            state.mode = 'INSERT'
            _clear_error(state)
        elif index is None:
            raise ValueError('请先选择一个片内线点。')
        elif action == 'BIND':
            state.mode, state.bind_hover = 'BIND', None
            _clear_error(state)
        elif action == 'UNBIND':
            _move_point(record, index, _xy(evaluated['points'][index]))
            record['points'][index].pop('bind', None)
            _update(context, record, doc['revision'])
        elif action == 'DELETE_POINT':
            if len(record['points']) <= (3 if record['closed'] else 2):
                raise ValueError('已到最少点数。需要移除整条时，请用删除片内线。')
            _remove_point(record, index)
            if _update(context, record, doc['revision']) or state.repair is not None:
                state.point, state.edge = '', ''


class GPW_OT_line_panel_release(bpy.types.Operator):
    bl_idname = 'gpw.line_panel_release'
    bl_label = '打开片内线清单'
    bl_description = '松开鼠标后弹出当前工程的片内线清单面板'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return (workspace.role(context) is not None and context.region is not None
                and context.region.type == 'WINDOW')

    def invoke(self, context, event):
        area = _panel_presses.pop(context.window.as_pointer(), None)
        if area != context.area.as_pointer():
            return {'PASS_THROUGH'}
        x, y = event.mouse_x - context.region.x, event.mouse_y - context.region.y
        for mode, _, (left, bottom, width, height) in workspace._toolbar_rows(context):
            if mode == PANEL and left <= x < left + width and bottom <= y < bottom + height:
                dispatch(context, PANEL)
                return {'FINISHED'}
        return {'PASS_THROUGH'}


class GPW_PT_internal_lines(bpy.types.Panel):
    bl_idname = 'GPW_PT_internal_lines'
    bl_label = '片内线'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = '服装打板'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        if workspace.role(context) is None:
            return False
        return context.scene.gpw_ui.tool == TOOL or pending(context)

    def draw(self, context):
        layout, role = self.layout, workspace.role(context)
        layout.operator_context = 'INVOKE_DEFAULT'
        doc, state = api.view(context.scene), _state(context.scene)
        available = _editing(context)
        if role == '2D' and state.binding is not None:
            _position_panel(layout, context)
            return
        if role == '2D':
            row = layout.row(align=True)
            row.enabled = available
            _button(row, 'TOOL', '片内线工具', depress=context.scene.gpw_ui.tool == TOOL)
            _button(row, 'NEW', '新画', icon='ADD', depress=state.mode == 'DRAW')
            if pending(context):
                row = layout.row(align=True)
                row.enabled = available
                _button(row, 'FINISH', '完成', icon='CHECKMARK')
                _button(row, 'CANCEL', '放弃', icon='X')
                if state.draft is not None:
                    _button(row, 'BACK', '撤回一步', icon='LOOP_BACK')
        lines = [line for line in doc.get('internal_lines', {}).values()
                 if workspace.is_visible(context, line['piece'], role)]
        for line in lines:
            row = layout.row()
            row.enabled = not workspace.is_locked(context, line['piece'], role) and not pending(context)
            _button(row, 'SELECT', line['name'], identifier=line['id'],
                    icon='CURVE_DATA' if line['valid'] else 'ERROR', depress=state.line == line['id'])
        selected = _line(doc, state.line)
        if state.error and role == '2D':
            layout.label(text=state.error, icon='ERROR')
        if selected is None or selected not in lines:
            return
        if selected['message']:
            layout.label(text=selected['message'], icon='ERROR')
        opened = '闭合' if selected['closed'] else '开放'
        layout.label(text=f'{opened} · {len(selected["points"])} 点 · {selected["length_mm"]:.3f} mm')
        if role != '2D':
            return
        from . import cut_ui

        cut_ui.entry_controls(layout, context, selected)
        col = layout.column()
        col.enabled = available and (state.draft is None or not state.draft.knots) and _editing(context, selected['piece'])
        row = col.row(align=True)
        _details(row, 'RENAME', '改名')
        _button(row, 'INSERT', '插入点', depress=state.mode == 'INSERT')
        _button(col, 'DELETE_LINE', '删除片内线', icon='TRASH')
        line = state.repair or selected
        index = _point_index(line, state.point)
        if index is None:
            return
        row = col.row(align=True)
        _button(row, 'BIND', '改选净边' if line['points'][index].get('bind') else '沿净边定位',
                depress=state.mode == 'BIND')
        _button(row, 'DELETE_POINT', '删除选点', icon='X')
        if line['points'][index].get('bind'):
            row = col.row(align=True)
            _details(row, 'BIND_PARAMS', '调整定位')
            _button(row, 'UNBIND', '解绑')


def _position_panel(layout, context):
    state = _state(context.scene)
    edit = state.binding
    if edit is None:
        return
    doc = api.view(context.scene)
    piece = doc['pieces'].get(edit.side['piece'])
    edge = next((i + 1 for i, row in enumerate(piece['edges']) if row['id'] == edit.side['edge']), None) if piece else None
    layout.label(text=f'净边 {edge or edit.side["edge"]} · 弧长 {edit.length:.3f} mm')
    layout.prop(context.scene.gpw_line_ui, 'reverse')
    layout.prop(context.scene.gpw_line_ui, 'distance_mm')
    layout.prop(context.scene.gpw_line_ui, 'inset_mm')
    if state.error:
        layout.label(text=state.error, icon='ERROR')
    row = layout.row(align=True)
    _button(row, 'FINISH', '确认定位', icon='CHECKMARK')
    _button(row, 'CANCEL', '取消定位', icon='X')


class GPW_PT_line_position(bpy.types.Panel):
    bl_idname = 'GPW_PT_line_position'
    bl_label = '片内线定位'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = POSITION_CATEGORY

    @classmethod
    def poll(cls, context):
        return workspace.role(context) == '2D' and wants_position_shelf(context.scene)

    def draw(self, context):
        _position_panel(self.layout, context)


@persistent
def _clear(*_):
    for scene in bpy.data.scenes:
        state = _states.get(scene.as_pointer())
        if state is not None:
            _release_state_lock(scene, state)
    _states.clear()
    _panel_presses.clear()
    _paper_line_draw_cache.clear()
    internal_surface.clear()
    from . import internal_line_snap

    internal_line_snap.clear()


def register():
    try:
        for cls in (GPW_LinePosition, GPW_OT_line_details, GPW_OT_line_action, GPW_OT_line_panel_release,
                    GPW_PT_internal_lines, GPW_PT_line_position):
            bpy.utils.register_class(cls)
            _registered.append(cls)
        bpy.types.Scene.gpw_line_ui = PointerProperty(type=GPW_LinePosition, options={'SKIP_SAVE'})
        config = bpy.context.window_manager.keyconfigs.addon
        if config is not None:
            keymap = config.keymaps.new(name='3D View', space_type='VIEW_3D')
            item = keymap.keymap_items.new(GPW_OT_line_panel_release.bl_idname, 'LEFTMOUSE', 'RELEASE', head=True)
            _keymaps.append((keymap, item))
        # Unfinished gestures are viewport state. Scene data follows Blender's native undo.
        for hook in (bpy.app.handlers.load_post, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
            hook.append(_clear)
    except Exception:
        unregister()
        raise


def unregister():
    while _keymaps:
        keymap, item = _keymaps.pop()
        keymap.keymap_items.remove(item)
    for hook in (bpy.app.handlers.load_post, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if _clear in hook:
            hook.remove(_clear)
    if hasattr(bpy.types.Scene, 'gpw_line_ui'):
        del bpy.types.Scene.gpw_line_ui
    while _registered:
        bpy.utils.unregister_class(_registered.pop())
    _clear()
