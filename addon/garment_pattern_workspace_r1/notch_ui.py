"""Edit paper notches, pair their correspondence, and inspect segmented seams."""

from dataclasses import dataclass, field
import math
from time import monotonic
from uuid import uuid4

import blf

import bpy
from bpy.app.handlers import persistent
from bpy.props import FloatProperty, IntProperty, StringProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

from . import api, geometry, live_cloth, notches, placement_handles, placement_view, seam_ui, seams, snapping, workspace


TOOL = 'NOTCH'
DETAILS = 'NOTCH_DETAILS'
_BLUE = (.31, .94, 1., 1.)
_GOLD = (1., .78, .32, 1.)
_ERROR = (1., .43, .27, 1.)
_INK = (.035, .055, .075, 1.)
_PAPER_WHITE = (.96, .99, 1., 1.)
_LABEL_SIZE = 12
_states = {}
_presses = {}
_keys = []
_registered = []


@dataclass
class _State:
    mode: str = 'SELECT'
    selected: str = ''
    paired: str = ''
    seam: str = ''
    first: object = None
    chain_a: dict | None = None
    chain_b: dict | None = None
    chain_preview: dict | None = None
    reverse: bool = False
    hover: object = None
    hover_area: int = 0
    pointed: str = ''
    error: str = ''
    choices: dict = field(default_factory=dict)
    preview_key: object = None
    preview: object = None
    last_press: tuple | None = None


@dataclass(frozen=True)
class _Glyph:
    identifier: str
    record: dict
    origin: Vector
    tip: Vector
    depth: float
    status: str
    conflict: bool
    text: str
    caption: tuple | None
    box: tuple | None
    badge: tuple | None


def _state(scene):
    return _states.setdefault(scene.session_uid, _State())


def _redraw(context):
    from . import canvas

    canvas.redraw(context)


def _commit(scene, *actions):
    if live_cloth.state(scene) == 'RUNNING':
        raise ValueError('先按空格暂停，再编辑剪口。')
    return api.commit(scene, {'notch_actions': list(actions)}, actor='ui')


def _finished(state):
    state.mode = 'SELECT'
    state.first = state.chain_a = state.chain_b = state.chain_preview = None
    state.hover = None
    state.pointed = ''
    state.error = ''
    state.last_press = None


def leave(context):
    _finished(_state(context.scene))


def cancel(context):
    state = _state(context.scene)
    if state.mode != 'SELECT':
        _finished(state)
        _redraw(context)
    else:
        workspace.set_tool(context, 'SELECT')
    return True


def rows(scene):
    state = _state(scene)
    result = [(DETAILS, '剪口与分段'), ('NOTCH_PLACE', '放置剪口'), ('NOTCH_PAIR', '两岸配对'),
              ('NOTCH_CHAIN', '连续配缝')]
    if state.mode == 'CHAIN':
        result.append(('NOTCH_DIRECTION', '沿轮廓反向' if state.reverse else '沿轮廓正向'))
        if state.chain_b is not None:
            result.append(('NOTCH_CONFIRM_CHAIN', '确认均分'))
    return result


def dispatch(context, action):
    if action == DETAILS:
        arm_popup(context)
    else:
        bpy.ops.gpw.notch_command(action=action.removeprefix('NOTCH_'))


def shelf_selected(scene, action):
    return action == 'NOTCH_' + _state(scene).mode


def _pairs(document, notch):
    return [key for key, pair in document['notch_pairs'].items() if notch in (pair['a'], pair['b'])]


def _choose_seam(scene, state, ident):
    state.seam = ident
    seam_ui._draft(scene).selected = ident


def _select(scene, state, ident, doc):
    state.selected = ident
    pairs = _pairs(doc, ident)
    if state.paired not in pairs:
        state.paired = pairs[0] if pairs else ''
    if state.paired:
        for sid, plan in doc['notch_plans'].items():
            if state.paired in plan.get('pairs', ()):
                _choose_seam(scene, state, sid)
                break


def _edge_index(piece, ident):
    return next((index for index, edge in enumerate(piece['edges']) if edge['id'] == ident), None)


def _edge_positions(scene, role, doc, pid, edge, t):
    piece = doc['pieces'][pid]
    index = _edge_index(piece, edge)
    if index is None:
        return ()
    lo, hi = max(0., t - .025), min(1., t + .025)
    parameters = (t, lo, hi)
    if role == '3D' and live_cloth.state(scene) != 'IDLE':
        length = geometry.edge_length(piece, index)
        source = {'piece': pid, 'edge': edge, 'start_mm': None, 'end_mm': None, 'reverse': False}
        worlds = tuple(live_cloth.side_point(scene, source, geometry.edge_distance_at_parameter(piece, index, value)/length)
                       for value in parameters) if length > 1e-8 else ()
        if worlds and all(point is not None for point in worlds):
            return worlds
        return ()
    return tuple(seam_ui._world(role, doc, pid, geometry.point_at(piece, index, value), scene) for value in parameters)


def _screen_marker(context, role, doc, pid, edge, t):
    region, view, scene = context.region, context.region_data, context.scene
    worlds = _edge_positions(scene, role, doc, pid, edge, t)
    if not worlds:
        return None
    center, lo, hi = (location_3d_to_region_2d(region, view, Vector(world)) for world in worlds)
    if center is None or lo is None or hi is None:
        return None
    tangent = hi - lo
    if tangent.length_squared <= 1e-6:
        return None
    inward = Vector((-tangent.y, tangent.x)).normalized()
    if role == '2D':
        points = doc['pieces'][pid]['points']
        area = sum(a['x'] * b['y'] - a['y'] * b['x'] for a, b in zip(points, (*points[1:], points[0])))
        if area < 0:
            inward = -inward
    else:
        # The mark remains a projected short stroke on the current edge.
        piece = doc['pieces'][pid]
        samples = piece['points']
        mean = (sum(p['x'] for p in samples)/len(samples), sum(p['y'] for p in samples)/len(samples))
        inside_world = None
        if seam_ui._arranged(piece):
            from . import internal_lines, internal_surface
            curve = geometry._curve(piece, _edge_index(piece, edge))
            tangent_xy = curve.velocity(t)
            speed = math.hypot(*tangent_xy)
            if speed > 1e-9:
                direction = geometry._scale(geometry._left(tangent_xy), internal_lines._winding(piece)/speed)
                for reach in (1., .1):
                    inside_world = internal_surface.point(scene, doc, pid, geometry._add(curve.point(t), geometry._scale(direction, reach)))
                    if inside_world is not None:
                        break
        if inside_world is None:
            inside_world = seam_ui._world(role, doc, pid, mean, scene)
        inside = location_3d_to_region_2d(region, view, Vector(inside_world))
        if inside is not None and (inside - center).dot(inward) < 0:
            inward = -inward
    return center, center + inward * 13., (view.view_matrix @ Vector(worlds[0])).z


def _markers(context, role, doc):
    for ident, record in doc['notches'].items():
        if (not record['valid'] or not workspace.is_visible(context, record['piece'], role)
                or record['piece'] not in doc['pieces'] or record['t'] is None):
            continue
        mark = _screen_marker(context, role, doc, record['piece'], record['edge'], record['t'])
        if mark is not None:
            yield ident, record, mark


def _hit_notch(context, role, doc, pixel):
    state = _state(context.scene)
    ranked = []
    for glyph in _glyphs(context, role, doc)[0]:
        if workspace.is_locked(context, glyph.record['piece'], role):
            continue
        if glyph.badge is not None:
            x0, y0, x1, y1 = glyph.badge[2]
            if x0 <= pixel[0] <= x1 and y0 <= pixel[1] <= y1:
                return glyph.identifier
        if glyph.box is not None:
            x0, y0, x1, y1 = glyph.box
            rim = 2. if glyph.status != 'REST' or glyph.conflict else 0.
            if x0 - rim <= pixel[0] <= x1 + rim and y0 - rim <= pixel[1] <= y1 + rim:
                return glyph.identifier
        nearest, _ = snapping.nearest_on_segment(pixel, glyph.origin, glyph.tip)
        gap = snapping.distance(nearest, pixel)
        center_gap = snapping.distance(pixel, glyph.origin)
        if gap <= 9. or center_gap <= (11. if glyph.status != 'REST' or glyph.conflict else 6.):
            ranked.append((round(gap / 1.7), -glyph.depth if role == '3D' else 0.,
                           glyph.identifier != state.selected, gap, glyph.identifier))
    return min(ranked)[-1] if ranked else ''


def observe_pair(context, role, pixel):
    scene = context.scene
    state = _state(scene)
    ident = ''
    if pixel is not None and live_cloth.state(scene) != 'IDLE' and state.mode == 'SELECT':
        doc = api.view(scene)
        if doc['notches']:
            ident = _hit_notch(context, role, doc, pixel)
    if ident != state.pointed:
        state.pointed = ident
        _redraw(context)


def _select_press(context, state, ident, doc, pixel, role):
    _select(context.scene, state, ident, doc)
    if role != '2D' or live_cloth.state(context.scene) == 'RUNNING':
        state.last_press = None
        return
    area = context.area.as_pointer()
    instant = monotonic()
    last = state.last_press
    state.last_press = area, ident, pixel, instant
    interval = getattr(context.preferences.inputs, 'mouse_double_click_time', 350) * .001
    if (last is None or last[0] != area or last[1] != ident
            or instant - last[3] > interval or snapping.distance(pixel, last[2]) > 6.):
        return
    state.last_press = None
    _presses[context.window.as_pointer()] = area, ident, pixel


def quick_select(context, event, pixel):
    """Select a visible notch in the normal selection tools without changing tool."""
    if (event.type != 'LEFTMOUSE' or event.value != 'PRESS'
            or event.alt or event.ctrl or event.shift or event.oskey):
        return False
    scene, role = context.scene, workspace.role(context)
    doc = api.view(scene)
    if not doc['notches']:
        return False
    if role == '3D':
        from . import spatial_inspect

        if spatial_inspect.active(context):
            return False
    identifier = _hit_notch(context, role, doc, pixel)
    state = _state(scene)
    if not identifier:
        state.last_press = None
        if (state.selected or state.paired) and live_cloth.state(scene) != 'IDLE':
            state.selected = state.paired = ''
            _redraw(context)
        return False
    _select_press(context, state, identifier, doc, pixel, role)
    _redraw(context)
    return True


def _new_mark(hit, doc, selected_seam):
    side = {'piece': hit.piece, 'edge': hit.edge, 'reverse': False}
    distance = hit.mm
    seam = doc['seams'].get(selected_seam)
    if seam is not None:
        positions = []
        for candidate in (seam['a'], seam['b']):
            if candidate['piece'] != hit.piece:
                continue
            spans, _ = seams._resolve(doc, candidate)
            mark = {'piece': hit.piece, 'valid': True, 'edge': hit.edge, 'edge_mm': hit.mm, 'vertex': None}
            if (amount := notches._along(doc['pieces'][hit.piece], spans, mark)) is not None:
                positions.append((candidate, amount))
        if len(positions) == 1:
            side, distance = positions[0]
    return {'op': 'put', 'id': f'notch-{uuid4().hex}', 'side': side, 'distance_mm': distance}


def _finish_pair(context, state, target):
    scene = context.scene
    fresh = target if isinstance(target, dict) else None
    ident = target['id'] if fresh is not None else target
    if state.first is None:
        state.first = target
        state.selected = ident
        return
    first = state.first
    a = first['id'] if isinstance(first, dict) else first
    if a == ident:
        raise ValueError('请选择另一处剪口作为 B。')
    pair_id = state.paired if state.mode == 'REPAIR' else f'pair-{uuid4().hex}'
    puts = [record for record in (first, fresh) if isinstance(record, dict)]
    _commit(scene, *puts, {'op': 'pair', 'id': pair_id, 'a': a, 'b': ident})
    _finished(state)
    state.selected, state.paired = ident, pair_id
    if state.seam:
        selected = _choice(state, api.view(scene), state.seam)
        state.choices[state.seam] = tuple(dict.fromkeys((*selected, pair_id)))


def _continuous_side(document, first, last, reverse):
    if first.piece != last.piece:
        raise ValueError('一岸的起点和终点必须在同一张裁片。')
    start, end = (last, first) if reverse else (first, last)
    piece = document['pieces'][start.piece]
    edge_ids = [edge['id'] for edge in piece['edges']]
    ia, ib = edge_ids.index(start.edge), edge_ids.index(end.edge)
    size = len(edge_ids)
    start_mm, end_mm = start.mm, end.mm
    start_vertex = ia if start_mm <= .001 else (ia + 1) % size if abs(start_mm - start.length) <= .001 else None
    end_vertex = ib if end_mm <= .001 else (ib + 1) % size if abs(end_mm - end.length) <= .001 else None
    if start_vertex is not None and start_vertex == end_vertex:
        raise ValueError('沿向起点和终点不能是同一顶点。')
    if abs(start_mm - start.length) <= .001:
        ia, start_mm = (ia + 1) % size, 0.
    if end_mm <= .001:
        ib = (ib - 1) % size
        end_mm = geometry.edge_length(piece, ib)
    end_length = geometry.edge_length(piece, ib)
    if ia == ib and end_mm - start_mm <= .001:
        raise ValueError('同边区间需沿所选走向且两点分开。')
    count = (ib - ia) % size
    sequence = [(ia + index) % size for index in range(count + 1)]
    chain = [edge_ids[index] for index in sequence]
    limit = sum(geometry.edge_length(piece, index) for index in sequence[:-1]) + end_mm
    if limit - start_mm <= .001:
        raise ValueError('沿向起止至少间隔 0.001 mm。')
    side = {'piece': start.piece, 'start_mm': None if start_mm <= .001 else start_mm,
            'end_mm': None if abs(end_mm - end_length) <= .001 else limit, 'reverse': reverse}
    return dict(side, chain=chain) if len(chain) > 1 else dict(side, edge=chain[0])


def _store_chain(context, state, *, ease=False):
    record = seams.put(context.scene, {'a': state.chain_a, 'b': state.chain_b, 'ease_confirmed': ease}, actor='ui')
    _choose_seam(context.scene, state, record['id'])
    _finished(state)


def _chain_click(context, state, hit, doc):
    if state.chain_b is not None:
        raise ValueError('请先确认长度差。')
    if state.first is None:
        state.first = hit
        return
    side = _continuous_side(doc, state.first, hit, state.reverse)
    if state.chain_a is None:
        state.chain_a = side
        state.first = None
        return
    preview = seams.preview(context.scene, state.chain_a, side)
    state.first = None
    state.chain_b, state.chain_preview = side, preview
    if not preview['needs_ease']:
        _store_chain(context, state)


def click(context, event, pixel):
    if event.ctrl or event.shift or event.oskey:
        return {'PASS_THROUGH'}
    scene, role = context.scene, workspace.role(context)
    state, doc = _state(scene), api.view(scene)
    from . import canvas

    clear = (canvas._mark_gutter(context, context.region.width, context.region.height) if role == '2D'
             else placement_handles.visible_area(context.region, context.area))
    if not clear(pixel):
        return {'FINISHED'}
    existing = _hit_notch(context, role, doc, pixel) if state.mode != 'CHAIN' else ''
    state.error = ''
    try:
        if role == '3D' or state.mode == 'SELECT':
            if existing:
                _select_press(context, state, existing, doc, pixel, role)
            else:
                state.last_press = None
                hits = seam_ui._existing_hits(context, role, pixel)
                if hits:
                    _choose_seam(scene, state, hits[0].sid)
                    state.selected = state.paired = ''
        elif state.mode in {'PAIR', 'REPAIR'} and existing and not event.alt:
            _finish_pair(context, state, existing)
        else:
            hit = seam_ui._pick(context, role, pixel)
            if hit is None:
                raise ValueError('请点可见且未锁定的裁片净边。')
            if state.mode == 'CHAIN':
                _chain_click(context, state, hit, doc)
            elif state.mode == 'PLACE':
                action = _new_mark(hit, doc, state.seam)
                _commit(scene, action)
                state.selected, state.paired = action['id'], ''
            else:
                _finish_pair(context, state, _new_mark(hit, doc, state.seam))
    except (ValueError, RuntimeError, KeyError) as exc:
        state.error = str(exc)
    _redraw(context)
    return {'FINISHED'}


def observe(context, event, inside):
    from . import canvas

    role, state = workspace.role(context), _state(context.scene)
    hit = seam_ui._pick(context, role, canvas._mouse(event, context.region)) if inside and role == '2D' else None
    area = context.area.as_pointer() if hit is not None else 0
    if (hit, area) != (state.hover, state.hover_area):
        state.hover, state.hover_area = hit, area
        _redraw(context)


def _draft_mark(context, doc, hit):
    piece = doc['pieces'][hit.piece]
    index = _edge_index(piece, hit.edge)
    parameter = geometry.edge_parameter_at_distance(piece, index, hit.mm)
    return _screen_marker(context, '2D', doc, hit.piece, hit.edge, parameter)


def _draw_stroke(origin, tip, color, selected=False):
    line = ((origin, tip),)
    placement_view._screen_lines(line, _INK, 5.5 if selected else 4.2)
    placement_view._screen_lines(line, color, 3. if selected else 2.)
    if selected:
        placement_view._screen_ring(origin, 5., color, 1.7)


def _caption(clear, tip, text, base, occupied, compact=False):
    blf.size(0, _LABEL_SIZE)
    width = blf.dimensions(0, text)[0]
    reserved = width if compact else max(blf.dimensions(0, prefix + base)[0] for prefix in ('冲突 · 选中 · ', '冲突 · 配对 · '))
    for dy in ((4., -15., 20., -30.) if compact else (20., 38., -18., 56., -36., 4.)):
        for dx in (10., -reserved - 10.):
            p = tip.x + dx, tip.y + dy
            box = p[0] - 5, p[1] - 5, p[0] + reserved + 5, p[1] + _LABEL_SIZE + 4
            a, b, c, d = box
            if not all(clear(corner) for corner in ((a, b), (a, d), (c, b), (c, d))):
                continue
            if any(max(box[0], other[0]) < min(box[2], other[2])
                   and max(box[1], other[1]) < min(box[3], other[3]) for other in occupied):
                continue
            occupied.append(box)
            return p, (a, b, p[0] + width + 5, d)
    return None, None


def _solid_quad(points, color):
    from . import canvas

    a, b, c, d = [(x, y, 0.) for x, y in points]
    canvas._paint(canvas._batch('TRIS', (a, b, c, a, c, d)), color)


def _rectangle(box, color, margin=0.):
    a, b, c, d = box
    _solid_quad(((a - margin, b - margin), (c + margin, b - margin),
                 (c + margin, d + margin), (a - margin, d + margin)), color)


def _draw_glyph(glyph, label):
    origin, tip = glyph.origin, glyph.tip
    active = glyph.status in {'ACTIVE', 'HOVER'}
    partner = glyph.status in {'PARTNER', 'HOVER_PARTNER'}
    accent = _GOLD if active else _BLUE if partner or not glyph.conflict else _ERROR
    _draw_stroke(origin, tip, accent, False)
    x, y = origin
    if active or partner:
        layout = ((-1, 0), (0, -1), (1, 0), (0, 1)) if active else ((-1, -1), (1, -1), (1, 1), (-1, 1))
        for radius, color in ((11. if active else 8., _INK), (8. if active else 6., _PAPER_WHITE),
                              (6. if active else 4.2, accent)):
            _solid_quad(tuple((x + dx * radius, y + dy * radius) for dx, dy in layout), color)
    else:
        placement_view._screen_disk(origin, 4.5, _INK)
        placement_view._screen_disk(origin, 2.35, accent)
    if glyph.conflict:
        placement_view._screen_ring(origin, 13. if active or partner else 8., _INK, 5.)
        placement_view._screen_ring(origin, 13. if active or partner else 8., _ERROR, 2.4)
    if glyph.badge is not None:
        number, position, box = glyph.badge
        _rectangle(box, _INK)
        label(number, *position, size=_LABEL_SIZE, color=_PAPER_WHITE)
    if glyph.caption is not None:
        if glyph.conflict:
            _rectangle(glyph.box, _ERROR, 2.)
        elif active or partner:
            _rectangle(glyph.box, _INK, 1.65)
        _rectangle(glyph.box, accent if active or partner or glyph.conflict else _INK)
        label(glyph.text, *glyph.caption, size=_LABEL_SIZE,
              color=_INK if active or partner or glyph.conflict else _PAPER_WHITE)


def _glyphs(context, role, doc):
    """Lay out the exact rectangles used by input and by the viewport draw."""
    from . import canvas

    scene, region = context.scene, context.region
    state = _state(scene)
    pair = doc['notch_pairs'].get(state.paired)
    paired_marks = (pair['a'], pair['b']) if pair else ()
    editing = scene.gpw_ui.tool == TOOL
    membership = {}
    numbers = {}
    for index, (ident, correspondence) in enumerate(doc['notch_pairs'].items(), 1):
        numbers[ident] = f'#{index}'
        for side in ('a', 'b'):
            membership.setdefault(correspondence[side], []).append((ident, correspondence['name']))
    pointed = state.pointed if scene.gpw_ui.tool in {'SELECT', 'SELECT_PICK', TOOL} and live_cloth.state(scene) != 'IDLE' else ''
    hover_pairs = {key for key, _ in membership.get(pointed, ())}
    compact_view = (role == '3D' and live_cloth.state(scene) != 'IDLE' and not editing
                    and not scene.gpw_ui.pane_3d.solo)
    conflicted = set()
    for plan in doc['notch_plans'].values():
        if plan['enabled'] or editing:
            conflicted.update(plan.get('conflicts', ()))
    conflict_message = ''
    if editing and state.seam in doc['seams']:
        preview = _preview(state, doc, state.seam, _choice(state, doc, state.seam))
        if preview.get('conflicts'):
            conflicted.update(preview['conflicts'])
            conflict_message = preview.get('message', '')
    if role == '2D':
        paper_gutter = canvas._mark_gutter(context, region.width, region.height)

        def clear(pixel):
            return (paper_gutter(pixel)
                    and pixel[0] <= placement_view.overlay_width(context, region, pixel[1]) - 9)
    else:
        clear = placement_handles.visible_area(region, context.area)
    occupied, glyphs = [], []
    marks = _markers(context, role, doc)
    badges_by_mark = {}
    if compact_view:
        marks = list(marks)
        labelled = set()
        for ident, record, (origin, tip, depth) in marks:
            if not clear(origin) or not clear(tip):
                continue
            keys = [key for key, _ in membership.get(ident, ()) if key not in labelled]
            if not keys:
                continue
            short = '／'.join(numbers[key] for key in keys)
            position, box = _caption(clear, tip, short, short, occupied, compact=True)
            if position is not None:
                labelled.update(keys)
                badges_by_mark[ident] = short, position, box
        focus = {state.selected, pointed, *paired_marks}
        for key in hover_pairs | conflicted:
            pair_record = doc['notch_pairs'].get(key)
            if pair_record:
                focus.update((pair_record['a'], pair_record['b']))
        marks = sorted(marks, key=lambda mark: mark[0] not in focus)
    for ident, record, (origin, tip, depth) in marks:
        if not clear(origin):
            continue
        pairs = membership.get(ident, ())
        conflict = any(key in conflicted for key, _ in pairs)
        status = 'ACTIVE' if ident == state.selected else 'PARTNER' if ident in paired_marks else 'REST'
        if status == 'REST':
            if ident == pointed:
                status = 'HOVER'
            elif any(key in hover_pairs for key, _ in pairs):
                status = 'HOVER_PARTNER'
        base = record['name']
        if pairs:
            base = '／'.join(name for _, name in pairs) + ' · ' + base
        states = {'ACTIVE': ['选中'], 'PARTNER': ['配对'], 'HOVER': ['指向'], 'HOVER_PARTNER': ['配对']}
        badges = (['冲突'] if conflict else []) + states.get(status, [])
        text = ' · '.join((*badges, base))
        show_all_labels = bool(getattr(scene.gpw_ui, 'show_notch_labels', False))
        show_name = (
            (show_all_labels or editing or status != 'REST' or conflict)
            and (not compact_view or status != 'REST' or conflict)
        )
        caption, box = _caption(clear, tip, text, base, occupied) if show_name and clear(tip) else (None, None)
        glyphs.append(_Glyph(ident, record, origin, tip, depth, status, conflict, text, caption, box, badges_by_mark.get(ident)))
    return glyphs, conflict_message, clear


def _guidance(state):
    if state.mode == 'PLACE':
        return '点净边放置剪口 · Esc 退出'
    if state.mode in {'PAIR', 'REPAIR'}:
        return ('点 B 剪口或净边，Alt 单击净边可新放' if state.first is not None
                else '点 A 剪口或净边，Alt 单击净边可新放')
    if state.mode == 'CHAIN':
        if state.chain_b is not None:
            return '请确认连续配缝的长度差'
        side = 'A' if state.chain_a is None else 'B'
        endpoint = '终点' if state.first is not None else '起点'
        return f'点 {side} 岸{endpoint} · 当前沿轮廓{"反向" if state.reverse else "正向"}'
    return '点编号或刻线选中 · 两窗高亮配对 · 左窗双击改数'


def draw(context, role, label):
    scene, region, view = context.scene, context.region, context.region_data
    doc, state = api.view(scene), _state(scene)
    editing = scene.gpw_ui.tool == TOOL
    glyphs, conflict_message, clear = _glyphs(context, role, doc)
    priority = {'REST': 0, 'HOVER_PARTNER': 1, 'HOVER': 2, 'PARTNER': 3, 'ACTIVE': 4}
    for glyph in sorted(glyphs, key=lambda item: (priority[item.status], item.conflict)):
        _draw_glyph(glyph, label)
    if role != '2D' or not editing:
        return
    if conflict_message:
        label(conflict_message, 12, 34, color=_ERROR, background=True, limit=region.width)
    if state.mode in {'PLACE', 'PAIR', 'REPAIR', 'CHAIN'} and state.hover is not None:
        mark = _draft_mark(context, doc, state.hover)
        if mark is not None and clear(mark[0]):
            _draw_stroke(*mark[:2], _GOLD)
    if state.mode == 'CHAIN':
        b = state.chain_b
        if state.first is not None and state.hover is not None:
            try:
                pending = _continuous_side(doc, state.first, state.hover, state.reverse)
            except (ValueError, KeyError):
                pending = None
            if pending is not None and state.chain_a is None:
                paths = seam_ui._paths(context, role, doc, pending, None, 0)
            else:
                paths = seam_ui._paths(context, role, doc, state.chain_a, b or pending, 0)
        else:
            paths = seam_ui._paths(context, role, doc, state.chain_a, b, 0)
        for path, other, coast, color in zip(paths, reversed(paths), 'AB', (_BLUE, _GOLD)):
            if path is not None:
                seam_ui._shore(path, other, coast, color, 'PREVIEW', clear, label, region.width, True)
    label(state.error or _guidance(state), 12, 12, color=_ERROR if state.error else _GOLD,
          background=True, limit=region.width)


def _choice(state, doc, sid):
    if sid not in state.choices:
        state.choices[sid] = tuple(doc['notch_plans'].get(sid, {}).get('pairs', ()))
    return tuple(ident for ident in state.choices[sid] if ident in doc['notch_pairs'])


def _preview(state, doc, sid, chosen):
    key = doc, sid, chosen
    old = state.preview_key
    if old is None or old[0] is not doc or old[1:] != key[1:]:
        try:
            state.preview = notches.inspect_plan(doc, sid, chosen)
        except (ValueError, KeyError) as exc:
            state.preview = {'valid': False, 'message': str(exc), 'segments': ()}
        state.preview_key = key
    return state.preview


def _button(layout, action, text, *, ident='', icon='NONE', depress=False):
    button = layout.operator('gpw.notch_command', text=text, icon=icon, depress=depress)
    button.action, button.identifier = action, ident


def _number(value):
    return f'{float(value):.2f}' if value is not None else '—'


def _table(layout, plan):
    if not plan.get('segments'):
        return
    header = layout.row(align=True)
    for title in ('段', 'A（mm）', 'B（mm）', 'B−A（mm）'):
        header.label(text=title)
    for i, item in enumerate(plan['segments'], 1):
        row = layout.row(align=True)
        row.label(text=str(i))
        for field in ('length_a_mm', 'length_b_mm'):
            row.label(text=_number(item.get(field)))
        difference = item['difference_mm']
        row.label(text=f'{difference:+.2f}' if abs(difference) >= .005 else '0.00')
        prior = item.get('confirmed_mm')
        if prior is not None:
            difference = item['difference_mm'] - prior
            layout.label(text=f'上次差 {prior:+.2f} mm · 本次变动 {difference:+.2f} mm',
                         icon='ERROR' if item.get('changed') else 'NONE')


def _gaps(layout, scene, sid, chosen, saved):
    if live_cloth.state(scene) != 'PAUSED':
        return
    summary = seam_ui._gap_text(scene, sid)
    run = live_cloth._session(scene)
    if not summary or run is None:
        return
    old = run.document['notch_plans'].get(sid)
    old_active = bool(old and old['enabled'] and old['valid'])
    current_active = bool(saved and saved['enabled'] and saved['valid'])
    compatible = current_active == old_active and (not current_active or (
        tuple(saved['pairs']) == tuple(chosen) == tuple(old['pairs'])
        and saved['stations'] == old['stations']
    ))
    compatible = compatible and (current_active or not chosen)
    frame = live_cloth.frame(scene)
    report = layout.box()
    run_label = '本轮模拟' if compatible else '上次模拟'
    report.label(text=f'{run_label} · 第 {frame} 帧 · {"分段" if old_active else "整缝"}')
    report.label(text=summary)
    if old_active:
        pair_ids = [segment['end_pair'] for segment in old['segments'][:-1]]
        fractions = [station[0] for station in old['stations'][1:-1]]
        gaps = live_cloth.seam_gaps_mm(scene, sid, fractions)
        for pair_id, gap in zip(pair_ids, gaps):
            name = run.document['notch_pairs'][pair_id]['name']
            report.label(text=f'{name} · 实际间隙 {gap:.2f} mm')


def draw_panel(layout, context):
    layout.operator_context = 'INVOKE_DEFAULT'
    scene, role = context.scene, workspace.role(context)
    doc, state = api.view(scene), _state(scene)
    if role == '2D':
        row = layout.row(align=True)
        for op, text in (('SELECT', '选择'), ('PLACE', '放置剪口'), ('PAIR', '两岸配对')):
            _button(row, op, text, depress=state.mode == op)
        row = layout.row(align=True)
        _button(row, 'CHAIN', '连续配缝', depress=state.mode == 'CHAIN')
        if state.mode == 'CHAIN':
            _button(row, 'DIRECTION', '沿轮廓反向' if state.reverse else '沿轮廓正向',
                    icon='ARROW_LEFTRIGHT', depress=state.reverse)
            if state.chain_b is not None:
                layout.label(text=seam_ui._length_text(state.chain_preview))
                _button(layout, 'CONFIRM_CHAIN', '确认均分')
        if state.mode != 'SELECT':
            layout.label(text=_guidance(state))
            _button(layout, 'CANCEL', '取消本次', icon='X')
    selected = doc['notches'].get(state.selected)
    if selected:
        box = layout.box()
        piece = doc['pieces'].get(selected['piece'], {})
        box.label(text=f"{selected['name']} · {piece.get('name', selected['piece'])} · {_number(selected['distance_mm'])} mm")
        if selected.get('message'):
            box.label(text=selected['message'], icon='ERROR')
        if role == '2D':
            row = box.row(align=True)
            row.operator('gpw.notch_edit', text='编辑沿向毫米').identifier = state.selected
            _button(row, 'REMOVE', '删除', ident=state.selected, icon='X')
    pair = doc['notch_pairs'].get(state.paired)
    if pair:
        row = layout.row(align=True)
        row.label(text=pair['name'])
        if role == '2D':
            _button(row, 'REPAIR', '重配', ident=state.paired)
            _button(row, 'UNPAIR', '拆对', ident=state.paired)
    selected_list = layout.row()
    selected_list.menu('GPW_MT_notch_list', text='选择剪口', icon='EYEDROPPER')
    if not doc['seams']:
        return
    box = layout.box()
    sid = state.seam or seam_ui._draft(scene).selected
    seam = doc['seams'].get(sid)
    box.menu('GPW_MT_notch_seams', text=seam['name'] if seam else '选择配缝', icon='MOD_CLOTH')
    if seam is None:
        return
    chosen = _choice(state, doc, sid)
    for ident, option in doc['notch_pairs'].items():
        a, b = (doc['notches'].get(option[side], {}) for side in ('a', 'b'))
        text = f"{option['name']} · {a.get('name', '缺失')} ↔ {b.get('name', '缺失')}"
        row = box.row(align=True)
        _button(row, 'SELECT_PAIR', text, ident=ident, depress=ident == state.paired)
        if role == '2D':
            _button(row, 'PLAN_TOGGLE', '', ident=ident, icon='CHECKBOX_HLT' if ident in chosen else 'CHECKBOX_DEHLT')
    preview = _preview(state, doc, sid, chosen)
    saved = doc['notch_plans'].get(sid)
    if saved and saved['enabled'] and not saved['valid'] and saved.get('message') != preview.get('message'):
        box.label(text=saved['message'], icon='ERROR')
    if preview.get('message'):
        box.label(text=preview['message'], icon='INFO' if preview.get('valid') else 'ERROR')
    _table(box, preview)
    _gaps(box, scene, sid, chosen, saved)
    if role == '2D':
        row = box.row(align=True)
        _button(row, 'PREVIEW', '保存预览', icon='FILE_TICK')
        apply = row.row()
        apply.enabled = bool(chosen and (preview.get('valid') or
                                         preview.get('needs_confirmation') and not preview.get('conflicts')))
        title = '重新确认用于试缝' if saved and saved['enabled'] and preview.get('needs_confirmation') else '用于试缝'
        _button(apply, 'APPLY', title, icon='CHECKMARK')
        disable = row.row()
        disable.enabled = bool(saved and saved['enabled'])
        _button(disable, 'DISABLE', '停用分段')
    if state.error:
        layout.label(text=state.error, icon='ERROR')


class GPW_MT_notch_list(bpy.types.Menu):
    bl_idname = 'GPW_MT_notch_list'
    bl_label = '剪口'

    def draw(self, context):
        for ident, record in api.view(context.scene)['notches'].items():
            _button(self.layout, 'PICK', record['name'], ident=ident,
                    icon='DOT' if record['valid'] else 'ERROR')


class GPW_MT_notch_seams(bpy.types.Menu):
    bl_idname = 'GPW_MT_notch_seams'
    bl_label = '选择配缝'

    def draw(self, context):
        for ident, record in api.view(context.scene)['seams'].items():
            _button(self.layout, 'SEAM', record['name'], ident=ident,
                    icon='CHECKMARK' if record['enabled'] and record['valid'] else 'ERROR')


class GPW_PT_notches(bpy.types.Panel):
    bl_idname = 'GPW_PT_notches'
    bl_label = '剪口与分段'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = '服装打板'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return workspace.role(context) in {'2D', '3D'} and context.scene.gpw_ui.tool == TOOL

    def draw(self, context):
        draw_panel(self.layout, context)


class GPW_OT_notch_details(bpy.types.Operator):
    bl_idname = 'gpw.notch_details'
    bl_label = '剪口与分段'
    bl_description = '弹出剪口列表、配对与分段吃势明细面板'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return workspace.role(context) in {'2D', '3D'}

    def invoke(self, context, _event):
        return context.window_manager.invoke_popup(self, width=405)

    def execute(self, _context):
        return {'FINISHED'}

    def draw(self, context):
        draw_panel(self.layout, context)


class GPW_OT_notch_edit(bpy.types.Operator):
    bl_idname = 'gpw.notch_edit'
    bl_label = '剪口数值'
    bl_description = '修改选中剪口的编号与沿净边的精确毫米位置'
    bl_options = {'INTERNAL'}

    identifier: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    name: StringProperty(name='编号')
    distance_mm: FloatProperty(name='沿向毫米', min=0., precision=3)

    @classmethod
    def poll(cls, context):
        return workspace.role(context) == '2D'

    def invoke(self, context, _event):
        record = api.view(context.scene)['notches'].get(self.identifier)
        if record is None:
            return {'CANCELLED'}
        self.name, self.distance_mm = record['name'], record['distance_mm']
        return context.window_manager.invoke_props_dialog(self, title=self.bl_label, confirm_text='应用')

    def execute(self, context):
        record = api.view(context.scene)['notches'].get(self.identifier)
        if record is None or workspace.is_locked(context, record['piece'], '2D'):
            return {'CANCELLED'}
        try:
            side = record['side']
            _commit(context.scene, {'op': 'put', 'id': self.identifier, 'name': self.name,
                                    'side': side, 'distance_mm': self.distance_mm})
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        _redraw(context)
        return {'FINISHED'}


class GPW_OT_notch_command(bpy.types.Operator):
    bl_idname = 'gpw.notch_command'
    bl_label = '剪口操作'
    bl_description = '放置、选择、配对剪口或启用分段吃势方案'
    bl_options = {'INTERNAL'}

    action: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    identifier: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return workspace.role(context) in {'2D', '3D'}

    def execute(self, context):
        scene, role = context.scene, workspace.role(context)
        doc, state = api.view(scene), _state(scene)
        action, ident = self.action, self.identifier
        state.error = ''
        try:
            if action == 'MODE':
                workspace.set_tool(context, 'SELECT' if scene.gpw_ui.tool == TOOL else TOOL)
            elif action == 'PICK' and ident in doc['notches']:
                state.last_press = None
                _select(scene, state, ident, doc)
            elif action == 'SEAM' and ident in doc['seams']:
                state.last_press = None
                _choose_seam(scene, state, ident)
            elif action == 'SELECT_PAIR' and ident in doc['notch_pairs']:
                state.last_press = None
                state.paired, state.selected = ident, doc['notch_pairs'][ident]['a']
            elif role != '2D':
                return {'CANCELLED'}
            elif action in {'SELECT', 'PLACE', 'PAIR', 'CHAIN', 'REPAIR'}:
                if scene.gpw_ui.tool != TOOL:
                    workspace.set_tool(context, TOOL)
                    if scene.gpw_ui.tool != TOOL:
                        return {'CANCELLED'}
                _finished(state)
                state.mode = action
                if action == 'REPAIR':
                    state.paired = ident
                    state.first = doc['notch_pairs'][ident]['a']
                elif action == 'PAIR':
                    state.paired = ''
            elif action == 'DIRECTION':
                state.reverse = not state.reverse
            elif action == 'CANCEL':
                _finished(state)
            elif action == 'CONFIRM_CHAIN' and state.chain_b:
                _store_chain(context, state, ease=True)
            elif action in {'REMOVE', 'UNPAIR'}:
                if action == 'REMOVE' and workspace.is_locked(context, doc['notches'][ident]['piece'], '2D'):
                    raise ValueError('请先解锁裁片。')
                _commit(scene, {'op': 'remove' if action == 'REMOVE' else 'unpair', 'id': ident})
                if action == 'REMOVE':
                    state.selected = ''
                state.paired = ''
            elif action == 'PLAN_TOGGLE' and state.seam:
                chosen = _choice(state, doc, state.seam)
                state.choices[state.seam] = (tuple(key for key in chosen if key != ident) if ident in chosen
                                             else (*chosen, ident))
            elif action in {'PREVIEW', 'APPLY', 'DISABLE'} and state.seam:
                _commit(scene, {'op': 'plan', 'seam': state.seam, 'pairs': list(_choice(state, doc, state.seam)),
                                'mode': action.lower()})
            else:
                return {'CANCELLED'}
        except (ValueError, RuntimeError, KeyError) as exc:
            state.error = str(exc)
            self.report({'WARNING'}, state.error)
            _redraw(context)
            return {'CANCELLED'}
        _redraw(context)
        return {'FINISHED'}


def arm_popup(context):
    _presses[context.window.as_pointer()] = context.area.as_pointer(), '', None


class GPW_OT_notch_popup_release(bpy.types.Operator):
    bl_idname = 'gpw.notch_popup_release'
    bl_label = '打开剪口与分段'
    bl_description = '松开鼠标后弹出剪口与分段详情面板'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return workspace.role(context) in {'2D', '3D'} and context.region is not None and context.region.type == 'WINDOW'

    def invoke(self, context, event):
        armed = _presses.pop(context.window.as_pointer(), None)
        if armed is None or armed[0] != context.area.as_pointer():
            return {'PASS_THROUGH'}
        x, y = event.mouse_x - context.region.x, event.mouse_y - context.region.y
        if armed[1]:
            if snapping.distance((x, y), armed[2]) <= 6.:
                bpy.ops.gpw.notch_edit('INVOKE_DEFAULT', identifier=armed[1])
                return {'FINISHED'}
            return {'PASS_THROUGH'}
        for action, _, (left, bottom, width, height) in workspace._toolbar_rows(context):
            if action == DETAILS and left <= x < left + width and bottom <= y < bottom + height:
                bpy.ops.gpw.notch_details('INVOKE_DEFAULT')
                return {'FINISHED'}
        return {'PASS_THROUGH'}


@persistent
def _clear(*_):
    _states.clear()
    _presses.clear()


_HOOKS = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)


def register():
    classes = (GPW_MT_notch_list, GPW_MT_notch_seams, GPW_OT_notch_details, GPW_OT_notch_edit,
               GPW_OT_notch_command, GPW_OT_notch_popup_release, GPW_PT_notches)
    try:
        for cls in classes:
            bpy.utils.register_class(cls)
            _registered.append(cls)
        config = bpy.context.window_manager.keyconfigs.addon
        if config is not None:
            keymap = config.keymaps.new(name='3D View', space_type='VIEW_3D')
            key = keymap.keymap_items.new(GPW_OT_notch_popup_release.bl_idname, 'LEFTMOUSE', 'RELEASE', head=True)
            _keys.append((keymap, key))
        for hook in _HOOKS:
            hook.append(_clear)
    except Exception:
        unregister()
        raise


def unregister():
    for hook in _HOOKS:
        if _clear in hook:
            hook.remove(_clear)
    while _keys:
        keymap, key = _keys.pop()
        keymap.keymap_items.remove(key)
    while _registered:
        bpy.utils.unregister_class(_registered.pop())
    _clear()
