"""Directed sewing picks, the seam list and linked canvas overlays."""

from dataclasses import dataclass, replace
from math import ceil, hypot
from time import monotonic

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

from . import api, geometry, live_cloth, placement, placement_view, seam_solver, seams, snapping, workspace


_A = (.24, .91, .98, 1.)
_B = (1., .62, .30, 1.)
_SNAP = (.67, 1., .47, 1.)
_ERROR = (1., .48, .37, 1.)
_DARK = (.038, .069, .10, .92)
_PICKED_A = (.38, 1., .80, 1.)
_PICKED_B = (1., .72, .37, 1.)
_PICKED_RIM = (1., .98, .89, 1.)
_PICKED_LINK = (1., .90, .50, 1.)
_RADIUS = 12.
_states = {}
_screens = {}
_samples = {}
_gaps = {}
_inspections = {}
_classes = []
_keys = []
_popup_press = {}
_quick_press = {}


@dataclass(frozen=True)
class Hit:
    piece: str
    edge: str
    mm: float
    length: float
    reverse: bool

    def whole(self):
        return dict(piece=self.piece, edge=self.edge, start_mm=None, end_mm=None, reverse=self.reverse)

    def span(self, start, end):
        lo, hi = sorted((start, end))
        return dict(piece=self.piece, edge=self.edge, start_mm=lo, end_mm=hi, reverse=end < start)


@dataclass(frozen=True)
class SeamHit:
    sid: str
    coast: str = ''
    end: int = -1


@dataclass
class Draft:
    local: bool = False
    a: dict | None = None
    anchor: Hit | None = None
    hover: Hit | None = None
    b: dict | None = None
    preview: dict | None = None
    flip: bool = False
    selected: str = ''
    error: str = ''
    alignment: object = None
    endpoint: SeamHit | None = None
    edited: tuple | None = None
    hover_seam: str = ''


def _draft(scene):
    return _states.setdefault(scene.session_uid, Draft())


def pending(scene):
    draft = _states.get(scene.session_uid)
    return bool(draft and (draft.a or draft.anchor or draft.b or draft.endpoint or draft.edited))


def cancel(scene):
    draft = _states.get(scene.session_uid)
    if draft is not None:
        _states[scene.session_uid] = Draft(local=draft.local, selected=draft.selected)


def _enable_label(scene):
    return '从当前帧启缝' if live_cloth.state(scene) == 'PAUSED' else '启用所选缝'


def rows(scene):
    draft = _draft(scene)
    result = [('SEAM_MODE', '局部配缝 ⇄' if draft.local else '整边配缝 ⇄'), ('SEAM_FLIP', '翻转 B   F')]
    if draft.local:
        if draft.anchor:
            result.append(('SEAM_RANGE', '毫米起止'))
        result.append(('SEAM_ALIGN', 'B 端点吸附'))
    if (draft.b is not None or draft.edited) and draft.preview and draft.preview['needs_ease']:
        result.append(('SEAM_EASE', '确认均分'))
    if pending(scene):
        result.append(('SEAM_CANCEL', '取消   Esc'))
    else:
        seam = api.view(scene)['seams'].get(draft.selected)
        if seam is not None:
            if seam.get('needs_ease_confirmation'):
                result.append(('SEAM_EASE', '确认均分'))
            result.extend((('SEAM_RANGE_A', 'A 岸区间'), ('SEAM_RANGE_B', 'B 岸区间'),
                           ('SEAM_TOGGLE', '停用所选缝' if seam['enabled'] else _enable_label(scene)),
                           ('SEAM_DELETE', '删除所选缝')))
    return result


def dispatch(context, mode):
    if mode == 'SEAM_LIST':
        bpy.ops.gpw.seam_tools('INVOKE_DEFAULT')
    elif mode in {'SEAM_RANGE', 'SEAM_RANGE_A', 'SEAM_RANGE_B'}:
        coast = '' if mode == 'SEAM_RANGE' else mode[-1].lower()
        bpy.ops.gpw.seam_range('INVOKE_DEFAULT', coast=coast)
    elif mode == 'SEAM_DELETE':
        bpy.ops.gpw.seam_action('INVOKE_DEFAULT', action='DELETE')
    else:
        action = {'SEAM_MODE': 'MODE', 'SEAM_FLIP': 'FLIP', 'SEAM_EASE': 'EASE',
                  'SEAM_ALIGN': 'ALIGN', 'SEAM_TOGGLE': 'TOGGLE', 'SEAM_CANCEL': 'CANCEL'}[mode]
        bpy.ops.gpw.seam_action(action=action)


def arm_popup(context, mode, on_release=dispatch):
    """Open the requested toolbar dialog only after its initiating click finishes."""
    _popup_press[context.window.as_pointer()] = context.area.as_pointer(), mode, on_release


def _editing(scene):
    if live_cloth.state(scene) == 'RUNNING':
        raise ValueError('先按空格暂停，再编辑配缝。')


def _arranged(piece):
    return any(row['arrange'] for row in piece.get('pleats', {}).values())


def _fold_spacings(scene, role, document):
    if role != '3D':
        return ()
    from . import joint_arrangement_ui
    committed = tuple((pid, token) for pid in document['pieces']
                      if (token := joint_arrangement_ui.committed_view_token(scene, pid)) is not None)
    arranged = [pid for pid, piece in document['pieces'].items()
                if _arranged(piece) or document['placements'][pid].get('wrap')]
    if not arranged:
        return committed
    from . import piece_mesh
    records = piece_mesh._records(scene)
    requests = piece_mesh._requests(scene)
    return committed + tuple((pid, (requests.get(pid) or records.get(pid) or {}).get('spacing')) for pid in arranged)


def _world(role, document, pid, xy, scene=None):
    piece = document['pieces'][pid]
    if role == '2D':
        x, y = snapping.add(xy, piece['layout'])
        return x * .001, 0., y * .001
    from . import joint_arrangement_ui
    scene = scene if scene is not None else bpy.context.scene
    if (_arranged(piece) or document['placements'][pid].get('wrap')
            or joint_arrangement_ui.committed_view_token(scene, pid) is not None):
        from . import internal_surface
        point = internal_surface.point(scene, document, pid, xy)
        if point is not None:
            return tuple(point)
    pose = document['placements'].get(pid)
    if pose is None:
        pose = placement.evaluate(piece)
    return tuple(component * .001 for component in placement.map_point(pose, xy))


def _project(region, view, point):
    position = location_3d_to_region_2d(region, view, point)
    return tuple(position) if position is not None else None


def _visible(context, pid, role):
    return workspace.is_visible(context, pid, role) and not workspace.is_locked(context, pid, role)


def _surface_snapshot(scene, frame):
    return next(iter(live_cloth.surfaces(scene).values()), (None, None))[0] if frame else None


def _screen_edges(context, role):
    from . import canvas

    scene, region, view = context.scene, context.region, context.region_data
    document, shapes, _ = canvas._cached(context)
    playback = live_cloth.state(scene) if role == '3D' else 'IDLE'
    frame = live_cloth.frame(scene) if playback != 'IDLE' else 0
    snapshot = _surface_snapshot(scene, frame)
    transform = tuple(value for row in view.perspective_matrix for value in row)
    camera = region.width, region.height, transform
    cache_source = document['pieces'] if role == '2D' else document
    key = (camera, playback, frame,
           _fold_spacings(scene, role, document) if not frame else ())
    token = scene.session_uid, context.area.as_pointer(), region.as_pointer(), role
    previous = _screens.get(token)
    if previous and previous[0] == key and previous[1] is snapshot and previous[3] is cache_source:
        return previous[2]
    old_pieces = previous[4] if role == '2D' and previous and previous[0] == key else {}
    new_pieces = {}
    projected = []
    for pid, shape in shapes.items():
        if role == '2D':
            layout = tuple(shape.piece['layout'])
            old = old_pieces.get(pid)
            if old and old[0] is shape and old[1] == layout:
                projected.extend(old[2])
                new_pieces[pid] = old
                continue
            first = len(projected)
        spatial = document['placements'].get(pid) if role == '3D' else None
        folded_edges = {}
        from . import joint_arrangement_ui
        if spatial and playback == 'IDLE' and (_arranged(shape.piece) or spatial.get('wrap')
                                              or joint_arrangement_ui.committed_view_token(scene, pid) is not None):
            display = placement_view._surface(scene, pid, shape, spatial, False)
            for vertex, eid, t in display.material_mesh['boundary']:
                folded_edges.setdefault(eid, []).append((t, display.world[vertex]))
        for index, edge in enumerate(shape.piece['edges']):
            side = dict(piece=pid, edge=edge['id'], start_mm=None, end_mm=None, reverse=False)
            source = shape.samples[index]
            length = shape.length(index)
            if length <= 1e-8:
                continue
            if playback != 'IDLE':
                count = max(4, min(20, ceil(length / 7.)))
                samples = [(length * i / count, live_cloth.side_point(scene, side, i / count))
                           for i in range(count + 1)]
                if any(world is None for _, world in samples):
                    continue
            elif edge['id'] in folded_edges:
                samples = [(geometry.edge_distance_at_parameter(shape.piece, index, t), world)
                           for t, world in folded_edges[edge['id']]]
            else:
                if spatial and spatial.get('bend'):
                    count = max(1, min(40, ceil(length / 4.)))
                    parameters = sorted({t for t, _ in source} | {i / count for i in range(count + 1)})
                    source = [(t, geometry.point_at(shape.piece, index, t)) for t in parameters]
                samples = [(geometry.edge_distance_at_parameter(shape.piece, index, t), _world(role, document, pid, xy))
                           for t, xy in source]
            points = [(mm, _project(region, view, world), (view.view_matrix @ Vector(world)).z)
                      for mm, world in samples]
            projected.append((pid, edge['id'], length, points))
        if role == '2D':
            new_pieces[pid] = shape, layout, projected[first:]
    _screens[token] = key, snapshot, projected, cache_source, new_pieces
    return projected


def _pick(context, role, pixel, anchor=None, allowed=None):
    best, hit = None, None
    active = context.scene.gpw_ui.active_id
    for pid, edge, length, path in _screen_edges(context, role):
        if not _visible(context, pid, role) or (anchor and (anchor.piece, anchor.edge) != (pid, edge)):
            continue
        if allowed is not None and (pid, edge) not in allowed:
            continue
        start, end = path[0][1], path[-1][1]
        near_start = snapping.distance(pixel, start) if start is not None else float('inf')
        near_end = snapping.distance(pixel, end) if end is not None else float('inf')
        for (a, p, za), (b, q, zb) in zip(path, path[1:]):
            if p is None or q is None:
                continue
            point, unit = snapping.nearest_on_segment(pixel, p, q)
            gap = snapping.distance(pixel, point)
            if gap > _RADIUS:
                continue
            depth = za + (zb - za) * unit
            order = (round(gap / .7), -depth if role == '3D' else 0., pid != active, gap, pid, edge)
            if best is None or order < best:
                mm = a + (b - a) * unit
                if min(near_start, near_end) < 4.:
                    mm = length if near_end < near_start else 0.
                hit = Hit(pid, edge, min(length, max(0., round(mm, 3))), length, near_end < near_start)
                best = order
    return hit


def _source_chart(document, side):
    piece = document['pieces'].get(side['piece'])
    if piece is None:
        raise ValueError('这条缝的原裁片已不存在。')
    indices = {edge['id']: i for i, edge in enumerate(piece['edges'])}
    whole = dict(side, start_mm=None, end_mm=None, reverse=False)
    offsets = {}
    length = 0.
    for eid, start, end in seams.resolved_side(document, whole):
        i = indices[eid]
        edge_start = geometry.edge_distance_at_parameter(piece, i, start)
        edge_end = geometry.edge_distance_at_parameter(piece, i, end)
        offsets[(side['piece'], eid)] = length - edge_start
        length += edge_end - edge_start
    return offsets, length


def _range_values(side, length):
    lo, hi = side['start_mm'], side['end_mm']
    lo, hi = 0. if lo is None else lo, length if hi is None else hi
    return (hi, lo) if side['reverse'] else (lo, hi)


def _replace_range(side, start, end, length):
    if min(start, end) < 0. or max(start, end) - length > 1e-4 or abs(start - end) < .001:
        raise ValueError(f'沿边起止须不同，并位于 0 到 {length:.3f} mm。')
    if bool(end < start) != side['reverse']:
        raise ValueError('端点不可越过另一端；若要翻转 B 岸，请使用 F。')
    lo, hi = sorted((min(start, length), min(end, length)))
    return dict(side, start_mm=None if lo == 0. and side['start_mm'] is None else lo,
                end_mm=None if hi == length and side['end_mm'] is None else hi)


def _endpoint_candidate(context, draft, role, pixel):
    location = draft.endpoint
    document = api.view(context.scene)
    seam = document['seams'].get(location.sid)
    if seam is None:
        raise ValueError('这条缝已不存在。')
    side = seam[location.coast]
    offsets, length = _source_chart(document, side)
    hit = _pick(context, role, pixel, allowed=offsets)
    if hit is None:
        raise ValueError('请在同一岸的原边上点新位置。')
    start, end = _range_values(side, length)
    values = [start, end]
    values[location.end] = min(length, hit.mm + offsets[(hit.piece, hit.edge)])
    return _replace_range(side, *values, length)


def _aligned_hit(context, draft, role, hit, pixel, event):
    old = draft.alignment
    draft.alignment = None
    bypass = event.value == 'PRESS' if event.type in {'LEFT_ALT', 'RIGHT_ALT'} else event.alt
    if (hit is None or not context.scene.gpw_seam_align or role != '2D' or not draft.local or draft.a is None or bypass):
        return hit, old is not None
    from . import seam_alignment

    document = api.view(context.scene)
    def project(pid, xy):
        return _project(context.region, context.region_data, _world(role, document, pid, xy))

    alignment = seam_alignment.snap(document, draft.a, hit.piece, hit.edge, pixel, project,
                                    anchor_mm=draft.anchor.mm if draft.anchor else None)
    draft.alignment = alignment
    return (replace(hit, mm=alignment.mm), alignment != old) if alignment else (hit, old is not None)


def _b_side(draft):
    if draft.b is not None:
        return draft.b
    hover = draft.hover
    if draft.a is None or hover is None:
        return None
    if draft.local:
        if draft.anchor is None or abs(hover.mm - draft.anchor.mm) < .001:
            return None
        side = hover.span(draft.anchor.mm, hover.mm)
    else:
        side = hover.whole()
    return dict(side, reverse=bool(side['reverse']) != draft.flip)


def _refresh(scene, draft):
    draft.preview = None
    b = _b_side(draft)
    if draft.a is not None and b is not None:
        try:
            draft.preview = seams.preview(scene, draft.a, b)
        except ValueError as exc:
            draft.error = str(exc)


def _hover_key(hit, local):
    if hit is None or local:
        return hit
    return hit.piece, hit.edge, hit.reverse


def _redraw(context):
    from . import canvas
    canvas.redraw(context)


def observe(context, event):
    from . import canvas

    scene = context.scene
    if context.region.type != 'WINDOW' or not context.region_data:
        return
    draft = _draft(scene)
    region = context.region
    pixel = canvas._mouse(event, region)
    occupied = any(left <= pixel[0] < left + width and bottom <= pixel[1] < bottom + height
                   for _, _, (left, bottom, width, height) in workspace._toolbar_rows(context))
    role = workspace.role(context)
    clear = not occupied and canvas._inside_canvas(event, context.area, region)
    bypass = event.value == 'PRESS' if event.type in {'LEFT_ALT', 'RIGHT_ALT'} else event.alt
    existing = _existing_hits(context, role, pixel) if clear and not pending(scene) and not bypass else ()
    hover_seam = existing[0].sid if existing else ''
    redraw = hover_seam != draft.hover_seam
    draft.hover_seam = hover_seam
    if live_cloth.state(scene) == 'RUNNING' or draft.edited or draft.b is not None:
        if redraw:
            _redraw(context)
        return
    if draft.endpoint:
        if clear:
            try:
                side = _endpoint_candidate(context, draft, role, pixel)
                draft.preview = _edit_preview(scene, draft.endpoint.sid, draft.endpoint.coast, side)
                draft.error = ''
            except ValueError as exc:
                draft.preview, draft.error = None, str(exc)
        else:
            draft.preview = None
        _redraw(context)
        return
    hit = _pick(context, role, pixel, draft.anchor) if clear and not existing else None
    hit, alignment_moved = _aligned_hit(context, draft, role, hit, pixel, event)
    if _hover_key(hit, draft.local) != _hover_key(draft.hover, draft.local):
        draft.hover = hit
        draft.error = ''
        _refresh(scene, draft)
        redraw = True
    if redraw or alignment_moved:
        _redraw(context)


def _store(context, draft, b, *, ease=False):
    _editing(context.scene)
    result = seams.put(context.scene, {'a': draft.a, 'b': b, 'ease_confirmed': ease}, actor='ui')
    draft.selected = result['id']
    cancel(context.scene)
    _redraw(context)


def _edit_preview(scene, sid, coast, side):
    seam = api.view(scene)['seams'].get(sid)
    if seam is None:
        raise ValueError('这条缝已不存在。')
    a = side if coast == 'a' else seam['a']
    b = side if coast == 'b' else seam['b']
    return seams.preview(scene, a, b, exclude=sid, enabled=seam['enabled'])


def _store_edit(context, draft, sid, preview, *, ease=False):
    scene = context.scene
    _editing(scene)
    seam = api.view(scene)['seams'].get(sid)
    if seam is None:
        raise ValueError('这条缝已不存在。')
    if preview['a'] != seam['a'] or preview['b'] != seam['b']:
        seams.put(scene, {'id': sid, 'a': preview['a'], 'b': preview['b'], 'ease_confirmed': ease}, actor='ui')
    draft.selected = sid
    cancel(scene)
    _redraw(context)


def _complete_edit(context, draft, sid, coast, side):
    result = _edit_preview(context.scene, sid, coast, side)
    old = api.view(context.scene)['seams'][sid]
    if result['a'] != old['a'] or result['b'] != old['b']:
        if result['needs_ease']:
            draft.edited = sid, result, api.view(context.scene)['revision']
            draft.preview, draft.error = result, ''
            draft.endpoint = None
            return
    _store_edit(context, draft, sid, result)


def _finish(context, draft, side):
    draft.anchor = None
    if draft.a is None:
        draft.a = side
        draft.hover = None
        draft.error = ''
        return
    b = dict(side, reverse=bool(side['reverse']) != draft.flip)
    preview = seams.preview(context.scene, draft.a, b)
    if preview['needs_ease']:
        draft.b, draft.preview = b, preview
    else:
        _store(context, draft, b)


def click(context, event, pixel):
    if event.ctrl or event.shift or event.oskey:
        return {'PASS_THROUGH'}
    scene, role = context.scene, workspace.role(context)
    draft = _draft(scene)
    try:
        if not pending(scene) and not event.alt:
            hits = _existing_hits(context, role, pixel)
            if hits:
                ids = [hit.sid for hit in hits]
                current = draft.selected
                hit = hits[(ids.index(current) + 1) % len(hits)] if current in ids and len(hits) > 1 else hits[0]
                draft.selected, draft.hover, draft.error = hit.sid, None, ''
                if current == hit.sid and hit.end >= 0:
                    _editing(scene)
                    draft.endpoint = hit
                _redraw(context)
                return {'FINISHED'}
        _editing(scene)
        if draft.b is not None or draft.edited:
            return {'FINISHED'}
        if draft.endpoint:
            side = _endpoint_candidate(context, draft, role, pixel)
            _complete_edit(context, draft, draft.endpoint.sid, draft.endpoint.coast, side)
            _redraw(context)
            return {'FINISHED'}
        hit = _pick(context, role, pixel, draft.anchor)
        hit, _ = _aligned_hit(context, draft, role, hit, pixel, event)
        if hit is None:
            draft.error = '请在同一边选择终点。' if draft.anchor else '请点靠近起点的裁片边。'
            if not pending(scene):
                draft.selected = ''
        elif not draft.local:
            draft.error = ''
            _finish(context, draft, hit.whole())
        elif draft.anchor is None:
            draft.anchor, draft.hover, draft.error = hit, hit, ''
        elif abs(draft.anchor.mm - hit.mm) <= .001:
            raise ValueError('起点和终点需要间隔。')
        else:
            draft.error = ''
            _finish(context, draft, hit.span(draft.anchor.mm, hit.mm))
    except ValueError as exc:
        draft.error = str(exc)
    _redraw(context)
    return {'FINISHED'}


def key(context, event):
    if event.value != 'PRESS' or event.is_repeat or event.ctrl or event.alt or event.shift or event.oskey:
        return False
    scene = context.scene
    if event.type == 'F':
        bpy.ops.gpw.seam_action(action='FLIP')
        return True
    draft = _draft(scene)
    if event.type == 'ESC' and (pending(scene) or draft.selected):
        if pending(scene):
            cancel(scene)
        else:
            draft.selected = ''
        _redraw(context)
        return True
    if event.type in {'RET', 'NUMPAD_ENTER'} and (draft.b is not None or draft.edited):
        bpy.ops.gpw.seam_action(action='EASE')
        return True
    return False


def _length_text(data):
    return (f"A {data['length_a_mm']:.2f} mm   B {data['length_b_mm']:.2f} mm   "
            f"差 {data['difference_mm']:.2f} mm / {data['percent']:.2f}%")


def _points(scene, role, document, side, frame, seam_id=None, coast=None):
    cache_key = (scene.session_uid, role)
    stamp = (document['revision'], frame, _fold_spacings(scene, role, document) if not frame else ())
    snapshot = _surface_snapshot(scene, frame)
    cached = _samples.get(cache_key)
    if cached is None or cached[0] != stamp or cached[1] is not snapshot:
        cached = _samples[cache_key] = stamp, snapshot, {}
    signature = (side['piece'], side.get('edge'), tuple(side.get('chain') or ()),
                 tuple(tuple(source) for source in (side.get('chain_sources') or ())),
                 side.get('start_mm'), side.get('end_mm'), side.get('reverse'),
                 side.get('source_start'), side.get('source_end'), seam_id, coast)
    if signature in cached[2]:
        return cached[2][signature]
    stations = ()
    if seam_id and coast == 'b':
        run = live_cloth._session(scene) if role == '3D' and frame else None
        source = run.document if run else document
        plan = source['notch_plans'].get(seam_id)
        seam = source['seams'].get(seam_id)
        if seam and plan and plan['enabled'] and plan['valid']:
            stations = tuple(tuple(station) for station in plan['stations'])
    count = 20
    points = []
    for i in range(count + 1):
        fraction = i / count
        if stations:
            fraction = seam_solver.mapped_fraction(stations, fraction)
        point = None
        if role == '3D' and frame:
            if seam_id:
                point = live_cloth.seam_point(scene, seam_id, coast, fraction)
            if point is None:
                point = live_cloth.side_point(scene, side, fraction)
        if point is None:
            point = _world(role, document, side['piece'], seams.sample_side(document, side, fraction), scene)
        points.append(point)
    if len(cached[2]) >= 128:
        cached[2].clear()
    cached[2][signature] = points
    return points


def _with_alpha(color, alpha):
    return (*color[:3], alpha)


def _picked_endpoint(end, start, color):
    radius = 8. if start else 7.
    if start:
        placement_view._screen_disk(end, radius, _DARK)
        placement_view._screen_ring(end, radius - 1.1, _PICKED_RIM, 1.8)
        placement_view._screen_disk(end, 3.15, color)
        return
    x, y = end
    diamond = ((x - radius, y), (x, y + radius), (x + radius, y), (x, y - radius))
    border = tuple(zip(diamond, (*diamond[1:], diamond[0])))
    placement_view._screen_disk(end, 5.4, _DARK)
    placement_view._screen_lines(border, _DARK, 4.)
    placement_view._screen_lines(border, _PICKED_RIM, 1.75)
    placement_view._screen_disk(end, 2.55, color)


def _shore(path, other, suffix, color, style, clear, label, width, enabled, *, endpoint_prefix=''):
    picked = style == 'SELECTED'
    focused = style in {'SELECTED', 'HOVER', 'PREVIEW'}
    if picked:
        color = _PICKED_A if suffix == 'A' else _PICKED_B
        alpha, halo_width, stroke = 1., 8., 4.2
    elif focused:
        alpha, halo_width, stroke = (.88, 5., 2.5) if enabled else (.63, 4., 1.9)
    else:
        alpha, halo_width, stroke = (.55, 2.7, 1.45) if enabled else (.28, 2.7, 1.35)
    draw_color = _with_alpha(color, alpha)
    segments = [(a, b) for i, (a, b) in enumerate(zip(path, path[1:]))
                if a is not None and b is not None and (enabled or i % 2 == 0)
                and (clear(a) or clear(b))]
    placement_view._screen_lines(segments, _with_alpha(_DARK, .96 if picked else .68), halo_width)
    placement_view._screen_lines(segments, draw_color, stroke)
    for index, end in enumerate((path[0], path[-1]), 1):
        if end is None or not clear(end):
            continue
        if picked:
            _picked_endpoint(end, index == 1, color)
        else:
            placement_view._screen_disk(end, 4.5 if index == 1 else 3.0, _DARK)
            placement_view._screen_ring(end, 4.1 if index == 1 else 2.8, draw_color, 1.4)
        if picked or style == 'PREVIEW':
            dx, dy = 11 if picked else 7, 9 if suffix == 'A' else -17
            opposite = other[0 if index == 1 else -1] if picked and other else None
            if opposite is not None:
                x_gap, y_gap = snapping.subtract(end, opposite)
                if abs(x_gap) > abs(y_gap):
                    dx, dy = (11 if x_gap > 0 else -28), -5
                else:
                    dy = 11 if y_gap > 0 else -24
            label(f'{endpoint_prefix}{suffix}{index}', end[0] + dx, end[1] + dy,
                  size=12 if picked else 11, background=True, color=color, limit=width)
    # Draw a mid-path chevron that always follows the directed origin to its end.
    middle = len(path) // 2
    p, q = path[middle - 1:middle + 1]
    if p is None or q is None or not clear(q):
        return
    dx, dy = q[0] - p[0], q[1] - p[1]
    norm = hypot(dx, dy)
    if norm < 1e-5:
        return
    ux, uy = dx / norm, dy / norm
    x, y = q
    size = 12. if picked else 7. if focused else 5.
    first, last = path[0], path[-1]
    if first is not None and last is not None:
        size = min(size, max(3.5, snapping.distance(first, last) * .27))
    arms = [((x - size * (ux + sign * .62 * uy), y - size * (uy - sign * .62 * ux)), q)
            for sign in (-1, 1)]
    if picked:
        placement_view._screen_lines(arms, _DARK, 7.5)
    placement_view._screen_lines(arms, draw_color, 3.8 if picked else 2.2 if focused else 1.6)


def _paths(context, role, document, side_a, side_b, frame, seam_id=None):
    region, view = context.region, context.region_data
    paths = []
    for coast, side in (('a', side_a), ('b', side_b)):
        if side is None or not workspace.is_visible(context, side['piece'], role):
            paths.append(None)
            continue
        try:
            points = _points(context.scene, role, document, side, frame, seam_id, coast)
        except (KeyError, ValueError):
            paths.append(None)
            continue
        paths.append([_project(region, view, point) for point in points])
    return paths


def _links(paths, emphasis):
    a, b = paths
    if not (a and b):
        return
    for fraction in ((0., .25, .5, .75, 1.) if emphasis else (0., .5, 1.)):
        p, q = a[round(fraction * (len(a) - 1))], b[round(fraction * (len(b) - 1))]
        if p is not None and q is not None:
            yield p, q


def _separate_selected_shores(paths):
    """Keep the two strokes legible when a joined seam projects almost to one line."""
    a, b = paths
    if not (a and b):
        return paths
    paired = [(p, q) for p, q in zip(a, b) if p is not None and q is not None]
    if len(paired) < 2 or sum(snapping.distance(p, q) < 12. for p, q in paired) < len(paired) * .65:
        return paths
    delta = snapping.subtract(paired[-1][0], paired[0][0])
    length = hypot(*delta)
    if length < 4.:
        return paths
    normal = (-delta[1] / length, delta[0] / length)
    across = max((snapping.dot(snapping.subtract(q, p), normal) for p, q in paired), key=abs)
    if across < -1.:
        normal = snapping.scale(normal, -1.)
    result = [[], []]
    for p, q in zip(a, b):
        if p is not None and q is not None:
            offset = snapping.scale(normal, max(0., 16. - snapping.distance(p, q)) * .5)
            p, q = snapping.subtract(p, offset), snapping.add(q, offset)
        result[0].append(p)
        result[1].append(q)
    return result


def _render(context, role, label, document, side_a, side_b, clear, width, frame,
            style='NORMAL', enabled=True, seam_id=None):
    paths = _paths(context, role, document, side_a, side_b, frame, seam_id)
    if style == 'CONTEXT':
        for path, color in zip(paths, (_A, _B)):
            if path:
                segments = [(a, b) for a, b in zip(path, path[1:])
                            if a and b and (clear(a) or clear(b))]
                placement_view._screen_lines(segments, _with_alpha(color, .28), 1.)
        return
    if frame and style == 'SELECTED':
        paths = _separate_selected_shores(paths)
    if enabled:
        links = [(p, q) for p, q in _links(paths, style in {'SELECTED', 'PREVIEW'}) if clear(p) and clear(q)]
        if style == 'SELECTED':
            placement_view._screen_lines(links, _DARK, 4.)
            placement_view._screen_lines(links, _PICKED_LINK, 2.1)
        else:
            alpha, stroke = (.66, 1.3) if style != 'NORMAL' else (.36, 1.)
            placement_view._screen_lines(links, (.88, .88, .56, alpha), stroke)
    for path, other, coast, color in zip(paths, reversed(paths), 'AB', (_A, _B)):
        if path:
            prefix = '端' if context.scene.gpw_ui.tool == 'NOTCH' else ''
            _shore(path, other, coast, color, style, clear, label, width, enabled, endpoint_prefix=prefix)


def _can_show_seam(record):
    return record.get('valid', True) or record.get('needs_ease_confirmation', False)


def _existing_hits(context, role, pixel, *, links_only=False):
    scene = context.scene
    if not scene.gpw_seams_show:
        return ()
    document = api.view(scene)
    frame = live_cloth.frame(scene) if role == '3D' else 0
    draft = _draft(scene)
    found = []
    for sid, record in document['seams'].items():
        if not _can_show_seam(record):
            continue
        paths = _paths(context, role, document, record['a'], record['b'], frame, sid)
        overlay = _separate_selected_shores(paths) if frame and sid == draft.selected else paths
        representations = (paths, overlay) if overlay is not paths else (paths,)
        best = None
        for displayed in representations:
            if not links_only:
                for coast, path in zip('ab', displayed):
                    if path is None:
                        continue
                    for index, point in enumerate((path[0], path[-1])):
                        if point is not None and (gap := snapping.distance(pixel, point)) <= 6.:
                            score = (gap - 3., 0, coast, index)
                            best = min(best, score) if best is not None else score
                    for p, q in zip(path, path[1:]):
                        if p is not None and q is not None:
                            nearest, _ = snapping.nearest_on_segment(pixel, p, q)
                            if (gap := snapping.distance(pixel, nearest)) <= 7.:
                                score = (gap, 1, coast, -1)
                                best = min(best, score) if best is not None else score
            if record['enabled']:
                for p, q in _links(displayed, sid == draft.selected):
                    nearest, fraction = snapping.nearest_on_segment(pixel, p, q)
                    if .16 <= fraction <= .84 and (gap := snapping.distance(pixel, nearest)) <= (4. if links_only else 6.):
                        score = (gap, 2, '', -1)
                        best = min(best, score) if best is not None else score
        if best is not None:
            found.append((best, sid))
    found.sort()
    if not found:
        return ()
    return tuple(SeamHit(sid, score[2], score[3]) for score, sid in found if score[0] <= found[0][0][0] + 2.8)


def quick_select(context, event, pixel):
    """Double-click correspondence in empty viewport space to enter seam mode."""
    from . import canvas

    scene, region, view = context.scene, context.region, context.region_data
    key = context.window.as_pointer(), context.area.as_pointer()
    if event.alt or event.ctrl or event.shift or event.oskey or live_cloth.state(scene) != 'IDLE':
        _quick_press.pop(key, None)
        return False
    role = workspace.role(context)
    hits = _existing_hits(context, role, pixel, links_only=True)
    if not hits:
        _quick_press.pop(key, None)
        return False
    if role == '2D':
        paper = canvas._paper(region, view, pixel)
        overlaps = paper is None or bool(canvas._pick_pieces(context, paper, .3)[2])
    else:
        overlaps = bool(placement_view.pick_pieces(context, region, view, pixel))
    if overlaps:
        _quick_press.pop(key, None)
        return False
    now = monotonic()
    sid = hits[0].sid
    prior = _quick_press.get(key)
    _quick_press[key] = sid, pixel, now
    if prior is None or prior[0] != sid or now - prior[2] > .45 or snapping.distance(pixel, prior[1]) > 7.:
        return False
    _quick_press.pop(key, None)
    workspace.set_tool(context, 'SEAM')
    if scene.gpw_ui.tool == 'SEAM':
        _draft(scene).selected = sid
        _redraw(context)
        return True
    return False


def _guidance(draft):
    if draft.b is not None or draft.edited:
        return '异长配缝 · 点「确认均分」或 Enter · Esc 取消'
    if draft.endpoint:
        return '已取端点 · 在同一岸原边点新位置 · Esc 取消'
    if draft.selected and not draft.a and not draft.anchor:
        return '点端点再点新位置 · 左栏可改区间 · Alt+点原边新配'
    coast = 'B' if draft.a else 'A'
    if draft.local:
        return f'点 {coast} 岸终点，或选「毫米起止」' if draft.anchor else f'点 {coast} 岸起点 · 同边两点或毫米输入'
    return f'点 {coast} 岸整边 · 靠近哪端，哪端为起点'


def _draw_alignment(context, role, label, document, frame, alignment, clear, width):
    region, view = context.region, context.region_data
    if role != '2D' or frame:
        return
    pid, xy = ((alignment.source_piece, alignment.source_xy) if alignment.kind == 'ALIGN'
               else (alignment.target_piece, alignment.anchor_xy))
    source = _project(region, view, _world(role, document, pid, xy))
    target = _project(region, view, _world(role, document, alignment.target_piece, alignment.target_xy))
    if source is None or target is None or not clear(source) or not clear(target):
        return
    placement_view._screen_lines(((source, target),), _SNAP, 2.)
    placement_view._screen_ring(source, 6., _SNAP, 1.6)
    placement_view._screen_ring(target, 8., _SNAP, 2.)
    label(alignment.label, target[0] + 10, target[1] + 14, size=11, background=True, color=_SNAP, limit=width)


def _draw_pick_point(context, role, document, frame, hit, clear, color):
    side = dict(hit.whole(), reverse=False)
    fraction = hit.mm / hit.length
    try:
        xy = seams.sample_side(document, side, fraction)
        world = live_cloth.side_point(context.scene, side, fraction) if frame else None
        pixel = _project(context.region, context.region_data, world or _world(role, document, hit.piece, xy, context.scene))
    except (KeyError, ValueError):
        return
    if pixel is not None and clear(pixel):
        placement_view._screen_ring(pixel, 8., color, 2.)


def _gap_text(scene, sid):
    if not sid or live_cloth.state(scene) != 'PAUSED':
        return ''
    old = _gaps.get(scene.session_uid)
    frame = live_cloth.frame(scene)
    points = _surface_snapshot(scene, frame)
    if old is not None and old[0] == sid and old[1] == frame and old[2] is points:
        return old[3]
    gaps = live_cloth.seam_gaps_mm(scene, sid, [i / 20. for i in range(21)])
    text = ''
    if len(gaps) == 21:
        i = max(range(21), key=gaps.__getitem__)
        place = '起点' if i == 0 else '终点' if i == 20 else f'沿缝 {i * 5}%'
        text = f'21 处最大缝隙 {gaps[i]:.2f} mm · {place}'
    _gaps[scene.session_uid] = sid, frame, points, text
    return text


def _inspection_token(scene):
    settings = scene.gpw_place
    ref = settings.reference
    run = live_cloth._session(scene)
    return (api.view(scene)['revision'], live_cloth.state(scene), live_cloth.frame(scene),
            run.owner if run else None, ref.session_uid if ref else None,
            settings.avatar_collision_enabled, settings.avatar_clearance_mm)


def _verify_inspection_avatar(uid, saved):
    """Check evaluated geometry outside drawing; ordinary viewport refreshes keep the result."""
    from . import avatar_reference
    scene = next((s for s in bpy.data.scenes if s.session_uid == uid), None)
    if scene is None or _inspections.get(uid) is not saved:
        return
    try:
        signature = avatar_reference.capture(scene, signature_only=True)
        if not signature or signature[2].hex() != saved['result']['avatar_geometry']:
            _inspections.pop(uid, None)
        else:
            saved['observed'] = avatar_reference._changes.get(uid)
    except ValueError:
        _inspections.pop(uid, None)
    saved['checking'] = False
    _redraw(bpy.context)


def _current_inspection(scene):
    from . import avatar_reference
    uid = scene.session_uid
    saved = _inspections.get(uid)
    if saved and saved['token'] == _inspection_token(scene):
        if saved['observed'] != avatar_reference._changes.get(uid):
            if not saved['checking']:
                saved['checking'] = True
                bpy.app.timers.register(lambda: _verify_inspection_avatar(uid, saved))
            return None
        return saved['result']
    _inspections.pop(scene.session_uid, None)
    return None


def inspection_rows(scene):
    if not scene.gpw_place.avatar_collision_enabled or not api.view(scene)['seams']:
        return ()
    result = _current_inspection(scene)
    if result is None:
        records = api.view(scene)['seams'].values()
        rows = [('ROUTE_CHECK', '检查缝路')] if any(seam['enabled'] for seam in records) else []
        if any(not seam['enabled'] for seam in records):
            rows.append(('ROUTE_PENDING', '检查待装缝'))
        return tuple(rows)
    inspected = result['seams']
    rows = []
    if result.get('pending_only'):
        if len(inspected) > 1:
            rows.append(('ROUTE_NEXT', '下一条待装缝'))
    elif sum(bool(row['blocked']) for row in inspected.values()) > 1:
        rows.append(('ROUTE_NEXT', '下一条受阻缝'))
    current = inspected.get(_draft(scene).selected)
    if current and not current['enabled'] and live_cloth.retry_frame(scene) is None:
        rows.append(('ROUTE_ENABLE', '启用这条缝'))
    rows.append(('ROUTE_CLOSE', '收起缝路检查'))
    return tuple(rows)


def _inspect_action(scene, draft, action, sid):
    if action == 'ROUTE_ENABLE':
        result = _current_inspection(scene)
        row = result['seams'].get(sid) if result else None
        if not row or not row.get('preview_key'):
            raise ValueError('请先检查并选中一条待装缝。')
        api.enable_inspected_seam(scene, sid, row['preview_key'], actor='ui')
        _inspections.pop(scene.session_uid, None)
        draft.error = ''
        return
    if action == 'ROUTE_CLOSE':
        _inspections.pop(scene.session_uid, None)
        return
    if action == 'ROUTE_NEXT':
        result = _current_inspection(scene)
        if result is None:
            raise ValueError('摆位或布面已改变，请重新检查缝路。')
    else:
        if action == 'ROUTE_PENDING':
            ids = [key for key, seam in api.view(scene)['seams'].items() if not seam['enabled']]
            result = api.inspect_seam_routes(scene, ids, include_disabled=True)
            result['pending_only'] = True
        else:
            result = api.inspect_seam_routes(scene, sid if action == 'ROUTE_ONE' else None,
                                              include_disabled=action == 'ROUTE_ONE')
        if not result['seams']:
            raise ValueError(next(iter(result['skipped'].values()), '没有可检查的配缝。'))
        from . import avatar_reference
        _inspections[scene.session_uid] = dict(token=_inspection_token(scene), result=result,
                                               observed=avatar_reference._changes.get(scene.session_uid),
                                               checking=False)
    rows = result['seams']
    blocked = sorted((key for key in rows if rows[key]['blocked']),
                     key=lambda key: (-len(rows[key]['blocked']), -rows[key]['max_gap_mm'], key))
    ordered = blocked
    if result.get('pending_only'):
        ordered = blocked + sorted(key for key in rows if key not in blocked)
    if action == 'ROUTE_NEXT' and ordered:
        index = ordered.index(draft.selected) + 1 if draft.selected in ordered else 0
        draft.selected = ordered[index % len(ordered)]
    elif action == 'ROUTE_ONE' or sid in ordered:
        draft.selected = sid
    else:
        draft.selected = blocked[0] if blocked else max(rows, key=lambda key: rows[key]['max_gap_mm'])
    if not scene.gpw_seams_show:
        scene.gpw_seams_show = True
    draft.error = ''


def _draw_inspection(context, role, label, document, sid, clear, width, result):
    if not result or sid not in result['seams']:
        return
    row = result['seams'][sid]
    blocked = [row['stations'][i] for i in row['blocked']]
    count = len(blocked)
    total = sum(bool(seam['blocked']) for seam in result['seams'].values())
    shown = f'直连穿人台 {count}/21 处' if count else '21 处直连均畅通'
    if not row['enabled']:
        shown = '待装 · ' + shown
    label(f"{shown} · 最宽 {row['max_gap_mm']:.1f} mm", 12, 80, background=True,
          color=_ERROR if count else _SNAP, limit=width)
    if len(result['seams']) > 1 or result['skipped']:
        label(f"已查 {len(result['seams'])} 条 · 受阻 {total} 条 · 跳过 {len(result['skipped'])} 条",
              12, 127, background=True, limit=width)
    def project(xyz):
        return _project(context.region, context.region_data, xyz)
    strokes, marks = [], []
    for station in blocked:
        if role == '3D':
            if not all(workspace.is_visible(context, station[coast]['piece'], role) for coast in ('a','b')):
                continue
            a, b = (project(station[coast]['world_m']) for coast in ('a', 'b'))
            if a and b and clear(a) and clear(b):
                strokes.append((a,b))
            marks.append(project(station['hit_world_m']))
        else:
            for coast in ('a','b'):
                s = station[coast]
                if workspace.is_visible(context, s['piece'], role):
                    marks.append(project(_world(role, document, s['piece'], s['paper_mm'])))
    placement_view._screen_lines(strokes, _DARK, 4.)
    placement_view._screen_lines(strokes, _with_alpha(_ERROR, .68), 1.5)
    for mark in marks:
        if mark and clear(mark):
            placement_view._screen_disk(mark, 3.8, _DARK)
            placement_view._screen_disk(mark, 2.5, _ERROR)
    if role == '3D' and blocked and any(mark and clear(mark) for mark in marks):
        worst = max(blocked, key=lambda station: station['gap_mm'])
        point = project(worst['hit_world_m'])
        if point and clear(point):
            placement_view._screen_ring(point, 8., _PICKED_RIM, 2.)
            label('人台交点', point[0] + 10, point[1] + 8, background=True, color=_ERROR, limit=width)


def draw(context, role, label):
    from . import canvas

    scene, region, view = context.scene, context.region, context.region_data
    tool = scene.gpw_ui.tool == 'SEAM'
    if not tool and not scene.gpw_seams_show:
        return
    draft = _draft(scene)
    document = api.view(scene)
    records = document.get('seams') or {}
    if not records and not tool:
        return
    playback = live_cloth.state(scene)
    frame = live_cloth.frame(scene) if role == '3D' and playback != 'IDLE' else 0
    width = placement_view.overlay_width(context, region, 36)
    clear = canvas._mark_gutter(context, width, region.height)
    editing = draft.edited[0] if draft.edited else draft.endpoint.sid if draft.endpoint and draft.preview else ''
    selected = records.get(draft.selected)
    inspection = _current_inspection(scene) if scene.gpw_seams_show and selected and not pending(scene) else None
    if scene.gpw_seams_show:
        for sid, record in records.items():
            if sid not in {editing, draft.selected} and _can_show_seam(record):
                _render(context, role, label, document, record['a'], record['b'], clear, width, frame,
                        style='HOVER' if sid == draft.hover_seam else 'CONTEXT' if inspection else 'NORMAL',
                        enabled=record['enabled'], seam_id=sid)
    if tool and not editing:
        a, b = draft.a, _b_side(draft)
        if a is None and draft.hover is not None:
            hit = draft.hover
            if not draft.local:
                a = hit.whole()
            elif draft.anchor and abs(draft.anchor.mm - hit.mm) > .001:
                a = hit.span(draft.anchor.mm, hit.mm)
        if a is not None or b is not None:
            _render(context, role, label, document, a, b, clear, width, frame, style='PREVIEW')
    if editing:
        _render(context, role, label, document, draft.preview['a'], draft.preview['b'], clear, width, frame,
                style='SELECTED')
    elif scene.gpw_seams_show and selected and _can_show_seam(selected):
        _render(context, role, label, document, selected['a'], selected['b'], clear, width, frame,
                style='SELECTED', enabled=selected['enabled'], seam_id=draft.selected)
    if selected:
        flag = ' · 已启用' if selected['enabled'] else ' · 已停用'
        label(f"已选配缝 · {selected['name']}{flag}", 12, 58, size=14,
              background=True, color=_PICKED_RIM, limit=placement_view.overlay_width(context, region, 58))
        if role == '3D' and playback == 'PAUSED' and not inspection:
            label(_gap_text(scene, draft.selected), 12, 80, background=True, color=_A,
                  limit=placement_view.overlay_width(context, region, 80))
        if inspection:
            _draw_inspection(context, role, label, document, draft.selected, clear, width, inspection)
    if not tool:
        return
    if draft.alignment:
        _draw_alignment(context, role, label, document, frame, draft.alignment, clear, width)
    if draft.local and not editing and draft.b is None:
        point = draft.anchor or draft.hover
        if point:
            _draw_pick_point(context, role, document, frame, point, clear, _B if draft.a else _A)
    metrics = draft.preview
    if not metrics and selected and not pending(scene) and selected.get('needs_ease_confirmation'):
        metrics = selected
    summary = draft.error or (_length_text(metrics) if metrics else '')
    if summary:
        label(summary, 12, 35, background=True, color=_ERROR if draft.error else _A, limit=width)
    feedback = '空格暂停后可修改配缝。' if playback == 'RUNNING' else _guidance(draft)
    label(feedback, 12, 12, background=True, limit=width)


class GPW_OT_seam_action(bpy.types.Operator):
    bl_idname = 'gpw.seam_action'
    bl_label = '配缝操作'
    bl_description = '在两张裁片净边之间建立、反向、启停、删除配缝或检查三维缝路'
    bl_options = {'INTERNAL'}

    action: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    seam_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return workspace.role(context) is not None

    def invoke(self, context, event):
        if self.action == 'DELETE':
            sid = self.seam_id or _draft(context.scene).selected
            seam = api.view(context.scene)['seams'].get(sid)
            if seam is not None:
                self.seam_id = sid
                return context.window_manager.invoke_confirm(self, event, title=f"删除「{seam['name']}」？",
                                                             confirm_text='删除缝')
        return self.execute(context)

    def execute(self, context):
        scene = context.scene
        draft = _draft(scene)
        action = self.action
        sid = self.seam_id or draft.selected
        try:
            if action == 'TOGGLE' and sid:
                seam = api.view(scene)['seams'].get(sid)
                if seam is None:
                    raise ValueError('这条缝已不存在。')
                action = 'DISABLE' if seam['enabled'] else 'ENABLE'
            if action.startswith('ROUTE_'):
                _inspect_action(scene, draft, action, sid)
            elif action == 'VISIBILITY':
                scene.gpw_seams_show = not scene.gpw_seams_show
            elif action == 'ALIGN':
                scene.gpw_seam_align = not scene.gpw_seam_align
                if not scene.gpw_seam_align:
                    draft.alignment, draft.hover = None, None
                    if draft.b is None and not draft.edited and not draft.endpoint:
                        draft.preview = None
            elif action == 'SELECT':
                draft.selected = sid
                cancel(scene)
            elif action == 'CANCEL':
                cancel(scene)
            elif action == 'MODE':
                cancel(scene)
                _draft(scene).local = not draft.local
            elif action == 'EASE' and sid and (self.seam_id or not pending(scene)):
                _editing(scene)
                seam = api.view(scene)['seams'].get(sid)
                if not seam or not seam.get('needs_ease_confirmation'):
                    raise ValueError('当前配缝没有待确认的余量。')
                seams.put(scene, {'id': sid, 'ease_confirmed': True}, actor='ui')
                draft.selected = sid
                cancel(scene)
            elif action == 'EASE' and draft.b is not None:
                _store(context, draft, draft.b, ease=True)
            elif action == 'EASE' and draft.edited:
                target, preview, revision = draft.edited
                if api.view(scene)['revision'] != revision:
                    draft.edited, draft.preview = None, None
                    raise ValueError('纸样或配缝已经改变，请重新选择区间后确认。')
                _store_edit(context, draft, target, preview, ease=True)
            elif action == 'FLIP' and not self.seam_id and pending(scene):
                _editing(scene)
                if draft.endpoint or draft.edited:
                    raise ValueError('请先确认或取消正在修改的区间。')
                if draft.a is None:
                    raise ValueError('先完成 A 岸，再翻转 B 岸。')
                draft.flip = not draft.flip
                if draft.b is not None:
                    draft.b = dict(draft.b, reverse=not draft.b['reverse'])
                draft.error = ''
                _refresh(scene, draft)
            elif action in {'FLIP', 'DISABLE', 'ENABLE', 'DELETE'} and sid:
                _editing(scene)
                seams.change(scene, sid, action, actor='ui')
                draft.selected = '' if action == 'DELETE' else sid
                cancel(scene)
            else:
                raise ValueError('请先配好 A 岸，或在缝清单选一条缝。')
        except ValueError as exc:
            draft.error = str(exc)
            self.report({'WARNING'}, str(exc))
            _redraw(context)
            return {'CANCELLED'}
        _redraw(context)
        return {'FINISHED'}


def _button(layout, action, text='', icon='NONE', sid=''):
    button = layout.operator(GPW_OT_seam_action.bl_idname, text=text, icon=icon)
    button.action, button.seam_id = action, sid


from functools import lru_cache


@lru_cache(maxsize=None)
def _layer_choice(key,label):
    return key,label,key


def _layer_pieces(operator, context):
    if context is None:
        return []
    doc = api.view(context.scene)
    base = doc['seams'].get(operator.base_id, {})
    occupied = {base[s]['piece'] for s in ('a','b') if s in base}
    return [_layer_choice(key,p['name']) for key,p in doc['pieces'].items() if key not in occupied]


def _layer_edges(operator, context):
    if context is None:
        return []
    piece = api.view(context.scene)['pieces'].get(operator.piece, {})
    return [_layer_choice(edge['id'],edge['id']) for edge in piece.get('edges',())]


class GPW_OT_attach_third_ply(bpy.types.Operator):
    bl_idname = 'gpw.attach_third_ply'
    bl_label = '加入第三层同缝'
    bl_description = '将第三张裁片净边加入当前配缝，实现三层同缝合拢'
    bl_options = {'REGISTER'}
    base_id: StringProperty(options={'HIDDEN'})
    pleat_head: StringProperty(options={'HIDDEN'})
    coast: EnumProperty(name='共同净边', items=(('a','基础缝 A 岸',''),('b','基础缝 B 岸','')))
    piece: EnumProperty(name='第三片', items=_layer_pieces)
    edge: EnumProperty(name='第三片净边', items=_layer_edges)
    reverse: BoolProperty(name='翻转第三边方向')
    use_range: BoolProperty(name='只用第三边的一段')
    ease_confirmed: BoolProperty(name='确认将第三片的净长差沿整段均分')
    start_mm: FloatProperty(name='起点 mm', min=0.0)
    end_mm: FloatProperty(name='终点 mm', min=0.0)

    def invoke(self, context, _event):
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        row = api.view(context.scene)['seams'].get(self.base_id)
        if row:
            self.layout.label(text=row['name'])
            for side in ('a','b'):
                self.layout.label(text=f"{side.upper()}  {row[side]['piece']} / {row[side]['edge']}")
        if self.pleat_head:
            self.layout.label(text='沿整段折后接收带夹入里层')
        else:
            self.layout.prop(self,'coast')
        for prop in ('piece','edge','reverse','use_range'):
            self.layout.prop(self, prop)
        if self.use_range:
            self.layout.prop(self,'start_mm')
            self.layout.prop(self,'end_mm')
        self.layout.prop(self,'ease_confirmed')

    def execute(self, context):
        try:
            _editing(context.scene)
            side = dict(piece=self.piece, edge=self.edge, reverse=self.reverse)
            if self.use_range:
                side.update(start_mm=self.start_mm, end_mm=self.end_mm)
            if self.pleat_head:
                result = seams.attach_pleat_lining(context.scene,self.pleat_head,side,ease_confirmed=self.ease_confirmed,actor='ui')
            else:
                result = seams.attach_third_ply(context.scene,self.base_id,self.coast,side,ease_confirmed=self.ease_confirmed,actor='ui')
            _draft(context.scene).selected = result['id']
        except (ValueError, KeyError) as error:
            self.report({'ERROR'},str(error))
            return {'CANCELLED'}
        _redraw(context)
        return {'FINISHED'}


class GPW_OT_seam_tools(bpy.types.Operator):
    bl_idname = 'gpw.seam_tools'
    bl_label = '缝清单'
    bl_description = '弹出全部配缝清单，支持逐条启用、反向、改名与删除'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return GPW_OT_seam_action.poll(context)

    def invoke(self, context, _event):
        return context.window_manager.invoke_popup(self, width=420)

    def execute(self, _context):
        return {'FINISHED'}

    def draw(self, context):
        scene = context.scene
        draft = _draft(scene)
        layout = self.layout
        layout.prop(scene, 'gpw_seams_show', text='显示缝线与对应方向')
        records = api.view(scene).get('seams') or {}
        if not records:
            layout.label(text='暂无已确认的缝。', icon='INFO')
        running = live_cloth.state(scene) == 'RUNNING'
        if running:
            layout.label(text='空格暂停后可翻转或编辑缝。', icon='INFO')
        for sid, seam in records.items():
            box = layout.box()
            row = box.row(align=True)
            status = 'ERROR' if not seam.get('valid', True) else 'CHECKBOX_HLT' if seam['enabled'] else 'CHECKBOX_DEHLT'
            _button(row, 'SELECT', seam['name'], icon=status, sid=sid)
            if draft.selected == sid:
                row.label(text='已选')
                if not running and not seam.get('third_ply') and not any((rec.get('third_ply') or {}).get('base')==sid for rec in records.values()):
                    head = next((key for key,value in api.view(scene).get('pleat_receivers',{}).items() if sid in value['seams']),None)
                    attached = head is not None and any((rec.get('third_ply') or {}).get('pleat_head')==head for rec in records.values())
                    if not attached:
                        op = box.operator('gpw.attach_third_ply',text='夹入褶头里层' if head else '加入第三层同缝')
                        op.base_id = sid
                        op.pleat_head = head or ''
            if seam.get('third_ply'):
                link = seam['third_ply']
                box.label(text=f"褶头接收带 · {link['pleat_head']}" if 'pleat_head' in link else f"夹缝第三层 · {link['base']} / {link['coast'].upper()}")
            if draft.selected == sid:
                if not running and scene.gpw_place.avatar_collision_enabled:
                    _button(box, 'ROUTE_ONE', '检查这条缝是否被人台挡住', 'VIEWZOOM', sid)
                gap = _gap_text(scene, sid)
                if gap:
                    box.label(text=gap)
            commands = box.row(align=True)
            commands.enabled = not running
            _button(commands, 'FLIP', '翻转 B', 'ARROW_LEFTRIGHT', sid)
            if seam['enabled']:
                _button(commands, 'DISABLE', '停用', 'PAUSE', sid)
            else:
                _button(commands, 'ENABLE', _enable_label(scene), 'PLAY', sid)
            _button(commands, 'DELETE', '删除缝', 'X', sid)
            if seam.get('needs_ease_confirmation'):
                box.label(text=_length_text(seam))
                confirm = box.row()
                confirm.enabled = not running and not pending(scene)
                _button(confirm, 'EASE', '确认均分', 'CHECKMARK', sid)
            elif seam.get('valid', True):
                box.label(text=f"A {seam['length_a_mm']:.2f} mm   B {seam['length_b_mm']:.2f} mm")
            if seam.get('message'):
                box.label(text=seam['message'], icon='INFO')


class GPW_OT_seam_range(bpy.types.Operator):
    bl_idname = 'gpw.seam_range'
    bl_label = '沿边毫米起止'
    bl_description = '输入毫米起止位置精确限定配缝仅覆盖净边的局部区段'
    bl_options = {'INTERNAL'}

    start_mm: FloatProperty(name='起点 (mm)', min=0., precision=3)
    end_mm: FloatProperty(name='终点 (mm)', min=0., precision=3)
    coast: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    seam_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return GPW_OT_seam_action.poll(context)

    def invoke(self, context, _event):
        draft = _draft(context.scene)
        try:
            _editing(context.scene)
            if self.coast:
                self.seam_id = self.seam_id or draft.selected
                document = api.view(context.scene)
                seam = document['seams'].get(self.seam_id)
                if seam is None or self.coast not in {'a', 'b'}:
                    raise ValueError('请先点击要修改的缝。')
                _, self._limit = _source_chart(document, seam[self.coast])
                self.start_mm, self.end_mm = _range_values(seam[self.coast], self._limit)
            else:
                if not draft.local or draft.anchor is None:
                    raise ValueError('局部配缝时先点本岸的边，再输入沿边起止。')
                self._limit = draft.anchor.length
                self.start_mm = draft.anchor.mm
                self.end_mm = self._limit if self.start_mm <= self._limit / 2. else 0.
        except ValueError as exc:
            self.report({'INFO'}, str(exc))
            return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self, width=328, confirm_text='应用此岸')

    def draw(self, context):
        draft = _draft(context.scene)
        layout = self.layout
        if self.coast or draft.anchor:
            coast = self.coast.upper() if self.coast else ('B' if draft.a else 'A')
            layout.label(text=f'{coast} 岸 · 从纸样原边起点 0 mm 计')
            guidance = '保留现有方向' if self.coast else '按起点至终点定向'
            layout.label(text=f'有效范围 0–{self._limit:.3f} mm，{guidance}')
        layout.prop(self, 'start_mm')
        layout.prop(self, 'end_mm')

    def execute(self, context):
        draft = _draft(context.scene)
        try:
            _editing(context.scene)
            a, b = self.start_mm, self.end_mm
            if self.coast:
                sid = self.seam_id or draft.selected
                document = api.view(context.scene)
                seam = document['seams'].get(sid)
                if seam is None or self.coast not in {'a', 'b'}:
                    raise ValueError('请先点击要修改的缝。')
                side = seam[self.coast]
                _, length = _source_chart(document, side)
                _complete_edit(context, draft, sid, self.coast, _replace_range(side, a, b, length))
            else:
                hit = draft.anchor
                if not draft.local or hit is None:
                    raise ValueError('请先在局部配缝中点选该岸边。')
                if max(a, b) - hit.length > 1e-4 or abs(a - b) < .001:
                    raise ValueError(f'沿边起止须不同，并位于 0 到 {hit.length:.3f} mm。')
                _finish(context, draft, hit.span(min(a, hit.length), min(b, hit.length)))
        except ValueError as exc:
            draft.error = str(exc)
            self.report({'WARNING'}, str(exc))
            _redraw(context)
            return {'CANCELLED'}
        _redraw(context)
        return {'FINISHED'}


class GPW_OT_seam_popup_release(bpy.types.Operator):
    bl_idname = 'gpw.seam_popup_release'
    bl_label = '打开工具设置'
    bl_description = '松开鼠标后打开配缝清单或沿边起止范围设置窗口'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return (context.window is not None and context.window.as_pointer() in _popup_press
                and context.region is not None and context.region.type == 'WINDOW'
                and workspace.role(context) in ('2D', '3D'))

    def invoke(self, context, event):
        armed = _popup_press.pop(context.window.as_pointer(), None)
        if armed is None or armed[0] != context.area.as_pointer():
            return {'PASS_THROUGH'}
        x, y = event.mouse_x - context.region.x, event.mouse_y - context.region.y
        for mode, _, (left, bottom, width, height) in workspace._toolbar_rows(context):
            if mode == armed[1] and left <= x < left + width and bottom <= y < bottom + height:
                armed[2](context, mode)
                return {'FINISHED'}
        return {'PASS_THROUGH'}


@persistent
def _clear(*_):
    _states.clear()
    _screens.clear()
    _samples.clear()
    _gaps.clear()
    _inspections.clear()
    _popup_press.clear()
    _quick_press.clear()


_HOOKS = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)


def register():
    try:
        for cls in (GPW_OT_seam_action, GPW_OT_attach_third_ply, GPW_OT_seam_tools, GPW_OT_seam_range, GPW_OT_seam_popup_release):
            bpy.utils.register_class(cls)
            _classes.append(cls)
        manager = bpy.context.window_manager
        config = manager.keyconfigs.addon if manager else None
        if config is not None:
            keymap = config.keymaps.new(name='3D View', space_type='VIEW_3D')
            item = keymap.keymap_items.new(GPW_OT_seam_popup_release.bl_idname, 'LEFTMOUSE', 'RELEASE', head=True)
            _keys.append((keymap, item))
        bpy.types.Scene.gpw_seams_show = BoolProperty(name='显示缝线', default=True, update=lambda _scene, ctx: _redraw(ctx))
        bpy.types.Scene.gpw_seam_align = BoolProperty(name='吸附 B 端点', default=True, update=lambda _scene, ctx: _redraw(ctx))
        for hook in _HOOKS:
            hook.append(_clear)
    except Exception:
        unregister()
        raise


def unregister():
    while _keys:
        keymap, item = _keys.pop()
        keymap.keymap_items.remove(item)
    for hook in _HOOKS:
        if _clear in hook:
            hook.remove(_clear)
    if hasattr(bpy.types.Scene, 'gpw_seams_show'):
        del bpy.types.Scene.gpw_seams_show
    if hasattr(bpy.types.Scene, 'gpw_seam_align'):
        del bpy.types.Scene.gpw_seam_align
    while _classes:
        bpy.utils.unregister_class(_classes.pop())
    _clear()
