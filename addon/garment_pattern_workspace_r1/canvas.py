"""Draw and edit paper patterns in the workspace's two native viewports."""

from dataclasses import dataclass, field
from math import ceil, cos, floor, isfinite, log10, sin, tau
from time import monotonic
from uuid import uuid4

import blf
import bpy
import gpu
from bpy.app.handlers import persistent
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from mathutils.geometry import tessellate_polygon

from . import api, geometry, gestures, placement_view, point_marks, simulation_view, snapping, worked_holes, workspace
from .snapping import add, distance, nearest_on_segment, scale, subtract


_MM = 0.001
_RADIUS = 10
_ORIGIN = (0.0, 0.0)
_DRAFT = (0.32, 0.92, 0.90, 1.0)
_MARKER = (1.0, 0.77, 0.36, 1.0)
_GUIDE = (0.46, 0.83, 0.99, 0.94)
_ERROR = (1.0, 0.42, 0.40, 1.0)
_TEXT = (0.90, 0.95, 0.98, 1.0)
_SNAP_TEXT = {
    'CLOSE': '闭合到起点', 'POINT': '端点', 'MID': '中点', 'EDGE': '边',
    'INTERSECTION': '交点', 'ALIGN': '方向对齐',
}
_ALT_KEYS = {'LEFT_ALT', 'RIGHT_ALT'}
_SHIFT_KEYS = {'LEFT_SHIFT', 'RIGHT_SHIFT'}
_GUIDE_EVENTS = {'MOUSEMOVE'} | _ALT_KEYS | _SHIFT_KEYS
_drafts = {}
_hover_drafts = {}
_drags = {}
_notices = {}
_scene_cache = {}
_pick_cycle = {}
_marker_layouts = {}
_hover_marks = {}
_hover_keymaps = []
_alignment_refs = {}
_draw_handlers = []
_registered = []
_shader = None
_BLF_FONT = 0


@dataclass
class Draft:
    id: str
    name: str
    vertices: list = field(default_factory=list)
    past: list = field(default_factory=list)
    redo: list = field(default_factory=list)
    target: object = None
    aim: tuple = None
    mouse: tuple = None
    selection_mouse: tuple = None
    cycle: int = 0
    candidate_count: int = 0
    lock_gap: float = 0.0
    blocked_target: object = None
    no_snap: bool = False
    ghost: object = None
    hover_length: str = ''
    failure: str = ''
    failure_edges: tuple = ()
    failure_points: tuple = ()
    held: object = None
    repair: int = None
    handle: tuple = _ORIGIN
    owner: object = None
    stage: object = None
    merge_preview: object = None
    alignment: object = None
    alignment_pin: object = None


@dataclass
class Drag:
    piece: dict
    revision: int
    mode: str
    start: tuple
    pixel: tuple
    index: int = 0
    handle: str = ''
    cursor: tuple = None
    handle_blocked: bool = False
    delta: tuple = _ORIGIN
    shape: object = None
    moved: bool = False
    mouse: tuple = None
    alignment: object = None
    alignment_pin: object = None
    guide_cycle: int = 0
    guide_mouse: tuple = None
    layout_gesture: object = None
    layout_aim: object = None
    layout_no_snap: bool = False
    layout_force: bool = False
    layout_lock_scene: object = None


def _scene_key(context):
    return context.scene.as_pointer()


def _world(point):
    return point[0] * _MM, 0.0, point[1] * _MM


def _vertices(points):
    return [Vector(_world(point)) for point in points]


def _data_point(value):
    return value['x'], value['y']


def _mouse(event, region):
    return event.mouse_x - region.x, event.mouse_y - region.y


def _guide_modifiers(event):
    no_snap = event.value == 'PRESS' if event.type in _ALT_KEYS else event.alt
    force = event.value == 'PRESS' if event.type in _SHIFT_KEYS else event.shift
    return no_snap, force


def _inside(pixel, region):
    return 0 <= pixel[0] < region.width and 0 <= pixel[1] < region.height


def _inside_canvas(event, area, region):
    if not _inside(_mouse(event, region), region):
        return False
    space = area.spaces.active
    occupied = {
        'UI': space.show_region_ui, 'TOOLS': space.show_region_toolbar,
        'HEADER': space.show_region_header, 'TOOL_HEADER': space.show_region_tool_header,
        'ASSET_SHELF': getattr(space, 'show_region_asset_shelf', False),
        'ASSET_SHELF_HEADER': getattr(space, 'show_region_asset_shelf', False),
    }
    return not any(
        occupied.get(other.type, False) and other.width > 1 and other.height > 1 and
        _inside(_mouse(event, other), other)
        for other in area.regions
    )


def _paper(region, rv3d, pixel):
    vector = view3d_utils.region_2d_to_vector_3d(region, rv3d, pixel)
    if abs(vector.y) < 1e-7:
        return None
    origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, pixel, clamp=2.0)
    factor = -origin.y / vector.y
    if rv3d.is_perspective and factor < 0.0:
        return None
    return (origin.x + vector.x * factor) / _MM, (origin.z + vector.z * factor) / _MM


def _pixel(region, rv3d, point):
    return view3d_utils.location_3d_to_region_2d(region, rv3d, _world(point))


def _pick_radius(region, rv3d, pixel, point):
    probes = (_paper(region, rv3d, (pixel[0] + _RADIUS, pixel[1])),
              _paper(region, rv3d, (pixel[0], pixel[1] + _RADIUS)))
    return max((distance(probe, point) for probe in probes if probe is not None), default=1.0)


def redraw(context=None):
    context = context or bpy.context
    scene = context.scene
    if scene is not None and getattr(scene, 'gpw_ui', None) and scene.gpw_ui.tool != 'DRAW':
        _hover_drafts.pop(_scene_key(context), None)
    wm = context.window_manager
    if wm is None:
        return
    for window in wm.windows:
        if window.screen is None:
            continue
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _sample(piece, index):
    start = _data_point(piece['points'][index])
    end = _data_point(piece['points'][(index + 1) % len(piece['points'])])
    points = [(0.0, start)]

    def subdivide(a, b, p, q, depth):
        m = (a + b) * 0.5
        samples = [(t, geometry.point_at(piece, index, t)) for t in ((a + m) * 0.5, m, (m + b) * 0.5)]
        error = max(distance(value, nearest_on_segment(value, p, q)[0]) for _, value in samples)
        if depth < 10 and error > 0.045:
            subdivide(a, m, p, samples[1][1], depth + 1)
            subdivide(m, b, samples[1][1], q, depth + 1)
        else:
            points.append((b, q))

    if piece['edges'][index]['kind'] == 'LINE':
        points.append((1.0, end))
    else:
        subdivide(0.0, 1.0, start, end, 0)
    return points


class Shape:
    def __init__(self, piece, fill=True, previous=None):
        self.piece = piece
        self.points = [_data_point(point) for point in piece['points']]
        self.samples = []
        self.lengths = {}
        for index, edge in enumerate(piece['edges']):
            end = (index + 1) % len(self.points)
            if (previous is not None and index < len(previous.samples) and
                    previous.piece['edges'][index] == edge and
                    previous.samples[index][0][1] == self.points[index] and
                    previous.samples[index][-1][1] == self.points[end]):
                self.samples.append(previous.samples[index])
                if index in previous.lengths:
                    self.lengths[index] = previous.lengths[index]
            else:
                self.samples.append(_sample(piece, index))
        self.boundary = [point for edge in self.samples for _, point in edge[:-1]]
        if self.samples and len(self.samples) < len(self.points):
            self.boundary.append(self.samples[-1][-1][1])
        self.lines = [
            point for edge in self.samples for a, b in zip(edge, edge[1:]) for _, point in (a, b)
        ]
        self.openings = [worked_holes.polygon(center, angle, length, length)
                         for _, center, angle, length in piece.get('worked_holes', ())]
        for loop in self.openings:
            self.lines.extend(point for edge in zip(loop, loop[1:] + loop[:1]) for point in edge)
        self.fill = fill and len(self.boundary) >= 3
        self.batches = {}
        self._perimeter = None
        self._index_points = None
        self._index_layout = None

    def perimeter(self):
        if self._perimeter is None:
            self._perimeter = sum(self.length(i) for i in range(len(self.samples)))
        return self._perimeter

    def length(self, index):
        if index not in self.lengths:
            self.lengths[index] = geometry.edge_length(self.piece, index)
        return self.lengths[index]

    def fill_geometry(self):
        if not self.openings:
            return self.boundary, tessellate_polygon([[Vector(point) for point in self.boundary]])
        from . import mesh_geometry

        vertices = list(self.boundary)
        loops = []
        for outline in self.openings:
            loops.append(list(range(len(vertices), len(vertices) + len(outline))))
            vertices.extend(outline)
        origin = self.boundary[0]
        area = mesh_geometry._loop_area(self.boundary, origin)
        try:
            faces = mesh_geometry._triangulate(vertices, len(self.boundary), origin, area, 1.0, [], loops)
        except mesh_geometry._CDTError:
            # An uncommitted outline may temporarily cross a slot. Keep its outline editable.
            faces = []
        return vertices, faces

    def batch(self, name):
        if name not in self.batches:
            if name == 'fill' and self.fill:
                vertices, triangles = self.fill_geometry()
                self.batches[name] = _batch('TRIS', _vertices(vertices), indices=triangles) if triangles else None
            elif name == 'lines':
                self.batches[name] = _batch('LINES', _vertices(self.lines))
            elif name == 'points':
                self.batches[name] = _batch('POINTS', _vertices(self.points))
        return self.batches.get(name)

    def snap_records(self, include_vertices=True):
        pid, layout = self.piece['id'], self.piece['layout']
        if include_vertices and self._index_layout == layout:
            return self._index_points
        records = []
        if include_vertices:
            records.extend(snapping.Target(add(xy, layout), 'POINT', (pid, point['id']))
                           for point, xy in zip(self.piece['points'], self.points))
        for edge_index, samples in enumerate(self.samples):
            edge = self.piece['edges'][edge_index]
            length = self.length(edge_index)
            if length > 1e-7:
                parameter = geometry.edge_parameter_at_distance(self.piece, edge_index, length / 2.0)
                middle = geometry.point_at(self.piece, edge_index, parameter)
                records.append(snapping.Target(add(middle, layout), 'MID', (pid, edge['id'])))
            records.extend(
                snapping.Span(pid, edge_index, add(a, layout), add(b, layout), t0, t1, edge['kind'] == 'LINE')
                for (t0, a), (t1, b) in zip(samples, samples[1:])
            )
        if include_vertices:
            self._index_layout = layout
            self._index_points = records
        return records


def _cached(context):
    key = _scene_key(context)
    document = api.view(context.scene)
    cached = _scene_cache.get(key)
    if cached is not None and cached[0] is document:
        return cached
    if cached is not None and cached[0]['pieces'] is document['pieces']:
        cached = document, cached[1], cached[2]
        _scene_cache[key] = cached
        return cached
    old_shapes = cached[1] if cached is not None else {}
    shapes = {}
    index = snapping.Index()
    for pid, piece in document['pieces'].items():
        old = old_shapes.get(pid)
        if old and all(old.piece.get(key) == piece.get(key) for key in ('points', 'edges', 'worked_holes')):
            shape = old
            shape.piece = piece
        else:
            shape = Shape(piece, previous=old)
        shapes[pid] = shape
        for record in shape.snap_records():
            index.insert(record)
    cached = document, shapes, index
    _scene_cache[key] = cached
    return cached


def _edge_world(shapes, piece, edge, t):
    data = shapes[piece].piece
    return add(geometry.point_at(data, edge, t), data['layout'])


def _draft(context):
    return _drafts.get(_scene_key(context))


def clear_pen_hover(scene):
    if scene is not None:
        _hover_drafts.pop(scene.as_pointer(), None)


def _visible_draft(context):
    return _draft(context) or _hover_drafts.get(_scene_key(context))


def has_draft(context):
    draft = _draft(context)
    return bool(draft and (draft.vertices or draft.redo))


def cancel_draft(context):
    _drafts.pop(_scene_key(context), None)
    clear_pen_hover(context.scene)
    workspace.clear_session_recovery(context.scene)
    redraw(context)


def draft_merge_preview(context):
    draft = _draft(context)
    return draft.merge_preview if draft is not None else None


def run_draft_merge(context, action='TOGGLE'):
    from . import draft_merge

    draft = _draft(context)
    if draft is None:
        return False
    if action == 'TOGGLE':
        action = 'CONFIRM' if draft.merge_preview is not None else 'PREVIEW'
    try:
        if action == 'PREVIEW':
            draft_merge.prepare(draft, pointer=draft.aim)
        elif action == 'CONFIRM':
            draft_merge.confirm(draft, before_change=_remember)
        elif action == 'CANCEL':
            draft_merge.cancel(draft)
        else:
            return False
    except ValueError as exc:
        _notices[_scene_key(context)] = str(exc)
        redraw(context)
        return False
    _notices.pop(_scene_key(context), None)
    draft.aim = draft.target = draft.held = draft.repair = draft.blocked_target = draft.alignment = None
    draft.lock_gap = 0.0
    _update_ghost(draft, context.scene.gpw_ui)
    redraw(context)
    return True


def export_draft(scene):
    draft = _drafts.get(scene.as_pointer())
    if draft is None or not (draft.vertices or draft.redo):
        return None

    def encode(knots):
        return [[*knot.point, knot.through, *knot.handle] for knot in knots]

    ui = scene.gpw_ui
    return {
        'version': 1, 'id': draft.id, 'name': draft.name,
        'vertices': encode(draft.vertices), 'past': [encode(knots) for knots in draft.past],
        'redo': [encode(knots) for knots in draft.redo],
        'failure': draft.failure, 'failure_edges': list(draft.failure_edges),
        'failure_points': list(draft.failure_points), 'curve_mode': ui.curve_mode,
        'lock_length': ui.lock_length, 'lock_angle': ui.lock_angle,
        'length_mm': ui.length_mm, 'angle_deg': ui.angle_deg,
    }


def restore_draft(scene, payload):
    def decode(rows):
        knots = []
        for x, y, through, dx, dy in rows:
            coordinates = tuple(float(value) for value in (x, y, dx, dy))
            if not all(isfinite(value) for value in coordinates) or not isinstance(through, bool):
                raise ValueError('草稿含无效的点或手柄')
            knots.append(gestures.Knot(coordinates[:2], through, coordinates[2:]))
        return knots

    if not isinstance(payload, dict) or payload.get('version') != 1:
        return False
    key = scene.as_pointer()
    if key in _drafts:
        return False
    try:
        draft_id, name = payload['id'], payload['name']
        if not isinstance(draft_id, str) or not draft_id or not isinstance(name, str) or not name:
            return False
        if draft_id in api.view(scene)['pieces']:
            return False
        vertices = decode(payload['vertices'])
        past = [decode(rows) for rows in payload['past']]
        redo = [decode(rows) for rows in payload['redo']]
        length, angle = float(payload['length_mm']), float(payload['angle_deg'])
        mode = payload['curve_mode']
        lock_length, lock_angle = bool(payload['lock_length']), bool(payload['lock_angle'])
        if not (vertices or redo) or mode not in {'CORNER', 'PASS'} or not (isfinite(length) and isfinite(angle) and length > 0):
            return False
        draft = Draft(draft_id, name, vertices=vertices, past=past, redo=redo)
        draft.failure = str(payload.get('failure', ''))
        draft.failure_edges = tuple(str(edge) for edge in payload.get('failure_edges', ()))
        draft.failure_points = tuple(str(point) for point in payload.get('failure_points', ()))
    except (TypeError, ValueError, KeyError, OverflowError):
        return False
    ui = scene.gpw_ui
    ui.curve_mode = mode
    ui.lock_length, ui.lock_angle = lock_length, lock_angle
    ui.length_mm, ui.angle_deg = length, angle
    ui.tool = 'DRAW'
    api.set_edit_lock(scene, True)
    _update_ghost(draft, ui)
    clear_pen_hover(scene)
    _drafts[key] = draft
    redraw()
    return True


def _mark_failure(draft, exc):
    draft.failure = str(exc)
    draft.failure_edges = getattr(exc, 'edge_ids', ()) or ()
    draft.failure_points = getattr(exc, 'point_ids', ()) or ()


def finish_draft(context):
    draft = _draft(context)
    if draft is None:
        return True
    if len(draft.vertices) < 3:
        draft.failure = '至少需要三个轮廓点。继续落点或放弃这笔。'
        redraw(context)
        return False
    piece = gestures.stroke_piece(draft.vertices, draft.id, draft.name, loop=True)
    try:
        stored = api.new_piece(piece['id'], piece['name'], piece['points'], piece['edges'])
        api.commit(context.scene, {'put': [stored]}, actor='ui')
    except ValueError as exc:
        _mark_failure(draft, exc)
        redraw(context)
        return False
    _drafts.pop(_scene_key(context), None)
    workspace.clear_session_recovery(context.scene)
    ui = context.scene.gpw_ui
    ui.active_id = piece['id']
    ui.point_id = ui.edge_id = ''
    _notices.pop(_scene_key(context), None)
    redraw(context)
    return True


def _new_draft(context):
    taken = {piece['name'] for piece in api.view(context.scene)['pieces'].values()}
    number = 1
    while f'裁片 {number:02d}' in taken:
        number += 1
    return Draft(f'piece-{uuid4().hex[:12]}', f'裁片 {number:02d}')


def _clear_failure(draft):
    draft.failure = ''
    draft.failure_edges = draft.failure_points = ()


def _remember(draft):
    draft.past.append(draft.vertices[:])
    draft.redo.clear()
    _clear_failure(draft)


def _draft_references(draft):
    if draft is None:
        return []
    return [snapping.Target(knot.point, 'POINT', (draft.id, f'p{i + 1}'))
            for i, knot in enumerate(draft.vertices) if i != draft.repair]


def _visible_sources(context, draft=None):
    known = {draft.id: True} if draft is not None else {}

    def visible(piece_id):
        if piece_id not in known:
            known[piece_id] = workspace.is_visible(context, piece_id, '2D')
        return known[piece_id]

    return visible


def _pinned_reference(context, index, visible, draft=None):
    pin = _alignment_refs.get(_scene_key(context))
    if pin is None:
        return None
    key, knot = pin
    if knot is None:
        return index.points.get(key) if visible(key[0]) else None
    if draft is not None and draft.id == key[0]:
        i = int(key[1][1:]) - 1
        if 0 <= i < len(draft.vertices) and i != draft.repair and draft.vertices[i] is knot:
            return snapping.Target(knot.point, 'POINT', key)
    return None


def select_alignment_reference(context, region, rv3d, pixel, draft=None):
    """Pin the point beneath the pointer with G, or clear the pin over empty paper."""
    point = _paper(region, rv3d, pixel)
    if point is None:
        return False
    radius = _pick_radius(region, rv3d, pixel, point)
    _, _, index = _cached(context)
    visible = _visible_sources(context, draft)
    extra = _draft_references(draft)
    nearby = [record for record in index.near(point, radius)
              if isinstance(record, snapping.Target) and record.kind == 'POINT' and visible(record.key[0])]
    chosen = draft.target if draft is not None else None
    key = chosen.key if chosen is not None and chosen.kind in {'POINT', 'CLOSE'} else None
    if key is not None and key[0] == 'draft':
        key = (draft.id, f'p{key[1] + 1}')
    anchors = (anchor for anchor in (*extra, *nearby) if distance(anchor.point, point) <= radius)
    anchor = min(anchors, key=lambda item: (item.key != key, distance(item.point, point), item.key), default=None)
    scene_key = _scene_key(context)
    if anchor is None or anchor == _pinned_reference(context, index, visible, draft):
        _alignment_refs.pop(scene_key, None)
    else:
        knot = draft.vertices[int(anchor.key[1][1:]) - 1] if draft is not None and anchor.key[0] == draft.id else None
        _alignment_refs[scene_key] = (anchor.key, knot)
    return True


def _draw_hover_event(context, event):
    """Preview the pen under the cursor before the first mouse press creates its modal."""
    draft = _visible_draft(context)
    if draft is not None and draft.owner is not None:
        return False
    region, rv3d = context.region, context.region_data
    if rv3d is None or not _inside_canvas(event, context.area, region):
        if draft is not None and draft.mouse is not None:
            draft.mouse = draft.aim = draft.target = draft.alignment = None
            _update_ghost(draft, context.scene.gpw_ui)
            redraw(context)
        return False
    if draft is None:
        draft = _hover_drafts[_scene_key(context)] = _new_draft(context)
    pixel = _mouse(event, region)
    changed_pin = (event.type == 'G' and event.value == 'PRESS' and not (event.ctrl or event.alt or event.is_repeat)
                   and select_alignment_reference(context, region, rv3d, pixel, draft))
    if changed_pin:
        draft.cycle = 0
    cycle = event.type == 'TAB' and event.value == 'PRESS' and not event.ctrl
    if cycle:
        draft.cycle += -1 if event.shift else 1
    no_snap, force = _guide_modifiers(event)
    _update_aim(context, region, rv3d, draft, pixel, no_snap, force and not cycle)
    redraw(context)
    return changed_pin or cycle


def _update_ghost(draft, ui):
    knots = draft.vertices[:]
    draft.hover_length = ''
    loop = False
    if draft.repair is not None and draft.aim is not None:
        original = knots[draft.repair]
        knots[draft.repair] = gestures.Knot(draft.aim, original.through, original.handle)
        loop = bool(draft.failure and len(knots) >= 3)
    elif draft.held and draft.held[1]:
        loop = True
    elif draft.held:
        knots.append(gestures.Knot(draft.held[0], ui.curve_mode == 'PASS', draft.handle))
    elif draft.target and draft.target.kind == 'CLOSE':
        loop = True
    elif draft.aim is not None:
        knots.append(gestures.Knot(draft.aim, ui.curve_mode == 'PASS'))
    piece = gestures.stroke_piece(knots, draft.id, draft.name, loop=loop)
    draft.ghost = Shape(piece, fill=False, previous=draft.ghost)
    if draft.repair is None and piece['edges']:
        i = len(piece['edges']) - 1
        start, end = knots[i].point, knots[(i + 1) % len(knots)].point
        draft.hover_length = gestures.segment_text(start, end, draft.ghost.length(i), piece['edges'][i]['kind'] != 'LINE')


def _stage_index(draft):
    if draft.stage is not None and draft.stage[0] == draft.vertices:
        return draft.stage[1:]
    piece = gestures.stroke_piece(draft.vertices, draft.id, draft.name)
    shape = Shape(piece, fill=False)
    index = snapping.Index()
    for record in shape.snap_records(include_vertices=False):
        index.insert(record)
    draft.stage = draft.vertices[:], piece, index
    return piece, index


def _update_aim(context, region, rv3d, draft, pixel, no_snap=False, force_guide=False):
    point = _paper(region, rv3d, pixel)
    if point is None:
        return
    if draft.selection_mouse is None or distance(draft.selection_mouse, pixel) > 4.0:
        draft.selection_mouse = pixel
        draft.cycle = 0
    draft.mouse = pixel
    draft.no_snap = no_snap
    draft.target = None
    draft.candidate_count = 0
    draft.lock_gap = 0.0
    draft.blocked_target = None
    draft.alignment = draft.alignment_pin = None
    ui = context.scene.gpw_ui
    previous = draft.vertices[-1].point if draft.vertices else None
    indices = range(len(draft.vertices))
    target = None
    if not no_snap:
        radius = _pick_radius(region, rv3d, pixel, point)
        _, shapes, index = _cached(context)
        visible = _visible_sources(context, draft)
        refs = _draft_references(draft)
        preferred = refs[-1] if refs and draft.repair is None else None
        pinned = _pinned_reference(context, index, visible, draft)
        draft.alignment_pin = pinned
        stage_piece, stage_index = _stage_index(draft) if draft.repair is None else (None, None)

        def evaluate(pid, edge, parameter):
            if pid == draft.id:
                return geometry.point_at(stage_piece, edge, parameter)
            return _edge_world(shapes, pid, edge, parameter)

        targets = index.candidates(point, radius, evaluate, visible, extra=stage_index)
        for i in indices:
            if i == draft.repair:
                continue
            xy = draft.vertices[i].point
            if distance(xy, point) <= radius:
                kind = 'CLOSE' if i == 0 and len(draft.vertices) >= 3 and draft.repair is None else 'POINT'
                if i != len(draft.vertices) - 1 or kind == 'CLOSE':
                    targets.append(snapping.Target(xy, kind, ('draft', i)))
        guides = index.alignments(point, radius * 0.6, visible, extra=refs,
                                  previous=preferred, reference=pinned, force=force_guide)
        targets.extend(guides)
        targets = snapping.sort_targets(targets, point)
        draft.candidate_count = len(targets)
        if targets:
            target = targets[draft.cycle % len(targets)]
            if target.kind == 'ALIGN':
                draft.alignment = target
            else:
                exact = index.alignments(target.point, 1e-6, visible, extra=refs,
                                         previous=preferred, reference=pinned)
                related = exact or guides
                draft.alignment = next(iter(snapping.sort_targets(related, target.point)), None)
    placement = api.place_point(
        previous if draft.repair is None else None, point,
        target=target.point if target else None,
        length_mm=ui.length_mm if ui.lock_length else None,
        angle_deg=ui.angle_deg if ui.lock_angle else None,
    )
    if target and not placement['snapped']:
        draft.blocked_target, target = target, None
    draft.lock_gap = placement['gap_mm']
    draft.aim = placement['point']
    draft.target = target
    _update_ghost(draft, ui)


def _pick_pieces(context, point, radius):
    document, shapes, _ = _cached(context)
    candidates = []
    for pid, shape in shapes.items():
        if not workspace.is_visible(context, pid) or workspace.is_locked(context, pid):
            continue
        local = subtract(point, shape.piece['layout'])
        if contains_or_boundary(local, shape, radius):
            candidates.append(pid)
    return document['revision'], shapes, candidates


def contains_or_boundary(point, shape, radius):
    if not shape.boundary:
        return False
    x, y = point
    bounds = getattr(shape, 'bounds', None)
    if bounds is None:
        xs, ys = zip(*shape.boundary)
        bounds = shape.bounds = min(xs), min(ys), max(xs), max(ys)
    if not (bounds[0] - radius <= x <= bounds[2] + radius and bounds[1] - radius <= y <= bounds[3] + radius):
        return False
    if shape.openings and worked_holes.opening_at(shape.piece, point):
        return False
    if snapping.contains(point, shape.boundary):
        return True
    for a, b in zip(shape.lines[::2], shape.lines[1::2]):
        if distance(point, nearest_on_segment(point, a, b)[0]) <= radius:
            return True
    return False


def _choose_piece(area, pixel, candidates, active, alt=False):
    if not candidates:
        return '', False
    state = _pick_cycle.get(area.as_pointer())
    time = monotonic()
    close = bool(state and distance(pixel, state[0]) <= 5 and time - state[1] <= 0.42)
    if alt:
        index = (candidates.index(active) + 1) % len(candidates) if active in candidates else 0
        pid = candidates[index]
    else:
        pid = active if active in candidates else candidates[-1]
    double = close and state[2] == pid and not alt
    _pick_cycle[area.as_pointer()] = pixel, time, pid
    return pid, double


def context_piece(context, event):
    """Pick the same visible, unlocked paper shape as single selection."""
    region, rv3d = context.region, context.region_data
    if rv3d is None or not _inside_canvas(event, context.area, region):
        return None
    pixel = _mouse(event, region)
    x, y = pixel
    if any(left <= x < left + width and bottom <= y < bottom + height
           for _, _, (left, bottom, width, height) in workspace._toolbar_rows(context)):
        return None
    point = _paper(region, rv3d, pixel)
    if point is None:
        return None
    radius = _pick_radius(region, rv3d, pixel, point)
    _, _, choices = _pick_pieces(context, point, radius)
    if not choices:
        return None
    active = context.scene.gpw_ui.active_id
    return active if active in choices else choices[-1]


def _point_pixel(region, rv3d, xy):
    projected = _pixel(region, rv3d, xy)
    if projected is not None and _inside(projected, region):
        return tuple(projected)
    return None


def _mark_gutter(context, view_width, view_height, *, button_margin=7):
    tools = tuple(bounds for _, _, bounds in workspace._toolbar_rows(context))

    def clear(pixel):
        x, y = pixel
        if not 9 <= x <= view_width - 9 or y < 35 or y > view_height - 10:
            return False
        return not any(left - button_margin <= x <= left + width + button_margin
                       and bottom - button_margin <= y <= bottom + height + button_margin
                       for left, bottom, width, height in tools)
    return clear


def _shape_marks(shape, region, rv3d, clear, layout=None):
    pid = shape.piece['id']
    if layout is None:
        layout = shape.piece['layout']
    for index, point in enumerate(shape.points):
        pixel = _point_pixel(region, rv3d, add(point, layout))
        if pixel is not None and clear(pixel):
            yield point_marks.Target(pid, index, pixel)


def _mark_layout(context, region, rv3d, document, shapes):
    key = _scene_key(context), region.as_pointer()
    pane = context.scene.gpw_ui.pane_2d
    view = tuple(value for row in rv3d.perspective_matrix for value in row)
    tools = len(workspace._toolbar_rows(context))
    signature = id(document), document['revision'], region.width, region.height, view, tools, pane.hidden, pane.locked, pane.solo
    cache = _marker_layouts.get(key)
    if cache is not None and signature == cache[0]:
        return cache[1:]
    clear = _mark_gutter(context, region.width, region.height)
    marks = {pid: tuple(_shape_marks(shape, region, rv3d, clear)) for pid, shape in shapes.items()
             if workspace.is_visible(context, pid, '2D') and not workspace.is_locked(context, pid, '2D')}
    cache = signature, marks, {}, clear
    _marker_layouts[key] = cache
    return cache[1:]


def _handle_marks(context, shape, region, rv3d, clear):
    if shape is None:
        return
    pid, layout = shape.piece['id'], shape.piece['layout']
    for index, kind, point, handle in _editable_handles(context, shape):
        pixel = _point_pixel(region, rv3d, add(handle, layout))
        if pixel is not None and clear(pixel):
            anchor = _point_pixel(region, rv3d, add(point, layout))
            if anchor is None or distance(pixel, anchor) >= 0.75:
                yield point_marks.Target(pid, index, pixel, kind)


def _pick_mark(context, region, rv3d, pixel, piece_id=None):
    document, shapes, _ = _cached(context)
    marks, _, clear = _mark_layout(context, region, rv3d, document, shapes)
    ui = context.scene.gpw_ui
    hits = []
    for pid, targets in marks.items():
        if piece_id is not None and pid != piece_id:
            continue
        hits.extend(target for target in targets if target.contains(pixel))
    if ui.active_id in marks and (piece_id is None or piece_id == ui.active_id):
        shape = shapes.get(ui.active_id)
        hits.extend(target for target in _handle_marks(context, shape, region, rv3d, clear) if target.contains(pixel))
    return min(hits, key=lambda target: (target.distance_squared(pixel), bool(target.handle), target.piece != ui.active_id), default=None)


def _pick_edit_edge(shape, local, radius):
    nearest = min((distance(local, nearest_on_segment(local, a[1], b[1])[0]), index)
                  for index, edge in enumerate(shape.samples) for a, b in zip(edge, edge[1:]))
    if nearest[0] <= radius:
        return 'EDGE', nearest[1], ''
    return None


def _editable_handles(context, shape):
    ui = context.scene.gpw_ui
    piece = shape.piece
    for index, edge in enumerate(piece['edges']):
        if edge['kind'] != 'CUBIC':
            continue
        end = (index + 1) % len(shape.points)
        for point_index, field in ((index, 'c1'), (end, 'c2')):
            if edge['id'] == ui.edge_id or piece['points'][point_index]['id'] == ui.point_id:
                yield index, field, shape.points[point_index], edge[field]


def _gpu_shader():
    global _shader
    if _shader is None:
        _shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    return _shader


def _batch(primitive, points, indices=None):
    return batch_for_shader(_gpu_shader(), primitive, {'pos': points}, indices=indices) if points else None


def _paint(batch, color):
    if batch is None:
        return
    shader = _gpu_shader()
    shader.bind()
    shader.uniform_float('color', color)
    batch.draw(shader)


def _primitive(primitive, points, color):
    _paint(_batch(primitive, _vertices(points)), color)


def _dots(points, color=_MARKER, size=7):
    gpu.state.point_size_set(size)
    _primitive('POINTS', points, color)


def _edge_highlights(context, shape):
    ui = context.scene.gpw_ui
    piece = shape.piece
    handle_lines = []
    for index, edge in enumerate(piece['edges']):
        if edge['id'] == ui.edge_id:
            _primitive('LINE_STRIP', [point for _, point in shape.samples[index]], _MARKER)
    for _, _, point, handle in _editable_handles(context, shape):
        handle_lines.extend((point, handle))
    _primitive('LINES', handle_lines, (0.87, 0.66, 0.34, 0.75))


def _render_shape(context, shape, role, active, layout, grouped=False):
    with gpu.matrix.push_pop():
        gpu.matrix.translate(_world(layout))
        fill = (0.15, 0.48, 0.49, 0.76) if active else (0.20, 0.37, 0.49, 0.74)
        level = api.view(context.scene).get('panel_layers', {}).get(shape.piece['id'])
        if level:
            from . import panel_layers_ui
            fill = (*panel_layers_ui.colors(level)[0][:3], fill[3])
        line = _DRAFT if active else (0.60, 0.76, 0.84, 0.90)
        if grouped and not active:
            line = _MARKER
        _paint(shape.batch('fill'), fill)
        gpu.state.line_width_set(2.0 if active or grouped else 1.5)
        _paint(shape.batch('lines'), line)
        if role == '2D' and active and context.scene.gpw_ui.tool == 'EDIT':
            _edge_highlights(context, shape)


def _render_draft(draft, role):
    shape = draft.ghost
    if shape is None:
        return
    _paint(shape.batch('lines'), _DRAFT)
    if draft.failure:
        piece = gestures.stroke_piece(draft.vertices, draft.id, draft.name, loop=True)
        if draft.repair is None:
            for i, edge in enumerate(piece['edges']):
                if edge['id'] in draft.failure_edges:
                    _primitive('LINE_STRIP', [point for _, point in _sample(piece, i)], _ERROR)
    if role != '2D':
        return
    if draft.held and any(draft.handle):
        p = draft.held[0]
        a, b = subtract(p, draft.handle), add(p, draft.handle)
        _primitive('LINES', [a, b], _MARKER)
    if draft.target is not None:
        _dots([draft.target.point], _MARKER, 10)
    elif draft.blocked_target is not None and draft.aim is not None:
        _primitive('LINES', [draft.blocked_target.point, draft.aim], _ERROR)
        _dots([draft.blocked_target.point, draft.aim], _ERROR, 9)


def _render_alignment(alignment, applied=True):
    if alignment is None:
        return
    color = _GUIDE if applied else (*_GUIDE[:3], 0.57)
    gpu.state.line_width_set(1.5)
    for guide in alignment.guides:
        _primitive('LINES', [guide.origin.point, alignment.point], color)
        _dots([guide.origin.point], color, 8)
    if applied:
        _dots([alignment.point], color, 7)


def _render_fillet(context, active_shape):
    if active_shape is None:
        return
    candidate = workspace.fillet_preview(context)
    if not candidate or candidate['piece'] != active_shape.piece['id']:
        return
    raw = candidate['options']
    if not raw or not 0 <= candidate['choice'] < len(raw):
        return
    option = raw[candidate['choice']]
    preview = {'points': [dict(x=p[0], y=p[1]) for p in (option['start'], option['end'])],
               'edges': [dict(kind='ARC', center=option['center'], sweep=option['sweep'])]}
    layout = active_shape.piece['layout']
    path = [add(p, layout) for _, p in _sample(preview, 0)]
    _primitive('LINE_STRIP', path, _MARKER)
    _dots([path[0], path[-1]], _MARKER, 8)


def _draw_world():
    from . import mirror_ui

    context = bpy.context
    role = workspace.role(context)
    if role is None:
        return
    blend = gpu.state.blend_get()
    depth = gpu.state.depth_test_get()
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('NONE')
    try:
        if role == '3D':
            simulation_view.draw_world_guides(context)
            if simulation_view.state(context.scene) != 'IDLE':
                simulation_view.draw_cloth(context)
                if context.scene.gpw_ui.tool == 'SURFACE_PEN':
                    from . import surface_pen_ink
                    surface_pen_ink.draw_world(context)
                mirror_ui.draw_world(context, role)
                return
            simulation_view.discard(context.scene)
        document, shapes, _ = _cached(context)
        ui = context.scene.gpw_ui
        drag = _drags.get(_scene_key(context))
        if role == '3D':
            from . import avatar_ui, pin_ui

            hints = avatar_ui.paper_hints(context, pin_ui.paper_hints(context, placement_view.view_hints(context)))
        else:
            hints = {}
        spatial = role == '3D' and placement_view.needs_placement_view(document, hints)
        active_shape = None
        if spatial:
            placement_view.draw_world(context, document, shapes, hints, drag)
        else:
            from . import spatial_select
            group = set(spatial_select.ids(context)) if ui.tool in {'SELECT_PICK', 'PLACE'} else set()
            ordered = [pid for pid in shapes if pid != ui.active_id]
            if ui.active_id in shapes:
                ordered.append(ui.active_id)
            for pid in ordered:
                if not workspace.is_visible(context, pid):
                    continue
                shape = shapes[pid]
                layout = shape.piece['layout']
                if drag and drag.piece['id'] == pid and drag.moved:
                    if drag.mode == 'LAYOUT':
                        layout = add(layout, drag.delta)
                    elif drag.shape is not None:
                        shape = drag.shape
                _render_shape(context, shape, role, pid == ui.active_id, layout, pid in group)
                if pid == ui.active_id:
                    active_shape = shape
        from . import mesh_ui
        mesh_ui.draw_world(context, role, document, drag=drag)
        if role == '3D' and ui.tool == 'SURFACE_PEN':
            from . import surface_pen_ink
            surface_pen_ink.draw_world(context)
        draft = _visible_draft(context) if ui.tool == 'DRAW' else _draft(context)
        if draft is not None and (ui.tool == 'DRAW' or draft.vertices or draft.redo):
            _render_draft(draft, role)
            if role == '2D' and ui.tool == 'DRAW':
                _render_alignment(draft.alignment, draft.target is draft.alignment)
        if role == '2D' and drag and drag.mode == 'POINT':
            _render_alignment(drag.alignment)
        _render_fillet(context, active_shape)
        mirror_ui.draw_world(context, role)
    finally:
        gpu.state.point_size_set(1)
        gpu.state.line_width_set(1.0)
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)


def _screen_lines(lines, color):
    _paint(_batch('LINES', [(x, y, 0.0) for x, y in lines]), color)


def _ring(pixel, radius, color):
    points = [(pixel[0] + radius * cos(tau * i / 20.0),
               pixel[1] + radius * sin(tau * i / 20.0), 0.0) for i in range(21)]
    _paint(_batch('LINE_STRIP', points), color)


def _label(text, x, y, size=13, color=_TEXT, background=False, limit=None, min_x=6):
    if not text:
        return
    if background:
        from . import ui_chrome
        ui_chrome.draw_pill_label(text, x, y, size=size, color=color, limit=limit, min_x=min_x)
        return
    blf.size(_BLF_FONT, size)
    width = blf.dimensions(_BLF_FONT, text)[0]
    if limit is not None:
        available = max(12, limit - min_x - 6)
        if width > available:
            while len(text) > 1 and blf.dimensions(_BLF_FONT, text + '…')[0] > available:
                text = text[:-1]
            text += '…'
            width = blf.dimensions(_BLF_FONT, text)[0]
        x = max(min_x, min(x, limit - width - 6))
    blf.position(_BLF_FONT, x, y, 0)
    blf.color(_BLF_FONT, *color)
    blf.draw(_BLF_FONT, text)


draw_label = _label


def _simulation_notice(context, region, text):
    if not text:
        return
    x, bottom, step, size = 12, 104, 19, 13
    width = placement_view.overlay_width(context, region, bottom)
    available = max(32, width - x - 14)
    blf.size(_BLF_FONT, size)
    lines = []
    for paragraph in text.splitlines():
        line = ''
        for character in paragraph:
            if line and blf.dimensions(_BLF_FONT, line + character)[0] > available:
                lines.append(line)
                line = ''
            line += character
        if line:
            lines.append(line)
    room = max(1, min(8, (region.height - bottom - 16) // step + 1))
    if len(lines) > room:
        lines = lines[:room]
        lines[-1] = lines[-1][:-1] + '…'
    for index, line in enumerate(reversed(lines)):
        _label(line, x, bottom + index * step, size=size, color=_MARKER,
               background=True, limit=width, min_x=x)


_DIRECTION_LABELS = {'H': '水平', 'V': '竖直', '+45': '+45°', '-45': '−45°'}


def _alignment_text(shapes, alignment, pinned, applied):
    def name(anchor):
        shape = shapes.get(anchor.key[0])
        if shape is None:
            return f'草稿点 {anchor.key[1][1:]}'
        return f'{shape.piece["name"]} · {anchor.key[1]}'

    if alignment is not None:
        sources = '  ＋  '.join(f'{_DIRECTION_LABELS[guide.axis]} ← {name(guide.origin)}'
                                 for guide in alignment.guides)
        return sources if applied else f'方向参考 · {sources}'
    return f'已固定参考 · {name(pinned)}' if pinned is not None else ''


def _layout_feature_name(shapes, target):
    if target is None:
        return ''
    shape = shapes.get(target.key[0])
    if shape is None:
        return '拖动起点'
    identifier = target.key[1]
    if target.kind == 'EDGE' and isinstance(identifier, int):
        identifier = shape.piece['edges'][identifier]['id']
    kind = {'POINT': '顶点', 'MID': '中点', 'EDGE': '净边'}.get(target.kind, '')
    return f'{shape.piece["name"]} · {kind} {identifier}'


def _draw_layout_feedback(context, region, rv3d, shapes, drag):
    aim = drag.layout_aim
    gutter = _mark_gutter(context, region.width, region.height)

    def clear(at):
        return at is not None and gutter(at) and at[0] < placement_view.overlay_width(context, region, at[1]) - 7

    def ring(at, radius, color):
        if clear(at):
            placement_view._screen_ring(at, radius, (0.04, 0.07, 0.10, 1.), 5.)
            placement_view._screen_ring(at, radius, color, 2.3)

    moving = _point_pixel(region, rv3d, aim.moving.point) if aim.moving is not None else None
    feedback = _layout_feature_name(shapes, aim.moving)
    if drag.layout_no_snap:
        text = '吸附暂停'
    elif aim.alignment is not None:
        text = '  ＋  '.join(f'{_DIRECTION_LABELS[guide.axis]} ← {_layout_feature_name(shapes, guide.origin)}'
                             for guide in aim.alignment.guides)
        segments = []
        if moving is not None:
            for guide in aim.alignment.guides:
                origin = _pixel(region, rv3d, guide.origin.point)
                if origin is not None:
                    segments.append((tuple(origin), moving))
                    ring(tuple(origin), 7., _GUIDE)
        if segments:
            placement_view._screen_lines(segments, (0.04, 0.07, 0.10, 1.), 3.5)
            placement_view._screen_lines(segments, _GUIDE, 1.4)
    elif aim.target is not None:
        text = f'吸附到 {_layout_feature_name(shapes, aim.target)}'
        ring(_point_pixel(region, rv3d, aim.target.point), 9., _GUIDE)
    else:
        text = ''
    if aim.count > 1:
        text += f' · {aim.choice + 1}/{aim.count} · Tab 切换'
    ring(moving, 5., _MARKER)
    x, y = drag.mouse
    y = min(y + 24., region.height - 36.)
    width = placement_view.overlay_width(context, region, y)
    _label(text, x + 14., y, color=_GUIDE, background=True, limit=width)
    if feedback:
        _label(f'抓取 {feedback}', x + 14., y - 19., color=_MARKER, background=True, limit=width)


def _release_layout_lock(drag):
    scene = drag.layout_lock_scene
    drag.layout_lock_scene = None
    if scene is not None:
        try:
            ui = getattr(scene, 'gpw_ui', None)
            if ui is None or ui.tool in {'SELECT', 'SELECT_PICK'}:
                api.set_edit_lock(scene, False)
        except ReferenceError:
            pass


def _draw_grid(region, rv3d):
    lower = _paper(region, rv3d, (0, 0))
    upper = _paper(region, rv3d, (region.width, region.height))
    if lower is None or upper is None or region.width < 25 or region.height < 25:
        return
    dx, dy = subtract(upper, lower)
    if abs(dx) < 1e-6 or abs(dy) < 1e-6:
        return
    pixels_per_mm_x = region.width / dx
    pixels_per_mm_y = region.height / dy
    target_step = 90.0 / abs(pixels_per_mm_x)
    decade = 10.0 ** floor(log10(target_step))
    step = next(value * decade for value in (1, 2, 5, 10) if value * decade >= target_step)
    thin, thick = [], []
    right_edge = placement_view.overlay_width(bpy.context, region, region.height * 0.5)
    for axis, (minimum, maximum, pixels) in enumerate(zip(lower, upper, (pixels_per_mm_x, pixels_per_mm_y))):
        minor = step / 5.0
        for tick in range(ceil(min(minimum, maximum) / minor), floor(max(minimum, maximum) / minor) + 1):
            value = tick * minor
            px = (value - minimum) * pixels
            points = [(px, 0), (px, region.height)] if axis == 0 else [(0, px), (region.width, px)]
            (thick if tick % 5 == 0 else thin).extend(points)
            if tick % 5 == 0:
                if axis == 0:
                    if 16 <= px <= right_edge - 46:
                        _label(f'{value:g}', px + 4, 38, 11, (0.64, 0.73, 0.80, 0.88), limit=right_edge - 34)
                else:
                    if 56 <= px <= region.height - 22:
                        tick_text = f'{value:g}'
                        blf.size(_BLF_FONT, 11)
                        tw = blf.dimensions(_BLF_FONT, tick_text)[0]
                        _label(tick_text, max(8.0, right_edge - tw - 10.0), px + 4, 11, (0.64, 0.73, 0.80, 0.88), limit=right_edge)
    _screen_lines(thin, (0.43, 0.57, 0.64, 0.065))
    _screen_lines(thick, (0.52, 0.67, 0.75, 0.165))
    _label('mm', max(8.0, right_edge - 30.0), 38, 11, color=(0.76, 0.85, 0.91, 0.95))


def _on_screen_hover_key(context):
    return _scene_key(context), context.area.as_pointer()


def _draw_piece_marks(context, region, rv3d, document, shapes, drag):
    ui = context.scene.gpw_ui
    mode = ui.tool
    marks, batches, clear = _mark_layout(context, region, rv3d, document, shapes)
    theme = 'point' if mode == 'EDIT' else 'point-idle'
    hover = _hover_marks.get(_on_screen_hover_key(context)) if mode == 'EDIT' else None
    highlights = []
    for pid, cached in marks.items():
        shape = shapes[pid]
        targets = cached
        moving = drag is not None and drag.piece['id'] == pid and drag.moved
        if not cached and not moving:
            continue
        if moving and drag.shape is not None:
            shape = drag.shape
            targets = tuple(_shape_marks(shape, region, rv3d, clear))
        elif moving and drag.mode == 'LAYOUT':
            layout = add(shape.piece['layout'], drag.delta)
            targets = tuple(_shape_marks(shape, region, rv3d, clear, layout))
        if moving:
            point_marks.draw(point_marks.batch([(target.pixel, theme) for target in targets]))
        else:
            key = pid, theme
            if key not in batches:
                batches[key] = point_marks.batch([(target.pixel, theme) for target in targets])
            point_marks.draw(batches[key])
        if mode != 'EDIT':
            continue
        if pid == ui.active_id:
            for target in _handle_marks(context, shape, region, rv3d, clear):
                held = moving and drag.mode == 'HANDLE' and drag.index == target.index and drag.handle == target.handle
                style = 'handle-hover' if target.key == hover or held else 'handle'
                highlights.append((target.pixel, style))
        for target in targets:
            point_id = shape.piece['points'][target.index]['id']
            if pid == ui.active_id and point_id == ui.point_id:
                highlights.append((target.pixel, 'selected'))
            elif target.key == hover:
                highlights.append((target.pixel, 'hover'))
    point_marks.draw(point_marks.batch(highlights))


def _draw_draft_marks(context, region, rv3d, draft, role):
    clear = _mark_gutter(context, region.width, region.height) if role == '2D' else (
        lambda pixel: 9 <= pixel[0] <= region.width - 9 and 40 <= pixel[1] <= region.height - 9)
    glyphs = []

    def add_mark(point, style):
        pixel = _point_pixel(region, rv3d, point)
        if pixel is not None and clear(pixel):
            glyphs.append((pixel, style))

    for index, knot in enumerate(draft.vertices):
        current = draft.aim if draft.repair == index and draft.aim is not None else knot.point
        if f'{draft.id}-p{index + 1}' in draft.failure_points:
            style = 'invalid'
        else:
            style = 'start' if index == 0 else 'draft'
        add_mark(current, style)
    if draft.held and not draft.held[1]:
        anchor = draft.held[0]
        add_mark(anchor, 'draft' if draft.vertices else 'start')
        if role == '2D' and any(draft.handle):
            add_mark(subtract(anchor, draft.handle), 'handle')
            add_mark(add(anchor, draft.handle), 'handle-hover')
    point_marks.draw(point_marks.batch(glyphs))


def _draw_pixel():
    from . import cut_ui, fastener_ui, grain_ui, internal_ui, mirror_ui, notch_ui, seam_ui, surface_pen_ui

    context = bpy.context
    role = workspace.role(context)
    region, rv3d = context.region, context.region_data
    if role is None or region is None or rv3d is None:
        return
    blend = gpu.state.blend_get()
    gpu.state.blend_set('ALPHA')
    try:
        from . import dart_ui, pleat_ui
        mirror_ui.draw_pixel(context, role, _label)
        if role == '2D':
            _draw_grid(region, rv3d)
        else:
            from . import avatar_ui, live_cloth, pin_ui, simulation_controls
            state = simulation_view.state(context.scene)
            simulation_view.draw_axis_key(context, _label)
            notice = grain_ui.notice(context.scene, avatar_ui.notice(context.scene, simulation_controls.message(context.scene)))
            if state != 'IDLE':
                phase = '模拟中' if state == 'RUNNING' else '已暂停'
                pending = simulation_controls.pending_frame(context.scene)
                caption = f'第 {live_cloth.frame(context.scene)} 帧 · 正在算第 {pending} 帧' if pending else f'{phase} · 第 {live_cloth.frame(context.scene)} 帧'
                chip_x = workspace.dock_right_x(context) + 12
                _label(caption, chip_x, region.height - 34,
                       background=True, limit=placement_view.overlay_width(context, region, region.height - 34), min_x=chip_x)
                from . import cloth_grab_ui
                if (not cloth_grab_ui.available(context)
                        and context.scene.gpw_ui.tool not in {'SEAM', pin_ui.TOOL, 'SURFACE_PEN'}):
                    _label('还原摆位后可调整裁片位置。', 12, 12, background=True,
                           limit=placement_view.overlay_width(context, region, 12))
                seam_ui.draw(context, role, _label)
                notch_ui.draw(context, role, _label)
                if context.scene.gpw_ui.tool != 'SURFACE_PEN':
                    internal_ui.draw(context, role, _label)
                surface_pen_ui.draw(context, role, _label)
                from . import cloth_grab_ink
                cloth_grab_ink.draw(context, role, _label)
                pin_ui.draw(context, region, _label)
                grain_ui.draw_3d(context, region, rv3d, _label)
                avatar_ui.draw_issue(context, region, rv3d, _label)
                _simulation_notice(context, region, notice)
                if context.scene.gpw_mesh_ui.show_strain:
                    simulation_view.draw_strain_legend(context, _label)
                cut_ui.draw(context, role, _label)
                dart_ui.draw(context, role, _label)
                pleat_ui.draw(context, role, _label)
                fastener_ui.draw(context, role, _label)
                cloth_grab_ink.draw_sample(context, role, _label)
                return
        document, shapes, index = _cached(context)
        ui = context.scene.gpw_ui
        shape = shapes.get(ui.active_id)
        drag = _drags.get(_scene_key(context))
        if drag and drag.shape is not None and drag.piece['id'] == ui.active_id:
            shape = drag.shape
        draft = _visible_draft(context) if ui.tool == 'DRAW' else _draft(context)
        if role == '2D':
            _draw_piece_marks(context, region, rv3d, document, shapes, drag)
        if draft is not None:
            _draw_draft_marks(context, region, rv3d, draft, role)
        if shape is not None and workspace.is_visible(context, ui.active_id):
            chip_x = workspace.dock_right_x(context) + 12
            chip_y = region.height - 34
            max_w = placement_view.overlay_width(context, region, chip_y) if role == '3D' else placement_view.overlay_width(context, region, chip_y)
            if max_w - chip_x < 120:
                chip_x, chip_y = 14, max(44, region.height - 170)
            _label(f"{shape.piece['name']} · 周长 {shape.perimeter():.1f} mm", chip_x, chip_y,
                   background=True, limit=max_w, min_x=chip_x)
        if role == '3D':
            from . import precise_tryon, spatial_inspect, spatial_select, spatial_surface, ui_chrome
            is_review = isinstance(context.scene.get(precise_tryon.SOURCE), bpy.types.Scene)
            if is_review:
                _label('审看模式 · 空格播放动画 · 中键旋转 · 点击左上「返回制版场景」继续编辑',
                       14, 14, background=True, limit=placement_view.overlay_width(context, region, 14))
                return
            hints = avatar_ui.paper_hints(context, pin_ui.paper_hints(context, placement_view.view_hints(context)))
            spatial = placement_view.needs_placement_view(document, hints)
            if not document['pieces'] and draft is None:
                ui_chrome.draw_center_guide_card(
                    region,
                    '三维试衣视口',
                    '在左侧画布创建首张裁片后，三维纸样预览、人台包裹摆位与实时 GPU 试衣将在此同步呈现。',
                    (),
                    dock_right=workspace.dock_right_x(context),
                    right_limit=placement_view.overlay_width(context, region, region.height * 0.5),
                )
            if hints.get('active'):
                mode = hints.get('mode')
                if mode in {'PICK_PIECE_AXIS', 'PICK_REFERENCE_AXIS'}:
                    target = '参考物表面' if mode == 'PICK_REFERENCE_AXIS' else '当前裁片'
                    step = 1 + len(hints.get('axis_points') or ())
                    help_text = f'在{target}上点第 {step} 个轴点 · Esc 取消'
                elif mode == 'PICK_LIMB':
                    help_text = "中键绕看 · 滚轮缩放 · Esc 取消试摆"
                elif mode == 'PICK_BASE':
                    help_text = '单击当前裁片设置基点 · Esc 取消'
                else:
                    help_text = hints.get('input_text') or 'G 移动 · R 旋转 · B 半径 · F 暂看平片'
                    if mode == 'IDLE' and not hints.get('preview'):
                        help_text = 'Shift+拖动 框选 · ' + help_text
            elif ui.tool == 'SELECT_PICK':
                help_text = 'Shift+拖动 框选 · Shift+单击 加减 · Alt+单击 轮选'
            else:
                help_text = '三维试衣视口 · 空格实时模拟 · 中键旋转 · 右键更多工具' if spatial else '三维试衣视口 · 空格实时模拟 · 中键旋转 · 右键更多工具'
            if ui.tool in {'SELECT_PICK', 'PLACE'}:
                count = len(spatial_select.ids(context))
                if count > 1:
                    help_text = f'已选 {count} 片 · ' + help_text
            if ui.tool not in {'SEAM', pin_ui.TOOL, 'SURFACE_PEN'}:
                _label(help_text, 14, 14, background=True, limit=placement_view.overlay_width(context, region, 14))
            if not notice and ui.tool != 'SEAM':
                _label(api.agent_notice(context.scene), 12, 82 if spatial else 35, color=_DRAFT,
                       background=True, limit=region.width)
            if spatial and hints.get("mode") != "PICK_LIMB":
                placement_view.draw_annotations(context, region, rv3d, document, shapes, hints, _label)
            spatial_inspect.draw_measure(context, region, rv3d, _label)
            spatial_surface.draw(context, region, rv3d, _label)
            from . import limb_ui
            limb_ui.draw(context, region, rv3d, _label)
            seam_ui.draw(context, role, _label)
            notch_ui.draw(context, role, _label)
            if ui.tool != 'SURFACE_PEN':
                internal_ui.draw(context, role, _label)
            surface_pen_ui.draw(context, role, _label)
            pin_ui.draw(context, region, _label)
            grain_ui.draw_3d(context, region, rv3d, _label, doc=document, shapes=shapes, hints=hints)
            avatar_ui.draw_issue(context, region, rv3d, _label)
            _simulation_notice(context, region, notice)
            cut_ui.draw(context, role, _label)
            dart_ui.draw(context, role, _label)
            pleat_ui.draw(context, role, _label)
            fastener_ui.draw(context, role, _label)
            return
        from . import precise_tryon, ui_chrome
        if isinstance(context.scene.get(precise_tryon.SOURCE), bpy.types.Scene):
            ui_chrome.draw_center_guide_card(
                region,
                '当前为精算结果审看场景',
                '此场景专门用于静立或动态动作试穿效果检视，二维纸样与实时拉布已锁定保护。',
                ('点击左上「返回制版场景」或右侧侧边栏按钮即可回到源制版场景继续改版。',),
                dock_right=workspace.dock_right_x(context),
                right_limit=placement_view.overlay_width(context, region, region.height * 0.5),
                accent=ui_chrome.BTN_PRIMARY_ACCENT,
            )
            _label('审看模式 · 返回制版场景后可修改二维纸样', 14, 14, background=True, limit=region.width)
            return
        if not document['pieces'] and draft is None:
            ui_chrome.draw_center_guide_card(
                region,
                '服装打板工作区 · 快速开始',
                '左侧毫米网格用于二维制版，右侧视口实时预览三维服装与 GPU 试衣效果。',
                (
                    '1. 点击左侧「画轮廓」，在画布单击落点、拖出曲线手柄，回到起点闭合生成首张裁片',
                    '2. 使用「配缝」连接相邻净边，在右侧「摆位」页选定人台并点击「智能包裹摆位」',
                    '3. 按空格键启动实时试衣与拉布理顺，满意后在「试衣」页提交静立／动作精算或导出 1∶1 DXF',
                ),
                dock_right=workspace.dock_right_x(context),
                right_limit=placement_view.overlay_width(context, region, region.height * 0.5),
            )
        help_text = {
            'DRAW': '落点／拖柄 · G 固定／清除参考 · Tab 切换 · Alt 暂停 · Shift 定方向',
            'SELECT': '拖动排版自动吸附 · 右键裁片打开操作 · 双击修形 · Alt+单击轮选' if document['pieces'] else '点击左侧「画轮廓」开始绘制首张毫米级裁片 · 悬停工具栏按钮查看说明',
            'EDIT': '拖动点、边或手柄 · G 固定参考点 · Alt 暂停吸附 · Esc 返回选片',
            'PLACE': '选片 · 在右侧三维窗摆位和预弯',
        }.get(ui.tool, '')
        error = _notices.get(_scene_key(context), '')
        if draft is not None and draft.failure:
            error = draft.failure + ' · Ctrl+拖动已有点，M 查看合并邻点'
        if draft is not None and draft.merge_preview is not None:
            keep, remove = draft.merge_preview.indices
            for xy, radius, color in zip(draft.merge_preview.positions, (9, 14), (_DRAFT, _MARKER)):
                pixel = _pixel(region, rv3d, xy)
                if pixel is not None:
                    _ring(pixel, radius, color)
            help_text = f'保留点 {keep + 1}，移除点 {remove + 1} · M 确认 · Esc 返回笔画'
            error = ''
        _label(error or help_text, 14, 14, color=_ERROR if error else _TEXT, background=True, limit=region.width)
        if draft is not None and draft.mouse and ui.tool == 'DRAW':
            x, y = draft.mouse[0] + 18, min(draft.mouse[1] + 24, region.height - 38)
            _label(draft.hover_length, x, y, background=True, limit=region.width)
            if draft.lock_gap > 1e-7:
                feedback = f'尺寸锁优先 · 吸附差 {draft.lock_gap:.3f} mm'
            elif draft.no_snap:
                feedback = '吸附暂停'
            elif draft.target:
                feedback = _SNAP_TEXT[draft.target.kind]
                if draft.candidate_count > 1:
                    feedback += f' · {draft.cycle % draft.candidate_count + 1}/{draft.candidate_count}'
            else:
                feedback = ''
            color = _ERROR if draft.lock_gap > 1e-7 else _MARKER
            _label(feedback, x, y - 22, color=color, background=True, limit=region.width)
            guide = _alignment_text(shapes, draft.alignment, draft.alignment_pin, draft.target is draft.alignment)
            _label(guide, x, y - 44, color=_GUIDE, background=True, limit=region.width)
        elif drag is not None and drag.moved and drag.layout_aim is not None:
            _draw_layout_feedback(context, region, rv3d, shapes, drag)
        elif drag is not None and drag.mouse is not None and drag.mode == 'POINT':
            x, y = drag.mouse
            guide = _alignment_text(shapes, drag.alignment, drag.alignment_pin, True)
            _label(guide, x + 18, min(y + 25, region.height - 36), color=_GUIDE, background=True, limit=region.width)
        elif shape is not None and ui.tool == 'EDIT' and ui.edge_id:
            for index, edge in enumerate(shape.piece['edges']):
                if edge['id'] == ui.edge_id:
                    a = shape.points[index]
                    b = shape.points[(index + 1) % len(shape.points)]
                    measurement = gestures.segment_text(a, b, shape.length(index), edge['kind'] != 'LINE')
                    label_point = _pixel(region, rv3d, add(geometry.point_at(shape.piece, index, 0.5), shape.piece['layout']))
                    if label_point is not None:
                        _label(measurement, label_point[0] + 10, label_point[1] + 12,
                               color=_MARKER, background=True, limit=region.width)
                    break
        if ui.tool in {'DRAW', 'EDIT'} and _scene_key(context) in _alignment_refs:
            pinned = _pinned_reference(context, index, _visible_sources(context, draft), draft)
            if pinned is not None:
                xy = pinned.point
                if drag is not None and drag.shape is not None and drag.piece['id'] == pinned.key[0]:
                    xy = next((add(_data_point(p), drag.piece['layout']) for p in drag.shape.piece['points']
                               if p['id'] == pinned.key[1]), xy)
                pixel = _point_pixel(region, rv3d, xy)
                if pixel is not None and _mark_gutter(context, region.width, region.height)(pixel):
                    point_marks.draw(point_marks.batch([(pixel, 'pinned')]))
                    if ui.tool == 'EDIT' and drag is None:
                        _label(_alignment_text(shapes, None, pinned, True), pixel[0] + 15, pixel[1] + 15,
                               color=point_marks.PIN_COLOR, background=True, limit=region.width)
        seam_ui.draw(context, role, _label)
        grain_ui.draw_2d(context, region, rv3d, document, shapes, _label)
        from . import allowance_ui
        allowance_ui.draw(context,document,_label)
        from . import cloth_grab_ink
        cloth_grab_ink.draw(context, role, _label)
        notch_ui.draw(context, role, _label)
        internal_ui.draw(context, role, _label)
        surface_pen_ui.draw(context, role, _label)
        cut_ui.draw(context, role, _label)
        dart_ui.draw(context, role, _label)
        pleat_ui.draw(context, role, _label)
        fastener_ui.draw(context, role, _label)
        cloth_grab_ink.draw_sample(context, role, _label)
    finally:
        gpu.state.blend_set(blend)


def _restore_history(context, redo=False):
    draft = _draft(context)
    if draft is None:
        return False
    draft.merge_preview = None
    source, destination = (draft.redo, draft.past) if redo else (draft.past, draft.redo)
    if source:
        destination.append(draft.vertices[:])
        draft.vertices = source.pop()
        draft.target = draft.held = draft.repair = draft.aim = draft.alignment = None
        draft.handle = _ORIGIN
        _clear_failure(draft)
        _update_ghost(draft, context.scene.gpw_ui)
        redraw(context)
    return True


class GPW_OT_pending_history(bpy.types.Operator):
    bl_idname = 'gpw.pending_history'
    bl_label = '调整未完成笔画'
    bl_description = '撤销或重做当前尚未闭合提交的纸样草稿落点或工艺预览（Ctrl+Z）'
    bl_options = {'INTERNAL'}

    redo: bpy.props.BoolProperty(default=False)

    @classmethod
    def poll(cls, context):
        from . import cut_ui, dart_ui, internal_ui, pleat_ui
        from . import allowance_ui, fastener_ui

        return (workspace.role(context) is not None and context.region is not None and
                context.region.type == 'WINDOW' and (fastener_ui.pending(context) or allowance_ui.pending(context) or pleat_ui.pending(context) or pleat_ui.has_redo(context) or dart_ui.pending(context) or cut_ui.pending(context) or has_draft(context)
                                                      or internal_ui.has_history(context)))

    def execute(self, context):
        from . import cut_ui, dart_ui, internal_ui, pleat_ui
        from . import allowance_ui, fastener_ui
        if fastener_ui.pending(context):
            if not self.redo:
                fastener_ui.action(context, 'CANCEL')
            return {'FINISHED'}
        if allowance_ui.pending(context):
            if not self.redo:allowance_ui.resolve(context,False)
            return {'FINISHED'}

        if pleat_ui.pending(context) or pleat_ui.has_redo(context):
            pleat_ui.history(context,self.redo)
            return {'FINISHED'}
        if dart_ui.pending(context):
            if not self.redo:
                dart_ui.resolve(context, False)
            return {'FINISHED'}
        if cut_ui.pending(context):
            if not self.redo:
                cut_ui.cancel(context)
            return {'FINISHED'}
        if not internal_ui.history(context, self.redo):
            _restore_history(context, self.redo)
        return {'FINISHED'}


def _redo_target(context):
    from . import internal_ui, mirror_ui, surface_pen_ui

    if workspace.role(context) is None or context.region is None or context.region.type != 'WINDOW':
        return None
    from . import pleat_ui
    if pleat_ui.has_redo(context):
        return 'PLEAT'
    if surface_pen_ui.has_history(context, True):
        return 'SURFACE'
    if internal_ui.has_history(context, redo_only=True):
        return 'INTERNAL'
    draft = _draft(context)
    if draft and draft.redo:
        return 'OUTLINE'
    if not mirror_ui.current(context) and not workspace._has_pending(context) and bpy.ops.ed.redo.poll():
        return 'DOCUMENT'
    return None


class GPW_OT_canvas_redo(bpy.types.Operator):
    bl_idname = 'gpw.canvas_redo'
    bl_label = '重做'
    bl_description = '恢复刚撤销的草稿点或作品修改（Ctrl Y）'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return _redo_target(context) is not None

    def execute(self, context):
        from . import internal_ui, surface_pen_ui

        target = _redo_target(context)
        if target == 'DOCUMENT':
            return bpy.ops.ed.redo()
        if target == 'PLEAT':
            from . import pleat_ui
            pleat_ui.history(context,True)
        elif target == 'SURFACE':
            surface_pen_ui.history(context, True)
        elif target == 'INTERNAL':
            internal_ui.history(context, True)
        elif target == 'OUTLINE':
            _restore_history(context, True)
        else:
            return {'CANCELLED'}
        return {'FINISHED'}


class GPW_OT_redo_shortcut(bpy.types.Operator):
    bl_idname = 'gpw.redo_shortcut'
    bl_label = '重做草稿或作品修改'
    bl_description = '恢复最近一次撤销的草稿步骤或纸样编辑（Ctrl+Y / Ctrl+Shift+Z）'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return workspace.role(context) is not None and context.region is not None and context.region.type=='WINDOW'

    def execute(self, context):
        if bpy.ops.gpw.canvas_redo.poll():
            return bpy.ops.gpw.canvas_redo()
        return {'FINISHED'}


class GPW_OT_exit_edit(bpy.types.Operator):
    bl_idname = 'gpw.exit_edit'
    bl_label = '返回选片'
    bl_description = '退出当前修点／修边模式并返回选片排版工具（Esc）'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return workspace.role(context) == '2D' and context.scene.gpw_ui.tool == 'EDIT'

    def execute(self, context):
        workspace.set_tool(context, 'SELECT')
        return {'FINISHED'}


_SPATIAL_KEYS = {
    ('Q', False, False): 'SELECT_PICK', ('B', True, False): 'BOX',
    ('A', False, False): 'ALL', ('A', False, True): 'CLEAR',
    ('H', False, False): 'HIDE', ('H', True, False): 'SOLO', ('H', False, True): 'RESTORE_VISIBLE',
    ('HOME', False, False): 'FIT_ALL', ('NUMPAD_PERIOD', False, False): 'FIT_SELECTED',
    ('M', False, False): 'MEASURE',
}


class GPW_OT_canvas_hover(bpy.types.Operator):
    bl_idname = 'gpw.canvas_hover'
    bl_label = '纸样画布指针'
    bl_description = '跟踪鼠标在二维画布与三维视口上的悬停高亮与功能提示'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return workspace.role(context) is not None and context.region is not None

    def invoke(self, context, event):
        if event.type == 'MOUSEMOVE':
            workspace.observe_toolbar_hover(context, event)
        role = workspace.role(context)
        region, rv3d = context.region, context.region_data
        mode = context.scene.gpw_ui.tool
        from . import cut_ui, grain_ui, internal_ui, mirror_ui, notch_ui, pin_ui, placement_ui, spatial_inspect, spatial_surface
        if event.type == 'MOUSEMOVE' and mode in {'SELECT', 'SELECT_PICK', notch_ui.TOOL}:
            inside = region.type == 'WINDOW' and rv3d is not None and _inside_canvas(event, context.area, region)
            notch_ui.observe_pair(context, role, _mouse(event, region) if inside else None)
        if mode in {'FASTENER', 'SELECT', 'SELECT_PICK'} and not (cut_ui.pending(context) or mirror_ui.current(context)):
            from . import fastener_ui
            inside = region.type == 'WINDOW' and rv3d is not None and _inside_canvas(event, context.area, region)
            if event.type == 'MOUSEMOVE' or (mode == 'FASTENER' and event.type in _GUIDE_EVENTS):
                fastener_ui.observe(context, event, _mouse(event, region) if inside else None)
            if mode == 'FASTENER':
                if event.type == 'ESC' and inside and event.value == 'PRESS':
                    op = 'EXIT' if fastener_ui.state(context.scene).mode == 'SELECT' else 'CANCEL'
                    fastener_ui.action(context, op)
                    return {'FINISHED'}
                return {'PASS_THROUGH'}
        if mode=='ALLOWANCE' and event.type=='ESC' and event.value=='PRESS':
            from . import allowance_ui
            if allowance_ui.state(context.scene).switch:
                allowance_ui.switch_decision(context,'SWITCH_STAY')
                return {'FINISHED'}
        if mode == 'ALLOWANCE' and role == '2D':
            from . import allowance_ui
            inside = region.type=='WINDOW' and rv3d is not None and _inside_canvas(event,context.area,region)
            if event.type=='MOUSEMOVE':
                allowance_ui.observe(context,_mouse(event,region) if inside else None)
            elif inside and event.value=='PRESS' and event.type in {'RET','NUMPAD_ENTER','ESC'}:
                if event.type=='ESC' and not allowance_ui.pending(context):
                    workspace.set_tool(context,'SELECT')
                else:allowance_ui.resolve(context,event.type!='ESC')
                return {'FINISHED'}
            return {'PASS_THROUGH'}
        if mirror_ui.current(context):
            inside = region.type == 'WINDOW' and rv3d is not None and _inside_canvas(event, context.area, region)
            if mirror_ui.observe(context, event, _mouse(event, region) if inside else None):
                return {'FINISHED'}
            return {'PASS_THROUGH'}
        if cut_ui.pending(context):
            inside = region.type == 'WINDOW' and rv3d is not None and _inside_canvas(event, context.area, region)
            if event.type == 'MOUSEMOVE':
                cut_ui.observe(context, event, inside)
            elif inside and cut_ui.key(context, event):
                return {'FINISHED'}
            return {'PASS_THROUGH'}
        if role == '2D' and mode in {internal_ui.TOOL, 'SELECT', 'SELECT_PICK'}:
            inside = region.type == 'WINDOW' and rv3d is not None and _inside_canvas(event, context.area, region)
            if mode == internal_ui.TOOL and event.type in _GUIDE_EVENTS and rv3d is not None:
                internal_ui.observe(context, _mouse(event, region), inside, event)
                return {'PASS_THROUGH'}
            if inside and internal_ui.key(context, event):
                return {'FINISHED'}
        spatial_action = _SPATIAL_KEYS.get((event.type, event.shift, event.alt))
        if mode == 'SURFACE_PEN':
            from . import surface_pen_ui
            inside = region.type == 'WINDOW' and rv3d is not None and _inside_canvas(event, context.area, region)
            if event.type in _GUIDE_EVENTS:
                surface_pen_ui.observe(context, event, _mouse(event, region) if inside else None)
                return {'PASS_THROUGH'}
            if inside and surface_pen_ui.key(context, event):
                return {'FINISHED'}
            if inside and role == '3D' and spatial_action in {'FIT_ALL', 'FIT_SELECTED', 'SOLO', 'RESTORE_VISIBLE'}:
                bpy.ops.gpw.spatial_action(action=spatial_action)
                return {'FINISHED'}
            return {'PASS_THROUGH'}
        if mode == 'PLEAT':
            from . import pleat_ui
            inside = region.type == 'WINDOW' and rv3d is not None and _inside_canvas(event, context.area, region)
            pixel = _mouse(event,region) if inside else None
            if event.type == 'MOUSEMOVE':
                pleat_ui.observe(context,pixel,event.alt)
            elif inside and pleat_ui.key(context,event,pixel):
                return {'FINISHED'}
            return {'PASS_THROUGH'}
        if mode == 'DART':
            from . import dart_ui
            inside = region.type == 'WINDOW' and rv3d is not None and _inside_canvas(event, context.area, region)
            if event.type == 'MOUSEMOVE':
                dart_ui.observe(context, _mouse(event, region) if inside else None, event.alt)
            elif inside and event.value == 'PRESS':
                if event.type == 'ESC':
                    if dart_ui.pending(context):
                        dart_ui.resolve(context, False)
                    else:
                        workspace.set_tool(context, 'SELECT')
                    return {'FINISHED'}
                if event.type in {'RET', 'NUMPAD_ENTER'} and dart_ui.pending(context):
                    dart_ui.resolve(context, True)
                    return {'FINISHED'}
            return {'PASS_THROUGH'}
        if mode == notch_ui.TOOL:
            inside = region.type == 'WINDOW' and rv3d is not None and _inside_canvas(event, context.area, region)
            if event.type == 'MOUSEMOVE':
                notch_ui.observe(context, event, inside)
                return {'PASS_THROUGH'}
            if inside and event.type == 'ESC':
                notch_ui.cancel(context)
                return {'FINISHED'}
        if mode == grain_ui.TOOL and role == '2D':
            inside = region.type == 'WINDOW' and rv3d is not None and _inside_canvas(event, context.area, region)
            if event.type == 'MOUSEMOVE' or event.type in _ALT_KEYS:
                grain_ui.observe(context, event, inside)
                return {'PASS_THROUGH'}
            if inside and event.type == 'ESC':
                grain_ui.cancel(context)
                return {'FINISHED'}
        if mode == pin_ui.TOOL and event.type == 'MOUSEMOVE':
            pin_ui.observe(context, event)
            if role == '3D':
                return {'PASS_THROUGH'}
        if role == '3D' and pin_ui.active(context):
            if region.type == 'WINDOW' and _inside_canvas(event, context.area, region):
                if event.type == 'ESC' and pin_ui.cancel(context):
                    return {'FINISHED'}
                if spatial_action in {'FIT_ALL', 'FIT_SELECTED', 'HIDE', 'SOLO', 'RESTORE_VISIBLE'}:
                    bpy.ops.gpw.spatial_action(action=spatial_action)
                    return {'FINISHED'}
        if mode == 'SEAM':
            from . import seam_ui
            if event.type == 'MOUSEMOVE' or event.type in _ALT_KEYS:
                seam_ui.observe(context, event)
                return {'PASS_THROUGH'}
            if region.type == 'WINDOW' and _inside_canvas(event, context.area, region) and seam_ui.key(context, event):
                return {'FINISHED'}
        if role == '3D' and simulation_view.state(context.scene) != 'IDLE':
            from . import cloth_grab_ui
            if cloth_grab_ui.available(context) and event.type == 'MOUSEMOVE':
                inside = region.type == 'WINDOW' and _inside_canvas(event, context.area, region)
                cloth_grab_ui.observe(context, _mouse(event, region) if inside else None)
                return {'PASS_THROUGH'}
            if event.type == 'ESC' and cloth_grab_ui.enabled(context.scene):
                cloth_grab_ui.dispatch(context, 'CLOTH_GRAB_EXIT')
                return {'FINISHED'}
            if region.type != 'WINDOW' or not _inside_canvas(event, context.area, region):
                return {'PASS_THROUGH'}
            if spatial_action in {'FIT_ALL', 'FIT_SELECTED', 'HIDE', 'SOLO', 'RESTORE_VISIBLE'}:
                bpy.ops.gpw.spatial_action(action=spatial_action)
                return {'FINISHED'}
            if spatial_action or event.type in {'G', 'R', 'B', 'F', 'TAB'}:
                self.report({'INFO'}, simulation_view.RESTORE_HINT)
                return {'FINISHED'}
            return {'PASS_THROUGH'}
        if role == '3D' and event.type == 'MOUSEMOVE':
            spatial_inspect.observe_measure(context, event)
            spatial_surface.observe(context, event)
        if mode == 'PLACE' and event.type == 'MOUSEMOVE':
            placement_ui.observe_pointer(context, event)
        if (spatial_action or event.type in {'G', 'R', 'B', 'F', 'TAB', 'ESC', 'RET', 'NUMPAD_ENTER'}) and (
            region.type != 'WINDOW' or not _inside_canvas(event, context.area, region)
        ):
            return {'PASS_THROUGH'}
        if role == '3D' and event.type == 'ESC' and spatial_inspect.cancel_measure(context):
            return {'FINISHED'}
        if role == '3D' and event.type in {'RET', 'NUMPAD_ENTER'} and placement_ui.pending(context):
            bpy.ops.gpw.spatial_action(action='APPLY')
            return {'FINISHED'}
        if role == '3D' and event.type == 'ESC' and spatial_surface.cancel(context):
            return {'FINISHED'}
        if role == '3D' and spatial_action and (mode in {'PLACE', 'SELECT_PICK'}
                                                 or spatial_action in {'FIT_ALL', 'FIT_SELECTED', 'SELECT_PICK'}):
            bpy.ops.gpw.spatial_action(action=spatial_action)
            return {'FINISHED'}
        if role == '3D' and mode in {'PLACE', 'SELECT_PICK'}:
            action = {'G': 'MOVE', 'R': 'ROTATE', 'B': 'BEND_RADIUS'}.get(event.type)
            if action:
                spatial_inspect.cancel_measure(context)
                if mode == 'SELECT_PICK':
                    workspace.set_tool(context, 'PLACE')
                    if context.scene.gpw_ui.tool != 'PLACE':
                        return {'FINISHED'}
                bpy.ops.gpw.placement_adjust('INVOKE_DEFAULT', action=action)
                return {'FINISHED'}
            if event.type == 'F':
                bpy.ops.gpw.spatial_action(action='FLAT')
                return {'FINISHED'}
        # The paper workspace owns rotations. Other workspaces retain Blender's keymap.
        if event.type == 'R':
            return {'FINISHED'}
        is_canvas = role == '2D' and region.type == 'WINDOW' and rv3d is not None
        if mode == 'DRAW' and role == '2D' and region.type == 'WINDOW':
            _draw_hover_event(context, event)
        elif mode == 'EDIT' and is_canvas and event.type == 'G' and _inside_canvas(event, context.area, region):
            select_alignment_reference(context, region, rv3d, _mouse(event, region))
            redraw(context)
        if event.type in {'G', 'TAB'}:
            return {'FINISHED'}
        if event.type == 'MOUSEMOVE' and mode == 'EDIT':
            if is_canvas:
                key = _on_screen_hover_key(context)
                pixel = _mouse(event, region)
                target = _pick_mark(context, region, rv3d, pixel) if _inside_canvas(event, context.area, region) else None
                if (target.key if target else None) != _hover_marks.get(key):
                    if target is None:
                        _hover_marks.pop(key, None)
                    else:
                        _hover_marks[key] = target.key
                    context.area.tag_redraw()
            else:
                for area in context.screen.areas:
                    key = _scene_key(context), area.as_pointer()
                    if _hover_marks.pop(key, None) is not None:
                        area.tag_redraw()
        return {'PASS_THROUGH'}


class GPW_OT_interact(bpy.types.Operator):
    bl_idname = 'gpw.interact'
    bl_label = '纸样画布'
    bl_description = '在二维纸样画布与三维视口中处理单击选片、拖拽排版与轮廓绘制'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return workspace.role(context) is not None and context.region is not None and context.region.type == 'WINDOW'

    def invoke(self, context, event):
        region, rv3d = context.region, context.region_data
        pixel = _mouse(event, region)
        if rv3d is None or not _inside_canvas(event, context.area, region):
            return {'PASS_THROUGH'}
        if workspace.route_toolbar_event(context, event):
            return {'FINISHED'}
        from . import cut_ui, mirror_ui

        if mirror_ui.click(context, event, pixel):
            return {'FINISHED'}
        if cut_ui.pending(context):
            return cut_ui.click(context, event, pixel)
        role = workspace.role(context)
        ui = context.scene.gpw_ui
        from . import internal_ui

        if ui.tool in {'FASTENER', 'SELECT', 'SELECT_PICK'}:
            from . import cloth_grab_ui, fastener_ui
            if ui.tool == 'FASTENER' or not cloth_grab_ui.enabled(context.scene):
                if fastener_ui.click(context, event, pixel):
                    return {'FINISHED'}

        checked_cloth_notch = False
        if role == '3D' and ui.tool in {'SELECT', 'SELECT_PICK'}:
            from . import cloth_grab_ui
            if cloth_grab_ui.available(context) and not (event.shift or event.ctrl or event.alt or event.oskey):
                if cloth_grab_ui.state(context.scene).holding:
                    return {'FINISHED'}
                from . import notch_ui
                checked_cloth_notch = True
                if notch_ui.quick_select(context, event, pixel):
                    return {'FINISHED'}
                hit = cloth_grab_ui.pick(context, pixel)
                if hit is not None:
                    self.cloth_drag = cloth_grab_ui.PointerDrag(context, pixel, hit)
                    context.window_manager.modal_handler_add(self)
                    return {'RUNNING_MODAL'}

        from . import dart_ui, pleat_ui
        if ui.tool=='ALLOWANCE' and role=='2D':
            from . import allowance_ui
            if event.shift:return bpy.ops.gpw.allowance_box('INVOKE_DEFAULT')
            allowance_ui.click(context,pixel)
            return {'FINISHED'}
        if ui.tool == 'PLEAT':
            return {'FINISHED'} if pleat_ui.click(context,event,pixel) else {'PASS_THROUGH'}
        if ui.tool in {'SELECT','SELECT_PICK'} and pleat_ui.click(context,event,pixel,quick=True):
            return {'FINISHED'}
        if ui.tool == 'DART':
            return {'FINISHED'} if dart_ui.click(context, event, pixel) else {'PASS_THROUGH'}
        if ui.tool in {'SELECT', 'SELECT_PICK'} and dart_ui.click(context, event, pixel, quick=True):
            return {'FINISHED'}
        if ui.tool == 'NOTCH':
            from . import notch_ui

            return notch_ui.click(context, event, pixel)
        if ui.tool == 'SURFACE_PEN':
            from . import surface_pen_ui
            result, self.surface_drag = surface_pen_ui.start(context, event, pixel)
            if self.surface_drag is not None:
                self.scene_key = _scene_key(context)
                self.area_key = context.area.as_pointer()
                self.region_key = region.as_pointer()
                self.mode = 'SURFACE_PEN'
                context.window_manager.modal_handler_add(self)
            return result or {'PASS_THROUGH'}
        if ui.tool in {'SELECT', 'SELECT_PICK'}:
            from . import notch_ui

            if not checked_cloth_notch and notch_ui.quick_select(context, event, pixel):
                return {'FINISHED'}
        if ui.tool in {internal_ui.TOOL, 'SELECT', 'SELECT_PICK'}:
            handler = internal_ui.start if ui.tool == internal_ui.TOOL else internal_ui.start_selection
            result, self.line_drag = handler(context, event, pixel)
            if self.line_drag is not None:
                self.scene_key = _scene_key(context)
                self.area_key = context.area.as_pointer()
                self.region_key = region.as_pointer()
                self.mode = internal_ui.TOOL
                context.window_manager.modal_handler_add(self)
            if result is not None:
                return result
        if role == '2D' and ui.tool == 'GRAIN':
            from . import grain_ui

            return grain_ui.click(context, event, pixel)
        if role == '3D':
            from . import pin_ui

            result = pin_ui.click(context, event, pixel)
            if result is not None:
                return result
        if ui.tool == 'SEAM':
            from . import seam_ui
            return seam_ui.click(context, event, pixel)
        if ui.tool == 'SELECT':
            from . import seam_ui
            if seam_ui.quick_select(context, event, pixel):
                return {'FINISHED'}
        if role == '3D':
            if simulation_view.state(context.scene) != 'IDLE':
                return {'FINISHED'}
            from . import placement_ui, spatial_inspect, spatial_select, spatial_surface
            surface_event = spatial_surface.click(context, event)
            if surface_event is not None:
                return surface_event
            if spatial_inspect.measure_click(context, event):
                return {'FINISHED'}
            if event.shift and not (event.alt or event.ctrl or event.oskey):
                if spatial_inspect.active(context):
                    return {'FINISHED'}
                if ui.tool == 'SELECT':
                    workspace.set_tool(context, 'SELECT_PICK')
                if ui.tool == 'PLACE' and not placement_ui.pending(context):
                    return spatial_select.click(context, event)
            if ui.tool == 'SELECT_PICK':
                return spatial_select.click(context, event)
        if ui.tool == 'PLACE':
            from . import placement_ui

            placement_event = placement_ui.begin_interaction(context, event)
            if placement_event is not None:
                return placement_event
        if role == '3D':
            hits = placement_view.pick_pieces(context, region, rv3d, pixel)
            if not hits:
                return {'PASS_THROUGH'}
            pieces = [hit.piece_id for hit in hits]
            i = (pieces.index(ui.active_id) + 1) % len(pieces) if event.alt and ui.active_id in pieces else 0
            workspace.request_selection(context, pieces[i])
            return {'FINISHED'}
        point = _paper(region, rv3d, pixel)
        if point is None:
            return {'PASS_THROUGH'}
        self.scene_key = _scene_key(context)
        self.area_key = context.area.as_pointer()
        self.region_key = region.as_pointer()
        self.mode = ui.tool
        if role == '2D' and self.mode == 'DRAW':
            draft = _draft(context)
            if draft is None:
                draft = _hover_drafts.pop(self.scene_key, None) or _new_draft(context)
                _drafts[self.scene_key] = draft
            self.token = object()
            draft.owner = self.token
            api.set_edit_lock(context.scene, True)
            _notices.pop(self.scene_key, None)
            self._begin_draft_point(context, region, rv3d, draft, event, pixel)
            context.window_manager.modal_handler_add(self)
            redraw(context)
            return {'RUNNING_MODAL'}

        radius = _pick_radius(region, rv3d, pixel, point)
        revision, shapes, candidates = _pick_pieces(context, point, radius)
        pid, double = _choose_piece(context.area, pixel, candidates, ui.active_id, event.alt)
        mark = _pick_mark(context, region, rv3d, pixel) if role == '2D' and self.mode == 'EDIT' else None
        if mark is not None:
            pid = mark.piece
        if not workspace.request_selection(context, pid):
            return {'FINISHED'}
        if not pid or self.mode == 'PLACE':
            return {'FINISHED'}
        shape = shapes[pid]
        self.drag_pid = pid
        self.token = object()
        if double and self.mode == 'SELECT':
            workspace.set_tool(context, 'EDIT')
            self.mode = 'EDIT'
        if self.mode == 'EDIT':
            if mark is None:
                mark = _pick_mark(context, region, rv3d, pixel, piece_id=pid)
            result = ('HANDLE' if mark.handle else 'POINT', mark.index, mark.handle) if mark is not None else (
                _pick_edit_edge(shape, subtract(point, shape.piece['layout']), radius))
            if result is None:
                ui.point_id = ui.edge_id = ''
                workspace.set_fillet_preview(context)
                return {'FINISHED'}
            mode, index, handle = result
            if mode == 'POINT':
                ui.point_id = shape.piece['points'][index]['id']
                ui.edge_id = ''
            else:
                ui.edge_id = shape.piece['edges'][index]['id']
                ui.point_id = ''
            workspace.set_fillet_preview(context)
            drag = Drag(shape.piece, revision, mode, point, pixel, index, handle)
        else:
            drag = Drag(shape.piece, revision, 'LAYOUT', point, pixel)
            if self.mode == 'SELECT':
                from . import layout_snap

                doc, cached_shapes, cached_index = _cached(context)
                drag.layout_gesture = layout_snap.begin(context, doc, cached_shapes, pid, point, radius,
                                                        index=cached_index)
        _drags[self.scene_key] = drag
        self.drag = drag
        context.window_manager.modal_handler_add(self)
        redraw(context)
        return {'RUNNING_MODAL'}

    def _area_region(self, context):
        if context.window is None or not context.window.screen:
            return None, None
        area = next((a for a in context.window.screen.areas if a.as_pointer() == self.area_key), None)
        if area is None or area.type != 'VIEW_3D':
            return None, None
        return area, next((r for r in area.regions if r.as_pointer() == self.region_key), None)

    def _begin_draft_point(self, context, region, rv3d, draft, event, pixel):
        if event.ctrl and draft.vertices:
            point = _paper(region, rv3d, pixel)
            if point is not None:
                gap, index = min((distance(knot.point, point), index) for index, knot in enumerate(draft.vertices))
                if gap <= _pick_radius(region, rv3d, pixel, point):
                    draft.repair = index
                    draft.mouse = pixel
                    draft.aim = draft.vertices[index].point
                    draft.target = draft.alignment = None
                    _update_ghost(draft, context.scene.gpw_ui)
                    return
        _update_aim(context, region, rv3d, draft, pixel, event.alt, event.shift)
        if draft.aim is not None:
            close = draft.target is not None and draft.target.kind == 'CLOSE'
            draft.held = (draft.aim, close, pixel)
            draft.handle = _ORIGIN
            _update_ghost(draft, context.scene.gpw_ui)

    def _end_draft_point(self, context, region, rv3d, draft, event, pixel):
        if draft.repair is not None:
            _update_aim(context, region, rv3d, draft, pixel, event.alt, event.shift)
            if draft.aim is not None:
                original = draft.vertices[draft.repair]
                if distance(original.point, draft.aim) > 1e-7:
                    _remember(draft)
                    draft.vertices[draft.repair] = gestures.Knot(draft.aim, original.through, original.handle)
            draft.repair = None
        elif draft.held:
            point, close, down = draft.held
            draft.held = None
            if close and distance(down, pixel) <= 4:
                return finish_draft(context)
            if not close:
                ui = context.scene.gpw_ui
                handle = draft.handle
                if distance(down, pixel) > 4:
                    released = _paper(region, rv3d, pixel)
                    if released is not None:
                        handle = subtract(released, point)
                _remember(draft)
                draft.vertices.append(gestures.Knot(point, ui.curve_mode == 'PASS', handle))
        draft.handle = _ORIGIN
        draft.aim = None
        draft.target = draft.alignment = None
        _update_ghost(draft, context.scene.gpw_ui)
        return False

    def _draw_modal(self, context, region, rv3d, draft, event, pixel, inside):
        if inside and not draft.held and draft.repair is None and workspace.route_toolbar_event(context, event):
            return {'RUNNING_MODAL'}
        if inside and event.type == 'Z' and event.ctrl and event.value == 'PRESS':
            _restore_history(context, event.shift)
            return {'RUNNING_MODAL'}
        if inside and event.type == 'Y' and event.ctrl and event.value == 'PRESS':
            _restore_history(context, True)
            return {'RUNNING_MODAL'}
        if not inside:
            if event.type == 'LEFTMOUSE' and event.value == 'RELEASE' and (draft.held or draft.repair is not None):
                draft.held = draft.repair = draft.aim = draft.target = draft.alignment = None
                draft.handle = _ORIGIN
                _update_ghost(draft, context.scene.gpw_ui)
                redraw(context)
            elif event.type == 'MOUSEMOVE' and draft.mouse is not None and not draft.held:
                draft.mouse = draft.aim = draft.target = draft.alignment = None
                _update_ghost(draft, context.scene.gpw_ui)
                redraw(context)
            return {'PASS_THROUGH'}
        if event.type == 'ESC' and event.value == 'PRESS':
            if draft.merge_preview is not None:
                run_draft_merge(context, 'CANCEL')
                return {'RUNNING_MODAL'}
            cancel_draft(context)
            return {'CANCELLED'}
        if event.type == 'M' and event.value == 'PRESS' and not draft.held and draft.repair is None:
            run_draft_merge(context)
            return {'RUNNING_MODAL'}
        if draft.merge_preview is not None and event.type in {'LEFTMOUSE', 'TAB'}:
            return {'RUNNING_MODAL'}
        if draft.merge_preview is not None:
            return {'PASS_THROUGH'}
        if event.type == 'G' and event.value == 'PRESS' and not (event.ctrl or event.alt or draft.held):
            if not event.is_repeat and select_alignment_reference(context, region, rv3d, pixel, draft):
                draft.cycle = 0
                _update_aim(context, region, rv3d, draft, pixel, force_guide=event.shift)
        elif event.type == 'TAB' and event.value == 'PRESS' and not event.ctrl and not draft.held:
            draft.cycle += -1 if event.shift else 1
            _update_aim(context, region, rv3d, draft, pixel, event.alt)
        elif event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            self._begin_draft_point(context, region, rv3d, draft, event, pixel)
        elif event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            if self._end_draft_point(context, region, rv3d, draft, event, pixel):
                return {'FINISHED'}
        elif event.type == 'MOUSEMOVE' and draft.held and not draft.held[1]:
            point = _paper(region, rv3d, pixel)
            if point is not None and distance(pixel, draft.held[2]) > 4:
                draft.handle = subtract(point, draft.held[0])
            else:
                draft.handle = _ORIGIN
            draft.mouse = pixel
            _update_ghost(draft, context.scene.gpw_ui)
        elif event.type in _GUIDE_EVENTS and not draft.held:
            _update_aim(context, region, rv3d, draft, pixel, *_guide_modifiers(event))
        else:
            return {'PASS_THROUGH'}
        redraw(context)
        return {'RUNNING_MODAL'}

    def _update_drag(self, context, region, rv3d, drag, pixel, no_snap=False, force_guide=False):
        drag.mouse = pixel
        if not drag.moved and distance(pixel, drag.pixel) <= 4:
            return
        point = _paper(region, rv3d, pixel)
        if point is None:
            return
        if not drag.moved:
            if drag.mode != 'LAYOUT' or not api.is_edit_locked(context.scene):
                api.set_edit_lock(context.scene, True)
                if drag.mode == 'LAYOUT':
                    drag.layout_lock_scene = context.scene
            drag.moved = True
        drag.delta = subtract(point, drag.start)
        drag.alignment = drag.alignment_pin = None
        if drag.layout_gesture is not None:
            from . import layout_snap

            if drag.guide_mouse is None or distance(drag.guide_mouse, pixel) > 4.:
                drag.guide_mouse, drag.guide_cycle = pixel, 0
            radius = _pick_radius(region, rv3d, pixel, point)
            drag.layout_aim = layout_snap.aim(drag.layout_gesture, drag.delta, radius,
                                              no_snap=no_snap, force=force_guide, cycle=drag.guide_cycle)
            drag.layout_no_snap, drag.layout_force = no_snap, force_guide
            drag.delta = drag.layout_aim.delta
        elif drag.mode == 'POINT' and not no_snap:
            if drag.guide_mouse is None or distance(drag.guide_mouse, pixel) > 4:
                drag.guide_mouse, drag.guide_cycle = pixel, 0
            _, _, index = _cached(context)
            visible = _visible_sources(context)
            vertex = drag.piece['points'][drag.index]
            initial = add(_data_point(vertex), drag.piece['layout'])
            own_key = (drag.piece['id'], vertex['id'])
            pinned = _pinned_reference(context, index, visible)
            if pinned is not None and pinned.key == own_key:
                pinned = None
            drag.alignment_pin = pinned
            original = snapping.Target(initial, 'POINT', own_key) if force_guide and pinned is None else None
            position = add(initial, drag.delta)
            radius = _pick_radius(region, rv3d, pixel, point) * 0.6
            guides = index.alignments(position, radius, visible, previous=original, reference=pinned,
                                      excluded=() if original else (own_key,), force=force_guide)
            if guides:
                choices = snapping.sort_targets(guides, position)
                drag.alignment = choices[drag.guide_cycle % len(choices)]
                drag.delta = subtract(drag.alignment.point, initial)
        if drag.mode == 'HANDLE':
            original = drag.piece['edges'][drag.index][drag.handle]
            drag.cursor = add(original, drag.delta)
        if drag.mode != 'LAYOUT':
            previous = drag.shape or _cached(context)[1].get(drag.piece['id'])
            action = gestures.drag_action(drag.piece, drag.mode, drag.index, drag.handle, drag.delta, drag.cursor)
            try:
                changed = gestures.drag_preview(drag.piece, action)
                if drag.mode == 'HANDLE':
                    geometry.validate(changed)
            except ValueError as exc:
                drag.handle_blocked = drag.mode == 'HANDLE'
                _notices[self.scene_key] = str(exc)
            else:
                drag.handle_blocked = False
                _notices.pop(self.scene_key, None)
                drag.shape = Shape(changed, fill=False, previous=previous)

    def _commit_drag(self, context, drag):
        from . import mirror_ui

        if not drag.moved or drag.handle_blocked or not any(drag.delta):
            return
        action = gestures.drag_action(drag.piece, drag.mode, drag.index, drag.handle, drag.delta, drag.cursor)
        try:
            mirror_ui.commit_edit(context, {'actions': [action], 'expected_revision': drag.revision})
        except ValueError as exc:
            _notices[self.scene_key] = str(exc)
        else:
            _notices.pop(self.scene_key, None)

    def _end_drag(self, context):
        if _drags.get(self.scene_key) is self.drag:
            _drags.pop(self.scene_key, None)
            _release_layout_lock(self.drag)
        redraw(context)

    def _drag_modal(self, context, region, rv3d, event, pixel, inside):
        drag = self.drag
        if _drags.get(self.scene_key) is not drag or event.type == 'ESC':
            if drag.handle_blocked and _drags.get(self.scene_key) is drag:
                _notices.pop(self.scene_key, None)
            self._end_drag(context)
            return {'CANCELLED'}
        if drag.layout_gesture is not None:
            pid = drag.piece['id']
            if (context.scene.gpw_ui.tool != self.mode or not workspace.is_visible(context, pid, '2D')
                    or workspace.is_locked(context, pid, '2D')):
                self._end_drag(context)
                return {'CANCELLED'}
            if api.view(context.scene)['revision'] != drag.revision:
                _notices[self.scene_key] = '纸样已改变，请重新拖动排版。'
                self._end_drag(context)
                return {'CANCELLED'}
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            if inside and not workspace.is_locked(context, drag.piece['id'], '2D'):
                self._update_drag(context, region, rv3d, drag, pixel, *_guide_modifiers(event))
                self._commit_drag(context, drag)
            self._end_drag(context)
            return {'FINISHED'}
        guide_drag = drag.mode == 'POINT' or drag.layout_gesture is not None
        if event.type == 'TAB' and event.value == 'PRESS' and inside and drag.moved and guide_drag:
            drag.guide_cycle += -1 if event.shift else 1
            self._update_drag(context, region, rv3d, drag, pixel, event.alt,
                              drag.layout_gesture is not None and drag.layout_force)
            redraw(context)
            return {'RUNNING_MODAL'}
        if inside and (event.type == 'MOUSEMOVE' or (guide_drag and event.type in _GUIDE_EVENTS)):
            self._update_drag(context, region, rv3d, drag, pixel, *_guide_modifiers(event))
            redraw(context)
            return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}

    def modal(self, context, event):
        if getattr(self, 'cloth_drag', None) is not None:
            return self.cloth_drag.modal(context, event)
        if getattr(self, 'surface_drag', None) is not None:
            from . import surface_pen_ui
            if context.scene is None or _scene_key(context) != self.scene_key:
                return {'CANCELLED'}
            area, region = self._area_region(context)
            if area is None or region is None:
                surface_pen_ui.action(context, 'CANCEL')
                return {'CANCELLED'}
            with context.temp_override(area=area, region=region):
                return surface_pen_ui.modal(context, event, _mouse(event, region),
                                            _inside_canvas(event, area, region), self.surface_drag)
        line_drag = getattr(self, 'line_drag', None)
        if context.scene is None or _scene_key(context) != self.scene_key:
            if line_drag is not None:
                from . import internal_ui

                internal_ui.end_drag(line_drag)
            elif self.mode != 'DRAW':
                self._end_drag(context)
            return {'FINISHED', 'PASS_THROUGH'}
        area, region = self._area_region(context)
        if line_drag is not None:
            from . import internal_ui

            if area is None or region is None:
                internal_ui.end_drag(line_drag)
                internal_ui.cancel(context)
                return {'CANCELLED'}
            with context.temp_override(area=area, region=region):
                return internal_ui.modal(context, event, _mouse(event, region),
                                         _inside_canvas(event, area, region), self.line_drag)
        if self.mode == 'DRAW':
            draft = _draft(context)
            if draft is None or draft.owner is not self.token:
                return {'FINISHED', 'PASS_THROUGH'}
            if area is None or region is None or context.scene.gpw_ui.tool != 'DRAW':
                draft.owner = draft.held = draft.repair = draft.target = draft.aim = draft.alignment = None
                _update_ghost(draft, context.scene.gpw_ui)
                redraw(context)
                return {'FINISHED', 'PASS_THROUGH'}
        elif area is None or region is None:
            self._end_drag(context)
            return {'FINISHED', 'PASS_THROUGH'}
        rv3d = area.spaces.active.region_3d
        pixel = _mouse(event, region)
        inside = _inside_canvas(event, area, region)
        with context.temp_override(area=area, region=region):
            if self.mode == 'DRAW':
                return self._draw_modal(context, region, rv3d, draft, event, pixel, inside)
            return self._drag_modal(context, region, rv3d, event, pixel, inside)


@persistent
def _reset_transient(*_):
    from . import allowance_ui
    allowance_ui._states.clear()
    from . import fastener_ui
    fastener_ui.clear()
    from . import internal_line_snap, internal_surface, surface_pen_core, surface_pen_guides, surface_pen_ink, surface_pen_ui

    from . import dart_ui, pleat_ui
    dart_ui.clear()
    pleat_ui.clear()
    surface_pen_ui.clear()
    surface_pen_core.clear()
    surface_pen_guides.clear()
    surface_pen_ink.clear()
    internal_line_snap.clear()
    internal_surface.clear()
    _drafts.clear()
    _hover_drafts.clear()
    for drag in _drags.values():
        _release_layout_lock(drag)
    _drags.clear()
    _notices.clear()
    _scene_cache.clear()
    _pick_cycle.clear()
    _marker_layouts.clear()
    _hover_marks.clear()
    _alignment_refs.clear()
    placement_view.reset()
    simulation_view.reset()


_classes = (GPW_OT_pending_history, GPW_OT_canvas_redo, GPW_OT_redo_shortcut, GPW_OT_exit_edit, GPW_OT_canvas_hover, GPW_OT_interact)


def _register_hover_keymap():
    manager = bpy.context.window_manager
    keyconfig = manager.keyconfigs.addon if manager is not None else None
    if keyconfig is None:
        return
    shortcuts = [(key, 'PRESS', {}) for key in ('G', 'R', 'B', 'F', 'ESC', 'RET', 'NUMPAD_ENTER')]
    shortcuts.extend((key, 'PRESS', {'shift': shift, 'alt': alt}) for key, shift, alt in _SPATIAL_KEYS)
    tabs = [('TAB', 'PRESS', {}), ('TAB', 'PRESS', {'shift': True})]
    hover = [('MOUSEMOVE', 'ANY', {'any': True})]
    hover.extend((key, 'ANY', {'any': True}) for key in sorted(_ALT_KEYS | _SHIFT_KEYS))
    # Object keymaps precede View3D. Install viewport shortcuts alongside the
    # native commands they guard. The operator poll keeps ordinary workspaces intact.
    maps = [('3D View', 'VIEW_3D', [*hover, *shortcuts, *tabs]),
            ('Object Non-modal', 'EMPTY', [*shortcuts, *tabs]), ('Object Mode', 'EMPTY', shortcuts)]
    for name, space, keys in maps:
        keymap = keyconfig.keymaps.new(name=name, space_type=space)
        for key, value, modifiers in keys:
            item = keymap.keymap_items.new(GPW_OT_canvas_hover.bl_idname, key, value, head=True, **modifiers)
            _hover_keymaps.append((keymap, item))


def register():
    try:
        for cls in _classes:
            bpy.utils.register_class(cls)
            _registered.append(cls)
        _register_hover_keymap()
        _draw_handlers.append(bpy.types.SpaceView3D.draw_handler_add(_draw_world, (), 'WINDOW', 'POST_VIEW'))
        _draw_handlers.append(bpy.types.SpaceView3D.draw_handler_add(_draw_pixel, (), 'WINDOW', 'POST_PIXEL'))
        bpy.app.handlers.load_pre.append(_reset_transient)
        bpy.app.handlers.depsgraph_update_post.append(placement_view.reference_geometry_changed)
    except Exception:
        unregister()
        raise


def unregister():
    global _shader
    if _reset_transient in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_reset_transient)
    if placement_view.reference_geometry_changed in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(placement_view.reference_geometry_changed)
    while _hover_keymaps:
        keymap, item = _hover_keymaps.pop()
        keymap.keymap_items.remove(item)
    for handler in _draw_handlers:
        bpy.types.SpaceView3D.draw_handler_remove(handler, 'WINDOW')
    _draw_handlers.clear()
    while _registered:
        bpy.utils.unregister_class(_registered.pop())
    _reset_transient()
    _shader = None
    point_marks.reset()
    placement_view.reset(clear_shaders=True)
    simulation_view.reset(clear_shader=True)
