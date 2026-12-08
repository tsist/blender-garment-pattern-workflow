"""Read and write ordinary style lines using the displayed cloth's material chart."""

from array import array
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from hashlib import blake2b
from math import dist, isfinite

import bpy
from bpy_extras import view3d_utils
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import api, geometry, gestures, internal_lines, internal_surface, live_cloth, pins, placement_view, seams, workspace


_VISIBILITY_EPS_M = .000025
_SEAM_EPS_MM = .1
_CACHES = OrderedDict()


def clear():
    """Release transient cloth and chart references at workspace teardown."""
    _CACHES.clear()


@dataclass(frozen=True)
class Pick:
    status: str
    piece_id: str | None = None
    paper: tuple[float, float] | None = None
    world: tuple[float, float, float] | None = None
    distance: float | None = None
    normal: tuple[float, float, float] | None = None
    blocker: str | None = None
    face_index: int | None = None


class _LiveSurface:
    def __init__(self, points, triangles, paper):
        self.points, self.triangles, self.paper = points, triangles, paper
        self.world = points
        self.bounds = placement_view._bounds(self.world)
        self.bvh = None

    def cast(self, pid, origin, direction):
        if self.bvh is None:
            self.bvh = BVHTree.FromPolygons(self.world, self.triangles, all_triangles=True)
        point, normal, index, distance = self.bvh.ray_cast(origin, direction)
        if point is None:
            return None
        face = self.triangles[index]
        weights = placement_view._barycentric(point, *(Vector(self.world[i]) for i in face))
        paper = tuple(sum(self.paper[i][axis] * weight for i, weight in zip(face, weights)) for axis in range(2))
        return placement_view.Hit(pid, paper, tuple(point), distance, tuple(normal), face_index=index)


class _Cache:
    def __init__(self):
        self.shapes = {}
        self.live = {}
        self.charts = {}


def _cache(scene):
    uid = scene.session_uid
    if uid not in _CACHES:
        _CACHES[uid] = _Cache()
        if len(_CACHES) > 2:
            _CACHES.popitem(last=False)
    _CACHES.move_to_end(uid)
    return _CACHES[uid]


def _mode(scene, view, *, allow_running=False):
    from . import worn_grab

    if view not in {'AUTO', 'PLACED', 'PAUSED'}:
        raise ValueError('布面视图须为 AUTO、PLACED 或 PAUSED。')
    if worn_grab.active(scene):
        return 'WORN' if allow_running and view == 'AUTO' and worn_grab.ready(scene) else 'RUNNING'
    state = live_cloth.state(scene)
    if state == live_cloth.RUNNING:
        if allow_running:
            return 'LIVE' if view == 'AUTO' and not live_cloth.inputs_changed(scene) else 'STALE'
        return 'RUNNING'
    shown = 'PAUSED' if state == live_cloth.PAUSED else 'PLACED'
    if view not in {'AUTO', shown} or (shown == 'PAUSED' and live_cloth.inputs_changed(scene)):
        return 'STALE'
    return shown


def _visible(doc, visible_ids, context):
    pieces = doc['pieces']
    if visible_ids is None:
        allowed = pieces
    else:
        if isinstance(visible_ids, str):
            raise ValueError('可见裁片须以稳定 ID 列表指定。')
        try:
            allowed = frozenset(visible_ids)
        except TypeError as exc:
            raise ValueError('可见裁片须以稳定 ID 列表指定。') from exc
        if not allowed <= pieces.keys():
            raise ValueError('可见裁片清单包含失效的 ID。')
    return tuple(pid for pid in pieces if pid in allowed
                 and (context is None or workspace.is_visible(context, pid, '3D')))


def _reference_name(scene, reference):
    if reference is False:
        return None
    if isinstance(reference, str) and reference:
        return reference
    if reference is not None:
        raise ValueError('参考物须为当前场景中的网格对象名，或 false。')
    settings = getattr(scene, 'gpw_place', None)
    if settings is not None and settings.show_reference and settings.reference is not None:
        return settings.reference.name
    return None


def _evaluated_reference(scene, context, name):
    if name is None:
        return None
    obj = scene.objects.get(name)
    if obj is None or obj.type != 'MESH':
        raise ValueError('当前场景中找不到所指定的网格参考物。')
    provider = context or bpy.context
    if provider.scene == scene:
        return obj.evaluated_get(provider.evaluated_depsgraph_get())
    with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
        return obj.evaluated_get(bpy.context.evaluated_depsgraph_get())


def _cast_reference(obj, origin, direction):
    matrix = obj.matrix_world
    inverse = matrix.inverted_safe()
    local_direction = inverse.to_3x3() @ direction
    if local_direction.length_squared <= 1e-20:
        return None
    hit, point, normal, _ = obj.ray_cast(inverse @ origin, local_direction.normalized())
    if not hit:
        return None
    world = matrix @ point
    unit_normal = (inverse.to_3x3().transposed() @ normal).normalized()
    return placement_view.Hit(None, None, tuple(world), (world - origin).dot(direction), tuple(unit_normal), obj.name)


def _surfaces(scene, doc, visible, mode, context=None):
    from . import canvas, worn_grab

    cache = _cache(scene)
    if mode in {'PAUSED', 'LIVE', 'WORN'}:
        backend = worn_grab if mode == 'WORN' else live_cloth
        snapshots = backend.surfaces(scene)
        allowed = frozenset(visible)
        result = []
        for pid, (points, triangles) in snapshots.items():
            if pid not in allowed or not len(points) or not len(triangles):
                continue
            paper = backend.material_chart(scene, pid)
            if len(paper) != len(points):
                continue
            previous = cache.live.get(pid)
            if (previous is None or previous.points is not points or previous.triangles is not triangles
                    or previous.paper is not paper):
                previous = cache.live[pid] = _LiveSurface(points, triangles, paper)
            result.append((pid, previous))
        return result

    cache.live.clear()
    shapes = cache.shapes
    preview = None
    if context is not None:
        displayed_doc, displayed_shapes, _ = canvas._cached(context)
        if displayed_doc is doc:
            shapes = displayed_shapes
        preview = placement_view.preview_tuple(placement_view.view_hints(context))
    active = getattr(getattr(scene, 'gpw_ui', None), 'active_id', '')
    result = []
    for pid in sorted(visible, key=lambda key: key == active):
        piece = doc['pieces'][pid]
        shape = shapes.get(pid)
        if shape is None or shape.piece is not piece:
            shape = cache.shapes[pid] = canvas.Shape(piece, fill=False, previous=cache.shapes.get(pid))
        pose, flat = placement_view._evaluated_piece(doc, pid, shape, preview)
        result.append((pid, placement_view._surface(scene, pid, shape, pose, flat)))
    return result


def _components(value, count, label):
    if isinstance(value, (str, bytes, dict)):
        raise ValueError(f'{label}须有 {count} 个有限数值。')
    try:
        fields = tuple(value)
        if len(fields) != count or any(isinstance(x, (bool, str, bytes)) for x in fields):
            raise ValueError
        result = tuple(float(x) for x in fields)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{label}须有 {count} 个有限数值。') from exc
    if not all(isfinite(x) for x in result):
        raise ValueError(f'{label}须有 {count} 个有限数值。')
    return result


def _ray_vectors(origin, direction):
    origin = Vector(_components(origin, 3, '射线起点（世界米）'))
    direction = Vector(_components(direction, 3, '射线方向'))
    if not all(isfinite(value) for value in (*origin, *direction)):
        raise ValueError('射线超出 Blender 世界坐标范围。')
    if direction.length_squared <= 1e-20:
        raise ValueError('射线方向不能为零。')
    direction.normalize()
    if not all(isfinite(value) for value in direction) or not direction.length_squared:
        raise ValueError('射线方向超出 Blender 世界坐标范围。')
    return origin, direction


def _from_hit(hit, status, blocker=None):
    return Pick(status, hit.piece_id, hit.paper, hit.world, hit.distance, hit.normal, blocker, hit.face_index)


def _first(surfaces, reference, origin, direction, locked_piece, *, depth=float('inf'), context=None):
    front = _cast_reference(reference, origin, direction) if reference is not None else None
    if front is not None and not 0. <= front.distance <= depth:
        front = None
    best = front.distance if front is not None else depth
    for pid, surface in surfaces:
        if surface.bounds is None:
            continue
        center, radius = surface.bounds
        offset = center - origin
        axis = offset.dot(direction)
        if axis + radius < 0. or axis - radius > best:
            continue
        if (offset - axis * direction).length_squared > (radius + 1e-6) ** 2:
            continue
        hit = surface.cast(pid, origin, direction)
        if hit is not None and 0. <= hit.distance <= best:
            front, best = hit, hit.distance
    if front is None:
        return Pick('MISS')
    if front.reference:
        return _from_hit(front, 'BLOCKED', front.reference)
    if ((locked_piece is not None and front.piece_id != locked_piece)
            or (context is not None and workspace.is_locked(context, front.piece_id, '3D'))):
        return _from_hit(front, 'BLOCKED', front.piece_id)
    return _from_hit(front, 'HIT')


def pick(scene, doc, origin, direction, *, visible_ids=None, locked_piece=None, context=None,
         view='AUTO', reference=None, allow_running=False):
    """Find the frontmost displayed triangle from a world-metre ray."""
    mode = _mode(scene, view, allow_running=allow_running)
    if mode in {'RUNNING', 'STALE'}:
        return Pick(mode)
    visible = _visible(doc, visible_ids, context)
    if locked_piece is not None and locked_piece not in visible:
        return Pick('HIDDEN', blocker=locked_piece)
    origin, direction = _ray_vectors(origin, direction)
    surfaces = _surfaces(scene, doc, visible, mode, context)
    ref = _evaluated_reference(scene, context, _reference_name(scene, reference))
    return _first(surfaces, ref, origin, direction, locked_piece, context=context)


def _clip_ray(view, origin, direction):
    """Trim against the view's near and far planes before intersecting triangles."""
    matrix = view.perspective_matrix
    point = matrix @ Vector((*origin, 1.))
    step = matrix @ Vector((*direction, 0.))
    low, high = 0., float('inf')
    for a, b in ((point.w + point.z, step.w + step.z), (point.w - point.z, step.w - step.z)):
        if b > 1e-12:
            low = max(low, -a / b)
        elif b < -1e-12:
            high = min(high, -a / b)
        elif a < 0.:
            return None
    if high < low:
        return None
    return origin + direction * low, high - low


def pick_view(context, doc, pixel, *, visible_ids=None, locked_piece=None, allow_running=False):
    """Use the viewport camera and its clipping range to pick a displayed cloth point."""
    scene, region, view = context.scene, context.region, context.region_data
    if region is None or view is None or not 0 <= pixel[0] < region.width or not 0 <= pixel[1] < region.height:
        return Pick('MISS')
    mode = _mode(scene, 'AUTO', allow_running=allow_running)
    if mode in {'RUNNING', 'STALE'}:
        return Pick(mode)
    visible = _visible(doc, visible_ids, context)
    if locked_piece is not None and locked_piece not in visible:
        return Pick('HIDDEN', blocker=locked_piece)
    surfaces = _surfaces(scene, doc, visible, mode, context)
    ref = _evaluated_reference(scene, context, _reference_name(scene, None))
    bounds = [surface.bounds for _, surface in surfaces if surface.bounds is not None]
    if ref is not None:
        matrix = ref.matrix_world
        bounds.append(placement_view._bounds([matrix @ Vector(point) for point in ref.bound_box]))
    origin, direction = placement_view._ray(region, view, pixel, (bound for bound in bounds if bound is not None))
    limited = _clip_ray(view, origin, direction)
    if limited is None:
        return Pick('MISS')
    origin, depth = limited
    return _first(surfaces, ref, origin, direction, locked_piece, depth=depth, context=context)


def paper_to_world(scene, doc, pid, xy, *, context=None, view='AUTO', allow_running=False):
    """Interpolate on the same triangle chart used by the viewport, in world metres."""
    mode = _mode(scene, view, allow_running=allow_running)
    if pid not in doc['pieces'] or mode in {'RUNNING', 'STALE'}:
        return None
    surfaces = _surfaces(scene, doc, (pid,), mode, context)
    if not surfaces:
        return None
    surface = surfaces[0][1]
    if not len(surface.triangles):
        return None
    cache = _cache(scene).charts
    chart = cache.get(pid)
    if chart is None or chart.paper is not surface.paper or chart.faces is not surface.triangles:
        chart = cache[pid] = internal_surface._Chart(surface.paper, surface.triangles)
    piece = doc['pieces'][pid]
    binding = chart.point(_components(xy, 2, '材料坐标（毫米）'), piece)
    return internal_surface._world(surface.world, binding) if binding is not None else None


def visible_point(context, doc, pid, xy, *, visible_ids=None, allow_running=False):
    """Return this material point only if the same displayed patch is visible."""
    world = paper_to_world(context.scene, doc, pid, xy, context=context, allow_running=allow_running)
    if world is None or context.region is None or context.region_data is None:
        return None
    pixel = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, world)
    if pixel is None:
        return None
    hit = pick_view(context, doc, pixel, visible_ids=visible_ids, locked_piece=pid, allow_running=allow_running)
    if hit.status == 'HIT' and dist(hit.world, world) <= _VISIBILITY_EPS_M and dist(hit.paper, xy) <= _SEAM_EPS_MM:
        return world
    return None


def _line_ids(values, records, label):
    if values is None:
        return
    if not isinstance(values, (list, tuple)) or len(values) != len(records):
        raise ValueError(f'{label}稳定 ID 数量须与几何相同。')
    if len(set(seams._id(value, label) for value in values)) != len(values):
        raise ValueError(f'{label}稳定 ID 重复。')
    for record, value in zip(records, values):
        record['id'] = value


def construct_line(piece_id, line_id, name, points_mm, segment_kinds=None, *, binds=None,
                   point_ids=None, edge_ids=None, closed=False):
    """Construct a standard, editable paper-space internal line."""
    seams._id(piece_id, '裁片')
    seams._id(line_id, '片内线')
    if not isinstance(name, str) or not name.strip() or not isinstance(closed, bool):
        raise ValueError('请提供片内线名称和明确的闭合状态。')
    if not isinstance(points_mm, (tuple, list)):
        raise ValueError('材料点须为毫米坐标列表。')
    points = [_components(p, 2, '材料坐标（毫米）') for p in points_mm]
    count = len(points) if closed else max(len(points) - 1, 0)
    if segment_kinds is None:
        kinds = ('LINE',) * count
    elif (isinstance(segment_kinds, (tuple, list)) and len(segment_kinds) == count
          and all(isinstance(kind, str) and kind in {'LINE', 'SMOOTH', 'CUBIC'} for kind in segment_kinds)):
        kinds = segment_kinds
    else:
        raise ValueError('每段须指定 LINE 或 SMOOTH，且类型数量与线段一致。')
    # Existing through-point tangents supply continuous handles along adjacent smooth segments.
    drawing = gestures.stroke_piece([gestures.Knot(point, through=True) for point in points], line_id, name.strip(), closed)
    for edge, kind in zip(drawing['edges'], kinds):
        if kind == 'LINE':
            edge['kind'] = 'LINE'
            edge.pop('c1', None)
            edge.pop('c2', None)
    _line_ids(point_ids, drawing['points'], '片内线点')
    _line_ids(edge_ids, drawing['edges'], '片内线边')
    if binds is not None:
        if not isinstance(binds, (list, tuple)) or len(binds) != len(points):
            raise ValueError('净边锚列表须与材料点数量相同。')
        for point, bind in zip(drawing['points'], binds):
            if bind is not None:
                point['bind'] = deepcopy(bind)
    return {**{key: drawing[key] for key in ('id', 'name', 'points', 'edges')}, 'piece': piece_id, 'closed': closed}


def _sample_section(curve, lo, hi, tolerance=0.05):
    start, end = curve.point(lo), curve.point(hi)
    result = [start]
    stack = [(lo, hi, start, end, 0)]
    while stack:
        a, b, pa, pb, depth = stack.pop()
        middle = (a + b) / 2.
        pm = curve.point(middle)
        probes = [(curve.point(a + (b-a) * t), t) for t in (.25, .5, .75)]
        if depth >= 16 or all(dist(point, geometry._mix(pa, pb, t)) <= tolerance for point, t in probes):
            result.append(pb)
        else:
            stack.append((middle, b, pm, pb, depth + 1))
            stack.append((a, middle, pa, pm, depth + 1))
    return tuple(result)


def line_sections(doc, record):
    """Return sampled inside/outside runs and material positions where they cross."""
    piece = doc['pieces'].get(record['piece'])
    if piece is None:
        return (), ()
    line = internal_lines.evaluate(doc, {record['id']: record})[record['id']]
    if line['valid']:
        return tuple((False, tuple(map(tuple, path))) for path in line['paths']), ()
    outline = internal_lines._outline(piece)
    sections, crossings = [], []
    for index in range(len(line['edges'])):
        curve = geometry._curve(line, index)
        if dist(curve.a, curve.b) <= 1e-8:
            continue
        parts = internal_lines._curve_parts(curve)
        bounds = geometry._bounds(curve.point(t) for t in (0., *curve.extrema(), 1.))
        cuts, budget = {0., 1.}, [120000]
        for boundary, boundary_parts, box in outline:
            if not geometry._boxes_meet(bounds, box, internal_lines._CONTACT_MM):
                continue
            if 'LINE' in (curve.kind, boundary.kind):
                cuts.update(internal_lines._line_contacts(curve, boundary))
            else:
                cuts.update(internal_lines._curved_contacts(curve, boundary, parts, boundary_parts, budget))
        contacts = sorted(cuts)
        for lo, hi in zip(contacts, contacts[1:]):
            if hi - lo <= 1e-10:
                continue
            outside = not pins._contains(piece, curve.point((lo + hi) / 2.))
            path = _sample_section(curve, lo, hi)
            if sections and sections[-1][0] != outside:
                crossings.append(path[0])
            sections.append((outside, path))
    return tuple(sections), tuple(crossings)


def _reference_signature(ref):
    if ref is None:
        return None
    mesh = ref.data
    mesh.calc_loop_triangles()
    vertices = array('f', [0.]) * (3 * len(mesh.vertices))
    triangles = array('i', [0]) * (3 * len(mesh.loop_triangles))
    mesh.vertices.foreach_get('co', vertices)
    mesh.loop_triangles.foreach_get('vertices', triangles)
    digest = blake2b(digest_size=16)
    digest.update(vertices)
    digest.update(triangles)
    return ref.original.session_uid, tuple(float(x) for row in ref.matrix_world for x in row), digest.hexdigest()


def _state(scene, raw, mode, visible, ref):
    if mode == 'PAUSED':
        run = live_cloth._session(scene)
        frame = (run.owner, run.frame, tuple((pid, id(points), id(triangles))
                                           for pid, (points, triangles) in run.surfaces.items()))
    else:
        frame = None
    active = getattr(getattr(scene, 'gpw_ui', None), 'active_id', '')
    return api._signature((scene.session_uid, raw, mode, frame, visible, active, _reference_signature(ref)))


def _read_ray(ray, viewpoint):
    if isinstance(ray, dict) and set(ray) <= {'origin_m', 'direction'}:
        return _ray_vectors(ray.get('origin_m', viewpoint), ray.get('direction'))
    if viewpoint is not None:
        return _ray_vectors(viewpoint, ray)
    raise ValueError('射线须指定世界米起点和方向，或提供共用视点。')


def _message(status, blocker=None):
    return {
        'MISS': '射线没有命中可见布面。',
        'BLOCKED': f'布面被「{blocker}」遮挡或该片已锁定。',
        'HIDDEN': '锁定裁片在当前可见清单之外。',
        'RUNNING': '请先暂停模拟，再画布面款式线。',
        'STALE': '布面状态已变化，请重新拾取并预览。',
    }.get(status, '')


def _prepare(scene, request, actor):
    if actor not in ('ui', 'agent'):
        raise ValueError('未知操作入口。')
    fields = {'id', 'name', 'piece', 'points_mm', 'rays', 'viewpoint_m', 'segment_kinds', 'binds',
              'point_ids', 'edge_ids', 'closed', 'visible_ids', 'view', 'reference',
              'expected_state', 'expected_revision', 'record'}
    if not isinstance(request, dict) or set(request) - fields:
        raise ValueError('布面款式线请求包含未知字段。')
    inputs = set(request).intersection(('points_mm', 'rays', 'record'))
    if len(inputs) != 1:
        raise ValueError('请提供材料点、射线或已有片内线记录中的一种。')
    raw, doc = api._entry(scene)
    if 'expected_revision' in request:
        api._check_version(raw, request)
    mode = _mode(scene, request.get('view', 'AUTO'))
    if mode in {'RUNNING', 'STALE'}:
        raise ValueError(_message(mode))
    if 'rays' in inputs and request.get('visible_ids') is None:
        raise ValueError('射线拾取须明确指定本次可见裁片清单。')
    visible = _visible(doc, request.get('visible_ids'), None)
    ref = _evaluated_reference(scene, None, _reference_name(scene, request.get('reference')))
    scene_stamp = _state(scene, raw, mode, visible, ref)
    expected = request.get('expected_state')
    if expected is not None and (not isinstance(expected, str) or expected.partition(':')[0] != scene_stamp):
        raise ValueError('布面或遮挡状态已变化，请重新拾取并预览。')
    piece = request.get('piece')
    if piece is not None:
        piece = seams._id(piece, '裁片')
    if 'record' in inputs:
        supplied = request['record']
        if not isinstance(supplied, dict):
            raise ValueError('片内线记录须为对象。')
        piece = seams._id(supplied.get('piece'), '裁片')
    else:
        points = request.get('points_mm')
        if 'rays' in inputs:
            rays = request['rays']
            if not isinstance(rays, (tuple, list)) or not rays:
                raise ValueError('请提供一个非空的射线列表。')
            surfaces = _surfaces(scene, doc, visible, mode)
            points = []
            for index, ray in enumerate(rays, 1):
                origin, direction = _read_ray(ray, request.get('viewpoint_m'))
                hit = (Pick('HIDDEN', blocker=piece) if piece is not None and piece not in visible
                       else _first(surfaces, ref, origin, direction, piece))
                if hit.status != 'HIT':
                    raise ValueError(f'第 {index} 点：{_message(hit.status, hit.blocker)}')
                piece = hit.piece_id
                points.append(hit.paper)
        supplied = construct_line(piece, request.get('id'), request.get('name'), points,
                                  request.get('segment_kinds'), binds=request.get('binds'),
                                  point_ids=request.get('point_ids'), edge_ids=request.get('edge_ids'),
                                  closed=request.get('closed', False))
    if piece not in doc['pieces']:
        raise ValueError('款式线所在裁片已失效。')
    prior = raw['internal_lines'].get(supplied.get('id'), {})
    if prior and prior['piece'] != piece:
        raise ValueError('已有款式线的稳定 ID 属于另一片裁片。')
    record = internal_lines._record(doc, supplied, prior)
    signature = scene_stamp + ':' + api._signature(record)
    if expected is not None and expected != signature:
        raise ValueError('款式线输入已变化，请重新预览。')
    evaluated = internal_lines.evaluate(doc, {record['id']: record})[record['id']]
    return doc, record, evaluated, signature


def preview_line(scene, request, actor='agent'):
    """Preview without changing the paper, simulation or undo history."""
    doc, record, evaluated, signature = _prepare(scene, request, actor)
    return dict(revision=doc['revision'], expected_state=signature, record=record, line=evaluated,
                valid=evaluated['valid'], message=evaluated['message'], issue_xy=evaluated['issue_xy'])


def commit_line(scene, request, actor='agent'):
    """Revalidate the captured cloth state and upsert one ordinary internal line."""
    if not isinstance(request, dict) or not request.get('expected_state'):
        raise ValueError('请先预览，并提交预览返回的 expected_state。')
    if actor == 'agent' and api.is_edit_locked(scene):
        raise ValueError('整件服装正在人工编辑，请结束编辑并交给 agent。')
    doc, record, evaluated, _ = _prepare(scene, request, actor)
    if not evaluated['valid']:
        raise internal_lines.LineError(evaluated['message'], evaluated['issue_xy'])
    result = api.commit(scene, {'line_actions': [{'op': 'put', 'record': record}],
                                'expected_revision': doc['revision']}, actor=actor)
    return dict(result, line_id=record['id'], line=api.view(scene)['internal_lines'][record['id']])
