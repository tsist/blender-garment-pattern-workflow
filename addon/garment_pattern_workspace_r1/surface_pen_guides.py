"""Screen picks and material-space guides for the surface pen."""

from collections import OrderedDict
from dataclasses import dataclass, replace
from math import dist, hypot

from . import geometry, internal_line_binding, internal_lines, internal_ui, live_cloth, seams, snapping, workspace
from . import surface_pen_core as core

RADIUS = 10.


@dataclass(frozen=True)
class Target:
    xy: tuple
    kind: str = 'FREE'
    bind: dict | None = None
    edge: str = ''
    label: str = ''
    origin: tuple | None = None
    source: tuple | None = None
    axis: str = ''


def visible_ids(context, document):
    return [pid for pid in document['pieces'] if workspace.is_visible(context, pid, '3D')]


def project(context, document, pid, xy, *, visible=False, ids=None):
    role = workspace.role(context)
    if role == '2D':
        return internal_ui._paper_pixel(context, document['pieces'][pid], xy)
    world = (core.visible_point(context, document, pid, xy, visible_ids=ids)
             if visible else core.paper_to_world(context.scene, document, pid, xy, context=context))
    return internal_ui._world_pixel(context, world)[0]


def visible_boundary(context, document, pid, xy, edge, *, ids=None, towards=None):
    at = project(context, document, pid, xy, visible=True, ids=ids)
    if at is not None or not edge:
        return at
    # A displayed boundary can sit exactly on a triangle's alternating edge.
    # Confirm visibility just inside the same sheet, then keep the exact target.
    piece = document['pieces'][pid]
    index = next((i for i, record in enumerate(piece['edges']) if record['id'] == edge), None)
    if index is None:
        return None
    curve = geometry._curve(piece, index)
    t = _nearest(curve, xy)
    tangent_point = curve.point(min(.999, max(.001, t)))
    normal = internal_line_binding._normal(curve, t, internal_lines._winding(piece))
    probes = [snapping.add(tangent_point, snapping.scale(normal, inward)) for inward in (.08, .22)]
    if towards is not None and (gap := dist(towards, xy)) > 1e-6:
        probes.insert(0, snapping.add(xy, snapping.scale(snapping.subtract(towards, xy), min(.5, .12 / gap))))
    if any(project(context, document, pid, probe, visible=True, ids=ids) is not None for probe in probes):
        return project(context, document, pid, xy)
    return None


def binding(document, pid, index, parameter):
    edge = document['pieces'][pid]['edges'][index]['id']
    length = geometry._curve(document['pieces'][pid], index).length(end=parameter)
    side = dict(piece=pid, edge=edge, reverse=False)
    return dict(side=side, distance_mm=length, inset_mm=0.)


def describe_binding(bind):
    side = bind['side']
    direction = '末端' if side.get('reverse') else '起端'
    return f"距净边{direction} {bind['distance_mm']:.1f} mm"


def _nearest(curve, xy, low=0., high=1.):
    return min((low, high, *internal_line_binding._stationary(curve, xy, low, high)),
               key=lambda parameter: dist(curve.point(parameter), xy))


def _bound_spans(document, bind):
    spans, _ = seams._resolve(document, bind['side'])
    offset = 0.
    for edge, curve, start, end in spans:
        lo = geometry._parameter_at_distance(curve, min(start, end))
        hi = geometry._parameter_at_distance(curve, max(start, end))
        yield edge, curve, lo, hi, start, offset
        offset += abs(end - start)


def _bound_target(document, bind, span, parameter, direction=None):
    edge, curve, _, _, start, offset = span
    distance = offset + abs(curve.length(end=parameter) - start)
    proposed = dict(bind, distance_mm=distance)
    point = (internal_lines.bound_point(document, proposed) if bind['inset_mm']
             else curve.point(parameter))
    if direction is None:
        return Target(point, 'EDGE', proposed, edge, describe_binding(proposed))
    return Target(point, 'EDGE_ALIGN', proposed, edge, f'{direction.label} · {describe_binding(proposed)}',
                  origin=direction.origin, axis=direction.axis)


def on_bound_edge(document, bind, xy):
    """Slide on the original directed interval, including subdivided source edges."""
    choices = []
    for span in _bound_spans(document, bind):
        _, curve, lo, hi, _, _ = span
        parameter = _nearest(curve, xy, lo, hi)
        target = _bound_target(document, bind, span, parameter)
        choices.append((dist(xy, curve.point(parameter)), abs(target.bind['distance_mm'] - bind['distance_mm']), target))
    return min(choices, key=lambda choice: choice[:2])[2] if choices else None


_AXES = {'H': '水平', 'V': '垂直', '+45': '+45°', '-45': '−45°'}
_SOURCES = OrderedDict()
_EDGE_GUIDES_PER_AXIS = 3


def clear():
    _SOURCES.clear()


class _PieceSources:
    def __init__(self, document, pid):
        piece = document['pieces'][pid]
        self.edges = tuple((edge['id'], geometry._curve(piece, i)) for i, edge in enumerate(piece['edges']))
        self.anchors = {}
        self.index = snapping.Index()
        self.screen = {}
        for i, (edge, curve) in enumerate(self.edges):
            self.add(('outline', piece['points'][i]['id']),
                     Target(curve.a, 'POINT', edge=edge, label=f'净边端点 {i + 1}', source=(i, 0.)))
        edge_indices = {edge: i for i, (edge, _) in enumerate(self.edges)}
        for key, mark in document.get('notches', {}).items():
            if mark['piece'] == pid and mark['valid'] and mark['edge'] in edge_indices:
                self.add(('notch', key),
                         Target(tuple(mark['xy']), 'NOTCH', edge=mark['edge'], label=mark['name'],
                                source=(edge_indices[mark['edge']], mark['t'])))
        for identifier, line in document.get('internal_lines', {}).items():
            if line['piece'] != pid or not line['valid']:
                continue
            for i, point in enumerate(line['points']):
                bind = point.get('bind')
                attached = bind if bind and not bind['inset_mm'] else None
                self.add(('line', identifier, point['id']),
                         Target((point['x'], point['y']), 'LINE_POINT', bind=attached,
                                edge=attached['side']['edge'] if attached else '', label=f'{line["name"]} · 点 {i + 1}'))

    def add(self, key, target):
        self.anchors[key] = target
        self.index.insert(snapping.Target(target.xy, 'POINT', key))


def _sources(context, document, pid):
    uid = context.scene.session_uid
    current = _SOURCES.get(uid)
    if current is None or current[0] is not document:
        current = _SOURCES[uid] = (document, {})
    _SOURCES.move_to_end(uid)
    if len(_SOURCES) > 2:
        _SOURCES.popitem(last=False)
    if pid not in current[1]:
        current[1][pid] = _PieceSources(document, pid)
    return current[1][pid]


def _excluded(key, line, point):
    return bool(line and point and key == ('line', line, point))


def point_targets(context, document, pid, *, exclude_line=None, exclude_point=None):
    """Return the stored same-piece references that may be shown as point affordances."""
    if pid not in document['pieces']:
        return ()
    return tuple(target for key, target in _sources(context, document, pid).anchors.items()
                 if not (_excluded(key, exclude_line, exclude_point)
                         or (exclude_line and exclude_point is None and key[:2] == ('line', exclude_line))))


class _Query:
    def __init__(self, context, document, pid, xy, pixel):
        self.context, self.document, self.pid = context, document, pid
        self.xy, self.pixel = tuple(xy), pixel
        self.on_paper = workspace.role(context) == '2D'
        self.ids = None if self.on_paper else visible_ids(context, document)
        self.sources = _sources(context, document, pid)
        self.projected = {}
        self.tested = {}
        self.viewport_cache = None

    def at(self, point):
        if point not in self.projected:
            self.projected[point] = project(self.context, self.document, self.pid, point)
        return self.projected[point]

    def gap(self, point):
        at = self.at(point)
        return dist(at, self.pixel) if at is not None else float('inf')

    def _viewport_cache(self):
        if self.viewport_cache is not None:
            return self.viewport_cache
        context = self.context
        view = context.region_data
        scene = context.scene
        run = live_cloth._session(scene) if not self.on_paper else None
        viewport = context.region.as_pointer(), context.region.width, context.region.height
        cloth = (run.owner, run.frame) if run else None
        pane = getattr(scene.gpw_ui, 'pane_2d' if self.on_paper else 'pane_3d')
        stamp = (tuple(v for row in view.perspective_matrix for v in row), cloth,
                 tuple(self.ids or ()), pane.locked, scene.gpw_ui.active_id)
        cached = self.sources.screen.get(viewport)
        if cached is None or cached[0] != stamp:
            cached = self.sources.screen[viewport] = (stamp, {}, {})
            if len(self.sources.screen) > 4:
                self.sources.screen.pop(next(iter(self.sources.screen)))
        self.viewport_cache = cached[1], cached[2]
        return self.viewport_cache

    def visible(self, target, *, fixed=False):
        if self.on_paper:
            return True
        key = target.xy, target.edge
        if key in self.tested:
            return self.tested[key]
        settings = self.context.scene.gpw_place
        stable = fixed and (not settings.show_reference or settings.reference is None)
        cached = self._viewport_cache()[1] if stable else self.tested
        if key not in cached:
            cached[key] = visible_boundary(
                self.context, self.document, self.pid, target.xy, target.edge, ids=self.ids,
                towards=None if fixed else self.xy) is not None
        self.tested[key] = cached[key]
        return self.tested[key]

    def point_near(self):
        screen, _ = self._viewport_cache()
        if 'nodes' not in screen:
            index = snapping.Index(cell=16.)
            for key, target in self.sources.anchors.items():
                at = self.at(target.xy)
                if at is not None:
                    index.insert(snapping.Target(tuple(at), 'POINT', key))
            screen['nodes'] = index
        return (point for point in screen['nodes'].near(self.pixel, RADIUS) if dist(point.point, self.pixel) <= RADIUS)

    def paper_radius(self, pixel_radius):
        center = self.at(self.xy)
        if center is None:
            return float('inf')
        basis = []
        for axis in ((1., 0.), (0., 1.)):
            for sign in (1., -1.):
                sample = self.at(snapping.add(self.xy, snapping.scale(axis, sign)))
                if sample is not None:
                    basis.append(snapping.scale(snapping.subtract(sample, center), sign))
                    break
        if len(basis) != 2:
            return float('inf')
        # The determinant divided by the Frobenius norm is a conservative
        # estimate of the minimum local screen scale. At a fold use all rows.
        size = hypot(*basis[0], *basis[1])
        scale = abs(snapping.cross(*basis)) / size if size > 1e-8 else 0.
        return pixel_radius * 2. / scale if scale > 1e-5 else float('inf')


def _near_edges(query):
    for index, (edge, curve) in enumerate(query.sources.edges):
        t = _nearest(curve, query.xy)
        target = Target(curve.point(t), 'EDGE', edge=edge, label='净边吸附', source=(index, t))
        if query.gap(target.xy) <= RADIUS:
            yield target


def _directions(query, origins, fixed, exclude_line, exclude_point, limit):
    direct = [(('live', i), Target(tuple(point), label=label)) for i, (point, label) in enumerate(origins)]
    if fixed is not None:
        direct = [(('fixed',), Target(tuple(fixed[0]), label=fixed[1]))]
    radius = query.paper_radius(limit)
    for axis, label in _AXES.items():
        ordered = list(direct)
        if fixed is None:
            refs = query.sources.index._by_axis(axis, query.xy, radius)
            ordered.extend((mark.key, query.sources.anchors[mark.key]) for mark in refs
                           if not _excluded(mark.key, exclude_line, exclude_point))
        possible = []
        for key, anchor in ordered:
            guide = snapping._projection(query.xy, snapping.Target(anchor.xy, 'POINT', key), axis)
            material_gap = dist(query.xy, guide)
            if material_gap > radius or dist(anchor.xy, guide) <= 1e-5:
                continue
            target = Target(guide, 'GUIDE', label=f'{label} · {anchor.label}', origin=anchor.xy, axis=axis)
            possible.append((material_gap, dist(query.xy, anchor.xy), target, anchor, key[0] != 'live'))
        used = set()
        for _, _, target, anchor, fixed_anchor in sorted(possible, key=lambda row: row[:2]):
            projected = tuple(round(value, 7) for value in target.xy)
            if projected in used or not query.visible(anchor, fixed=fixed_anchor):
                continue
            used.add(projected)
            yield target, anchor
            if len(used) >= _EDGE_GUIDES_PER_AXIS:
                break


def _point_candidates(query, exclude_line, exclude_point):
    for mark in query.point_near():
        if not _excluded(mark.key, exclude_line, exclude_point):
            yield query.sources.anchors[mark.key]


def _intersections(curve, direction, lo=0., hi=1.):
    vector = snapping._AXES[direction.axis]
    roots = internal_lines._projection_roots(curve, direction.origin, vector)
    if roots is None:
        # A coincident direction does not determine a unique point on the edge.
        return ()
    return tuple(min(hi, max(lo, t)) for t in roots if lo - 1e-7 <= t <= hi + 1e-7)


def _edge_candidates(query, edges, spans, bound, directions):
    for direction, anchor in directions:
        if bound is not None:
            for span in spans:
                _, curve, lo, hi, _, _ = span
                for parameter in _intersections(curve, direction, lo, hi):
                    target = _bound_target(query.document, bound, span, parameter, direction)
                    if query.gap(target.xy) <= RADIUS:
                        yield target, anchor
        else:
            for edge in edges:
                index, _ = edge.source
                _, curve = query.sources.edges[index]
                for parameter in _intersections(curve, direction):
                    point = curve.point(parameter)
                    if query.gap(point) <= RADIUS:
                        yield replace(direction, xy=point, kind='EDGE_ALIGN', edge=edge.edge,
                                      source=(index, parameter)), anchor


def _binding_target(query, target):
    if target.source is None:
        return target
    bind = binding(query.document, query.pid, *target.source)
    label = target.label
    if target.kind == 'EDGE':
        label = describe_binding(bind)
    if target.kind == 'EDGE_ALIGN':
        label = f'{label} · {describe_binding(bind)}'
    return replace(target, bind=bind, label=label)


def _selected(query, candidates, limit):
    ranks = {'CLOSE': 0, 'POINT': 1, 'NOTCH': 1, 'LINE_POINT': 1, 'EDGE_ALIGN': 2, 'EDGE': 3, 'GUIDE': 4}
    scored = []
    for candidate, anchor in candidates:
        gap = query.gap(candidate.xy)
        if gap <= (limit if candidate.kind == 'GUIDE' else RADIUS):
            anchor_gap = dist(query.xy, anchor.xy) if anchor is not None else 0.
            scored.append((ranks[candidate.kind], gap, anchor_gap, candidate, anchor))
    selected, seen, counts, blocked = [], set(), {}, False
    for _, _, _, candidate, anchor in sorted(scored, key=lambda entry: entry[:3]):
        coord = tuple(round(x, 7) for x in candidate.xy)
        option = candidate.kind, candidate.edge, candidate.axis, coord
        if candidate.kind in {'POINT', 'NOTCH', 'LINE_POINT'}:
            group, maximum = ('point',), 6
        elif candidate.axis:
            group, maximum = (candidate.kind, candidate.axis, candidate.edge), 1
        else:
            group, maximum = option, 1
        if option in seen or counts.get(group, 0) >= maximum:
            continue
        if not query.visible(candidate):
            blocked |= not selected
            continue
        seen.add(option)
        counts[group] = counts.get(group, 0) + 1
        selected.append(_binding_target(query, candidate))
    return selected, blocked


def options(context, document, pid, xy, pixel, *, origins=(), fixed=None, no_snap=False, force=False,
            close=None, only_edges=False, bound=None, exclude_line=None, exclude_point=None):
    query = _Query(context, document, pid, xy, pixel)
    free = Target(tuple(xy))
    if bound is not None:
        sliding = on_bound_edge(document, bound, xy)
        if sliding is None:
            return (), '无法在原净边上定位。'
        if not query.visible(sliding):
            return (), '原净边在背面或被遮挡。'
        if no_snap or bound['inset_mm']:
            return (sliding,), '吸附暂停' if no_snap else ''
    elif no_snap and not only_edges:
        return (free,), '吸附暂停'

    limit = 60. if force else 6.
    edges = tuple(_near_edges(query)) if bound is None and (not force or only_edges) else ()
    if only_edges:
        matches, _ = _selected(query, ((edge, None) for edge in edges), limit)
        return tuple(matches), '' if matches else '请指向同片可见净边。'

    directions = tuple(_directions(query, origins, fixed, exclude_line, exclude_point, limit))
    if bound is not None:
        spans = tuple(_bound_spans(document, bound))
        matches, blocked = _selected(query, _edge_candidates(query, (), spans, bound, directions), limit)
        if blocked:
            return (sliding, *matches), '对齐位置在背褶或被遮挡，保留原净边上可见的位置。'
        return (*matches, sliding), ''

    candidates = []
    if not force:
        candidates.extend((node, None) for node in _point_candidates(query, exclude_line, exclude_point))
        candidates.extend((edge, None) for edge in edges)
        candidates.extend(_edge_candidates(query, edges, (), None, directions))
    if close is not None:
        candidates.append((Target(tuple(close), 'CLOSE', label='闭合到首点'), None))
    candidates.extend(directions)
    result, blocked = _selected(query, candidates, limit)
    if blocked:
        return (free, *result), '吸附目标在背褶或被遮挡，保留可见自由点。'
    return tuple(result or (free,)), ''


def reference(context, document, pid, xy, pixel, points):
    query = _Query(context, document, pid, xy, pixel)
    candidates = [Target(tuple(point), label=f'片内第 {i + 1} 点') for i, point in enumerate(points)]
    candidates.extend(_point_candidates(query, None, None))
    scored = sorted((query.gap(target.xy), index, target) for index, target in enumerate(candidates))
    for gap, _, target in scored:
        if gap > RADIUS:
            break
        if query.visible(target):
            return target.xy, target.label
    return None
