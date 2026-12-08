"""Editable interior lines in the paper chart, independent of the cloth mesh."""

from copy import deepcopy
import math

from . import geometry, pins, seams


_CONTACT_MM = 1e-7
_POINT_EPS_MM = 1e-7
_DISPLAY_TOLERANCE_MM = 0.05
_RESULT_FIELDS = {'valid', 'message', 'issue_xy', 'paths', 'length_mm'}


class LineError(ValueError):
    def __init__(self, message, issue_xy=None):
        super().__init__(message)
        self.issue_xy = list(issue_xy) if issue_xy is not None else None


def _finite_pair(value, label):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise LineError(f'{label}须为一对毫米坐标。')
    return [seams._number(entry, label) for entry in value]


def _normalize_bind(document, bind, prior=None):
    if not isinstance(bind, dict) or set(bind) != {'side', 'distance_mm', 'inset_mm'}:
        raise LineError('净边锚须指定净边、沿边距离和向内偏距。')
    distance = seams._number(bind['distance_mm'], '沿边距离')
    inset = seams._number(bind['inset_mm'], '向内偏距')
    if min(distance, inset) < 0.:
        raise LineError('沿边距离和向内偏距须为非负毫米数值。')
    side = seams._bind(document, bind['side'], prior.get('side') if prior else None)
    return dict(side=side, distance_mm=distance, inset_mm=inset)


def _winding(piece):
    # Signed area of the actual closed boundary. Translating the origin helps
    # when the paper chart is far from (0, 0).
    origin = geometry._xy(piece['points'][0])
    terms = []
    for index in range(len(piece['edges'])):
        curve = geometry._curve(piece, index)
        a, b = geometry._sub(curve.a, origin), geometry._sub(curve.b, origin)
        if curve.kind == 'LINE':
            terms.append(geometry._cross(a, b))
        elif curve.kind == 'ARC':
            center = geometry._sub(curve.center, origin)
            terms.append(geometry._cross(center, geometry._sub(b, a))
                         + curve.radius ** 2 * curve.sweep)
        else:
            # The cubic position crossed with its derivative is a polynomial
            # of degree at most five. Three-point Gauss integration is exact.
            node = math.sqrt(3 / 5) / 2
            terms.append(math.fsum(
                weight * geometry._cross(geometry._sub(curve.point(t), origin), curve.velocity(t))
                for t, weight in ((0.5 - node, 5 / 18), (0.5, 4 / 9), (0.5 + node, 5 / 18))
            ))
    area = math.fsum(terms)
    if not area:
        raise LineError('无法确定净样的向内方向。')
    return math.copysign(1., area)


def _bound_point(document, bind, winding):
    spans, length = seams._resolve(document, bind['side'])
    remaining = bind['distance_mm']
    if remaining > length + _POINT_EPS_MM:
        raise LineError(f'沿边距离 {remaining:.6g} mm 超出当前净边的 {length:.6g} mm。')
    remaining = min(remaining, length)
    for index, (_, curve, start, end) in enumerate(spans):
        span = abs(end - start)
        if remaining <= span or index + 1 == len(spans):
            distance = start + math.copysign(min(remaining, span), end - start)
            t = geometry._parameter_at_distance(curve, distance)
            point = curve.point(t)
            if not bind['inset_mm']:
                return point
            tangent = curve.velocity(t)
            if math.hypot(*tangent) <= _POINT_EPS_MM:
                # A collapsed end handle still has a one-sided tangent.
                probe = t + 1e-5 if t < 0.5 else t - 1e-5
                tangent = geometry._scale(geometry._sub(curve.point(probe), point),
                                          math.copysign(1., probe - t))
            speed = math.hypot(*tangent)
            if not speed:
                raise LineError('无法确定所选净边的切向。', point)
            offset = geometry._scale(geometry._left(tangent), winding * bind['inset_mm'] / speed)
            return geometry._add(point, offset)
        remaining -= span


def bound_point(document, bind):
    """Resolve a directed arc-length anchor; positive inset always faces inward."""
    try:
        bind = _normalize_bind(document, bind)
        piece = document['pieces'][bind['side']['piece']]
        return _bound_point(document, bind, _winding(piece) if bind['inset_mm'] else 1.)
    except ValueError as exc:
        if isinstance(exc, LineError):
            raise
        raise LineError(str(exc)) from exc


def _record(document, supplied, prior):
    fields = {'id', 'piece', 'name', 'closed', 'points', 'edges'}
    if not isinstance(supplied, dict) or set(supplied) - fields - _RESULT_FIELDS:
        raise LineError('片内线记录包含未知字段。')
    identity = seams._id(supplied.get('id'), '片内线')
    piece_id = seams._id(supplied.get('piece'), '裁片')
    name = supplied.get('name')
    if not isinstance(name, str) or not name.strip():
        raise LineError('片内线名称须为非空文字。')
    closed = seams._boolean(supplied.get('closed'), '片内线闭合状态')
    points, edges = supplied.get('points'), supplied.get('edges')
    if (not isinstance(points, (tuple, list)) or not isinstance(edges, (tuple, list))
            or len(points) < (3 if closed else 2) or len(edges) != len(points) - (not closed)):
        raise LineError('开线至少两点，闭合线至少三点。点与边的数量须对应。')

    prior_points = {point['id']: point for point in prior.get('points', ())}
    clean_points, used = [], set()
    for point in points:
        if not isinstance(point, dict) or set(point) - {'id', 'x', 'y', 'bind'}:
            raise LineError('片内线点须指定稳定 ID、二维坐标和可选的净边锚。')
        point_id = seams._id(point.get('id'), '片内线点')
        xy = _finite_pair((point.get('x'), point.get('y')), '片内线点')
        if point_id in used:
            raise LineError('片内线点 ID 重复。', xy)
        used.add(point_id)
        row = dict(id=point_id, x=xy[0], y=xy[1])
        if point.get('bind') is not None:
            try:
                bind = _normalize_bind(document, point['bind'], prior_points.get(point_id, {}).get('bind'))
                if bind['side']['piece'] != piece_id:
                    raise LineError('净边锚必须属于这条片内线所在裁片。')
                row['bind'] = bind
            except ValueError as exc:
                raise LineError(str(exc), xy) from exc
        clean_points.append(row)

    clean_edges, used = [], set()
    for index, edge in enumerate(edges):
        if not isinstance(edge, dict) or set(edge) - {'id', 'kind', 'c1', 'c2'}:
            raise LineError('片内线边须指定稳定 ID、边类型和可选的控制柄。')
        edge_id = seams._id(edge.get('id'), '片内线边')
        xy = geometry._xy(clean_points[index])
        if edge_id in used:
            raise LineError('片内线边 ID 重复。', xy)
        used.add(edge_id)
        kind = edge.get('kind')
        row = dict(id=edge_id, kind=kind)
        if kind == 'CUBIC':
            try:
                row.update(c1=_finite_pair(edge.get('c1'), '第一控制柄'),
                           c2=_finite_pair(edge.get('c2'), '第二控制柄'))
            except ValueError as exc:
                raise LineError(str(exc), xy) from exc
        elif kind != 'LINE':
            raise LineError('片内线边须为直线或三次贝塞尔曲线。', xy)
        clean_edges.append(row)
    return dict(id=identity, piece=piece_id, name=name.strip(), closed=closed,
                points=clean_points, edges=clean_edges)


def _projection_roots(curve, origin, axis):
    """Find the parameters on the infinite line through origin along axis."""
    normal = geometry._left(axis)

    def signed(point):
        return geometry._dot(geometry._sub(point, origin), normal)

    if curve.kind == 'CUBIC':
        a, b, c, d = (signed(point) for point in curve.control)
        if max(abs(a), abs(b), abs(c), abs(d)) <= _CONTACT_MM:
            return None
        v0, v1, v2 = b - a, c - b, d - c
        internal = geometry._quadratic_roots(v0 - 2 * v1 + v2, 2 * (v1 - v0), v0)
    elif curve.kind == 'ARC':
        direction = math.atan2(normal[1], normal[0])
        internal = geometry._angle_parameters(curve.angle, curve.sweep, direction, math.pi)
    else:
        a, b = signed(curve.a), signed(curve.b)
        if max(abs(a), abs(b)) <= _CONTACT_MM:
            return None
        if (a < 0. < b) or (b < 0. < a):
            return [a / (a - b)]
        return [t for t, value in ((0., a), (1., b)) if abs(value) <= _CONTACT_MM]
    cuts = [0., *sorted(t for t in internal if 0. < t < 1.), 1.]
    values = [signed(curve.point(t)) for t in cuts]
    roots = [t for t, value in zip(cuts, values) if abs(value) <= _CONTACT_MM]
    for lo, hi, a, b in zip(cuts, cuts[1:], values, values[1:]):
        if (a < 0. < b) or (b < 0. < a):
            for _ in range(48):
                mid = (lo + hi) / 2.
                if (signed(curve.point(mid)) < 0.) == (a < 0.):
                    lo = mid
                else:
                    hi = mid
            roots.append((lo + hi) / 2.)
    return roots


def _unit(a, b):
    direction = geometry._sub(b, a)
    length = math.hypot(*direction)
    return geometry._scale(direction, 1. / length), length


def _line_contacts(curve, boundary):
    if curve.kind == 'LINE':
        axis, length = _unit(curve.a, curve.b)
        roots = _projection_roots(boundary, curve.a, axis)
        if roots is None:
            roots = [0., *boundary.extrema(), 1.]
        # The chart contains only finite outer edges. Project their candidate
        # intersection points to the finite interior line.
        for t in roots:
            distance = geometry._dot(geometry._sub(boundary.point(t), curve.a), axis)
            if 0. <= distance <= length:
                yield distance / length
    else:
        axis, length = _unit(boundary.a, boundary.b)
        roots = _projection_roots(curve, boundary.a, axis)
        if roots is None:
            cross_axis = geometry._left(axis)
            for endpoint in (boundary.a, boundary.b):
                roots = _projection_roots(curve, endpoint, cross_axis)
                yield from roots or ()
        else:
            for t in roots:
                distance = geometry._dot(geometry._sub(curve.point(t), boundary.a), axis)
                if -_CONTACT_MM <= distance <= length + _CONTACT_MM:
                    yield t


def _curve_parts(curve):
    return [(lo, hi, box) for _, lo, hi, box in geometry._curve_parts([curve])]


def _box_between(curve, lo, hi):
    return geometry._bounds((curve.point(lo), curve.point(hi)))


def _coordinate_parameter(curve, start, end, axis, value):
    lo, hi = start, end
    head, tail = curve.point(lo)[axis], curve.point(hi)[axis]
    if value == head or value == tail:
        return start if value == head else end
    for _ in range(48):
        mid = (lo + hi) / 2.
        if (curve.point(mid)[axis] < value) == (head < tail):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.


def _overlapping_cubics(curve, boundary, a, b, c, d, box_a, box_b):
    # Identical subcurves can share an interval, so box subdivision alone
    # would try to isolate infinitely many contact points.
    axis = int(box_a[3] - box_a[1] > box_a[2] - box_a[0])
    lo = max(box_a[axis], box_b[axis])
    hi = min(box_a[axis + 2], box_b[axis + 2])
    if hi - lo <= _CONTACT_MM:
        return None
    ranges = []
    controls = []
    for item, start, end in ((curve, a, b), (boundary, c, d)):
        t0 = _coordinate_parameter(item, start, end, axis, lo)
        t1 = _coordinate_parameter(item, start, end, axis, hi)
        first, last = sorted((t0, t1))
        trimmed = item.trim({}, first, last)
        chart = (item.point(first), trimmed['c1'], trimmed['c2'], item.point(last))
        controls.append(chart if t0 < t1 else chart[::-1])
        ranges.append((first, last))
    if all(math.dist(p, q) <= 1e-9 for p, q in zip(*controls)):
        return ranges[0]
    return None


def _chord_strip(curve, lo, hi):
    a, b = curve.point(lo), curve.point(hi)
    delta = geometry._sub(b, a)
    length = math.hypot(*delta)
    axis = geometry._scale(delta, 1. / length) if length else (0., 0.)
    if curve.kind == 'ARC':
        # The monotone circular span is at most a quadrant.
        extent = 2 * curve.radius * math.sin(curve.sweep * (hi - lo) / 4) ** 2
        return a, b, axis, extent, None
    # An exact cubic restriction has its two inner control points a
    # third of the interval's endpoint velocities along the tangents.
    tangents = (geometry._scale(curve.velocity(lo), (hi - lo) / 3),
                geometry._scale(curve.velocity(hi), (lo - hi) / 3))
    extent = max(abs(geometry._cross(axis, tangent)) for tangent in tangents)
    return a, b, axis, extent, tangents


def _chords_separate(curve, boundary, p, q, r, s):
    first = _chord_strip(curve, p, q)
    second = _chord_strip(boundary, r, s)
    for (origin, _, axis, extent, _), (a, b, _, other_extent, tangents) in ((first, second), (second, first)):
        if axis == (0., 0.):
            continue
        distances = [geometry._cross(axis, geometry._sub(point, origin)) for point in (a, b)]
        if tangents is not None:
            distances.extend([distance + geometry._cross(axis, tangent)
                              for distance, tangent in zip(distances, tangents)])
            other_extent = 0.
        # An arc's sagitta bounds distance to its chord segment in any axis.
        threshold = extent + other_extent + 1e-10
        if min(distances) > threshold or max(distances) < -threshold:
            return True
    return False


def _curved_contacts(curve, boundary, curve_parts, boundary_parts, budget):
    # Each span is monotone in both coordinates. Its endpoint box bounds the
    # actual curve, even where a sampled display chord misses a narrow gap.
    for a, b, box_a in curve_parts:
        for c, d, box_b in boundary_parts:
            if not geometry._boxes_meet(box_a, box_b, 1e-11):
                continue
            if boundary.kind == 'CUBIC':
                overlap = _overlapping_cubics(curve, boundary, a, b, c, d, box_a, box_b)
                if overlap is not None:
                    yield from overlap
                    continue
            stack = [(a, b, box_a, c, d, box_b)]
            while stack:
                budget[0] -= 1
                if budget[0] < 0:
                    raise LineError('曲线与净边接触过密，无法确认片内线完整位于净样内。', curve.point(a))
                p, q, first, r, s, second = stack.pop()
                if not geometry._boxes_meet(first, second, 1e-11):
                    continue
                size_a, size_b = geometry._bounds_size(first), geometry._bounds_size(second)
                if max(size_a, size_b) <= _CONTACT_MM:
                    yield p
                    yield q
                    continue
                if _chords_separate(curve, boundary, p, q, r, s):
                    continue
                if size_a >= size_b:
                    mid = (p + q) / 2.
                    stack.append((mid, q, _box_between(curve, mid, q), r, s, second))
                    stack.append((p, mid, _box_between(curve, p, mid), r, s, second))
                else:
                    mid = (r + s) / 2.
                    stack.append((p, q, first, mid, s, _box_between(boundary, mid, s)))
                    stack.append((p, q, first, r, mid, _box_between(boundary, r, mid)))


def _outline(piece):
    boundary = []
    for index in range(len(piece['edges'])):
        curve = geometry._curve(piece, index)
        boundary.append((curve, _curve_parts(curve), geometry._bounds(
            curve.point(t) for t in (0., *curve.extrema(), 1.))))
    return boundary


def _outside(piece, curves, outline):
    for curve in curves:
        for point in (curve.a, curve.b):
            if not pins._contains(piece, point):
                return point
        if math.dist(curve.a, curve.b) <= _POINT_EPS_MM:
            raise LineError('相邻片内线点不能重合。闭合时请直接连接首点。', curve.a)
        parts = _curve_parts(curve)
        shape = geometry._bounds(curve.point(t) for t in (0., *curve.extrema(), 1.))
        cuts = {0., 1.}
        budget = [120000]
        for boundary, boundary_parts, box in outline:
            if not geometry._boxes_meet(shape, box, _CONTACT_MM):
                continue
            if 'LINE' in (curve.kind, boundary.kind):
                cuts.update(_line_contacts(curve, boundary))
            else:
                cuts.update(_curved_contacts(curve, boundary, parts, boundary_parts, budget))
        # Inside/outside can change only at a contact. Checking the intervals
        # between contacts detects a narrow excursion without display sampling.
        contacts = sorted(cuts)
        for lo, hi in zip(contacts, contacts[1:]):
            point = curve.point((lo + hi) / 2.)
            if not pins._contains(piece, point):
                return point
    return None


def evaluate(document, records):
    """Resolve anchor position, edit handles, validation and display geometry."""
    results, outlines, windings = {}, {}, {}
    for identity, source in records.items():
        row = deepcopy(source)
        piece_id = row['piece']
        piece = document['pieces'].get(piece_id)
        problem = None if piece is not None else LineError(
            '裁片已失效，请删除或重新指定片内线。', geometry._xy(row['points'][0]))
        for point in row['points']:
            bind = point.get('bind')
            if not bind or piece is None:
                continue
            try:
                if bind['side']['piece'] != piece_id:
                    raise LineError('净边锚必须属于这条片内线所在裁片。')
                if bind['inset_mm'] and piece_id not in windings:
                    windings[piece_id] = _winding(piece)
                point['x'], point['y'] = _bound_point(document, bind, windings.get(piece_id, 1.))
            except ValueError as exc:
                if problem is None:
                    xy = getattr(exc, 'issue_xy', None) or geometry._xy(point)
                    problem = LineError(str(exc), xy)
        points = row['points']
        deltas = [geometry._sub(geometry._xy(a), geometry._xy(b))
                  for a, b in zip(points, source['points'])]
        for index, edge in enumerate(row['edges']):
            if edge['kind'] == 'CUBIC':
                edge['c1'] = list(geometry._add(edge['c1'], deltas[index]))
                edge['c2'] = list(geometry._add(edge['c2'], deltas[(index + 1) % len(points)]))
        curves = [geometry._curve(row, i) for i in range(len(row['edges']))]
        paths = [geometry.sample_edge(row, i, _DISPLAY_TOLERANCE_MM) for i in range(len(curves))]
        if problem is None:
            try:
                if piece_id not in outlines:
                    outlines[piece_id] = _outline(piece)
                outside = _outside(piece, curves, outlines[piece_id])
                if outside is not None:
                    problem = LineError('片内线经过净样以外，请调整线段或控制柄。', outside)
            except LineError as exc:
                problem = exc
        row.update(valid=problem is None, message=str(problem) if problem else '',
                   issue_xy=problem.issue_xy if problem else None, paths=paths,
                   length_mm=math.fsum(curve.length() for curve in curves))
        results[identity] = row
    return results


def prepare(document, originals, actions, *, previous=None, dirty_pieces=None):
    """Stage source edits and preserve any lines invalidated by outline changes.

    A caller with the previous evaluated table can also supply the set of
    changed outlines to reuse evaluated rows whose source and outline agree.
    """
    if not isinstance(actions, (tuple, list)):
        raise LineError('片内线操作须为列表。')
    records, changed = dict(originals), set()
    for action in actions:
        if not isinstance(action, dict):
            raise LineError('片内线操作须为记录。')
        op = action.get('op')
        try:
            if op == 'put' and set(action) == {'op', 'record'}:
                supplied = action['record']
                if not isinstance(supplied, dict):
                    raise LineError('片内线须为记录。')
                identity = seams._id(supplied.get('id'), '片内线')
                record = _record(document, supplied, records.get(identity, {}))
                records[identity] = record
                changed.add(identity)
            elif op == 'remove' and set(action) == {'op', 'id'}:
                identity = seams._id(action['id'], '片内线')
                if identity not in records:
                    raise LineError('找不到要删除的片内线。')
                del records[identity]
                changed.discard(identity)
            else:
                raise LineError(f'未知片内线操作 {op!r}。')
        except ValueError as exc:
            if isinstance(exc, LineError):
                raise
            raise LineError(str(exc)) from exc
    if previous is None or dirty_pieces is None:
        evaluated = evaluate(document, records)
    else:
        dirty_pieces = set(dirty_pieces)
        pending = {key: row for key, row in records.items()
                   if key not in previous or key in changed or row['piece'] in dirty_pieces}
        updated = evaluate(document, pending)
        evaluated = {key: updated[key] if key in updated else previous[key] for key in records}
    for identity, row in evaluated.items():
        if identity in changed and not row['valid']:
            raise LineError(f'片内线「{row["name"]}」：{row["message"]}', row['issue_xy'])
    return records, evaluated


def split(record, evaluated, edge_id, t, point_id, new_edge_id):
    """Insert an unbound point by exact subdivision in the evaluated curve chart."""
    try:
        t = seams._number(t, '片内线插点参数')
        point_id = seams._id(point_id, '新片内线点')
        new_edge_id = seams._id(new_edge_id, '新片内线边')
    except ValueError as exc:
        raise LineError(str(exc)) from exc
    if not 0. < t < 1.:
        raise LineError('插点参数须位于线段内部。')
    if any(point['id'] == point_id for point in record['points']):
        raise LineError('新片内线点 ID 已存在。')
    if any(edge['id'] == new_edge_id for edge in record['edges']):
        raise LineError('新片内线边 ID 已存在。')
    index = next((i for i, edge in enumerate(record['edges']) if edge['id'] == edge_id), None)
    if index is None or evaluated['edges'][index]['id'] != edge_id:
        raise LineError('找不到要插点的片内线边。')
    curve = geometry._curve(evaluated, index)
    x, y = curve.point(t)
    if min(math.dist((x, y), end) for end in (curve.a, curve.b)) <= _POINT_EPS_MM:
        raise LineError('插点与线段端点重合。', (x, y))
    result = deepcopy(record)
    edge = result['edges'][index]
    head, tail = curve.trim(edge, 0., t), curve.trim(edge, t, 1.)
    if curve.kind == 'CUBIC':
        # Rebase only the handles that still belong to the original anchors.
        points = record['points']
        head['c1'] = list(geometry._add(head['c1'], geometry._sub(geometry._xy(points[index]), curve.a)))
        tail['c2'] = list(geometry._add(tail['c2'], geometry._sub(
            geometry._xy(points[(index + 1) % len(points)]), curve.b)))
    tail['id'] = new_edge_id
    result['points'].insert(index + 1, dict(id=point_id, x=x, y=y))
    result['edges'][index:index + 1] = [head, tail]
    return result
