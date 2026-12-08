"""Millimetre geometry for a single closed garment pattern boundary."""

from copy import deepcopy
from functools import lru_cache
import math


_EPS = 1e-7
_CONTACT = 1e-5
_TAU = 2 * math.pi


class GeometryError(ValueError):
    def __init__(self, message, *, edge_ids=(), point_ids=()):
        super().__init__(message)
        self.edge_ids = tuple(edge_ids)
        self.point_ids = tuple(point_ids)


def _new_id(items, stem):
    used = {item['id'] for item in items}
    candidate, suffix = stem, 1
    while candidate in used:
        suffix += 1
        candidate = f'{stem}-{suffix}'
    return candidate


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def _scale(a, amount):
    return (a[0] * amount, a[1] * amount)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _left(a):
    return (-a[1], a[0])


def _mix(a, b, t):
    return _add(a, _scale(_sub(b, a), t))


def _xy(point):
    return point['x'], point['y']


def _bounds(points):
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def _bounds_size(box):
    return max(box[2] - box[0], box[3] - box[1])


def _boxes_meet(a, b, padding=0.0):
    return (a[0] <= b[2] + padding and b[0] <= a[2] + padding
            and a[1] <= b[3] + padding and b[1] <= a[3] + padding)


def _cubic_split(control, t):
    p0, p1, p2, p3 = control
    a, b, c = _mix(p0, p1, t), _mix(p1, p2, t), _mix(p2, p3, t)
    d, e = _mix(a, b, t), _mix(b, c, t)
    middle = _mix(d, e, t)
    return (p0, a, d, middle), (middle, e, c, p3)


def _arc_values(a, edge):
    center = tuple(edge['center'])
    arm = _sub(a, center)
    return center, math.hypot(*arm), math.atan2(arm[1], arm[0]), edge['sweep']


def _angle_point(center, radius, theta):
    return _add(center, (radius * math.cos(theta), radius * math.sin(theta)))


def _angle_parameters(start, sweep, angle, interval=math.pi / 2):
    """Return internal parameters for the specified grid of angles."""
    lo, hi = sorted((start, start + sweep))
    first = math.ceil((lo - angle) / interval)
    last = math.floor((hi - angle) / interval)
    return [t for k in range(first, last + 1)
            if 0 < (t := (angle + k * interval - start) / sweep) < 1]


def _quadratic_roots(a, b, c):
    factor = max(abs(a), abs(b), abs(c))
    if not factor:
        return ()
    a, b, c = a / factor, b / factor, c / factor
    if abs(a) < 1e-15:
        return (-c / b,) if abs(b) >= 1e-15 else ()
    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        return ()
    if discriminant == 0:
        return (-b / (2 * a),)
    q = -(b + math.copysign(math.sqrt(discriminant), b)) / 2
    return (q / a, c / q)


def _cubic_velocity(velocities, t):
    a, b, c = velocities
    return _mix(_mix(a, b, t), _mix(b, c, t), t)


@lru_cache(maxsize=16384)
def _cubic_length_mm(velocities, start, end):
    """Only the derivative controls and parameter limits determine arc length."""
    return _integrate(lambda t: math.hypot(*_cubic_velocity(velocities, t)), start, end)


class _Curve:
    def __init__(self, a, b, edge):
        self.a, self.b, self.kind = a, b, edge['kind']
        if self.kind == 'CUBIC':
            self.control = (a, tuple(edge['c1']), tuple(edge['c2']), b)
            self.velocities = tuple(_scale(_sub(q, p), 3) for p, q in zip(self.control, self.control[1:]))
            self.accelerations = tuple(_scale(_sub(q, p), 2)
                                       for p, q in zip(self.velocities, self.velocities[1:]))
        elif self.kind == 'ARC':
            self.center, self.radius, self.angle, self.sweep = _arc_values(a, edge)

    def point(self, t):
        if t == 0:
            return self.a
        if t == 1:
            return self.b
        if self.kind == 'LINE':
            return _mix(self.a, self.b, t)
        if self.kind == 'ARC':
            return _angle_point(self.center, self.radius, self.angle + self.sweep * t)
        return _cubic_split(self.control, t)[0][-1]

    def velocity(self, t):
        if self.kind == 'LINE':
            return _sub(self.b, self.a)
        if self.kind == 'ARC':
            theta = self.angle + self.sweep * t
            return _scale((-math.sin(theta), math.cos(theta)), self.radius * self.sweep)
        return _cubic_velocity(self.velocities, t)

    def acceleration(self, t):
        if self.kind == 'LINE':
            return (0.0, 0.0)
        if self.kind == 'ARC':
            return _scale(_sub(self.point(t), self.center), -self.sweep ** 2)
        return _mix(*self.accelerations, t)

    def extrema(self):
        if self.kind == 'LINE':
            return []
        if self.kind == 'ARC':
            return _angle_parameters(self.angle, self.sweep, 0.0)
        roots = set()
        for a, b, c in zip(*self.velocities):
            roots.update(t for t in _quadratic_roots(a - 2 * b + c, 2 * (b - a), a) if 0 < t < 1)
        return sorted(roots)

    def trim(self, edge, lo, hi):
        trimmed = dict(edge)
        if self.kind == 'ARC':
            trimmed['sweep'] = self.sweep * (hi - lo)
        if self.kind == 'CUBIC':
            control = self.control if hi == 1 else _cubic_split(self.control, hi)[0]
            if lo:
                control = _cubic_split(control, lo / hi)[1]
            trimmed['c1'], trimmed['c2'] = list(control[1]), list(control[2])
        return trimmed

    def length(self, start=0.0, end=1.0):
        if self.kind == 'LINE':
            return math.dist(self.a, self.b) * (end - start)
        if self.kind == 'ARC':
            return self.radius * abs(self.sweep) * (end - start)
        return _cubic_length_mm(self.velocities, start, end)


def _curve(piece, i):
    points = piece['points']
    return _Curve(_xy(points[i]), _xy(points[(i + 1) % len(points)]), piece['edges'][i])


def _integrate(f, lo, hi):
    if lo == hi:
        return 0.0
    mid = (lo + hi) / 2
    left, middle, right = f(lo), f(mid), f(hi)
    estimate = (hi - lo) * (left + 4 * middle + right) / 6

    def refine(a, b, fa, fm, fb, coarse, error, depth):
        m = (a + b) / 2
        left_mid, right_mid = f((a + m) / 2), f((m + b) / 2)
        left = (m - a) * (fa + 4 * left_mid + fm) / 6
        right = (b - m) * (fm + 4 * right_mid + fb) / 6
        delta = left + right - coarse
        if depth == 0 or abs(delta) <= 15 * error:
            return left + right + delta / 15
        return (refine(a, m, fa, left_mid, fm, left, error / 2, depth - 1)
                + refine(m, b, fm, right_mid, fb, right, error / 2, depth - 1))

    return refine(lo, hi, left, middle, right, estimate, 1e-7, 16)


def point_at(piece, i, t):
    """Evaluate the original geometry at a normalized curve parameter."""
    return _curve(piece, i).point(t)


def arc_from_endpoints(start, end, sweep):
    """Build a circular edge with the specified signed sweep in radians."""
    chord = _sub(end, start)
    if math.hypot(*chord) <= _EPS or not _EPS < abs(sweep) < _TAU:
        raise ValueError('圆弧需要不同端点以及介于 0 和一整圈之间的扫角')
    center = _add(_mix(start, end, 0.5), _scale(_left(chord), 0.5 / math.tan(sweep / 2)))
    return {'kind': 'ARC', 'center': list(center), 'sweep': sweep}


def edge_length(piece, i):
    return _curve(piece, i).length()


def edge_distance_at_parameter(piece, i, t):
    return _curve(piece, i).length(end=t)


def edge_parameter_at_distance(piece, i, distance):
    """Convert directed distance in millimetres to a normalized parameter."""
    return _parameter_at_distance(_curve(piece, i), distance)


def _parameter_at_distance(curve, distance):
    length = curve.length()
    if length <= _EPS:
        raise ValueError('不能在零长边上定位')
    if not -_EPS <= distance <= length + _EPS:
        raise ValueError(f'沿边距离 {distance:.6g} mm 不在 0 到 {length:.6g} mm 之间')
    distance = min(length, max(0.0, distance))
    if curve.kind != 'CUBIC' or distance in (0, length):
        return distance / length
    lo, hi = 0.0, 1.0
    t = distance / length
    for _ in range(36):
        delta = curve.length(end=t) - distance
        if abs(delta) < 1e-9:
            break
        if delta > 0:
            hi = t
        else:
            lo = t
        speed = math.hypot(*curve.velocity(t))
        candidate = t - delta / speed if speed > _EPS else t
        t = candidate if lo < candidate < hi else (lo + hi) / 2
    return t


def _distance_to_segment(p, a, b):
    direction = _sub(b, a)
    squared = _dot(direction, direction)
    if squared == 0:
        return math.dist(a, p)
    t = min(1.0, max(0.0, _dot(_sub(p, a), direction) / squared))
    return math.dist(p, _mix(a, b, t))


def sample_edge(piece, i, tolerance=0.05):
    """Flatten an edge for display with both original endpoints included."""
    curve = _curve(piece, i)
    if tolerance <= 0:
        raise ValueError('采样误差必须大于零')
    if curve.kind == 'LINE':
        return [curve.a, curve.b]
    if curve.kind == 'ARC':
        if curve.radius <= _EPS:
            return [curve.a, curve.b]
        step = min(math.pi / 2, 4 * math.asin(math.sqrt(min(1.0, tolerance / (2 * curve.radius)))))
        segments = min(4096, max(1, math.ceil(abs(curve.sweep) / step)))
        return [curve.point(k / segments) for k in range(segments + 1)]
    points = [curve.a]

    def flatten(control, remaining):
        a, b, c, d = control
        if remaining == 0 or max(_distance_to_segment(b, a, d), _distance_to_segment(c, a, d)) <= tolerance:
            points.append(d)
            return
        left, right = _cubic_split(control, 0.5)
        flatten(left, remaining - 1)
        flatten(right, remaining - 1)

    flatten(curve.control, 12)
    return points


def _curve_parts(curves):
    """Split at x and y extrema so each part fits inside its endpoint box."""
    parts = []
    rounding = 8 * math.ulp(1.0)
    for index, curve in enumerate(curves):
        # A derivative root at a boundary can round just inside the interval.
        # Keep the genuine endpoint at exact 0/1 for adjacency recognition.
        internal = sorted({t for t in curve.extrema() if rounding < t < 1 - rounding})
        cuts = [0.0, *internal, 1.0]
        for t0, t1 in zip(cuts, cuts[1:]):
            p0, p1 = curve.point(t0), curve.point(t1)
            parts.append((index, t0, t1, _bounds((p0, p1))))
    return sorted(parts, key=lambda part: part[3][0])


def _shared_endpoint(first, second, count):
    i, a, b, _ = first
    j, c, d, _ = second
    if i == j and b == c:
        return b, c
    if i == j and a == d:
        return a, d
    if (i + 1) % count == j and b == 1 and c == 0:
        return 1.0, 0.0
    if (j + 1) % count == i and a == 0 and d == 1:
        return 0.0, 1.0
    return None


def _segments_contact(a, b, c, d):
    """Return the segment contacts as (position, overlaps over a length)."""
    ab, cd = _sub(b, a), _sub(d, c)
    length_ab, length_cd = math.hypot(*ab), math.hypot(*cd)
    det = _cross(ab, cd)
    offset = _sub(c, a)
    if abs(det) <= length_ab * length_cd * 1e-12:
        if abs(_cross(offset, ab)) > _CONTACT * length_ab:
            return None
        length_squared = _dot(ab, ab)
        ends = sorted((_dot(offset, ab) / length_squared, _dot(_sub(d, a), ab) / length_squared))
        lo, hi = max(0.0, ends[0]), min(1.0, ends[1])
        if (lo - hi) * length_ab > _CONTACT:
            return None
        return _mix(a, b, (lo + hi) / 2), (hi - lo) * length_ab > _CONTACT
    ta, tb = _cross(offset, cd) / det, _cross(offset, ab) / det
    if (-_CONTACT <= ta * length_ab <= length_ab + _CONTACT
            and -_CONTACT <= tb * length_cd <= length_cd + _CONTACT):
        return _mix(a, b, ta), False
    return None


def _parts_contact(first, second, curves, budget):
    i, a, b, box_a = first
    j, c, d, box_b = second
    curve_a, curve_b = curves[i], curves[j]
    shared = _shared_endpoint(first, second, len(curves))
    shared_point = None if shared is None else curve_a.point(shared[0])
    if curve_a.kind == curve_b.kind == 'LINE':
        hit = _segments_contact(curve_a.a, curve_a.b, curve_b.a, curve_b.b)
        return hit is not None and (hit[1] or shared_point is None or math.dist(hit[0], shared_point) > _CONTACT)

    queue = [(a, b, box_a, c, d, box_b)]
    while queue:
        budget[0] -= 1
        if budget[0] < 0:
            raise ValueError('曲线交点检查超出预算，无法确认轮廓有效')
        a, b, box_a, c, d, box_b = queue.pop()
        if not _boxes_meet(box_a, box_b, 1e-11):
            continue
        if shared_point is not None:
            # Ignore only the local neighbourhood of the allowed shared endpoint.
            if all(max(abs(box[0] - shared_point[0]), abs(box[2] - shared_point[0]),
                       abs(box[1] - shared_point[1]), abs(box[3] - shared_point[1])) <= _CONTACT * 8
                   for box in (box_a, box_b)):
                continue
        size_a, size_b = _bounds_size(box_a), _bounds_size(box_b)
        if max(size_a, size_b) <= _CONTACT:
            return True
        if size_a >= size_b:
            mid = (a + b) / 2
            p = curve_a.point(mid)
            queue.append((mid, b, _bounds((p, curve_a.point(b))), c, d, box_b))
            queue.append((a, mid, _bounds((curve_a.point(a), p)), c, d, box_b))
        else:
            mid = (c + d) / 2
            p = curve_b.point(mid)
            queue.append((a, b, box_a, mid, d, _bounds((p, curve_b.point(d)))))
            queue.append((a, b, box_a, c, mid, _bounds((curve_b.point(c), p))))
    return False


def validate(piece):
    """Reject non-simple, degenerate or inconsistent closed boundaries."""
    points, edges = piece['points'], piece['edges']
    if len(points) < 3 or len(points) != len(edges):
        raise ValueError('轮廓需至少三个点，点和有向边数量必须相同')
    for group, label in ((points, '点'), (edges, '边'), (piece.get('anchors', []), '锚点')):
        used = set()
        for item in group:
            identity = item['id']
            if not identity or identity in used:
                raise GeometryError(f'{label} {identity!r} 的标识为空或重合',
                                    point_ids=(identity,) if label == '点' and identity else (),
                                    edge_ids=(identity,) if label == '边' and identity else ())
            used.add(identity)

    curves, lengths = [], {}
    for i, edge in enumerate(edges):
        edge_id = edge['id']
        if edge['kind'] not in ('LINE', 'CUBIC', 'ARC'):
            raise GeometryError(f'边 {edge_id} 类型无效', edge_ids=(edge_id,))
        curve = _curve(piece, i)
        if math.dist(curve.a, curve.b) <= _EPS:
            point_ids = (points[i]['id'], points[(i + 1) % len(points)]['id'])
            raise GeometryError(f'边 {edge_id} 的两端点 {point_ids[0]}、{point_ids[1]} 重合',
                                edge_ids=(edge_id,), point_ids=point_ids)
        if curve.kind == 'ARC':
            if curve.radius <= _EPS or not _EPS < abs(curve.sweep) < _TAU:
                raise GeometryError(f'边 {edge_id} 的圆弧半径或扫角无效', edge_ids=(edge_id,))
            expected = _angle_point(curve.center, curve.radius, curve.angle + curve.sweep)
            if math.dist(expected, curve.b) > _CONTACT:
                raise GeometryError(f'边 {edge_id} 的圆心、扫角与终点不相符', edge_ids=(edge_id,))
        lengths[edge_id] = curve.length()
        curves.append(curve)

    for anchor in piece.get('anchors', []):
        length = lengths.get(anchor['edge'])
        if length is None or not 0 <= anchor['distance'] <= length + _EPS:
            raise GeometryError(f'锚点 {anchor["id"]} 的边 {anchor["edge"]} 或沿边距离无效',
                                edge_ids=(anchor['edge'],))

    active = []
    budget = [120000]
    for part in _curve_parts(curves):
        active = [other for other in active if other[3][2] + _CONTACT >= part[3][0]]
        for other in active:
            budget[0] -= 1
            if budget[0] < 0:
                raise ValueError('边界检查超出预算，无法确认轮廓有效')
            if _boxes_meet(other[3], part[3], _CONTACT) and _parts_contact(other, part, curves, budget):
                left, right = edges[other[0]]['id'], edges[part[0]]['id']
                if left == right:
                    raise GeometryError(f'边 {left} 自交或重合', edge_ids=(left,))
                raise GeometryError(f'边 {left} 与边 {right} 自交或重合', edge_ids=(left, right))
        active.append(part)


def split_edge(piece, i, distance, point_id=None, edge_id=None):
    """Split without refitting. The first part retains the original edge ID."""
    curve = _curve(piece, i)
    length = curve.length()
    original = piece['edges'][i]
    if not _EPS < distance < length - _EPS:
        raise ValueError(f'边 {original["id"]} 的分割位置须位于边内')
    t = _parameter_at_distance(curve, distance)
    first_length = curve.length(end=t)
    result = deepcopy(piece)
    x, y = curve.point(t)
    first = curve.trim(result['edges'][i], 0.0, t)
    second = curve.trim(result['edges'][i], t, 1.0)
    # A surviving edge ID alone would silently shorten a previously selected
    # interval. Keep the directed endpoints of each exact parent subdivision.
    lineage = list(original.get('split_sources', ()))
    lineage.append([original['id'], piece['points'][i]['id'], piece['points'][(i + 1) % len(piece['points'])]['id']])
    first['split_sources'] = second['split_sources'] = lineage
    second['id'] = edge_id if edge_id is not None else _new_id(result['edges'], f'{original["id"]}-split')
    if point_id is None:
        point_id = _new_id(result['points'], f'{original["id"]}-split-point')
    vertex = {'id': point_id, 'x': x, 'y': y}
    result['points'].insert(i + 1, vertex)
    result['edges'][i:i + 1] = [first, second]
    for anchor in result.get('anchors', []):
        if anchor['edge'] != original['id']:
            continue
        if anchor['distance'] == distance:
            anchor['distance'] = first_length
        elif anchor['distance'] > distance:
            anchor['edge'] = second['id']
            anchor['distance'] = max(0.0, anchor['distance'] - first_length)
    validate(result)
    return result


def fillet_options(piece, vertex_index, radius):
    """Return applicable, deterministically ordered tangent-circle candidates."""
    from .fillet import options

    return options(piece, vertex_index, radius)


def apply_fillet(piece, vertex_index, radius, choice=0):
    """Return a new piece using an option index from fillet_options."""
    from .fillet import apply

    return apply(piece, vertex_index, radius, choice)
