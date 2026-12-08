"""Tangent-circle solutions formed by intersecting equal signed offsets."""

from copy import deepcopy
import math

from .geometry import (
    GeometryError, _CONTACT, _EPS, _TAU, _add, _angle_parameters, _angle_point,
    _bounds, _bounds_size, _boxes_meet, _cross, _cubic_split, _curve, _dot,
    _left, _new_id, _scale, _sub, validate,
)


def _unit(vector):
    length = math.hypot(*vector)
    return None if length <= _EPS else _scale(vector, 1 / length)


class _Offset:
    def __init__(self, curve, radius):
        self.curve, self.radius = curve, radius
        self.kind = curve.kind
        if self.kind == 'ARC':
            self.circle_radius = curve.radius - math.copysign(1.0, curve.sweep) * radius

    def point(self, t):
        curve = self.curve
        if self.kind == 'ARC':
            return _angle_point(curve.center, self.circle_radius, curve.angle + curve.sweep * t)
        unit = _unit(curve.velocity(t))
        if unit is None:
            unit = _unit(curve.velocity(1e-7 if t == 0 else 1 - 1e-7 if t == 1 else t + 1e-7))
        return _add(curve.point(t), _scale(_left(unit), self.radius)) if unit is not None else curve.point(t)

    def velocity(self, t):
        curve = self.curve
        speed = curve.velocity(t)
        length = math.hypot(*speed)
        if length <= _EPS:
            return (0.0, 0.0)
        curvature = _cross(speed, curve.acceleration(t)) / length ** 3
        return _scale(speed, 1 - self.radius * curvature)

    def bounds(self, lo, hi):
        curve = self.curve
        if self.kind == 'LINE':
            return _bounds((self.point(lo), self.point(hi)))
        if self.kind == 'ARC':
            turns = _angle_parameters(curve.angle + lo * curve.sweep, (hi - lo) * curve.sweep, 0.0)
            return _bounds([self.point(lo), self.point(hi),
                            *(self.point(lo + (hi - lo) * t) for t in turns)])

        control = curve.control if hi == 1 else _cubic_split(curve.control, hi)[0]
        if lo:
            control = _cubic_split(control, lo / hi)[1]
        a, b, c, d = _bounds(control)
        # The derivative is a quadratic Bezier. Its control vectors give a
        # conservative cone of directions when they fit in a half-plane.
        velocities = [_sub(q, p) for p, q in zip(control, control[1:])]
        units = [_scale(v, 1 / length) for v in velocities if (length := math.hypot(*v)) > 1e-14]
        reference = _unit(tuple(map(sum, zip(*units)))) if units else None
        if reference is None or any(_dot(reference, unit) <= 0 for unit in units):
            extent = abs(self.radius)
            return (a - extent, b - extent, c + extent, d + extent)
        angle = math.atan2(reference[1], reference[0]) + math.pi / 2
        angles = [math.atan2(_cross(reference, unit), _dot(reference, unit)) for unit in units]
        first, last = angle + min(angles), angle + max(angles)
        turns = _angle_parameters(first, last - first, 0.0) if last > first else []
        x0, y0, x1, y1 = _bounds([_angle_point((0.0, 0.0), self.radius, theta)
                                  for theta in [first, last, *(first + (last - first) * t for t in turns)]])
        return a + x0, b + y0, c + x1, d + y1

    def parameter_of(self, point):
        """Return the parameter of a known intersection on a line or arc."""
        if self.kind == 'LINE':
            start, end = self.point(0), self.point(1)
            direction = _sub(end, start)
            return _dot(_sub(point, start), direction) / _dot(direction, direction)
        relative = _sub(point, self.curve.center)
        angle = math.atan2(relative[1], relative[0])
        if self.circle_radius < 0:
            angle += math.pi
        sign = math.copysign(1.0, self.curve.sweep)
        return ((angle - self.curve.angle) * sign % _TAU) / abs(self.curve.sweep)


def _line_circle(line, circle):
    origin = line.point(0)
    vector = _sub(line.point(1), origin)
    delta = _sub(circle.curve.center, origin)
    run = _dot(vector, vector)
    t = _dot(delta, vector) / run
    projection = _add(origin, _scale(vector, t))
    height = circle.circle_radius ** 2 - math.dist(projection, circle.curve.center) ** 2
    if height < -_EPS:
        return []
    shift = math.sqrt(max(0.0, height) / run)
    return [_add(origin, _scale(vector, s)) for s in (t - shift, t + shift)]


def _circles(first, second):
    a, b = first.curve.center, second.curve.center
    r, s = abs(first.circle_radius), abs(second.circle_radius)
    delta = _sub(b, a)
    distance = math.hypot(*delta)
    if distance <= _EPS or not abs(r - s) - _EPS <= distance <= r + s + _EPS:
        return []
    run = (r * r - s * s + distance * distance) / (2 * distance)
    height = math.sqrt(max(0.0, r * r - run * run))
    direction = _scale(delta, 1 / distance)
    projection = _add(a, _scale(direction, run))
    side = _scale(_left(direction), height)
    return [_add(projection, side), _sub(projection, side)]


def _analytic_intersections(first, second):
    if any(offset.kind == 'ARC' and abs(offset.circle_radius) <= _EPS for offset in (first, second)):
        return []
    if first.kind == second.kind == 'LINE':
        a, b = first.point(0), second.point(0)
        da, db = first.velocity(0), second.velocity(0)
        determinant = _cross(da, db)
        if abs(determinant) <= 1e-12 * math.hypot(*da) * math.hypot(*db):
            return []
        point = _add(a, _scale(da, _cross(_sub(b, a), db) / determinant))
        return [(first.parameter_of(point), second.parameter_of(point))]
    if first.kind == second.kind == 'ARC':
        points = _circles(first, second)
    else:
        line, circle = (first, second) if first.kind == 'LINE' else (second, first)
        points = _line_circle(line, circle)
    return [(first.parameter_of(p), second.parameter_of(p)) for p in points]


def _refine(first, second, t, u):
    for _ in range(32):
        delta = _sub(first.point(t), second.point(u))
        residual = math.hypot(*delta)
        if residual <= 1e-10:
            return t, u
        da, db = first.velocity(t), second.velocity(u)
        determinant = _cross(da, db)
        if abs(determinant) <= 1e-15 * math.hypot(*da) * math.hypot(*db):
            return (t, u) if residual <= 1e-8 else None
        step_t, step_u = -_cross(delta, db) / determinant, -_cross(delta, da) / determinant
        for k in range(10):
            fraction = 0.5 ** k
            a, b = t + fraction * step_t, u + fraction * step_u
            if 0 <= a <= 1 and 0 <= b <= 1 and math.dist(first.point(a), second.point(b)) < residual:
                t, u = a, b
                break
        else:
            return (t, u) if residual <= 1e-8 else None
    return (t, u) if math.dist(first.point(t), second.point(u)) <= 1e-8 else None


def _numeric_intersections(first, second):
    if any(offset.kind == 'ARC' and abs(offset.circle_radius) <= _EPS for offset in (first, second)):
        return []
    roots = []
    budget = 36000
    queue = [(0.0, 1.0, first.bounds(0, 1), 0.0, 1.0, second.bounds(0, 1))]
    while queue:
        budget -= 1
        if budget < 0:
            raise ValueError('圆角候选搜索超出预算，无法确认全部解')
        a, b, box_a, c, d, box_b = queue.pop()
        if not _boxes_meet(box_a, box_b, 1e-10):
            continue
        size_a, size_b = _bounds_size(box_a), _bounds_size(box_b)
        small_a = size_a < 2e-4 or b - a < 1e-11
        small_b = size_b < 2e-4 or d - c < 1e-11
        if small_a and small_b:
            root = _refine(first, second, (a + b) / 2, (c + d) / 2)
            if root and all(max(abs(root[0] - t), abs(root[1] - u)) > 2e-7 for t, u in roots):
                roots.append(root)
            continue
        if not small_a and (small_b or size_a >= size_b):
            middle = (a + b) / 2
            queue.append((a, middle, first.bounds(a, middle), c, d, box_b))
            queue.append((middle, b, first.bounds(middle, b), c, d, box_b))
        else:
            middle = (c + d) / 2
            queue.append((a, b, box_a, c, middle, second.bounds(c, middle)))
            queue.append((a, b, box_a, middle, d, second.bounds(middle, d)))
    return roots


def _options(piece, vertex, radius):
    n = len(piece['points'])
    if not 0 <= vertex < n or n < 3:
        raise ValueError('圆角需要闭合轮廓上的一个有效角点')
    if not math.isfinite(radius) or radius <= _EPS:
        raise ValueError('圆角半径须大于零')
    incoming, outgoing = _curve(piece, (vertex - 1) % n), _curve(piece, vertex)
    incoming_length = incoming.length()
    candidates = []
    for sign in (1, -1):
        first, second = _Offset(incoming, sign * radius), _Offset(outgoing, sign * radius)
        intersections = _numeric_intersections if 'CUBIC' in (first.kind, second.kind) else _analytic_intersections
        for t, u in intersections(first, second):
            if not (1e-10 < t < 1 - 1e-10 and 1e-10 < u < 1 - 1e-10):
                continue
            start, end = incoming.point(t), outgoing.point(u)
            if math.dist(start, end) <= _CONTACT:
                continue
            tangent_a, tangent_b = _unit(incoming.velocity(t)), _unit(outgoing.velocity(u))
            if tangent_a is None or tangent_b is None:
                continue
            center = first.point(t)
            radial_a, radial_b = _sub(start, center), _sub(end, center)
            if abs(math.hypot(*radial_b) - radius) > _CONTACT:
                continue
            end_tangent = _scale(_left(radial_b), sign / radius)
            if _dot(end_tangent, tangent_b) < 1 - 1e-10 or abs(_cross(end_tangent, tangent_b)) > 1e-5:
                continue
            angle = math.atan2(_cross(radial_a, radial_b), _dot(radial_a, radial_b))
            sweep = sign * ((sign * angle) % _TAU)
            trim_in, trim_out = incoming_length - incoming.length(end=t), outgoing.length(end=u)
            candidate = {'in_t': t, 'out_t': u, 'start': list(start), 'end': list(end),
                         'center': list(center), 'sweep': sweep, 'radius': radius,
                         'trim_mm': trim_in + trim_out}
            if any(math.dist(candidate['start'], known['start']) <= _CONTACT
                   and math.dist(candidate['end'], known['end']) <= _CONTACT
                   and math.dist(candidate['center'], known['center']) <= _CONTACT for known in candidates):
                continue
            candidates.append(candidate)
    return sorted(candidates, key=lambda entry: (entry['trim_mm'], entry['in_t'], entry['out_t'], entry['sweep']))


def _build(piece, vertex, candidate):
    result = deepcopy(piece)
    incoming_index = (vertex - 1) % len(result['points'])
    incoming, outgoing = _curve(result, incoming_index), _curve(result, vertex)
    incoming_edge, outgoing_edge = result['edges'][incoming_index], result['edges'][vertex]
    incoming_kept = incoming.length(end=candidate['in_t'])
    outgoing_removed = outgoing.length(end=candidate['out_t'])
    point = result['points'][vertex]
    for anchor in result.get('anchors', []):
        if (anchor['edge'] == incoming_edge['id'] and anchor['distance'] > incoming_kept + _EPS
                or anchor['edge'] == outgoing_edge['id'] and anchor['distance'] < outgoing_removed - _EPS):
            raise GeometryError(f'圆角会裁去锚点 {anchor["id"]} 所在位置', edge_ids=(anchor['edge'],),
                                point_ids=(point['id'],))
        if anchor['edge'] == outgoing_edge['id']:
            anchor['distance'] = max(0.0, anchor['distance'] - outgoing_removed)

    end_id = _new_id(result['points'], f'{point["id"]}-fillet-end')
    edge_id = _new_id(result['edges'], f'{point["id"]}-fillet-arc')
    point['x'], point['y'] = candidate['start']
    x, y = candidate['end']
    result['points'].insert(vertex + 1, {'id': end_id, 'x': x, 'y': y})
    result['edges'][incoming_index] = incoming.trim(incoming_edge, 0.0, candidate['in_t'])
    circular = {'id': edge_id, 'kind': 'ARC', 'center': list(candidate['center']), 'sweep': candidate['sweep']}
    result['edges'][vertex:vertex + 1] = [circular, outgoing.trim(outgoing_edge, candidate['out_t'], 1.0)]
    validate(result)
    return result


def options(piece, vertex, radius):
    candidates, rejected = _applicable(piece, vertex, radius)
    return candidates


def _applicable(piece, vertex, radius):
    candidates, rejected = [], []
    for candidate in _options(piece, vertex, radius):
        try:
            _build(piece, vertex, candidate)
        except ValueError as error:
            rejected.append(error)
        else:
            candidates.append(candidate)
    return candidates, rejected


def apply(piece, vertex, radius, choice):
    candidates, rejected = _applicable(piece, vertex, radius)
    if not candidates:
        point_id = piece['points'][vertex]['id']
        if rejected:
            raise GeometryError(f'点 {point_id} 无法应用半径 {radius:g} mm 的圆角：{rejected[0]}',
                                point_ids=(point_id,), edge_ids=getattr(rejected[0], 'edge_ids', ()))
        raise GeometryError(f'点 {point_id} 没有可应用的半径 {radius:g} mm 圆角', point_ids=(point_id,))
    if type(choice) is not int or not 0 <= choice < len(candidates):
        raise ValueError(f'圆角候选编号 {choice} 无效，可选 {len(candidates)} 个')
    return _build(piece, vertex, candidates[choice])
