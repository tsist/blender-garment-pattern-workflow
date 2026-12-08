"""Resolve authored darts in the directed, millimetre material chart."""

import math

from . import geometry, pins


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label}需要有限毫米数')
    return float(value)


def _anchor(piece, record):
    if not isinstance(record, dict):
        raise ValueError('省口缺少边界锚点')
    edge_id = record.get('edge_id')
    index = next((i for i, edge in enumerate(piece['edges']) if edge['id'] == edge_id), None)
    if index is None:
        raise ValueError(f'省口所依附的边 {edge_id!r} 已失效')
    curve = geometry._curve(piece, index)
    along = _number(record.get('along_mm'), '省口沿边距离')
    t = geometry._parameter_at_distance(curve, along)
    return index, t, curve.point(t)


def _center_anchor(piece, rec, a, b):
    if 'anchor_center' in rec:
        return _anchor(piece, rec['anchor_center'])
    if a[0] == b[0]:
        curve = geometry._curve(piece, a[0])
        along = (curve.length(end=a[1]) + curve.length(end=b[1])) / 2
        t = geometry._parameter_at_distance(curve, along)
        return a[0], t, curve.point(t)
    for i, edge in enumerate(piece['edges']):
        curve = geometry._curve(piece, i)
        if any(math.dist(curve.a, p) <= 1e-7 and math.dist(curve.b, q) <= 1e-7
               for p, q in ((a[2], b[2]), (b[2], a[2]))):
            t = geometry._parameter_at_distance(curve, curve.length() / 2)
            return i, t, curve.point(t)
    raise ValueError('分属不同边的省口需要明确的折中线边界锚点')


def _projection_extrema(curve, unit):
    if curve.kind == 'CUBIC':
        a, b, c = [geometry._dot(v, unit) for v in curve.velocities]
        return [t for t in geometry._quadratic_roots(a - 2*b + c, 2*(b-a), a) if 0 < t < 1]
    if curve.kind == 'ARC':
        return geometry._angle_parameters(curve.angle, curve.sweep, math.atan2(unit[1], unit[0]), math.pi)
    return []


def _hits_outline(curve, mouth, tip):
    """Locate line/curve contacts on monotone projected intervals, excluding only the mouth."""
    eps = 1e-7
    length = math.dist(tip, mouth)
    unit = geometry._scale(geometry._sub(tip, mouth), 1 / length)
    normal = geometry._left(unit)

    def projected(t, axis):
        return geometry._dot(geometry._sub(curve.point(t), mouth), axis)

    cuts = sorted({0., 1., *_projection_extrema(curve, normal)})
    heights = [projected(t, normal) for t in cuts]
    if max(map(abs, heights)) <= eps:
        along = [projected(t, unit) for t in (0., 1., *_projection_extrema(curve, unit))]
        return max(along) > eps and min(along) <= length + eps
    candidates = [t for t, height in zip(cuts, heights) if abs(height) <= eps]
    for lo, hi, left, right in zip(cuts, cuts[1:], heights, heights[1:]):
        if left * right >= 0 or min(abs(left), abs(right)) <= eps:
            continue
        for _ in range(54):
            mid = (lo + hi) / 2
            if (projected(mid, normal) > 0) == (left > 0):
                lo = mid
            else:
                hi = mid
        candidates.append((lo + hi) / 2)
    return any(eps < projected(t, unit) <= length + eps for t in candidates)


def resolve(piece, rec):
    """Return mouth, centre, tip and leg lengths, with source boundary parameters."""
    from .mesh_geometry import _source_area

    if 'anchor_a' in rec or 'anchor_b' in rec:
        a, b = (_anchor(piece, rec.get(key)) for key in ('anchor_a', 'anchor_b'))
        center = _center_anchor(piece, rec, a, b)
    else:
        width = _number(rec.get('width_mm'), '省宽')
        along = _number(rec.get('along_mm'), '省口位置')
        if width <= 0:
            raise ValueError('省宽必须大于零')
        binding = rec.get('boundary_source')
        if binding:
            from . import seams
            sources = [(index, geometry._curve(piece, index)) for index in seams._edge_spans(piece, tuple(binding))]
            def station(distance):
                for index, curve in sources:
                    length = curve.length()
                    if distance <= length + 1e-7:
                        t = geometry._parameter_at_distance(curve, distance)
                        return index, t, curve.point(t)
                    distance -= length
                raise ValueError('省口沿原边的位置超出当前净边长度。')
            a, center, b = (station(along + d) for d in (-width / 2, 0., width / 2))
        else:
            a, center, b = (_anchor(piece, dict(edge_id=rec.get('edge_id'), along_mm=along + d))
                            for d in (-width / 2, 0., width / 2))
    curves = [geometry._curve(piece, i) for i in range(len(piece['edges']))]
    if 'tip_mm' in rec:
        value = rec['tip_mm']
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError('省尖需要二维纸样坐标')
        tip = tuple(_number(v, '省尖坐标') for v in value)
    else:
        depth = _number(rec.get('depth_mm'), '省深')
        offset = _number(rec.get('tip_offset_mm', 0.), '省尖偏移')
        if depth <= 0:
            raise ValueError('省深必须大于零')
        tangent = curves[center[0]].velocity(center[1])
        speed = math.hypot(*tangent)
        if speed <= 1e-9:
            raise ValueError('省口中心切线退化，无法确定内法线')
        tangent = geometry._scale(tangent, 1 / speed)
        sign = math.copysign(1., _source_area(curves, center[2]))
        tip = geometry._add(center[2], geometry._add(geometry._scale(tangent, offset),
                            geometry._scale(geometry._left(tangent), sign * depth)))
    leg_a, fold, leg_b = (geometry._sub(ref[2], tip) for ref in (a, center, b))
    crosses = geometry._cross(leg_a, fold), geometry._cross(fold, leg_b)
    if min(abs(v) for v in crosses) <= 1e-9 or crosses[0] * crosses[1] <= 0:
        raise ValueError('省口或省尖退化，折中线须在两条省腿之间')
    if not pins._contains(piece, tip) or any(_hits_outline(curve, ref[2], tip)
            for ref in (a, center, b) for curve in curves):
        raise ValueError('省尖、两腿与折中线须位于裁片内部')
    return dict(mouth_a=a[2], mouth_b=b[2], center=center[2], tip=tip,
                leg_a_mm=math.hypot(*leg_a), leg_b_mm=math.hypot(*leg_b),
                boundary_refs={key: ref[:2] for key, ref in (('a', a), ('b', b), ('center', center))})


def resolve_all(piece):
    result = {}
    previous = []
    mouths = []
    count = len(piece['edges'])
    for identity, record in sorted(piece.get('darts', {}).items()):
        try:
            dart = resolve(piece, record)
            # Unwrap the boundary interval containing the fold anchor. Endpoint
            # aliases (edge i at 1, edge i+1 at 0) have the same ring position.
            refs = dart['boundary_refs']
            a, b, c = ((i+t) % count for i,t in (refs[k] for k in ('a','b','center')))
            if (c-a) % count > (b-a) % count:
                a, b = b, a
            spans = [(a,b)] if a < b else [(a,count),(0.,b)]
            if any(min(hi,end) > max(lo,start)
                   for lo,hi in spans for start,end in mouths):
                raise ValueError('两条省道的省口沿同一段外缘重叠，无法分别折叠这块布料')
            lines = [(dart['tip'], dart[key]) for key in ('mouth_a', 'mouth_b', 'center')]
            if any(geometry._segments_contact(*line, *other) for line in lines for other in previous):
                raise ValueError('省腿或折中线与另一条省道相交')
        except ValueError as error:
            raise ValueError(f'省道 {identity}：{error}') from error
        previous.extend(lines)
        mouths.extend(spans)
        result[identity] = dart
    return result
