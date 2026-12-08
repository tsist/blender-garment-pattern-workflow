"""Invert the directed net-edge arclength and inward-offset binding."""
from math import atan2, ceil, copysign, dist, hypot, pi

from . import geometry, internal_lines, pins, seams


def _value(coefficients, x):
    value = 0.
    for coefficient in reversed(coefficients):
        value = value * x + coefficient
    return value


def _roots(coefficients, lo, hi):
    """Isolate every real root of a low-degree polynomial in a finite interval."""
    scale = max(map(abs, coefficients), default=0.)
    if not scale:
        return ()
    values = [coefficient / scale for coefficient in coefficients]
    while len(values) > 1 and abs(values[-1]) < 1e-15:
        values.pop()
    if len(values) == 1:
        return ()
    if len(values) == 2:
        root = -values[0] / values[1]
        return (root,) if lo < root < hi else ()
    derivative = [i * coefficient for i, coefficient in enumerate(values) if i]
    cuts = [lo, *_roots(derivative, lo, hi), hi]
    samples = [_value(values, t) for t in cuts]
    roots = [t for t, value in zip(cuts[1:-1], samples[1:-1]) if abs(value) <= 1e-13]
    for a, b, av, bv in zip(cuts, cuts[1:], samples, samples[1:]):
        if av * bv >= 0.:
            continue
        for _ in range(45):
            mid = (a + b) / 2.
            if (_value(values, mid) < 0.) == (av < 0.):
                a = mid
            else:
                b = mid
        roots.append((a + b) / 2.)
    return sorted(roots)


def _stationary(curve, target, lo, hi):
    if curve.kind == 'LINE':
        direction = geometry._sub(curve.b, curve.a)
        dot = geometry._dot(direction, direction)
        parameter = geometry._dot(geometry._sub(target, curve.a), direction) / dot
        return (parameter,) if lo < parameter < hi else ()
    if curve.kind == 'ARC':
        dx, dy = geometry._sub(target, curve.center)
        return tuple(t for t in geometry._angle_parameters(curve.angle, curve.sweep, atan2(dy, dx), pi)
                     if lo < t < hi)
    # (curve(t) - target) · curve'(t) is degree five for a cubic Bézier.
    coefficients = [0.] * 6
    for axis, (a, b, c, d) in enumerate(zip(*curve.control)):
        first, second, third = b - a, c - b, d - c
        values = (a - target[axis], 3. * first, 3. * (second - first), third - 2. * second + first)
        for i, value in enumerate(values):
            for j in range(1, 4):
                coefficients[i + j - 1] += value * j * values[j]
    return _roots(coefficients, lo, hi)


def _normal(curve, parameter, winding):
    tangent = curve.velocity(parameter)
    if hypot(*tangent) <= internal_lines._POINT_EPS_MM:
        probe = parameter + 1e-5 if parameter < .5 else parameter - 1e-5
        tangent = geometry._scale(geometry._sub(curve.point(probe), curve.point(parameter)),
                                  copysign(1., probe - parameter))
    speed = hypot(*tangent)
    if not speed:
        raise internal_lines.LineError('无法确定所选净边的切向。', curve.point(parameter))
    return geometry._scale(geometry._left(tangent), winding / speed)


class DirectedEdge:
    def __init__(self, document, side):
        spans, self.length = seams._resolve(document, side)
        self.document = document
        self.piece = document['pieces'][side['piece']]
        self.winding = internal_lines._winding(self.piece)
        self.spans = []
        before = 0.
        for _, curve, start, stop in spans:
            a = geometry._parameter_at_distance(curve, start)
            b = geometry._parameter_at_distance(curve, stop)
            self.spans.append((curve, start, stop, a, b, before))
            before += abs(stop - start)

    def locate(self, target, original):
        if not pins._contains(self.piece, target):
            raise internal_lines.LineError('拖动目标在净样外，请将定位点移回片内。', target)
        choices = []
        winding = self.winding
        for curve, start, stop, a, b, before in self.spans:
            lo, hi = sorted((a, b))
            parameters = _stationary(curve, target, lo, hi)
            if curve.kind == 'ARC' and dist(curve.center, target) <= 1e-9:
                # At the centre every normal reaches the target. Keep the prior side coordinate.
                along = min(abs(stop - start), max(0., original['distance_mm'] - before))
                prior = geometry._parameter_at_distance(curve, start + copysign(along, stop - start))
                parameters = (prior,)
            for parameter in (a, *parameters, b):
                foot = curve.point(parameter)
                normal = _normal(curve, parameter, winding)
                projection = geometry._sub(target, foot)
                inset = geometry._dot(projection, normal)
                if inset < -1e-6 or dist(projection, geometry._scale(normal, inset)) > .1:
                    continue
                arc = start if parameter == a else stop if parameter == b else curve.length(end=parameter)
                along = min(self.length, before + abs(arc - start))
                binding = dict(side=original['side'], distance_mm=along, inset_mm=max(0., inset))
                # The forward rule takes the preceding directed span at a joint.
                # Checking that reconstruction avoids introducing a bend or shift.
                reconstructed = internal_lines._bound_point(self.document, binding, winding)
                gap = dist(target, reconstructed)
                if gap <= .1:
                    choices.append((abs(along - original['distance_mm']), gap, inset, along, binding))
        if not choices:
            raise internal_lines.LineError('拖动目标超出原净边可定位范围。', target)
        return min(choices, key=lambda row: row[:-1])[-1]

    def paths(self):
        rows = []
        for curve, start, stop, a, b, _ in self.spans:
            count = 1 if curve.kind == 'LINE' else min(192, max(8, ceil(abs(stop - start) / 3.)))
            rows.append(tuple(curve.point(a + (b - a) * i / count) for i in range(count + 1)))
        return tuple(rows)
