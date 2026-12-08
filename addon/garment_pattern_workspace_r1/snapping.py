"""Screen-tolerant paper-space picking, with exact edge refinement."""

from dataclasses import dataclass
from bisect import bisect_left, bisect_right
from math import floor, hypot


@dataclass(frozen=True)
class Target:
    point: tuple
    kind: str
    key: tuple
    guides: tuple = ()


@dataclass(frozen=True)
class Guide:
    axis: str
    origin: Target


@dataclass(frozen=True)
class Span:
    piece: str
    edge: int
    start: tuple
    end: tuple
    t0: float
    t1: float
    linear: bool = False


def distance(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def subtract(a, b):
    return a[0] - b[0], a[1] - b[1]


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def scale(a, factor):
    return a[0] * factor, a[1] * factor


def nearest_on_segment(point, a, b):
    delta = subtract(b, a)
    squared = dot(delta, delta)
    t = min(1.0, max(0.0, dot(subtract(point, a), delta) / squared)) if squared else 0.0
    return add(a, scale(delta, t)), t


def contains(point, boundary):
    x, y = point
    inside = False
    for index, (ax, ay) in enumerate(boundary):
        bx, by = boundary[index - 1]
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            inside = not inside
    return inside


def _segment_crossing(first, second):
    start = first.start
    other = second.start
    a = subtract(first.end, start)
    b = subtract(second.end, other)
    denominator = cross(a, b)
    if abs(denominator) < 1e-10:
        return None
    separation = subtract(other, start)
    s = cross(separation, b) / denominator
    t = cross(separation, a) / denominator
    if -1e-8 <= s <= 1 + 1e-8 and -1e-8 <= t <= 1 + 1e-8:
        return first.t0 + s * (first.t1 - first.t0), second.t0 + t * (second.t1 - second.t0)
    return None


def _derivative(evaluate, span, t):
    a = max(0.0, t - 1e-5)
    b = min(1.0, t + 1e-5)
    return scale(subtract(evaluate(span.piece, span.edge, b), evaluate(span.piece, span.edge, a)), 1.0 / (b - a))


def _refine_crossing(evaluate, first, second, t, u):
    for _ in range(8):
        a = evaluate(first.piece, first.edge, t)
        b = evaluate(second.piece, second.edge, u)
        separation = subtract(b, a)
        if distance(a, b) < 1e-5:
            return scale(add(a, b), 0.5)
        tangent_a = _derivative(evaluate, first, t)
        tangent_b = _derivative(evaluate, second, u)
        denominator = cross(tangent_a, tangent_b)
        if abs(denominator) < 1e-10:
            break
        t = min(1.0, max(0.0, t + cross(separation, tangent_b) / denominator))
        u = min(1.0, max(0.0, u + cross(separation, tangent_a) / denominator))
    return None


def _refine_nearest(evaluate, span, query):
    if span.linear:
        return nearest_on_segment(query, span.start, span.end)[0]
    lo, hi = span.t0, span.t1
    for _ in range(28):
        left = lo + (hi - lo) / 3.0
        right = hi - (hi - lo) / 3.0
        if distance(evaluate(span.piece, span.edge, left), query) < distance(evaluate(span.piece, span.edge, right), query):
            hi = right
        else:
            lo = left
    options = (evaluate(span.piece, span.edge, t) for t in (span.t0, (lo + hi) * 0.5, span.t1))
    return min(options, key=lambda point: distance(point, query))


_DIAGONAL = 2 ** -0.5
_AXES = {
    'H': (1.0, 0.0), 'V': (0.0, 1.0),
    '+45': (_DIAGONAL, _DIAGONAL), '-45': (_DIAGONAL, -_DIAGONAL),
}


def _projection(point, anchor, axis):
    if axis == 'H':
        return (point[0], anchor.point[1])
    if axis == 'V':
        return (anchor.point[0], point[1])
    direction = _AXES[axis]
    offset = dot(subtract(point, anchor.point), direction)
    return add(anchor.point, scale(direction, offset))


def _alignment(point, guides):
    return Target(point, 'ALIGN', tuple((guide.axis, guide.origin.key) for guide in guides), guides)


def _intersection(first, second):
    a, b = first.origin.point, second.origin.point
    da, db = _AXES[first.axis], _AXES[second.axis]
    det = cross(da, db)
    if abs(det) < 1e-12:
        return None
    return add(a, scale(da, cross(subtract(b, a), db) / det))


class Index:
    """Index tessellation spans and fixed targets by their millimetre bounds."""

    def __init__(self, cell=64.0):
        self.cell = cell
        self.buckets = {}
        self.oversized = []
        self.records = []
        self.points = {}
        self._projections = None

    def _cells(self, a, b):
        return (
            floor(min(a[0], b[0]) / self.cell), floor(max(a[0], b[0]) / self.cell),
            floor(min(a[1], b[1]) / self.cell), floor(max(a[1], b[1]) / self.cell),
        )

    def insert(self, record):
        if isinstance(record, Span):
            a, b = record.start, record.end
        else:
            a = b = record.point
            if record.kind == 'POINT':
                self.points[record.key] = record
                self._projections = None
        bounds = self._cells(a, b)
        self.records.append(record)
        x0, x1, y0, y1 = bounds
        if (1 + x1 - x0) * (1 + y1 - y0) > 128:
            self.oversized.append(record)
            return
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                self.buckets.setdefault((x, y), []).append(record)

    def _by_axis(self, axis, point, radius):
        if self._projections is None:
            self._projections = {}
            for name, direction in _AXES.items():
                anchors = sorted(self.points.values(), key=lambda item: cross(direction, item.point))
                coordinates = [cross(direction, anchor.point) for anchor in anchors]
                self._projections[name] = coordinates, anchors
        coordinates, anchors = self._projections[axis]
        normal = cross(_AXES[axis], point)
        lo, hi = bisect_left(coordinates, normal - radius), bisect_right(coordinates, normal + radius)
        return anchors[lo:hi]

    def alignments(self, point, radius, visible, *, extra=(), previous=None,
                   reference=None, excluded=(), force=False):
        """Find nearby directions by line distance, independent of source distance."""
        minimum_run = max(radius * 0.34, 1e-7)
        previous_guides, source_guides, candidates = [], [], []
        excluded = set(excluded)
        direct = (reference,) if reference is not None else tuple(extra)
        for axis in _AXES:
            options = []
            anchors = direct
            if reference is None and not force:
                anchors = (*anchors, *self._by_axis(axis, point, radius))
            for anchor in anchors:
                if anchor.key in excluded or (previous is not None and anchor.key == previous.key) or not visible(anchor.key[0]):
                    continue
                projected = _projection(point, anchor, axis)
                if distance(projected, anchor.point) >= minimum_run and distance(projected, point) <= radius:
                    options.append((distance(projected, point), distance(anchor.point, point), repr(anchor.key), anchor, projected))
            if options:
                _, _, _, anchor, projected = min(options, key=lambda item: item[:3])
                guide = Guide(axis, anchor)
                source_guides.append(guide)
                candidates.append(_alignment(projected, (guide,)))
            if previous is not None and previous.key not in excluded and visible(previous.key[0]):
                projected = _projection(point, previous, axis)
                if distance(projected, previous.point) >= minimum_run and distance(projected, point) <= radius:
                    guide = Guide(axis, previous)
                    previous_guides.append(guide)
                    candidates.append(_alignment(projected, (guide,)))

        forced_anchor = (reference or previous) if force else None
        if forced_anchor is not None and visible(forced_anchor.key[0]) and forced_anchor.key not in excluded:
            axis = min(_AXES, key=lambda name: distance(point, _projection(point, forced_anchor, name)))
            projected = _projection(point, forced_anchor, axis)
            if distance(projected, forced_anchor.point) >= minimum_run:
                target = _alignment(projected, (Guide(axis, forced_anchor),))
                if target not in candidates:
                    candidates.append(target)

        joints = []
        for first in previous_guides:
            for second in source_guides:
                if distance(first.origin.point, second.origin.point) < minimum_run:
                    continue
                joint = _intersection(first, second)
                if (joint is not None and distance(joint, point) <= radius and
                        all(distance(joint, guide.origin.point) >= minimum_run for guide in (first, second))):
                    joints.append(_alignment(joint, (first, second)))
        if joints:
            candidates.append(min(joints, key=lambda target: (distance(target.point, point), repr(target.key))))
        return candidates

    def near(self, point, radius):
        x, y = point
        x0, x1, y0, y1 = self._cells((x - radius, y - radius), (x + radius, y + radius))
        if (1 + x1 - x0) * (1 + y1 - y0) > 256:
            return self.records
        records = dict.fromkeys(self.oversized)
        for column in range(x0, x1 + 1):
            for row in range(y0, y1 + 1):
                records.update(dict.fromkeys(self.buckets.get((column, row), ())))
        return records

    def candidates(self, point, radius, evaluate, visible, extra=None, *, accept=None):
        fixed = []
        spans = []
        records = self.near(point, radius)
        if extra is not None:
            records = [*records, *extra.near(point, radius)]
        for record in records:
            if accept is not None and not accept(record):
                continue
            if isinstance(record, Span):
                if not visible(record.piece):
                    continue
                nearest, _ = nearest_on_segment(point, record.start, record.end)
                gap = distance(point, nearest)
                if gap <= radius + 0.1:
                    spans.append((gap, record))
            elif visible(record.key[0]) and distance(point, record.point) <= radius:
                fixed.append(record)

        spans.sort(key=lambda value: value[0])
        best_by_edge = {}
        for _, span in spans:
            best_by_edge.setdefault((span.piece, span.edge), span)
        for edge_key, span in best_by_edge.items():
            nearest = _refine_nearest(evaluate, span, point)
            if distance(point, nearest) <= radius:
                fixed.append(Target(nearest, 'EDGE', edge_key))

        # Local approximation supplies initial parameters. Accept a crossing only
        # when both original edges agree at the refined location.
        intersections = {}
        local_spans = [span for _, span in spans]
        for index, first in enumerate(local_spans):
            for second in local_spans[index + 1:]:
                ab = (first.piece, first.edge)
                cd = (second.piece, second.edge)
                if ab == cd:
                    continue
                crossing = _segment_crossing(first, second)
                if crossing is None:
                    continue
                if all(min(t, 1 - t) <= 1e-8 for t in crossing):
                    continue
                refined = _refine_crossing(evaluate, first, second, *crossing)
                if refined is not None and distance(point, refined) <= radius:
                    pair = tuple(sorted((ab, cd)))
                    key = pair + (round(refined[0], 4), round(refined[1], 4))
                    intersections[key] = Target(refined, 'INTERSECTION', key)
        fixed.extend(intersections.values())
        return fixed


PRIORITY = {'CLOSE': 0, 'POINT': 1, 'INTERSECTION': 2, 'MID': 3, 'EDGE': 4, 'ALIGN': 5}


def sort_targets(targets, point):
    return sorted(targets, key=lambda target: (PRIORITY[target.kind], -len(target.guides),
                                              distance(target.point, point), repr(target.key)))
