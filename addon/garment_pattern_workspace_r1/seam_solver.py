"""Bind directed sewing stations to the existing boundary of each cloth mesh."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
import json
import math

from . import geometry, piece_mesh


class SeamSolverError(ValueError):
    pass


@dataclass(frozen=True)
class _Segment:
    edge: str
    curve: object
    start: float
    end: float
    distance: float
    length: float
    direction: int
    offset: float

    def parameter(self, distance):
        if distance <= 0:
            return self.start
        if distance >= self.length:
            return self.end
        return geometry._parameter_at_distance(self.curve, self.distance + self.direction * distance)

    def fraction(self, parameter, total):
        distance = self.curve.length(0, parameter) - self.distance
        return (self.offset + self.direction * distance) / total


@dataclass(frozen=True)
class SidePath:
    piece_id: str
    segments: tuple
    length: float

    def location(self, fraction):
        distance = self.length * min(1.0, max(0.0, fraction))
        for segment in self.segments:
            if distance <= segment.offset + segment.length:
                return segment.edge, segment.parameter(distance - segment.offset)
        final = self.segments[-1]
        return final.edge, final.end

    def knots(self, boundary):
        for segment in self.segments:
            lo, hi = sorted((segment.start, segment.end))
            yield segment.offset / self.length
            yield (segment.offset + segment.length) / self.length
            for t, _ in boundary[segment.edge]:
                if lo < t < hi:
                    yield segment.fraction(t, self.length)


@dataclass(frozen=True)
class Lane:
    seam_id: str
    a: str
    b: str
    pairs: tuple
    bindings: tuple = ()


def station_pairs(lane):
    """Return ordered pairs of global (left vertex, right vertex, right weight) supports."""
    if lane.bindings:
        return lane.bindings
    return tuple(((a, a, 0.), (b, b, 0.)) for a, b in lane.pairs)


@dataclass(frozen=True)
class Group:
    """A connected simulation mesh and its index ranges for original cut pieces."""

    pieces: tuple
    points: tuple
    triangles: tuple
    stitches: tuple
    lanes: tuple = ()
    darts: tuple = ()
    pleats: tuple = ()
    fasteners: tuple = ()

    @property
    def has_sewing(self):
        return bool(self.stitches) or any(a != b for lane in self.lanes for a, b in station_pairs(lane))


def side_path(document, side):
    from . import seams

    piece_id = side.get('piece', side.get('piece_id'))
    piece = document['pieces'][piece_id]
    by_id = {edge['id']: index for index, edge in enumerate(piece['edges'])}
    offset = 0.0
    segments = []
    for edge, start, end in seams.resolved_side(document, side):
        curve = geometry._curve(piece, by_id[edge])
        start_mm, end_mm = curve.length(0, start), curve.length(0, end)
        length = abs(end_mm - start_mm)
        if length <= 1e-7:
            continue
        segments.append(_Segment(edge, curve, start, end, start_mm, length, 1 if end > start else -1, offset))
        offset += length
    if not segments:
        raise SeamSolverError('配缝段没有可求解长度。')
    return SidePath(piece_id, tuple(segments), offset)


def boundary_for(obj):
    edges = defaultdict(list)
    for index, edge, parameter in json.loads(obj.data[piece_mesh.BOUNDARY_MAP]):
        edges[edge].append((parameter, index))
    return {edge: tuple(sorted(vertices)) for edge, vertices in edges.items()}


def _neighbors(coordinates, parameter):
    index = bisect_left(coordinates, (parameter, -1))
    if index == 0:
        return coordinates[0], coordinates[0]
    if index == len(coordinates):
        return coordinates[-1], coordinates[-1]
    return coordinates[index - 1], coordinates[index]


def _mix(left, right, weight):
    return tuple(a + weight * (b - a) for a, b in zip(left, right))


def bind_path(path, fraction, boundary):
    """Bind a chart fraction to two adjacent native vertices and a fixed weight."""
    edge, parameter = path.location(fraction)
    (left, a), (right, b) = _neighbors(boundary[edge], parameter)
    if a == b or abs(parameter - left) <= 1e-10:
        return a, a, 0.
    if abs(parameter - right) <= 1e-10:
        return b, b, 0.
    return a, b, (parameter - left) / (right - left)


def sample_binding(binding, coords):
    a, b, weight = binding
    return coords[a] if a == b else _mix(coords[a], coords[b], weight)


class _Patch:
    def __init__(self, obj, points, triangles, chart=None):
        self.source_boundary = boundary_for(obj)
        self.new_boundary = {edge: list(vertices) for edge, vertices in self.source_boundary.items()}
        self.points = list(points)
        self.chart = list(chart) if chart is not None else None
        self.triangles = triangles
        self.splits = defaultdict(list)

    def node(self, edge, parameter):
        current = self.new_boundary[edge]
        for t, index in _neighbors(current, parameter):
            if abs(t - parameter) < 1e-7:
                return index
        (left, a), (right, b) = _neighbors(self.source_boundary[edge], parameter)
        if a == b:
            return a
        weight = (parameter - left) / (right - left)
        lo, hi = sorted((a, b))
        index = len(self.points)
        self.points.append(_mix(self.points[a], self.points[b], weight))
        if self.chart is not None:
            self.chart.append(_mix(self.chart[a], self.chart[b], weight))
        current.insert(bisect_left(current, (parameter, -1)), (parameter, index))
        self.splits[lo, hi].append((weight if a == lo else 1.0 - weight, index))
        return index

    def _inside_edge(self, left, right):
        lo, hi = sorted((left, right))
        points = sorted(self.splits.get((lo, hi), ()), reverse=left != lo)
        return [index for _, index in points]

    def finish(self):
        found = set()
        triangles = []
        for face in self.triangles:
            edges = [(a, b, c, self._inside_edge(a, b)) for a, b, c in zip(face, (*face[1:], face[0]),
                                                                          (face[-1], *face[:-1]))]
            splits = [(a, b, c, interior) for a, b, c, interior in edges if interior]
            found.update(tuple(sorted((a, b))) for a, b, _, _ in splits)
            if not splits:
                triangles.append(face)
            elif len(splits) == 1:
                a, b, c, interior = splits[0]
                ring = [a, *interior, b]
                triangles.extend((p, q, c) for p, q in zip(ring, ring[1:]))
            else:
                ring = [index for a, _, _, interior in edges for index in (a, *interior)]
                center = len(self.points)
                self.points.append(tuple(sum(axis) / 3 for axis in zip(*(self.points[index] for index in face))))
                if self.chart is not None:
                    self.chart.append(tuple(sum(axis) / 3 for axis in zip(*(self.chart[index] for index in face))))
                triangles.extend((a, b, center) for a, b in zip(ring, (*ring[1:], ring[0])))
        if len(found) != len(self.splits):
            raise SeamSolverError('找不到配缝点所在的原生网格边，请刷新裁片网格。')
        return tuple(self.points), tuple(triangles)


def _source_boundary(patches, piece):
    record = patches[piece]
    return getattr(record, 'source_boundary', record)


def _fractions(first, second, patches, spacing):
    length = max(first.length, second.length)
    knots = [*first.knots(_source_boundary(patches, first.piece_id)),
             *second.knots(_source_boundary(patches, second.piece_id))]
    count = max(1, math.ceil(length / max(2.5, spacing * .72)))
    if count > 16000:
        raise SeamSolverError('单条缝边超过预览采样容量，请检查纸样尺寸。')
    knots.extend(index / count for index in range(count + 1))
    result = [0.0]
    threshold = min(.0005 / length, 1e-4)
    for fraction in sorted(knots):
        if fraction > result[-1] + threshold and fraction < 1 - threshold:
            result.append(fraction)
    return (*result, 1.0)


def pairing(document, seam_id):
    """Return confirmed ordered notch station fractions for the active seam."""
    plan = document.get('notch_plans', {}).get(seam_id)
    if not plan or not plan.get('enabled'):
        return ()
    if not plan.get('valid'):
        raise SeamSolverError(plan.get('message') or '剪口对应已失效，请修复后再开始配缝。')
    stations = tuple(tuple(row) for row in plan['stations'])
    if (not stations or stations[0] != (0., 0.) or stations[-1] != (1., 1.) or
            any(not (a0 < a1 and b0 < b1) for (a0, b0), (a1, b1) in zip(stations, stations[1:]))):
        raise SeamSolverError('剪口对位区间不连续或次序交叉，请检查剪口对应。')
    return stations


def mapped_fraction(stations, fraction):
    """Map distance along seam A to its paired distance along seam B."""
    if not stations or fraction <= 0. or fraction >= 1.:
        return fraction
    index = bisect_left(stations, (fraction, 0.))
    (a0, b0), (a1, b1) = stations[index - 1:index + 1]
    if fraction == a1:
        return b1
    return b0 + (fraction - a0) * (b1 - b0) / (a1 - a0)


def _paired_fractions(first, second, patches, spacing, stations):
    if not stations:
        for fraction in _fractions(first, second, patches, spacing):
            yield fraction, fraction
        return
    a_knots = sorted(first.knots(_source_boundary(patches, first.piece_id)))
    b_knots = sorted(second.knots(_source_boundary(patches, second.piece_id)))
    yield stations[0]
    budget = 16000
    for (a0, b0), (a1, b1) in zip(stations, stations[1:]):
        da, db = a1 - a0, b1 - b0
        length = max(first.length * da, second.length * db)
        count = max(1, math.ceil(length / max(2.5, spacing * .72)))
        budget -= count
        if budget < 0:
            raise SeamSolverError('分段缝边超过预览采样容量，请检查纸样尺寸。')
        a_inside = a_knots[bisect_right(a_knots, a0):bisect_left(a_knots, a1)]
        b_inside = b_knots[bisect_right(b_knots, b0):bisect_left(b_knots, b1)]
        knots = [(knot - a0) / da for knot in a_inside]
        knots.extend((knot - b0) / db for knot in b_inside)
        knots.extend(index / count for index in range(1, count))
        threshold, previous = min(.0005 / length, 1e-4), 0.
        for fraction in sorted(knots):
            if previous + threshold < fraction < 1. - threshold:
                yield a0 + fraction * da, b0 + fraction * db
                previous = fraction
        yield a1, b1


def _groups(initial, stitches, lanes, darts=(), pleats=(), fasteners=()):
    adjacent = defaultdict(set)
    for pair in fasteners:
        a,b = pair.button.piece,pair.hole.piece
        adjacent[a].add(b)
        adjacent[b].add(a)
    lanes = tuple(lane if isinstance(lane, Lane) else Lane(*lane) for lane in lanes)
    for lane in lanes:
        adjacent[lane.a].add(lane.b)
        adjacent[lane.b].add(lane.a)
    for a, _, b, _ in stitches:
        adjacent[a].add(b)
        adjacent[b].add(a)
    remaining = set(initial)
    for start in initial:
        if start not in remaining:
            continue
        connected = {start}
        queue = [start]
        for node in queue:
            next_nodes = adjacent[node] - connected
            queue.extend(next_nodes)
            connected.update(next_nodes)
        remaining.difference_update(connected)
        points, faces, pieces, offsets = [], [], [], {}
        for pid, (coordinates, triangles) in initial.items():
            if pid in connected:
                offset = offsets[pid] = len(points)
                pieces.append((pid, offset, len(coordinates)))
                points.extend(coordinates)
                faces.extend(tuple(index + offset for index in face) for face in triangles)
        edges = {tuple(sorted((offsets[a] + va, offsets[b] + vb))) for a, va, b, vb in stitches if a in connected}
        tracks = []
        for lane in lanes:
            if lane.a not in connected:
                continue
            a, b = offsets[lane.a], offsets[lane.b]
            pairs = tuple((i + a, j + b) for i, j in lane.pairs)
            bindings = tuple(((i + a, j + a, wa), (k + b, l + b, wb))
                             for (i, j, wa), (k, l, wb) in lane.bindings)
            tracks.append(Lane(lane.seam_id, lane.a, lane.b, pairs, bindings))
        folds = tuple(d.shifted(offsets[d.piece]) for d in darts if d.piece in connected)
        hinges = tuple(p.shifted(offsets[p.piece]) for p in pleats if p.piece in connected)
        buttons = tuple(pair.shifted(offsets) for pair in fasteners if pair.button.piece in connected)
        yield Group(tuple(pieces), tuple(points), tuple(faces), tuple(sorted(edges)), tuple(tracks), folds, hinges, buttons)


def build(document, sources, initial, enabled, spacings, *, pin_charts=None, darts=(), pleats=(), fasteners=()):
    """Assemble stations and folds without changing native points, triangles or material charts."""
    boundary = {pid: boundary_for(obj) for pid, obj in sources.items()}
    paths, stitches, lanes = {}, [], []
    for seam in sorted(enabled, key=lambda seam: seam['id']):
        sid = seam['id']
        sides = paths[sid] = {key: side_path(document, seam[key]) for key in ('a', 'b')}
        stations = pairing(document, sid)
        if stations:
            sides['stations'] = stations
        first, second = sides['a'], sides['b']
        p, q = first.piece_id, second.piece_id
        spacing = min(spacings[p], spacings[q])
        bindings = tuple((bind_path(first, fa, boundary[p]), bind_path(second, fb, boundary[q]))
                         for fa, fb in _paired_fractions(first, second, boundary, spacing, stations))
        lanes.append(Lane(sid, p, q, (), bindings))
    for dart in darts:
        stitches.extend((dart.piece, a, dart.piece, b) for a, b, *_ in dart.rows)
    native = {pid: initial[pid] for pid in sorted(initial)}
    if pleats:
        pleats = tuple(p.bind(pin_charts[p.piece], native[p.piece][1]) for p in pleats)
    groups = tuple(_groups(native, stitches, lanes, darts, pleats, fasteners))
    if not pleats and not fasteners and not any(group.has_sewing for group in groups):
        raise SeamSolverError('已启用的配缝没有有效连接点。')
    return native, groups, boundary, paths
