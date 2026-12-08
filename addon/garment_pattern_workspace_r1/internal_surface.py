"""Place decorative internal lines on the current material triangles without editing them."""

from collections import OrderedDict
from dataclasses import dataclass
from math import ceil, floor, sqrt

import bpy

from . import live_cloth, mesh_geometry, pins, placement_view


_WEIGHT_EPS = 1e-8
_STEP_EPS = 1e-9
_MAX_PATHS = 96
_scenes = {}


def _weights(point, a, b, c):
    abx, aby = b[0] - a[0], b[1] - a[1]
    acx, acy = c[0] - a[0], c[1] - a[1]
    determinant = abx * acy - aby * acx
    if abs(determinant) < 1e-14:
        return None
    x, y = point[0] - a[0], point[1] - a[1]
    second = (x * acy - y * acx) / determinant
    third = (abx * y - aby * x) / determinant
    return 1. - second - third, second, third


def _clip(before, after):
    """Find the segment interval in a triangle by its affine barycentric coordinates."""
    low, high = 0., 1.
    for first, last in zip(before, after):
        if first < -_WEIGHT_EPS and last < -_WEIGHT_EPS:
            return None
        if first < -_WEIGHT_EPS:
            low = max(low, min(1., first / (first - last)))
        elif last < -_WEIGHT_EPS:
            high = min(high, max(0., first / (first - last)))
    return (low, high) if high - low > _STEP_EPS else None


def _binding(face, weights):
    positive = tuple(max(0., weight) for weight in weights)
    total = sum(positive)
    return face, tuple(weight / total for weight in positive)


def _world(vertices, binding):
    indices, weights = binding
    a, b, c = (vertices[index] for index in indices)
    u, v, w = weights
    return tuple(a[axis] * u + b[axis] * v + c[axis] * w for axis in range(3))


class _Chart:
    """Spatial lookup and lazily cached material bindings, shared across simulated frames."""

    def __init__(self, paper, faces):
        self.paper, self.faces = paper, faces
        self.paths = OrderedDict()
        self.cells = {}
        self.divisions = min(96, max(1, ceil(sqrt(len(faces) / 5.))))
        xs, ys = zip(*paper)
        self.origin = min(xs), min(ys)
        self.scale = tuple(self.divisions / max(max(values) - start, 1e-9)
                           for values, start in zip((xs, ys), self.origin))
        for index, face in enumerate(faces):
            vertices = [paper[i] for i in face]
            bx, by = zip(*vertices)
            for cell in self._cells(min(bx), min(by), max(bx), max(by)):
                self.cells.setdefault(cell, []).append(index)

    def _cells(self, x0, y0, x1, y1):
        def cell(value, axis):
            index = floor((value - self.origin[axis]) * self.scale[axis])
            return min(self.divisions - 1, max(0, index))

        for i in range(cell(x0, 0), cell(x1, 0) + 1):
            for j in range(cell(y0, 1), cell(y1, 1) + 1):
                yield i, j

    def _candidates(self, a, b, pad=1e-7):
        bounds = (min(a[0], b[0]) - pad, min(a[1], b[1]) - pad,
                  max(a[0], b[0]) + pad, max(a[1], b[1]) + pad)
        return sorted({index for cell in self._cells(*bounds) for index in self.cells.get(cell, ())})

    def point(self, xy, piece):
        for index in self._candidates(xy, xy):
            face = self.faces[index]
            weights = _weights(xy, *(self.paper[i] for i in face))
            if weights is not None and min(weights) >= -_WEIGHT_EPS:
                return _binding(face, weights)
        # Nearest-edge fallback applies to curved outer outlines, never across an aperture.
        if piece.get('worked_holes'):
            from . import worked_holes
            if any(worked_holes.inside(xy,worked_holes.polygon(center,angle,length,length))
                   for _,center,angle,length in piece['worked_holes']):
                return None
        # A point on a true curved edge can lie just beyond the display mesh's boundary chord.
        tolerance = mesh_geometry._BOUNDARY_ERROR
        nearby = self._candidates(xy, xy, tolerance)
        if nearby and pins._contains(piece, xy):
            return pins.bind_triangle(xy, self.paper, (self.faces[i] for i in nearby),
                                      boundary_tolerance_mm=tolerance)
        return None

    def _segments(self, start, end):
        intervals = []
        for index in self._candidates(start, end):
            face = self.faces[index]
            corners = [self.paper[i] for i in face]
            before = _weights(start, *corners)
            if before is None:
                continue
            after = _weights(end, *corners)
            interval = _clip(before, after)
            if interval is not None:
                intervals.append((*interval, index, before, after))
        covered = 0.
        for low, high, index, before, after in sorted(intervals):
            # On a shared edge, either adjoining face describes the same segment.
            low = max(covered, low)
            if high - low <= _STEP_EPS:
                continue
            face = self.faces[index]
            left = _binding(face, (a + (b - a) * low for a, b in zip(before, after)))
            right = _binding(face, (a + (b - a) * high for a, b in zip(before, after)))
            yield low, high, left, right
            covered = high

    def path(self, samples):
        if samples in self.paths:
            self.paths.move_to_end(samples)
            return self.paths[samples]
        polylines, current = [], []
        for start, end in zip(samples, samples[1:]):
            if start == end:
                continue
            covered = 0.
            for low, high, left, right in self._segments(start, end):
                if current and low > covered + _STEP_EPS:
                    polylines.append(tuple(current))
                    current = []
                if not current:
                    current.append(left)
                current.append(right)
                covered = high
            if current and covered < 1. - _STEP_EPS:
                polylines.append(tuple(current))
                current = []
        if current:
            polylines.append(tuple(current))
        result = self.paths[samples] = tuple(polylines)
        if len(self.paths) > _MAX_PATHS:
            self.paths.popitem(last=False)
        return result


@dataclass
class _PieceCache:
    shape: object = None
    chart: _Chart | None = None


class _SceneCache:
    def __init__(self):
        self.pieces = {}
        self.document = None


def clear():
    """Discard transient chart bindings at a file load, history replacement or add-on shutdown."""
    _scenes.clear()


def _surface(scene, doc, pid):
    pieces = doc.get('pieces', {})
    scene_id = scene.session_uid
    context = _scenes.get(scene_id)
    if context is None:
        existing = {item.session_uid for item in bpy.data.scenes}
        for stale in _scenes.keys() - existing:
            del _scenes[stale]
        context = _scenes[scene_id] = _SceneCache()
    if context.document is not doc:
        for removed in context.pieces.keys() - pieces.keys():
            del context.pieces[removed]
        context.document = doc
    piece = pieces.get(pid)
    if piece is None:
        return None
    cached = context.pieces.get(pid)
    if cached is None:
        cached = context.pieces[pid] = _PieceCache()
    if live_cloth.state(scene) != live_cloth.IDLE:
        vertices, faces = live_cloth.surfaces(scene).get(pid, ((), ()))
        paper = live_cloth.material_chart(scene, pid)
    else:
        from .canvas import Shape

        if cached.shape is None or cached.shape.piece is not piece:
            cached.shape = Shape(piece, fill=False, previous=cached.shape)
        pose = doc['placements'][pid]
        display = placement_view._surface(scene, pid, cached.shape, pose, False)
        vertices, faces, paper = display.world, display.triangles, display.paper
        piece = pose.get('piece') or piece
    if not len(faces) or len(paper) != len(vertices):
        return None
    chart = cached.chart
    if chart is None or chart.paper is not paper or chart.faces is not faces:
        chart = cached.chart = _Chart(paper, faces)
    return vertices, chart, piece


def point(scene, doc, piece_id, xy):
    """Return a material point in world metres, or None when the cloth does not cover it."""
    found = _surface(scene, doc, piece_id)
    if found is None:
        return None
    vertices, chart, piece = found
    binding = chart.point(xy, piece)
    return _world(vertices, binding) if binding is not None else None


def paths(scene, doc, line):
    """Return separate world-metre polylines, split at chart boundaries and gaps."""
    found = _surface(scene, doc, line['piece'])
    if found is None:
        return ()
    vertices, chart, _ = found
    return tuple(tuple(_world(vertices, bound) for bound in polyline)
                 for edge in line['paths'] for polyline in chart.path(tuple(map(tuple, edge))))
