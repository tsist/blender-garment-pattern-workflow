"""Conforming triangle geometry in the millimetre chart of a pattern piece."""

from collections import defaultdict
from bisect import bisect_left
import math

from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from . import dart_geometry, geometry, worked_holes


_BOUNDARY_ERROR = 0.05
_POINT_BUDGET = 220_000
_SQRT3_OVER_2 = math.sqrt(3) / 2


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _difference(b, a):
    return b[0] - a[0], b[1] - a[1]


def _area2(a, b, c):
    return _cross(_difference(b, a), _difference(c, a))


def _loop_area(points, origin):
    local = [_difference(point, origin) for point in points]
    return math.fsum(_cross(a, b) for a, b in zip(local, local[1:] + local[:1])) * .5


def _budget(count):
    if count > _POINT_BUDGET:
        raise ValueError(f'预计超过 {_POINT_BUDGET:,} 个网格点，请增大粒距')


def _flatten(curve, spacing, tolerance):
    """Use a conservative curve-to-chord error for the entire parameter span."""
    if curve.kind == 'LINE':
        count = max(1, math.ceil(curve.length() / spacing))
        _budget(count)
        return [(i / count, curve.point(i / count)) for i in range(count + 1)]
    if curve.kind == 'ARC':
        step = 4 * math.asin(math.sqrt(min(1.0, tolerance / (2 * curve.radius))))
        count = max(1, math.ceil(abs(curve.sweep) / min(math.pi / 2, step, spacing / curve.radius)))
        _budget(count)
        return [(i / count, curve.point(i / count)) for i in range(count + 1)]

    nodes = [(0., curve.a)]

    def split(control, a, b, depth):
        p0, p1, p2, p3 = control
        chord = math.dist(p0, p3)
        # The finite chord's tolerance capsule is convex. Containing both
        # controls bounds the full Bézier, including symmetric S-curves.
        error = max(geometry._distance_to_segment(p, p0, p3) for p in (p1, p2))
        if chord <= spacing and error <= tolerance:
            _budget(len(nodes))
            nodes.append((b, p3))
            return
        if depth >= 30:
            raise ValueError('曲线精度与粒距无法在可用数值范围内同时满足')
        left, right = geometry._cubic_split(control, .5)
        middle = (a + b) * .5
        split(left, a, middle, depth + 1)
        split(right, middle, b, depth + 1)

    split(curve.control, 0., 1., 0)
    return nodes


class _Segments:
    def __init__(self, loop, cell, *, items=None):
        self.cell = cell
        self.origin = loop[0]
        self.items = list(zip(loop, loop[1:] + loop[:1])) if items is None else items
        self.buckets = defaultdict(list)
        for i, (a, b) in enumerate(self.items):
            for key in self.cells(a, b):
                self.buckets[key].append(i)

    def cells(self, a, b, pad=0.):
        (a, b) = (_difference(p, self.origin) for p in (a, b))
        lo = (math.floor((min(a[k], b[k]) - pad) / self.cell) for k in (0, 1))
        hi = (math.floor((max(a[k], b[k]) + pad) / self.cell) for k in (0, 1))
        x0, y0 = lo
        x1, y1 = hi
        return ((x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1))

    def nearby(self, a, b, pad=0.):
        return {i for key in self.cells(a, b, pad) for i in self.buckets.get(key, ())}


def _narrow_steps(sides, spacing):
    """Find facing parts of the outline that need finer longitudinal sampling."""
    loop = [point for side in sides for _, point in side[:-1]]
    index = _Segments(loop, spacing)
    winding = math.copysign(1., _loop_area(loop, loop[0]))
    reach = spacing * .70
    steps = [spacing] * len(loop)
    widths = [None] * len(loop)
    for i, (a, b) in enumerate(index.items):
        dx, dy = _difference(b, a)
        length = math.hypot(dx, dy)
        if length < spacing * .21:
            continue
        normal = (-winding * dy / length, winding * dx / length)
        start = (a[0] + dx * .5, a[1] + dy * .5)
        end = (start[0] + normal[0] * reach, start[1] + normal[1] * reach)
        opposite, distance = None, reach
        for j in index.nearby(start, end):
            if (j - i) % len(loop) in (0, 1, len(loop) - 1):
                continue
            c, d = index.items[j]
            side = _difference(d, c)
            determinant = _cross(normal, side)
            if abs(determinant) <= 1e-12:
                continue
            offset = _difference(c, start)
            width = _cross(offset, side) / determinant
            along = _cross(offset, normal) / determinant
            if 1e-9 < width < distance and 0. <= along <= 1.:
                opposite, distance = j, width
        if opposite is None or distance >= length * .85:
            continue
        opposite_side = _difference(index.items[opposite][1], index.items[opposite][0])
        if abs(_cross(normal, opposite_side)) < .58 * math.hypot(*opposite_side):
            continue
        step = min(spacing, max(spacing * .24, distance * 1.65))
        for j in (i, opposite):
            steps[j] = min(steps[j], step)
            widths[j] = distance if widths[j] is None else min(widths[j], distance)
    return steps, widths


def _place_marks(curve, edge, side, marks, spacing, tolerance):
    fixed = sorted(marks | {0., 1.})
    parameters = [t for t, _ in side]
    for t in fixed[1:-1]:
        i = bisect_left(parameters, t)
        nearest = min((i-1,i),key=lambda j: abs(parameters[j]-t))
        if abs(parameters[nearest]-t) <= 1e-12 or math.dist(side[nearest][1],curve.point(t)) >= spacing*.10:
            continue
        # An almost-coincident automatic sample would create a sliver or
        # collapse at float32 precision. Flatten each exact authored subcurve.
        samples = [(0.,curve.a)]
        for lo,hi in zip(fixed,fixed[1:]):
            sub = geometry._Curve(curve.point(lo),curve.point(hi),curve.trim(edge,lo,hi))
            local = _flatten(sub,spacing,tolerance)
            samples.extend((lo+(hi-lo)*s,point) for s,point in local[1:-1])
            samples.append((hi,curve.point(hi)))
        return samples
    retained = []
    for t, point in side:
        i = bisect_left(fixed,t)
        if any(abs(t-s) <= 1e-12 for s in fixed[max(0,i-1):i+1]):
            continue
        retained.append((t,point))
    return sorted([*retained,*((t,curve.point(t)) for t in fixed)])


def _mark_boundary(piece, curves, spacing, tolerance, marks):
    sides = []
    total = 0
    for i, curve in enumerate(curves):
        try:
            side = _flatten(curve, spacing, tolerance)
            if i in marks:
                side = _place_marks(curve, piece['edges'][i], side, marks[i], spacing, tolerance)
        except ValueError as error:
            raise ValueError(f'边 {piece["edges"][i]["id"]}：{error}') from error
        sides.append(side)
        total += len(side) - 1
        _budget(total)
    steps, widths = _narrow_steps(sides, spacing)
    offset = 0
    result, info = [], []
    for curve, side in zip(curves, sides):
        refined = [side[0]]
        for (t0, p0), (t1, p1) in zip(side, side[1:]):
            step, width = steps[offset], widths[offset]
            cut = max(1, math.ceil(math.dist(p0, p1) / step - 1e-12))
            if width is not None and curve.kind != 'LINE':
                # For locally facing curves also tighten the deflection. Splitting
                # exact source subcurves preserves authored endpoints and parameters.
                local_tolerance = min(tolerance, width * .16)
                if curve.kind == 'ARC':
                    angle = 4 * math.asin(math.sqrt(min(1., local_tolerance / (2 * curve.radius))))
                    cut = max(cut, math.ceil((t1 - t0) * abs(curve.sweep) / angle))
                else:
                    control = geometry._cubic_split(curve.control, t1)[0]
                    control = geometry._cubic_split(control, t0 / t1)[1] if t0 else control
                    exact = geometry._Curve(p0, p1, {'kind':'CUBIC', 'c1':control[1], 'c2':control[2]})
                    refined.extend((t0 + (t1 - t0) * t, point)
                                   for t, point in _flatten(exact, step, local_tolerance)[1:-1])
                    refined.append((t1, p1))
                    offset += 1
                    continue
            for j in range(1, cut):
                t = t0 + (t1 - t0) * j / cut
                refined.append((t, curve.point(t)))
            refined.append((t1, p1))
            offset += 1
        ids = list(range(len(result), len(result) + len(refined)))
        result.extend(point for _, point in refined[:-1])
        info.append(list(zip(ids, (t for t, _ in refined))))
        _budget(len(result))
    # The last sample of each edge is precisely the first sample of the next.
    info[-1][-1] = (0, 1.)
    narrow = sum(value is not None for value in widths)
    return result, info, narrow


def _short_edge_support(index, winding, spacing):
    """Place a row of interior points near short boundary chords."""
    # These bounds keep the transition to the regular grid gradual, while
    # preventing very fine curve samples from dictating the interior spacing.
    minimum, reach = spacing * .30, spacing * .35
    support = defaultdict(list)
    for i, (a, b) in enumerate(index.items):
        dx, dy = _difference(b, a)
        length = math.hypot(dx, dy)
        if not 0. < length < reach:
            continue
        scale = max(length, minimum)
        midpoint = (a[0] + dx * .5, a[1] + dy * .5)
        height = scale * .84 * winding / length
        point = (midpoint[0] - dy * height, midpoint[1] + dx * height)
        cells = list(index.cells(midpoint, point, scale * .55))
        neighbors = {j for cell in cells for j in index.buckets.get(cell, ())}
        if any(geometry._distance_to_segment(point, *index.items[j]) < scale * .55
               or (i != j and geometry._segments_contact(midpoint, point, *index.items[j]))
               for j in neighbors):
            continue
        if any(math.dist(point, existing) < max(scale, previous) * .70
               for cell in index.cells(point, point, reach)
               for existing, previous in support.get(cell, ())):
            continue
        support[next(index.cells(point, point))].append((point, scale))
    return support


def _grid(loop, spacing, signed_area):
    index = _Segments(loop, spacing)
    support = _short_edge_support(index, math.copysign(1., signed_area), spacing)
    step_y = spacing * _SQRT3_OVER_2
    min_x, min_y = (min(p[k] for p in loop) for k in (0, 1))
    max_y = max(p[1] for p in loop)
    _budget(math.ceil((max_y - min_y) / step_y))
    inset = spacing * .32
    crossings = sorted((min(a[1], b[1]), max(a[1], b[1]), a, b) for a, b in index.items if a[1] != b[1])
    active = []
    placed = [point for group in support.values() for point, _ in group]
    pointer = 0
    for row in range(math.ceil((max_y - min_y) / step_y)):
        y = min_y + step_y * (row + .5)
        active = [record for record in active if y < record[1]]
        while pointer < len(crossings) and crossings[pointer][0] <= y:
            record = crossings[pointer]
            if y < record[1]:
                active.append(record)
            pointer += 1
        x_values = sorted(a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) for _, _, a, b in active)
        if len(x_values) % 2:
            raise ValueError('净样边界采样无法得到配对的内部区间')
        row_x = min_x + spacing * (.27 + .5 * (row % 2))
        for lo, hi in zip(x_values[::2], x_values[1::2]):
            if hi - lo <= 2 * inset:
                continue
            first, last = math.ceil((lo + inset - row_x) / spacing), math.floor((hi - inset - row_x) / spacing)
            _budget(len(loop) + len(placed) + max(0, last - first + 1))
            for column in range(first, last + 1):
                point = (row_x + column * spacing, y)
                if support and any(math.dist(point, existing) < max(spacing * .30, scale * .95)
                                   for cell in index.cells(point, point, spacing * .35)
                                   for existing, scale in support.get(cell, ())):
                    continue
                if all(geometry._distance_to_segment(point, *index.items[i]) >= inset
                       for i in index.nearby(point, point, inset)):
                    placed.append(point)
    return placed


class _CDTError(ValueError):
    pass


def _triangulate(coords, n_boundary, origin, signed_area, spacing, constraints, holes=()):
    loop = list(range(n_boundary))
    if signed_area < 0:
        loop.reverse()
    # Blender accepts float32 vectors. Move the chart to a nearby origin and
    # restore exact input coordinates with CDT's original vertex indices.
    vertices = [Vector(_difference(p, origin)) for p in coords]
    if len(set(map(tuple, vertices))) != len(coords):
        raise _CDTError('粒距或窄部接近 Blender 三角剖分的坐标分辨率，请检查贴合边界')
    _, _, triangles, provenance, _, face_sources = delaunay_2d_cdt(
        vertices, constraints, [loop, *holes], 1, max(1e-9, min(1e-6, spacing * 1e-7)))
    if holes:
        fabric = [(tri, src) for tri, src in zip(triangles, face_sources) if len(src)==1 and 0 in src]
        triangles = [tri for tri, _ in fabric]
        face_sources = [src for _, src in fabric]
    if not triangles:
        raise _CDTError('净样采样未生成内侧三角面')
    used = {vertex for face in triangles for vertex in face}
    identity = {}
    for vertex in used:
        sources = provenance[vertex]
        if len(sources) != 1:
            raise _CDTError('净样采样边或点在三角剖分中发生交叉或合并')
        identity[vertex] = sources[0]
    if (set(identity.values()) != set(range(len(coords))) or len(identity) != len(coords)
            or not all(0 in sources for sources in face_sources)):
        raise _CDTError('净样采样出现未使用的顶点或外侧三角面')
    result = []
    for triangle in triangles:
        a, b, c = (identity[value] for value in triangle)
        orientation = _area2(coords[a], coords[b], coords[c])
        result.append((a, b, c) if orientation > 0 else (a, c, b))
    return result


def _edge(a, b):
    return (a, b) if a < b else (b, a)


def _refine(coords, triangles, outline, spacing):
    maximum = spacing * 1.50
    fan_limit = spacing * .88
    cotangent = 1 / math.tan(math.radians(15))
    requested = set()
    for a, b, c in triangles:
        edges = (_edge(a, b), _edge(b, c), _edge(c, a))
        by_length = sorted((math.dist(coords[u], coords[v]), (u, v)) for u, v in edges)
        longest, edge = by_length[-1]
        if edge in outline:
            continue
        if longest > maximum:
            requested.add(edge)
        elif longest > fan_limit:
            shortest, middle = (item[0] for item in by_length[:2])
            dot = (middle ** 2 + longest ** 2 - shortest ** 2) / 2
            if dot > _area2(coords[a], coords[b], coords[c]) * cotangent:
                requested.add(edge)
    return [tuple((u + v) * .5 for u, v in zip(coords[a], coords[b])) for a, b in sorted(requested)]


def _quality(coords, triangles, outline, expected_area, hole_count=0):
    edges, direction, seen = defaultdict(int), defaultdict(int), set()
    area_sum = []
    longest, min_angle, skinny = 0., math.pi, 0
    for a, b, c in triangles:
        key = tuple(sorted((a, b, c)))
        if key in seen:
            raise _CDTError('生成结果含重复三角面')
        seen.add(key)
        sides = [_edge(a, b), _edge(b, c), _edge(c, a)]
        lengths = sorted(math.dist(coords[x], coords[y]) for x, y in sides)
        doubled = _area2(coords[a], coords[b], coords[c])
        if doubled <= max(1e-13, lengths[-1] ** 2 * 1e-13):
            raise _CDTError('生成结果含数值退化三角面，请调整极细部位或增大粒距')
        area_sum.append(doubled * .5)
        angle = math.atan2(doubled, (lengths[1] ** 2 + lengths[2] ** 2 - lengths[0] ** 2) / 2)
        min_angle = min(min_angle, angle)
        skinny += angle < math.pi / 12
        longest = max(longest, lengths[-1])
        for u, v in ((a,b),(b,c),(c,a)):
            edge = _edge(u, v)
            edges[edge] += 1
            direction[edge] += 1 if u < v else -1
    # Outer contour and slot loops each bound one face. Interior edges bound two.
    if ({key for key, count in edges.items() if count == 1} != outline
            or any(count > 2 or (count == 2 and direction[key]) for key, count in edges.items())
            or len(coords) - len(edges) + len(triangles) != 1-hole_count):
        raise _CDTError('生成结果未形成单一连通网格或边界未能与净样一一对应')
    area = math.fsum(area_sum)
    if not math.isclose(area, abs(expected_area), rel_tol=1e-9, abs_tol=1e-8):
        raise _CDTError('生成结果面积与离散净样不相符')
    return {'vertex_count': len(coords), 'triangle_count': len(triangles), 'boundary_vertex_count': len(outline),
            'mesh_area_mm2': area, 'max_edge_mm': longest, 'min_angle_deg': math.degrees(min_angle),
            'angles_below_15_deg': skinny}


def _source_area(curves, origin):
    # Three-point Gauss quadrature integrates the cubic cross derivative exactly.
    nodes = ((.5 - math.sqrt(.6) / 2, 5 / 18), (.5, 4 / 9), (.5 + math.sqrt(.6) / 2, 5 / 18))
    terms = []
    for curve in curves:
        if curve.kind == 'ARC':
            terms.append(_cross(_difference(curve.center, origin), _difference(curve.b, curve.a))
                         + curve.radius ** 2 * curve.sweep)
        elif curve.kind == 'LINE':
            terms.append(_cross(_difference(curve.a, origin), _difference(curve.b, origin)))
        else:
            terms.extend(w * _cross(_difference(curve.point(t), origin), curve.velocity(t)) for t, w in nodes)
    return math.fsum(terms) * .5


def _dart_constraints(darts, coords, provenance, spacing):
    indices = [{t: index for index, t in side} for side in provenance]
    constraints, stations = [], {}
    for identity, dart in darts.items():
        tip = dart['tip']
        count = max(1, math.ceil(max(dart['leg_a_mm'], dart['leg_b_mm'],
                                     math.dist(tip, dart['center'])) / spacing))
        _budget(len(coords) + count * 3)
        shared_tip = len(coords)
        coords.append(tip)
        rows = {}
        for key, (edge_index, parameter) in dart['boundary_refs'].items():
            mouth_index = indices[edge_index][parameter]
            mouth = coords[mouth_index]
            row = [shared_tip]
            for i in range(1, count):
                row.append(len(coords))
                coords.append(geometry._mix(tip, mouth, i / count))
            row.append(mouth_index)
            constraints.extend(zip(row, row[1:]))
            rows[key] = row
        stations[identity] = rows
    return constraints, stations


def _pleat_constraints(piece, coords, provenance, spacing):
    edge_indices = {e['id']: {t: v for v, t in side} for e, side in zip(piece['edges'], provenance)}
    constraints, stations = [], {}
    for identity, guide in piece.get('pleat_guides', {}).items():
        units = []
        record = piece.get('pleats', {}).get(identity, {})
        for unit in guide['units']:
            lengths = [math.dist(a, b) for a, b in unit['lines']]
            length = lengths[0]
            count = max(1, math.ceil(max(lengths) / spacing))
            _budget(len(coords) + len(lengths)*(count+2))
            fixed = {0., 1.}
            for key, from_end in (('stitch_start_mm', False), ('stitch_end_mm', True)):
                mm = record.get(key, 0.)
                if mm > length + 1e-6:
                    raise ValueError(f'褶裥 {identity} 纵向固定长度超出褶线。')
                if 1e-6 < mm < length-1e-6:
                    t = 1.-mm/length if from_end else mm/length
                    if all(abs(other-t)*length > 1e-6 for other in fixed):
                        fixed.add(t)
            ts = [0.]
            for lo, hi in zip(sorted(fixed), sorted(fixed)[1:]):
                steps = max(1, math.ceil((hi-lo)*max(lengths)/spacing-1e-10))
                ts.extend(lo+(hi-lo)*i/steps for i in range(1,steps))
                ts.append(hi)
            rows = []
            for (a,b), (start,end) in zip(unit['lines'], unit['refs']):
                row = [edge_indices[start[0]][start[1]]]
                for t in ts[1:-1]:
                    row.append(len(coords))
                    coords.append(geometry._mix(a,b,t))
                row.append(edge_indices[end[0]][end[1]])
                constraints.extend(zip(row, row[1:]))
                rows.append(row)
            units.append(dict(rows=rows, t=ts, offsets_mm=unit['offsets_mm'],
                              hinges=unit['hinges'], center_row=unit['center_row']))
        stations[identity] = {'units': units}
    return constraints, stations


def _build(piece, curves, spacing, tolerance, darts):
    marks = defaultdict(set)
    for dart in darts.values():
        for i, t in dart['boundary_refs'].values():
            marks[i].add(t)
    if piece.get('pleat_guides'):
        indices = {e['id']: i for i,e in enumerate(piece['edges'])}
        for guide in piece['pleat_guides'].values():
            for unit in guide['units']:
                for pair in unit['refs']:
                    for eid,t in pair:
                        marks[indices[eid]].add(t)
    boundary, provenance, narrow = _mark_boundary(piece, curves, spacing, tolerance, marks)
    origin = tuple((min(p[k] for p in boundary) + max(p[k] for p in boundary)) * .5 for k in (0, 1))
    signed_area = _loop_area(boundary, origin)
    if abs(signed_area) <= 1e-12:
        raise _CDTError('净样采样面积为零')
    n = len(boundary)
    outline = {_edge(i, (i + 1) % n) for i in range(n)}
    grid = _grid(boundary, spacing, signed_area)
    coords = list(boundary)
    constraints, stations = _dart_constraints(darts, coords, provenance, spacing) if darts else ([], {})
    pleat_constraints, pleat_stations = _pleat_constraints(piece, coords, provenance, spacing) if piece.get('pleat_guides') else ([], {})
    constraints.extend(pleat_constraints)
    if constraints:
        index = _Segments(boundary, spacing, items=[(coords[a], coords[b]) for a, b in constraints])
        clearance = spacing * .28
        grid = [p for p in grid if all(geometry._distance_to_segment(p, *index.items[i]) >= clearance
                                       for i in index.nearby(p, p, clearance))]
    holes = []
    polygons = []
    for key, center, angle, length in piece.get('worked_holes', ()):
        _budget(len(coords)+2*math.ceil(length/spacing)+16)
        poly = worked_holes.polygon(center, angle, length, spacing)
        segments = list(zip(poly, poly[1:]+poly[:1]))
        existing = [(coords[i],coords[j]) for i,j in outline] + [(coords[i],coords[j]) for i,j in constraints]
        from . import pins
        if (not all(pins._contains(piece,v) for v in poly)
                or any(geometry._segments_contact(a,b,c,d) for a,b in segments for c,d in existing)
                or any(worked_holes.inside(center,old) or worked_holes.inside(old[0],poly) for old in polygons)):
            raise ValueError(f'锁眼 {key} 的开口须完整位于净样内，并避开其他开口和受约束线。')
        grid = [v for v in grid if not worked_holes.inside(v,poly) and
                min(geometry._distance_to_segment(v,a,b) for a,b in segments)>min(spacing*.19,length*.08)]
        indices = list(range(len(coords),len(coords)+len(poly)))
        holes.append(indices)
        polygons.append(poly)
        outline.update(_edge(i,j) for i,j in zip(indices,indices[1:]+indices[:1]))
        coords.extend(poly)
    coords.extend(grid)
    _budget(len(coords))
    protected = outline | {_edge(a, b) for a, b in constraints}
    for attempt in range(4):
        triangles = _triangulate(coords, n, origin, signed_area, spacing, constraints, holes)
        extra = _refine(coords, triangles, protected, spacing)
        if not extra or attempt == 3:
            break
        _budget(len(coords) + len(extra))
        coords.extend(extra)
    quality = _quality(coords, triangles, outline, abs(signed_area)-sum(_loop_area(poly, origin) for poly in polygons), len(holes))
    if constraints:
        present = {_edge(face[i], face[(i+1) % 3]) for face in triangles for i in range(3)}
        if not protected <= present or any(_edge(a, b) in outline for a, b in constraints):
            raise _CDTError('省腿与折中线须完整嵌在连续布料内，并且每段两侧均有面')
    record = [(index, edge['id'], t) for edge, side in zip(piece['edges'], provenance) for index, t in side]
    points = {point['id']: side[0][0] for point, side in zip(piece['points'], provenance)}
    source_area = abs(_source_area(curves, origin))-sum(_loop_area(poly, origin) for poly in polygons)
    quality.update(spacing_mm=spacing, boundary_tolerance_mm=tolerance, source_area_mm2=source_area,
                   boundary_area_error_mm2=abs(quality['mesh_area_mm2'] - source_area),
                   narrow_boundary_spans=narrow, refinement_passes=attempt)
    surface = {'xy': coords, 'faces': triangles, 'boundary': record, 'points': points, 'metrics': quality}
    if pleat_stations:
        surface['pleat_stations'] = pleat_stations
    if stations:
        surface['dart_stations'] = stations
    return surface


def build(piece, spacing_mm):
    """Return paper XY triangles and exact, ordered source-boundary references."""
    if isinstance(spacing_mm, bool):
        raise ValueError('网格粒距须为有限正数，单位 mm')
    try:
        spacing = float(spacing_mm)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('网格粒距须为有限正数，单位 mm') from error
    if not math.isfinite(spacing) or spacing <= 0.:
        raise ValueError('网格粒距须为有限正数，单位 mm')
    geometry.validate(piece)
    darts = dart_geometry.resolve_all(piece)
    curves = [geometry._curve(piece, index) for index in range(len(piece['edges']))]
    for curve in curves:
        if math.dist(curve.a, curve.b) / _POINT_BUDGET > spacing:
            _budget(_POINT_BUDGET + 1)
    tolerance = min(_BOUNDARY_ERROR, spacing * .05)
    try:
        return _build(piece, curves, spacing, tolerance, darts)
    except _CDTError:
        if all(curve.kind == 'LINE' for curve in curves):
            raise
        # Adjacent narrow curves can be valid even if the first polygonal
        # approximation crosses. Retry once at a smaller bounded deflection.
        return _build(piece, curves, spacing, tolerance / 8, darts)
