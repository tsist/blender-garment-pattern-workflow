"""Paper-space perpendicular alignment of local seam endpoints."""

from dataclasses import dataclass
import math

from . import geometry, seams


_PARALLEL_EPS = 1e-9
_BOUNDS_EPS_MM = 1e-7
_SAME_ENDPOINT_MM = .001


@dataclass(frozen=True, slots=True)
class Alignment:
    mm: float
    source_piece: str
    source_xy: tuple[float, float] | None
    target_piece: str
    target_edge: str
    target_xy: tuple[float, float]
    source_end: str | None
    label: str
    distance_px: float
    kind: str
    anchor_xy: tuple[float, float] | None


def _direction(start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if not math.isfinite(length) or length <= _BOUNDS_EPS_MM:
        return None
    return dx / length, dy / length


def _parallel(a, b):
    return abs(a[0] * b[1] - a[1] * b[0]) <= _PARALLEL_EPS


def _source_line(document, side, piece):
    indices = {edge['id']: index for index, edge in enumerate(piece['edges']) if edge['kind'] == 'LINE'}
    try:
        spans = seams.resolved_side(document, side)
    except ValueError:
        return None
    if not spans or any(edge not in indices for edge, _, _ in spans):
        return None
    segments = [(geometry.point_at(piece, indices[edge], start), geometry.point_at(piece, indices[edge], end))
                for edge, start, end in spans]
    first, last = segments[0][0], segments[-1][1]
    axis = _direction(first, last)
    if axis is None:
        return None
    for start, end in segments:
        direction = _direction(start, end)
        if direction is None or not _parallel(axis, direction) or sum(a * b for a, b in zip(axis, direction)) <= 0.:
            return None
    return first, last, axis, {edge for edge, _, _ in spans}


def _point_on_line(start, end, axis, length, mm):
    if mm == 0.:
        return start
    if mm == length:
        return end
    return start[0] + mm * axis[0], start[1] + mm * axis[1]


def snap(document, a, b_piece, b_edge, pixel, project, *, anchor_mm=None, radius_px=12.0):
    """Find a perpendicular foot or a same-length second point on a parallel B edge.

    The perpendicular is measured on the paper desk, including the layout
    offsets of both pieces. ``project(piece_id, local_xy)`` controls only the
    screen-pixel capture radius. The accepted distance is reported from the
    original B edge start, independent of either side's chosen direction.
    """
    if not math.isfinite(radius_px) or radius_px <= 0.:
        raise ValueError('配缝吸附半径须为有限正数。')
    pieces = document['pieces']
    source_piece = a['piece']
    source, target = pieces.get(source_piece), pieces.get(b_piece)
    if source is None or target is None:
        return None
    index = next((i for i, edge in enumerate(target['edges']) if edge['id'] == b_edge and edge['kind'] == 'LINE'), None)
    if index is None:
        return None
    start, end = (geometry.point_at(target, index, t) for t in (0., 1.))
    axis = _direction(start, end)
    source_line = _source_line(document, a, source)
    if axis is None or source_line is None:
        return None
    first, last, source_axis, source_edges = source_line
    if not _parallel(axis, source_axis) or (source_piece == b_piece and (a['edge'] == b_edge or b_edge in source_edges)):
        return None
    source_layout, target_layout = source['layout'], target['layout']
    shift = source_layout[0] - target_layout[0], source_layout[1] - target_layout[1]
    length = math.dist(start, end)
    feet = []
    for name, xy in (('A1', first), ('A2', last)):
        dx, dy = xy[0] - start[0] + shift[0], xy[1] - start[1] + shift[1]
        feet.append((dx * axis[0] + dy * axis[1], name, xy))
    kind, anchor_xy = 'ALIGN', None
    if anchor_mm is not None:
        if not 0. <= anchor_mm <= length:
            return None
        anchor_xy = _point_on_line(start, end, axis, length, anchor_mm)
        if all(abs(mm - anchor_mm) > _BOUNDS_EPS_MM for mm, _, _ in feet):
            kind = 'EQUAL_LENGTH'
            source_length = math.dist(first, last)
            feet = [(anchor_mm + direction * source_length, None, None) for direction in (-1, 1)]
    best = None
    for mm, name, xy in feet:
        if not -_BOUNDS_EPS_MM <= mm <= length + _BOUNDS_EPS_MM:
            continue
        if abs(mm) <= _BOUNDS_EPS_MM:
            mm = 0.
        elif abs(mm - length) <= _BOUNDS_EPS_MM:
            mm = length
        target_xy = _point_on_line(start, end, axis, length, mm)
        projected = project(b_piece, target_xy)
        if projected is None:
            continue
        distance = math.dist(pixel, projected)
        if distance <= radius_px and (best is None or distance < best.distance_px):
            label = f'垂直对齐 {name}' if name else f'等长 {abs(mm - anchor_mm):.6g} mm'
            best = Alignment(mm, source_piece, xy, b_piece, b_edge, target_xy, name, label, distance, kind, anchor_xy)
    if best and anchor_mm is not None and abs(best.mm - anchor_mm) <= _SAME_ENDPOINT_MM:
        # Staying on the first point should not jump to the far point of a
        # short interval whose two capture radii overlap.
        return None
    return best
