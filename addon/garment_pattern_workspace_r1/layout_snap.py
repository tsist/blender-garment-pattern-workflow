"""Use existing paper targets to resolve one common 2D layout translation."""

from dataclasses import dataclass

from . import geometry, snapping, workspace


@dataclass(frozen=True)
class Gesture:
    piece: str
    press: tuple
    marks: tuple
    grabbed: snapping.Target | None
    shapes: dict
    index: snapping.Index
    eligible: frozenset


@dataclass(frozen=True)
class Aim:
    delta: tuple
    moving: snapping.Target | None = None
    target: snapping.Target | None = None
    alignment: snapping.Target | None = None
    count: int = 0
    choice: int = 0


def _edge_world(shapes, piece, edge, parameter):
    data = shapes[piece].piece
    return snapping.add(geometry.point_at(data, edge, parameter), data['layout'])


def _geometry_hits(index, point, radius, evaluate, visible):
    fixed, by_edge = [], {}
    for mark in index.near(point, radius):
        if not isinstance(mark, snapping.Span):
            if visible(mark.key[0]) and snapping.distance(point, mark.point) <= radius:
                fixed.append(mark)
            continue
        if not visible(mark.piece):
            continue
        nearest, _ = snapping.nearest_on_segment(point, mark.start, mark.end)
        gap = snapping.distance(point, nearest)
        key = mark.piece, mark.edge
        prior = by_edge.get(key)
        if gap <= radius + .1 and (prior is None or gap < prior[0]):
            by_edge[key] = gap, mark
    for key, (_, mark) in by_edge.items():
        nearest = snapping._refine_nearest(evaluate, mark, point)
        if snapping.distance(point, nearest) <= radius:
            fixed.append(snapping.Target(nearest, 'EDGE', key))
    return fixed


def _moving_marks(moving_id, shape, press, radius):
    records = shape.snap_records()
    marks = tuple(record for record in records if isinstance(record, snapping.Target))
    near = [mark for mark in marks if snapping.distance(press, mark.point) <= radius]
    if near:
        return marks, snapping.sort_targets(near, press)[0]
    nearest = None
    for span in records:
        if not isinstance(span, snapping.Span):
            continue
        at, _ = snapping.nearest_on_segment(press, span.start, span.end)
        gap = snapping.distance(press, at)
        if gap <= radius + .1 and (nearest is None or gap < nearest[0]):
            nearest = gap, span
    if nearest is not None:
        span = nearest[1]
        at = snapping._refine_nearest(lambda _, i, t: _edge_world({moving_id: shape}, moving_id, i, t), span, press)
        if snapping.distance(press, at) <= radius:
            return marks, snapping.Target(at, 'EDGE', (moving_id, shape.piece['edges'][span.edge]['id']))
    return marks, None


def begin(context, document, shapes, moving_id, press_paper, radius_mm, *, index=None):
    """Freeze the moving outline and admit stationary targets visible in the paper pane."""
    if moving_id not in shapes or not workspace.is_visible(context, moving_id, '2D') or workspace.is_locked(context, moving_id, '2D'):
        return None
    if index is None:
        from .canvas import _cached

        index = _cached(context)[2]
    eligible = frozenset(pid for pid in document['pieces'] if pid != moving_id and pid in shapes
                         and workspace.is_visible(context, pid, '2D'))
    marks, grabbed = _moving_marks(moving_id, shapes[moving_id], press_paper, radius_mm)
    return Gesture(moving_id, tuple(press_paper), marks, grabbed, shapes, index, eligible)


def _alignment_hits(index, point, radius, visible):
    options = index.alignments(point, radius * .6, visible)
    axes = {target.guides[0].axis: target.guides[0] for target in options}
    if 'H' in axes and 'V' in axes:
        h, v = axes['H'], axes['V']
        joint = snapping._intersection(h, v)
        if joint is not None and snapping.distance(point, joint) <= radius and all(
                snapping.distance(joint, guide.origin.point) >= radius * .2 for guide in (h, v)):
            options.append(snapping._alignment(joint, (h, v)))
    return options


def _placed(mark, delta):
    return (snapping.Target(snapping.add(mark.point, delta), mark.kind, mark.key)
            if mark is not None else None)


def _direction(delta):
    origin = snapping.Target((0., 0.), 'POINT', ('drag',))
    axis = min(snapping._AXES, key=lambda name: snapping.distance(delta, snapping._projection(delta, origin, name)))
    return axis, snapping._projection(delta, origin, axis)


def aim(gesture, desired_delta, radius_mm, *, no_snap=False, force=False, cycle=0):
    """Return a position-independent displacement, or the untouched mouse displacement with Alt."""
    raw = tuple(desired_delta)
    if no_snap or radius_mm <= 0.:
        return Aim(raw, _placed(gesture.grabbed, raw))
    axis = None
    if force:
        axis, raw = _direction(raw)
    if not gesture.eligible:
        return Aim(raw, _placed(gesture.grabbed, raw))
    probes = (gesture.grabbed,) if gesture.grabbed is not None else gesture.marks
    visible = gesture.eligible.__contains__

    def evaluate(pid, edge, parameter):
        return _edge_world(gesture.shapes, pid, edge, parameter)

    ranked = []
    for mark in probes:
        projected = snapping.add(mark.point, raw)
        targets = _geometry_hits(gesture.index, projected, radius_mm, evaluate, visible)
        targets.extend(_alignment_hits(gesture.index, projected, radius_mm, visible))
        for target in targets:
            delta = snapping.subtract(target.point, mark.point)
            if axis is not None and abs(snapping.cross(snapping._AXES[axis], delta)) > 1e-6:
                continue
            rank = (snapping.PRIORITY[target.kind], -len(target.guides), snapping.distance(projected, target.point),
                    snapping.distance(mark.point, gesture.press), repr(target.key), repr(mark.key))
            ranked.append((rank, delta, mark, target))

    unique = {}
    for _, delta, mark, target in sorted(ranked, key=lambda row: row[0]):
        key = tuple(round(value, 6) for value in delta)
        unique.setdefault(key, (delta, mark, target))
    if not unique:
        return Aim(raw, _placed(gesture.grabbed, raw))
    choice = cycle % len(unique)
    delta, mark, target = tuple(unique.values())[choice]
    return Aim(delta, _placed(mark, delta), target, target if target.kind == 'ALIGN' else None, len(unique), choice)
