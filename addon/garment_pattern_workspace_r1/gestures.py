"""Pure paper-space calculations for drawing and local edit previews."""

from dataclasses import dataclass
from math import atan2, cos, degrees, radians, sin

from . import model
from .snapping import add, distance, dot, scale, subtract


@dataclass(frozen=True)
class Knot:
    point: tuple
    through: bool = False
    handle: tuple = (0.0, 0.0)


def _unit(vector):
    length = distance(vector, (0.0, 0.0))
    return scale(vector, 1.0 / length) if length else (0.0, 0.0)


def _tangent(knots, index, loop):
    knot = knots[index]
    incoming = outgoing = (0.0, 0.0)
    if index > 0 or loop:
        incoming = _unit(subtract(knot.point, knots[index - 1].point))
    if index < len(knots) - 1 or loop:
        outgoing = _unit(subtract(knots[(index + 1) % len(knots)].point, knot.point))
    return _unit(add(incoming, outgoing))


def stroke_piece(knots, piece_id, name, loop=False):
    points = [dict(id=f'{piece_id}-p{i + 1}', x=knot.point[0], y=knot.point[1]) for i, knot in enumerate(knots)]
    edges = []
    count = len(knots) if loop else max(0, len(knots) - 1)
    for index in range(count):
        next_index = (index + 1) % len(knots)
        a, b = knots[index], knots[next_index]
        edge = {'id': f'{piece_id}-e{index + 1}', 'kind': 'LINE'}
        if a.through or b.through or any(a.handle) or any(b.handle):
            vector = subtract(b.point, a.point)
            length = distance(a.point, b.point) / 3.0
            outgoing = a.handle if any(a.handle) else scale(_tangent(knots, index, loop), length) if a.through else scale(vector, 1.0 / 3.0)
            incoming = b.handle if any(b.handle) else scale(_tangent(knots, next_index, loop), length) if b.through else scale(vector, 1.0 / 3.0)
            edge.update(kind='CUBIC', c1=list(add(a.point, outgoing)), c2=list(subtract(b.point, incoming)))
        edges.append(edge)
    return {'id': piece_id, 'name': name, 'points': points, 'edges': edges, 'layout': (0.0, 0.0), 'anchors': []}


def constrained(start, aim, length, angle):
    direction = subtract(aim, start)
    if angle is not None:
        theta = radians(angle)
        normal = cos(theta), sin(theta)
        return add(start, scale(normal, length if length is not None else max(0.0, dot(direction, normal))))
    if length is not None:
        normal = _unit(direction) if any(direction) else (1.0, 0.0)
        return add(start, scale(normal, length))
    return aim


def segment_text(start, end, length, curve=False):
    dx, dy = subtract(end, start)
    angle = degrees(atan2(dy, dx))
    if curve:
        return f'弧长 {length:.1f} mm · 弦长 {distance(start, end):.1f} mm · ΔX {dx:.1f} · ΔY {dy:.1f}'
    return f'{length:.1f} mm · {angle:.1f}° · ΔX {dx:.1f} · ΔY {dy:.1f}'


def drag_action(piece, mode, index, handle, delta, cursor):
    action = {'piece': piece['id']}
    dx, dy = delta
    if mode == 'LAYOUT':
        action.update(op='translate_layout', dx=dx, dy=dy)
    elif mode == 'POINT':
        action.update(op='move_point', point=piece['points'][index]['id'], dx=dx, dy=dy)
    elif mode == 'EDGE':
        action.update(op='move_edge', edge=piece['edges'][index]['id'], dx=dx, dy=dy)
    else:
        action.update(op='set_edge', edge=piece['edges'][index]['id'], values={handle: list(cursor)})
    return action


def drag_preview(piece, action):
    """Use the same local geometry action as a commit, without resolving the whole document."""
    points = [dict(point) for point in piece['points']]
    edges = [dict(edge) for edge in piece['edges']]
    changed = model.apply_action(dict(piece, points=points, edges=edges), action, float)
    if any(point.get('mode') in {'FOLLOW_IN', 'FOLLOW_OUT'} for point in points):
        model.enforce_tangencies(changed)
    return changed
