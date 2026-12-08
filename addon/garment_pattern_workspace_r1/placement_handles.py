"""Shared screen shapes for drawing and picking the placement controls."""

from dataclasses import dataclass
from math import cos, sin, tau

from bpy_extras import view3d_utils
from mathutils import Vector


MOVE_RADIUS = 70
ROTATE_RADIUS = 47
VIEW_RING_RADIUS = 63
AXES = (
    ('X', (1., 0., 0.), (1., .34, .34, 1.)),
    ('Y', (0., 1., 0.), (.45, .93, .38, 1.)),
    ('Z', (0., 0., 1.), (.35, .68, 1., 1.)),
)
FREE_COLOR = (.91, .72, .98, 1.)
RADIUS_COLOR = (1., .73, .26, 1.)
CYLINDER_COLOR = (.37, .92, .97, 1.)


@dataclass(frozen=True)
class Handle:
    kind: str
    axis: tuple | None
    origin: tuple
    pixel: tuple
    world: tuple
    caption: str
    color: tuple
    segments: tuple = ()
    radius: float = 7.0
    swivel: bool = False

    @property
    def key(self):
        return self.kind, self.axis if self.kind in {'ROTATE_AXIS', 'MOVE_AXIS'} else None

    def gap(self, cursor):
        center = (Vector(cursor) - Vector(self.pixel)).length
        if center <= self.radius:
            # Give the labeled part precedence over an unlabelled crossing.
            return center * .20
        if self.kind in {'MOVE_AXIS', 'ROTATE_AXIS', 'ROTATE_VIEW'}:
            return min((_segment_distance(cursor, start, end) for start, end in self.segments), default=float('inf'))
        return float('inf')


def _segment_distance(point, a, b):
    first, second = Vector(a), Vector(b)
    direction = second - first
    offset = Vector(point) - first
    if direction.length_squared > 1e-6:
        t = min(1., max(0., offset.dot(direction) / direction.length_squared))
        offset -= direction * t
    return offset.length


def visible_area(region, area):
    """A rectangle test shared by the overlays and native pointer entry."""
    from . import spatial_toolbar
    buttons = spatial_toolbar.blocked_rectangles(region, area)
    others = []
    if area is not None:
        for other in area.regions:
            if other.type == 'UI' and area.spaces.active.show_region_ui and other.width > 1:
                others.append((other.x - region.x, other.y - region.y, other.width, other.height))
            elif other.type == 'TOOLS' and area.spaces.active.show_region_toolbar and other.width > 1:
                others.append((other.x - region.x, other.y - region.y, other.width, other.height))

    def contains(pixel, margin=0):
        x, y = pixel
        if not (6 + margin < x < region.width - 6 - margin and 39 + margin < y < region.height - 7 - margin):
            return False
        if spatial_toolbar.in_rectangles(pixel, buttons, margin):
            return False
        return not any(left - margin < x < left + width + margin and
                       bottom - margin < y < bottom + height + margin
                       for left, bottom, width, height in others)
    return contains


def _project(region, view, point):
    return view3d_utils.location_3d_to_region_2d(region, view, point)


def _world_per_pixel(region, view, center, pixel):
    shifted = view3d_utils.region_2d_to_location_3d(region, view, pixel + Vector((32, 0)), center)
    return max((shifted - center).length / 32., 1e-8)


def _segments(points, visible):
    paths = []
    for a, b in zip(points, points[1:]):
        if a is not None and b is not None and visible(a, 2) and visible(b, 2):
            paths.append((tuple(a), tuple(b)))
    return tuple(paths)


def _ring_pixels(center, radius, count=64):
    return [center + Vector((radius * cos(i * tau / count), radius * sin(i * tau / count)))
            for i in range(count + 1)]


def _glyph(kind, axis, center, pixel, world, caption, color, segments=(), radius=7., swivel=False):
    return Handle(kind, axis, tuple(center), tuple(pixel), tuple(world), caption, color, segments, radius, swivel)


def _axis_direction(region, view, center, pixel, axis, unit, pixels):
    projected = _project(region, view, center + axis * unit * pixels)
    if projected is None:
        return None
    delta = projected - pixel
    return delta.normalized() if delta.length >= pixels * .15 else None


def _badge_direction(available):
    angles = (225, 315, 135, 45, 270, 180, 0, 90)
    choices = [Vector((cos(degree * tau / 360), sin(degree * tau / 360))) for degree in angles]
    return min(choices, key=lambda p: max((abs(p.dot(q)) for q in available), default=0.))


def _move(region, view, visible, center, pixel, unit):
    handles = []
    used = []
    directions = [_axis_direction(region, view, center, pixel, Vector(axis), unit, MOVE_RADIUS) for _, axis, _ in AXES]
    available = [direction for direction in directions if direction is not None]
    for (title, axis, color), direction in zip(AXES, directions):
        end_on = direction is None
        if end_on:
            direction = _badge_direction(available)
        perpendicular = Vector((-direction.y, direction.x))
        arm = 42 if end_on else MOVE_RADIUS
        options = ((0, arm), (19, arm), (-19, arm), (26, arm - 12), (-26, arm - 12), (0, arm - 21))
        position = next(((nudge, endpoint) for nudge, length in options
                         if visible(endpoint := pixel + direction * length + perpendicular * nudge, 10)
                         and all((endpoint - previous).length >= 16 for previous in used)), None)
        if position is None:
            continue
        nudge, endpoint = position
        used.append(endpoint)
        if end_on:
            handles.append(_glyph('MOVE_AXIS', axis, center, endpoint, center, title, color, swivel=True))
            continue
        beginning = pixel + direction * 17 + perpendicular * nudge
        base = endpoint - direction * 9
        across = perpendicular * 4.2
        paths = _segments([beginning, endpoint], visible)
        paths += _segments([base + across, endpoint, base - across], visible)
        if paths:
            world = center + Vector(axis) * unit * MOVE_RADIUS
            handles.append(_glyph('MOVE_AXIS', axis, center, endpoint, world, title, color, paths))
    if visible(pixel, 13):
        handles.append(_glyph('MOVE_FREE', None, center, pixel, center, '自由', FREE_COLOR, radius=12.))
    return handles


def _rotation_ring(region, view, center, axis, radius):
    normal = Vector(axis)
    first = min((Vector(vector) for _, vector, _ in AXES), key=lambda vector: abs(vector.dot(normal)))
    first = normal.cross(first).normalized() * radius
    second = normal.cross(first)
    return [_project(region, view, center + first * cos(tau * i / 56) + second * sin(tau * i / 56))
            for i in range(57)]


def _rotate(region, view, visible, center, pixel, unit):
    rings = [_rotation_ring(region, view, center, axis, ROTATE_RADIUS * unit) for _, axis, _ in AXES]
    valid = [[value for value in ring[:-1] if value is not None and visible(value, 10)] for ring in rings]
    chosen = []
    handles = []
    for i, (title, axis, color) in enumerate(AXES):
        if not valid[i]:
            continue
        others = [point for j, points in enumerate(valid) if j != i for point in points]
        def clearance(point):
            reserve = min(48., min(((point - sample).length for sample in others), default=48.))
            spacing = min(35., min(((point - sample).length for sample in chosen), default=35.))
            return reserve + spacing * 1.3 + (point - pixel).length * .14
        badge = max(valid[i], key=clearance)
        if any((badge - prior).length < 15. for prior in chosen):
            direction = _badge_direction([(prior - pixel).normalized() for prior in chosen])
            badge = pixel + direction * (ROTATE_RADIUS + 5)
            if not visible(badge, 10):
                continue
        chosen.append(badge)
        handles.append(_glyph('ROTATE_AXIS', axis, center, badge, center, title, color, _segments(rings[i], visible)))
    view_ring = _ring_pixels(pixel, VIEW_RING_RADIUS)
    paths = _segments(view_ring, visible)
    if paths:
        badge = max((point for point in view_ring[:-1] if visible(point, 12)),
                    key=lambda item: min(((item - p).length for p in chosen), default=100.), default=None)
        if badge is not None:
            handles.append(_glyph('ROTATE_VIEW', None, center, badge, center, '视图', FREE_COLOR, paths, radius=10.))
    return handles


def _bend(region, view, visible, evaluation):
    cylinder = evaluation.get('cylinder')
    if cylinder is None:
        return []
    radius = cylinder['radius'] * .001
    direction = Vector(cylinder['axis_direction']).normalized()
    span = cylinder['span']
    center = Vector(cylinder['axis_origin']) * .001 + direction * (sum(span) * .0005)
    pixel = _project(region, view, center)
    if pixel is None:
        return []
    ray = view3d_utils.region_2d_to_vector_3d(region, view, pixel).normalized()
    across = direction.cross(ray)
    if across.length_squared < 1e-4:
        across = view.view_rotation @ Vector((1., 0., 0.))
        across -= direction * across.dot(direction)
    across.normalize()
    best = None
    for sign in (1, -1):
        outward = across * sign
        surface = center + outward * radius
        projected = _project(region, view, surface)
        if projected is None:
            continue
        delta = projected - pixel
        if delta.length < .1:
            continue
        knob = pixel + delta.normalized() * max(38., delta.length)
        if visible(knob, 14):
            best = outward, surface, knob
            break
    controls = []
    if best is not None:
        outward, surface, knob = best
        controls.append(_glyph('BEND_RADIUS', tuple(outward), center, knob, surface, '半径', RADIUS_COLOR,
                               _segments([pixel, knob], visible), radius=12.))
    if (evaluation.get('bend') or {}).get('axis', {}).get('kind') == 'WORLD_POINTS' and visible(pixel, 14):
        controls.append(_glyph('BEND_AXIS', tuple(direction), center, pixel, center, '轴心', CYLINDER_COLOR, radius=12.))
    return controls


def layout(region, view, evaluation, *, area=None, manip='MOVE', mode='IDLE', tab='TRANSFORM'):
    if evaluation is None or mode.startswith('PICK_') or tab == 'RESTORE':
        return ()
    visible = visible_area(region, area)
    if tab == 'BEND' or mode in {'MOVE_AXIS', 'DRAG_AXIS', 'DRAG_RADIUS'}:
        return _bend(region, view, visible, evaluation)
    if mode not in {'', 'IDLE', 'DRAG_POSE', 'ADJUST'}:
        return ()
    center = Vector(evaluation['position']) * .001
    pixel = _project(region, view, center)
    if pixel is None:
        return ()
    unit = _world_per_pixel(region, view, center, pixel)
    if manip == 'ROTATE':
        return _rotate(region, view, visible, center, pixel, unit)
    return _move(region, view, visible, center, pixel, unit)


def pick(handles, pixel):
    closest = min(((handle.gap(pixel), handle) for handle in handles), key=lambda pair: pair[0], default=None)
    return closest[1] if closest is not None and closest[0] <= 6. else None
