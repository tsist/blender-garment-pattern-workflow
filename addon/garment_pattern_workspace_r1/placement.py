"""One paper-space chart and one world-space placement for each pattern piece."""

from copy import deepcopy
import math

from . import expressions, geometry


OPERATIONS = frozenset({'placement_begin', 'placement_transform', 'placement_anchor', 'placement_bend',
                        'placement_clear_bend', 'placement_restore', 'placement_spread', 'placement_flip',
                        'placement_wrap'})
_ZERO = (0.0, 0.0, 0.0)
_FRONT = (0.0, -1.0, 0.0)
_AXES = {'PAPER_X': (1.0, 0.0), 'PAPER_Y': (0.0, 1.0)}
_EPS = 1e-8


class PlacementError(ValueError):
    def __init__(self, message, *, code='INVALID', evaluation=None):
        super().__init__(message)
        self.code = code
        self.evaluation = evaluation
        self.angle_deg = evaluation['cylinder']['angle_deg'] if evaluation and evaluation['cylinder'] else None


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _scale(a, t):
    return tuple(x * t for x in a)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    x, y, z = a
    p, q, r = b
    return (y * r - z * q, z * p - x * r, x * q - y * p)


def _vector(values, length, label):
    if not isinstance(values, (tuple, list)) or len(values) != length:
        raise PlacementError(f'{label}需提供 {length} 个坐标')
    return tuple(expressions.number(v) for v in values)


def _unit(vector, label):
    length = math.hypot(*vector)
    if length <= _EPS:
        raise PlacementError(f'{label}的两点重合，无法确定方向', code='AXIS_INVALID')
    return _scale(vector, 1 / length)


def _perpendicular(vector, direction):
    return _sub(vector, _scale(direction, _dot(vector, direction)))


def _near(a, b):
    return math.dist(a, b) <= _EPS


def _rotation(rotation_deg):
    """Columns of the active Blender-compatible XYZ Euler rotation."""
    x, y, z = (math.radians(degree) for degree in rotation_deg)
    cx, cy, cz = math.cos(x), math.cos(y), math.cos(z)
    sx, sy, sz = math.sin(x), math.sin(y), math.sin(z)
    return ((cy * cz, cy * sz, -sy), (sx * sy * cz - cx * sz, sx * sy * sz + cx * cz, sx * cy),
            (cx * sy * cz + sx * sz, cx * sy * sz - sx * cz, cx * cy))


def _euler(columns):
    u, v, w = columns
    y = math.atan2(-u[2], math.hypot(u[0], u[1]))
    if math.hypot(u[0], u[1]) > 1e-10:
        x, z = math.atan2(v[2], w[2]), math.atan2(u[1], u[0])
    else:
        x, z = 0.0, math.atan2(-v[0], v[1])
    return tuple(0.0 if abs(angle) < 1e-12 else math.degrees(angle) for angle in (x, y, z))


def _rotate(columns, vector):
    return tuple(_dot(row, vector) for row in zip(*columns))


def rotate_vector(rotation_deg, xyz):
    """Rotate a direction by an active XYZ Euler orientation in degrees."""
    return _rotate(_rotation(rotation_deg), xyz)


def compose_rotation(rotation_deg, delta_deg):
    """Apply an XYZ Euler increment in world axes to the current rotation."""
    delta = _rotation(delta_deg)
    return _euler(tuple(_rotate(delta, column) for column in _rotation(rotation_deg)))


def _paper_vector(xy):
    return (xy[0], 0.0, xy[1])


def _point(piece, key, label):
    point = next((point for point in piece['points'] if point['id'] == key), None)
    if point is None:
        raise PlacementError(f'{label} {key!r} 已失效，请重选', code='REFERENCE_LOST')
    return point['x'], point['y']


def _edge_index(piece, key):
    for index, edge in enumerate(piece['edges']):
        if edge['id'] == key:
            return index
    raise PlacementError(f'基点所在边 {key!r} 已失效，请重选', code='REFERENCE_LOST')


def _anchor_xy(piece, anchor):
    kind = anchor['kind']
    if kind == 'LOCAL':
        return _vector(anchor['xy'], 2, '局部基点')
    if kind == 'POINT':
        return _point(piece, anchor['point'], '基点')
    if kind == 'ANCHOR':
        identifier = anchor.get('id', anchor.get('anchor'))
        reference = next((item for item in piece.get('anchors', []) if item['id'] == identifier), None)
        if reference is None:
            raise PlacementError(f'沿边基点 {identifier!r} 已失效，请重选', code='REFERENCE_LOST')
        index = _edge_index(piece, reference['edge'])
        try:
            t = geometry.edge_parameter_at_distance(piece, index, reference['distance'])
        except ValueError as exc:
            raise PlacementError(f'沿边基点 {identifier!r} 已失效，请重选', code='REFERENCE_LOST') from exc
        return geometry.point_at(piece, index, t)
    if kind == 'EDGE':
        index = _edge_index(piece, anchor['edge'])
        t = expressions.number(anchor['t'])
        if not 0 <= t <= 1:
            raise PlacementError('沿边基点的曲线参数须在 0 至 1 内')
        return geometry.point_at(piece, index, t)
    raise PlacementError(f'不支持的基点类型 {kind!r}')


def _paper_axis(piece, axis):
    kind = axis['kind']
    if kind in _AXES:
        return _vector(axis.get('origin', (0.0, 0.0)), 2, '片轴原点'), _AXES[kind]
    if kind != 'PAPER_POINTS':
        raise PlacementError(f'不支持的片轴类型 {kind!r}')
    pair = axis['points']
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise PlacementError('片上定轴需要有序的两个纸面点')
    a, b = (_point(piece, item, '弯轴点') if isinstance(item, str) else _vector(item, 2, '弯轴点') for item in pair)
    return a, _unit(_sub(b, a), '纸面弯轴')


def _projected_bounds(piece, direction, origin):
    distances = []
    base = _dot(origin, direction)
    for i in range(len(piece['edges'])):
        curve = geometry._curve(piece, i)
        if curve.kind == 'CUBIC':
            a, b, c = (_dot(velocity, direction) for velocity in curve.velocities)
            stationary = geometry._quadratic_roots(a - 2 * b + c, 2 * (b - a), a)
        elif curve.kind == 'ARC':
            angle = math.atan2(direction[1], direction[0])
            stationary = geometry._angle_parameters(curve.angle, curve.sweep, angle, math.pi)
        else:
            stationary = ()
        distances.extend(_dot(curve.point(t), direction) - base for t in (0., 1., *stationary) if 0 <= t <= 1)
    return min(distances), max(distances)


def _default(piece):
    x, y = piece.get('layout', (0.0, 0.0))
    return {'anchor': {'kind': 'LOCAL', 'xy': [0.0, 0.0]}, 'position': [x, 0.0, y],
            'rotation_deg': list(_ZERO), 'bend': None}


def _make_snapshot(piece, state):
    return {'state': deepcopy(state), 'piece': {
        'id': piece['id'], 'name': piece['name'], 'layout': [0.0, 0.0],
        'points': [{key: point[key] for key in ('id', 'x', 'y')} for point in piece['points']],
        'edges': deepcopy(piece['edges']), 'anchors': deepcopy(piece.get('anchors', [])),
    }}


def _round_summary(checkpoint):
    if checkpoint is None:
        return None
    state = checkpoint['state']
    return {'placed': False} if state is None else dict(state, placed=True)


def _bend_profile(transverse, radius, direction, across, front):
    theta = transverse / radius
    return _add(_scale(across, radius * math.sin(theta)),
                _scale(front, direction * 2 * radius * math.sin(theta / 2) ** 2))


def bend_coordinates(evaluation, xy):
    """Chart coordinates relative to the paper axis, in millimetres."""
    axis = evaluation['axis_uv']
    if axis is None:
        return tuple(xy)
    delta = _sub(xy, evaluation['axis_xy'])
    return _dot(delta, axis), _dot(delta, (-axis[1], axis[0]))


def _evaluate(piece, state, checkpoint, *, chart=None):
    placed = state is not None
    active = state if placed else _default(piece)
    anchor_xy = _anchor_xy(piece, active['anchor']) if chart is None else chart['anchor_xy']
    rotation = _rotation(active['rotation_deg'])
    bend = active['bend']
    evaluation = {'placed': placed, 'status': 'OK', 'warning': '', 'warning_code': None, 'piece': None,
                  'anchor': deepcopy(active['anchor']), 'anchor_xy': anchor_xy, 'position': active['position'][:],
                  'rotation_deg': active['rotation_deg'][:], 'bend': deepcopy(bend), 'cylinder': None,
                  'round_start': deepcopy(_round_summary(checkpoint)),
                  'axis_xy': None, 'axis_uv': None, 'rotation_columns': rotation, 'bend_frame': None}
    if active.get('wrap') is not None:
        from . import wrap_chart
        try:
            key = wrap_chart.profile_key(active['wrap'])
            shape = wrap_chart.compiled(key)
            if chart is None:
                wrap_chart.check_outline(piece, shape)
            pivot = shape.sample([anchor_xy])[0].tolist()
        except ValueError as error:
            raise PlacementError(str(error), code='WRAP_INVALID') from error
        evaluation.update(wrap=deepcopy(active['wrap']), wrap_key=key, wrap_pivot=pivot)
        return evaluation
    if bend is None:
        return evaluation
    axis = bend['axis']
    if chart is None:
        paper_origin, paper_direction = _paper_axis(piece, axis if axis['kind'] != 'WORLD_POINTS' else axis['paper_axis'])
    else:
        paper_origin, paper_direction = chart['axis_xy'], chart['axis_uv']
    px, py = paper_direction
    across_paper = (-py, px)
    tangent = _rotate(rotation, _paper_vector(paper_direction))
    across = _rotate(rotation, _paper_vector(across_paper))
    front = _rotate(rotation, _FRONT)
    radius, direction = bend['radius'], bend['direction']
    if chart is None:
        low, high = _projected_bounds(piece, across_paper, paper_origin)
        span = _projected_bounds(piece, paper_direction, paper_origin)
    else:
        low, high = chart['cylinder']['transverse_span']
        span = chart['cylinder']['span']
    angle = math.degrees((high - low) / radius)
    evaluation.update(axis_xy=paper_origin, axis_uv=paper_direction)
    t, s = bend_coordinates(evaluation, anchor_xy)
    initial_profile = _bend_profile(s, radius, direction, across, front)
    paper_zero_world = _sub(_sub(active['position'], _scale(tangent, t)), initial_profile)
    cylinder_origin = _add(paper_zero_world, _scale(front, direction * radius))
    evaluation['bend_frame'] = (paper_zero_world, tangent, across, front)
    evaluation['cylinder'] = {'axis_origin': cylinder_origin, 'axis_direction': tangent, 'radius': radius,
                              'span': span, 'angle_deg': angle,
                              'direction': direction, 'transverse_span': (low, high),
                              'angle_range_deg': (math.degrees(direction * low / radius), math.degrees(direction * high / radius))}
    if angle > 360.0 + 1e-7:
        warning = f'卷角 {angle:.3f}° 超过 360°，纸面会重合，请加大半径或调整方向'
        evaluation.update(status='INVALID', warning=warning, warning_code='OVERWRAP')
        raise PlacementError(warning, code='OVERWRAP', evaluation=evaluation)
    return evaluation


def evaluate(piece, record=None):
    """Derive the display state, freezing a placed piece if a paper reference fails."""
    state = record.get('state') if record else None
    checkpoint = record.get('round_start') if record else None
    try:
        return _evaluate(piece, state, checkpoint)
    except PlacementError as error:
        previous = record.get('last_valid') if record else None
        if previous is None:
            raise
        frozen = _evaluate(previous['piece'], previous['state'], checkpoint)
        frozen.update(status='FROZEN', warning=f'{error}。保留上次有效三维形状和摆位', warning_code=error.code,
                      piece=deepcopy(previous['piece']))
        return frozen


def evaluate_preview(evaluation, piece, *, prior_piece):
    """Update the right viewport during a temporary local silhouette edit."""
    fields = ('anchor', 'position', 'rotation_deg', 'bend')
    state = {field: evaluation[field] for field in fields} if evaluation['placed'] else None
    if state is not None and evaluation.get('wrap'):
        state['wrap'] = evaluation['wrap']
    try:
        proposed = _evaluate(piece, state, None)
    except PlacementError as error:
        return dict(evaluation, status='FROZEN', warning=f'{error}。保留上次有效三维形状和摆位',
                    warning_code=error.code, piece=evaluation['piece'] or prior_piece)
    proposed['round_start'] = evaluation['round_start']
    return proposed


def map_point(evaluation, xy, *, flat=False):
    """Map a pattern coordinate to the same isometric preview used by both input paths."""
    if not flat and evaluation.get('wrap'):
        from . import wrap_chart
        return tuple(wrap_chart.world(evaluation,[xy])[0])
    frame = evaluation['bend_frame']
    if flat or frame is None:
        chart_delta = _paper_vector(_sub(xy, evaluation['anchor_xy']))
        return _add(evaluation['position'], _rotate(evaluation['rotation_columns'], chart_delta))
    t, s = bend_coordinates(evaluation, xy)
    origin, tangent, across, front = frame
    bend = evaluation['bend']
    return _add(_add(origin, _scale(tangent, t)), _bend_profile(s, bend['radius'], bend['direction'], across, front))


def front_normal(evaluation, xy, *, flat=False):
    if not flat and evaluation.get('wrap'):
        from . import wrap_chart
        return tuple(wrap_chart.normals(evaluation,[xy])[0])
    frame = evaluation['bend_frame']
    if flat or frame is None:
        return _rotate(evaluation['rotation_columns'], _FRONT)
    _, s = bend_coordinates(evaluation, xy)
    _, _, across, front = frame
    bend = evaluation['bend']
    theta = s / bend['radius']
    return _sub(_scale(front, math.cos(theta)), _scale(across, bend['direction'] * math.sin(theta)))


def reconcile(piece, record, *, evaluation=None):
    """Update the persistent freeze frame only after a valid evaluated change."""
    result = evaluate(piece, record) if evaluation is None else evaluation
    if result['placed'] and result['status'] == 'OK':
        snapshot = _make_snapshot(piece, record['state'])
        if snapshot != record.get('last_valid'):
            record = dict(record, last_valid=snapshot)
    return record, result


def _canonical_anchor(anchor):
    anchor = deepcopy(anchor)
    if anchor['kind'] == 'LOCAL':
        anchor['xy'] = list(_vector(anchor['xy'], 2, '局部基点'))
    return anchor


def _fit_world_axis(piece, state, axis, radius, direction):
    pair = axis['points']
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise PlacementError('从人台取轴需要有序的两个世界表面点')
    a, b = (_vector(value, 3, '人台取轴点') for value in pair)
    tangent = _unit(_sub(b, a), '人台弯轴')
    shift = _perpendicular(_vector(axis.get('shift', _ZERO), 3, '轴心横移'), tangent)
    origin = _add(a, shift)
    offset = _sub(state['position'], origin)
    radial = _perpendicular(offset, tangent)
    if math.hypot(*radial) <= _EPS:
        radial = _perpendicular(_scale(rotate_vector(state['rotation_deg'], _FRONT), -direction), tangent)
        if math.hypot(*radial) <= _EPS:
            basis = min(((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), key=lambda vector: abs(_dot(vector, tangent)))
            radial = _perpendicular(basis, tangent)
    outward = _unit(radial, '世界轴径向')
    front = _scale(outward, -direction)
    across = _cross(front, tangent)
    paper_axis = deepcopy(axis.get('paper_axis', {'kind': 'PAPER_Y'}))
    _, (u, v) = _paper_axis(piece, paper_axis)
    # Keep the axis as placed in world space when a later 2D edit changes its
    # original direction handles. Only the named spatial pivot tracks the cut.
    paper_axis = {'kind': 'PAPER_POINTS', 'points': [list(_anchor_xy(piece, state['anchor'])), None]}
    paper_axis['points'][1] = list(_add(paper_axis['points'][0], (u, v)))
    x = _add(_scale(tangent, u), _scale(across, -v))
    z = _add(_scale(tangent, v), _scale(across, u))
    position = list(_add(_add(origin, _scale(tangent, _dot(offset, tangent))), _scale(outward, radius)))
    rotation = list(_euler((x, _scale(front, -1), z)))
    if not _near(position, state['position']):
        state['position'] = position
    if not all(_near(a, b) for a, b in zip(_rotation(rotation), _rotation(state['rotation_deg']))):
        state['rotation_deg'] = rotation
    return {'kind': 'WORLD_POINTS', 'points': [list(a), list(b)], 'shift': list(shift), 'paper_axis': paper_axis}


def _adjust_placed_cylinder(state, live, axis, radius, direction):
    """Keep the currently displayed axis when editing a previously fitted world cylinder."""
    previous = live['bend']['axis']
    _, tangent, across, front = live['bend_frame']
    shift = _vector(axis.get('shift', _ZERO), 3, '轴心横移')
    delta = _perpendicular(_sub(shift, previous['shift']), tangent)
    axis['shift'] = list(_add(previous['shift'], delta))
    center = _add(live['cylinder']['axis_origin'], delta)
    if direction != live['bend']['direction']:
        # Half a turn about the cylinder axis keeps the paper seam on the same side.
        state['rotation_deg'] = list(_euler(tuple(_sub(_scale(tangent, 2 * _dot(v, tangent)), v)
                                                  for v in live['rotation_columns'])))
        across, front = _scale(across, -1), _scale(front, -1)
    t, s = bend_coordinates(live, live['anchor_xy'])
    zero = _sub(center, _scale(front, direction * radius))
    state['position'] = list(_add(_add(zero, _scale(tangent, t)),
                                  _bend_profile(s, radius, direction, across, front)))
    return axis


def _checkpoint(record, piece, live):
    state = record.get('state')
    last_valid = record.get('last_valid')
    if state is not None and live['status'] == 'OK':
        last_valid = _make_snapshot(piece, state)
    return {'state': deepcopy(state), 'last_valid': last_valid}


def apply(piece, record, action):
    """Apply one staged placement operation. The input record is never mutated."""
    updated, _ = stage(piece, record, action)
    return updated


def stage(piece, record, action, *, live=None):
    """Prepare an immutable source record and matching evaluation in a single pass."""
    operation = action['op']
    if operation not in OPERATIONS:
        raise PlacementError(f'未知三维摆位动作 {operation!r}')
    allowed = {'placement_transform': {'position', 'rotation_deg'}, 'placement_anchor': {'anchor'},
               'placement_bend': {'axis', 'radius', 'direction'}, 'placement_wrap': {'profile'}}.get(operation, set())
    if set(action) - allowed - {'op', 'piece'}:
        raise PlacementError('三维摆位动作包含未知字段')
    current = dict(record) if record is not None else {'state': None}
    live = evaluate(piece, record) if live is None else live
    if operation == 'placement_begin':
        start = _checkpoint(current, piece, live)
        current['round_start'] = start
        return current, dict(live, round_start=_round_summary(start))
    if operation == 'placement_restore':
        start = current.get('round_start')
        if start is None:
            raise PlacementError('当前裁片没有可恢复的本轮起点', code='NO_ROUND')
        current['state'], current['last_valid'] = start['state'], start['last_valid']
        return current, evaluate(piece, current)
    if operation == 'placement_spread':
        if not live['placed']:
            return record, live
        if 'round_start' not in current:
            current['round_start'] = _checkpoint(current, piece, live)
        current['state'] = None
        current.pop('last_valid', None)
        return current, evaluate(piece, current)
    if operation == 'placement_clear_bend' and (not live['placed'] or not (live['bend'] or live.get('wrap'))):
        return record, live

    if live['status'] == 'FROZEN' and operation not in {'placement_anchor', 'placement_bend', 'placement_wrap', 'placement_clear_bend'}:
        raise PlacementError(live['warning'], code=live['warning_code'])
    state = deepcopy(current['state']) if live['status'] != 'FROZEN' else deepcopy(current['last_valid']['state'])
    if state is None:
        state = _default(piece)
    if 'round_start' not in current:
        current['round_start'] = _checkpoint(current, piece, live)
    if operation == 'placement_transform':
        if not any(key in action for key in allowed):
            raise PlacementError('摆位需要位置或旋转')
        for part, label in (('position', '摆位位置'), ('rotation_deg', '摆位旋转')):
            if part in action:
                state[part] = list(_vector(action[part], 3, label))
    elif operation == 'placement_flip':
        # Rotate around the paper's longitudinal axis at its existing spatial pivot.
        x, y, z = _rotation(state['rotation_deg'])
        state['rotation_deg'] = list(_euler((_scale(x, -1), _scale(y, -1), z)))
    elif operation == 'placement_anchor':
        anchor = _canonical_anchor(action['anchor'])
        next_xy = _anchor_xy(piece, anchor)
        # Keep the last pose at its existing spatial anchor when the old
        # reference vanished. Otherwise re-anchor without visually jumping.
        if live['status'] != 'FROZEN':
            state['position'] = list(map_point(live, next_xy))
        state['anchor'] = anchor
    elif operation == 'placement_clear_bend':
        state['bend'] = None
        state.pop('wrap', None)
    elif operation == 'placement_wrap':
        from . import wrap_chart
        profile = action.get('profile')
        if not isinstance(profile,dict):
            raise PlacementError('请先拾取肢体截面。')
        shape = wrap_chart.compiled(wrap_chart.profile_key(profile))
        anchor = _anchor_xy(piece,state['anchor'])
        state.update(wrap=deepcopy(profile), bend=None, position=shape.sample([anchor])[0].tolist(),
                     rotation_deg=list(_ZERO))
    elif operation == 'placement_bend':
        state.pop('wrap', None)
        width = expressions.number(action['radius'])
        direction = expressions.number(action.get('direction', 1))
        if width <= _EPS or direction not in {-1, 1}:
            raise PlacementError('圆柱半径须大于零，卷向须为 +1 或 −1')
        axis = deepcopy(action['axis'])
        if axis['kind'] == 'WORLD_POINTS':
            previous = (live['bend'] or {}).get('axis', {})
            # A fresh two-point pick has no fitted paper chart. A previously returned
            # chart retains the two original samples even after a rigid placement edit.
            if (live['status'] == 'OK' and previous.get('kind') == 'WORLD_POINTS'
                    and axis.get('paper_axis') == previous['paper_axis'] and axis.get('points') == previous['points']):
                axis = _adjust_placed_cylinder(state, live, axis, width, direction)
            else:
                axis = _fit_world_axis(piece, state, axis, width, direction)
        else:
            _paper_axis(piece, axis)
        state['bend'] = {'axis': axis, 'radius': width, 'direction': int(direction)}
    current['state'] = state
    chart = live if operation in {'placement_transform', 'placement_flip'} else None
    return current, _evaluate(piece, state, current.get('round_start'), chart=chart)
