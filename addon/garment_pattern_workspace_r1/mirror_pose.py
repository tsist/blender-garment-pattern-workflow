"""Reflect a committed paper chart in a world-space plane, preserving its front."""
from copy import deepcopy
import math

from . import placement


def default_plane(scene):
    reference = getattr(getattr(scene, 'gpw_place', None), 'reference', None)
    if reference is None:
        return {'origin': [0., 0., 0.], 'normal': [1., 0., 0.]}
    from mathutils import Vector
    matrix = reference.matrix_world
    try:
        normal = matrix.to_3x3().inverted().transposed() @ Vector((1., 0., 0.))
    except ValueError as exc:
        raise ValueError('人台缩放退化，无法确定局部中心面') from exc
    return {'origin': list(matrix.translation * 1000.), 'normal': list(normal.normalized())}


def _vector(values):
    if not isinstance(values, (tuple, list)) or len(values) != 3:
        raise ValueError('镜面需要三个世界坐标分量')
    result = tuple(float(v) for v in values)
    if not all(math.isfinite(v) for v in result):
        raise ValueError('镜面坐标必须为有限数')
    return result


def normalized_plane(plane):
    if not isinstance(plane, dict):
        raise ValueError('请指定三维中面')
    origin, normal = _vector(plane.get('origin')), _vector(plane.get('normal'))
    length = math.hypot(*normal)
    if length < 1e-10:
        raise ValueError('镜面法向不能为零')
    return dict(origin=list(origin), normal=[v / length for v in normal])


def _reflect_vector(vector, normal):
    projection = 2 * sum(a*b for a, b in zip(vector, normal))
    return [a - projection*b for a, b in zip(vector, normal)]


def reflected_point(point, plane):
    plane = normalized_plane(plane)
    origin = plane['origin']
    delta = [a-b for a, b in zip(point, origin)]
    return [a+b for a, b in zip(origin, _reflect_vector(delta, plane['normal']))]


def _xy(point):
    return [-point[0], point[1]]


def _paper_axis(axis):
    kind = axis['kind']
    if kind == 'PAPER_POINTS':
        return dict(kind=kind, points=[p if isinstance(p, str) else _xy(p) for p in axis['points']])
    origin = _xy(axis.get('origin', [0., 0.]))
    if kind == 'PAPER_Y':
        return dict(kind=kind, origin=origin)
    if kind == 'PAPER_X':
        return dict(kind='PAPER_POINTS', points=[origin, [origin[0]-1., origin[1]]])
    raise ValueError(f'无法镜像纸面弯轴 {kind}')


def initial_placement(source_piece, target_piece, source_placement, plane):
    plane = normalized_plane(plane)
    live = source_placement
    if live is None or 'rotation_columns' not in live:
        live = placement.evaluate(source_piece, live)
    if live['status'] != 'OK':
        raise ValueError(f'{source_piece["name"]} 的摆位待修复：{live["warning"]}')
    normal = plane['normal']
    anchor = deepcopy(live['anchor'])
    if anchor['kind'] == 'LOCAL':
        anchor['xy'] = _xy(anchor['xy'])
    columns = [_reflect_vector(column, normal) for column in live['rotation_columns']]
    columns[0] = [-v for v in columns[0]]
    bend = deepcopy(live['bend'])
    if bend is not None:
        axis = bend['axis']
        if axis['kind'] == 'WORLD_POINTS':
            axis['points'] = [reflected_point(p, plane) for p in axis['points']]
            axis['shift'] = _reflect_vector(axis.get('shift', [0., 0., 0.]), normal)
            axis['paper_axis'] = _paper_axis(axis['paper_axis'])
        else:
            bend['axis'] = _paper_axis(axis)
    state = dict(anchor=anchor, position=reflected_point(live['position'], plane),
                 rotation_deg=list(placement._euler(columns)), bend=bend)
    if live.get('wrap'):
        from . import wrap_chart
        state['wrap'] = wrap_chart.mirrored(live['wrap'])
    record, _ = placement.reconcile(target_piece, {'state': state})
    return record
