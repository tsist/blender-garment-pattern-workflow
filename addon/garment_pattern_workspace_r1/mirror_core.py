"""Authoring records for two independent pieces with reflected paper geometry."""

from copy import deepcopy
import math

from . import expressions, geometry, model


_CONTOUR = ('points', 'edges', 'anchors')
_UNCHANGED = {'clear_offset', 'remove_point', 'merge_points', 'tangent'}


def _operand(value, negative=False):
    if not isinstance(value, str):
        return -expressions.number(value) if negative else value
    return expressions.reflect_formula(value, invert=negative)


def _xy(values):
    x, y = values
    return [_operand(x, True), _operand(y)]


def _edge(edge):
    for key in ('c1', 'c2', 'center'):
        if key in edge:
            edge[key] = _xy(edge[key])
    if 'sweep' in edge:
        edge['sweep'] = _operand(edge['sweep'], True)


def _operations(source):
    return [act for act in source.get('operations', ()) if act['op'] != 'translate_layout']


def _retain_layout_ops(reflected, destination):
    result = []
    index = 0
    for action in destination.get('operations', ()):
        if action['op'] == 'translate_layout':
            result.append(deepcopy(action))
        elif index < len(reflected):
            result.append(reflected[index])
            index += 1
    return result + reflected[index:]


def contour(source):
    """A comparable paper definition; name, layout and other settings are per-piece."""
    return tuple(source.get(key, []) for key in _CONTOUR) + (_operations(source), source.get('darts',{}))


def _replay(piece, act, params):
    piece = model.apply_action(piece, act, lambda value: model.resolve_value(piece, params, value))
    model.enforce_tangencies(piece)
    return piece


def _fillet_choice(source, target, act, reflected, params):
    def options(piece, action):
        vertex = model._index(piece['points'], action['vertex'])
        radius = model.resolve_value(piece, params, action['radius'])
        return geometry.fillet_options(piece, vertex, radius)

    choices = options(source, act)
    index = act.get('choice', 0)
    if type(index) is not int or not 0 <= index < len(choices):
        raise ValueError(f'点 {act["vertex"]} 的圆角候选已失效')
    chosen = choices[index]
    matches = []
    for i, candidate in enumerate(options(target, reflected)):
        if all(math.dist((-chosen[k][0], chosen[k][1]), candidate[k]) < 1e-5
               for k in ('start', 'end', 'center')) and abs(chosen['sweep'] + candidate['sweep']) < 1e-7:
            matches.append(i)
    if len(matches) != 1:
        raise ValueError(f'点 {act["vertex"]} 的圆角无法唯一镜像，请重选圆角')
    return matches[0]


def _reflect_action(act, source_stage, target_stage, params):
    result = deepcopy(act)
    kind = act['op']
    if kind == 'dart_transfer':
        if result['transfer'].get('pivot_mm') is not None:
            result['transfer']['pivot_mm'] = _xy(result['transfer']['pivot_mm'])
    elif kind == 'dart_record':
        if result['record'] and 'tip_mm' in result['record']:
            result['record']['tip_mm'] = _xy(result['record']['tip_mm'])
    elif kind in ('move_point', 'move_edge'):
        result['dx'], result['dy'] = _xy((act['dx'], act['dy']))
    elif kind == 'set_formula':
        negative = act['axis'] == 'x'
        if isinstance(act['expr'], str) and act['expr'].strip():
            result['expr'] = _operand(act['expr'], negative)
        elif 'value' in act:
            result['value'] = _operand(act['value'], negative)
            if act['expr'] not in ('', None):
                result['expr'] = _operand(act['expr'], negative)
        elif act['expr'] is not None:
            result['expr'] = _operand(act['expr'], negative)
    elif kind == 'set_edge':
        values = result['values']
        if values.get('kind') == 'ARC' and 'sweep' not in values:
            old = source_stage['edges'][model._index(source_stage['edges'], act['edge'])]
            if old['kind'] != 'ARC':
                values['sweep'] = math.pi / 2
        _edge(values)
    elif kind == 'split_edge':
        result['distance'] = _operand(act['distance'])
    elif kind == 'fillet':
        result['radius'] = _operand(act['radius'])
        result['choice'] = _fillet_choice(source_stage, target_stage, act, result, params)
    elif kind not in _UNCHANGED:
        raise ValueError(f'构造动作 {kind!r} 无法镜像')
    return result


def reflect(source, target, params):
    """Reflect the editable definition, preserving IDs and directed edge distances."""
    result = deepcopy(target)
    if 'darts' in source or 'darts' in result:
        result['darts'] = deepcopy(source.get('darts',{}))
        for record in result['darts'].values():
            if 'tip_mm' in record:
                record['tip_mm'] = _xy(record['tip_mm'])
    for key in _CONTOUR:
        result[key] = deepcopy(source.get(key, []))
    for point in result['points']:
        point['x'], point['y'] = _xy((point['x'], point['y']))
        if 'offset' in point:
            point['offset'] = _xy(point['offset'])
        if 'formula' in point:
            for axis, value in point['formula'].items():
                point['formula'][axis] = _operand(value, axis == 'x')
    for edge in result['edges']:
        _edge(edge)

    operations = _operations(source)
    stage_sensitive = any(act['op'] == 'fillet' or
                          (act['op'] == 'set_edge' and act['values'].get('kind') == 'ARC'
                           and 'sweep' not in act['values']) for act in operations)
    source_stage = target_stage = None
    if stage_sensitive:
        source_stage, target_stage = model._base(source, params), model._base(result, params)
        model.enforce_tangencies(source_stage)
        model.enforce_tangencies(target_stage)
    reflected = []
    for act in operations:
        target_act = _reflect_action(act, source_stage, target_stage, params)
        reflected.append(target_act)
        if stage_sensitive:
            source_stage = _replay(source_stage, act, params)
            target_stage = _replay(target_stage, target_act, params)
    if 'operations' in source or 'operations' in target:
        result['operations'] = _retain_layout_ops(reflected, target)
    return result


def pair_for(document, piece_id):
    """Return (pair ID, counterpart ID) for a linked piece."""
    for key, record in document.get('mirror_pairs', {}).items():
        if piece_id == record['source']:
            return key, record['target']
        if piece_id == record['target']:
            return key, record['source']
    return None


def validate_pairs(document):
    pairs = document.get('mirror_pairs', {})
    if not isinstance(pairs, dict):
        raise ValueError('左右镜像关系格式无效')
    occupied = set()
    for key, row in pairs.items():
        if not isinstance(key, str) or not key or not isinstance(row, dict):
            raise ValueError('左右镜像关系标识无效')
        source, target = row.get('source'), row.get('target')
        if (not isinstance(source, str) or not isinstance(target, str) or source == target
                or source not in document['pieces'] or target not in document['pieces']
                or source in occupied or target in occupied):
            raise ValueError(f'镜像关系 {key} 的裁片已失效或重复')
        occupied.update((source, target))
