"""Button, buttonhole and fastening records in the original paper chart (mm)."""
from bisect import bisect_left
from copy import deepcopy
from itertools import accumulate
import math
from uuid import uuid4

from . import geometry, pins, worked_holes


TABLES = ('fasteners', 'fastener_pairs')
NAMES = {'BUTTON': '纽扣', 'HOLE': '扣眼'}


def _id(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('扣件和配对须有非空编号。')
    return value


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label}须为有限数值。')
    return float(value)


def evaluate(document, source):
    parts = {}
    for key, part in source.get('fasteners', {}).items():
        piece = document['pieces'].get(part['piece'])
        valid = piece is not None and pins._contains(piece, part['xy'])
        parts[key] = dict(part, valid=valid, reason='' if valid else '扣位已在净样外，请重新定位。')
    slots_by_piece = {}
    for record in parts.values():
        if record.get('worked'):
            slot = (record['id'], tuple(record['xy']), record['angle_deg'], record['size_mm'])
            slots_by_piece.setdefault(record['piece'], []).append(slot)
    result = dict(fasteners=parts)
    pieces = document['pieces']
    affected = slots_by_piece.keys() | {pid for pid,piece in pieces.items() if piece.get('worked_holes')}
    if affected:
        pieces = dict(pieces)
        for pid in affected & pieces.keys():
            piece = pieces[pid] = dict(pieces[pid])
            if pid in slots_by_piece:
                piece['worked_holes'] = sorted(slots_by_piece[pid])
            else:
                piece.pop('worked_holes', None)
        result['pieces'] = pieces
    for key, part in parts.items():
        if part['valid'] and part['piece'] in slots_by_piece:
            opening = worked_holes.opening_at(pieces[part['piece']], part['xy'], exclude=key)
            if opening:
                part.update(valid=False, opening_conflict=opening,
                            reason=f'「{part["name"]}」落在「{parts[opening]["name"]}」的开口内，请移到布面。')
    pairs = {}
    for key, row in source.get('fastener_pairs', {}).items():
        button = parts.get(row['button'])
        hole = parts.get(row['hole'])
        valid = bool(button and hole and button['valid'] and hole['valid']
                     and button['kind'] == 'BUTTON' and hole['kind'] == 'HOLE')
        pairs[key] = dict(row, valid=valid, reason='' if valid else '配对的纽扣或扣眼失效，请检查两岸。')
    result['fastener_pairs'] = pairs
    return result


def _put(document, parts, action):
    key = _id(action['id'])
    kind = action['kind']
    if kind not in NAMES:
        raise ValueError('请选择纽扣或扣眼。')
    old = parts.get(key, {})
    if old and old['kind'] != kind:
        raise ValueError('这个编号已用于另一类扣件。')
    piece_id = action['piece']
    piece = document['pieces'].get(piece_id)
    xy = action['xy']
    if not isinstance(xy, (list, tuple)) or len(xy) != 2:
        raise ValueError('扣位须有两个纸样毫米坐标。')
    xy = [_number(value, '扣位坐标') for value in xy]
    if piece is None or not pins._contains(piece, xy):
        raise ValueError('此处没有对应裁片的布面，请将扣位放回净样。')
    size = _number(action.get('size_mm', old.get('size_mm', 12. if kind == 'BUTTON' else 14.)), '扣件尺寸')
    angle = _number(action.get('angle_deg', old.get('angle_deg', 0.)), '角度')
    stem = _number(action.get('stem_mm', old.get('stem_mm', 2.)), '缝脚长度')
    if size <= 0 or stem < 0:
        raise ValueError('直径或扣眼长度须大于零，缝脚长度须大于或等于零。')
    name = action.get('name', old.get('name'))
    if name is None:
        names = {part['name'] for part in parts.values()}
        index = 1
        while f'{NAMES[kind]} {index}' in names:
            index += 1
        name = f'{NAMES[kind]} {index}'
    if not isinstance(name, str) or not name.strip():
        raise ValueError('扣件名称不能为空。')
    parts[key] = dict(id=key, name=name.strip(), kind=kind, piece=piece_id, xy=xy,
                      size_mm=size, angle_deg=angle % 360., stem_mm=stem)
    worked = action.get('worked', old.get('worked', False))
    if type(worked) is not bool or (worked and kind != 'HOLE'):
        raise ValueError('只有扣眼可启用实开槽。')
    if worked:
        parts[key]['worked'] = True
    layout_row = action.get('layout_row', old.get('layout_row'))
    if layout_row is not None:
        if not isinstance(layout_row, dict) or key.rpartition(':')[0] != layout_row.get('id'):
            raise ValueError('扣列编号与成员不一致。')
        slot = key.rpartition(':')[2]
        count = layout_row.get('count')
        if type(count) is not int or count < 2 or not slot.isdecimal() or not 1 <= int(slot) <= count:
            raise ValueError('扣件序号超出本列范围。')
        if layout_row.get('guide_kind') not in ('LINE', 'EDGE'):
            raise ValueError('扣列基准可以是片内线或净边。')
        start = _number(layout_row.get('start_mm'), '首端留距')
        end = _number(layout_row.get('end_mm'), '末端留距')
        if min(start, end) < 0:
            raise ValueError('扣列两端的留距须非负。')
        parts[key]['layout_row'] = dict(id=_id(layout_row['id']), count=count,
                                        guide=_id(layout_row.get('guide')), guide_kind=layout_row['guide_kind'],
                                        start_mm=start, end_mm=end)


def prepare(document, source, actions):
    parts = dict(source.get('fasteners', {}))
    pairs = dict(source.get('fastener_pairs', {}))
    for action in actions:
        key = _id(action['id'])
        op = action['op']
        if op == 'put':
            _put(document, parts, action)
        elif op == 'remove':
            if key not in parts:
                raise ValueError('找不到要删除的扣件。')
            del parts[key]
            pairs = {k: v for k, v in pairs.items() if key not in (v['button'], v['hole'])}
        elif op == 'pair':
            button, hole = action['button'], action['hole']
            if parts.get(button, {}).get('kind') != 'BUTTON' or parts.get(hole, {}).get('kind') != 'HOLE':
                raise ValueError('请先选一颗纽扣，再选与它配合的扣眼。')
            for endpoint in (button, hole):
                part = parts[endpoint]
                owner = document['pieces'].get(part['piece'])
                if owner is None or not pins._contains(owner, part['xy']):
                    raise ValueError(f'「{part["name"]}」已在净样外，请先重新定位。')
            for existing, row in pairs.items():
                if existing == key and (row['button'], row['hole']) != (button, hole):
                    raise ValueError('该配对编号已被占用，请明确解除旧配对后再换配。')
                if existing != key and (row['button'] == button or row['hole'] == hole):
                    raise ValueError(f'已有配对「{existing}」，请先解除旧配对。')
            pairs[key] = dict(id=key, button=button, hole=hole, closed=True)
        elif op == 'set_closed':
            if key not in pairs or type(action['closed']) is not bool:
                raise ValueError('请选择已配对扣件并指定扣合或解开。')
            pairs[key] = dict(pairs[key], closed=action['closed'])
        elif op == 'unpair':
            if key not in pairs:
                raise ValueError('找不到要解除的配对。')
            del pairs[key]
        else:
            raise ValueError(f'未知扣件操作「{op}」。')
    return dict(fasteners=parts, fastener_pairs=pairs)


def _apply(scene, action, actor):
    from . import api
    return api.commit(scene, {'fastener_actions': [action]}, actor=actor)


def inspect_fit(scene, identifier, *, compare=True):
    """Read current material anchor distance and optional two-panel closure comparisons."""
    from . import closure_fit
    return closure_fit.inspect_fit(scene, identifier, compare=compare)


def put(scene, piece, xy, *, kind, fastener_id=None, name=None, size_mm=None, angle_deg=None,
        stem_mm=None, worked=None, actor='agent'):
    from . import api
    key = uuid4().hex if fastener_id is None else _id(fastener_id)
    action = dict(op='put', id=key, piece=piece, xy=xy, kind=kind)
    action.update({k: v for k, v in dict(name=name, size_mm=size_mm, angle_deg=angle_deg,
                                          stem_mm=stem_mm, worked=worked).items() if v is not None})
    _apply(scene, action, actor)
    return deepcopy(api.view(scene)['fasteners'][key])


def pair(scene, button, hole, *, pair_id=None, actor='agent'):
    from . import api
    if pair_id is None:
        pair_id = next((k for k, row in api.view(scene)['fastener_pairs'].items()
                        if row['button'] == button and row['hole'] == hole), None)
    key = uuid4().hex if pair_id is None else _id(pair_id)
    _apply(scene, dict(op='pair', id=key, button=button, hole=hole), actor)
    return dict(api.view(scene)['fastener_pairs'][key])


def set_closed(scene, pair_id, closed, *, actor='agent'):
    from . import api
    _apply(scene, dict(op='set_closed', id=pair_id, closed=closed), actor)
    return dict(api.view(scene)['fastener_pairs'][pair_id])


def unpair(scene, pair_id, *, actor='agent'):
    return _apply(scene, dict(op='unpair', id=pair_id), actor)


def remove(scene, fastener_id, *, actor='agent'):
    return _apply(scene, dict(op='remove', id=fastener_id), actor)


def after_cut(source, working, split, choices):
    """Carry each fastening and its unique material anchor onto the chosen child."""
    from . import cut_geometry
    parts = dict(source.get('fasteners', {}))
    issues = []
    for key, part in parts.items():
        if part['piece'] != split['piece']:
            continue
        owner = cut_geometry.locate(split, part['xy'])
        issue_key = 'fastener:' + key
        if owner == 'CUT':
            owner = choices.get(issue_key)
            if owner not in ('A', 'B'):
                issues.append(dict(key=issue_key, kind='fastener', xy=part['xy'],
                                   message=f'「{part["name"]}」中心位于切线上，请选择保留扣件的一侧。',
                                   options=[dict(value=s, label=f'归 {s} 片') for s in ('A', 'B')]))
                continue
        if owner not in ('A', 'B'):
            issues.append(dict(key=issue_key, kind='fastener', xy=part['xy'], options=[],
                               message=f'「{part["name"]}」位于两张子片之外，请先重放或移除。'))
            continue
        parts[key] = dict(part, piece=split['pieces'][owner]['id'])
    if parts:
        working['fasteners'] = parts
    return issues


def row_actions(scene, piece, guide_id, *, kind, count, start_mm, end_mm, row_id,
                guide_kind='LINE', size_mm=None, angle_deg=None, stem_mm=None, allow_unpair=False):
    """Place count points equally along arc length, with insets from the two ends."""
    from . import api
    doc = api.view(scene)
    _id(row_id)
    if type(count) is not int or count < 2 or kind not in NAMES:
        raise ValueError('扣列至少需要两颗同类扣件。')
    start = _number(start_mm, '首端留距')
    end = _number(end_mm, '末端留距')
    if guide_kind == 'LINE':
        guide = doc['internal_lines'].get(guide_id)
        if not (guide and guide['piece'] == piece and guide['valid'] and not guide['closed']):
            raise ValueError('请选择本片上一条有效的开放片内线。')
        curves = [geometry._curve(guide, i) for i in range(len(guide['edges']))]
    elif guide_kind == 'EDGE':
        guide = doc['pieces'].get(piece)
        if not guide:
            raise ValueError('找不到扣列所在裁片。')
        curves = [geometry._curve(guide, i) for i, e in enumerate(guide['edges']) if e['id'] == guide_id]
        if not curves:
            raise ValueError('找不到扣列所用净边。')
    else:
        raise ValueError('扣列基准可以是片内线或净边。')
    ends = list(accumulate(curve.length() for curve in curves))
    if min(start, end) < 0 or start + end >= ends[-1]:
        raise ValueError('两端留距须非负，且总和小于基准线长度。')
    layout = dict(id=row_id, guide=guide_id, guide_kind=guide_kind, count=count,
                  start_mm=start, end_mm=end)
    parts = doc['fasteners']
    members = {key for key, part in parts.items() if part.get('layout_row', {}).get('id') == row_id}
    if any(parts[k]['piece'] != piece or parts[k]['kind'] != kind for k in members):
        raise ValueError('扣列的成员在不同裁片或属于其他类型，请分别编辑扣件。')
    options = {k: v for k, v in dict(size_mm=size_mm, angle_deg=angle_deg, stem_mm=stem_mm).items() if v is not None}
    result = []
    first = parts.get(f'{row_id}:1') if members else None
    for i in range(count):
        d = start + (ends[-1] - start - end) * (i / (count - 1))
        index = min(bisect_left(ends, d), len(ends) - 1)
        curve = curves[index]
        t = geometry._parameter_at_distance(curve, d - (ends[index-1] if index else 0.))
        key = f'{row_id}:{i+1}'
        values = {}
        if key not in parts and first is not None:
            values = {field:first[field] for field in ('size_mm', 'angle_deg', 'stem_mm')}
        values.update(options)
        result.append(dict(op='put', id=key, piece=piece, kind=kind,
                           xy=list(curve.point(t)), layout_row=layout, **values))
    wanted = {a['id'] for a in result}
    conflicts = wanted.intersection(parts) - members
    if conflicts:
        # Early files stored only the numbered parts. Adopt them on an exact replay.
        numbered = {k for k in parts if k.rpartition(':')[0] == row_id and k.rpartition(':')[2].isdecimal()}
        exact = not members and numbered == wanted and all(
            not parts[a['id']].get('layout_row') and parts[a['id']]['piece'] == piece
            and parts[a['id']]['kind'] == kind and math.dist(parts[a['id']]['xy'], a['xy']) <= 1e-6
            for a in result)
        if not exact:
            raise ValueError('编号已被其他扣件使用。旧版扣列请先用原数量、基准线与留距重放一次。')
    for key in sorted(members - wanted):
        if not allow_unpair and any(key in (p['button'], p['hole']) for p in doc['fastener_pairs'].values()):
            raise ValueError(f'减少数量会解除「{parts[key]["name"]}」的配对，请确认解除或先编辑配对。')
        result.append(dict(op='remove', id=key))
    return result
