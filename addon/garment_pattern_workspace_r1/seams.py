"""Stable directed seam intervals on the evaluated net pattern, in millimetres."""

from collections import defaultdict
import math
from uuid import uuid4

from . import api, geometry


EASE_THRESHOLD_MM = .1
_EPS_MM = 1e-8
_SIDE_FIELDS = {'piece', 'edge', 'start_mm', 'end_mm', 'reverse', 'source_start', 'source_end',
                'chain', 'chain_sources'}
_RECORD_FIELDS = {'id', 'name', 'a', 'b', 'enabled', 'ease_confirmed', 'third_ply', 'force_sampling',
                  'fold_angle_deg', 'fold_strength', 'taping', 'stage'}
_METRIC_FIELDS = {'length_a_mm', 'length_b_mm', 'difference_mm', 'percent', 'needs_ease'}
_RESULT_FIELDS = _METRIC_FIELDS | {'valid', 'status', 'message', 'needs_ease_confirmation', 'approved_difference_mm'}
_CHANGES = {'FLIP', 'ENABLE', 'DISABLE', 'DELETE'}


def _id(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label}需要稳定的非空文字 ID。')
    return value


def _boolean(value, label):
    if not isinstance(value, bool):
        raise ValueError(f'{label}须为布尔值。')
    return value


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{label}须为有限数值。')
    try:
        converted = float(value)
    except OverflowError as error:
        raise ValueError(f'{label}须为有限数值。') from error
    if not math.isfinite(converted):
        raise ValueError(f'{label}须为有限数值。')
    return converted


def _edge_index(piece, edge_id):
    for index, edge in enumerate(piece['edges']):
        if edge['id'] == edge_id:
            return index
    raise ValueError(f'裁片 {piece["name"]} 的原边 {edge_id} 已失效，请重新指定配缝区间。')


def _edge_identity(piece, index):
    points = piece['points']
    return (piece['edges'][index]['id'], points[index]['id'], points[(index + 1) % len(points)]['id'])


def _bind(document, supplied, prior=None):
    if not isinstance(supplied, dict) or set(supplied) - _SIDE_FIELDS:
        raise ValueError('配缝侧须指定裁片、边、起止毫米和方向。')
    pid = _id(supplied.get('piece'), '配缝裁片')
    piece = document['pieces'].get(pid)
    if piece is None:
        raise ValueError(f'配缝裁片 {pid} 已失效，请重新选择。')
    chain = supplied.get('chain')
    if chain is not None:
        if not isinstance(chain, (list, tuple)) or not chain:
            raise ValueError('连续配缝须选取一条或多条外轮廓边。')
        chain = [_id(value, '连续配缝边') for value in chain]
        if len(set(chain)) != len(chain):
            raise ValueError('连续配缝不得重复选边。')
        if supplied.get('edge', chain[0]) != chain[0]:
            raise ValueError('连续配缝首边与选边顺序不一致。')
        edge_id = chain[0]
    else:
        if 'chain_sources' in supplied:
            raise ValueError('连续配缝的原边记录缺少边序列。')
        edge_id = _id(supplied.get('edge'), '配缝边')
    index = _edge_index(piece, edge_id)
    first, last = supplied.get('source_start'), supplied.get('source_end')
    if first is not None or last is not None:
        first, last = _id(first, '原边起点'), _id(last, '原边终点')
    elif (prior and (pid, edge_id) == (prior.get('piece'), prior.get('edge'))
          and prior.get('source_start') is not None and prior.get('source_end') is not None):
        first, last = prior['source_start'], prior['source_end']
    else:
        _, first, last = _edge_identity(piece, index)
    start, end = supplied.get('start_mm'), supplied.get('end_mm')
    result = {'piece': pid, 'edge': edge_id,
              'start_mm': _number(start, '配缝起点毫米') if start is not None else None,
              'end_mm': _number(end, '配缝终点毫米') if end is not None else None,
              'reverse': _boolean(supplied.get('reverse', False), '配缝反向'),
              'source_start': first, 'source_end': last}
    if chain is not None:
        sources = supplied.get('chain_sources')
        if sources is None and prior and prior.get('piece') == pid and prior.get('chain') == chain:
            sources = prior.get('chain_sources')
        if sources is None:
            sources = [_edge_identity(piece, _edge_index(piece, edge)) for edge in chain]
        if not isinstance(sources, (list, tuple)) or len(sources) != len(chain):
            raise ValueError('连续配缝的原边记录与边序列不一致。')
        bindings = []
        for edge, source in zip(chain, sources):
            if not isinstance(source, (list, tuple)) or len(source) != 3 or source[0] != edge:
                raise ValueError('连续配缝的原边记录与边序列不一致。')
            bindings.append([edge, _id(source[1], '原边起点'), _id(source[2], '原边终点')])
        result.update(chain=chain, chain_sources=bindings,
                      source_start=bindings[0][1], source_end=bindings[0][2])
    return result


def _edge_spans(piece, binding):
    start_index = _edge_index(piece, binding[0])
    if _edge_identity(piece, start_index)[1] == binding[1]:
        for shift in range(len(piece['edges'])):
            index = (start_index + shift) % len(piece['edges'])
            edge = piece['edges'][index]
            actual = _edge_identity(piece, index)
            if (actual != binding and not any(tuple(parent) == binding for parent in edge.get('split_sources', ()))):
                break
            yield index
            if actual[2] == binding[2]:
                return
    raise ValueError(f'裁片 {piece["name"]} 的边 {binding[0]} 拐点或分割来源已变更，请重新指定配缝区间。')


def _chain(piece, side):
    bindings = side.get('chain_sources') or ((side['edge'], side['source_start'], side['source_end']),)
    previous, visited = None, set()
    for binding in bindings:
        for index in _edge_spans(piece, tuple(binding)):
            if index in visited or previous is not None and (previous + 1) % len(piece['edges']) != index:
                raise ValueError(f'裁片 {piece["name"]} 的配缝须按外轮廓正向连续选边。')
            previous = index
            visited.add(index)
            yield index


def _resolve(document, side):
    side = _bind(document, side)
    piece = document['pieces'][side['piece']]
    source = []
    offset = 0.
    for index in _chain(piece, side):
        curve = geometry._curve(piece, index)
        length = curve.length()
        source.append((piece['edges'][index]['id'], curve, offset, length))
        offset += length
    if not math.isfinite(offset):
        raise ValueError(f'裁片 {piece["name"]} 的边 {side["edge"]}：沿边长度须为有限数值。')
    start = 0. if side['start_mm'] is None else side['start_mm']
    end = offset if side['end_mm'] is None else side['end_mm']
    if start < -_EPS_MM or end > offset + _EPS_MM or end - start <= _EPS_MM:
        raise ValueError(f'裁片 {piece["name"]} 的边 {side["edge"]}：配缝起止须递增，且在 0 至 {offset:.6g} mm 之间。')
    start, end = max(0., start), min(offset, end)
    spans = []
    for edge_id, curve, before, length in source:
        lo, hi = max(0., start - before), min(length, end - before)
        if hi - lo > _EPS_MM:
            spans.append((edge_id, curve, lo, hi))
    if not spans:
        raise ValueError(f'裁片 {piece["name"]} 的配缝区间须为正长。')
    if side['reverse']:
        spans = [(edge_id, curve, hi, lo) for edge_id, curve, lo, hi in reversed(spans)]
    return spans, end - start


def _parameters(spans):
    return [(edge_id, geometry._parameter_at_distance(curve, a), geometry._parameter_at_distance(curve, b))
            for edge_id, curve, a, b in spans]


def resolved_side(document, side):
    """Return ordered (current edge ID, start t, end t) in traversal direction."""
    spans, _ = _resolve(document, side)
    return _parameters(spans)


def sample_side(document, side, fraction):
    """Sample one directed interval by arc-length fraction in local chart millimetres."""
    return _sample_at(*_resolve(document, side), fraction)


def sample_side_fractions(document, side, fractions):
    """Resolve the original edge and its descendants once for a series of stations."""
    spans, total = _resolve(document, side)
    return [_sample_at(spans, total, fraction) for fraction in fractions]


def _sample_at(spans, total, fraction):
    fraction = _number(fraction, '配缝采样比例')
    if not 0. <= fraction <= 1.:
        raise ValueError('配缝采样比例须在 0 到 1 之间。')
    remaining = fraction * total
    for index, (_, curve, a, b) in enumerate(spans):
        length = abs(b - a)
        if remaining <= length or index == len(spans) - 1:
            distance = a + math.copysign(min(length, remaining), b - a)
            return curve.point(geometry._parameter_at_distance(curve, distance))
        remaining -= length


def _measure(document, a, b):
    a_spans, length_a = _resolve(document, a)
    b_spans, length_b = _resolve(document, b)
    if a['piece'] == b['piece'] and (a['edge'] == b['edge'] or
            {entry[0] for entry in a_spans}.intersection(entry[0] for entry in b_spans)):
        raise ValueError('同一裁片的同一条边不可与自己配缝。')
    difference = abs(length_a - length_b)
    percent = difference / min(length_a, length_b) * 100.
    if not math.isfinite(percent):
        raise ValueError('两侧配缝长度差超出可用的数值范围。')
    metrics = {'length_a_mm': length_a, 'length_b_mm': length_b, 'difference_mm': difference,
               'percent': percent, 'needs_ease': difference > EASE_THRESHOLD_MM + _EPS_MM}
    return metrics, a_spans, b_spans


def _ranges(side, spans):
    for edge_id, _, start, end in spans:
        yield (side['piece'], edge_id), min(start, end), max(start, end)


def _intersections(occupied, key, lo, hi):
    for start, end, sid, name in occupied.get(key, ()):
        if min(hi, end) - max(lo, start) > _EPS_MM:
            yield sid, name


def _conflict(name):
    return f'区间与启用的配缝「{name}」正长重叠，请改选区间或停用冲突配缝。'


def _ease_message(metrics):
    return (f'两侧长度相差 {metrics["difference_mm"]:.3f} mm（较短侧的 {metrics["percent"]:.2f}%），'
            '请主动确认将余量沿全段均分。')


def _third_ply_joints(document, records):
    """A through-seam has one named base and one independent third panel."""
    joints, errors = {}, {}
    children = defaultdict(list)
    head_children = defaultdict(list)
    for sid, row in records.items():
        link = row.get('third_ply')
        if link is None:
            continue
        if isinstance(link,dict) and set(link)=={'pleat_head'} and isinstance(link['pleat_head'],str):
            head = document.get('pleat_receivers',{}).get(link['pleat_head'])
            head_children[link['pleat_head']].append(sid)
            if head is None or row['a'] != head['receiver']:
                errors[sid] = '褶头夹缝须沿用已确认的整段接收带。'
            elif row['b']['piece'] in (head['piece'],head['receiver']['piece']):
                errors[sid] = '褶头的里层必须是另一片独立裁片。'
            elif any(k not in records or (row['enabled'] and not records[k]['enabled']) for k in head['seams']):
                errors[sid] = '请保留并先启用该褶头的全部接收缝段。'
            else:
                for k in head['seams']:
                    joints[frozenset((sid,k))] = row['a']['piece']
            continue
        if not isinstance(link, dict) or set(link) != {'base', 'coast'} or not isinstance(link['base'], str) or link['coast'] not in ('a','b'):
            errors[sid] = '三层同缝须指定基础缝及同一条 A 或 B 净边。'
            continue
        base = records.get(link['base'])
        children[link['base']].append(sid)
        if any(link['base'] in h['seams'] for h in document.get('pleat_receivers',{}).values()):
            errors[sid] = '折返层需要沿整段褶头接收带夹入。'
        elif base is None or base.get('third_ply') or row['a'] != base[link['coast']]:
            errors[sid] = '第三层须完整沿用基础缝所选的同向净边区间。'
        elif len({base['a']['piece'], base['b']['piece'], row['b']['piece']}) != 3:
            errors[sid] = '三层同缝需要三个不同的裁片。'
        elif row['enabled'] and not base['enabled']:
            errors[sid] = '请先启用基础缝，再启用第三层。'
        else:
            joints[frozenset((sid,link['base']))] = row['a']['piece']
    for base, ids in children.items():
        if len(ids) > 1:
            for sid in ids:
                errors[sid] = '该基础缝已有第三层，每条同缝只接三片。'
                joints.pop(frozenset((sid,base)), None)
    for ids in head_children.values():
        if len(ids)>1:
            for sid in ids:
                errors[sid] = '一个褶头接收带只接一片独立里层。'
    return joints, errors


def _assess(document, records):
    results, occupied, conflicts = {}, defaultdict(list), defaultdict(dict)
    joints, layer_errors = _third_ply_joints(document,records)
    head_lanes = {(head['receiver']['piece'],sid):group for group,head in document.get('pleat_receivers',{}).items()
                  for sid in head['seams']}
    for sid, record in records.items():
        row = results[sid] = dict(record, **dict.fromkeys(_METRIC_FIELDS))
        try:
            metrics, a_spans, b_spans = _measure(document, record['a'], record['b'])
            row.update(metrics)
        except ValueError as error:
            row.update(valid=False, status='INVALID' if record['enabled'] else 'DISABLED', message=str(error))
            if not record['enabled']:
                continue
            # An unresolved side must not free another still-resolvable active
            # interval for a new seam while the user repairs the first record.
            surviving = []
            for name in ('a', 'b'):
                try:
                    spans, _ = _resolve(document, record[name])
                    surviving.append((name, spans))
                except ValueError:
                    continue
        else:
            approved = record.get('approved_difference_mm')
            difference = metrics['length_b_mm'] - metrics['length_a_mm']
            changed = approved is not None and abs(difference - approved) > EASE_THRESHOLD_MM + _EPS_MM
            needs_confirmation = row['needs_ease'] and (not record['ease_confirmed'] or changed)
            row['needs_ease_confirmation'] = needs_confirmation
            row.update(valid=not needs_confirmation, status='DISABLED' if not record['enabled'] else
                       ('INVALID' if needs_confirmation else 'READY'),
                       message=_ease_message(row) if needs_confirmation else '')
            surviving = [('a', a_spans), ('b', b_spans)]
        if not record['enabled']:
            continue
        for side_name, spans in surviving:
            for key, lo, hi in _ranges(record[side_name], spans):
                for other_id, other_name in _intersections(occupied, key, lo, hi):
                    if sid == other_id:
                        continue
                    if joints.get(frozenset((sid,other_id))) == key[0]:
                        continue
                    group=head_lanes.get((key[0],sid))
                    if group is not None and group==head_lanes.get((key[0],other_id)):
                        continue
                    conflicts[sid][other_id] = other_name
                    conflicts[other_id][sid] = record['name']
                occupied[key].append((lo, hi, sid, record['name']))
    for sid, others in conflicts.items():
        messages = [results[sid]['message'], *map(_conflict, others.values())]
        results[sid].update(valid=False, status='INVALID', message=' '.join(filter(None, messages)))
    for sid, message in layer_errors.items():
        results[sid].update(valid=False, status='INVALID', message=message)
    return results, occupied


def evaluate(document, records):
    """Resolve saved dependencies without modifying their source records."""
    return _assess(document, records)[0]


def preview(scene, a, b, *, exclude=None, enabled=True):
    """Measure the proposed sides; an enabled interval must also be unoccupied."""
    document = api.view(scene)
    current = document['seams'].get(exclude, {})
    a = _bind(document, a, current.get('a'))
    b = _bind(document, b, current.get('b'))
    metrics, a_spans, b_spans = _measure(document, a, b)
    if _boolean(enabled, '配缝启用状态'):
        others = {sid: record for sid, record in document['seams'].items() if sid != exclude}
        _, occupied = _assess(document, others)
        joints = {}
        if current:
            proposed = dict(others)
            proposed[exclude] = dict(current,a=a,b=b)
            joints, errors = _third_ply_joints(document,proposed)
            if errors:
                raise ValueError(next(iter(errors.values())))
        for side, spans in ((a, a_spans), (b, b_spans)):
            for key, lo, hi in _ranges(side, spans):
                for owner, name in _intersections(occupied, key, lo, hi):
                    if joints.get(frozenset((owner,exclude))) == key[0]:
                        continue
                    raise ValueError(_conflict(name))
    return dict(metrics, a=a, b=b, a_spans=_parameters(a_spans), b_spans=_parameters(b_spans))


def _record(document, prior, supplied):
    if not isinstance(supplied, dict) or set(supplied) - (_RECORD_FIELDS | _RESULT_FIELDS):
        raise ValueError('配缝记录包含未知字段。')
    sid = _id(supplied.get('id'), '配缝')
    merged = {**prior, **{key: value for key, value in supplied.items() if key in _RECORD_FIELDS}}
    name = merged.get('name', f'配缝 {len(document["seams"]) + 1}')
    if not isinstance(name, str) or not name.strip():
        raise ValueError('配缝名称须为非空文字。')
    row = {'id': sid, 'name': name.strip(),
            'a': _bind(document, merged.get('a'), prior.get('a')),
            'b': _bind(document, merged.get('b'), prior.get('b')),
            'enabled': _boolean(merged.get('enabled', True), '配缝启用状态'),
            'ease_confirmed': _boolean(merged.get('ease_confirmed', False), '均分余量确认')}
    if merged.get('third_ply') is not None:
        row['third_ply'] = merged['third_ply']
    if merged.get('force_sampling') is not None:
        if (merged['force_sampling'] != 'matched_vertices' or not isinstance(row.get('third_ply'), dict)
                or set(row['third_ply']) != {'base', 'coast'}):
            raise ValueError('按同位网格点布置受力站仅用于指定了基础缝的三层同缝。')
        row['force_sampling'] = 'matched_vertices'
    if merged.get('fold_angle_deg') is not None:
        ang = _number(merged['fold_angle_deg'], '缝线翻折角 (°)')
        if not 0.0 <= ang <= 360.0:
            raise ValueError('缝线翻折角须在 0° 至 360° 之间。')
        if abs(ang - 180.0) > 1e-6 or merged.get('fold_strength'):
            row['fold_angle_deg'] = ang
    if merged.get('fold_strength') is not None:
        st = _number(merged['fold_strength'], '缝线翻折强度')
        if not 0.0 <= st <= 2.5:
            raise ValueError('缝线翻折强度须在 0 至 2.5 之间。')
        if st > 1e-6:
            row['fold_strength'] = st
            row.setdefault('fold_angle_deg', 180.0)
    if merged.get('taping') is not None:
        tap = _boolean(merged['taping'], '缝线止口牵条')
        if tap:
            row['taping'] = True
    if merged.get('stage') is not None:
        stg = merged['stage']
        if type(stg) is not int or not 0 <= stg <= 5:
            raise ValueError('分段启缝阶段须为 0 至 5 的整数。')
        if stg > 0:
            row['stage'] = stg
    if row['ease_confirmed']:
        if supplied.get('ease_confirmed') is True:
            metrics, _, _ = _measure(document, row['a'], row['b'])
            row['approved_difference_mm'] = metrics['length_b_mm'] - metrics['length_a_mm']
        elif 'approved_difference_mm' in prior:
            row['approved_difference_mm'] = prior['approved_difference_mm']
    return row


def prepare(document, original, operations):
    """Stage seam edits and assess all dependencies against the new evaluated paper."""
    if not isinstance(operations, (tuple, list)):
        raise ValueError('seam_actions 应为配缝操作列表。')
    records, checked = dict(original), set()
    for action in operations:
        if not isinstance(action, dict):
            raise ValueError('配缝操作须为记录。')
        op = action.get('op')
        if op == 'PUT' and set(action) == {'op', 'record'}:
            supplied = action['record']
            if not isinstance(supplied, dict):
                raise ValueError('配缝须为记录。')
            sid = _id(supplied.get('id'), '配缝')
            record = _record(document, records.get(sid, {}), supplied)
            _measure(document, record['a'], record['b'])
            records[sid] = record
            checked.add(sid)
        elif op in _CHANGES and set(action) == {'op', 'id'}:
            sid = _id(action['id'], '配缝')
            if sid not in records:
                raise ValueError(f'配缝 {sid} 已失效，请重新选择。')
            if op == 'DELETE':
                del records[sid]
            elif op == 'FLIP':
                row = records[sid]
                records[sid] = dict(row, b=dict(row['b'], reverse=not row['b']['reverse']))
                checked.add(sid)
            else:
                records[sid] = dict(records[sid], enabled=(op == 'ENABLE'))
                if op == 'ENABLE':
                    checked.add(sid)
        else:
            raise ValueError(f'未知配缝操作 {op!r}。')
    if operations:
        _, layer_errors = _third_ply_joints(document,records)
        if layer_errors:
            raise ValueError(next(iter(layer_errors.values())))
    evaluated = evaluate(document, records)
    for sid in checked:
        row = evaluated.get(sid)
        if row and row['enabled'] and not row['valid']:
            raise ValueError(f'配缝「{row["name"]}」：{row["message"]}')
    return records, evaluated


def put(scene, record, *, actor='agent'):
    """Create a seam or replace the supplied fields of its stable ID."""
    if not isinstance(record, dict):
        raise ValueError('配缝须为记录。')
    sid = record.get('id')
    if sid is None:
        sid = f'seam-{uuid4().hex}'
    result = api.commit(scene, {'seam_actions': [{'op': 'PUT', 'record': dict(record, id=sid)}]}, actor=actor)
    return dict(result, id=sid)


def attach_third_ply(scene, base_id, coast, incoming, *, name=None, id=None, ease_confirmed=False,
                     force_sampling=None, actor='agent'):
    document = api.read_source(scene)
    base = document['seams'].get(base_id)
    if base is None or coast not in ('a','b'):
        raise ValueError('请选择现有基础缝及其 A 或 B 岸。')
    if any(base_id in h['seams'] for h in document.get('pleat_receivers',{}).values()):
        raise ValueError('请从整段褶头接收带夹入里层。')
    record = dict(name=name or (base['name']+' · 第三层'), a=base[coast], b=incoming, ease_confirmed=ease_confirmed,
                  enabled=base['enabled'], third_ply=dict(base=base_id, coast=coast))
    if force_sampling is not None:
        record['force_sampling'] = force_sampling
    if id is not None:
        record['id'] = id
    return put(scene, record, actor=actor)


def attach_pleat_lining(scene, head_id, incoming, *, name=None, ease_confirmed=False, actor='agent'):
    doc = api.read_source(scene)
    head = doc.get('pleat_receivers',{}).get(head_id)
    if head is None:
        raise ValueError('请先将实际刀褶或工字褶连接到接收带。')
    return put(scene,dict(name=name or '褶头 · 接收带与里层同缝',a=head['receiver'],b=incoming,
                          ease_confirmed=ease_confirmed,third_ply=dict(pleat_head=head_id)),actor=actor)


def change(scene, id, action, *, actor='agent'):
    """Flip side B or enable, disable or delete an existing seam."""
    if not isinstance(action, str) or action not in _CHANGES:
        raise ValueError(f'未知配缝操作 {action!r}。')
    result = api.commit(scene, {'seam_actions': [{'op': action, 'id': id}]}, actor=actor)
    return dict(result, id=id)
