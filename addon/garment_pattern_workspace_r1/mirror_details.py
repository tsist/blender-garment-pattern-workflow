"""Stage mirrored paper annotations and independent copies of selected seams."""

from hashlib import sha256
from math import isclose

from . import internal_lines, notches, seams


class DetailError(ValueError):
    def __init__(self, message, *, pair_id=None, piece_ids=(), record_id=None, point_id=None, edge_id=None,
                 issue_xy=None):
        super().__init__(message)
        self.pair_id = pair_id
        self.piece_ids = tuple(piece_ids)
        self.record_id = record_id
        self.point_id = point_id
        self.edge_id = edge_id
        self.issue_xy = issue_xy

    def as_dict(self):
        return dict(message=str(self), pair_id=self.pair_id, piece_ids=self.piece_ids, record_id=self.record_id,
                    point_id=self.point_id, edge_id=self.edge_id, issue_xy=self.issue_xy)


def _paired_id(kind, *identities):
    token = sha256('\0'.join(identities).encode('utf-8')).hexdigest()[:24]
    return f'mirror-{kind}-{token}'


def _reflect(xy):
    x, y = xy
    return [-x if x else 0., y]


def _partners(pairs):
    result = {}
    for key, pair in pairs.items():
        a, b = pair['source'], pair['target']
        if a == b or a in result or b in result:
            raise DetailError(f'镜像组「{key}」的裁片对应不唯一。', pair_id=key, piece_ids=(a, b))
        result[a], result[b] = (b, key), (a, key)
    return result


def _side(document, saved, destination):
    """Keep the same directed material traversal after reflecting the net outline."""
    original = seams._bind(document, saved)
    result = seams._bind(document, dict(original, piece=destination))
    source_spans, source_length = seams._resolve(document, original)
    target_spans, target_length = seams._resolve(document, result)
    if ([row[0] for row in source_spans] != [row[0] for row in target_spans]
            or not isclose(source_length, target_length, rel_tol=1e-8, abs_tol=1e-5)):
        raise ValueError(f'净边 {saved["edge"]} 的镜像区间无法唯一确定。')
    return result


def _binding_error(document, pair_id, pair, record, point, reason):
    source, target = pair['source'], pair['target']
    sides = '、'.join(f'「{document["pieces"][pid]["name"]}」' for pid in (source, target))
    bind = point['bind']['side']
    return DetailError(f'{sides}的片内线「{record["name"]}」点 {point["id"]} 引用净边 {bind["edge"]}：'
                       f'{reason} 请重新绑定或明确解绑，再重试。',
                       pair_id=pair_id, piece_ids=(source, target), record_id=record['id'],
                       point_id=point['id'], edge_id=bind['edge'], issue_xy=(point['x'], point['y']))


def _line(document, record, identity, destination, pair_id, pair):
    points = []
    for point in record['points']:
        x, y = _reflect((point['x'], point['y']))
        clone = dict(point, x=x, y=y)
        if 'bind' in point:
            try:
                bind = point['bind']
                clone['bind'] = dict(bind, side=_side(document, bind['side'], destination))
                internal_lines.bound_point(document, clone['bind'])
            except ValueError as exc:
                raise _binding_error(document, pair_id, pair, record, point, exc) from exc
        points.append(clone)
    edges = [dict(edge, c1=_reflect(edge['c1']), c2=_reflect(edge['c2']))
             if edge['kind'] == 'CUBIC' else dict(edge) for edge in record['edges']]
    return dict(record, id=identity, piece=destination, points=points, edges=edges)


def _notch(document, record, identity, destination, pair_id, pair):
    try:
        side = _side(document, record['side'], destination)
        clone = dict(record, id=identity, piece=destination, side=side)
        tested = notches._mark(document, clone)
        if not tested['valid']:
            raise ValueError(tested['message'])
        return clone
    except ValueError as exc:
        edge = record['side']['edge']
        pieces = pair['source'], pair['target']
        raise DetailError(f'裁片 {pieces[0]}、{pieces[1]} 的剪口「{record["name"]}」无法镜像到净边 {edge}：{exc}',
                          pair_id=pair_id, piece_ids=pieces, record_id=record['id'], edge_id=edge) from exc


def line_operations(actions):
    """Keep the local-only request flag out of the ordinary line validator."""
    converted = []
    for action in actions:
        if 'local_only' not in action:
            converted.append(action)
            continue
        if action['op'] != 'put' or not isinstance(action['local_only'], bool):
            raise DetailError('「仅本片」只适用于新画片内线。')
        converted.append({key: value for key, value in action.items() if key != 'local_only'})
    return converted


def _record_scope(table, before, a, b, kind, pair_id, pair, fresh, local):
    old = pair.get(kind, {})
    mapping = dict(old)
    reverse = {identity: source for source, identity in old.items()}
    for identities, owner in ((old, a), (reverse, b)):
        for identity in identities:
            if identity in table and table[identity]['piece'] != owner:
                raise DetailError('联动标记的所属裁片已经改变，请先解除联动。',
                                  pair_id=pair_id, piece_ids=(a, b), record_id=identity)
    changed = set()
    owners = {a, b}
    for identity in table.keys() | before.keys():
        current, previous = table.get(identity), before.get(identity)
        row = current or previous
        if row['piece'] in owners and (current != previous or (fresh and current is not None)):
            changed.add(identity)
    local.difference_update(identity for identity in changed if identity not in table)
    directions = {}
    for identity in sorted(changed):
        if identity in local:
            continue
        row = table.get(identity) or before[identity]
        piece = row['piece']
        if fresh and piece != a:
            continue
        key = identity if piece == a else reverse.get(identity)
        if key is None:
            if identity not in table:
                continue
            key = _paired_id(kind, pair_id, piece, identity)
            if key in table or key in mapping:
                raise DetailError(f'镜像组「{pair_id}」的 {kind} ID {key} 已存在。')
            mapping[key] = identity
        elif key not in mapping:
            if identity not in table:
                continue
            other = _paired_id(kind, pair_id, piece, identity)
            if other in table or other in reverse:
                raise DetailError(f'镜像组「{pair_id}」的 {kind} ID {other} 已存在。')
            mapping[key] = other
        directions.setdefault(key, set()).add(piece)
    return mapping, directions


def _link_records(document, table, before, pair_id, pair, kind, fresh, local):
    a, b = pair['source'], pair['target']
    translate = _line if kind == 'lines' else _notch
    mapping, directions = _record_scope(table, before, a, b, kind, pair_id, pair, fresh, local)
    changed = set()
    for key, owners in directions.items():
        other = mapping[key]
        owner = a if a in owners else b
        identity, destination, piece = (key, other, b) if owner == a else (other, key, a)
        current = table.get(identity)
        if len(owners) == 2:
            opposite = table.get(destination)
            reflected = translate(document, current, destination, piece, pair_id, pair) if current is not None else None
            if opposite != reflected:
                raise DetailError(f'镜像组「{pair_id}」两侧同时改动的标记不一致。',
                                  pair_id=pair_id, piece_ids=(a, b), record_id=identity)
            if current is None:
                mapping.pop(key)
            changed.update((a, b))
            continue
        if current is None:
            mapping.pop(key)
            if destination in table:
                del table[destination]
                changed.update((a, b))
            continue
        projected = translate(document, current, destination, piece, pair_id, pair)
        if table.get(destination) != projected:
            table[destination] = projected
            changed.update((a, b))
    return mapping, changed


def _validate_bound_lines(document, lines, pair_id, pair, paper_changed):
    owners = set((pair['source'], pair['target'])) & paper_changed
    if not owners:
        return
    for row in lines.values():
        if row['piece'] not in owners:
            continue
        for point in row['points']:
            if 'bind' not in point:
                continue
            try:
                internal_lines.bound_point(document, point['bind'])
            except ValueError as exc:
                raise _binding_error(document, pair_id, pair, row, point, exc) from exc


def _link_grain(arrows, before, pair, fresh):
    a, b = pair['source'], pair['target']
    edited = [pid for pid in (a, b) if before.get(pid) != arrows.get(pid)]
    if not (fresh or edited):
        return set()
    source = a if fresh or edited[0] == a else b
    target = b if source == a else a
    data = arrows.get(source)
    clone = (dict(data, origin=_reflect(data['origin']) if data['origin'] is not None else None,
                  direction=_reflect(data['direction']) if data['direction'] is not None else None)
             if data is not None else None)
    if clone == arrows.get(target):
        return {a, b} if len(edited) == 2 else set()
    if len(edited) == 2:
        raise DetailError('同一镜像组两侧的布纹或面料改动不一致。', piece_ids=(a, b))
    if clone is None:
        arrows.pop(target, None)
    else:
        arrows[target] = clone
    return {a, b}


def _seam_option(document, saved, partners):
    a, b = saved['a']['piece'], saved['b']['piece']
    aa, pair_a = partners[a]
    bb, pair_b = partners[b]
    return dict(id=saved['id'], name=saved['name'], pair_ids=[pair_a, pair_b],
                original_pieces=[a, b], copied_pieces=[aa, bb],
                a=_side(document, saved['a'], aa), b=_side(document, saved['b'], bb))


def copyable_seams(document, *, pair_ids=None):
    """List extant seams with unique mirrored counterparts on both shores."""
    partners = _partners(document.get('mirror_pairs', {}))
    selected = set(pair_ids) if pair_ids is not None else None
    pairs = document.get('mirror_pairs', {})
    result = []
    for saved in document.get('seams', {}).values():
        owners = saved['a']['piece'], saved['b']['piece']
        plan = document.get('notch_plans', {}).get(saved['id'])
        if not all(pid in partners for pid in owners) or saved.get('valid') is False:
            continue
        if plan and plan.get('enabled') and plan.get('valid') is False:
            continue
        if selected is not None and not any(partners[pid][1] in selected
                                            and pairs[partners[pid][1]]['source'] == pid for pid in owners):
            continue
        try:
            option = _seam_option(document, saved, partners)
            seams._measure(document, option['a'], option['b'])
        except ValueError:
            continue
        result.append(option)
    return sorted(result, key=lambda row: row['id'])


def _paired_marks(document, seam, candidate_pairs):
    spans_a, _ = seams._resolve(document, seam['a'])
    spans_b, _ = seams._resolve(document, seam['b'])
    left, right = (document['pieces'][seam[key]['piece']] for key in ('a', 'b'))
    for identity, row in candidate_pairs.items():
        a, b = (document['notches'].get(row[key]) for key in ('a', 'b'))
        if a is None or b is None:
            continue
        if any(notches._along(left, spans_a, aa) is not None and notches._along(right, spans_b, bb) is not None
               for aa, bb in ((a, b), (b, a))):
            yield identity, row


def _copy_seams(document, tables, options):
    seam_records, plans, pair_records = (tables[key] for key in ('seams', 'notch_plans', 'notch_pairs'))
    source_pairs = dict(pair_records)
    source_plans = dict(plans)
    mark_map = {}
    for pair in tables['mirror_pairs'].values():
        for a, b in pair.get('notches', {}).items():
            mark_map[a], mark_map[b] = b, a
    marked = {identity: notches._mark(document, row) for identity, row in tables['notches'].items()}
    checked = dict(document, notches=marked)
    copies = []
    for option in options:
        sid = option['id']
        source = seam_records[sid]
        destination = _paired_id('seam', sid, *option['copied_pieces'])
        if destination in seam_records:
            raise DetailError(f'配缝「{source["name"]}」的镜像副本已存在。', record_id=sid)
        seam_records[destination] = dict(source, id=destination, name=f'{source["name"]} · 镜像',
                                         a=option['a'], b=option['b'])
        pair_map = {}
        for identity, old in _paired_marks(checked, source, source_pairs):
            if not all(old[key] in mark_map for key in ('a', 'b')):
                raise DetailError(f'配缝「{source["name"]}」的剪口对应「{old["name"]}」缺少镜像标记。',
                                  record_id=identity, piece_ids=option['copied_pieces'])
            a, b = mark_map[old['a']], mark_map[old['b']]
            key = _paired_id('pair', identity, a, b)
            row = dict(old, id=key, a=a, b=b)
            other = next((pid for pid, previous in pair_records.items() if {previous['a'], previous['b']} == {a, b}), key)
            if other == key:
                pair_records[key] = row
            pair_map[identity] = other
        plan = source_plans.get(sid)
        if plan is not None:
            missing = set(plan['pairs']) - pair_map.keys()
            if missing:
                raise DetailError(f'配缝「{source["name"]}」的分段对应 {sorted(missing)} 无法迁移。', record_id=sid)
            confirmed = [dict(segment, start_pair=pair_map.get(segment['start_pair']),
                              end_pair=pair_map.get(segment['end_pair']),
                              marks=[mark_map[mark] if mark is not None else None for mark in segment['marks']])
                         for segment in plan['confirmed']]
            plans[destination] = dict(plan, pairs=[pair_map[key] for key in plan['pairs']], confirmed=confirmed)
        copies.append((destination, option))
    if copies:
        checked['seams'] = seams.evaluate(checked, seam_records)
        notches.evaluate(checked, tables)
        for sid, option in copies:
            row = checked['seams'][sid]
            plan = checked['notch_plans'].get(sid)
            if (row['enabled'] and not row['valid']) or (plan and plan['enabled'] and not plan['valid']):
                reason = row['message'] or plan['message']
                raise DetailError(f'配缝「{option["name"]}」无法复制：{reason}', record_id=option['id'],
                                  piece_ids=option['copied_pieces'])
    return {pid for _, option in copies for pid in option['copied_pieces']}


def stage(raw, working, evaluated, *, created=(), paper_changed=(), line_actions=(), locked=()):
    """Return copy-on-write tables and affected owners; call only on an uncommitted document."""
    pairs = working.get('mirror_pairs', {})
    if not pairs:
        return {}, set()
    _partners(pairs)
    tables = {key: dict(working[key]) for key in ('internal_lines', 'notches', 'notch_pairs', 'notch_plans',
                                                  'seams', 'grains')}
    updated = tables['mirror_pairs'] = dict(pairs)
    paper_changed = set(paper_changed)
    additions = {row['id']: row for row in created}
    requested_local = {row['record']['id'] for row in line_actions if row.get('local_only')}
    if requested_local & raw['internal_lines'].keys():
        raise DetailError('「仅本片」只适用于新画片内线。')
    changed = set()
    for pair_id, pair in pairs.items():
        a, b = pair['source'], pair['target']
        fresh = pair_id in additions
        owners = {a, b}
        local = set(pair.get('local_lines', ()))
        local.update(identity for identity in requested_local
                     if tables['internal_lines'].get(identity, {}).get('piece') in owners)
        lines, line_owners = _link_records(evaluated, tables['internal_lines'], raw['internal_lines'],
                                           pair_id, pair, 'lines', fresh, local)
        marks, mark_owners = _link_records(evaluated, tables['notches'], raw['notches'],
                                           pair_id, pair, 'notches', fresh, set())
        _validate_bound_lines(evaluated, tables['internal_lines'], pair_id, pair, paper_changed)
        grain_owners = _link_grain(tables['grains'], raw['grains'], pair, fresh)
        changed.update(line_owners | mark_owners | grain_owners)
        next_pair = dict(pair, lines=lines, notches=marks, local_lines=sorted(local))
        if fresh or 'lines' in pair or lines or marks or local:
            updated[pair_id] = next_pair
    tables['notch_pairs'] = {key: row for key, row in tables['notch_pairs'].items()
                             if all(row[side] in tables['notches'] for side in ('a', 'b'))}
    selected = {sid for row in created for sid in row.get('seams', ())}
    if selected:
        reviewed = dict(evaluated, mirror_pairs=updated)
        options = {row['id']: row for row in copyable_seams(reviewed, pair_ids=additions)}
        missing = selected - options.keys()
        if missing:
            raise DetailError(f'这些配缝没有可唯一确定的镜像对岸：{sorted(missing)}。')
        changed.update(_copy_seams(reviewed, tables, [options[key] for key in sorted(selected)]))
    denied = changed.intersection(locked)
    if denied:
        names = '、'.join(evaluated['pieces'][pid]['name'] for pid in sorted(denied))
        raise DetailError(f'镜像联动将影响锁定裁片 {names}，已保留原状。', piece_ids=sorted(denied))
    return tables, changed
