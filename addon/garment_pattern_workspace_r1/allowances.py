"""Author manufacturing widths on directed net edges. Simulation always uses the original net."""
from copy import deepcopy
from hashlib import sha256
import json
import math
from numbers import Real

from . import api, geometry, mirror_core, seams


def _blank():
    return {'edges': {}, 'corners': {}, 'notches': {}}


def _mm(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError('缝份、刀深和双刀间距须为非负的有限毫米数。')
    return float(value)


def _portion(row, start, end):
    width, rise = row['start_mm'], row['end_mm'] - row['start_mm']
    return dict(start_mm=width + rise * start, end_mm=width + rise * end, enabled=row['enabled'])


def _current(piece, source, edge_edits=None):
    """Resolve each parent by its directed endpoints, preserving a taper across exact edge splits."""
    out = _blank()
    out['corners'] = dict(source.get('corners', {}))
    out['notches'] = deepcopy(source.get('notches', {}))
    for key, row in source.get('edges', {}).items():
        binding = source.get('bindings', {}).get(key)
        if binding is None:
            out['edges'][key] = dict(row)
            continue
        try:
            indices = list(seams._edge_spans(piece, (key, *binding)))
        except ValueError as error:
            # A topology change can preserve an edge ID but retire its former endpoints.
            # Let the explicit edit remove it or rebind its widths to the current edge.
            if edge_edits is None or key not in edge_edits:
                from .allowance_geometry import AllowanceError
                i = next((i for i,e in enumerate(piece['edges']) if e['id'] == key), None)
                if i is None:
                    xy = next((geometry._xy(p) for p in piece['points'] if p['id'] in binding), None)
                    detail = '已移除。请清除这个失效的缝份设置，再选择当前净边。'
                else:
                    xy = geometry._curve(piece, i).point(.5)
                    detail = '的端点已改变。请选中当前净边重新指定缝份，或移除旧设置。'
                raise AllowanceError(f'裁片「{piece["name"]}」的缝份净边 {key}{detail}',
                                     edges=(key,), points=binding, xy=xy) from error
            if edge_edits[key] is not None:
                out['edges'][key] = dict(row)
            continue
        if len(indices) == 1:
            out['edges'][key] = dict(row)
            continue
        lengths = [geometry.edge_length(piece, i) for i in indices]
        total, offset = sum(lengths), 0.
        for i, length in zip(indices, lengths):
            out['edges'][piece['edges'][i]['id']] = _portion(row, offset / total, (offset + length) / total)
            offset += length
    return out


def _bind(piece, record):
    ends = {e['id']: [piece['points'][i]['id'], piece['points'][(i + 1) % len(piece['points'])]['id']]
            for i, e in enumerate(piece['edges'])}
    return dict(record, bindings={key: ends[key] for key in record['edges']})


def _merge(record, changes, piece, document):
    if not isinstance(changes, dict) or set(changes) - record.keys():
        raise ValueError('缝份修改须按净边、共角或剪口编号提交。')
    owners = {'edges': {e['id'] for e in piece['edges']}, 'corners': {p['id'] for p in piece['points']},
              'notches': {k for k, v in document['notches'].items() if v['piece'] == piece['id']}}
    for field, edits in changes.items():
        if not isinstance(edits, dict):
            raise ValueError('请按稳定编号提交缝份设置。')
        for key, edit in edits.items():
            if edit is None:
                record[field].pop(key, None)
                continue
            if key not in owners[field]:
                raise ValueError(f'裁片「{piece["name"]}」找不到 {key}，请重选。')
            if field == 'corners':
                if edit not in ('MITER', 'BEVEL', 'FOLD_PREV', 'FOLD_NEXT'):
                    raise ValueError(f'共角 {key} 的处理方式无效。')
                record[field][key] = edit
                continue
            defaults = dict(start_mm=10., end_mm=10., enabled=True) if field == 'edges' else dict(depth_mm=3., double_spacing_mm=0.)
            if not isinstance(edit, dict) or set(edit) - defaults.keys():
                raise ValueError(f'{key} 的数值字段无效。')
            row = dict(record[field].get(key, defaults))
            for name, value in edit.items():
                if name == 'enabled':
                    if not isinstance(value, bool):
                        raise ValueError('启用缝份须选开或关。')
                    row[name] = value
                else:
                    row[name] = _mm(value)
            record[field][key] = row
    return record


def _resolved(document, pid, source, *, strict):
    from . import allowance_geometry
    piece = document['pieces'][pid]
    try:
        record = _current(piece, source)
        marks = []
        for key, row in document['notches'].items():
            if row['piece'] != pid:
                continue
            if not row.get('valid'):
                edge_id = row['side']['edge']
                side_edges = row['side'].get('chain') or (edge_id,)
                needs_cut = any(r['enabled'] and max(r['start_mm'], r['end_mm']) > 0
                                for eid in side_edges if (r := record['edges'].get(eid)))
                if needs_cut or key in record['notches']:
                    raise allowance_geometry.AllowanceError(
                        f'裁片「{piece["name"]}」的刀口 {key} 无法定位。{row["message"]}',
                        edges=side_edges, mark_id=key, xy=row.get('xy'))
                continue
            marks.append(dict(row, **record['notches'].get(key, {})))
        shape = allowance_geometry.evaluate(piece, record, marks)
        if not shape.get('valid', True):
            raise ValueError(shape.get('message') or '裁剪线无效。')
        return record, shape
    except ValueError as exc:
        if strict:
            raise
        return source, dict(valid=False, outline=[], edges={}, corners={}, notches=[], message=str(exc),
                            edge_ids=list(getattr(exc,'edge_ids',())), point_ids=list(getattr(exc,'point_ids',())),
                            xy=getattr(exc,'xy',None), mark_id=getattr(exc,'mark_id',None), gap_mm=getattr(exc,'gap_mm',None))


def evaluate_all(document, table):
    return {pid: _resolved(document, pid, record, strict=False)[1]
            for pid, record in table.items() if pid in document['pieces']}


def _mirror(source, relation, pid):
    mapping = relation.get('notches', {})
    if pid != relation['source']:
        mapping = {v: k for k, v in mapping.items()}
    return dict(deepcopy(source), notches={mapping[k]: dict(row) for k, row in source['notches'].items() if k in mapping})


def mirror_new(working, entries):
    table = dict(working.get('allowances', {}))
    for entry in entries:
        pair = working['mirror_pairs'][entry['id']]
        pid, target = pair['source'], pair['target']
        if pid in table:
            table[target] = _mirror(table[pid], pair, pid)
    working['allowances'] = table


def prepare(scene, pid, changes, *, actor='agent', expected_revision=None, operation_id=None, write=False):
    if actor not in ('ui', 'agent'):
        raise ValueError('未知的缝份操作入口。')
    if write and actor == 'agent' and api.is_edit_locked(scene):
        raise ValueError('整件服装正在人工编辑，请先结束编辑再交给 agent。')
    raw, prior = api._entry(scene)
    if pid not in prior['pieces']:
        raise ValueError('所选裁片已失效，请重选。')
    table = dict(raw.get('allowances', {}))
    saved = table.get(pid, _blank())
    digest = None
    if operation_id is not None:
        seams._id(operation_id, '缝份操作')
        digest = sha256(json.dumps([pid,changes],sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        stored = raw.get('allowance_edits', {}).get(operation_id)
        if stored is not None:
            if digest != stored:
                raise ValueError('此缝份操作编号已用于另一笔修改。')
            record, shape = _resolved(prior, pid, saved, strict=False)
            return deepcopy(dict(piece_id=pid,source=record,geometry=shape,revision=raw['revision'],already_applied=True))
    if expected_revision is not None:
        api._check_version(raw, dict(expected_revision=expected_revision))
    relation = mirror_core.pair_for(raw, pid)
    owners = [pid, relation[1]] if relation else [pid]
    if locked := api._locked_pieces(scene).intersection(owners):
        raise ValueError('请先解锁裁片：' + '、'.join(prior['pieces'][k]['name'] for k in sorted(locked)))
    edge_edits = changes.get('edges') if isinstance(changes, dict) else None
    resolved = _current(prior['pieces'][pid], saved, edge_edits if isinstance(edge_edits, dict) else None)
    record = _merge(resolved, changes, prior['pieces'][pid], prior)
    table[pid] = _bind(prior['pieces'][pid], record)
    if relation:
        table[relation[1]] = _mirror(table[pid], raw['mirror_pairs'][relation[0]], pid)
    results = dict(prior.get('allowances', {}))
    for owner in owners:
        _, results[owner] = _resolved(prior, owner, table[owner], strict=True)
    reply = dict(piece_id=pid,source=record,geometry=results[pid],revision=raw['revision'],affected=owners)
    if not write:
        return deepcopy(reply)
    for owner in owners:
        if not any(table[owner][field] for field in ('edges','corners','notches')):
            table.pop(owner, None)
            results.pop(owner, None)
    if table == raw.get('allowances', {}) and operation_id is None:
        return deepcopy(reply)
    updated = dict(raw, allowances=table, revision=raw['revision']+1)
    if operation_id is not None:
        updated['allowance_edits'] = {**raw.get('allowance_edits', {}), operation_id:digest}
    document = dict(prior, revision=updated['revision'], allowances=results)
    from . import piece_mesh
    import bpy
    piece_mesh.store_with_meshes(scene, api._dump(updated), document, {})
    api._cache[scene.as_pointer()] = updated, document
    scene.update_tag()
    if not bpy.app.background and bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message='服装打板 · 修改缝份')
    if actor == 'agent':
        api._announce(scene, [prior['pieces'][k]['name'] for k in owners])
    api._redraw(scene)
    return deepcopy(dict(reply, revision=updated['revision']))


def _bridge(incoming, outgoing):
    if incoming is None and outgoing is None:
        return None
    if incoming and outgoing and not incoming['enabled'] and not outgoing['enabled']:
        return dict(start_mm=incoming['end_mm'], end_mm=outgoing['start_mm'], enabled=False)
    return dict(start_mm=incoming['end_mm'] if incoming and incoming['enabled'] else 0.,
                end_mm=outgoing['start_mm'] if outgoing and outgoing['enabled'] else 0., enabled=True)


def _same_width(a, b):
    if a is None or b is None:
        return a is b
    return (a['enabled'] == b['enabled'] and abs(a['start_mm'] - b['start_mm']) < 1e-5
            and abs(a['end_mm'] - b['end_mm']) < 1e-5)


def _merge_spans(eid, spans, length):
    """A merged edge can represent one linear taper. Check the intermediate width stations."""
    spans.sort(key=lambda item: item[0])
    if not any(row for _, _, row in spans):
        return None
    zero = dict(start_mm=0., end_mm=0., enabled=True)
    first, last = spans[0][2] or zero, spans[-1][2] or zero
    row = dict(start_mm=first['start_mm'], end_mm=last['end_mm'], enabled=first['enabled'])
    for start, end, part in spans:
        if not _same_width(part or zero, _portion(row, start / length, end / length)):
            raise ValueError(f'净边 {eid} 合并后有不同的缝份变化，请先统一各段宽度，再移除或调整褶裥。')
    return row


def migrate_material(working, original, changed, edge_map):
    """Map widths on surviving cloth through a dart transfer or a pleat insertion/removal."""
    pid = original['id']
    saved = working.get('allowances', {}).get(pid)
    if saved is None:
        return
    record = _current(original, saved)
    new = _blank()
    new['notches'] = deepcopy(record['notches'])
    vertices = {p['id'] for p in changed['points']}
    for key, mode in record['corners'].items():
        if key not in vertices and mode != 'MITER':
            raise ValueError(f'共角 {key} 随修版消失，请先将这个裁角恢复为延长交角。')
        if key in vertices:
            new['corners'][key] = mode
    source_ids = [e['id'] for e in original['edges']]
    dest_ids = [e['id'] for e in changed['edges']]
    grouped = {}
    for i, eid in enumerate(source_ids):
        row = record['edges'].get(eid)
        spans = edge_map.get(eid, ())
        if row and not spans:
            bridge = _bridge(record['edges'].get(source_ids[i-1]), record['edges'].get(source_ids[(i+1)%len(source_ids)]))
            if not _same_width(row, bridge):
                raise ValueError(f'净边 {eid} 有单独缝份，移除褶裥会删除这条边。请先清除该边的缝份设置。')
        length = geometry.edge_length(original, i) if row else None
        for span in spans:
            portion = _portion(row, span['source_start_mm']/length, span['source_end_mm']/length) if row else None
            grouped.setdefault(span['edge'], []).append((span['destination_start_mm'], span['destination_end_mm'], portion))
    for i,eid in enumerate(dest_ids):
        spans = grouped.get(eid)
        if spans:
            part = spans[0][2] if len(spans) == 1 else _merge_spans(eid, spans, geometry.edge_length(changed, i))
            if part is not None:
                new['edges'][eid] = part
    for i,eid in enumerate(dest_ids):
        if eid not in grouped:
            bridge = _bridge(new['edges'].get(dest_ids[i-1]), new['edges'].get(dest_ids[(i+1)%len(dest_ids)]))
            if bridge is not None:
                new['edges'][eid] = bridge
    working['allowances'] = {**working['allowances'], pid: _bind(changed, new)}


def after_cut(prior, working, split, pid):
    """Carry only the original material rim to the two children. Each new cut starts at zero width."""
    saved = working.get('allowances', {}).get(pid)
    if saved is None:
        return
    original = prior['pieces'][pid]
    source = _current(original, saved)
    children = {p['id']: p for p in split['evaluated_pieces'].values()}
    records = {owner: _blank() for owner in children}
    for key, row in source['edges'].items():
        length = geometry.edge_length(original, seams._edge_index(original,key))
        for fragment in split['edge_map'][key]:
            start, end = fragment['source_start_mm']/length, fragment['source_end_mm']/length
            records[fragment['piece']]['edges'][fragment['edge']] = _portion(row, start, end)
    table = dict(working['allowances'])
    table.pop(pid)
    for owner, child in children.items():
        keys = {p['id'] for p in child['points']}
        record = records[owner]
        record['corners'] = {k: v for k,v in source['corners'].items() if k in keys}
        record['notches'] = {k: v for k,v in source['notches'].items()
                             if working['notches'].get(k,{}).get('piece') == owner}
        if any(record.values()):
            table[owner] = _bind(child, record)
    working['allowances'] = table
