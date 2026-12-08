"""Paper-edge notch marks, pairing and explicit per-segment sewing confirmations."""
import math
from uuid import uuid4

from . import api, geometry, seams


TABLES = ('notches', 'notch_pairs', 'notch_plans')
EPS_MM = 1e-7
CONFIRMATION_MM = 0.1


def _next_name(table, label):
    names = {item['name'] for item in table.values()}
    n = 1
    while f'{label} {n}' in names:
        n += 1
    return f'{label} {n}'


def _mark(doc, saved):
    row = dict(saved, xy=None, edge=None, t=None, edge_mm=None, vertex=None, message='', valid=False)
    try:
        spans, total = seams._resolve(doc, saved['side'])
        distance = saved['distance_mm']
        if not -EPS_MM <= distance <= total + EPS_MM:
            raise ValueError(f'距起端 {distance:.3f} mm 超出当前净边 {total:.3f} mm，请改距离或重放。')
        remaining = min(total, max(0., distance))
        for i, (edge_id, curve, start, end) in enumerate(spans):
            length = abs(end-start)
            if remaining > length + EPS_MM and i < len(spans)-1:
                remaining -= length
                continue
            pos = start + math.copysign(min(remaining, length), end-start)
            t = geometry._parameter_at_distance(curve, pos)
            row.update(valid=True, edge=edge_id, edge_mm=pos, t=t, xy=list(curve.point(t)))
            if t <= 1e-10 or t >= 1.-1e-10:
                piece = doc['pieces'][row['piece']]
                j = seams._edge_index(piece, edge_id)
                row['vertex'] = piece['points'][(j + int(t > .5)) % len(piece['points'])]['id']
            break
    except ValueError as error:
        row['message'] = f'{saved["name"]}：{error}'
    return row


def _along(piece, spans, mark):
    """Distance on this specific directed path; shared boundary vertices have stable IDs."""
    if mark['piece'] != piece['id'] or not mark['valid']:
        return None
    offset = 0.
    for eid, curve, lo, hi in spans:
        lower, upper = sorted((lo,hi))
        position = mark['edge_mm'] if eid == mark['edge'] else None
        if position is None and mark['vertex'] is not None:
            i = seams._edge_index(piece, eid)
            _, left, right = seams._edge_identity(piece, i)
            if mark['vertex'] == left:
                position = 0.
            elif mark['vertex'] == right:
                position = curve.length()
        if position is not None and lower-EPS_MM <= position <= upper+EPS_MM:
            return offset + abs(min(upper,max(lower,position))-lo)
        offset += abs(hi-lo)
    return None


def _problem(row, message, *pair_ids):
    row.update(valid=False, message=message, conflicts=list(pair_ids))
    return row


def _plan(doc, sid, saved):
    enabled = saved['enabled']
    pairs = saved['pairs']
    row = dict(seam=sid, enabled=enabled, pairs=list(pairs), valid=True, message='', stations=[],
               segments=[], conflicts=[], needs_confirmation=False)
    seam = doc['seams'].get(sid)
    if not seam:
        return _problem(row,'配缝已失效，请重新选择。')
    if not pairs:
        return _problem(row,'请先选择至少一对剪口。')
    try:
        sides = [(doc['pieces'][s['piece']], *seams._resolve(doc, s)) for s in (seam['a'],seam['b'])]
    except ValueError as error:
        return _problem(row,str(error))
    stations = []
    for key in pairs:
        pair = doc['notch_pairs'].get(key)
        if not pair:
            return _problem(row,f'配对 {key} 已删除，请重配或停用分段对位。',key)
        left, right = (doc['notches'][pair[field]] for field in ('a','b'))
        for mark in (left,right):
            if not mark['valid']:
                return _problem(row,mark['message'],key)
        candidates = []
        for a,b in ((left,right),(right,left)):
            da = _along(sides[0][0], sides[0][1], a)
            db = _along(sides[1][0], sides[1][1], b)
            if da is not None and db is not None:
                candidates.append((da, db, key, a['id'], b['id']))
        if len(candidates) != 1:
            return _problem(row,f'{pair["name"]} 的两个剪口须各在这条缝的一岸。',key)
        stations.append(candidates[0])
    stations.sort()
    la,lb = sides[0][2],sides[1][2]
    stations = [(0.,0.,None,None,None),*stations,(la,lb,None,None,None)]
    previous = {(item['start_pair'],item['end_pair']):item for item in saved.get('confirmed',())}
    for a,b in zip(stations,stations[1:]):
        da,db = b[0]-a[0],b[1]-a[1]
        if min(da,db) <= EPS_MM:
            keys = [key for key in (a[2],b[2]) if key is not None]
            names = '、'.join(doc['notch_pairs'][key]['name'] for key in keys)
            return _problem(row,f'{names} 的对应顺序交叉或落点重合，请重配或停用分段对位。',*keys)
        accepted = previous.get((a[2],b[2]),{})
        difference = db-da
        ids = [a[3],a[4],b[3],b[4]]
        mm = accepted.get('difference_mm')
        changed = (mm is None or ids != accepted.get('marks') or abs(difference-mm) > CONFIRMATION_MM + 1e-8)
        row['segments'].append(dict(start_pair=a[2],end_pair=b[2],length_a_mm=da,length_b_mm=db,
                                    difference_mm=difference,confirmed_mm=mm,marks=ids,changed=changed))
    row['stations'] = [[a/la,b/lb] for a,b,*_ in stations]
    row['needs_confirmation'] = any(s['changed'] for s in row['segments'])
    if enabled and row['needs_confirmation']:
        numbers = '、'.join(str(i) for i,seg in enumerate(row['segments'],1) if seg['changed'])
        row.update(valid=False, message=f'配缝「{seam["name"]}」第 {numbers} 段的分配已变，请重新确认后试缝。')
    return row


def inspect_plan(document, seam_id, pair_ids):
    """Evaluate the requested pairing without changing a simulation or saving an edit."""
    old = document['notch_plans'].get(seam_id,{})
    accepted = old.get('confirmation',[])
    return _plan(document,seam_id,dict(enabled=old.get('enabled',False),pairs=_ids(pair_ids),confirmed=accepted))


def _ids(values):
    if not isinstance(values,(list,tuple)) or any(not isinstance(s,str) or not s.strip() for s in values):
        raise ValueError('请选择剪口配对 ID 列表。')
    if len(set(values)) != len(values):
        raise ValueError('同一剪口对不能在一道缝中重复使用。')
    return list(values)


def evaluate(doc, source):
    doc['notches'] = {k:_mark(doc,v) for k,v in source['notches'].items()}
    doc['notch_pairs'] = dict(source['notch_pairs'])
    doc['notch_plans'] = {sid:dict(_plan(doc,sid,saved), confirmation=saved.get('confirmed',[]))
                          for sid,saved in source['notch_plans'].items() if sid in doc['seams']}


def _write_mark(doc, marks, action, key):
    old = marks.get(key,{})
    name = action.get('name') or old.get('name') or _next_name(marks,'剪口')
    anchor = action.get('side',old.get('side'))
    if not anchor:
        raise ValueError('放剪口需要指定有向净边。')
    previous = old.get('side')
    if previous and 'side' in action:
        try:
            seams._resolve(doc, previous)
        except ValueError:
            # Explicitly picking a current edge repairs a retired directed edge reference.
            previous = None
    side = seams._bind(doc,anchor,previous)
    mm = seams._number(action.get('distance_mm',old.get('distance_mm')), '剪口沿边距离')
    record = dict(id=key, name=seams._id(name,'剪口名称'), piece=side['piece'], side=side, distance_mm=mm)
    checked = _mark(doc,record)
    if not checked['valid']:
        raise ValueError(checked['message'])
    marks[key] = record
    doc['notches'][key] = checked


def _write_pair(marks, pairs, action, key):
    a,b = action['a'],action['b']
    if a==b or not all(marks.get(k, {}).get('valid') for k in (a,b)):
        raise ValueError('请选择两个不同的有效剪口。')
    if any(other!=key and {p['a'],p['b']}=={a,b} for other,p in pairs.items()):
        raise ValueError('这两个剪口已经配对。')
    name = action.get('name') or pairs.get(key,{}).get('name') or _next_name(pairs,'对位')
    pairs[key] = dict(id=key,name=seams._id(name,'配对名称'),a=a,b=b)


def _write_plan(doc, plans, action):
    sid = action['seam']
    if sid not in doc['seams']:
        raise ValueError('请先选定有效配缝。')
    old = plans.get(sid,{'enabled':False,'pairs':[],'confirmed':[]})
    mode = action['mode']
    if mode=='disable':
        if sid in plans:
            plans[sid] = dict(old,enabled=False)
        return
    if mode not in ('preview','apply'):
        raise ValueError('分段方案操作无效。')
    entry = dict(old, pairs=_ids(action.get('pairs',old['pairs'])))
    if mode=='apply':
        checked = _plan(doc,sid,dict(entry,enabled=False))
        if not checked['valid']:
            raise ValueError(checked['message'])
        entry.update(enabled=True,confirmed=[{k:r[k] for k in ('start_pair','end_pair','marks','difference_mm')}
                                             for r in checked['segments']])
    plans[sid] = entry


def changes(before, after):
    result = {}
    owners = set()
    for table in TABLES:
        previous, current = before[table], after[table]
        keys = sorted(k for k in previous.keys() | current.keys() if previous.get(k) != current.get(k))
        result['changed_' + table] = keys
        for doc in (before, after):
            for key in keys:
                record = doc[table].get(key)
                if record is None:
                    continue
                if table == 'notches':
                    owners.add(record['piece'])
                elif table == 'notch_pairs':
                    owners.update(doc['notches'][record[ab]]['piece'] for ab in ('a','b'))
                else:
                    owners.update(doc['seams'][key][ab]['piece'] for ab in ('a','b'))
    return result, owners


def sewing_key(doc):
    return {sid:(plan['valid'],plan['stations']) for sid,plan in doc['notch_plans'].items()
            if plan['enabled'] and doc['seams'][sid]['enabled']}


def prepare(doc, source, actions):
    """Stage copy-on-write actions in their original order, then evaluate dependent plans."""
    if not isinstance(actions,(list,tuple)):
        raise ValueError('剪口动作应为列表。')
    marks,pairs,plans = (dict(source[k]) for k in TABLES)
    plans = {key:plan for key,plan in plans.items() if key in doc['seams']}
    doc['notches'] = {k:_mark(doc,v) for k,v in marks.items()}
    doc['notch_pairs'] = pairs
    for action in actions:
        op = action['op']
        if op=='plan':
            _write_plan(doc,plans,action)
            continue
        key = seams._id(action['id'],'剪口或配对 ID')
        if op=='put':
            _write_mark(doc,marks,action,key)
        elif op=='pair':
            _write_pair(doc['notches'],pairs,action,key)
        elif op=='remove':
            if key not in marks:
                raise ValueError('找不到要删除的剪口。')
            del marks[key]
            del doc['notches'][key]
            for ident in [ident for ident,p in pairs.items() if key in (p['a'],p['b'])]:
                del pairs[ident]
        elif op=='unpair':
            if key not in pairs:
                raise ValueError('找不到要解除的配对。')
            del pairs[key]
        else:
            raise ValueError(f'未知剪口操作 {op!r}')
    return dict(notches=marks,notch_pairs=pairs,notch_plans=plans)


def put(scene, side, distance_mm, *, notch_id=None, name=None, actor='agent'):
    """Place a named paper mark. Distance in mm follows the supplied side's direction."""
    key = notch_id or uuid4().hex
    api.commit(scene,{'notch_actions':[dict(op='put',id=key,side=side,distance_mm=distance_mm,name=name)]},actor=actor)
    return api.read(scene)['notches'][key]


def pair(scene, a, b, *, pair_id=None, name=None, actor='agent'):
    key = pair_id or uuid4().hex
    api.commit(scene,{'notch_actions':[dict(op='pair',id=key,a=a,b=b,name=name)]},actor=actor)
    return api.read(scene)['notch_pairs'][key]


def configure(scene, seam_id, pair_ids, *, mode='preview',actor='agent'):
    """Preview, explicitly apply, or disable per-segment sewing in one shared transaction."""
    return api.commit(scene,{'notch_actions':[dict(op='plan',seam=seam_id,pairs=pair_ids,mode=mode)]},actor=actor)

