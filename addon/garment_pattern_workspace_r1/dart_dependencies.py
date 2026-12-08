"""Carry existing sewing, annotations and handling points with their paper sector."""
from copy import deepcopy
import json
import math
from math import dist

from . import cut_geometry, cut_seams, geometry as g, notches, placement, seams


def _track(working, pid, fields, frame):
    bindings = working.setdefault('dart_follow', {}).setdefault(pid,{})
    path = json.dumps(fields, ensure_ascii=False, separators=(',',':'))
    sequence = bindings.setdefault(path,[])
    if frame not in sequence:
        sequence.append(frame)


def _rotation(xy, frame, sign):
    center, angle = frame
    x, y = g._sub(xy,center)
    c, s = math.cos(sign*angle), math.sin(sign*angle)
    return [center[0]+c*x-s*y, center[1]+s*x+c*y]


def _slot(record, fields):
    # Line points and edges have stable IDs. Their positions in the list may
    # change when a designer inserts another point.
    if fields[0]=='points':
        point = next((p for p in record['points'] if p['id']==fields[1]),None)
        return (point,None) if point is not None else (None,None)
    if fields[0]=='edges':
        edge = next((e for e in record['edges'] if e['id']==fields[1]),None)
        return (edge,fields[2]) if edge and fields[2] in edge else (None,None)
    obj = record
    for field in fields[:-1]:
        obj = obj.get(field)
        if not isinstance(obj,dict):
            return None,None
    return (obj,fields[-1]) if obj.get(fields[-1]) is not None else (None,None)


def replay(working, placements, pid, before, after):
    """Carry edited attachment coordinates from the old to the new composed frame."""
    old = before.get('dart_frames',{})
    new = after.get('dart_frames',{})
    if old==new:
        return
    copies = {}
    for path, sequence in working.get('dart_follow',{}).get(pid,{}).items():
        if not sequence or any(k not in old or k not in new for k in sequence):
            continue
        if all(old[k]==new[k] for k in sequence):
            continue
        family, identity, *fields = json.loads(path)
        table = placements if family=='placements' else working[family]
        if identity not in table:
            continue
        if (family,identity) not in copies:
            copies[family,identity]=deepcopy(table[identity])
        record = copies[family,identity]
        obj, key = _slot(record,fields)
        if obj is None:
            continue
        if family == 'fasteners' and key == 'angle_deg':
            turn = sum(new[k][1] - old[k][1] for k in sequence)
            obj[key] = (obj[key] + math.degrees(turn)) % 360.
            continue
        xy = g._xy(obj) if key is None else obj[key]
        for step in reversed(sequence):
            xy = _rotation(xy,old[step],-1)
        for step in sequence:
            xy = _rotation(xy,new[step],1)
        if key is None:
            obj['x'], obj['y'] = xy
        else:
            obj[key] = xy
    for (family,identity),record in copies.items():
        if family=='placements':
            placements[identity]=record
        else:
            working[family]={**working[family],identity:record}


def partition_after_cut(piece, split):
    """Move intact retained folds to their child before staging meshes and simulation."""
    from . import dart_geometry
    for key, record in piece.get('darts', {}).items():
        geo = dart_geometry.resolve(piece, record)
        cut = split['cut']
        paths = [g._curve(cut, i) for i in range(len(cut['edges']))]
        for endpoint in ('mouth_a', 'center', 'mouth_b'):
            leg = g._Curve(geo['tip'], geo[endpoint], {'kind':'LINE'})
            if any(any(cut_geometry.contacts(leg, path)) for path in paths):
                raise ValueError(f'切线碰到省道「{record["name"]}」。请先转移省道或调整款式线。')
        owner = cut_geometry.locate(split, geo['tip'])
        if owner not in ('A','B'):
            raise ValueError(f'无法确定省道「{record["name"]}」属于哪张新片。')
        anchors = {}
        for station, (index, t) in geo['boundary_refs'].items():
            edge = piece['edges'][index]['id']
            mm = g._curve(piece,index).length(end=t)
            rows = [r for r in split['edge_map'][edge] if r['side']==owner and
                    r['source_start_mm']-1e-7 <= mm <= r['source_end_mm']+1e-7]
            if len(rows)!=1:
                raise ValueError(f'切线分开了省道「{record["name"]}」的省口，请先转省或改线。')
            anchors[station] = dict(edge_id=rows[0]['edge'],along_mm=cut_seams._at_destination(rows[0],mm))
        updated = dict(record, **anchors['center'])
        shape = split['evaluated_pieces'][owner]
        edge_index = seams._edge_index(shape,updated['edge_id'])
        updated['boundary_source'] = list(seams._edge_identity(shape,edge_index))
        if len({a['edge_id'] for a in anchors.values()})>1 or 'anchor_a' in record:
            updated.update({'anchor_'+k:v for k,v in anchors.items()})
        child = split['pieces'][owner]
        child.setdefault('operations',[]).append(dict(op='dart_record',dart_id=key,record=updated))
        candidate = dart_geometry.resolve(split['evaluated_pieces'][owner], updated)
        if any(dist(geo[k],candidate[k])>.001 for k in ('mouth_a','mouth_b','center','tip')):
            raise ValueError(f'切后省道「{record["name"]}」材料位置改变，请先重新定位。')


def _mark(document, side, distance, region, label, destination):
    mark=notches._mark(document,dict(name=label,piece=side['piece'],side=side,distance_mm=distance))
    if not mark['valid']:
        raise ValueError(mark['message'])
    edge,pos=region.material_anchor(mark['edge'],mark['edge_mm'],label)
    piece=destination['pieces'][side['piece']]
    index=seams._edge_index(piece,edge)
    reverse=side['reverse']
    side=seams._bind(destination,dict(piece=piece['id'],edge=edge,reverse=reverse))
    return side, g.edge_length(piece,index)-pos if reverse else pos


def _sewing(document,working,destination,pid,region):
    def discontinuities(spans, length):
        ends=[]
        for left,right in zip(spans,spans[1:]):
            if left.piece!=pid or right.piece!=pid:
                continue
            # A new strip of material separates these two old seam stations.
            piece=destination['pieces'][pid]
            i,j=(seams._edge_index(piece,span.edge) for span in (left,right))
            step=1 if left.end>left.start else -1
            if (i+step)%len(piece['edges'])!=j:
                ends.append(left.distance_end/length)
        return ends

    split=dict(piece=pid,edge_map=region.edge_map,discontinuities=discontinuities)
    for key,record in working['notches'].items():
        if record['piece']==pid:
            record['side'],record['distance_mm']=_mark(document,record['side'],record['distance_mm'],
                                                       region,record['name'],destination)
    sets={}
    for key,record in list(working['seams'].items()):
        if any(record[ab]['piece']==pid for ab in 'ab'):
            try:
                entries=cut_seams._partition_seam(document,destination,split,record,
                    document['notch_plans'].get(key),region.cap_id,working['seams'])
            except ValueError as exc:
                raise ValueError(f'转省影响旧缝「{record["name"]}」。请先调整对应区间。{exc}') from exc
            working['seams'].update((part['record']['id'],part['record']) for part in entries)
            sets[key]=entries
    tables={k:working[k] for k in ('seams',*notches.TABLES)}
    interim=cut_seams._evaluated(destination,tables)
    issues=[]
    for key,entries in sets.items():
        if key in working['notch_plans']:
            old_plan=working['notch_plans'].pop(key)
            working['notch_plans'].update(cut_seams._migrate_plans(document,interim,document['seams'][key],entries,old_plan,issues))
    if issues:
        raise ValueError(' '.join(i['message'] for i in issues))
    return [part['record']['name'] for entries in sets.values() for part in entries]


def _line(document,destination,record,region,working):
    label=f'片内线「{record["name"]}」'
    resolved=document['internal_lines'][record['id']]
    if not resolved['valid']:
        raise ValueError(label+'已有失效点，请先修复。')
    piv=region.pivot
    boundaries=[g._curve(region.wedge,i) for i in range(len(region.wedge['edges']))]
    boundaries.append(g._Curve(piv,region.target,{'kind':'LINE'}))
    for i in range(len(record['edges'])):
        curve=g._curve(resolved,i)
        for boundary in boundaries:
            hits,overlap=cut_geometry.contacts(curve,boundary)
            if overlap or any(1e-7<t<1.-1e-7 for t,_ in hits):
                raise ValueError(label+'穿过转省开线或旧省底，请先在交处断开或调整位置。')
    for point,old in zip(record['points'],resolved['points']):
        xy=g._xy(old)
        moved=region.moving_at(xy,label)
        point['x'],point['y']=region.turn(xy) if moved else xy
        if moved:
            _track(working,record['piece'],['internal_lines',record['id'],'points',point['id']],region.cap_id)
        bind=point.get('bind')
        if bind:
            bind['side'],bind['distance_mm']=_mark(document, bind['side'],bind['distance_mm'],region,label,destination)
    for i,(edge,old) in enumerate(zip(record['edges'],resolved['edges'])):
        if edge['kind']=='CUBIC':
            moving=region.moving_at(g._curve(resolved,i).point(.5),label)
            for control in ('c1','c2'):
                edge[control]=region.turn(old[control]) if moving else list(old[control])
                if moving:
                    _track(working,record['piece'],['internal_lines',record['id'],'edges',edge['id'],control],region.cap_id)


def migrate(document, working, destination, pid, region):
    from . import allowances
    allowances.migrate_material(working, document['pieces'][pid], destination['pieces'][pid], region.edge_map)
    affected=_sewing(document,working,destination,pid,region)
    for part in working.get('fasteners', {}).values():
        if part['piece'] == pid and region.moving_at(part['xy'], part['name']):
            part['xy'] = region.turn(part['xy'])
            part['angle_deg'] = (part['angle_deg'] + math.degrees(region.angle)) % 360.
            for field in ('xy', 'angle_deg'):
                _track(working, pid, ['fasteners', part['id'], field], region.cap_id)
            affected.append(part['name'])
    for pin in working['pins'].values():
        if pin['piece']==pid:
            if region.moving_at(pin['xy'],pin['name']):
                pin['xy']=region.turn(pin['xy'])
                _track(working,pid,['pins',pin['id'],'xy'],region.cap_id)
            affected.append(pin['name'])
    for record in working['internal_lines'].values():
        if record['piece']==pid:
            _line(document,destination,record,region,working)
            affected.append(record['name'])
    grain=working['grains'].get(pid)
    if grain and grain.get('origin'):
        if region.moving_at(grain['origin'],'布纹标记'):
            grain['origin']=region.turn(grain['origin'])
            _track(working,pid,['grains',pid,'origin'],region.cap_id)
        # Grain is a single fabric direction across the whole new pattern.
        # A transfer rotates the paper sector while the fixed side defines warp.
    stored=working.get('placements',{}).get(pid)
    if stored and stored.get('state'):
        anchor=stored['state']['anchor']
        if anchor['kind']=='EDGE':
            original=document['pieces'][pid]
            curve=g._curve(original,seams._edge_index(original,anchor['edge']))
            edge,pos=region.material_anchor(anchor['edge'],curve.length(end=anchor['t']),'摆位基点')
            new=destination['pieces'][pid]
            anchor.update(edge=edge,t=g.edge_parameter_at_distance(new,seams._edge_index(new,edge),pos))
        elif anchor['kind']=='LOCAL':
            # Local placement origins may legitimately lie outside the pattern.
            from . import pins
            if pins._contains(document['pieces'][pid],anchor['xy']) and region.moving_at(anchor['xy'],'摆位基点'):
                anchor['xy']=region.turn(anchor['xy'])
                _track(working,pid,['placements',pid,'state','anchor','xy'],region.cap_id)
        pose, evaluated=placement.reconcile(destination['pieces'][pid],stored)
        if evaluated['status']!='OK':
            raise ValueError('转省后摆位失效。'+evaluated['warning'])
        working['placements'][pid]=pose
    return list(dict.fromkeys(affected))
