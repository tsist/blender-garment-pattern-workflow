"""Fold a pleat head's directed material stations onto one real receiving seam."""
from copy import deepcopy
import hashlib
import json
import math

from . import api, cut_geometry, cut_seams, geometry as g, live_cloth, mirror_core, seams


def _identity(pid, key, end):
    token=json.dumps([pid,key,end],ensure_ascii=False,separators=(',',':')).encode()
    return 'pleat-head-'+hashlib.sha256(token).hexdigest()[:24]


def _chain(piece,guide,index):
    first=guide['units'][0]['lines'][0]
    head=first[index]
    axis=g._sub(first[1],first[0])
    curves=[g._curve(piece,i) for i in range(len(piece['edges']))]
    def on_head(i):
        c=curves[i]
        return (c.kind=='LINE' and all(abs(g._dot(g._sub(x,head),axis))<=1e-5*math.hypot(*axis) for x in (c.a,c.b)))
    start=next((i for i,c in enumerate(curves) if on_head(i) and cut_geometry.nearest(c,head)[0]<1e-6),None)
    if start is None:
        raise ValueError('请选择垂直于褶线的直线褶头。斜褶头须按实际叠合位置分段配缝。')
    while on_head((start-1)%len(curves)):
        start=(start-1)%len(curves)
    result=[]
    i=start
    while on_head(i):
        result.append(piece['edges'][i]['id'])
        i=(i+1)%len(curves)
    return result


def _spans(doc,side):
    rows,total=seams._resolve(doc,side)
    out=[]
    station=0.
    for edge,_,lo,hi in rows:
        nxt=station+abs(hi-lo)
        out.append(cut_seams._Span(side['piece'],edge,lo,hi,station,nxt))
        station=nxt
    return out,total


def _section(doc,spans,lo,hi):
    side=cut_seams._encode_side(doc,spans,min(lo,hi),max(lo,hi))
    if hi<lo:
        side['reverse']=not side['reverse']
    return side


def _same_stitch(doc,a,b,record):
    for left,right in ((record['a'],record['b']),(record['b'],record['a'])):
        if (a['piece'],b['piece'])!=(left['piece'],right['piece']):
            continue
        for stations in ((0.,.5,1.),(1.,.5,0.)):
            if all(math.dist(seams.sample_side(doc,test,t),seams.sample_side(doc,old,s))<=1e-5
                   for test,old in ((a,left),(b,right)) for t,s in zip((0.,.5,1.),stations)):
                return True
    return False


def plan(doc,pid,key,end,receiver):
    if end not in ('start','end') or pid not in doc['pieces']:
        raise ValueError('请选择褶的起端或末端。')
    piece=doc['pieces'][pid]
    row=piece.get('pleats',{}).get(key)
    if not row or row['kind']=='CREASE':
        raise ValueError('请选择带有实际褶量的刀褶或工字褶。')
    side=seams._bind(doc,receiver)
    if side['piece']==pid:
        raise ValueError('请选择独立的接收裁片；自身压缝长度在褶裥参数中调整。')
    index=0 if end=='start' else 1
    guide=piece['pleat_guides'][key]
    chain=_chain(piece,guide,index)
    source=dict(piece=pid,edge=chain[0],chain=chain)
    src,length=_spans(doc,source)
    dest,available=_spans(doc,side)
    origin=seams.sample_side(doc,source,0.)
    axis=g._scale(g._sub(seams.sample_side(doc,source,1.),origin),1./length)
    hinges=[]
    retained_ends=[]
    members=set()
    for other_key,other in piece.get('pleat_guides',{}).items():
        if piece['pleats'][other_key]['kind']=='CREASE':
            continue
        for unit in other['units']:
            captured=[]
            for n in unit['hinges']:
                for p in unit['lines'][n]:
                    delta=g._sub(p,origin)
                    mm=g._dot(delta,axis)
                    if abs(g._cross(delta,axis))<=1e-5 and -1e-6<=mm<=length+1e-6:
                        captured.append(mm)
                        break
            if captured and len(captured)!=len(unit['hinges']):
                raise ValueError(f'褶裥 {other_key} 的折线端点没有全部落在这条直褶头上。请重选接收区间或分段连接。')
            if captured:
                hinges.extend(captured)
                members.add(other_key)
                if piece['pleats'][other_key].get('use_cut_allowance'):
                    for point in unit['lines'][2]:
                        delta=g._sub(point,origin)
                        distance=g._dot(delta,axis)
                        if abs(g._cross(delta,axis))<=1e-5 and -1e-6<=distance<=length+1e-6:
                            retained_ends.append(distance)
    if key not in members:
        raise ValueError('部分褶线端点落在另一条净边，请改选贯通褶头。')
    starts=sorted(set([0.,length]+[s.distance_end for s in src]+hinges+retained_ends))
    stations=[]
    for value in starts:
        if not stations or value-stations[-1]>1e-6:
            stations.append(value)
    segments=[]
    projected=0.
    for lo,hi in zip(stations,stations[1:]):
        reverse=sum(v<.5*(lo+hi) for v in hinges)%2
        target=projected+(-1 if reverse else 1)*(hi-lo)
        segments.append(dict(source_mm=[lo,hi],receiver_mm=[projected,target],reversed=bool(reverse)))
        projected=target
    if projected<=1e-5:
        raise ValueError('褶头的加料边与两岸净边不共线。请采用贯通直褶头，或解除连接后按实际叠合位置分段配缝。')
    if (abs(projected-available)>1e-4 or
            any(not -1e-5<=v<=available+1e-5 for s in segments for v in s['receiver_mm'])):
        raise ValueError(f'展开褶头 {length:.3f} mm，折后 {projected:.3f} mm，接收段 {available:.3f} mm。请改选与折后净宽相等且能容纳全部折返层的接收段。')
    for s in segments:
        s['source_side']=_section(doc,src,*s['source_mm'])
        s['receiver_side']=_section(doc,dest,*s['receiver_mm'])
    return dict(segments=segments,flat_length_mm=length,finished_length_mm=projected,receiver_length_mm=available,
                pleats=sorted(members))


def strip(working, plans):
    working['seams']=dict(working['seams'])
    table=dict(working.get('pleat_receivers',{}))
    for key,stored in plans.items():
        table.pop(key,None)
        for sid in stored['generated']:
            if sid in working.get('notch_plans',{}):
                raise ValueError(f'褶头缝 {sid} 已追加独立剪口配对计划，请先撤下该计划再重算。')
            working['seams'].pop(sid,None)
    working['pleat_receivers']=table


def attach(working,doc,pid,key,end,receiver):
    base=_identity(pid,key,end)
    result=plan(doc,pid,key,end,receiver)
    if any(head['piece']==pid and set(head.get('members',[head['pleat']])).intersection(result['pleats'])
           and head['end']==end for head in working.get('pleat_receivers',{}).values()):
        raise ValueError('同一褶头已经连接；请从原有连接修改接收带，或先解除原连接。')
    generated=[]
    ids=[]
    for i,s in enumerate(result['segments']):
        a,b=s['source_side'],s['receiver_side']
        sid=next((k for k,old in working['seams'].items()
                  if old['enabled'] and _same_stitch(doc,a,b,old)),None)
        s['reused']=sid is not None
        if sid is None:
            sid=base+'-'+str(i+1)
            if sid in working['seams']:
                raise ValueError(f'褶头缝段编号 {sid} 已被占用。')
            working['seams'][sid]=seams._record(doc,{},dict(id=sid,name=f'{doc["pieces"][pid]["pleats"][key]["name"]} · 褶头 {i+1}',
                                                          a=a,b=b,enabled=True))
            generated.append(sid)
        ids.append(sid)
        s['id']=sid
    working.setdefault('pleat_receivers',{})[base]=dict(piece=pid,pleat=key,end=end,receiver=seams._bind(doc,receiver),
                                                       generated=generated,seams=ids,members=result['pleats'])
    return result


def stage(scene,pid,key,receiver,end,operation,actor,**options):
    from . import pleat_dependencies
    if actor not in ('ui','agent') or operation not in ('upsert','delete'):
        raise ValueError('请选择连接或解除褶头。')
    raw,prior=api._entry(scene)
    if unknown:=set(options)-{'expected_revision','expected_signature','operation_id'}:
        raise ValueError(f'未知褶头字段：{sorted(unknown)}')
    oid=options.pop('operation_id',None)
    digest=hashlib.sha256(json.dumps([pid,key,receiver,end,operation],sort_keys=True,allow_nan=False).encode()).hexdigest()
    if oid is not None:
        seams._id(oid,'褶头操作')
        if oid in raw.get('pleat_sewing_edits',{}):
            if raw['pleat_sewing_edits'][oid]!=digest:
                raise ValueError('此操作编号已用于另一项褶头连接。')
            return dict(ready=True,already_applied=True,revision=raw['revision'],signature=api._signature(raw)),None,None
    api._check_version(raw,{k:v for k,v in options.items() if v is not None})
    ident=_identity(pid,key,end)
    old=raw.get('pleat_receivers',{}).get(ident)
    if old and any((row.get('third_ply') or {}).get('pleat_head')==ident for row in raw['seams'].values()):
        raise ValueError('这个褶头已夹住独立里层。请先移除里层夹缝，再修改接收带。')
    if not old and operation=='delete':
        raise ValueError('此端尚未连接接收带。')
    if operation!='delete' and not isinstance(receiver,dict):
        raise ValueError('请选择接收带净边或区间。')
    owners={pid}
    if receiver:
        owners.add(receiver.get('piece'))
    if old:
        owners.add(old['receiver']['piece'])
    for owner in owners:
        if owner not in raw['pieces'] or owner in api._locked_pieces(scene) or mirror_core.pair_for(raw,owner):
            raise ValueError(f'裁片 {owner} 不存在、已锁定或处在镜像关系中。请重选、解锁或解除镜像。')
    if live_cloth.state(scene)==live_cloth.RUNNING:
        raise ValueError('请暂停模拟再连接褶头。')
    working=deepcopy(raw)
    if old:
        strip(working,{ident:old})
    result=dict(segments=[],flat_length_mm=0.,finished_length_mm=0.,receiver_length_mm=0.)
    if operation=='upsert':
        result=attach(working,prior,pid,key,end,receiver)
    if oid is not None:
        working.setdefault('pleat_sewing_edits',{})[oid]=digest
    doc=api._evaluate_source(working)
    pleat_dependencies.check_valid(doc,prior)
    for segment in result['segments']:
        if not doc['seams'][segment['id']]['valid']:
            raise ValueError(doc['seams'][segment['id']]['message'])
    msg='解除褶头接收带' if operation=='delete' else f'展开 {result["flat_length_mm"]:.1f} mm → 接收 {result["receiver_length_mm"]:.1f} mm'
    return dict(result,ready=True,revision=raw['revision'],signature=api._signature(raw),affected_pieces=sorted(owners),
                affected=[doc['pieces'][i]['name'] for i in sorted(owners)],message=msg),working,doc
