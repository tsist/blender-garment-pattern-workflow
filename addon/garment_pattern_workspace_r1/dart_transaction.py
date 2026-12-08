"""One reversible transaction for a dart, including dependent paper and sewing."""
from copy import deepcopy
import hashlib
import json
import math

import bpy

from . import api, dart_dependencies, dart_geometry, dart_transfer, live_cloth, mirror_core, model, piece_mesh, seams


def _record(record, previous):
    allowed={'id','name','edge_id','along_mm','width_mm','depth_mm','tip_offset_mm','fold_side','enabled',
             'anchor_a','anchor_b','anchor_center','tip_mm','boundary_source'}
    unknown=set(record)-allowed
    if unknown:
        raise ValueError(f'未知省道属性：{sorted(unknown)}')
    row=dict(previous or dict(name='省道',tip_offset_mm=0.,fold_side='A',enabled=True),**record)
    row['name']=seams._id(row.get('name'),'省道名称')
    row['edge_id']=seams._id(row.get('edge_id'),'省口净边')
    for key in ('along_mm','width_mm','depth_mm','tip_offset_mm'):
        row[key]=seams._number(row.get(key),key)
    if row['fold_side'] not in ('A','B'):
        raise ValueError('倒向请选择 A 岸或 B 岸。')
    seams._boolean(row['enabled'],'参与闭省')
    return row


def _plan(piece, record, operation):
    key=seams._id(record.get('id'),'省道')
    prior=piece.get('darts',{}).get(key)
    if operation=='upsert':
        row=_record(record,prior)
        if not row.get('boundary_source') or (prior and prior['edge_id'] != row['edge_id']):
            edge_index=seams._edge_index(piece,row['edge_id'])
            row['boundary_source']=list(seams._edge_identity(piece,edge_index))
        action=dict(op='dart_record',dart_id=key,record=row)
        return action,None,prior!=row
    if prior is None:
        raise ValueError(f'未找到省道 {key}，请重新选择。')
    if operation=='delete':
        if set(record)!={'id'}:
            raise ValueError('删除省道只需要省道编号。')
        return dict(op='dart_record',dart_id=key,record=None),None,True
    if operation!='transfer' or set(record)-{'id','target_edge_id','target_along_mm','pivot_mm','stationary_side','tip_setback_mm'}:
        raise ValueError('请选定省道操作和对应的参数。')
    _,sector=dart_transfer.transfer(piece,prior,record)
    return dict(op='dart_transfer',dart_id=key,transfer=deepcopy(record)),sector,True


def _prepare(scene, pid, record, operation, actor, *, expected_revision=None, expected_signature=None, operation_id=None):
    if not isinstance(record,dict) or actor not in ('ui','agent'):
        raise ValueError('省道操作需要有效入口和记录。')
    raw,prior=api._entry(scene)
    if pid not in raw['pieces']:
        raise ValueError('请先选取要插省或转省的裁片。')
    req=dict(record=record,piece=pid,operation=operation)
    digest=hashlib.sha256(json.dumps(req,sort_keys=True,allow_nan=False,ensure_ascii=False).encode()).hexdigest()
    if operation_id is not None:
        seams._id(operation_id,'省道操作')
        receipt=raw.get('dart_edits',{}).get(operation_id)
        if receipt:
            if receipt!=digest:
                raise ValueError('这个操作编号已用于另一项省道修改。')
            return dict(ready=True,already_applied=True,revision=raw['revision'],affected=[],message='已应用这次省道修改。'),None,None
    version={k:v for k,v in [('expected_revision',expected_revision),('expected_signature',expected_signature)] if v is not None}
    api._check_version(raw,version)
    relation=mirror_core.pair_for(raw,pid)
    ids=[pid,relation[1]] if relation else [pid]
    locked=api._locked_pieces(scene).intersection(ids)
    if locked:
        names='、'.join(prior['pieces'][owner]['name'] for owner in sorted(locked))
        raise ValueError(f'裁片「{names}」已锁定，请先解锁再调整省道。')
    if live_cloth.state(scene)==live_cloth.RUNNING:
        raise ValueError('请先用空格暂停，在当前布态查看省道预览后再改版。')
    working=deepcopy(raw)
    dest=dict(prior,pieces=dict(prior['pieces']))
    affected=[]
    action,sector,changed=_plan(prior['pieces'][pid],record,operation)
    plans=[(pid,action,sector)]
    if relation:
        reflected=mirror_core._reflect_action(action,None,None,prior['params'])
        other=prior['pieces'][ids[1]]
        other_sector=None
        if sector:
            _,other_sector=dart_transfer.transfer(other,other['darts'][record['id']],reflected['transfer'])
        plans.append((ids[1],reflected,other_sector))
    for owner,act,_ in plans:
        source=working['pieces'][owner]
        if changed:
            source.setdefault('operations',[]).append(act)
        dest['pieces'][owner]=model.resolve_piece(source,prior['params'])
        affected.append(dest['pieces'][owner]['name'])
    for owner,_,region in plans:
        if region:
            # Working may already contain migrated rows on the other side of a
            # mirror pair. Resolve those against its updated contour.
            before=dict(prior,pieces=dict(prior['pieces']))
            if owner!=pid:
                before['pieces'][pid]=dest['pieces'][pid]
                before=api._evaluate_source(dict(working,pieces={**working['pieces'],owner:raw['pieces'][owner]}))
            local_destination=dict(before,pieces={**before['pieces'],owner:dest['pieces'][owner]})
            affected.extend(dart_dependencies.migrate(before,working,local_destination,owner,region))
    if operation_id:
        working.setdefault('dart_edits',{})[operation_id]=digest
    evaluated=api._evaluate_source(working)
    for table in ('internal_lines','pins','seams','notches','notch_plans'):
        for identity,item in evaluated[table].items():
            if not item.get('valid',True) and prior[table].get(identity,{}).get('valid',True):
                raise ValueError(f'转省影响「{item.get("name",identity)}」。{item.get("message") or item.get("reason","请重选定位。")}')
    piece=evaluated['pieces'][pid]
    row=piece.get('darts',{}).get(record['id'])
    geo=dart_geometry.resolve(piece,row) if row else None
    summary=' · '.join(dict.fromkeys(affected))
    message=({'delete':'移除省线','upsert':'保留省底','transfer':'旧省合口，新口张开'}[operation]+' · '+summary)
    reply=dict(ready=True,piece=piece,dart=row,geometry=geo,affected=list(dict.fromkeys(affected)),
               affected_pieces=ids,message=message,revision=raw['revision'],signature=api._signature(raw))
    if sector:
        reply['angle_deg']=math.degrees(abs(sector.angle))
        reply['pivot_mm']=list(sector.pivot)
    return reply,working,evaluated


def preview(scene,pid,record,operation,actor,**options):
    result,_,_=_prepare(scene,pid,record,operation,actor,**options)
    return deepcopy(result)


def commit(scene,pid,record,operation,actor,**options):
    if actor=='agent' and api.is_edit_locked(scene):
        raise ValueError('整件服装正在人工编辑，请先结束编辑再交给 agent。')
    reply,working,evaluated=_prepare(scene,pid,record,operation,actor,**options)
    raw,_=api._entry(scene)
    if working is None or raw==working:
        return deepcopy(reply)
    working['revision']=evaluated['revision']=raw['revision']+1
    spacings={}
    active=piece_mesh._records(scene)
    queued=piece_mesh._requests(scene)
    for owner in reply['affected_pieces']:
        tracked=queued.get(owner) or active.get(owner)
        if tracked:
            spacings[owner]=tracked['spacing']
    piece_mesh.store_with_meshes(scene,api._dump(working),evaluated,spacings)
    api._cache[scene.as_pointer()]=working,evaluated
    scene.update_tag()
    from . import simulation_controls
    if live_cloth.state(scene)==live_cloth.PAUSED:
        live_cloth.reset(scene)
        simulation_controls._playing.pop(scene.session_uid,None)
    simulation_controls._notices.pop(scene.session_uid,None)
    if evaluated.get('fasteners'):
        from . import fastener_objects
        fastener_objects.sync(scene, evaluated)
    if not bpy.app.background and bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message='服装打板 · '+{'delete':'删除省道','transfer':'转省','upsert':'编辑省道'}[operation])
    if actor=='agent':
        api._announce(scene,reply['affected'])
    api._redraw(scene)
    reply['revision']=working['revision']
    reply['signature']=api._signature(working)
    return deepcopy(reply)
