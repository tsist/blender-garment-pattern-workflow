"""Atomic authoring of a retained fold or a material-inserting pleat."""
from copy import deepcopy
import hashlib
import json

import bpy

from . import api, cut_geometry, geometry, live_cloth, mesh_geometry, mirror_core, model, piece_mesh, pins, placement, pleat_dependencies, seams


_DEFAULTS=dict(name='褶裥',kind='KNIFE',add_side='LEFT',depth_mm=10.,count=1,pitch_mm=30.,
               angle_deg=0.,end_angle_deg=0.,strength=1.,reverse=False,arrange=True,
               stitch_start_mm=0.,stitch_end_mm=0.)


def _anchors(document,pid,identity):
    line=document['internal_lines'].get(identity)
    if (not line or line['piece']!=pid or not line['valid'] or line['closed'] or len(line['edges'])!=1
            or line['edges'][0]['kind']!='LINE'):
        raise ValueError('请选择本裁片贯通两处净边的单段直片内线。')
    piece=document['pieces'][pid]
    result=[]
    for point in line['points']:
        hits=[]
        for i,edge in enumerate(piece['edges']):
            curve=geometry._curve(piece,i)
            distance,t,_=cut_geometry.nearest(curve,geometry._xy(point))
            if distance<=1e-5:
                hits.append(dict(edge_id=edge['id'],along_mm=curve.length(end=t)))
        if len(hits)!=1:
            raise ValueError(f'来源线 {identity} 的端点 {point["id"]} 须在唯一净边上；请离开角点或移到边线上。')
        result.append(hits[0])
    return result


def _normalize(prior,record,document,pid):
    allowed=_DEFAULTS.keys()|{'id','start','end','internal_line_id','face_width_mm','use_cut_allowance'}
    if extra:=set(record)-allowed:
        raise ValueError(f'未知褶裥字段：{sorted(extra)}。')
    row={**_DEFAULTS,**(prior or {}),**deepcopy(record)}
    seams._id(row['id'],'褶裥')
    seams._id(row['name'],'褶裥名称')
    kind=row['kind']
    if 'use_cut_allowance' in row:
        seams._boolean(row['use_cut_allowance'],'使用已裁褶量')
        if row['use_cut_allowance'] and kind!='KNIFE':
            raise ValueError('使用已裁褶量适用于单刀褶。')
    if kind not in ('CREASE','KNIFE','BOX_IN','BOX_OUT') or row['add_side'] not in ('LEFT','RIGHT'):
        raise ValueError('请选择单折线、刀褶或内外工字褶，以及有向基准线的左岸或右岸。')
    if kind=='CREASE' and not prior:
        row['angle_deg']=record.get('angle_deg',90.)
    if not prior or ('angle_deg' in record and 'end_angle_deg' not in record and prior['angle_deg']==prior['end_angle_deg']):
        row['end_angle_deg']=record.get('end_angle_deg',row['angle_deg'])
    if row.get('internal_line_id'):
        if kind!='CREASE':
            raise ValueError('既有片内线仅可直接赋单折角。插褶请选两处净边。')
        if not prior or row.get('internal_line_id')!=prior.get('internal_line_id'):
            row['start'],row['end']=_anchors(document,pid,row['internal_line_id'])
    for key in ('start','end'):
        anchor=row.get(key)
        if not isinstance(anchor,dict) or set(anchor)!={'edge_id','along_mm'}:
            raise ValueError('褶线两端须指定有向净边及沿边毫米数。')
        row[key]=dict(edge_id=seams._id(anchor['edge_id'],'净边'),along_mm=seams._number(anchor['along_mm'],'沿边距离'))
    for key in ('depth_mm','pitch_mm','angle_deg','end_angle_deg','strength','stitch_start_mm','stitch_end_mm'):
        row[key]=seams._number(row[key],key)
    if 'face_width_mm' in row:
        row['face_width_mm']=seams._number(row['face_width_mm'],'工字褶中央面宽')
        if row['face_width_mm']<=0:
            raise ValueError('工字褶中央面宽须大于零。')
    for key in ('reverse','arrange'):
        seams._boolean(row[key],key)
    if type(row['count']) is not int or row['count']<1:
        raise ValueError('褶数须为正整数。')
    if min(row[k] for k in ('depth_mm','pitch_mm','strength','stitch_start_mm','stitch_end_mm'))<0 or any(
            not 0<=row[k]<=360 for k in ('angle_deg','end_angle_deg')):
        raise ValueError('褶量、强度、固定长度须非负，折角须在 0 至 360 度之间。')
    return row


def _pin_preview(scene,pid,doc):
    """Capture pin positions from this edit's new material and placement, without moving a scene mesh."""
    records={key:pin for key,pin in doc['pins'].items() if pin['piece']==pid}
    if not records:
        return {}
    piece=doc['pieces'][pid]
    spatial=doc['placements'][pid]
    if spatial['status']!='OK':
        raise ValueError(spatial['warning'] or '请先修复裁片摆位。')
    active=any(row['arrange'] for row in piece.get('pleats',{}).values())
    if not active and not spatial['bend'] and not spatial.get('wrap'):
        return {key:dict(material_xy_mm=pin['xy'],world_m=[v*.001 for v in placement.map_point(spatial,pin['xy'])])
                for key,pin in records.items()}
    tracked=piece_mesh._requests(scene).get(pid) or piece_mesh._records(scene).get(pid)
    mesh=mesh_geometry.build(piece,tracked['spacing'] if tracked else piece_mesh.DEFAULT_SPACING_MM)
    chart,faces=mesh['xy'],mesh['faces']
    if spatial.get('wrap'):
        from . import wrap_chart
        world=(wrap_chart.world(spatial,chart)*.001).tolist()
    else:
        world=[[x*.001 for x in placement.map_point(spatial,xy)] for xy in chart]
    if active:
        from . import pleat_physics
        world=pleat_physics.arranged_world(piece,chart,world,mesh['pleat_stations'])
    result={}
    for key,pin in records.items():
        hit=pins.bind_triangle(pin['xy'],chart,faces,boundary_tolerance_mm=mesh_geometry._BOUNDARY_ERROR)
        if not hit:
            raise ValueError(f'固定针「{pin["name"]}」在新网格上找不到材料位置，请重放。')
        indices,weights=hit
        xyz=[float(sum(world[i][j]*w for i,w in zip(indices,weights))) for j in range(3)]
        result[key]=dict(material_xy_mm=pin['xy'],world_m=xyz)
    return result


def _prepare(scene,pid,record,operation,actor,*,expected_revision=None,expected_signature=None,operation_id=None):
    if actor not in ('ui','agent') or not isinstance(record,dict) or operation not in ('upsert','delete'):
        raise ValueError('请选择有效的褶裥编辑操作。')
    key=seams._id(record.get('id'),'褶裥')
    raw,prior=api._entry(scene)
    request=[pid,operation,record]
    digest=hashlib.sha256(json.dumps(request,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    if operation_id is not None:
        seams._id(operation_id,'褶裥操作')
        saved=raw.get('pleat_edits',{}).get(operation_id)
        if saved:
            if saved!=digest:
                raise ValueError('此操作编号已用于另一项编辑。')
            return dict(ready=True,already_applied=True,revision=raw['revision'],signature=api._signature(raw),
                        affected=[],message='该褶裥操作已应用。'),None,None
    opts={k:v for k,v in [('expected_revision',expected_revision),('expected_signature',expected_signature)] if v is not None}
    api._check_version(raw,opts)
    if pid not in raw['pieces']:
        raise ValueError('请选择要编辑的裁片。')
    if pid in api._locked_pieces(scene):
        raise ValueError(f'裁片 {pid} 已锁定，请先解锁再插褶。')
    if mirror_core.pair_for(raw,pid):
        raise ValueError('裁片已参与左右镜像，请先解除联动，再分别编辑褶裥。')
    if live_cloth.state(scene)==live_cloth.RUNNING:
        raise ValueError('请先暂停模拟，再修改褶裥。')
    working=deepcopy(raw)
    source=working['pieces'][pid]
    rows=source.setdefault('pleats',{})
    if operation=='delete':
        if set(record)!={'id'} or key not in rows:
            raise ValueError('删除须指定本裁片现有的褶裥 ID。')
        del rows[key]
        if not rows:
            del source['pleats']
    else:
        rows[key]=_normalize(rows.get(key),record,prior,pid)
    _,old_maps=model.resolve_piece(raw['pieces'][pid],prior['params'],with_pleat_maps=True)
    _,new_maps=model.resolve_piece(source,prior['params'],with_pleat_maps=True)
    incoming=[h for h in raw.get('pleat_receivers',{}).values() if h['receiver']['piece']==pid]
    if incoming and (len(old_maps)!=len(new_maps) or any(not pleat_dependencies._same(a,b) for a,b in zip(old_maps,new_maps))):
        raise ValueError('此片是已有褶头的接收带。请先解除接收连接，再改变接收片上的布量，随后重新配带。')
    from . import pleat_sewing
    stored_heads={k:v for k,v in working.get('pleat_receivers',{}).items() if v['piece']==pid}
    if stored_heads:
        pleat_sewing.strip(working,stored_heads)
    affected=pleat_dependencies.migrate(working,prior,pid,old_maps,new_maps)
    owners={pid}
    for head in stored_heads.values():
        owners.add(head['receiver']['piece'])
        if head['pleat'] in source.get('pleats',{}):
            intermediate=api._evaluate_source(working)
            pleat_sewing.attach(working,intermediate,pid,head['pleat'],head['end'],head['receiver'])
    for sid,seam in working['seams'].items():
        if seam!=raw['seams'].get(sid):
            owners.update(seam[k]['piece'] for k in 'ab')
    if locked:=owners&api._locked_pieces(scene):
        raise ValueError(f'受褶裥影响的配缝裁片已锁定：{sorted(locked)}。请先解锁。')
    if operation_id:
        working.setdefault('pleat_edits',{})[operation_id]=digest
    doc=api._evaluate_source(working)
    pleat_dependencies.check_valid(doc,prior)
    for owner in owners:
        if doc['placements'][owner]['status']!='OK' and prior['placements'][owner]['status']=='OK':
            raise ValueError('褶裥使摆位失效：'+doc['placements'][owner]['warning'])
    piece=doc['pieces'][pid]
    affected=list(dict.fromkeys([piece['name'],*affected]))
    message=('移除褶裥' if operation=='delete' else '更新褶裥')+' · '+'、'.join(affected)
    reply=dict(ready=True,revision=raw['revision'],signature=api._signature(raw),piece=piece,placement=doc['placements'][pid],
               pleat=piece.get('pleats',{}).get(key),geometry=piece.get('pleat_guides',{}).get(key),
               affected=affected,affected_pieces=sorted(owners),message=message,pin_positions=_pin_preview(scene,pid,doc))
    return reply,working,doc


def preview(scene,pid,record,operation,actor,**options):
    return deepcopy(_prepare(scene,pid,record,operation,actor,**options)[0])


def commit(scene,pid,record,operation,actor,**options):
    if actor=='agent' and api.is_edit_locked(scene):
        raise ValueError('整件服装正在人工编辑，请先结束编辑再交给 agent。')
    reply,working,doc=_prepare(scene,pid,record,operation,actor,**options)
    return store(scene,reply,working,doc,actor,[pid],'移除褶裥' if operation=='delete' else '修改褶裥')


def store(scene,reply,working,doc,actor,pieces,undo_label):
    raw,_=api._entry(scene)
    if working is None or working==raw:
        return deepcopy(reply)
    working['revision']=doc['revision']=raw['revision']+1
    active=piece_mesh._records(scene)
    requested=piece_mesh._requests(scene)
    spacings={pid:tr['spacing'] for pid in pieces if (tr:=requested.get(pid) or active.get(pid))}
    piece_mesh.store_with_meshes(scene,api._dump(working),doc,spacings)
    api._cache[scene.as_pointer()]=working,doc
    scene.update_tag()
    from . import simulation_controls
    if live_cloth.state(scene)==live_cloth.PAUSED:
        live_cloth.reset(scene)
        simulation_controls._playing.pop(scene.session_uid,None)
    simulation_controls._notices.pop(scene.session_uid,None)
    if doc.get('fasteners'):
        from . import fastener_objects
        fastener_objects.sync(scene, doc)
    if not bpy.app.background and bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message='服装打板 · '+undo_label)
    if actor=='agent':
        api._announce(scene,reply['affected'])
    api._redraw(scene)
    return deepcopy(dict(reply,revision=working['revision'],signature=api._signature(working)))
