"""One reviewable paper edit spanning both children and their original dependencies."""
from copy import deepcopy
import hashlib
import math

import bpy

from . import api, geometry, internal_lines, live_cloth, model, piece_mesh, pins, placement


def _inspect_request(request, actor):
    if actor not in ('ui', 'agent') or not isinstance(request, dict):
        raise ValueError('切片需要有效的请求和操作入口。')
    unknown = request.keys() - {'operation_id', 'line', 'sew', 'retain', 'name', 'choices', 'anchor',
                                'expected_revision', 'expected_signature'}
    if unknown:
        raise ValueError(f'未知切片字段：{sorted(unknown)}')
    for key in ('operation_id', 'line'):
        if not isinstance(request.get(key), str) or not request[key].strip():
            raise ValueError(f'切片需要稳定标识 {key}。')
    if type(request.get('sew', True)) is not bool or request.get('retain') not in (None, 'A', 'B'):
        raise ValueError('切片需要有效的配缝开关与原片归属。')
    if 'name' in request and (not isinstance(request['name'], str) or not request['name'].strip()):
        raise ValueError('新片名称不能为空。')
    if not isinstance(request.get('choices', {}), dict) or not isinstance(request.get('anchor', {}), dict):
        raise ValueError('问题选项与基点须按标识指定。')
    if set(request.get('anchor', {})) - {'A', 'B'}:
        raise ValueError('请为 A 或 B 片指定基点。')


def _description(piece, spatial):
    return {'id':piece['id'], 'name':piece['name'], 'piece':piece, 'placement':spatial}


def _saved_result(document, saved, request):
    if saved['line'] != request['line'] or saved['sew'] != request.get('sew', True):
        raise ValueError('该切片操作编号已用于另一条线或另一种切开方式。')
    children = {}
    for side, pid in saved['pieces'].items():
        if pid not in document['pieces']:
            raise ValueError('这次切片的结果已发生后续变更，请按稳定编号检查现有裁片。')
        children[side] = _description(document['pieces'][pid], document['placements'][pid])
    return dict(saved, ready=True, already_applied=True, revision=document['revision'], issues=[],
                summaries=['同一切片操作已经完成。'], children=children)


def _anchor(piece, live, split, side, selected, owner, original):
    if selected is not None:
        selected = {'kind':'POINT', 'point':selected}
        placement._anchor_xy(piece, selected)
        return selected
    if side == owner:
        try:
            current = placement._anchor_xy(piece, live['anchor'])
            if math.dist(current, live['anchor_xy']) < 1e-7:
                return deepcopy(live['anchor'])
        except ValueError:
            pass
        # The old anchor may have referenced an edge which has been trimmed.
        # Rebind it onto the equivalent parameter interval in this child.
        anchor = live['anchor']
        edge_id = anchor.get('edge')
        t = anchor.get('t')
        if anchor['kind'] == 'ANCHOR':
            key = anchor.get('id', anchor.get('anchor'))
            mark = next((a for a in original.get('anchors',[]) if a['id'] == key), None)
            if mark:
                edge_id = mark['edge']
                index = placement._edge_index(original,edge_id)
                t = geometry.edge_parameter_at_distance(original,index,mark['distance'])
        if edge_id is not None and t is not None:
            for span in split['edge_map'].get(edge_id, ()):
                if span['side'] == side and span['t0'] - 1e-9 <= t <= span['t1'] + 1e-9:
                    u = max(0.,min(1.,(t-span['t0'])/(span['t1']-span['t0'])))
                    return {'kind':'EDGE','edge':span['edge'],'t':1.-u if span['reverse'] else u}
        return {'kind':'LOCAL', 'xy':list(live['anchor_xy'])}
    start = split['ends'][0]['xy']
    point = min(piece['points'], key=lambda p: math.dist((p['x'],p['y']),start))
    return {'kind':'POINT', 'point':point['id']}


def _child_placement(piece, live, anchor):
    xy = placement._anchor_xy(piece, anchor)
    bend = deepcopy(live['bend'])
    if bend:
        axis = bend['axis']
        chart = axis['paper_axis'] if axis['kind'] == 'WORLD_POINTS' else axis
        if chart['kind'] == 'PAPER_POINTS':
            # A pre-bend axis may have used a point on the sibling. Preserve
            # the paper chart numerically whenever that reference is lost.
            try:
                origin, direction = placement._paper_axis(piece, chart)
                same = math.dist(origin, live['axis_xy']) < 1e-7 and math.dist(direction, live['axis_uv']) < 1e-7
            except ValueError:
                same = False
            if not same:
                origin = live['axis_xy']
                chart['points'] = [list(origin),list(placement._add(origin,live['axis_uv']))]
    state = dict(anchor=anchor, position=list(placement.map_point(live, xy)),
                 rotation_deg=list(live['rotation_deg']), bend=bend)
    if live.get('wrap'):
        state['wrap'] = deepcopy(live['wrap'])
    return placement.reconcile(piece, {'state':state})


def _grain_record(record, piece):
    origin = record.get('origin')
    if origin is None or pins._contains(piece, origin):
        return deepcopy(record)
    # Put the inherited arrow on the longest interior interval through the
    # middle of the child. The material directions stay in the source chart.
    curves = [geometry._curve(piece, i) for i in range(len(piece['edges']))]
    heights = [curve.point(t)[1] for curve in curves for t in (0.,1.,*curve.extrema()) if 0 <= t <= 1]
    y = (min(heights) + max(heights)) / 2
    crossings = set()
    for curve in curves:
        roots = internal_lines._projection_roots(curve, (0.,y), (1.,0.))
        crossings.update(curve.point(t)[0] for t in ((0.,1.) if roots is None else roots))
    xs = sorted(crossings)
    intervals = sorted(zip(xs,xs[1:]), key=lambda ab:ab[1]-ab[0], reverse=True)
    for a,b in intervals:
        xy = [(a+b)/2,y]
        if pins._contains(piece, xy):
            return dict(record,origin=xy)
    return dict(record,origin=list(curves[0].point(.5)))


def _pin_records(document, split, choices):
    from . import cut_geometry
    records = dict(document['pins'])
    issues = []
    pid = split['piece']
    for key, pin in document['pins'].items():
        if pin['piece'] != pid:
            continue
        owner = cut_geometry.locate(split, pin['xy'])
        if owner in ('A','B'):
            sides = [owner]
        elif owner == 'CUT':
            issue_key = 'pin:' + key
            selected = choices.get(issue_key)
            valid = ('A','B','BOTH')
            if selected not in valid:
                issues.append(dict(key=issue_key,kind='pin',xy=pin['xy'],message=f'「{pin["name"]}」压在切线上，请指定归属。',
                                   options=[dict(value=v,label=n) for v,n in zip(valid,('归 A 片','归 B 片','两侧各一根'))]))
                selected = split['keep']
            sides = [split['keep'], 'B' if split['keep']=='A' else 'A'] if selected=='BOTH' else [selected]
        else:
            issues.append(dict(key='invalid-pin:'+key, kind='pin',xy=pin['xy'],
                               message=f'「{pin["name"]}」未落入任一子片，请先重放或删针。', options=[]))
            continue
        for index, side in enumerate(sides):
            new_key = key if not index else split['pieces'][side]['id'] + ':pin:' + key
            if index and new_key in records:
                raise ValueError('新增固定针的稳定编号冲突。')
            records[new_key] = dict(pin, id=new_key, piece=split['pieces'][side]['id'])
            if index:
                records[new_key]['name'] = pin['name'] + ' · ' + side
    return records, issues


def _mark_summaries(prior, sewing, pid, children):
    sides = {child['id']:side for side,child in children.items()}
    paired = {}
    for pair in prior['notch_pairs'].values():
        for side, other in (('a','b'),('b','a')):
            peer = prior['notches'].get(pair[other])
            if peer and peer['piece'] in prior['pieces']:
                label = prior['pieces'][peer['piece']]['name'] + ' · ' + peer['name']
                paired.setdefault(pair[side],[]).append(label)
    unresolved = {row['key'] for row in sewing['issues']}
    for mark_id, mark in prior['notches'].items():
        after = sewing['notches'].get(mark_id)
        if mark['piece'] == pid and after and after['piece'] in sides and 'notch:' + mark_id not in unresolved:
            name = sides[after['piece']]
            peers = '；对位 ' + '、'.join(paired[mark_id]) if mark_id in paired else ''
            yield f'剪口「{mark["name"]}」归 {name} 片{peers}'


def _prepare(scene, request, actor):
    from . import cut_geometry, cut_lines, cut_seams
    _inspect_request(request, actor)
    raw, prior = api._entry(scene)
    operation = request['operation_id']
    existing = raw.get('cuts', {}).get(operation)
    if existing:
        return _saved_result(prior, existing, request), None, None
    api._check_version(raw, request)
    key = request['line']
    line = prior['internal_lines'].get(key)
    if line is None:
        raise ValueError('选中的款式线已失效。')
    pid = line['piece']
    if raw['pieces'][pid].get('pleats') or any(h['receiver']['piece']==pid for h in raw.get('pleat_receivers',{}).values()):
        raise ValueError(f'裁片 {pid} 有折线、褶裥或褶头接收带。请先解除褶头连接、移除该片褶裥，再沿款式线分片。')
    from . import mirror_core
    relation = mirror_core.pair_for(raw, pid)
    if relation:
        raise ValueError(f'裁片 {pid} 仍在镜像关系 {relation[0]} 中。请先解除联动再分片。')
    choices = request.get('choices', {})
    new_id = 'cut-' + hashlib.sha256(operation.encode('utf-8')).hexdigest()[:20]
    if new_id in raw['pieces']:
        raise ValueError('新裁片标识已被占用。')
    reply = dict(ready=False, revision=raw['revision'], signature=api._signature(raw), issues=[],
                 source_piece=pid, children={}, summaries=[], retained=request.get('retain'))
    split = cut_geometry.plan(prior, key, operation_id=operation, raw_piece=raw['pieces'][pid],
                              keep=request.get('retain'), new_id=new_id, endpoints=choices, formulas=choices)
    reply.update(issues=list(split['issues']), retained=split.get('keep'), cut=split.get('cut'),
                 cut_chains=split.get('cut_chains', {}))
    if not split.get('pieces'):
        return reply, None, None
    if prior['pieces'][pid].get('darts'):
        from . import dart_dependencies
        try:
            dart_dependencies.partition_after_cut(prior['pieces'][pid], split)
        except ValueError as error:
            reply['issues'].append(dict(key='cut:dart',kind='dart',message=str(error),xy=None,options=[]))
            return reply, None, None
    original = prior['placements'][pid]
    if original['status'] != 'OK':
        raise ValueError('原片摆位已失效，请先重选基点或定轴点。')
    working = dict(raw, pieces=dict(raw['pieces']), placements=dict(raw.get('placements', {})),
                   grains=dict(raw['grains']), cuts=dict(raw.get('cuts', {})))
    if pid in raw.get('dart_follow',{}):
        # Each child starts its own editable contour at the accepted cut;
        # the retired parent's rotations are already applied to these marks.
        working['dart_follow'] = {owner:items for owner,items in raw['dart_follow'].items() if owner!=pid}
    dest = dict(prior, pieces=dict(prior['pieces']), placements=dict(prior['placements']))
    anchor_side = cut_geometry.locate(split, original['anchor_xy'])
    if anchor_side == 'CUT':
        anchor_side = split['keep']
    for side, candidate in split['pieces'].items():
        candidate_id = candidate['id']
        if candidate_id != pid and request.get('name'):
            candidate = dict(candidate, name=request['name'])
        resolved = model.resolve_piece(candidate, prior['params'])
        anchor = _anchor(resolved,original,split,side,request.get('anchor',{}).get(side),anchor_side,prior['pieces'][pid])
        record, pose = _child_placement(resolved, original, anchor)
        working['pieces'][candidate_id], dest['pieces'][candidate_id] = candidate, resolved
        working['placements'][candidate_id], dest['placements'][candidate_id] = record, pose
        if pid in raw.get('panel_layers', {}):
            working['panel_layers'] = {**working['panel_layers'], candidate_id: raw['panel_layers'][pid]}
        if pid in raw['grains']:
            working['grains'][candidate_id] = _grain_record(raw['grains'][pid], resolved)
        reply['children'][side] = _description(resolved, pose)
    lines = cut_lines.migrate(prior, raw['internal_lines'], split, choices=choices)
    working['internal_lines'] = lines['records']
    reply['issues'].extend(lines['issues'])
    working['pins'], pin_issues = _pin_records(raw, split, choices)
    reply['issues'].extend(pin_issues)
    if raw.get('fasteners'):
        from . import fasteners
        reply['issues'].extend(fasteners.after_cut(raw, working, split, choices))
    sewing = cut_seams.prepare(prior,raw,split,operation_id=operation,destination=dest,
                               sew=request.get('sew',True),notch_choices=choices)
    for table in ('seams','notches','notch_pairs','notch_plans'):
        working[table] = sewing[table]
    from . import allowances
    allowances.after_cut(prior, working, split, pid)
    reply['issues'].extend(sewing['issues'])
    reply.update(new_seam=sewing['new_seam'],old_seams=sewing['old_seams'],line_mapping=lines['map'])
    reply['summaries'].extend(_mark_summaries(prior,sewing,pid,reply['children']))
    for line_id, parts in lines['map'].items():
        if len(parts)>1:
            reply['summaries'].append(f'「{prior["internal_lines"][line_id]["name"]}」分成 {len(parts)} 段')
    if live_cloth.state(scene) == live_cloth.RUNNING:
        reply['issues'].append(dict(key='running',message='请按空格暂停，再切开裁片。',xy=None,options=[]))
    if reply['issues']:
        return reply, None, None
    result = dict(operation_id=operation, line=key, source_piece=pid, sew=request.get('sew',True),
                  pieces={side:item['id'] for side,item in reply['children'].items()},
                  retained=split['keep'], new_seam=sewing['new_seam'])
    working['cuts'][operation] = result
    working['revision'] = raw['revision'] + 1
    evaluated = api._evaluate_source(working)
    # Existing unrelated invalid annotations need not block a valid cut.
    for line_id, row in evaluated['internal_lines'].items():
        if not row['valid'] and (line_id not in prior['internal_lines'] or prior['internal_lines'][line_id]['valid']):
            raise ValueError('切后片内线失效：' + row['name'] + ' · ' + row['message'])
    reply['ready'] = True
    return reply, working, evaluated


def preview(scene, request, actor):
    report, _, _ = _prepare(scene, request, actor)
    return deepcopy(report)


def commit(scene, request, actor):
    if actor == 'agent' and api.is_edit_locked(scene):
        raise ValueError('整件服装正在人工编辑，请先结束编辑并交给 agent。')
    report, working, evaluated = _prepare(scene, request, actor)
    if report.get('already_applied'):
        return deepcopy(report)
    if not report['ready']:
        raise ValueError('；'.join(issue['message'] for issue in report['issues']) or '切片预览尚未就绪。')
    encoded = api._dump(working)
    source_id = report['source_piece']
    records = piece_mesh._records(scene)
    queued = piece_mesh._requests(scene)
    spacings = {}
    if source_id in records or source_id in queued:
        spacing = queued.get(source_id, {}).get('spacing') or records[source_id]['spacing']
        spacings = {child['id']: spacing for child in report['children'].values()}
    piece_mesh.store_with_meshes(scene, encoded, evaluated, spacings,
                                 appearance_source=piece_mesh.object_for(scene, source_id))
    api._cache[scene.as_pointer()] = working, evaluated
    scene.update_tag()
    from . import simulation_controls
    if live_cloth.state(scene) == live_cloth.PAUSED:
        live_cloth.reset(scene)
        simulation_controls._playing.pop(scene.session_uid, None)
    simulation_controls._notices.pop(scene.session_uid, None)
    if evaluated.get('fasteners'):
        from . import fastener_objects
        fastener_objects.sync(scene, evaluated)
    if not bpy.app.background and bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message='服装打板 · 沿款式线切开')
    if actor == 'agent':
        api._announce(scene, [child['name'] for child in report['children'].values()])
    api._redraw(scene)
    report.update(revision=working['revision'],signature=api._signature(working))
    return deepcopy(report)
