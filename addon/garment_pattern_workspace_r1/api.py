"""In-Blender Python API. All distances are millimetres; ARC sweeps are radians."""

from copy import deepcopy
import hashlib
import json
from time import monotonic

import bpy
from bpy.app.handlers import persistent

from . import expressions, gestures, mirror_core, model, placement
from .snapping import distance
from .model import new_piece


DOCUMENT_KEY = 'gpw_pattern_document_v1'
_cache = {}
_locked = set()
_agent_notices = {}


def agent_notice(scene):
    """Short-lived viewport feedback shared by the two panes, outside undo history."""
    notice = _agent_notices.get(scene.as_pointer())
    return notice[1] if notice and monotonic() < notice[0] else ''


def _redraw(scene):
    for window in bpy.context.window_manager.windows:
        if window.scene == scene:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()


def _announce(scene, pieces):
    if bpy.app.background:
        return
    key = scene.as_pointer()
    deadline = monotonic() + 4.0
    caption = '、'.join(pieces[:3])
    if len(pieces) > 3:
        caption += f' 等 {len(pieces)} 片'
    label = f'agent 已更新 · {caption}' if caption else 'agent 已更新共用尺寸'
    _agent_notices[key] = (deadline, label)

    def expire():
        current = _agent_notices.get(key)
        if current and current[0] == deadline:
            _agent_notices.pop(key)
            for entry in bpy.data.scenes:
                if entry.as_pointer() == key:
                    _redraw(entry)
                    break
        return None

    bpy.app.timers.register(expire, first_interval=4.01)


def _empty():
    return {'schema': 1, 'revision': 0, 'params': {}, 'pieces': {}, 'seams': {}, 'pins': {},
            'grains': {}, 'fabrics': {}, 'notches': {}, 'notch_pairs': {}, 'notch_plans': {}, 'internal_lines': {},
            'mirror_pairs': {}, 'body_measurements': {}, 'allowances': {}}


def _dump(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _signature(data):
    return hashlib.sha256(_dump(data).encode('utf-8')).hexdigest()


def _entry(scene):
    key = scene.as_pointer()
    if key in _cache:
        return _cache[key]
    encoded = scene.get(DOCUMENT_KEY)
    raw = json.loads(encoded) if encoded is not None else _empty()
    _cache[key] = raw, _evaluate_source(raw)
    return _cache[key]


def _evaluate_source(raw):
    from . import fasteners, grain, internal_lines, notches, pins, seams, zippers

    if raw.get('schema') != 1:
        raise ValueError('此纸样数据版本不受支持')
    records = raw.setdefault('seams', {})
    pin_records = raw.setdefault('pins', {})
    for field in ('grains','fabrics'):
        if not isinstance(raw.setdefault(field, {}), dict):
            raise ValueError('布纹或面料数据格式无效')
    if not isinstance(pin_records, dict):
        raise ValueError('此纸样固定点数据格式无效')
    if not isinstance(records, dict):
        raise ValueError('此纸样配缝数据格式无效')
    for table in notches.TABLES:
        if not isinstance(raw.setdefault(table, {}), dict):
            raise ValueError('此纸样剪口或分段对位数据格式无效')
    if not isinstance(raw.setdefault('internal_lines', {}), dict):
        raise ValueError('纸样片内线数据格式无效')
    raw.setdefault('mirror_pairs', {})
    if not isinstance(raw.setdefault('body_measurements', {}), dict):
        raise ValueError('人台量体记录格式无效')
    mirror_core.validate_pairs(raw)
    params = expressions.parameters(raw['params'])
    pieces = {pid: model.resolve_piece(piece, params) for pid, piece in raw['pieces'].items()}
    placed = raw.get('placements', {})
    out = dict(raw, params=params, param_formulas=dict(raw['params']), pieces=pieces,
               placements={pid: placement.evaluate(piece, placed.get(pid)) for pid, piece in pieces.items()})
    out['seams'] = seams.evaluate(out, records) if records else {}
    out.update(fasteners.evaluate(out, raw))
    out['zippers'] = zippers.evaluate(out, raw.get('zippers', {}))
    out['pins'] = pins.evaluate(out, pin_records)
    out['grains'] = {pid: raw['grains'].get(pid) or grain.blank() for pid in pieces}
    notches.evaluate(out, raw)
    out['internal_lines'] = internal_lines.evaluate(out, raw['internal_lines'])
    from . import allowances, craft_state
    out['allowances'] = allowances.evaluate_all(out, raw.get('allowances', {}))
    out['piece_states'] = craft_state.evaluate_piece_states(out, raw.get('piece_states'))
    out['bonding_zones'] = craft_state.evaluate_bonding_zones(out, raw.get('bonding_zones'))
    out['edge_craft'] = craft_state.evaluate_edge_craft(out, raw.get('edge_craft'))
    out['tacks'] = craft_state.evaluate_tacks(out, raw.get('tacks'))
    from . import topstitch
    out['topstitches'] = topstitch.evaluate_topstitches(out, raw.get('topstitches'))
    return out


def view(scene):
    """Cached read-only view for viewport drawing. Use read() in user scripts."""
    return _entry(scene)[1]


def read(scene):
    """Return a detached evaluated snapshot, including IDs and current revision."""
    return deepcopy(view(scene))


def export_pattern_dxf(scene, filepath, piece_ids=None, *, overwrite=False, expected_revision=None,
                       simplify_tol_mm=0.08, size_label='M', world_2d_layout=False):
    """Write committed pieces as full-size millimetre DXF blocks and return a receipt."""
    from . import production_export
    return production_export.write(
        scene, filepath, piece_ids, overwrite=overwrite, expected_revision=expected_revision,
        simplify_tol_mm=simplify_tol_mm, size_label=size_label, world_2d_layout=world_2d_layout,
    )


def import_pattern_dxf(scene, filepath, *, clear_existing=False, generate_meshes=True, spacing_mm=10.0, actor='agent'):
    """Import an AAMA/ASTM DXF pattern file into editable 2D pieces in millimetres."""
    from . import production_dxf_import
    return production_dxf_import.import_dxf_to_scene(
        scene, filepath, clear_existing=clear_existing, generate_meshes=generate_meshes,
        spacing_mm=spacing_mm, actor=actor,
    )


def export_garment_mesh(scene, filepath, *, fmt='OBJ', include_thickness=True, include_hardware=True, pack_uv_01=False):
    """Export the published garment review cloth (+ optional thickness/hardware) as multi-material OBJ or FBX."""
    from . import production_export
    return production_export.export_review_mesh(
        scene, filepath, fmt=fmt, include_thickness=include_thickness,
        include_hardware=include_hardware, pack_uv_01=pack_uv_01,
    )


def read_source(scene):
    """Return the parametric authoring records including formulas and construction."""
    return deepcopy(_entry(scene)[0])


def inspect_seam_routes(scene, seam_ids=None, *, include_disabled=False):
    """Inspect 21 stations on the current cloth. Opt in to inspect seams before activation."""
    from . import seam_inspection
    return seam_inspection.inspect(scene, seam_ids, include_disabled=include_disabled)


def enable_inspected_seam(scene, seam_id, preview_key, *, actor='agent'):
    """Enable the inspected seam on the same cloth and avatar, preserving a healthy pause."""
    from . import live_cloth
    if live_cloth.retry_frame(scene) is not None:
        raise ValueError('当前停在受阻帧。请先处理试衣问题，再启用待装缝。')
    result = inspect_seam_routes(scene, [seam_id], include_disabled=True)
    row = result['seams'].get(seam_id)
    if not row:
        raise ValueError(result['skipped'][seam_id])
    if row['enabled']:
        raise ValueError('这条缝已经启用。')
    if not preview_key or row['preview_key'] != preview_key:
        raise ValueError('预览依据的裁片、试衣帧或人台已经改变，请重新检查待装缝。')
    return commit(scene, {'expected_revision': result['revision'],
                          'seam_actions': [{'op': 'ENABLE', 'id': seam_id}]}, actor=actor)


def inspect_section_coverage(scene, reference, pick_world_mm, piece_id, *, height_mm=None, reach_mm=80.,
                             expected_geometry=None):
    """Sample one piece at 72 equally spaced skin positions. All coordinates and lengths are mm."""
    from . import section_coverage
    return section_coverage.inspect(scene, reference, pick_world_mm, piece_id, height_mm=height_mm,
                                    reach_mm=reach_mm, expected_geometry=expected_geometry)


def place_point(previous, cursor, *, target=None, length_mm=None, angle_deg=None):
    """Resolve a proposed paper-space snap under the same exact locks as the pen."""
    def coordinate(value):
        x, y = value
        return expressions.number(x), expressions.number(y)

    cursor = coordinate(cursor)
    proposed = coordinate(target) if target is not None else cursor
    length = expressions.number(length_mm) if length_mm is not None else None
    if length is not None and length <= 0:
        raise ValueError('定长需大于零')
    angle = expressions.number(angle_deg) if angle_deg is not None else None
    if previous is None or (length is None and angle is None):
        return {'point': proposed, 'snapped': target is not None, 'gap_mm': 0.0}
    previous = coordinate(previous)
    locked = gestures.constrained(previous, proposed, length, angle)
    gap = distance(locked, proposed) if target is not None else 0.0
    if gap > 1e-7:
        return {'point': gestures.constrained(previous, cursor, length, angle),
                'snapped': False, 'gap_mm': gap}
    return {'point': locked, 'snapped': target is not None, 'gap_mm': gap}


def resolve_value(scene, piece_id, value):
    data = view(scene)
    if piece_id not in data['pieces']:
        raise ValueError(f'裁片 {piece_id!r} 已失效')
    return model.resolve_value(data['pieces'][piece_id], data['params'], value)


def is_edit_locked(scene):
    return scene.as_pointer() in _locked


def set_edit_lock(scene, enabled):
    if enabled:
        _locked.add(scene.as_pointer())
    else:
        _locked.discard(scene.as_pointer())


def _upsert(pieces, supplied):
    p = deepcopy(supplied)
    pid = p['id']
    if not isinstance(pid, str) or not pid:
        raise ValueError('裁片 ID 不能为空')
    if not p.get('name'):
        p['name'] = pid
    old = pieces.get(pid)
    if 'pleat_guides' in p or ('pleats' in p and p['pleats'] != (old or {}).get('pleats',{})):
        raise ValueError('请用 preview_pleat / commit_pleat 修改褶裥；put 只接收原始净样。')
    if old:
        by_id = {pt['id']:pt for pt in old['points']}
        for new in p['points']:
            prior = by_id.get(new.get('id'), {})
            if 'offset' in prior and 'offset' not in new:
                new['offset'] = deepcopy(prior['offset'])
        for field in ('operations','darts','pleats'):
            if field in old and field not in p:
                p[field] = deepcopy(old[field])
        if 'layout' not in p or p.get('layout') == [0., 0.]:
            p['layout'] = deepcopy(old.get('layout', [0.,0.]))
    p.setdefault('layout',[0.,0.]); p.setdefault('anchors',[])
    pieces[pid] = p
    return pid


def _change(source, action):
    op = action['op']
    # A script can name a construction step so rerunning it updates that step
    # in place. Later manual operations still replay on top in their old order.
    if 'action_id' in action:
        key = action['action_id']
        if not isinstance(key, str) or not key.strip():
            raise ValueError('构造动作 ID 须为非空文字')
        operations = source.setdefault('operations', [])
        updated = {k:deepcopy(v) for k,v in action.items() if k != 'piece'}
        for i, prior in enumerate(operations):
            if prior.get('action_id') == key:
                operations[i] = updated
                break
        else:
            operations.append(updated)
        return
    raw_points = source['points']
    if op == 'translate_layout':
        dx, dy = expressions.number(action['dx']), expressions.number(action['dy'])
        x,y = source.get('layout', (0.,0.)); source['layout'] = [x+dx,y+dy]
    elif op == 'rename':
        if not isinstance(action.get('name'), str) or not action['name'].strip():
            raise ValueError('裁片名称不能为空')
        source['name'] = action['name'].strip()
    elif op == 'set_formula':
        axis = action['axis']
        if axis not in ('x','y'):
            raise ValueError('轴须为 x 或 y')
        point = next((pt for pt in raw_points if pt['id'] == action['point']), None)
        if point is None:
            source.setdefault('operations', []).append({k:deepcopy(v) for k,v in action.items() if k!='piece'})
            return
        expression = action['expr']
        if isinstance(expression, str) and expression.strip():
            point.setdefault('formula', {})[axis] = expression
        else:
            point.get('formula', {}).pop(axis, None)
            point[axis] = expressions.number(action.get('value', expression))
    elif op in ('move_point','clear_offset','move_edge') and not source.get('operations'):
        if op == 'move_edge':
            i = model._index(source['edges'],action['edge']); indices = (i,(i+1)%len(raw_points))
        else:
            indices = (model._index(raw_points,action['point']),)
        for i in indices:
            pt = raw_points[i]
            if op == 'clear_offset':
                pt['offset'] = [0.,0.]
            else:
                x,y=pt.get('offset',(0,0))
                pt['offset'] = [x+expressions.number(action['dx']), y+expressions.number(action['dy'])]
    else:
        source.setdefault('operations', []).append({k:deepcopy(v) for k,v in action.items() if k!='piece'})


def _check_version(raw, request):
    expected = request.get('expected_revision', raw['revision'])
    if expected != raw['revision']:
        raise ValueError(f'版本冲突：预期 {expected}，当前 {raw["revision"]}，请重新预览')
    if 'expected_signature' in request and request['expected_signature'] != _signature(raw):
        raise ValueError('预览依据的纸样已改变，请重新预览')


def _check_selection(request, pieces, changed, companions=()):
    if 'piece_ids' not in request:
        return
    selection = request['piece_ids']
    if not isinstance(selection, (tuple, list)) or any(not isinstance(pid, str) for pid in selection):
        raise ValueError('piece_ids 应为裁片稳定 ID 列表')
    missing = set(selection) - pieces.keys()
    if missing:
        raise ValueError(f'所选裁片已失效：{sorted(missing)}')
    outside = changed.difference(set(selection).union(companions))
    if outside:
        raise ValueError(f'本次变更还会影响未选裁片：{sorted(outside)}。请复核共用尺寸或扩大选择')


def _locked_pieces(scene):
    ui = getattr(scene, 'gpw_ui', None)
    if ui is None:
        return set()
    return set(ui.pane_2d.locked.splitlines()) | set(ui.pane_3d.locked.splitlines())


def _require_unlocked(pieces, ids, locked):
    if conflict := sorted(locked.intersection(ids)):
        names = '、'.join(f'{pieces[pid]["name"]}（{pid}）' for pid in conflict)
        raise ValueError(f'镜像裁片已锁定：{names}。请先解锁再编辑。')


def _stage_mirror_relation(scene, raw, prior, working, placements, params, request, locked):
    extra = set(request) - {'op', 'pair', 'source', 'target', 'name', 'layout_mm', 'plane', 'seams',
                            'expected_revision', 'expected_signature'}
    if extra:
        raise ValueError(f'未知镜像请求字段：{sorted(extra)}')
    key, op = request.get('pair'), request.get('op')
    if not isinstance(key, str) or not key.strip() or op not in ('create', 'unlink'):
        raise ValueError('镜像操作须指定非空关系 ID，并选择创建或解除')
    existing = raw['mirror_pairs'].get(key)
    if op == 'unlink':
        if existing is None:
            return (), {}
        _require_unlocked(working['pieces'], (existing['source'], existing['target']), locked)
        working['mirror_pairs'] = {pid: pair for pid, pair in raw['mirror_pairs'].items() if pid != key}
        return (), {}

    source, target = request.get('source'), request.get('target')
    if any(not isinstance(pid, str) or not pid.strip() for pid in (source, target)) or source == target:
        raise ValueError('镜像两侧须为不同的非空裁片 ID')
    if existing is not None:
        if (source, target) != (existing['source'], existing['target']):
            raise ValueError(f'镜像关系 {key} 已用于其他裁片')
        return (), {}
    if source not in working['pieces']:
        raise ValueError(f'原裁片 {source} 已失效')
    if working['pieces'][source].get('pleats') or any(h['receiver']['piece']==source for h in raw.get('pleat_receivers',{}).values()):
        raise ValueError('请先移除该片褶裥再创建镜像，或复制为独立片后分别插褶。')
    if target in working['pieces'] or mirror_core.pair_for(raw, source):
        raise ValueError('目标裁片 ID 已占用，或原裁片已经在另一组镜像关系中')
    _require_unlocked(working['pieces'], (source,), locked)
    name = request.get('name', target)
    if not isinstance(name, str) or not name.strip():
        raise ValueError('镜像裁片名称不能为空')
    original = prior['pieces'][source]
    _, extent = placement._projected_bounds(original, (1., 0.), (0., 0.))
    default_layout = [original['layout'][0] + 2 * extent + 25., original['layout'][1]]
    layout = request.get('layout_mm', default_layout)
    if not isinstance(layout, (tuple, list)) or len(layout) != 2:
        raise ValueError('目标 2D 桌面位置须为两个毫米坐标')
    prototype = {'id': target, 'name': name.strip(), 'layout': [expressions.number(v) for v in layout]}
    working['pieces'][target] = mirror_core.reflect(working['pieces'][source], prototype, params)
    working['mirror_pairs'] = dict(raw['mirror_pairs'])
    working['mirror_pairs'][key] = {'source': source, 'target': target}
    if source in raw.get('panel_layers', {}):
        working['panel_layers'] = {**raw['panel_layers'], target: raw['panel_layers'][source]}
    reflected = model.resolve_piece(working['pieces'][target], params)
    from . import mirror_pose
    plane = request['plane'] if 'plane' in request else mirror_pose.default_plane(scene)
    placements[target] = mirror_pose.initial_placement(original, reflected, prior['placements'][source],
                                                       plane)
    selected = request.get('seams', ())
    if not isinstance(selected, (list, tuple)) or any(not isinstance(sid, str) for sid in selected):
        raise ValueError('待复制的配缝须为稳定 ID 列表')
    return ({'id': key, 'seams': list(dict.fromkeys(selected))},), {target: reflected}


def _spread_mirror_geometry(raw, working, params, request, locked):
    pieces = working['pieces']
    direct = {pid for pid, piece in pieces.items() if pid in raw['pieces']
              and piece is not raw['pieces'][pid] and mirror_core.contour(piece) != mirror_core.contour(raw['pieces'][pid])}
    companions, propagated = set(), set()
    selected = request.get('piece_ids', ())
    for pair in working['mirror_pairs'].values():
        source, target = pair['source'], pair['target']
        if {source, target}.intersection(direct):
            if target in direct and source not in direct:
                source, target = target, source
            _require_unlocked(pieces, (source, target), locked)
        elif working['params'] == raw['params'] or target not in raw['pieces']:
            continue
        candidate = mirror_core.reflect(pieces[source], pieces[target], params)
        if target in direct and mirror_core.contour(candidate) != mirror_core.contour(pieces[target]):
            raise ValueError(f'两侧 {source} 与 {target} 的净样编辑不一致，请从一侧提交')
        if isinstance(selected, (list, tuple)):
            if target not in direct and source in selected:
                companions.add(target)
            if source not in direct and target in selected and working['params'] != raw['params']:
                companions.add(source)
        if candidate != pieces[target]:
            pieces[target] = candidate
            propagated.add(target)
    return companions, propagated


def _prepare(scene, request, mirror_request=None):
    raw, prior = _entry(scene)
    _check_version(raw, mirror_request if mirror_request is not None else request)
    unknown = set(request)-{'put','actions','set_params','piece_ids','seam_actions','pin_actions','grain_actions',
                            'notch_actions','line_actions','expected_revision','expected_signature','body_section',
                            'fastener_actions','zipper_actions','piece_state_updates','bonding_zone_actions',
                            'edge_craft_actions','tack_actions','topstitch_actions'}
    if unknown:
        raise ValueError(f'未知请求字段：{sorted(unknown)}')
    for head in raw.get('pleat_receivers',{}).values():
        for action in request.get('seam_actions',()):
            if action.get('id', action.get('record',{}).get('id')) in head['seams']:
                raise ValueError('此缝段参与褶头与接收带的分层配缝。请先解除褶头连接，再单独编辑该段。')
    working = dict(raw, params=dict(raw['params']), pieces=dict(raw['pieces']))
    placements = dict(raw.get('placements', {}))
    resolved_pieces = {}
    changed = set()
    try:
        if 'body_section' in request:
            from . import body_section
            if set(request) - {'body_section', 'expected_revision', 'expected_signature'}:
                raise ValueError('请单独确认本次人台围度，再进行其他纸样编辑。')
            name, record = body_section.stage(scene, raw, request['body_section'])
            working['body_measurements'] = {**raw['body_measurements'], name: record}
            working['params'][name] = record['length_mm']
        working['params'].update(request.get('set_params',{}))
        params = expressions.parameters(working['params'])
        seen = set()
        for p in request.get('put', []):
            pid = _upsert(working['pieces'],p)
            if pid in seen:
                raise ValueError(f'一次提交重复定义裁片 {pid}')
            seen.add(pid); changed.add(pid)
        for act in request.get('actions', []):
            pid = act['piece']
            if pid not in working['pieces']:
                raise ValueError(f'裁片 {pid} 已失效')
            if working['pieces'][pid].get('pleats') and act.get('op') in ('dart_record','dart_transfer'):
                raise ValueError('请先移除褶裥，再从省道编辑入口修改原省。')
            if working['pieces'][pid].get('pleats') and act.get('op') in ('move_edge','set_edge','split_edge'):
                from .seams import _edge_identity
                source=working['pieces'][pid]
                flat=model.resolve_piece(dict(source,pleats={}),params)
                displayed=model.resolve_piece(source,params)
                edge_id=act.get('edge')
                original=next((i for i,e in enumerate(flat['edges']) if e['id']==edge_id),None)
                if original is None:
                    raise ValueError(f'{edge_id} 是插褶产生的净边，请编辑褶裥参数，或先移除褶裥再修改原边。')
                actual=model._index(displayed['edges'],edge_id)
                if _edge_identity(flat,original)!=_edge_identity(displayed,actual):
                    raise ValueError(f'净边 {edge_id} 已拆为褶口的多个保留段。请先移除褶裥再拆边或改曲线。')
                if act.get('op')=='set_edge' and any(k in act['values'] for k in ('c1','c2')):
                    from . import geometry
                    shift=geometry._sub(geometry._xy(displayed['points'][actual]),geometry._xy(flat['points'][original]))
                    if max(map(abs,shift))>1e-7:
                        values=deepcopy(act['values'])
                        for k in ('c1','c2'):
                            if k in values:
                                if any(isinstance(v,str) for v in values[k]):
                                    raise ValueError('移动岸的公式曲柄请在原净样上编辑，再重新应用褶裥。')
                                values[k]=list(geometry._sub(values[k],shift))
                        act=dict(act,values=values)
            if act.get('op') in placement.OPERATIONS:
                if act['op'] == 'placement_wrap':
                    _require_limb_arrangement(scene, pid)
                if pid not in resolved_pieces:
                    resolved_pieces[pid] = model.resolve_piece(working['pieces'][pid], params)
                current = resolved_pieces[pid]
                record, spatial = placement.stage(current, placements.get(pid), act)
                if record is not None:
                    placements[pid], _ = placement.reconcile(current, record, evaluation=spatial)
                    changed.add(pid)
                continue
            if working['pieces'][pid] is raw['pieces'].get(pid):
                working['pieces'][pid] = deepcopy(working['pieces'][pid])
            changed.add(pid)
            if act.get('op') == 'set_formula' and act.get('expr') == '' and 'value' not in act:
                axis = act['axis']
                if axis not in ('x', 'y'):
                    raise ValueError('轴须为 x 或 y')
                current = model.resolve_piece(dict(working['pieces'][pid],pleats={}), params)
                point = current['points'][model._index(current['points'], act['point'])]
                offset = point.get('offset', (0., 0.))
                act = dict(act, value=point[axis] - offset[0 if axis == 'x' else 1])
            _change(working['pieces'][pid], act)
            resolved_pieces.pop(pid, None)
        locked = _locked_pieces(scene) if working['mirror_pairs'] or mirror_request is not None else set()
        created = ()
        if mirror_request is not None:
            created, new_pieces = _stage_mirror_relation(scene, raw, prior, working, placements, params,
                                                         mirror_request, locked)
            resolved_pieces.update(new_pieces)
            changed.update(new_pieces)
        companions, propagated = _spread_mirror_geometry(raw, working, params, request, locked)
        for pid in propagated:
            resolved_pieces.pop(pid, None)
        changed.update(propagated)
        if working['params'] != raw['params']:
            changed.update(working['pieces'])
        evaluated = dict(prior, pieces=dict(prior['pieces']), placements=dict(prior['placements']),
                         params=params, param_formulas=dict(working['params']), body_measurements=working['body_measurements'])
        if 'panel_layers' in working:
            evaluated['panel_layers'] = working['panel_layers']
        pleat_changed = False
        reapplied={}
        for ident,head in raw.get('pleat_receivers',{}).items():
            owners={head['piece'],head['receiver']['piece']}
            for owner in changed&owners:
                proposed=model.resolve_piece(working['pieces'][owner],params)
                old_piece=prior['pieces'][owner]
                if any(proposed.get(k)!=old_piece.get(k) for k in ('points','edges','pleat_guides')):
                    if owners & _locked_pieces(scene):
                        raise ValueError('褶头或接收片已锁定，请先解锁再调整净样。')
                    reapplied[ident]=head
                    break
        if reapplied:
            from . import pleat_sewing
            pleat_sewing.strip(working,reapplied)
            evaluated['pleat_receivers']=working['pleat_receivers']
        for pid in tuple(changed):
            resolved = resolved_pieces.get(pid)
            if resolved is None:
                resolved = model.resolve_piece(working['pieces'][pid], params)
            if working.get('dart_follow',{}).get(pid) and pid in prior['pieces']:
                from . import dart_dependencies
                dart_dependencies.replay(working,placements,pid,prior['pieces'][pid],resolved)
            if working['pieces'][pid].get('pleats') and pid in raw['pieces'] and resolved != prior['pieces'][pid]:
                from . import live_cloth, pleat_dependencies
                if pid in _locked_pieces(scene) or live_cloth.state(scene)==live_cloth.RUNNING:
                    raise ValueError(f'请先暂停模拟并解锁裁片 {pid}，再调整褶裥的上游净样。')
                _, old_maps=model.resolve_piece(raw['pieces'][pid],prior['params'],with_pleat_maps=True)
                _, new_maps=model.resolve_piece(working['pieces'][pid],params,with_pleat_maps=True)
                working['placements']=placements
                pleat_dependencies.migrate(working,prior,pid,old_maps,new_maps)
                placements=working['placements']
                pleat_changed=True
            record, spatial = placement.reconcile(resolved, placements.get(pid))
            if record is not None:
                placements[pid] = record
            if (resolved == prior['pieces'].get(pid) and working['pieces'][pid] == raw['pieces'].get(pid)
                    and record == raw.get('placements', {}).get(pid)):
                changed.discard(pid)
            else:
                evaluated['pieces'][pid] = resolved
                evaluated['placements'][pid] = spatial
        if placements or 'placements' in raw:
            working['placements'] = placements
        evaluated['mirror_pairs'] = working['mirror_pairs']
        _check_selection(request, working['pieces'], changed, companions)
        changed_seams = []
        records = working['seams']
        paper_changed = set()
        for pid in changed:
            before, after = prior['pieces'].get(pid), evaluated['pieces'][pid]
            if before is None or before['points'] != after['points'] or before['edges'] != after['edges']:
                paper_changed.add(pid)
        linked_paper = set()
        for pair in working['mirror_pairs'].values():
            sides = {pair['source'], pair['target']}
            if paper_changed.intersection(sides):
                linked_paper.update(sides)
        if linked_paper:
            from . import live_cloth
            _require_unlocked(working['pieces'], linked_paper, locked)
            if live_cloth.state(scene) == live_cloth.RUNNING:
                raise ValueError('请先暂停模拟，再编辑左右镜像净样')
            for pid in sorted(linked_paper):
                status = evaluated['placements'][pid]
                if status['status'] != 'OK':
                    raise ValueError(f'{evaluated["pieces"][pid]["name"]}（{pid}）摆位引用失效：{status["warning"]}')
        if 'seam_actions' in request or (records and paper_changed):
            from . import seams

            working['seams'], evaluated['seams'] = seams.prepare(evaluated, records, request.get('seam_actions', ()))
            current, previous = evaluated['seams'], prior['seams']
            changed_seams = sorted(sid for sid in current.keys() | previous.keys()
                                   if current.get(sid) != previous.get(sid))
        from . import fasteners, grain
        fastening_changes = {}
        if request.get('fastener_actions') or (paper_changed and raw.get('fasteners')):
            if request.get('fastener_actions'):
                tables = fasteners.prepare(evaluated, working, request['fastener_actions'])
                for name, table in tables.items():
                    if table != working.get(name, {}):
                        working[name] = table
            evaluated.update(fasteners.evaluate(evaluated, working))
            for part_id, part in evaluated['fasteners'].items():
                conflict = part.get('opening_conflict')
                if conflict and request.get('fastener_actions'):
                    old = prior['fasteners'].get(part_id)
                    if old != part or prior['fasteners'].get(conflict) != evaluated['fasteners'][conflict]:
                        raise ValueError(part['reason'])
            owners = set()
            for name in fasteners.TABLES:
                old, new = prior[name], evaluated[name]
                keys = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
                fastening_changes['changed_' + name] = keys
                for key in keys:
                    for version in (prior, evaluated):
                        record = version[name].get(key)
                        if record is None:
                            continue
                        if name == 'fasteners':
                            owners.add(record['piece'])
                        else:
                            owners.update(version['fasteners'][record[side]]['piece'] for side in ('button', 'hole'))
            _check_selection(request, working['pieces'], owners, companions)
            if request.get('fastener_actions') and owners.intersection(_locked_pieces(scene)):
                raise ValueError('涉及的扣件裁片已锁定，请先解锁。')
        changed_pins = []
        edited_opening = any(
            prior['fasteners'].get(key, {}).get('worked') or evaluated['fasteners'].get(key, {}).get('worked')
            for key in fastening_changes.get('changed_fasteners', ()))
        if 'pin_actions' in request or (raw['pins'] and (paper_changed or edited_opening)):
            from . import live_cloth, pins
            if request.get('pin_actions') and live_cloth.state(scene) != live_cloth.IDLE:
                raise ValueError('请先还原摆位再放针或永久删针；暂停时可以释放本轮固定点')
            working['pins'], evaluated['pins'] = pins.prepare(evaluated, working['pins'], request.get('pin_actions', ()))
            current, previous = evaluated['pins'], prior['pins']
            changed_pins = sorted(key for key in current.keys() | previous.keys() if current.get(key) != previous.get(key))
            owners = {table[key]['piece'] for key in changed_pins for table in (current, previous) if key in table}
            _check_selection(request, working['pieces'], owners, companions)
        arrows, fabrics = working['grains'], working['fabrics']
        if 'grain_actions' in request:
            arrows, fabrics = grain.prepare(evaluated, working, request['grain_actions'])
            working['grains'], working['fabrics'] = arrows, fabrics
        changed_fabrics = sorted(k for k in fabrics.keys() | raw['fabrics'].keys() if fabrics.get(k) != raw['fabrics'].get(k))
        changed_grains = sorted(k for k in arrows.keys() | raw['grains'].keys() if arrows.get(k) != raw['grains'].get(k))
        if changed_grains or pleat_changed or evaluated['pieces'].keys() != prior['pieces'].keys():
            evaluated['grains'] = {pid: arrows.get(pid) or grain.blank() for pid in evaluated['pieces']}
        evaluated['fabrics'] = fabrics
        affected = set(changed_grains)
        for pid, record in arrows.items():
            if record['fabric'] in changed_fabrics and grain.material_key(evaluated, pid) != grain.material_key(prior, pid):
                affected.add(pid)
        _check_selection(request, working['pieces'], affected)
        from . import notches
        notch_changes = {'changed_' + k: [] for k in notches.TABLES}
        if 'notch_actions' in request or ((paper_changed or changed_seams) and any(raw[k] for k in notches.TABLES)):
            working.update(notches.prepare(evaluated, working, request.get('notch_actions', ())))
            notches.evaluate(evaluated, working)
            notch_changes, owners = notches.changes(prior, evaluated)
            _check_selection(request, working['pieces'], owners, companions)
        line_ids = []
        line_actions = request.get('line_actions', ())
        if 'line_actions' in request or (paper_changed and raw['internal_lines']):
            from . import internal_lines, mirror_details

            working['internal_lines'], current_lines = internal_lines.prepare(
                evaluated, working['internal_lines'], mirror_details.line_operations(line_actions),
                previous=prior['internal_lines'], dirty_pieces=paper_changed)
            earlier = prior['internal_lines']
            evaluated['internal_lines'] = current_lines
            line_ids = sorted(key for key in earlier.keys() | current_lines.keys()
                              if earlier.get(key) != current_lines.get(key)
                              or raw['internal_lines'].get(key) != working['internal_lines'].get(key))
            owners = {table[key]['piece'] for key in line_ids for table in (earlier,current_lines) if key in table}
            _check_selection(request, working['pieces'], owners, companions)
        if working['mirror_pairs'] and (created or paper_changed or line_ids or changed_grains
                                        or changed_seams or any(notch_changes.values())):
            from . import mirror_details
            tables, affected = mirror_details.stage(raw, working, evaluated, created=created,
                                                    paper_changed=paper_changed, line_actions=line_actions,
                                                    locked=locked)
            selected = request.get('piece_ids', ())
            if isinstance(selected, (list, tuple)):
                for pid in selected:
                    relation = mirror_core.pair_for(working, pid)
                    if relation and relation[1] in affected:
                        companions.add(relation[1])
            _check_selection(request, working['pieces'], affected, companions)
            if any(working.get(key) != value for key, value in tables.items()):
                working.update(tables)
                evaluated = _evaluate_source(working)
                changed_seams = sorted(sid for sid in evaluated['seams'].keys() | prior['seams'].keys()
                                       if evaluated['seams'].get(sid) != prior['seams'].get(sid))
                changed_grains = sorted(pid for pid in working['grains'].keys() | raw['grains'].keys()
                                       if working['grains'].get(pid) != raw['grains'].get(pid))
                notch_changes, _ = notches.changes(prior, evaluated)
                line_ids = sorted(key for key in working['internal_lines'].keys() | raw['internal_lines'].keys()
                                  if working['internal_lines'].get(key) != raw['internal_lines'].get(key)
                                  or evaluated['internal_lines'].get(key) != prior['internal_lines'].get(key))
        if reapplied:
            for head in reapplied.values():
                pleat_sewing.attach(working,evaluated,head['piece'],head['pleat'],head['end'],head['receiver'])
            evaluated=_evaluate_source(working)
            changed_seams=sorted(k for k in prior['seams'].keys()|evaluated['seams'].keys()
                                 if prior['seams'].get(k)!=evaluated['seams'].get(k))
        if (pleat_changed or line_actions or reapplied) and any(p.get('pleats') for p in working['pieces'].values()):
            from . import pleat_dependencies
            pleat_dependencies.check_valid(evaluated,prior)
            owners={row[ab]['piece'] for key,row in working['seams'].items() if row!=raw['seams'].get(key) for ab in 'ab'}
            if conflict:=_locked_pieces(scene)&owners:
                raise ValueError(f'受褶裥影响的缝合片已锁定：{sorted(conflict)}。请先解锁再改尺寸。')
        if working.get('allowances') and (paper_changed or created or any(notch_changes.values())):
            from . import allowances
            if created:
                allowances.mirror_new(working, created)
            dirty = set(paper_changed)
            for mark_id in notch_changes['changed_notches']:
                for doc in (prior, evaluated):
                    if mark := doc['notches'].get(mark_id):
                        dirty.add(mark['piece'])
            dirty.update(working['mirror_pairs'][entry['id']]['target'] for entry in created)
            if notch_changes['changed_notches']:
                table = dict(working['allowances'])
                for pid in dirty.intersection(table):
                    saved = table[pid]
                    marks = {k: v for k,v in saved.get('notches', {}).items()
                             if working['notches'].get(k, {}).get('piece') == pid}
                    if marks != saved.get('notches', {}):
                        if marks or saved['edges'] or saved['corners']:
                            table[pid] = dict(saved, notches=marks)
                        else:
                            del table[pid]
                working['allowances'] = table
            records = {pid: working['allowances'][pid] for pid in dirty if pid in working['allowances']}
            unchanged = {k: v for k,v in evaluated.get('allowances', {}).items() if k not in dirty}
            evaluated['allowances'] = {**unchanged, **allowances.evaluate_all(evaluated, records)}
        zipper_changes = []
        if request.get('zipper_actions') or (paper_changed and raw.get('zippers')):
            from . import zippers

            old = raw.get('zippers', {})
            new = zippers.prepare(evaluated, old, request.get('zipper_actions', ()))
            zipper_changes = sorted(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))
            owners = {table[key][side]['piece'] for key in zipper_changes for table in (old, new)
                      if key in table for side in ('a', 'b')}
            _check_selection(request, working['pieces'], owners, companions)
            _require_unlocked(working['pieces'], owners, _locked_pieces(scene))
            if new:
                working['zippers'] = new
                evaluated['zippers'] = zippers.evaluate(evaluated, new)
            else:
                working.pop('zippers', None)
                evaluated['zippers'] = {}
        if 'zippers' in working or raw.get('zippers'):
            pass
        craft_changes = {}
        from . import craft_state
        if request.get('piece_state_updates') or (changed and raw.get('piece_states')):
            old_ps = raw.get('piece_states', {})
            new_ps = craft_state.prepare_piece_states(evaluated, old_ps, request.get('piece_state_updates') or {})
            ps_diff = sorted(k for k in old_ps.keys() | new_ps.keys() if old_ps.get(k) != new_ps.get(k))
            if new_ps:
                working['piece_states'] = new_ps
            else:
                working.pop('piece_states', None)
            evaluated['piece_states'] = craft_state.evaluate_piece_states(evaluated, new_ps)
            if ps_diff:
                craft_changes['changed_piece_states'] = ps_diff
        if request.get('bonding_zone_actions') or ((paper_changed or line_ids) and raw.get('bonding_zones')):
            old_bz = raw.get('bonding_zones', {})
            new_bz, eval_bz = craft_state.prepare_bonding_zones(evaluated, old_bz, request.get('bonding_zone_actions'))
            bz_diff = sorted(k for k in old_bz.keys() | new_bz.keys() if old_bz.get(k) != new_bz.get(k))
            if new_bz:
                working['bonding_zones'] = new_bz
            else:
                working.pop('bonding_zones', None)
            evaluated['bonding_zones'] = eval_bz
            if bz_diff:
                craft_changes['changed_bonding_zones'] = bz_diff
        if request.get('edge_craft_actions') or ((paper_changed or line_ids) and raw.get('edge_craft')):
            old_ec = raw.get('edge_craft', {})
            new_ec, eval_ec = craft_state.prepare_edge_craft(evaluated, old_ec, request.get('edge_craft_actions'))
            ec_diff = sorted(k for k in old_ec.keys() | new_ec.keys() if old_ec.get(k) != new_ec.get(k))
            if new_ec:
                working['edge_craft'] = new_ec
            else:
                working.pop('edge_craft', None)
            evaluated['edge_craft'] = eval_ec
            if ec_diff:
                craft_changes['changed_edge_craft'] = ec_diff
        if request.get('tack_actions') or (paper_changed and raw.get('tacks')):
            old_tk = raw.get('tacks', {})
            new_tk, eval_tk = craft_state.prepare_tacks(evaluated, old_tk, request.get('tack_actions'))
            tk_diff = sorted(k for k in old_tk.keys() | new_tk.keys() if old_tk.get(k) != new_tk.get(k))
            if new_tk:
                working['tacks'] = new_tk
            else:
                working.pop('tacks', None)
            evaluated['tacks'] = eval_tk
            if tk_diff:
                craft_changes['changed_tacks'] = tk_diff
        if request.get('topstitch_actions') or ((paper_changed or line_ids) and raw.get('topstitches')):
            from . import topstitch
            old_ts = raw.get('topstitches', {})
            new_ts, eval_ts = topstitch.prepare_topstitches(evaluated, old_ts, request.get('topstitch_actions'))
            ts_diff = sorted(k for k in old_ts.keys() | new_ts.keys() if old_ts.get(k) != new_ts.get(k))
            if new_ts:
                working['topstitches'] = new_ts
            else:
                working.pop('topstitches', None)
            evaluated['topstitches'] = eval_ts
            if ts_diff:
                craft_changes['changed_topstitches'] = ts_diff
        if working == raw:
            changed.clear()
        changed_pairs = sorted(key for key in working['mirror_pairs'].keys() | raw['mirror_pairs'].keys()
                               if working['mirror_pairs'].get(key) != raw['mirror_pairs'].get(key))
        overlay_changes = dict(notch_changes, changed_internal_lines=line_ids, changed_mirror_pairs=changed_pairs)
        overlay_changes.update(fastening_changes)
        overlay_changes.update(craft_changes)
        if zipper_changes:
            overlay_changes['changed_zippers'] = zipper_changes
        if 'body_section' in request:
            measurement_name = request['body_section']['name']
            overlay_changes['changed_body_measurements'] = (
                [measurement_name] if working['body_measurements'] != raw['body_measurements'] else [])
        mirrors = (created, linked_paper)
        return working, evaluated, sorted(changed), changed_seams, changed_pins, changed_grains, changed_fabrics, overlay_changes, mirrors
    except (KeyError, IndexError, TypeError, ArithmeticError, RecursionError) as exc:
        raise ValueError(f'无效的纸样编辑请求：{exc}') from exc


def preview(scene, request, actor='agent'):
    """Validate atomically without mutation. Submit with the returned revision."""
    return _preview(scene, request, actor)


def preview_mirror(scene, request, actor='agent'):
    """Preview creation or removal of one stable left–right relationship."""
    if not isinstance(request, dict):
        raise ValueError('镜像操作须为记录')
    return _preview(scene, {}, actor, mirror_request=request)


def _preview(scene, request, actor, *, mirror_request=None):
    if actor not in ('agent', 'ui'):
        raise ValueError('未知操作入口')
    raw, evaluated, changed, changed_seams, changed_pins, changed_grains, changed_fabrics, overlays, _ = (
        _prepare(scene, request, mirror_request))
    if overlays.get('changed_fasteners') or overlays.get('changed_fastener_pairs'):
        from . import worked_passage
        worked_passage.check_edit(scene, _entry(scene)[1], evaluated)
    return {'revision':raw['revision'], 'signature':_signature(_entry(scene)[0]),
            'changed':changed, 'changed_seams':changed_seams, 'changed_pins':changed_pins,
            'changed_grains':changed_grains, 'changed_fabrics':changed_fabrics, **overlays, 'document':deepcopy(evaluated)}


def preview_placement(scene, request, actor='agent'):
    """Validate a single-piece 3D trial without serializing the whole garment."""
    if actor not in ('agent', 'ui'):
        raise ValueError('未知操作入口')
    raw, evaluated = _entry(scene)
    _check_version(raw, request)
    unknown = set(request) - {'actions', 'piece_ids', 'expected_revision', 'expected_signature'}
    actions = request.get('actions')
    if unknown or not isinstance(actions, (tuple, list)) or not actions or any(
            not isinstance(action, dict) or action.get('op') not in placement.OPERATIONS for action in actions):
        raise ValueError('单片摆位预览只接受 placement_* 动作')
    pid = actions[0].get('piece')
    if not isinstance(pid, str) or any(action.get('piece') != pid for action in actions):
        raise ValueError('一次摆位预览只接受同一裁片的动作')
    piece = evaluated['pieces'].get(pid)
    if piece is None:
        raise ValueError(f'裁片 {pid} 已失效')
    original = raw.get('placements', {}).get(pid)
    record, spatial = original, evaluated['placements'][pid]
    try:
        for action in actions:
            record, spatial = placement.stage(piece, record, action, live=spatial)
        changed = {pid} if record != original else set()
        _check_selection(request, evaluated['pieces'], changed)
        return {'revision': raw['revision'], 'changed': sorted(changed), 'placement': deepcopy(spatial)}
    except (KeyError, IndexError, TypeError, ArithmeticError, RecursionError) as exc:
        raise ValueError(f'无效的纸样编辑请求：{exc}') from exc


def _require_limb_arrangement(scene, piece_id):
    from . import live_cloth
    if live_cloth.state(scene) != live_cloth.IDLE:
        raise ValueError('请先还原到摆位，再沿手臂重新摆袖。')
    if piece_id in scene.gpw_ui.pane_3d.locked.splitlines():
        raise ValueError('该袖片已在三维窗锁定，请先解除锁定。')


def preview_limb_arrangement(scene, reference, piece_id, picks_mm, *, actor='agent', **options):
    """Fit a transient sleeve placement to three world-space skin picks in mm."""
    from . import body_section, limb_fit, piece_mesh
    if actor not in ('ui', 'agent'):
        raise ValueError('未知操作入口')
    raw, document = _entry(scene)
    piece = document['pieces'].get(piece_id)
    if piece is None:
        raise ValueError('请先指定要试摆的袖片。')
    _require_limb_arrangement(scene, piece_id)
    signature = body_section._geometry(scene, reference, fresh=True).signature
    profile = limb_fit.fit(scene, reference, piece, picks_mm, **options)
    action = {'op': 'placement_wrap', 'piece': piece_id, 'profile': profile}
    request = {'actions': [action], 'piece_ids': [piece_id],
               'expected_revision': raw['revision'], 'expected_signature': _signature(raw)}
    preview_placement(scene, request, actor)
    return {'request': request, 'request_signature': piece_mesh._signature(request),
            'scene_uid': scene.session_uid, 'reference_uid': reference.session_uid,
            'surface_signature': signature}


def commit_limb_arrangement(scene, reference, preview, *, actor='agent'):
    """Commit an inspected placement only while its garment and body still match."""
    from . import body_section, piece_mesh
    if (reference is None or scene.session_uid != preview.get('scene_uid')
            or reference.session_uid != preview.get('reference_uid')
            or body_section._geometry(scene, reference, fresh=True).signature != preview.get('surface_signature')):
        raise ValueError('预览依据的人台、姿态或场景已改变，请重新取点试摆。')
    request = preview.get('request')
    if not isinstance(request, dict) or piece_mesh._signature(request) != preview.get('request_signature'):
        raise ValueError('摆袖预览已被更改，请用新的参数重新预览。')
    actions = request.get('actions', ())
    if len(actions) != 1 or actions[0].get('op') != 'placement_wrap':
        raise ValueError('摆袖提交需要一个已预览的分段摆位。')
    return commit(scene, request, actor=actor)


def commit(scene, request, actor='agent'):
    """Apply one undoable edit to the Scene. A failed operation preserves the last revision."""
    return _commit(scene, request, actor)


def commit_mirror(scene, request, actor='agent'):
    """Create or unlink one mirror pair in a single native undo step."""
    if not isinstance(request, dict):
        raise ValueError('镜像操作须为记录')
    return _commit(scene, {}, actor, mirror_request=request)


def _enabled_existing_seams(before, after):
    """Identify a pure activation even when the caller uses PUT or enables several seams."""
    if any(before.get(key) != after.get(key) for key in (before.keys() | after.keys()) - {'seams'}):
        return ()
    old, new = before['seams'], after['seams']
    if old.keys() != new.keys():
        return ()
    changed = tuple(key for key in new if old[key] != new[key])
    if any(old[key].get('enabled') is not False or new[key] != dict(old[key], enabled=True)
           for key in changed):
        return ()
    return changed


def _commit(scene, request, actor, *, mirror_request=None):
    if actor not in ('agent','ui'):
        raise ValueError('未知操作入口')
    if actor == 'agent' and is_edit_locked(scene):
        raise ValueError('整件服装正在人工编辑，请结束编辑并交给 agent')
    raw, prior = _entry(scene)
    updated, evaluated, changed, changed_seams, changed_pins, changed_grains, changed_fabrics, overlays, mirrors = (
        _prepare(scene, request, mirror_request))
    created, linked_paper = mirrors
    grain_write = bool(changed_grains or changed_fabrics)
    if updated == raw:
        return {'revision':raw['revision'], 'changed':[], 'changed_seams':[], 'changed_pins':[], 'changed_grains':[], 'changed_fabrics':[], **overlays}
    seam_write = updated['seams'] != raw['seams']
    from . import notches
    line_ids = overlays['changed_internal_lines']
    notch_write = any(overlays['changed_'+table] for table in notches.TABLES)
    zipper_write = bool(overlays.get('changed_zippers'))
    physical_edit = seam_write or zipper_write or (notch_write and notches.sewing_key(prior) != notches.sewing_key(evaluated))
    fastener_write = bool(overlays.get('changed_fasteners') or overlays.get('changed_fastener_pairs'))
    live_latch = False
    if fastener_write:
        from . import fastener_physics, live_cloth, worked_passage
        worked_passage.check_edit(scene, prior, evaluated)
        live_latch = fastener_physics.structure(prior) == fastener_physics.structure(evaluated)
        if live_latch:
            live_cloth.validate_fastener_sync(scene, evaluated)
        else:
            if live_cloth.state(scene) == live_cloth.RUNNING:
                raise ValueError('请暂停再修改扣位或新增配对。解开和复扣可在当前帧进行。')
            physical_edit = True
    staged_ids = ()
    if physical_edit:
        from . import live_cloth, simulation_controls

        simulation_controls.before_seam_edit(scene)
        if seam_write and live_cloth.state(scene) == live_cloth.PAUSED:
            staged_ids = _enabled_existing_seams(raw, updated)
    rev = raw['revision'] + 1
    updated['revision'] = evaluated['revision'] = rev
    encoded = _dump(updated)
    from . import piece_mesh
    # Include changed derived meshes in the paper edit's native undo step.
    records = piece_mesh._records(scene)
    queued = piece_mesh._requests(scene)
    spacings = {}
    slot_changes = {pid for pid,piece in evaluated['pieces'].items()
                    if piece.get('worked_holes') != prior['pieces'].get(pid,{}).get('worked_holes')}
    for pid in dict.fromkeys([*changed,*sorted(slot_changes)]):
        if pid not in records and pid not in queued:
            if pid in slot_changes and evaluated['pieces'][pid].get('worked_holes'):
                from . import mesh_geometry
                mesh_geometry.build(evaluated['pieces'][pid],piece_mesh.DEFAULT_SPACING_MM)
            continue
        spacing = queued[pid]['spacing'] if pid in queued else records[pid]['spacing']
        before = prior['pieces'].get(pid)
        after = evaluated['pieces'][pid]
        old_pose = prior['placements'].get(pid)
        new_pose = evaluated['placements'][pid]
        if (before is None or old_pose is None or old_pose['status'] != new_pose['status']
                or piece_mesh._targets(before, old_pose, spacing) != piece_mesh._targets(after, new_pose, spacing)):
            spacings[pid] = spacing
    for entry in created:
        pair = updated['mirror_pairs'][entry['id']]
        source, target = pair['source'], pair['target']
        source_mesh = queued.get(source) or records.get(source)
        if source_mesh is not None:
            spacings[target] = source_mesh['spacing']
    measured_paper = 'body_section' in request and bool(changed)
    if live_latch:
        live_cloth.sync_fastener_pairs(scene, evaluated)
    pending = None
    record_history = None
    if staged_ids:
        from . import staged_seams
        previous_document = scene.get(DOCUMENT_KEY)
        pending = staged_seams.prepare(scene, evaluated)
    try:
        if (pending is not None and not bpy.app.background and bpy.context.preferences.edit.use_global_undo
                and bpy.ops.ed.undo_push.poll()):
            from . import saved_tryon
            if saved_tryon.supports(scene):
                # Simulation steps do not enter paper history. Capture the actual pause,
                # including when the previous document has never been saved at this frame.
                record_history = saved_tryon.record
                record_history(scene)
                bpy.ops.ed.undo_push(message='服装打板 · 启缝前的暂停现场')
        piece_mesh.store_with_meshes(scene, encoded, evaluated, spacings, keep_unavailable=not (linked_paper or measured_paper or slot_changes))
        if pending is not None:
            _cache[scene.as_pointer()] = updated, evaluated
            pending.commit(scene, record_history=record_history)
    except Exception:
        if pending is not None:
            _cache[scene.as_pointer()] = raw, prior
            if previous_document is None:
                if DOCUMENT_KEY in scene:
                    del scene[DOCUMENT_KEY]
            else:
                scene[DOCUMENT_KEY] = previous_document
            pending.discard()
        if live_latch:
            live_cloth.sync_fastener_pairs(scene, prior)
        raise
    scene.update_tag()
    _cache[scene.as_pointer()] = updated,evaluated
    if linked_paper or measured_paper:
        from . import live_cloth, simulation_controls
        if live_cloth.state(scene) == live_cloth.PAUSED:
            live_cloth.reset(scene)
            simulation_controls._playing.pop(scene.session_uid, None)
    if grain_write:
        from . import live_cloth
        live_cloth.material_edited(scene)
    if physical_edit and all(valid for valid, _ in notches.sewing_key(evaluated).values()):
        simulation_controls.after_seam_edit(scene, enabled_here=tuple(evaluated['seams'][key]['name'] for key in staged_ids))
    if (fastener_write or changed) and (prior['fasteners'] or evaluated['fasteners']):
        from . import fastener_objects
        fastener_objects.sync(scene, evaluated, pose_only=live_latch and not changed)
    if not bpy.app.background and bpy.ops.ed.undo_push.poll():
        labels = changed or (['左右镜像联动'] if overlays['changed_mirror_pairs'] else ['片内线'] if line_ids else ['剪口与分段对位'] if notch_write else ['有向配缝'] if seam_write else ['固定点'] if changed_pins else ['布纹与面料'] if grain_write else [])
        if 'body_section' in request:
            labels = ['量取围度 ' + request['body_section']['name']]
        if fastener_write:
            labels = labels + ['纽扣与扣眼']
        if zipper_write:
            labels = labels + ['拉链']
        if overlays.get('changed_piece_states'):
            labels = labels + ['裁片工艺状态']
        if overlays.get('changed_bonding_zones'):
            labels = labels + ['局部粘合衬']
        if overlays.get('changed_edge_craft'):
            labels = labels + ['边线橡筋/牵条']
        if overlays.get('changed_tacks'):
            labels = labels + ['布对布暗针']
        if overlays.get('changed_topstitches'):
            labels = labels + ['3D 明线压线']
        bpy.ops.ed.undo_push(message='服装打板 · ' + '、'.join(labels[:4]))
    if actor == 'agent':
        names = [evaluated['pieces'][pid]['name'] for pid in changed]
        if seam_write:
            names.extend((evaluated['seams'].get(sid) or prior['seams'][sid])['name'] for sid in changed_seams)
        names.extend((evaluated['pins'].get(key) or prior['pins'][key])['name'] for key in changed_pins)
        names.extend(evaluated['pieces'][pid]['name'] for pid in changed_grains if pid not in changed)
        names.extend(evaluated['fabrics'][key]['name'] for key in changed_fabrics)
        if notch_write:
            names.append('剪口与分段对位')
        names.extend(overlays.get('changed_body_measurements', []))
        if fastener_write:
            names.append('纽扣与扣眼')
        if zipper_write:
            names.append('拉链')
        names.extend((evaluated['internal_lines'].get(key) or prior['internal_lines'][key])['name'] for key in line_ids)
        _announce(scene, names)
    _redraw(scene)
    return {'revision':rev,'changed':changed,'changed_seams':changed_seams,'changed_pins':changed_pins,
            'changed_grains':changed_grains,'changed_fabrics':changed_fabrics, **overlays}


def prepare_refit_source(scene):
    """Attach a recoverable cold-fit source to an older static review before editing the paper."""
    from tempfile import TemporaryDirectory
    from . import automatic_fit, precise_tryon, refit_review
    review = scene.get(precise_tryon.STATIC_RESULT)
    if not review or review.get(precise_tryon.SOURCE) != scene:
        raise ValueError("当前制版场景没有可用的静立审样。")
    if automatic_fit.busy(scene) or precise_tryon.busy(scene):
        raise ValueError("请先完成或取消当前试穿。")
    with TemporaryDirectory(prefix="gpw-refit-source-") as folder:
        refit_review.capture_existing(scene, review, folder)
    return review


def start_refit(scene, *, review_window=None):
    """Re-equilibrate a compatible paper edit from its previous static fitting."""
    from . import automatic_fit, joint_arrangement_ui as joint, precise_tryon
    review = scene.get(precise_tryon.STATIC_RESULT)
    if automatic_fit.busy(scene) or scene.as_pointer() in joint._jobs:
        raise ValueError("请先完成或取消当前摆位和自动试穿。")
    if not review or review.get(precise_tryon.SOURCE) != scene:
        raise ValueError("当前制版场景没有可用的静立审样。")
    if scene.gpw_precise_settle < 12:
        raise ValueError("改版重稳至少需要十二个静立帧间隔。")
    return precise_tryon.begin(scene, standing_only=True, until_still=True, refit_from=review,
                               review_window=review_window)


def preview_cloth_grab(scene, *, piece_id=None, paper_mm=None, ray_origin_m=None,
                       ray_direction=None, visible_ids=None):
    """Resolve a material point or the frontmost visible ray hit on this simulation frame."""
    from . import live_cloth, surface_pen_core, worn_grab

    run = live_cloth._session(scene)
    if worn_grab.ready(scene):
        owner, frame = worn_grab.owner(scene), worn_grab.frame(scene)
    elif run is not None and not live_cloth.inputs_changed(scene):
        owner, frame = run.owner, run.frame
    elif worn_grab.active(scene):
        raise ValueError(worn_grab.notice(scene))
    else:
        raise ValueError('请先从当前摆位开始试衣，再拾取布面。')
    doc = view(scene)
    if ray_origin_m is not None or ray_direction is not None:
        if paper_mm is not None or visible_ids is None:
            raise ValueError('用射线拉布须指定可见裁片；材料毫米坐标可单独作为另一种输入。')
        origin = surface_pen_core._components(ray_origin_m, 3, '射线起点（世界米）')
        direction = surface_pen_core._components(ray_direction, 3, '射线方向')
        visible = surface_pen_core._visible(doc, visible_ids, None)
        hit = surface_pen_core.pick(scene, doc, origin, direction, visible_ids=visible,
                                    locked_piece=piece_id, allow_running=True)
        if hit.status != 'HIT':
            raise ValueError(surface_pen_core._message(hit.status, hit.blocker))
        request = dict(piece_id=piece_id, ray_origin_m=origin, ray_direction=direction, visible_ids=visible)
        piece_id, xy, world = hit.piece_id, hit.paper, hit.world
    else:
        if piece_id not in doc['pieces'] or visible_ids is not None:
            raise ValueError('用材料坐标拉布须指定一张现有裁片及其纸样毫米坐标。')
        xy = surface_pen_core._components(paper_mm, 2, '材料坐标（毫米）')
        world = surface_pen_core.paper_to_world(scene, doc, piece_id, xy, allow_running=True)
        if world is None:
            raise ValueError('落点在当前可用的裁片网面之外，请重新拾取。')
        request = dict(piece_id=piece_id, paper_mm=xy)
    token = _signature((owner, frame, doc['revision'], piece_id, xy, world, request))
    return dict(request=request, piece_id=piece_id, paper_mm=xy, world_m=world,
                frame=frame, expected_state=token)


def start_worn_cloth_grab(scene):
    """Start the existing grab operation from the current signed static fitting."""
    from . import worn_grab

    if is_edit_locked(scene):
        raise ValueError('服装正由人工编辑，请结束编辑后再由 agent 拉布。')
    return worn_grab.start(scene)


def poll_worn_cloth_grab(scene):
    """Read the latest acknowledged cloth frame or terminal publication without waiting."""
    from . import worn_grab

    return worn_grab.poll(scene)


def cancel_worn_cloth_grab(scene):
    """Discard an owned worn grab and keep the last signed review."""
    from . import worn_grab

    if is_edit_locked(scene):
        raise ValueError('服装正由人工编辑，请由当前操作者结束拉布。')
    return worn_grab.cancel(scene)


def begin_cloth_grab(scene, preview, *, radius_mm=35.0):
    """Start one transient gesture after rechecking the frame, visibility and material location."""
    from . import live_cloth, worn_grab

    if is_edit_locked(scene):
        raise ValueError('服装正由人工编辑，请结束编辑后再由 agent 拉布。')
    if not isinstance(preview, dict) or not isinstance(preview.get('request'), dict):
        raise ValueError('请提供 preview_cloth_grab 返回的当前帧落点。')
    current = preview_cloth_grab(scene, **preview['request'])
    if current['expected_state'] != preview.get('expected_state'):
        raise ValueError('试衣帧、视线遮挡或落点已改变，请重新拾取。')
    backend = worn_grab if worn_grab.active(scene) else live_cloth
    return backend.grab_begin(scene, current['piece_id'], current['paper_mm'], radius_mm,
                              expected_frame=current['frame'])


def _require_grab(scene, grab_id):
    from . import live_cloth, worn_grab

    is_worn = worn_grab.active(scene)
    current = worn_grab.info(scene) if is_worn else live_cloth.grab_info(scene)
    if is_edit_locked(scene) or not current or current['grab_id'] != grab_id:
        raise ValueError('该次拉布已结束或服装正由人工编辑，请重新读取当前手势。')
    return worn_grab if is_worn else live_cloth


def move_cloth_grab(scene, grab_id, target_m):
    """Move this gesture's target in world metres. Advance the simulation to apply its pull."""
    return _require_grab(scene, grab_id).grab_update(scene, target_m)


def end_cloth_grab(scene, grab_id, *, cancel=False):
    """Release at the current frame, or roll back to the beginning of this gesture."""
    from . import worn_grab

    backend = _require_grab(scene, grab_id)
    if not isinstance(cancel, bool):
        raise ValueError('取消手势须为真或假。')
    if cancel:
        return backend.cancel(scene) if backend is worn_grab else backend.grab_cancel(scene)
    return backend.grab_release(scene)


def preview_surface_line(scene, request, actor='agent'):
    """Preview a style line from paper millimetres, world-metre rays, or an editable record."""
    from . import surface_pen_core
    return surface_pen_core.preview_line(scene, request, actor)


def commit_surface_line(scene, request, actor='agent'):
    """Commit one previewed style line by stable ID, with a single native undo step."""
    from . import surface_pen_core
    return surface_pen_core.commit_line(scene, request, actor)


def preview_panel_layers(scene, levels, *, expected_revision=None, actor='agent'):
    """Preview absolute layer numbers for the specified cut pieces. Zero restores ordinary contact."""
    return _edit_panel_layers(scene, levels, expected_revision, actor, write=False)


def set_panel_layers(scene, levels, *, expected_revision=None, actor='agent'):
    """Apply one undoable layer edit without moving pieces or resetting the simulation."""
    return _edit_panel_layers(scene, levels, expected_revision, actor, write=True)


def _edit_panel_layers(scene, levels, expected_revision, actor, *, write):
    from . import live_cloth

    raw, document = _entry(scene)
    if expected_revision is not None:
        _check_version(raw, {'expected_revision': expected_revision})
    if actor not in {'agent', 'ui'}:
        raise ValueError('未知层次编辑入口。')
    if write and actor == 'agent' and is_edit_locked(scene):
        raise ValueError('整件服装正在人工编辑，请结束编辑后调整层次。')
    if not isinstance(levels, dict) or not levels:
        raise ValueError('请指定每张所选裁片的片号和整数层次。')
    previous = raw.get('panel_layers', {})
    proposed = dict(previous)
    changed = []
    locked = _locked_pieces(scene)
    for pid, level in levels.items():
        if pid not in document['pieces']:
            raise ValueError(f'找不到裁片 {pid}，请重选。')
        name = document['pieces'][pid]['name']
        if type(level) is not int or abs(level) > 100:
            raise ValueError(f'裁片「{name}」的层次须为 −100 至 100 的整数。')
        if level == previous.get(pid, 0):
            continue
        if pid in locked:
            raise ValueError(f'裁片「{name}」已锁定，请先解锁。')
        if level:
            proposed[pid] = level
        else:
            proposed.pop(pid)
        changed.append(pid)
    revision = raw['revision']
    result = dict(revision=revision, changed=changed, levels=dict(levels))
    if not changed:
        return result
    if live_cloth.grab_info(scene):
        raise ValueError('请先松开或取消拉布，再调整叠穿层次。')
    if not write:
        return result
    revision += 1
    updated = dict(raw, revision=revision, panel_layers=proposed)
    evaluated = dict(document, revision=revision, panel_layers=proposed)
    encoded = _dump(updated)
    active_settings = live_cloth.panel_layers(scene) if live_cloth.state(scene) != live_cloth.IDLE else None
    if active_settings:
        live_cloth.configure_panel_layers(scene, proposed, enabled=active_settings['enabled'])
    try:
        scene[DOCUMENT_KEY] = encoded
    except Exception:
        if active_settings:
            live_cloth.configure_panel_layers(scene, **active_settings)
        raise
    _cache[scene.as_pointer()] = updated, evaluated
    scene.update_tag()
    if not bpy.app.background and bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message='服装打板 · 调整叠穿层次')
    if actor == 'agent':
        _announce(scene, [evaluated['pieces'][pid]['name'] for pid in changed])
    _redraw(scene)
    result['revision'] = revision
    return result


def set_piece_states(scene, updates, *, expected_revision=None, actor='agent'):
    """Undoably update per-piece persistent craft states (freeze, deactivate, strengthen, bond, pressure, shrink)."""
    from . import craft_state, live_cloth
    raw, document = _entry(scene)
    if expected_revision is not None:
        _check_version(raw, {'expected_revision': expected_revision})
    if actor not in {'agent', 'ui'}:
        raise ValueError('未知工艺状态编辑入口。')
    if actor == 'agent' and is_edit_locked(scene):
        raise ValueError('整件服装正在人工编辑，请结束编辑后调整裁片工艺状态。')
    previous = raw.get('piece_states', {})
    proposed = craft_state.prepare_piece_states(document, previous, updates)
    changed = sorted(k for k in previous.keys() | proposed.keys() if previous.get(k) != proposed.get(k))
    if not changed:
        return dict(revision=raw['revision'], changed=[], piece_states=dict(document.get('piece_states', {})))
    revision = raw['revision'] + 1
    updated = dict(raw, revision=revision)
    if proposed:
        updated['piece_states'] = proposed
    else:
        updated.pop('piece_states', None)
    evaluated = dict(document, revision=revision, piece_states=craft_state.evaluate_piece_states(document, proposed))
    encoded = _dump(updated)
    scene[DOCUMENT_KEY] = encoded
    _cache[scene.as_pointer()] = updated, evaluated
    scene.update_tag()
    # Sync live frozen state if a simulation session is currently open
    if live_cloth.state(scene) != live_cloth.IDLE:
        for pid in changed:
            was_frozen = bool(previous.get(pid, {}).get('frozen', False))
            now_frozen = bool(proposed.get(pid, {}).get('frozen', False))
            if was_frozen != now_frozen:
                try:
                    live_cloth.freeze_piece(scene, pid, frozen=now_frozen)
                except Exception:
                    pass
    if not bpy.app.background and bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message='服装打板 · 裁片装衣与工艺状态')
    if actor == 'agent':
        _announce(scene, [evaluated['pieces'][pid]['name'] for pid in changed])
    _redraw(scene)
    return dict(revision=revision, changed=changed, piece_states=evaluated['piece_states'])


def toggle_freeze(scene, piece_ids, frozen=None, *, actor='agent'):
    """Freeze or unfreeze one or more pattern pieces persistently (survives save & reopen)."""
    from . import craft_state
    doc = view(scene)
    ids = [piece_ids] if isinstance(piece_ids, str) else list(piece_ids)
    updates = {}
    for pid in ids:
        st = craft_state.piece_state(doc, pid)
        updates[pid] = {'frozen': (not st['frozen']) if frozen is None else bool(frozen)}
    return set_piece_states(scene, updates, actor=actor)


def toggle_strengthen(scene, piece_ids, strengthened=None, *, actor='agent'):
    """Temporarily strengthen or restore one or more pattern pieces (Style3D/CLO Strengthen)."""
    from . import craft_state
    doc = view(scene)
    ids = [piece_ids] if isinstance(piece_ids, str) else list(piece_ids)
    updates = {}
    for pid in ids:
        st = craft_state.piece_state(doc, pid)
        updates[pid] = {'strengthened': (not st['strengthened']) if strengthened is None else bool(strengthened)}
    return set_piece_states(scene, updates, actor=actor)


def toggle_deactivate(scene, piece_ids, deactivated=None, *, actor='agent'):
    """Deactivate or reactivate one or more pattern pieces and their incident seams during layered dressing."""
    from . import craft_state
    doc = view(scene)
    ids = [piece_ids] if isinstance(piece_ids, str) else list(piece_ids)
    updates = {}
    for pid in ids:
        st = craft_state.piece_state(doc, pid)
        updates[pid] = {'deactivated': (not st['deactivated']) if deactivated is None else bool(deactivated)}
    return set_piece_states(scene, updates, actor=actor)


def put_bonding_zone(scene, record, *, actor='agent'):
    """Create or update a localized bonding zone without splitting the pattern piece."""
    return commit(scene, {'bonding_zone_actions': [dict(op='upsert', record=record)]}, actor=actor)


def remove_bonding_zone(scene, zone_id, *, actor='agent'):
    return commit(scene, {'bonding_zone_actions': [dict(op='remove', id=zone_id)]}, actor=actor)


def put_edge_craft(scene, record, *, actor='agent'):
    """Create or update edge/internal-line elastic shrinkage or stay-taping."""
    return commit(scene, {'edge_craft_actions': [dict(op='upsert', record=record)]}, actor=actor)


def remove_edge_craft(scene, craft_id, *, actor='agent'):
    return commit(scene, {'edge_craft_actions': [dict(op='remove', id=craft_id)]}, actor=actor)


def put_tack(scene, record, *, actor='agent'):
    """Create or update a cloth-to-cloth tack stitch between two pattern locations."""
    return commit(scene, {'tack_actions': [dict(op='upsert', record=record)]}, actor=actor)


def remove_tack(scene, tack_id, *, actor='agent'):
    return commit(scene, {'tack_actions': [dict(op='remove', id=tack_id)]}, actor=actor)


def put_topstitch(scene, record, *, actor='agent'):
    """Create or update a procedural 3D topstitch / 402 coverstitch on an edge or internal line."""
    return commit(scene, {'topstitch_actions': [dict(op='upsert', record=record)]}, actor=actor)


def remove_topstitch(scene, topstitch_id, *, actor='agent'):
    return commit(scene, {'topstitch_actions': [dict(op='remove', id=topstitch_id)]}, actor=actor)


def set_zipper_slider(scene, zipper_id, slider_ratio, *, open_from_end=True, actor='agent'):
    """Set live zipper slider opening ratio (0.0=fully open .. 1.0=fully closed)."""
    return commit(scene, {
        'zipper_actions': [dict(op='set_slider', id=zipper_id, slider_ratio=float(slider_ratio), open_from_end=bool(open_from_end))],
    }, actor=actor)


def list_fabric_presets(*, category=None, include_translucent=True):
    """List all 24 built-in physical + 1:1 PBR weave fabric presets."""
    from . import fabric_presets
    return fabric_presets.list_presets(category=category, include_translucent=include_translucent)


def apply_fabric_preset(scene, preset_id, *, scope='ACTIVE', piece_id='', piece_ids=None,
                        color_hex=None, bind_pbr=True, material_name=None,
                        normal_image_path=None, set_render_thickness=False, actor='agent'):
    """Apply a dual-calibrated physical fabric preset and bind its 1:1 true-scale PBR weave material."""
    from . import fabric_presets
    return fabric_presets.apply_preset(
        scene, preset_id, scope=scope, piece_id=piece_id, piece_ids=piece_ids,
        color_hex=color_hex, bind_pbr=bind_pbr, material_name=material_name,
        normal_image_path=normal_image_path, set_render_thickness=set_render_thickness, actor=actor,
    )


def update_fabric_color(mat, color_hex, *, contrast=0.16):
    """Re-dye an existing GPW PBR fabric material instantaneously while keeping weave normals."""
    from . import fabric_materials
    return fabric_materials.update_fabric_color(mat, color_hex, contrast=contrast)


def generate_lining_from_shell(scene, shell_piece_ids, **kwargs):
    """One-click clone draped shell panels inward by 2-3 mm into nested lining pieces with seams & satin PBR."""
    from . import garment_generators
    return garment_generators.generate_lining_from_shell(scene, shell_piece_ids, **kwargs)


def generate_pleat_array(scene, piece_id, **kwargs):
    """One-click Knife or Box pleat array generator with automatic fine local meshing."""
    from . import garment_generators
    return garment_generators.generate_pleat_array(scene, piece_id, **kwargs)


def run_a_to_i_pose_review(scene, **kwargs):
    """Run smooth 24-30 frame A-pose to relaxed studio I-pose transition from a settled static review."""
    from . import garment_generators
    return garment_generators.run_a_to_i_pose_review(scene, **kwargs)


def preview_allowance(scene, piece_id, changes, *, actor='agent', expected_revision=None):
    """Preview manufacturing widths without changing the accepted pattern or simulation."""
    from . import allowances
    return allowances.prepare(scene, piece_id, changes, actor=actor, expected_revision=expected_revision)


def commit_allowance(scene, piece_id, changes, *, actor='agent', expected_revision=None, operation_id=None):
    """Commit one reversible seam allowance edit in paper millimetres."""
    from . import allowances
    return allowances.prepare(scene, piece_id, changes, actor=actor, expected_revision=expected_revision,
                              operation_id=operation_id, write=True)


def preview_pleat(scene, piece_id, record, *, operation='upsert', actor='agent', **options):
    """Preview fold geometry, its material attachments and any affected stitching."""
    from . import pleat_transaction
    return pleat_transaction.preview(scene, piece_id, record, operation, actor, **options)


def commit_pleat(scene, piece_id, record, *, operation='upsert', actor='agent', **options):
    """Apply one reversible material-space pleat edit."""
    from . import pleat_transaction
    return pleat_transaction.commit(scene, piece_id, record, operation, actor, **options)


def preview_pleat_sewing(scene,piece_id,pleat_id,receiver_side=None,*,end='start',operation='upsert',actor='agent',**options):
    from . import pleat_sewing
    return deepcopy(pleat_sewing.stage(scene,piece_id,pleat_id,receiver_side,end,operation,actor,**options)[0])


def commit_pleat_sewing(scene,piece_id,pleat_id,receiver_side=None,*,end='start',operation='upsert',actor='agent',**options):
    from . import pleat_sewing, pleat_transaction
    if actor=='agent' and is_edit_locked(scene):
        raise ValueError('整件服装正在人工编辑，请结束编辑并交给 agent。')
    reply,raw,doc=pleat_sewing.stage(scene,piece_id,pleat_id,receiver_side,end,operation,actor,**options)
    return pleat_transaction.store(scene,reply,raw,doc,actor,(), '褶头配缝')


def _require_dart_stage(scene, piece_id):
    doc=view(scene)
    if doc['pieces'].get(piece_id, {}).get('pleats') or any(h['receiver']['piece']==piece_id for h in doc.get('pleat_receivers',{}).values()):
        raise ValueError('请先解除褶头接收带并移除此片的褶裥，修改或转移原省道后再插褶。')


def preview_dart(scene, piece_id, record, *, operation='upsert', actor='agent', **options):
    """Preview a retained-material dart or its rotation to another edge."""
    from . import dart_transaction
    _require_dart_stage(scene,piece_id)
    return dart_transaction.preview(scene, piece_id, record, operation, actor, **options)


def commit_dart(scene, piece_id, record, *, operation='upsert', actor='agent', **options):
    """Apply the preview atomically to the paper, attachments and cloth meshes."""
    from . import dart_transaction
    _require_dart_stage(scene,piece_id)
    return dart_transaction.commit(scene, piece_id, record, operation, actor, **options)


def preview_cut(scene, request, actor='agent'):
    """Preview a material-space cut. All paper coordinates use millimetres."""
    from . import cut_transaction
    return cut_transaction.preview(scene, request, actor)


def commit_cut(scene, request, actor='agent'):
    """Commit one cut atomically or retrieve the result of the same operation."""
    from . import cut_transaction
    return cut_transaction.commit(scene, request, actor)


def generate_meshes(scene, piece_ids, spacing_mm=None, *, actor='agent', push_undo=True):
    """Generate or update the selected native meshes, retaining each paper chart in mm."""
    from . import piece_mesh
    return piece_mesh.sync(scene, piece_ids, spacing_mm, actor=actor, push_undo=push_undo)


def prepare_for_simulation(scene, piece_ids=None, *, actor='agent', push_undo=True):
    """Resolve pending mesh changes and return meshes at their confirmed starting poses."""
    from . import piece_mesh
    return piece_mesh.prepare_for_simulation(scene, piece_ids, actor=actor, push_undo=push_undo)


def universal_arrange(scene, *, mode='smart', slot_overrides=None, clearance_mm=12.0, layer_step_mm=8.0):
    """Arrange all or open garment pieces onto the scene's collision avatar and commit into material authority."""
    from . import joint_arrangement_ui
    return joint_arrangement_ui.apply_universal_arrange(
        scene, mode=mode, slot_overrides=slot_overrides,
        clearance_mm=clearance_mm, layer_step_mm=layer_step_mm,
    )


def snap_piece_to_seam(scene, piece_id, *, target_pieces=None, max_stretch_ratio=1.50, clearance_mm=6.0):
    """Non-physics Part-to-Seam: Kabsch rigid fit + 1/d^2 flexible bend onto target sewn partners."""
    from . import joint_arrangement_ui
    return joint_arrangement_ui.apply_snap_piece_to_seam(
        scene, piece_id, target_pieces=target_pieces,
        max_stretch_ratio=max_stretch_ratio, clearance_mm=clearance_mm,
    )


def push_piece_outside(scene, piece_ids, *, clearance_mm=8.0, target_pieces=None):
    """Non-physics Move Outside: push selected piece(s) outward along neighboring cloth front normals."""
    from . import joint_arrangement_ui
    return joint_arrangement_ui.apply_push_piece_outside(
        scene, piece_ids, clearance_mm=clearance_mm, target_pieces=target_pieces,
    )


def diagnose_garment(scene, *, target='auto', check_cloth_crossings=True, penetration_tol_mm=0.5, stretch_warn_ratio=1.25):
    """Run unified 3-level honest garment diagnosis (confirmed red / candidate yellow / unchecked gray)."""
    from . import garment_diagnosis
    return garment_diagnosis.diagnose_garment(
        scene, target=target, check_cloth_crossings=check_cloth_crossings,
        penetration_tol_mm=penetration_tol_mm, stretch_warn_ratio=stretch_warn_ratio,
    )


def measure_body_iso(scene, reference=None, *, mode='tape'):
    """Measure ISO 8559-1 anatomical heights & girths (default 2D convex-hull tape mode)."""
    from . import garment_measure
    return garment_measure.measure_body_iso(scene, reference=reference, mode=mode)


def measure_garment_ease(scene, *, target='auto', mode='tape', target_ease_mm=None, cover_gap_deg=90.0):
    """Cut dressed garment on ISO 8559-1 body planes and return Body / Cloth / Ease / Target Delta table."""
    from . import garment_measure
    return garment_measure.measure_garment_ease(
        scene, target=target, mode=mode, target_ease_mm=target_ease_mm, cover_gap_deg=cover_gap_deg,
    )


def true_dart_mouth(scene, piece_id, dart_id, *, fold_towards='a', actor='agent'):
    """Fold a dart closed in 2D and compute the smooth mitered cap peak on the outer seam."""
    from . import pattern_tools_2d
    return pattern_tools_2d.true_dart_mouth(scene, piece_id, dart_id, fold_towards=fold_towards, actor=actor)


def slash_and_spread(scene, piece_id, p0_mm, p1_mm, *, spread_mm=40.0, mode='fan', pivot='start', fixed_side='left', actor='agent'):
    """Slash a closed pattern piece and spread one side (fan pivot flare or parallel gather)."""
    from . import pattern_tools_2d
    return pattern_tools_2d.slash_and_spread(
        scene, piece_id, p0_mm, p1_mm, spread_mm=spread_mm, mode=mode, pivot=pivot, fixed_side=fixed_side, actor=actor,
    )


def blend_seam_corner(scene, seam_id, *, endpoint='both', span_mm=30.0, actor='agent'):
    """Smooth cubic tangents across a sewn corner over span_mm on both joined pieces."""
    from . import pattern_tools_2d
    return pattern_tools_2d.blend_seam_corner(scene, seam_id, endpoint=endpoint, span_mm=span_mm, actor=actor)


def clone_internal_as_piece(scene, piece_id, line_id, *, new_piece_id=None, new_name=None, auto_sew=True, open_top=True, push_outside_mm=8.0, actor='agent'):
    """Clone an internal line loop into a standalone pattern piece with optional auto-sew tacks."""
    from . import pattern_tools_2d
    return pattern_tools_2d.clone_internal_as_piece(
        scene, piece_id, line_id, new_piece_id=new_piece_id, new_name=new_name,
        auto_sew=auto_sew, open_top=open_top, push_outside_mm=push_outside_mm, actor=actor,
    )


def extend_outline_keep_internal(scene, piece_id, edge_ids, offset_mm, *, internal_line_id=None, internal_line_name=None, actor='agent'):
    """Offset selected boundary edges outward by offset_mm while saving original edges as an internal line."""
    from . import pattern_tools_2d
    return pattern_tools_2d.extend_outline_keep_internal(
        scene, piece_id, edge_ids, offset_mm,
        internal_line_id=internal_line_id, internal_line_name=internal_line_name, actor=actor,
    )


def set_dressing_stages(scene, stage_map, *, actor='agent'):
    """Persistently assign inside-out dressing stage numbers (1..5; 0=auto) to pattern pieces."""
    if not isinstance(stage_map, dict) or not stage_map:
        raise ValueError('请提供裁片编号到装衣阶段号（0–5）的映射。')
    updates = {pid: {'dressing_stage': int(stg)} for pid, stg in stage_map.items()}
    return set_piece_states(scene, updates, actor=actor)


def check_open_front_stage(scene, stage_pieces):
    """Inspect whether an isolated inner dressing stage has an unclosed center-front that needs temporary basting."""
    from . import staged_dressing
    return staged_dressing.check_open_front_stage(scene, list(stage_pieces))


def capture_review_pose(scene, review_scene, piece_ids=None):
    """Copy draped 3D positions from a published static review cloth onto authoring piece meshes."""
    from . import staged_dressing
    return staged_dressing.capture_review_pose(scene, review_scene, piece_ids=piece_ids)


def run_staged_dressing(scene, stages=None, **kwargs):
    """Execute guided inside-out staged freeze dressing with open-front basting protection and Layer->0 fine settle."""
    from . import staged_dressing
    return staged_dressing.run_staged_dressing(scene, stages=stages, **kwargs)


def audit_garment_preflight(scene, **kwargs):
    """Run the 3-in-1 pre-simulation audit gate (2D seam lengths, 3D seam twists, lining vs shell sizing)."""
    from . import preflight_audit
    return preflight_audit.audit_garment_preflight(scene, **kwargs)


def fix_twisted_seams(scene, seam_ids=None, *, actor='agent'):
    """Reverse side-B direction on all 3D twisted seams flagged by audit_garment_preflight."""
    from . import preflight_audit
    return preflight_audit.fix_twisted_seams(scene, seam_ids=seam_ids, actor=actor)


def set_piece_spacings(scene, spacings, *, preserve_shape=True, actor='agent'):
    """Persist per-piece particle spacing overrides (4–25 mm; None restores global tier) and remesh cleanly."""
    from . import live_cloth, piece_mesh
    if not isinstance(spacings, dict) or not spacings:
        raise ValueError('请提供裁片编号到粒子间距（毫米或 None）的映射。')
    updates = {pid: {'particle_spacing_mm': (None if val is None else float(val))} for pid, val in spacings.items()}
    set_piece_states(scene, updates, actor=actor)
    if preserve_shape and live_cloth.state(scene) != 'IDLE':
        live_cloth.snapshot_to_placement(scene)
    elif not preserve_shape and live_cloth.state(scene) != 'IDLE':
        live_cloth.reset(scene)
    target_map = {}
    records = piece_mesh._records(scene)
    for pid, val in spacings.items():
        if val is not None:
            target_map[pid] = float(val)
        else:
            target_map[pid] = float(records.get(pid, {}).get('spacing', piece_mesh.DEFAULT_SPACING_MM))
    if preserve_shape:
        piece_mesh.remesh_preserving_shape(scene, target_map, actor=actor)
    else:
        for pid, sp in target_map.items():
            piece_mesh.sync(scene, [pid], sp, actor=actor, push_undo=False)
    return dict(target_map)


def switch_mesh_tier(scene, spacing_mm=10.0, *, preserve_shape=True, respect_piece_overrides=True, actor='agent'):
    """Switch garment pieces between coarse (e.g. 15 mm) and fine (8-10 mm) while preserving 3D drape & per-piece overrides."""
    from . import craft_state, live_cloth, piece_mesh
    doc = view(scene)
    ids = sorted(doc['pieces'])
    if not ids:
        raise ValueError('当前场景没有可切换网格的裁片。')
    if preserve_shape:
        live_cloth.snapshot_to_placement(scene)
    elif live_cloth.state(scene) != 'IDLE':
        live_cloth.reset(scene)
    base_sp = float(spacing_mm)
    per_piece = {}
    for pid in ids:
        ov = craft_state.piece_state(doc, pid).get('particle_spacing_mm') if respect_piece_overrides else None
        per_piece[pid] = float(ov) if ov is not None else base_sp
    if len(set(per_piece.values())) == 1:
        piece_mesh.sync(scene, ids, base_sp, actor=actor)
    elif preserve_shape:
        piece_mesh.remesh_preserving_shape(scene, per_piece, actor=actor)
    else:
        for pid, sp in per_piece.items():
            piece_mesh.sync(scene, [pid], sp, actor=actor, push_undo=False)
    if hasattr(scene, 'gpw_nedo_preset'):
        scene.gpw_nedo_preset = 'interactive' if base_sp >= 13.0 else 'fine'
    return len(ids)


@persistent
def _forget_evaluated(*_):
    from . import body_section, pins
    body_section.clear_preview()
    pins._idle_cache.clear()
    _cache.clear()
    _agent_notices.clear()


@persistent
def _new_file(*_):
    _forget_evaluated()
    _locked.clear()


_HOOKS = ((bpy.app.handlers.undo_post,_forget_evaluated), (bpy.app.handlers.redo_post,_forget_evaluated),
          (bpy.app.handlers.load_post,_new_file))


def register():
    from . import body_section
    if body_section.dependency_update not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(body_section.dependency_update)
    for hooks, func in _HOOKS:
        if func not in hooks:
            hooks.append(func)


def unregister():
    from . import body_section
    if body_section.dependency_update in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(body_section.dependency_update)
    for hooks, func in _HOOKS:
        if func in hooks:
            hooks.remove(func)
    _new_file()
