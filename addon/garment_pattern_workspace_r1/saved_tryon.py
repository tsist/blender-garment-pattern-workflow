"""Portable last-published cloth state in a scene-owned, non-executable Text."""
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import zipfile

import bpy
import numpy as np

from . import api, async_state, async_worker, avatar_reference, cloth_grab_ui, grain
from . import live_cloth as cloth, piece_mesh, simulation_controls


from . import saved_components as components

KEY = 'gpw_saved_tryon_v1'
_FORMAT = 'gpw/tryon/1'
_SOLVER = 'ordinary-sewn-material/1'
_STAGED = '-sewing-origin-v1'
_STOPPED = '-stopped-v1'
_GPU = '-nedo-1.0'
_LEGACY_GPU = '-newton-1.8'
_GPU_ENGINES = ('NeDO-1.0', 'Newton-1.8')
_LIMIT = 128 * 1024 * 1024
_CHUNK = 2048


class SavedTryonError(ValueError):
    pass


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _host():
    return bpy.app.build_hash.decode('ascii')


def _inputs(scene, neutral_frame=None):
    doc = api.view(scene)
    meshes = {}
    records = piece_mesh._records(scene)
    for pid in doc['pieces']:
        record = records.get(pid)
        obj = piece_mesh._find(scene, pid, record, verify_unique=True) if record else None
        if obj is None:
            raise SavedTryonError('缺少快照对应的受管裁片网格。')
        # A copied scene can share this source mesh. A checkpoint only reads
        # source geometry and writes a newly created private simulation mesh.
        if (obj.type!='MESH' or obj.mode!='OBJECT' or obj.modifiers or obj.parent or obj.constraints or
                obj.animation_data or obj.data.shape_keys or not np.allclose(np.asarray(obj.matrix_basis),
                np.eye(4),rtol=0,atol=1e-7)):
            raise SavedTryonError('裁片有外部变换、绑定、修改器或尚未结束编辑。')
        if piece_mesh._digest(obj.data,cache=False)!=record['fingerprint']:
            raise SavedTryonError('受管裁片的实际网格或纸面坐标已改变。')
        meshes[pid] = (record['spacing'], record['fingerprint'])
    from .animated_tryon import at_frame
    with at_frame(scene,neutral_frame):
        avatar = avatar_reference.capture(scene, signature_only=True)
    _, clearance, digest = avatar if avatar is not None else (None, 0., b'')
    return dict(paper=_hash(_json(cloth.input_token(scene)).encode()), mesh=_hash(_json(meshes).encode()),
                material=_hash(_json({pid:grain.material_key(doc,pid) for pid in doc['pieces']}).encode()),
                layers=_hash(_json(doc.get('panel_layers',{})).encode()),
                avatar=digest.hex(), clearance=float(clearance))


def _text(scene):
    text = scene.get(KEY)
    if not isinstance(text, bpy.types.Text) or text.get('gpw_owner') != scene:
        raise SavedTryonError('此场景没有自己的试衣记录。')
    return text


def _header(text):
    solver = text.get('gpw_solver', '')
    if (not isinstance(solver, str) or (text.get('gpw_format'), solver.removesuffix(_GPU).removesuffix(_STOPPED).removesuffix(_STAGED))
            not in ((_FORMAT, _SOLVER), (_FORMAT, _SOLVER + "-motion-v1"), components.VERSION)
            or text.get('gpw_build') != _host()):
        raise SavedTryonError('试衣记录的格式、求解器或 Blender 构建不匹配。')
    size = text.get('gpw_size')
    frame = text.get('gpw_frame')
    if type(size) is not int or not 0 < size <= _LIMIT or type(frame) is not int or frame < 1:
        raise SavedTryonError('试衣记录的大小或帧号无效。')
    if not isinstance(text.get('gpw_hash'), str) or len(text['gpw_hash']) != 64:
        raise SavedTryonError('试衣记录缺少完整性摘要。')
    return frame, size


def _payload(text):
    frame, size = _header(text)
    encoded_size = 4*((size+2)//3)
    if len(text.lines) != (encoded_size+_CHUNK-1)//_CHUNK:
        raise SavedTryonError('试衣记录内容被截断或行数不符。')
    parts = []
    for i, line in enumerate(text.lines):
        part = line.body
        if len(part) != min(_CHUNK, encoded_size-i*_CHUNK):
            raise SavedTryonError('试衣记录的内容长度不符。')
        parts.append(part)
    raw = base64.b64decode(''.join(parts), validate=True)
    if len(raw) != size or _hash(raw) != text['gpw_hash']:
        raise SavedTryonError('试衣记录校验失败，已保留工程和原布面。')
    return frame, raw


def _decode(raw):
    # Persistent input may be edited outside the plugin. Limit each NPY header
    # and its actual byte count before NumPy allocates anything from it.
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        items = z.infolist()
        names = {item.filename for item in items}
        if len(items) > 32768 or len(items) != len(names) or 'meta.npy' not in names:
            raise SavedTryonError('试衣数组目录无效。')
        for item in items:
            name = item.filename
            if not (name=='meta.npy' or name.endswith('.npy') and name[:-4].isascii() and name[:-4].isdigit()):
                raise SavedTryonError('试衣记录含意外数组名。')
            if item.compress_type != zipfile.ZIP_STORED or item.file_size > _LIMIT:
                raise SavedTryonError('试衣数组长度或编码无效。')
            with z.open(item) as f:
                if np.lib.format.read_magic(f) != (1, 0):
                    raise SavedTryonError('试衣数组格式不支持。')
                shape, _, dtype = np.lib.format.read_array_header_1_0(f)
                if (dtype.kind not in 'bifu' or len(shape)>3 or any(n<0 for n in shape)
                        or math.prod(shape)*dtype.itemsize != item.file_size-f.tell()):
                    raise SavedTryonError('试衣数组维度或实际字节数不符。')
                if name=='meta.npy' and (dtype != np.uint8 or len(shape)!=1 or item.file_size>8*1024*1024):
                    raise SavedTryonError('试衣数组索引过大或编码不符。')
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            meta = json.loads(arrays['meta'].tobytes())
        found = set()
        queue = [meta]
        while queue:
            value = queue.pop()
            if isinstance(value, dict):
                if 'array' in value:
                    key = value['array']
                    if not isinstance(key, str) or key+'.npy' not in names or key in found or key=='meta':
                        raise SavedTryonError('试衣记录含无效或重复数组引用。')
                    found.add(key)
                else:
                    queue.extend(value.values())
            elif isinstance(value, list):
                queue.extend(value)
        if len(found)+1 != len(items):
            raise SavedTryonError('试衣记录含无归属数组。')
    return async_state.read(io.BytesIO(raw))


def _check_inputs(scene, text, neutral_frame=None):
    expected = json.loads(text['gpw_inputs'])
    current = _inputs(scene,neutral_frame)
    labels = dict(paper='纸样、摆位、网格间距或配缝', mesh='裁片网格', material='面料或经纬方向', layers='裁片层序',
                  avatar='人台形状、变换或拓扑', clearance='碰撞留距')
    for key, label in labels.items():
        if expected.get(key) != current[key]:
            raise SavedTryonError(f'{label}与记录时不同，请从当前原摆位重新试衣。')


def info(scene, *, verify=False):
    result = dict(available=False, restorable=False, frame=None, reason='', verified=False)
    try:
        text = _text(scene)
        result['available'] = True
        result['frame'], _ = _header(text)
        if verify:
            candidate = _prepare(scene,text)
            cloth._dispose(candidate.owner)
            result['verified'] = True
        result['restorable'] = True
    except Exception as exc:
        result['reason'] = str(exc)
    return result


def _remove_unused_records(scene):
    # Previous versions inherited Blender's fake user on every new Text.
    active = scene.get(KEY)
    for text in tuple(bpy.data.texts):
        if (text == active or text.library or text.override_library
                or text.users > int(text.use_fake_user)
                or text.get('gpw_owner') != scene
                or not text.name.startswith('.试衣进度 · ')):
            continue
        try:
            _payload(text)
        except (SavedTryonError, ValueError):
            # Preserve edited, unsupported or damaged records for inspection.
            continue
        bpy.data.texts.remove(text)


def clear(scene):
    if KEY not in scene:
        return False
    del scene[KEY]
    _remove_unused_records(scene)
    return True


def _idle_hands(scene, run):
    if (run is not None and (run.grab_solver is not None or run.grab_checkpoint is not None)
            or cloth_grab_ui.release_waiting(scene)):
        raise SavedTryonError('请先完成或取消当前拉布，再记录或恢复试衣帧。')


def supports(scene):
    """Cheap capability check for the current live cloth configuration."""
    run = cloth._session(scene)
    return not components.unsupported(run) and (getattr(run, 'material_handoff', None) is None
                                               or (async_worker.single_group(scene) and not run.layer_contacts.pairs))


def _read_stop(row, run, frame):
    if (not isinstance(row, dict) or type(row.get('attempted')) is not int or row['attempted'] != frame + 1
            or row.get('code') not in ('AVATAR_CROSSING', 'SEAM_UNSTABLE', 'SOLVER')
            or not isinstance(row.get('message'), str) or not row['message'].strip()):
        raise SavedTryonError('停步记录的原因或待重试帧无效。')
    seams = row.get('seams')
    if (not isinstance(seams, (tuple, list)) or not all(isinstance(s, str) and s in run.document['seams'] for s in seams)
            or len(set(seams)) != len(seams)):
        raise SavedTryonError('停步记录中的配缝与当前纸样不符。')
    error = cloth.LiveClothError(row['message'], code=row['code'], seam_ids=tuple(seams), retry_frame=row['attempted'])
    issue = None
    if 'distortion' in row:
        areas, pid = row['distortion'], row.get('piece')
        if (error.code != 'SEAM_UNSTABLE' or not isinstance(pid, str) or pid not in run.surfaces
                or not isinstance(areas, dict)):
            raise SavedTryonError('布面畸变记录与裁片不符。')
        count = len(run.surfaces[pid][1])
        if (type(areas.get('face')) is not int or not 0 <= areas['face'] < count
                or type(areas.get('bad_faces')) is not int or not 1 <= areas['bad_faces'] <= count
                or not all(type(areas.get(key)) in (float, int) and math.isfinite(areas[key]) and areas[key] >= 0
                           for key in ('reference_mm2', 'attempted_mm2', 'counted_mm2', 'limit_mm2'))
                or areas['counted_mm2'] <= areas['limit_mm2']):
            raise SavedTryonError('布面畸变记录的三角面或面积无效。')
        if 'trigger' in areas:
            trigger = areas['trigger']
            if (not isinstance(trigger, dict) or trigger.get('quantity') not in ('area', 'AB', 'AC', 'BC')
                    or trigger.get('side') not in ('min', 'max')
                    or not all(type(trigger.get(k)) in (float, int) and math.isfinite(trigger[k]) and trigger[k] >= 0
                               for k in ('reference', 'attempted', 'limit_ratio'))
                    or trigger['limit_ratio'] == 0):
                raise SavedTryonError('布面畸变记录的触线项无效。')
        issue = cloth.distortion_issue(run, pid, areas, row['attempted'])
        error = cloth.LiveClothError(issue['message'], code=error.code, seam_ids=tuple(seams), retry_frame=row['attempted'])
    elif 'motion' in row:
        detail, pid = row['motion'], row.get('piece')
        if (error.code != 'SEAM_UNSTABLE' or not isinstance(pid, str) or pid not in run.surfaces
                or not isinstance(detail, dict) or type(detail.get('node')) is not int
                or not 0 <= detail['node'] < len(run.surfaces[pid][0])
                or not all(type(detail.get(k)) in (float, int) and math.isfinite(detail[k]) and detail[k] >= 0
                           for k in ('horizontal_mm','vertical_mm','excess_mm'))
                or detail['excess_mm'] <= 0 or ('transfer_explains' in detail and type(detail['transfer_explains']) is not bool)):
            raise SavedTryonError('单帧急跳的布点或位移记录无效。')
        issue = cloth.motion_issue(run, pid, detail, row['attempted'])
        error = cloth.LiveClothError(issue['message'], code=error.code, seam_ids=tuple(seams), retry_frame=row['attempted'])
    elif error.code == 'AVATAR_CROSSING' or (error.code == 'SEAM_UNSTABLE' and row.get('world') is not None):
        piece, world = row['piece'], row['world']
        if ((piece is not None and piece not in run.document['pieces'])
                or not isinstance(world, (list, tuple)) or len(world) != 3
                or not all(type(n) in (float, int) and math.isfinite(n) for n in world)):
            raise SavedTryonError('受阻的裁片或三维碰撞位置无效。')
        issue = dict(code=error.code, message=str(error), piece_id=piece, world=tuple(world))
    return error, issue


def _restore_stop(run, state, frame):
    if 'stopped' in state:
        run.blocked, run.saved_avatar_issue = _read_stop(state['stopped'], run, frame)
    return run


def verified_inputs(scene, run):
    """Identify the actual inputs that produced the last published cloth frame."""
    if cloth.inputs_changed(scene) or run.material_changes:
        raise SavedTryonError('纸样、摆位、面料或缝合输入已改变，请从当前原摆位重新试衣。')
    motion = getattr(run, 'animated_tryon', None)
    if motion is not None:
        cloth.require_avatar_unchanged(scene)
    same_source = motion is not None and scene.gpw_place.reference == motion.source
    inputs = _inputs(scene, motion.neutral_frame if same_source else None)
    _, clearance, digest = run.avatar.signature if run.avatar else (None, 0., b'')
    if (inputs['avatar'], inputs['clearance']) != (digest.hex(), clearance):
        raise SavedTryonError('当前人台或碰撞留距与已发布帧不符。')
    document = api.view(scene)
    if run.document is not document:
        for pid in run.document['pieces']:
            if grain.material_key(run.document, pid) != grain.material_key(document, pid):
                raise SavedTryonError('当前材料与已发布布面不一致。')
    return inputs


def record(scene):
    try:
        run = cloth._session(scene)
        reason = components.unsupported(run)
        if reason:
            raise SavedTryonError(reason)
        _idle_hands(scene, run)
        if run.blocked is not None and cloth.retry_frame(scene) is None:
            raise SavedTryonError(f'当前试衣已停步，请先处理：{run.blocked}')
        signature = _json(verified_inputs(scene, run))
        ordinary = async_worker.single_group(scene) and not run.layer_contacts.pairs
        if getattr(run, 'material_handoff', None) is not None and not ordinary:
            raise SavedTryonError('材料接手后的层序、冻结或历史跨片接触与当前记录格式不兼容。')
        if ordinary:
            version = _FORMAT, _SOLVER
            state = async_state.capture(run, include_latest=False)
            state['layer_enabled'], state['layer_levels'] = run.layer_enabled, dict(run.layer_levels)
            state['frozen'] = tuple(sorted(run.frozen))
            if getattr(run,'animated_tryon',None) is not None:
                version = _FORMAT, _SOLVER + "-motion-v1"
                state['animated_pose'] = run.animated_tryon.record()
            _validate(state, run, run.frame)
        else:
            if getattr(run, 'gpu_playback', False) and run.frozen:
                cloth._apply_frozen(run)
            version = components.VERSION
            state = components.capture(run, api.view(scene))
        if any(getattr(sol, 'staged_sewing', False) for sol in run.solvers.values()):
            version = version[0], version[1] + _STAGED
        if run.blocked is not None:
            issue = cloth.avatar_issue(scene) or {}
            stop = dict(attempted=run.blocked.retry_frame, code=run.blocked.code, message=str(run.blocked),
                        seams=tuple(run.blocked.seam_ids), piece=issue.get('piece_id'), world=issue.get('world'))
            if run.blocked.code == 'SEAM_UNSTABLE' and 'distortion' in issue:
                stop['distortion'] = issue['distortion']
            elif run.blocked.code == 'SEAM_UNSTABLE' and 'motion' in issue:
                stop['motion'] = issue['motion']
            _read_stop(stop, run, run.frame)
            state['stopped'] = stop
            version = (version[0], version[1] + _STOPPED)
        with tempfile.TemporaryDirectory(prefix='gpw-frame-') as temp:
            path = Path(temp)/'frame.npz'
            async_state.write(path,state)
            if path.stat().st_size > _LIMIT:
                raise SavedTryonError('试衣记录超出当前数据包大小上限。')
            raw = path.read_bytes()
        encoded = base64.b64encode(raw).decode('ascii')
        text = bpy.data.texts.new(f'.试衣进度 · {scene.name}')
        try:
            text.use_fake_user = False
            text['gpw_owner'] = scene
            text['gpw_format'], text['gpw_solver'] = version
            if getattr(run, 'gpu_playback', False):
                text['gpw_preview_engine'] = 'NeDO-1.0'
                text['gpw_solver'] += _GPU
            text['gpw_build'] = _host()
            text['gpw_frame'], text['gpw_size'], text['gpw_hash'] = run.frame, len(raw), _hash(raw)
            text['gpw_inputs'] = signature
            text.write('\n'.join(encoded[pos:pos+_CHUNK] for pos in range(0,len(encoded),_CHUNK)))
            _payload(text)
            scene[KEY] = text
        except BaseException:
            bpy.data.texts.remove(text)
            raise
        _remove_unused_records(scene)
        return info(scene)
    except SavedTryonError:
        raise
    except Exception as exc:
        raise SavedTryonError(f'无法记录当前试衣帧：{exc}') from exc


def _validate(state, run, frame):
    if len(run.groups) != 1 or state['grab'] is not None or state['frame'] != frame or frame>run.scene.frame_end:
        raise SavedTryonError('帧号、抓手或缝组与记录适用范围不符。')
    obj, group = run.groups[0]
    solver = run.solvers[obj]
    q, v, contraction, draw, lengths = state['checkpoint']
    if (state['pieces'] != tuple(group.pieces) or q.dtype != np.float64 or v.dtype != np.float64
            or q.shape != solver.x.shape or v.shape != q.shape or not np.isfinite(q).all()
            or not np.isfinite(v).all() or not all(math.isfinite(x) and x>=0 for x in (draw,contraction))):
        raise SavedTryonError('节点、速度或收线进度无效。')
    if len(lengths)!=len(solver.thread_lengths) or any(a.dtype!=np.float64 or a.shape!=b.shape or
            not np.isfinite(a).all() or (a<0).any() for a,b in zip(lengths,solver.thread_lengths)):
        raise SavedTryonError('逐站目标线长无效。')
    sizes = {pid:n for pid,_,n in group.pieces}
    for pid, motion in state['motion'].items():
        if pid not in sizes or motion.shape!=(sizes[pid],3) or not np.isfinite(motion).all():
            raise SavedTryonError('放针速度状态无效。')
    released = set(state['released'])
    if not released.issubset(run.pin_bindings) or len(released)!=len(state['released']):
        raise SavedTryonError('记录包含无效的固定点。')
    if not all(isinstance(state[k],(bool,np.bool_)) for k in ('ground','split_ground')):
        raise SavedTryonError('地面接触状态无效。')
    if type(state['layer_enabled']) is not bool:
        raise SavedTryonError('裁片层序状态无效。')
    cloth._validated_levels(state['layer_levels'], run.surfaces)
    material = state['material']
    if material is not None:
        seed, reactions = material['seed'], material['reactions']
        if (state['ground'] or set(run.pin_bindings)!=released or any((a>.0000501).any() for a in lengths)
                or seed.shape!=q.shape or not np.isfinite(seed).all()
                or reactions.shape!=(sum(map(len,lengths)),3) or not np.isfinite(reactions).all()):
            raise SavedTryonError('材料初态、反力或约束域无效。')
        for indices, values, bound, time in material['contacts'].values():
            if (indices.ndim!=1 or not indices.size or indices.dtype.kind not in 'iu'
                    or np.any(indices<0) or np.any(indices>=q.size) or values.shape!=indices.shape
                    or not np.isfinite(values).all() or not math.isfinite(bound) or not 0<=time<=1):
                raise SavedTryonError('材料接触的节点、方向或界限无效。')
    return solver, released


def _prepare(scene, text):
    run = None
    try:
        frame, raw = _payload(text)
        state = _decode(raw)
        solver_version = text['gpw_solver'].removesuffix(_GPU).removesuffix(_LEGACY_GPU)
        staged = solver_version.removesuffix(_STOPPED).endswith(_STAGED)
        records = state['groups'] if text['gpw_format'] == components.VERSION[0] else [state]
        if staged != any('sewing_origins' in entry for entry in records):
            raise SavedTryonError('分段启缝标志与测站历史不一致。')
        pose=state.get('animated_pose',{})
        neutral=pose.get('neutral') if scene.gpw_place.reference and pose.get('source')==scene.gpw_place.reference.name else None
        _check_inputs(scene,text,neutral)
        doc = api.view(scene)
        cloth._preflight(doc)
        objects = [piece_mesh.object_for(scene,pid) for pid in doc['pieces']]
        enabled = tuple(s for s in doc.get('seams',{}).values() if s.get('enabled'))
        spacings = {key:value['spacing'] for key,value in piece_mesh._records(scene).items()}
        from .animated_tryon import at_frame
        with at_frame(scene,neutral):
            initial_skin=avatar_reference.capture(scene)
        engine = text.get('gpw_preview_engine')
        if engine not in (None, *_GPU_ENGINES):
            raise SavedTryonError('未知的布面快照引擎。')
        if (text['gpw_solver'].endswith(_GPU) or text['gpw_solver'].endswith(_LEGACY_GPU)) and engine not in _GPU_ENGINES:
            raise SavedTryonError('GPU 试衣记录缺少匹配的引擎标识。')
        run = cloth._make_session(doc, objects, cloth._source_geometry(doc,objects), cloth.input_token(scene),
                                  enabled, spacings, initial_skin, defer_cpu=bool(engine))
        from . import gpu_playback
        gpu_playback.configure(scene, run, restore_gpu=bool(engine), legacy=engine is None)
        if solver_version.endswith(_STOPPED) != ('stopped' in state):
            raise SavedTryonError('停步记录与帧内容不一致。')
        if text['gpw_format'] == components.VERSION[0]:
            components.install(run, state, frame)
            run.state = cloth.PAUSED
            return _restore_stop(run, state, frame)
        solver, released = _validate(state,run,frame)
        run.layer_levels=cloth._validated_levels(state['layer_levels'],run.surfaces)
        run.layer_enabled=state['layer_enabled']
        if 'frozen' in state:
            run.frozen = set(pid for pid in state['frozen'] if pid in run.surfaces)
        if released:
            if solver.pins is None or set(solver.pins.release(released))!=released:
                raise SavedTryonError('无法恢复记录中的已释放固定点。')
            run.released_pins.update(released)
        async_state.install(run,state,child=False)
        run.state = cloth.PAUSED
        if 'animated_pose' in state:
            from . import animated_tryon
            pose=state['animated_pose']
            source=scene.objects.get(pose['source'])
            if source is None:raise SavedTryonError('运动人台已移除。')
            animated_tryon.attach(scene,source,pose['frame'],pose['end'],run=run,expected_geometry=pose['geometry'],neutral_frame=pose.get('neutral'))
        return _restore_stop(run, state, frame)
    except Exception:
        if run is not None:
            cloth._dispose(run.owner)
        raise


def restore(scene):
    run = None
    try:
        prior = cloth._session(scene)
        _idle_hands(scene, prior)
        run = _prepare(scene, _text(scene))
        simulation_controls.discard_pending(scene)
        async_worker.close(scene)
        from . import gpu_playback
        gpu_playback.close(scene)
        key = scene.as_pointer()
        cloth._sessions[key] = run
        if run.document.get('fasteners'):
            from . import fastener_objects
            try:
                fastener_objects.sync(scene, pose_only=True)
            except Exception:
                if prior is None:
                    cloth._sessions.pop(key, None)
                else:
                    cloth._sessions[key] = prior
                fastener_objects.sync(scene, pose_only=True)
                raise
        issue = getattr(run, 'saved_avatar_issue', None)
        if issue is None:
            cloth._avatar_issues.pop(scene.session_uid, None)
        else:
            cloth._avatar_issues[scene.session_uid] = issue
        run = None
        if prior is not None:
            cloth._dispose(prior.owner)
        return cloth.PAUSED
    except Exception as exc:
        if run is not None:
            cloth._dispose(run.owner)
        if isinstance(exc,SavedTryonError):
            raise
        raise SavedTryonError(f'无法恢复试衣帧，已保留原现场：{exc}') from exc
