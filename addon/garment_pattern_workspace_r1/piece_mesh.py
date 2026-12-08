"""Manage native Blender meshes derived from the confirmed paper and placement."""

from array import array
from dataclasses import dataclass
import hashlib
import json
import math
from time import monotonic
from uuid import uuid4

import bpy
from bpy.app.handlers import persistent
from mathutils import Vector

from . import api, mesh_geometry, placement


DEFAULT_SPACING_MM = 15.0
FINE_SPACING_MM = 5.0
SCENE_KEY = 'gpw_piece_meshes_v1'
REQUESTS_KEY = 'gpw_piece_mesh_requests_v1'
PIECE_ID = 'gpw_piece_id'
OBJECT_TOKEN = 'gpw_object_token'
MESH_TOKEN = 'gpw_mesh_token'
REST_ATTRIBUTE = 'gpw_rest_mm'
BOUNDARY_MAP = 'gpw_boundary'
POINT_MAP = 'gpw_source_points'
DART_MAP = 'gpw_dart_stations'
PLEAT_MAP = 'gpw_pleat_stations'

_DEBOUNCE_SECONDS = .18
_record_cache = {}
_fingerprints = {}
_diagnostics = {}
_pending = {}
_spacing_history = {}
_BUILTIN_ATTRIBUTES = {'position', 'sharp_face', 'sharp_edge', REST_ATTRIBUTE}


class MeshSyncError(ValueError):
    def __init__(self, message, *, state='error'):
        super().__init__(message)
        self.state = state


@dataclass
class _Update:
    piece_id: str
    obj: object
    record: dict
    new_mesh: object = None
    old_mesh: object = None
    coords: object = None
    previous_coords: object = None
    name: str = ''
    placement_stale: bool = False
    object_appearance: tuple | None = None


def _json(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(',', ':'), sort_keys=True, allow_nan=False)


def _signature(payload):
    return hashlib.sha256(_json(payload).encode('utf-8')).hexdigest()


def _records(scene):
    pointer = scene.as_pointer()
    encoded = scene.get(SCENE_KEY)
    cached = _record_cache.get(pointer)
    if cached is not None and cached[0] == encoded:
        return cached[1]
    records = json.loads(encoded) if encoded is not None else {}
    _record_cache[pointer] = encoded, records
    return records


def managed_ids(scene):
    """Return stable IDs with a persistent mesh setting in this Scene."""
    return tuple(_records(scene))


def _requests(scene):
    return json.loads(scene.get(REQUESTS_KEY, '{}'))


def _store_requests(scene, requests):
    if requests:
        encoded = _json(requests)
        if scene.get(REQUESTS_KEY) != encoded:
            scene[REQUESTS_KEY] = encoded
            scene.update_tag()
    elif REQUESTS_KEY in scene:
        del scene[REQUESTS_KEY]
        scene.update_tag()


def _matches(obj, piece_id, record):
    return obj and obj.get(PIECE_ID) == piece_id and obj.get(OBJECT_TOKEN) == record['object']


def _find(scene, piece_id, record, *, verify_unique=False):
    obj = scene.objects.get(record['name'])
    if _matches(obj, piece_id, record) and not verify_unique:
        return obj
    matches = [obj for obj in scene.objects if _matches(obj, piece_id, record)]
    if len(matches) > 1:
        raise MeshSyncError('发现多个同身份的受管对象，请保留正确对象后重试。')
    return matches[0] if matches else None


def object_for(scene, piece_id):
    """Resolve the actual scene object, surviving object renames and cold-open."""
    record = _records(scene).get(piece_id)
    if record is None:
        return None
    try:
        obj = _find(scene, piece_id, record)
        return obj if obj is not None and obj.type == 'MESH' else None
    except MeshSyncError:
        return None


def _targets(piece, spatial, spacing, *, material_placement=False):
    vertices = [(p['id'], p['x'], p['y']) for p in piece['points']]
    edges = [tuple(e.get(k) for k in ('id', 'kind', 'c1', 'c2', 'center', 'sweep')) for e in piece['edges']]
    shape = (spacing, vertices, edges)
    if piece.get('worked_holes'):
        shape += (piece['worked_holes'],)
    if piece.get('darts'):
        fields = ('edge_id', 'along_mm', 'width_mm', 'depth_mm', 'tip_offset_mm',
                  'anchor_a', 'anchor_b', 'anchor_center', 'tip_mm', 'boundary_source')
        shape += ([(key, tuple(record.get(k) for k in fields))
                   for key, record in sorted(piece['darts'].items())],)
    guides = piece.get('pleat_guides', {})
    pleats = piece.get('pleats', {})
    if material_placement:
        # A solver-only crease adds mesh edges and a bending reference. It does
        # not change the paper domain or the mapping of that domain into 3D.
        passive = {pid for pid, record in pleats.items()
                   if record.get('kind') == 'CREASE' and record.get('arrange') is False
                   and not any(record.get(field) for field in ('depth_mm', 'stitch_start_mm', 'stitch_end_mm'))}
        guides = {pid: guide for pid, guide in guides.items() if pid not in passive}
    if guides:
        shape += ([(pid, guide, tuple(pleats.get(pid, {}).get(k, 0.) for k in ('stitch_start_mm', 'stitch_end_mm')))
                   for pid, guide in guides.items()],)
    topology = _signature(shape)
    mapped = (spatial['anchor_xy'], spatial['position'], spatial['rotation_columns'], spatial['bend_frame'],
              spatial['axis_xy'], spatial['axis_uv'],
              (spatial['bend']['radius'], spatial['bend']['direction']) if spatial['bend'] else None)
    if spatial.get('wrap'):
        mapped += (spatial['wrap_key'],)
    if guides:
        mapped += ([(pid, tuple(pleats.get(pid, {}).get(k) for k in
                    ('angle_deg', 'end_angle_deg', 'reverse', 'arrange', 'add_side'))) for pid in guides],)
    return topology, _signature(mapped)


def _coordinates(mesh):
    coords = array('f', [0.0]) * (3 * len(mesh.vertices))
    if coords:
        mesh.vertices.foreach_get('co', coords)
    return coords


def _rest(mesh):
    attribute = mesh.attributes.get(REST_ATTRIBUTE)
    if attribute is None or attribute.domain != 'POINT' or attribute.data_type != 'FLOAT_VECTOR':
        raise MeshSyncError('网格的纸面坐标属性已改变。')
    points = array('f', [0.0]) * (3 * len(attribute.data))
    attribute.data.foreach_get('vector', points)
    return points


def _triangles(mesh):
    loops = array('i', [0]) * len(mesh.loops)
    lengths = array('i', [0]) * len(mesh.polygons)
    mesh.polygons.foreach_get('loop_total', lengths)
    if len(loops) != 3 * len(lengths) or any(length != 3 for length in lengths):
        raise MeshSyncError('受管网格必须保有三角面。')
    mesh.loops.foreach_get('vertex_index', loops)
    return loops


def _digest(mesh, *, cache=False):
    pointer = mesh.as_pointer()
    token = mesh.get(MESH_TOKEN)
    if cache and pointer in _fingerprints and _fingerprints[pointer][0] == token:
        return _fingerprints[pointer][1]
    fingerprint = hashlib.sha256()
    wires = array('i', [0]) * (2 * len(mesh.edges))
    mesh.edges.foreach_get('vertices', wires)
    for data in (_coordinates(mesh), _rest(mesh), _triangles(mesh), wires):
        fingerprint.update(data)
    fingerprint.update(_json((mesh.get(BOUNDARY_MAP), mesh.get(POINT_MAP))).encode('utf-8'))
    if DART_MAP in mesh:
        fingerprint.update(_json(mesh[DART_MAP]).encode('utf-8'))
    if PLEAT_MAP in mesh:
        fingerprint.update(_json(mesh[PLEAT_MAP]).encode('utf-8'))
    value = fingerprint.hexdigest()
    _fingerprints[pointer] = token, value
    return value


def _check_protected(obj, record, *, cached=False):
    if obj.type != 'MESH':
        raise MeshSyncError('受管对象的网格数据已更换，已保留手动修改。')
    mesh = obj.data
    if mesh is None or mesh.get(MESH_TOKEN) != record['mesh']:
        raise MeshSyncError('受管对象的网格数据已更换，已保留手动修改。')
    if obj.mode != 'OBJECT':
        raise MeshSyncError('受管对象正在编辑，请退出编辑模式后重试。')
    if (obj.library or mesh.library or mesh.users > 1 or len(obj.users_scene) > 1):
        raise MeshSyncError('受管对象或网格被其他场景或物体共用，已保护共用数据。')
    if (obj.parent or obj.constraints or obj.animation_data or obj.modifiers or obj.vertex_groups
            or mesh.shape_keys or mesh.has_custom_normals):
        raise MeshSyncError('受管对象有外部绑定、修改器或网格编辑数据，已保留这些修改。')
    appearance = {"material_index", *mesh.uv_layers.keys()}
    if any(attribute.name not in _BUILTIN_ATTRIBUTES and attribute.name not in appearance
           and not attribute.is_internal for attribute in mesh.attributes):
        raise MeshSyncError('受管网格增加了原生属性，已保留这些修改。')
    if any(abs(value - float(i == j)) > 1e-7 for i, row in enumerate(obj.matrix_basis)
           for j, value in enumerate(row)):
        raise MeshSyncError('受管对象的原生变换已改变，请从纸样的三维摆位更新位置。')
    if _digest(mesh, cache=cached) != record['fingerprint']:
        raise MeshSyncError('受管网格的几何或纸样映射已改变，已保留手动修改。')


def _is_auto_paper_uv(source):
    """Return True when the mesh only holds the auto-generated 1:1 true-scale paper UVMap."""
    if len(source.uv_layers) != 1 or source.uv_layers[0].name != 'UVMap':
        return False
    if REST_ATTRIBUTE not in source.attributes or not len(source.loops):
        return False
    import numpy as np
    rest = np.empty((len(source.vertices), 3), dtype=np.float32)
    source.attributes[REST_ATTRIBUTE].data.foreach_get('vector', rest.ravel())
    loop_verts = np.empty(len(source.loops), dtype=np.int32)
    source.loops.foreach_get('vertex_index', loop_verts)
    uv = np.empty((len(source.loops), 2), dtype=np.float32)
    source.uv_layers[0].uv.foreach_get('vector', uv.ravel())
    expected = rest[loop_verts, :2] * 0.001
    return bool(np.allclose(uv, expected, atol=1e-3, rtol=0.0))


def _ensure_paper_uv(mesh):
    """Generate a true-scale 1:1 metre UVMap from gpw_rest_mm when no UV layer exists."""
    if mesh.uv_layers or REST_ATTRIBUTE not in mesh.attributes or not len(mesh.loops):
        return
    import numpy as np
    rest = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.attributes[REST_ATTRIBUTE].data.foreach_get('vector', rest.ravel())
    loop_verts = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get('vertex_index', loop_verts)
    uv_layer = mesh.uv_layers.new(name='UVMap', do_init=False)
    uv_layer.uv.foreach_set('vector', (rest[loop_verts, :2] * 0.001).astype(np.float32).ravel())
    uv_layer.active_render = True


def _copy_panel_appearance(obj, mesh):
    source = obj.data
    if source.uv_layers and not _is_auto_paper_uv(source):
        raise MeshSyncError('这张片有手工 UV。改粒距或改轮廓会更换三角面，已保留原网格和 UV。')
    if any(slot.link == 'OBJECT' for slot in obj.material_slots):
        raise MeshSyncError('重建前请将衣片的材质槽切换为数据关联，或先备份自定义分配。')
    indices = array('i', [0]) * len(source.polygons)
    source.polygons.foreach_get('material_index', indices)
    smooth = {face.use_smooth for face in source.polygons}
    if len(set(indices)) > 1 or len(smooth) > 1:
        raise MeshSyncError('原网格有逐面材质或局部平滑设置，重建后面已改变。已保留原网格供重新分配。')
    for material in source.materials:
        mesh.materials.append(material)
    if indices and indices[0]:
        mesh.polygons.foreach_set('material_index', array('i', [indices[0]]) * len(mesh.polygons))
    if smooth == {True}:
        mesh.polygons.foreach_set('use_smooth', [True] * len(mesh.polygons))


def _world_coordinates(spatial, rest, triangles, piece=None, stations=None):
    paper = tuple(zip(rest[0::3], rest[1::3]))
    wrapped = spatial.get('wrap') is not None
    wrap_normals = None
    if wrapped:
        from . import wrap_chart
        import numpy as np
        flat = array('f', (wrap_chart.world(spatial,paper)*.001).ravel())
        centroids = np.asarray(paper)[np.asarray(triangles).reshape(-1,3)].mean(axis=1)
        wrap_normals = wrap_chart.normals(spatial,centroids)
    else:
        flat = array('f', (coordinate * .001 for xy in paper for coordinate in placement.map_point(spatial, xy)))
    if any(not math.isfinite(value) for value in flat):
        raise MeshSyncError('三维摆位得到超出网格范围的坐标。')
    points = [Vector(co) for co in zip(flat[0::3], flat[1::3], flat[2::3])]
    front = Vector(placement.front_normal(spatial, (0, 0))) if spatial['bend'] is None and not wrapped else None
    for face,(a, b, c) in enumerate(zip(triangles[0::3], triangles[1::3], triangles[2::3])):
        normal = (points[b] - points[a]).cross(points[c] - points[a])
        expected = Vector(wrap_normals[face]) if wrapped else front
        if expected is None:
            midpoint = tuple(sum(values) / 3 for values in zip(paper[a], paper[b], paper[c]))
            expected = Vector(placement.front_normal(spatial, midpoint))
        if normal.dot(expected) <= 0:
            raise MeshSyncError('三维网格出现反面或退化三角，请检查预弯幅度、摆位量级和网格间距。')
    if stations and any(rec.get('arrange', True) for rec in (piece or {}).get('pleats', {}).values()):
        from . import pleat_physics
        arranged = pleat_physics.arranged_world(piece, paper, [tuple(p) for p in points], stations)
        if len(arranged) != len(points):
            raise MeshSyncError('褶裥安排返回的材料顶点数有误。')
        flat = array('f', (v for p in arranged for v in p))
        if len(flat) != 3*len(points) or not all(map(math.isfinite, flat)):
            raise MeshSyncError('褶裥安排得到无效三维坐标。')
    return flat


def _build_mesh(piece, spatial, spacing):
    try:
        surface = mesh_geometry.build(piece, spacing)
    except ValueError as error:
        raise MeshSyncError(str(error)) from error
    rest = array('f', (value for x, y in surface['xy'] for value in (x, y, 0.0)))
    triangles = array('i', (index for face in surface['faces'] for index in face))
    coords = _world_coordinates(spatial, rest, triangles, piece, surface.get('pleat_stations'))
    mesh = bpy.data.meshes.new(f"纸样网格 · {piece['name']}")
    try:
        mesh.from_pydata(list(zip(coords[0::3], coords[1::3], coords[2::3])), [], surface['faces'])
        if mesh.validate(verbose=False):
            raise MeshSyncError('生成的三角网格未通过 Blender 几何检查。')
        mesh.update()
        mesh.attributes.new(REST_ATTRIBUTE, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', rest)
        _ensure_paper_uv(mesh)
        mesh[BOUNDARY_MAP] = _json(surface['boundary'])
        mesh[POINT_MAP] = _json(surface['points'])
        if 'dart_stations' in surface:
            mesh[DART_MAP] = _json(surface['dart_stations'])
        if 'pleat_stations' in surface:
            mesh[PLEAT_MAP] = _json(surface['pleat_stations'])
        mesh[MESH_TOKEN] = uuid4().hex
        mesh.update_tag()
        return mesh
    except Exception:
        bpy.data.meshes.remove(mesh)
        raise


def _check_fitted_sleeve(scene, spatial, coords, triangles):
    profile = spatial.get('wrap') or {}
    if not profile:
        return
    signature = profile.get('fitted_surface_signature')
    from . import body_section, limb_fit
    ref = scene.gpw_place.reference
    original_pose = all(abs(v) <= 1.e-7 for v in spatial['rotation_deg']) and all(
        abs(a-b) <= 1.e-5 for a,b in zip(spatial['position'], spatial['wrap_pivot']))
    if (signature and ref is not None and original_pose
            and body_section._geometry(scene, ref, fresh=True).signature == signature):
        limb_fit.validate_native(scene, ref, coords, triangles, clearance_mm=profile['fitted_clearance_mm'])
    else:
        # Moving a saved placement frees its clearance from the old body.
        # A crossing between two triangles of the sleeve remains a crossing.
        limb_fit.validate_self_native(coords, triangles)


def _stage(scene, doc, piece_id, record, spacing, *, automatic, appearance_source=None):
    piece = doc['pieces'].get(piece_id)
    if piece is None:
        raise MeshSyncError('纸样裁片已失效，已保留上次生成的网格。')
    spatial = doc['placements'][piece_id]
    if spatial['status'] != 'OK':
        raise MeshSyncError(spatial['warning'] or '当前摆位已冻结。', state='frozen')
    from . import craft_state
    override = craft_state.piece_state(doc, piece_id).get('particle_spacing_mm')
    target_spacing = spacing if spacing is not None else (
        override if override is not None else (record or {}).get('spacing', DEFAULT_SPACING_MM)
    )
    shape, pose = _targets(piece, spatial, target_spacing)
    obj = _find(scene, piece_id, record, verify_unique=True) if record is not None else None
    if record is not None and obj is None:
        # Distinguish a deleted object from a renamed, unlinked or manually replaced one.
        if automatic or any(item.get(OBJECT_TOKEN) == record['object'] for item in bpy.data.objects):
            raise MeshSyncError('受管对象已移出当前场景或被替换，已保留现有对象。')
    if obj is not None:
        unchanged = (shape, pose) == (record['shape'], record['pose'])
        _check_protected(obj, record, cached=automatic and unchanged)
        if shape == record['shape']:
            update = _Update(piece_id, obj, record)
            if unchanged:
                return update
            update.record = dict(record, pose=pose, name=obj.name)
            from . import joint_arrangement_ui
            triangles = _triangles(obj.data)
            update.coords, update.placement_stale = joint_arrangement_ui.committed_coordinates(scene, piece, spatial, obj.data)
            if update.coords is None:
                stations = json.loads(obj.data[PLEAT_MAP]) if PLEAT_MAP in obj.data else None
                update.coords = _world_coordinates(spatial, _rest(obj.data), triangles, piece, stations)
            _check_fitted_sleeve(scene, spatial, update.coords, triangles)
            update.previous_coords = _coordinates(obj.data)
            return update
    new_mesh = _build_mesh(piece, spatial, target_spacing)
    try:
        donor = obj if obj is not None else appearance_source
        object_appearance = None
        if donor is not None:
            _copy_panel_appearance(donor, new_mesh)
            if obj is None:
                object_appearance = tuple(donor.color), donor.active_material_index
        from . import joint_arrangement_ui
        coords, placement_stale = joint_arrangement_ui.committed_coordinates(scene, piece, spatial, new_mesh)
        if coords is not None:
            _set_coordinates(new_mesh, coords)
        if spatial.get('wrap'):
            _check_fitted_sleeve(scene, spatial, _coordinates(new_mesh), _triangles(new_mesh))
        next_record = {'shape': shape, 'pose': pose, 'spacing': target_spacing,
                       'object': record['object'] if record else uuid4().hex, 'mesh': new_mesh[MESH_TOKEN],
                       'fingerprint': _digest(new_mesh), 'name': obj.name if obj is not None else ''}
        return _Update(piece_id, obj, next_record, new_mesh=new_mesh,
                       old_mesh=obj.data if obj is not None else None, name=piece['name'],
                       placement_stale=placement_stale, object_appearance=object_appearance)
    except Exception:
        bpy.data.meshes.remove(new_mesh)
        raise


def _set_coordinates(mesh, coords):
    mesh.vertices.foreach_set('co', coords)
    mesh.update()
    mesh.update_tag()
    _fingerprints.pop(mesh.as_pointer(), None)


def _discard(mesh):
    if mesh is not None and mesh.users == 0:
        _fingerprints.pop(mesh.as_pointer(), None)
        bpy.data.meshes.remove(mesh)


def _apply(scene, records, updates, requests):
    from . import joint_arrangement_ui
    applied = []
    created = []
    next_records = dict(records)
    stale_key = joint_arrangement_ui._STALE
    previous = {key: scene.get(key) for key in (SCENE_KEY, REQUESTS_KEY, stale_key)}
    try:
        for entry in updates:
            applied.append(entry)
            if entry.obj is None:
                obj = bpy.data.objects.new(f'裁片网格 · {entry.name}', entry.new_mesh)
                created.append(obj)
                entry.obj = obj
                if entry.object_appearance is not None:
                    obj.color, obj.active_material_index = entry.object_appearance
                obj[PIECE_ID] = entry.piece_id
                obj[OBJECT_TOKEN] = entry.record['object']
                scene.collection.objects.link(obj)
                obj.update_tag(refresh={'DATA', 'OBJECT'})
                entry.record['name'] = obj.name
            elif entry.new_mesh is not None:
                entry.obj.data = entry.new_mesh
                entry.obj.update_tag(refresh={'DATA', 'OBJECT'})
            elif entry.coords is not None:
                _set_coordinates(entry.obj.data, entry.coords)
                entry.record['fingerprint'] = _digest(entry.obj.data)
            next_records[entry.piece_id] = entry.record
        if next_records != records:
            encoded = _json(next_records)
            scene[SCENE_KEY] = encoded
            scene.update_tag()
            _record_cache[scene.as_pointer()] = encoded, next_records
        if requests != _requests(scene):
            _store_requests(scene, requests)
        if any(entry.placement_stale for entry in updates):
            scene[stale_key] = "纸样轮廓或原摆位已改变，须重新确认联合摆位。"
    except Exception:
        for key, value in previous.items():
            if scene.get(key) == value:
                continue
            if value is None:
                del scene[key]
            else:
                scene[key] = value
            scene.update_tag()
        _record_cache.pop(scene.as_pointer(), None)
        for entry in reversed(applied):
            if entry.old_mesh is not None:
                entry.obj.data = entry.old_mesh
                entry.obj.update_tag(refresh={'DATA', 'OBJECT'})
            elif entry.previous_coords is not None:
                _set_coordinates(entry.obj.data, entry.previous_coords)
        for obj in created:
            bpy.data.objects.remove(obj, do_unlink=True)
        raise
    for entry in updates:
        _discard(entry.old_mesh)
    return [entry.obj for entry in updates]


def store_with_meshes(scene, encoded, evaluated, spacings, *, keep_unavailable=False, appearance_source=None):
    """Store paper and staged meshes together, optionally retaining meshes that cannot be updated."""
    if not spacings:
        scene[api.DOCUMENT_KEY] = encoded
        return
    records = _records(scene)
    requests = _requests(scene)
    previous = scene.get(api.DOCUMENT_KEY)
    entries = []
    failures = {}
    try:
        for pid, spacing in spacings.items():
            try:
                entries.append(_stage(scene, evaluated, pid, records.get(pid), spacing, automatic=True,
                                      appearance_source=appearance_source))
            except MeshSyncError as error:
                if not keep_unavailable:
                    raise
                failures[pid] = error.state, str(error)
                if pid in requests:
                    requests[pid] = dict(requests[pid], message=str(error), state=error.state)
            else:
                requests.pop(pid, None)
        scene[api.DOCUMENT_KEY] = encoded
        _apply(scene, records, entries, requests)
    except Exception:
        if scene.get(api.DOCUMENT_KEY) != previous:
            if previous is None:
                del scene[api.DOCUMENT_KEY]
            else:
                scene[api.DOCUMENT_KEY] = previous
        for entry in entries:
            _discard(entry.new_mesh)
        raise
    scene_key = scene.as_pointer()
    history = _spacing_history.get(scene_key, {})
    for pid in spacings:
        if pid in failures:
            _diagnostics[scene_key, pid] = failures[pid]
        else:
            _diagnostics.pop((scene_key, pid), None)
        # The mesh or retained spacing request is already in the caller's undo step.
        history.pop(pid, None)
    if not history:
        _spacing_history.pop(scene_key, None)


def _run(scene, piece_ids, spacing=None, *, automatic=False):
    key = scene.as_pointer()
    doc, records = api.view(scene), _records(scene)
    requests = _requests(scene)
    intended = {pid: spacing if spacing is not None else requests.get(pid, {}).get('spacing') for pid in piece_ids}
    updates = []
    piece_id = None
    try:
        for piece_id in piece_ids:
            updates.append(_stage(scene, doc, piece_id, records.get(piece_id), intended[piece_id], automatic=automatic))
        remaining = {pid: request for pid, request in requests.items() if pid not in intended}
        objects = _apply(scene, records, updates, remaining)
    except Exception as exc:
        for entry in updates:
            _discard(entry.new_mesh)
        state = exc.state if isinstance(exc, MeshSyncError) else 'error'
        if piece_id is not None:
            _diagnostics[key, piece_id] = state, str(exc)
            desired = dict(requests)
            for pid, requested in intended.items():
                if requested is not None and pid in doc['pieces']:
                    message = str(exc) if pid == piece_id else f'裁片 {piece_id} 同步失败，已保留本片原网格。'
                    desired[pid] = {'spacing': requested, 'message': message, 'state': state if pid == piece_id else 'error'}
            if desired != requests:
                _store_requests(scene, desired)
        raise MeshSyncError(f'裁片 {piece_id}：{exc}', state=state) from exc
    for piece_id in piece_ids:
        _diagnostics.pop((key, piece_id), None)
    if doc.get('fasteners') and any(u.coords is not None or u.new_mesh is not None for u in updates):
        from . import fastener_objects
        fastener_objects.sync(scene, doc)
    return objects


def _check_actor(scene, actor):
    if actor not in {'ui', 'agent'}:
        raise MeshSyncError('未知操作入口。')
    if actor == 'agent' and api.is_edit_locked(scene):
        raise MeshSyncError('整件服装正在人工编辑，请结束编辑后再由 agent 修改。')


def _selection(piece_ids):
    if not isinstance(piece_ids, (list, tuple)) or not piece_ids or any(
            not isinstance(pid, str) or not pid for pid in piece_ids):
        raise MeshSyncError('请选择需要生成网格的裁片。')
    return tuple(dict.fromkeys(piece_ids))


def _spacing(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise MeshSyncError('网格间距需为毫米数。')
    if not math.isfinite(value) or value <= 0:
        raise MeshSyncError('网格间距必须是大于零的有限数值。')
    return float(value)


def sync(scene, piece_ids, spacing_mm=None, *, actor='agent', push_undo=True):
    """Generate or update the selected meshes in one all-or-none operation."""
    _check_actor(scene, actor)
    if spacing_mm is not None:
        spacing_mm = _spacing(spacing_mm)
    piece_ids = _selection(piece_ids)
    before = scene.get(SCENE_KEY), scene.get(REQUESTS_KEY)
    objects = _run(scene, piece_ids, spacing_mm)
    queued = _spacing_history.get(scene.as_pointer(), {})
    for pid in piece_ids:
        queued.pop(pid, None)
    if before != (scene.get(SCENE_KEY), scene.get(REQUESTS_KEY)):
        if push_undo:
            _push_history('更新裁片网格')
        _redraw(scene)
    return objects


def request_spacing(scene, piece_ids, spacing_mm, *, actor='ui'):
    """Queue a confirmed spacing, available to simulation preparation immediately."""
    _check_actor(scene, actor)
    piece_ids = _selection(piece_ids)
    spacing_mm = _spacing(spacing_mm)
    missing = set(piece_ids) - api.view(scene)['pieces'].keys()
    if missing:
        raise MeshSyncError(f'所选裁片已失效：{sorted(missing)}')
    requests = _requests(scene)
    records = _records(scene)
    history = _spacing_history.setdefault(scene.as_pointer(), {})
    for pid in piece_ids:
        history.setdefault(pid, (records.get(pid, {}).get('spacing'), requests.get(pid)))
        requests[pid] = {'spacing': spacing_mm}
        _diagnostics.pop((scene.as_pointer(), pid), None)
    _store_requests(scene, requests)
    schedule(scene)
    _redraw(scene)


def _active_ids(scene):
    return tuple(dict.fromkeys((*managed_ids(scene), *_requests(scene))))


def remesh_preserving_shape(scene, piece_spacings, *, actor='agent', push_undo=True):
    """Remesh specified pieces to per-piece target spacings while transferring current 3D coordinates via 2D paper barycentrics."""
    import numpy as np
    from . import pins

    _check_actor(scene, actor)
    if not isinstance(piece_spacings, dict) or not piece_spacings:
        raise MeshSyncError('请提供裁片编号到粒子间距（毫米）的映射。')
    doc = api.view(scene)
    clean_map = {}
    for pid, sp in piece_spacings.items():
        if pid not in doc['pieces']:
            raise MeshSyncError(f'找不到裁片 {pid}，无法重划分网格。')
        clean_map[pid] = _spacing(sp)

    # 1. Capture existing 3D surface (rest_xy_mm, tris, local_co_m) for each piece before topology changes
    captured = {}
    for pid in clean_map:
        obj = object_for(scene, pid)
        if obj is None or obj.data is None or REST_ATTRIBUTE not in obj.data.attributes:
            continue
        mesh = obj.data
        nv = len(mesh.vertices)
        if nv == 0:
            continue
        rest = np.empty(nv * 3, dtype=np.float32)
        mesh.attributes[REST_ATTRIBUTE].data.foreach_get('vector', rest)
        rest_xy = rest.reshape(nv, 3)[:, :2].astype(np.float64)
        co = np.empty(nv * 3, dtype=np.float32)
        mesh.vertices.foreach_get('co', co)
        co3 = co.reshape(nv, 3).astype(np.float64)
        tris = np.asarray(_triangles(mesh), dtype=np.int32).reshape(-1, 3)
        captured[pid] = (rest_xy, tris, co3)

    # 2. Rebuild each piece mesh at its requested per-piece spacing (preserve prior joint-placement stale state
    #    because step 3 immediately restores the exact 3D draped/wrapped vertex surface!)
    from . import joint_arrangement_ui
    stale_key = joint_arrangement_ui._STALE
    prev_stale = scene.get(stale_key)
    rebuilt = []
    for pid, sp in clean_map.items():
        objs = sync(scene, [pid], sp, actor=actor, push_undo=False)
        rebuilt.extend(objs)

    # 3. Transfer prior 3D draped/wrapped positions onto the new triangulation via vectorized 2D paper barycentrics
    records = dict(_records(scene))
    updated_any = False
    for pid, (old_xy, old_tris, old_co) in captured.items():
        obj = object_for(scene, pid)
        if obj is None or obj.data is None or REST_ATTRIBUTE not in obj.data.attributes:
            continue
        mesh = obj.data
        nv_new = len(mesh.vertices)
        if nv_new == 0:
            continue
        rest_new = np.empty(nv_new * 3, dtype=np.float32)
        mesh.attributes[REST_ATTRIBUTE].data.foreach_get('vector', rest_new)
        new_xy = rest_new.reshape(nv_new, 3)[:, :2].astype(np.float64)

        # Precompute triangle AABBs and edge vectors in 2D paper space (vectorized, ~1000x faster than Python loop)
        a = old_xy[old_tris[:, 0]]
        b = old_xy[old_tris[:, 1]]
        c = old_xy[old_tris[:, 2]]
        v0 = b - a
        v1 = c - a
        det = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
        valid_tri = np.abs(det) > 1e-12
        inv_det = np.where(valid_tri, 1.0 / np.where(valid_tri, det, 1.0), 0.0)
        tri_min = np.minimum(np.minimum(a, b), c) - 0.5
        tri_max = np.maximum(np.maximum(a, b), c) + 0.5

        new_co = np.empty((nv_new, 3), dtype=np.float32)
        for vi in range(nv_new):
            px, py = new_xy[vi, 0], new_xy[vi, 1]
            cand = np.flatnonzero(
                valid_tri
                & (tri_min[:, 0] <= px) & (px <= tri_max[:, 0])
                & (tri_min[:, 1] <= py) & (py <= tri_max[:, 1])
            )
            found = False
            if len(cand):
                vp = new_xy[vi] - a[cand]
                u = (vp[:, 0] * v1[cand, 1] - vp[:, 1] * v1[cand, 0]) * inv_det[cand]
                v = (v0[cand, 0] * vp[:, 1] - v0[cand, 1] * vp[:, 0]) * inv_det[cand]
                w = 1.0 - u - v
                best_k = int(np.argmax(np.minimum(np.minimum(u, v), w)))
                if min(u[best_k], v[best_k], w[best_k]) >= -0.05:
                    ti = cand[best_k]
                    bw = np.clip(np.array([w[best_k], u[best_k], v[best_k]], dtype=np.float64), 0.0, 1.0)
                    bw /= max(float(bw.sum()), 1e-12)
                    t_idx = old_tris[ti]
                    new_co[vi] = (bw[0] * old_co[t_idx[0]] + bw[1] * old_co[t_idx[1]] + bw[2] * old_co[t_idx[2]]).astype(np.float32)
                    found = True
            if not found:
                d2 = np.sum((old_xy - new_xy[vi]) ** 2, axis=1)
                new_co[vi] = old_co[int(np.argmin(d2))].astype(np.float32)
        _set_coordinates(mesh, array('f', new_co.ravel().tolist()))
        if pid in records:
            records[pid] = dict(records[pid], fingerprint=_digest(mesh, cache=False))
            updated_any = True

    if updated_any:
        encoded = _json(records)
        scene[SCENE_KEY] = encoded
        if prev_stale is None:
            if stale_key in scene:
                del scene[stale_key]
        else:
            scene[stale_key] = prev_stale
        scene.update_tag()
        _record_cache[scene.as_pointer()] = encoded, records
    if push_undo:
        _push_history('按片保形重划网格')
    _redraw(scene)
    return rebuilt


def prepare_for_simulation(scene, piece_ids=None, *, actor='agent', push_undo=True):
    """Return current meshes at their confirmed placements after full validation."""
    return sync(scene, _active_ids(scene) if piece_ids is None else piece_ids, actor=actor, push_undo=push_undo)


def status(scene, piece_id, *, read_appearance=False):
    """Describe the retained native mesh and identify why it is out of date."""
    record = _records(scene).get(piece_id)
    request = _requests(scene).get(piece_id)
    result = {'managed': record is not None, 'state': 'missing',
              'spacing_mm': record['spacing'] if record else DEFAULT_SPACING_MM,
              'requested_spacing_mm': request['spacing'] if request else None,
              'message': '', 'vertices': 0, 'faces': 0}
    try:
        if record:
            obj = _find(scene, piece_id, record)
            if obj is not None and obj.type == 'MESH':
                result.update(vertices=len(obj.data.vertices), faces=len(obj.data.polygons))
            doc = api.view(scene)
            piece = doc['pieces'].get(piece_id)
            if piece is None:
                raise MeshSyncError('纸样裁片已失效，已保留上次生成的网格。')
            spatial = doc['placements'][piece_id]
            if spatial['status'] != 'OK':
                raise MeshSyncError(spatial['warning'] or '当前摆位已冻结。', state='frozen')
            if obj is None:
                raise MeshSyncError('当前场景中找不到已生成的裁片网格。')
            _check_protected(obj, record, cached=not read_appearance)
            shape, pose = _targets(piece, spatial, record['spacing'])
            result['state'] = 'ready' if (shape, pose) == (record['shape'], record['pose']) else 'stale'
        diagnostic = _diagnostics.get((scene.as_pointer(), piece_id))
        if diagnostic:
            result['state'], result['message'] = diagnostic
        if request:
            result.update(state=request.get('state', 'stale'), message=request.get('message', '已排队更新网格间距。'))
    except (ValueError, TypeError, RuntimeError, AttributeError, KeyError) as exc:
        result.update(state=exc.state if isinstance(exc, MeshSyncError) else 'error', message=str(exc))
    return result


def _redraw(scene):
    if bpy.app.background:
        return
    for window in bpy.context.window_manager.windows:
        if window.scene == scene:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()


def _push_history(label):
    if not bpy.app.background and bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message='服装打板 · ' + label)


def _pending_spacings(scene):
    return tuple(pid for pid, request in _requests(scene).items() if not request.get('message'))


def _refresh(scene):
    for piece_id in _pending_spacings(scene):
        try:
            _run(scene, (piece_id,), automatic=True)
        except MeshSyncError:
            continue
    # RNA's custom setter writes the scene but doesn't create an Undo step.
    # Record only new confirmed input, never a derived refresh during history replay.
    history = _spacing_history.pop(scene.as_pointer(), {})
    if history:
        records, requests = _records(scene), _requests(scene)
        if any((records.get(pid, {}).get('spacing'), requests.get(pid)) != before
               for pid, before in history.items()):
            _push_history('调整裁片网格间距')
    _redraw(scene)


def _refresh_due():
    now = monotonic()
    scenes = {scene.as_pointer(): scene for scene in bpy.data.scenes}
    for pointer, deadline in tuple(_pending.items()):
        scene = scenes.get(pointer)
        if scene is None or deadline <= now:
            _pending.pop(pointer, None)
            if scene is not None:
                _refresh(scene)
    return max(.01, min(_pending.values()) - monotonic()) if _pending else None


def schedule(scene):
    """Coalesce confirmed spacing requests. Paper edits store their meshes immediately."""
    if not _spacing_history.get(scene.as_pointer()) and not _pending_spacings(scene):
        _pending.pop(scene.as_pointer(), None)
        return
    _pending[scene.as_pointer()] = monotonic() + _DEBOUNCE_SECONDS
    if not bpy.app.timers.is_registered(_refresh_due):
        bpy.app.timers.register(_refresh_due, first_interval=_DEBOUNCE_SECONDS)


@persistent
def _invalidate_geometry(_scene, depsgraph):
    for update in depsgraph.updates:
        item = update.id.original
        if isinstance(item, bpy.types.Mesh):
            _fingerprints.pop(item.as_pointer(), None)
        elif isinstance(item, bpy.types.Object) and item.type == 'MESH' and update.is_updated_geometry:
            _fingerprints.pop(item.data.as_pointer(), None)


def _clear():
    _pending.clear()
    _spacing_history.clear()
    _record_cache.clear()
    _diagnostics.clear()
    _fingerprints.clear()
    if bpy.app.timers.is_registered(_refresh_due):
        bpy.app.timers.unregister(_refresh_due)


@persistent
def _reload(*_):
    _clear()


@persistent
def _restore_history(*_):
    # Undo restores paper, meshes and requests. Only new input may schedule a mesh update.
    _clear()


@persistent
def _save(*_):
    # Saving directly after a spacing change must include its mesh when valid.
    scenes = [scene for scene in bpy.data.scenes if scene.as_pointer() in _pending]
    for scene in scenes:
        _pending.pop(scene.as_pointer(), None)
        _refresh(scene)


_HOOKS = ((bpy.app.handlers.load_post, _reload), (bpy.app.handlers.undo_post, _restore_history),
          (bpy.app.handlers.redo_post, _restore_history), (bpy.app.handlers.save_pre, _save),
          (bpy.app.handlers.depsgraph_update_post, _invalidate_geometry))


def register():
    for hooks, callback in _HOOKS:
        if callback not in hooks:
            hooks.append(callback)


def unregister():
    for hooks, callback in _HOOKS:
        if callback in hooks:
            hooks.remove(callback)
    _clear()
