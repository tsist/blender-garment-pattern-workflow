"""Sequential native cloth preview isolated from the user's Scene and timeline."""

from array import array
from collections import defaultdict
from dataclasses import dataclass, field
from functools import partial
import math
from time import perf_counter
from uuid import uuid4

import bpy
from bpy.app.handlers import persistent

from . import api, avatar_reference, dart_physics, fastener_physics, geometry, piece_mesh, placement, pleat_physics, seam_assembly, seam_physics, seam_solver
from .avatar_surface import ContactError


IDLE = 'IDLE'
RUNNING = 'RUNNING'
PAUSED = 'PAUSED'
FPS = 24
_GROUND_EPS_MM = .001
_OWNER = 'gpw_live_cloth_owner'
_NAME = '.服装打板预览'
_sessions = {}
_input_tokens = {}
_avatar_issues = {}


class LiveClothError(ValueError):
    def __init__(self, message, *, code='INVALID', clearance_mm=None, seam_ids=(), retry_frame=None):
        super().__init__(message)
        self.code = code
        self.clearance_mm = clearance_mm or {}
        self.seam_ids = seam_ids
        self.retry_frame = retry_frame


@dataclass
class _Session:
    owner: str
    scene: object
    objects: dict
    token: tuple
    surfaces: dict
    frame: int = 1
    state: str = RUNNING
    groups: tuple = ()
    document: dict = field(default_factory=dict)
    boundary: dict = field(default_factory=dict)
    seam_paths: dict = field(default_factory=dict)
    lookup: dict = field(default_factory=dict)
    bindings: dict = field(default_factory=dict)
    solvers: dict = field(default_factory=dict)
    native: dict = field(default_factory=dict)
    solver_substeps: dict = field(default_factory=dict)
    material_charts: dict = field(default_factory=dict)
    pin_bindings: dict = field(default_factory=dict)
    pin_targets: dict = field(default_factory=dict)
    skipped_pins: dict = field(default_factory=dict)
    released_pins: set = field(default_factory=set)
    release_motion: dict = field(default_factory=dict)
    grab_checkpoint: object = None
    grab_solver: object = None
    frozen: set = field(default_factory=set)
    layer_levels: dict = field(default_factory=dict)
    layer_enabled: bool = True
    layer_contacts: object = None
    trust: object = None
    blocked: object = None
    avatar: object = None
    material_changes: tuple = ()
    fastener_structure: object = ()
    fasteners: dict = field(default_factory=dict)
    fastener_document: object = None


def _owned_data():
    # Add-on installation invokes register() while bpy.data is restricted.
    return tuple(getattr(bpy.data, name, ()) for name in ('scenes', 'objects', 'meshes', 'collections'))


def is_private_scene(scene):
    """Identify a scene used exclusively by the native preview solver."""
    return bool(scene and scene.get(_OWNER))


def _dispose(owner=None):
    blocks = [block for group in _owned_data() for block in group
              if (block.get(_OWNER) == owner if owner is not None else bool(block.get(_OWNER)))]
    if blocks:
        bpy.data.batch_remove(ids=blocks)


def discard_all():
    """Drop memory caches and any preview IDs restored by native Undo or file loads."""
    from . import gpu_playback
    gpu_playback.close()
    _sessions.clear()
    _input_tokens.clear()
    _avatar_issues.clear()
    avatar_reference._changes.clear()
    _dispose()


def _session(scene):
    return _sessions.get(scene.as_pointer()) if scene else None


def _discard_proposal(scene):
    from . import simulation_controls
    simulation_controls.discard_pending(scene)


def _notch_token(doc):
    from . import notches

    return notches.sewing_key(doc)


def _notch_detail(name, message):
    detail = str(message).strip().rstrip('。')
    return detail if f'「{name}」' in detail else f'配缝「{name}」：{detail}'


def input_token(scene):
    """Comparable token for effective contours, confirmed poses and desired density."""
    doc = api.view(scene)
    document_key = scene.as_pointer()
    mesh_records = scene.get(piece_mesh.SCENE_KEY)
    mesh_requests = scene.get(piece_mesh.REQUESTS_KEY)
    cached = _input_tokens.get(document_key)
    if cached and cached[0] is doc and cached[1:3] == (mesh_records, mesh_requests):
        return cached[3]
    records, requests = piece_mesh._records(scene), piece_mesh._requests(scene)
    targets = []
    for pid, piece in doc['pieces'].items():
        spatial = doc['placements'][pid]
        spacing = requests.get(pid, {}).get('spacing', records.get(pid, {}).get('spacing', piece_mesh.DEFAULT_SPACING_MM))
        targets.append((pid, spatial['status'], *piece_mesh._targets(piece, spatial, spacing)))
    active_seams = tuple((key, piece_mesh._signature((seam['a'], seam['b'], seam.get('ease_confirmed'), seam.get('valid'))))
                         for key, seam in doc.get('seams', {}).items() if seam.get('enabled'))
    active_pins = tuple((key, pin['piece'], tuple(pin['xy']), pin['valid'])
                        for key, pin in doc.get('pins', {}).items())
    active_darts = tuple((pid, key, rec['fold_side']) for pid, p in doc['pieces'].items()
                         for key, rec in p.get('darts', {}).items() if rec.get('enabled'))
    token = tuple(targets), active_seams, active_pins, _notch_token(doc), active_darts
    strengths=tuple((pid,key,record['strength']) for pid,piece in doc['pieces'].items()
                    for key,record in piece.get('pleats',{}).items())
    if strengths:
        token=(*token,strengths)
    structure = fastener_physics.structure(doc)
    if structure:
        token = (*token, structure)
    _input_tokens[document_key] = doc, mesh_records, mesh_requests, token
    return token


def inputs_changed(scene):
    run = _session(scene)
    return run is not None and run.token != input_token(scene)


def _ground_error(doc, clearance_mm):
    details = '、'.join(f"{doc['pieces'][pid]['name']} 至少抬高 {max(.01, math.ceil(amount * 100) / 100):g} mm"
                       for pid, amount in clearance_mm.items())
    return LiveClothError(f'初始裁片穿过 Z=0 地面。请确认以下摆位后再开始：{details}。',
                          code='GROUND', clearance_mm=clearance_mm)


def _bent_edge_min(spatial, left, right):
    """Minimum world Z over one chord of the paper outline mapped onto the bend."""
    t0, s0 = placement.bend_coordinates(spatial, left)
    t1, s1 = placement.bend_coordinates(spatial, right)
    _, tangent, across, front = spatial['bend_frame']
    radius, sign = spatial['bend']['radius'], spatial['bend']['direction']
    dz_dt = (t1 - t0) * tangent[2]
    ds = s1 - s0
    cos_scale, sin_scale = ds * across[2], ds * sign * front[2]
    amplitude = math.hypot(cos_scale, sin_scale)
    low, high = sorted((s0 / radius, s1 / radius))
    minimum = min(placement.map_point(spatial, left)[2], placement.map_point(spatial, right)[2])
    if amplitude <= abs(dz_dt):
        return minimum
    center = math.atan2(sin_scale, cos_scale)
    offset = math.acos(-dz_dt / amplitude)
    for root in (center - offset, center + offset):
        for revolution in range(math.ceil((low - root) / math.tau), math.floor((high - root) / math.tau) + 1):
            angle = root + revolution * math.tau
            weight = (angle * radius - s0) / ds
            point = tuple(a + weight * (b - a) for a, b in zip(left, right))
            minimum = min(minimum, placement.map_point(spatial, point)[2])
    return minimum


def _initial_minimum(piece, spatial):
    if spatial['bend'] is None:
        columns = spatial['rotation_columns']
        direction = columns[0][2], columns[2][2]
        low, _ = placement._projected_bounds(piece, direction, spatial['anchor_xy'])
        return spatial['position'][2] + low
    # Linear travel along the bend axis attains its minimum on the outline.
    # Check all outlined chords and any stationary height inside each chord.
    minimum = math.inf
    for index in range(len(piece['edges'])):
        points = geometry.sample_edge(piece, index, tolerance=.01)
        for left, right in zip(points, points[1:]):
            minimum = min(minimum, _bent_edge_min(spatial, left, right))
    return minimum


def _preflight(doc):
    if not doc['pieces']:
        raise LiveClothError('请先完成至少一张闭合裁片。', code='EMPTY')
    _fabric_records(doc)
    blocked = {}
    for pid, piece in doc['pieces'].items():
        spatial = doc['placements'][pid]
        if spatial['status'] != 'OK':
            raise LiveClothError(f"裁片 {piece['name']}：{spatial['warning']}", code='FROZEN')
        if spatial.get('wrap'):
            # A tapered sleeve can reach its lowest point inside the pattern.
            # _source_geometry checks every vertex of the actual requested mesh.
            continue
        low = _initial_minimum(piece, spatial)
        if low < -_GROUND_EPS_MM:
            blocked[pid] = -low
    if blocked:
        raise _ground_error(doc, blocked)


def _coordinates(mesh):
    raw = array('f', [0.0]) * (3 * len(mesh.vertices))
    mesh.vertices.foreach_get('co', raw)
    return tuple(zip(raw[0::3], raw[1::3], raw[2::3]))


def _triangles(mesh):
    loops = array('i', [0]) * len(mesh.loops)
    mesh.loops.foreach_get('vertex_index', loops)
    return tuple(zip(loops[0::3], loops[1::3], loops[2::3]))


def _source_geometry(doc, objects):
    blocked = {}
    geometry = {}
    for obj in objects:
        pid = obj[piece_mesh.PIECE_ID]
        points = _coordinates(obj.data)
        low = min(point[2] for point in points) * 1000
        if low < -_GROUND_EPS_MM:
            blocked[pid] = -low
        geometry[pid] = points, _triangles(obj.data)
    if blocked:
        raise _ground_error(doc, blocked)
    return geometry


def _object(collection, owner, label, vertices, faces, edges=()):
    mesh = bpy.data.meshes.new(label)
    mesh[_OWNER] = owner
    mesh.from_pydata(vertices, edges, faces)
    mesh.update()
    obj = bpy.data.objects.new(label, mesh)
    obj[_OWNER] = owner
    collection.objects.link(obj)
    return obj


def _ground(scene, owner, surfaces):
    colliders = bpy.data.collections.new(f'{_NAME} · 碰撞体')
    colliders[_OWNER] = owner
    scene.collection.children.link(colliders)
    points = (point for vertices, _ in surfaces.values() for point in vertices)
    left, near, _ = next(points)
    right, far = left, near
    for x, y, _ in points:
        left, right = min(left, x), max(right, x)
        near, far = min(near, y), max(far, y)
    pad = max(.6, .5 * math.hypot(right - left, far - near))
    corners = ((left - pad, near - pad, 0.0), (right + pad, near - pad, 0.0),
               (right + pad, far + pad, 0.0), (left - pad, far + pad, 0.0))
    ground = _object(colliders, owner, f'{_NAME} · Z=0', corners, ((0, 1, 2), (0, 2, 3)))
    ground.modifiers.new('地面碰撞', 'COLLISION')
    ground.collision.thickness_outer = .004
    ground.collision.thickness_inner = .004
    return colliders


def _evaluate(run, frame_number):
    view_layer = run.scene.view_layers[0]
    with bpy.context.temp_override(scene=run.scene, view_layer=view_layer):
        run.scene.frame_set(frame_number)
        graph = bpy.context.evaluated_depsgraph_get()
        updated = {}
        if run.groups:
            for obj, group in run.groups:
                solver = run.solvers[obj]
                if obj in run.native and solver is not run.native[obj]:
                    # The modifier keeps its native cache for a possible cancel.
                    # Its base mesh must never receive the interactive positions.
                    coordinates = tuple(map(tuple, solver.x.astype('float32').tolist()))
                else:
                    coordinates = _coordinates(obj.evaluated_get(graph).data)
                _validate_positions(coordinates, len(group.points))
                for pid, offset, count in group.pieces:
                    updated[pid] = coordinates[offset:offset + count], run.surfaces[pid][1]
        else:
            for pid, obj in run.objects.items():
                mesh = obj.evaluated_get(graph).data
                previous, triangles = run.surfaces[pid]
                coordinates = _coordinates(mesh)
                _validate_positions(coordinates, len(previous))
                updated[pid] = coordinates, triangles
    return updated


def _validate_positions(coords, expected):
    if len(coords) != expected or any(not math.isfinite(value) for co in coords for value in co):
        raise LiveClothError('布料求解得到不可用的顶点，请调整起始摆位或网格间距。', code='SOLVER')


def _cloth_modifier(obj, colliders, limit):
    mod = obj.modifiers.new('原生布料', 'CLOTH')
    mod.settings.quality = 8
    mod.collision_settings.use_collision = True
    mod.collision_settings.distance_min = .003
    mod.collision_settings.collision_quality = 4
    mod.collision_settings.collection = colliders
    mod.collision_settings.use_self_collision = True
    mod.collision_settings.self_distance_min = .0015
    cache = mod.point_cache
    # The RNA disk-cache setter scans the frame range on a saved file.
    if cache.use_disk_cache:
        cache.use_disk_cache = False
    cache.frame_start = 1
    cache.frame_end = limit


def _set_points(obj, points):
    obj.data.vertices.foreach_set('co', array('f', (value for point in points for value in point)))
    obj.data.update()
    obj.data.update_tag()


def _restore_constraint_meshes(run):
    for obj, group in run.groups:
        if obj not in run.native:
            _set_points(obj, (point for pid, _, _ in group.pieces for point in run.surfaces[pid][0]))


def _rollback_frame(run):
    try:
        _restore_constraint_meshes(run)
        _evaluate(run, run.frame)
    except (ValueError, RuntimeError, ReferenceError):
        # The published tuple still refers to the previous frame, and the run is blocked.
        pass


def _fabric_records(doc):
    assignments = {}
    for pid, row in doc.get('grains', {}).items():
        fabric_id = row.get('fabric')
        if pid not in doc['pieces'] or fabric_id is None:
            continue
        name = doc['pieces'][pid]['name']
        direction = row.get('direction')
        if direction is None:
            raise LiveClothError(f'裁片「{name}」已分配面料，请先画出经向再开始预览。', code='FABRIC_GRAIN')
        fabric = doc.get('fabrics', {}).get(fabric_id)
        if fabric is None:
            raise LiveClothError(f'裁片「{name}」的面料已失效，请重新分配。', code='FABRIC_GRAIN')
        assignments[pid] = direction, fabric
    return assignments


def _material_charts(sources):
    charts = {}
    for pid, obj in sources.items():
        rest = piece_mesh._rest(obj.data)
        charts[pid] = tuple(zip(rest[0::3], rest[1::3]))
    return charts


def _pin_bindings(records, charts, initial):
    if not records:
        return {}, {}
    from . import mesh_geometry, pins

    bound, skipped = {}, {}
    for pin_id, record in records.items():
        pid = record['piece']
        if not record['valid'] or pid not in charts:
            skipped[pin_id] = record.get('reason') or '固定点已失效，请检查裁片轮廓。'
            continue
        binding = pins.bind_triangle(record['xy'], charts[pid], initial[pid][1],
                                     boundary_tolerance_mm=mesh_geometry._BOUNDARY_ERROR)
        if binding is None:
            skipped[pin_id] = '当前布料网格没有覆盖这个固定点。'
            continue
        vertices, weights = binding
        bound[pin_id] = pid, tuple(vertices), tuple(weights)
    return bound, skipped


def _supported_pieces(groups, solvers):
    return {pid for obj, group in groups
            if (solver := solvers.get(obj)) is not None and solver.pins is not None and solver.pins.rows
            for pid, _, _ in group.pieces}


def _pin_sample(surfaces, binding):
    pid, vertices, weights = binding
    points = surfaces[pid][0]
    return tuple(sum(points[vertex][axis] * weight for vertex, weight in zip(vertices, weights))
                 for axis in range(3))


def _sewing_components(doc, sources, initial, enabled, spacings, charts):
    """Build seam stations and constitutive materials from the original cloth charts."""
    darts = dart_physics.collect(doc, sources, initial, charts)
    pleats = pleat_physics.collect(doc, sources, charts)
    fasteners = fastener_physics.collect(doc, charts, initial)
    if enabled or darts or pleats or fasteners:
        initial, sew_groups, boundary, paths = seam_solver.build(doc, sources, initial, enabled, spacings,
                                                                pin_charts=charts, darts=darts, pleats=pleats,
                                                                fasteners=fasteners)
    else:
        sew_groups, paths = (), {}
        boundary = {pid: seam_solver.boundary_for(obj) for pid, obj in sources.items()}
    materials = {pid: (charts[pid], direction, fabric)
                 for pid, (direction, fabric) in _fabric_records(doc).items()}
    for pleat in pleats:
        if pleat.piece not in materials and (any(strength>0 for _,_,_,strength in pleat.lines) or pleat.samples):
            # Resolve bend and membrane together for active folds. An unassigned
            # piece uses the existing unit isotropic fabric in this session only.
            neutral=dict(warp_stretch=1.,weft_stretch=1.,warp_bend=1.,weft_bend=1.)
            materials[pleat.piece]=(charts[pleat.piece],(0.,1.),neutral)
    return initial, sew_groups, boundary, paths, materials, bool(darts)


def _make_session(doc, source_objects, initial, token, enabled=(), spacings=None, avatar=None, *, defer_cpu=False):
    setup_start = perf_counter()
    sources = {obj[piece_mesh.PIECE_ID]: obj for obj in source_objects}
    pin_records = doc.get('pins', {})
    charts = _material_charts(sources)
    initial, sew_groups, boundary, paths, materials, has_darts = _sewing_components(
        doc, sources, initial, enabled, spacings, charts)
    pin_bindings, skipped = _pin_bindings(pin_records, charts, initial)
    assembled = perf_counter()
    if avatar is not None and not defer_cpu:
        for pid, (coords, faces) in initial.items():
            avatar.surface.preflight(pid, coords, faces)
        for key, binding in pin_bindings.items():
            position = _pin_sample(initial, binding)
            distance = avatar.surface.distance(position)
            shortfall = avatar.surface.clearance - distance
            if shortfall > 1e-6:
                name = pin_records[key]['name']
                raise ContactError(f'固定点「{name}」距离人台 {distance*1000:.2f} mm，'
                                   f'留距还差 {shortfall*1000:.2f} mm。请挪布、删针或调小留距。',
                                   binding[0], position)
    if not sew_groups:
        sew_groups = tuple(seam_solver._groups(initial, (), ()))
    checked = perf_counter()
    solver_seconds = 0.
    pins_by_piece = defaultdict(dict)
    for pin_id, (pid, vertices, weights) in pin_bindings.items():
        pins_by_piece[pid][pin_id] = vertices, weights
    owner = uuid4().hex
    try:
        private = bpy.data.scenes.new(_NAME)
        private[_OWNER] = owner
        private.render.fps = FPS
        private.render.fps_base = 1.0
        limit = bpy.types.PointCache.bl_rna.properties['frame_end'].hard_max
        private.frame_start = 1
        private.frame_end = limit
        private.use_gravity = True
        private.gravity = (0.0, 0.0, -9.81)
        colliders = _ground(private, owner, initial)
        objects = {}
        groups = []
        solvers, solver_substeps, native = {}, {}, {}
        pinned_pieces = set()
        for group in sew_groups:
            name = '、'.join(doc['pieces'][pid]['name'] for pid, _, _ in group.pieces)
            obj = _object(private.collection, owner, f'{_NAME} · {name}', group.points, group.triangles, group.stitches)
            group_pins = {pin_id: (tuple(offset + vertex for vertex in vertices), weights)
                          for pid, offset, _ in group.pieces
                          for pin_id, (vertices, weights) in pins_by_piece[pid].items()}
            if group_pins:
                pinned_pieces.update(pid for pid,offset,count in group.pieces)
            group_materials = {pid: materials[pid] for pid, _, _ in group.pieces if pid in materials}
            solver_start = perf_counter()
            if group.pleats or group.has_sewing or group.fasteners or group_pins or group_materials or avatar is not None:
                factory = partial(seam_physics.Solver,group,group_pins,avatar.surface if avatar is not None else None,
                                  materials=group_materials,material_charts=charts)
                if defer_cpu:
                    from .gpu_playback import PlaybackMirror
                    solvers[obj] = PlaybackMirror(factory,group.points)
                else:
                    solvers[obj] = factory()
            else:
                from .grab_constraints import NativeCloth
                _cloth_modifier(obj, colliders, limit)
                native[obj] = solvers[obj] = NativeCloth(group.points)
            solver_seconds += perf_counter()-solver_start
            if (group.has_sewing or group.fasteners) and group_pins and len(group_materials) < len(group.pieces):
                spacing = min(spacings[pid] for pid, _, _ in group.pieces)
                # A pin keeps part of the fine sewn mesh fixed as the
                # rest falls. Resolve that motion in smaller time steps.
                spacing = max(spacing, piece_mesh.FINE_SPACING_MM / 2)
                solver_substeps[obj] = max(4, math.ceil(8 * piece_mesh.FINE_SPACING_MM / spacing))
            for pid, _, _ in group.pieces:
                objects[pid] = obj
            groups.append((obj, group))
        supported = pinned_pieces if defer_cpu else _supported_pieces(groups, solvers) if pin_bindings else ()
        trust = seam_assembly.Trust(initial, sew_groups, supported) if enabled or has_darts else None
        run = _Session(owner, private, objects, token, initial, groups=tuple(groups), document=doc,
                       boundary=boundary, seam_paths=paths, solvers=solvers, native=native, solver_substeps=solver_substeps,
                       trust=trust, material_charts=charts,
                       pin_bindings=pin_bindings, skipped_pins=skipped, avatar=avatar)
        run.surfaces = _evaluate(run, 1)
        run.fastener_structure = fastener_physics.structure(doc)
        if not defer_cpu:
            run.fasteners = {key: link for solver in solvers.values()
                             for key, link in getattr(solver, 'fasteners', {}).items()}
        run.fastener_document = doc
        run.pin_targets = {key: _pin_sample(run.surfaces, binding) for key, binding in pin_bindings.items()}
        from .panel_contacts import Contacts
        run.layer_levels = _validated_levels(doc.get('panel_layers', {}), run.surfaces)
        run.layer_contacts = Contacts(run)
        run.prepare_s = dict(sewing_and_pins=assembled-setup_start,avatar_preflight=checked-assembled,
                             cpu_solver_setup=solver_seconds,private_scene_total=perf_counter()-setup_start)
        return run
    except Exception:
        _dispose(owner)
        raise


def start(scene, *, engine='gpu'):
    """Start at confirmed placements and replace a prior preview only after success."""
    from . import worn_grab

    started = perf_counter()
    if not scene or is_private_scene(scene):
        raise LiveClothError('请先切回服装打板所在场景。')
    if worn_grab.active(scene):
        raise LiveClothError('请先保存或取消当前已穿拉布。')
    doc = api.view(scene)
    if doc.get('zippers') and engine != 'gpu':
        raise LiveClothError('当前纸样含拉链，请使用 NeDO GPU 试衣检查开合。', code='ZIPPER')
    from . import gpu_playback
    if engine not in ('gpu','cpu_reference'):
        raise ValueError('未知的布料预览求解器')
    if engine == 'gpu':
        gpu_playback.require(scene,doc)
    _avatar_issues.pop(scene.session_uid, None)
    _preflight(doc)
    enabled = tuple(seam for seam in doc.get('seams', {}).values() if seam.get('enabled'))
    for seam in enabled:
        if not seam.get('valid'):
            raise LiveClothError(f"配缝 {seam['name']}：{seam['message']}", code='SEAM')
        try:
            seam_solver.pairing(doc, seam['id'])
        except seam_solver.SeamSolverError as exc:
            raise LiveClothError(f'{_notch_detail(seam["name"], exc)}。', code='NOTCH_PLAN',
                                 seam_ids=(seam['id'],)) from exc
    try:
        try:
            avatar = avatar_reference.capture(scene)
        except (ValueError, RuntimeError, TypeError, ArithmeticError, ReferenceError) as error:
            raise _avatar_error(scene, 'AVATAR_REFERENCE', str(error)) from error
        from . import worked_passage
        worked = worked_passage.connected(doc)
        if worked:
            worked_passage.check_placements(scene, doc, worked, doc['pieces'], avatar)
        source_objects = api.prepare_for_simulation(scene, tuple(doc['pieces']), actor='ui')
        initial = _source_geometry(doc, source_objects)
        spacings = {pid: record['spacing'] for pid, record in piece_mesh._records(scene).items()}
        run = _make_session(doc, source_objects, initial, input_token(scene), enabled, spacings, avatar,
                            defer_cpu=engine=='gpu')
        from . import craft_state
        run.frozen.update(pid for pid in doc.get('pieces', {}) if craft_state.piece_state(doc, pid)['frozen'])
    except ContactError as error:
        raise _avatar_error(scene, 'AVATAR_START', str(error), error.piece_id, error.world) from error
    except LiveClothError:
        raise
    except seam_solver.SeamSolverError as exc:
        raise LiveClothError(f'无法开始配缝求解：{exc}', code='SEAM') from exc
    except (ValueError, RuntimeError, TypeError, ArithmeticError, ReferenceError) as exc:
        raise LiveClothError(f'无法开始布料预览：{exc}', code='SOLVER') from exc
    prior = _session(scene)
    from . import gpu_playback
    configured = perf_counter()
    try:
        gpu_playback.configure(scene,run,legacy=engine=='cpu_reference')
    except BaseException:
        _dispose(run.owner)
        raise
    gpu_playback.close(scene)
    run.prepare_s.update(before_private_scene=configured-started-run.prepare_s['private_scene_total'],
                         gpu_configuration=perf_counter()-configured, total=perf_counter()-started)
    run.playback_start_clock = started
    _sessions[scene.as_pointer()] = run
    if prior is not None:
        _dispose(prior.owner)
    if doc.get('fasteners'):
        from . import fastener_objects
        fastener_objects.sync(scene, doc, pose_only=True)
    return RUNNING


def avatar_issue(scene):
    issue = _avatar_issues.get(scene.session_uid)
    return dict(issue) if issue else None


def motion_issue(run, pid, motion, attempted):
    node = motion['node']
    name = run.document['pieces'][pid]['name']
    message = (f'F{attempted}「{name}」单帧急跳，已保留 F{attempted-1}。'
               f'布点 #{node} 水平移动 {motion["horizontal_mm"]:.2f} mm，'
               f'竖向 {motion["vertical_mm"]:.2f} mm，超出运动限值 {motion["excess_mm"]:.2f} mm。')
    world = tuple(map(float, run.surfaces[pid][0][node]))
    paper = tuple(map(float, run.material_charts[pid][node])) if pid in run.material_charts else None
    return dict(code='SEAM_UNSTABLE', message=message, piece_id=pid, world=world, paper_mm=paper, motion=motion)


def distortion_issue(run, pid, areas, attempted):
    """Pair the rejected trial's measurements with the last published mesh."""
    points, faces = run.surfaces[pid]
    face = areas['face']
    vertices = faces[face]
    def center(coords, dimensions):
        return tuple(sum(float(coords[index][axis]) for index in vertices) / 3.
                     for axis in range(dimensions))
    paper = center(run.material_charts[pid], 2)
    world = center(points, 3)
    name = run.document['pieces'][pid]['name']
    trigger = areas.get('trigger')
    details = ''
    if trigger:
        kind = trigger['quantity']
        label, unit = ('面积', 'mm²') if kind == 'area' else (f'边 {kind}', 'mm')
        bound = '下限' if trigger['side'] == 'min' else '上限'
        before, after = trigger['reference'], trigger['attempted']
        scale = f'{after/before:.3f} 倍' if before else '初值为零'
        details = (f'触线{label}：{before:.3f} → {after:.3f} {unit}，'
                   f'{scale}（{bound} {trigger["limit_ratio"]:.2f} 倍）。\n')
    message = (f'F{attempted} 裁片「{name}」局部过伸或压缩。\n'
               f'红圈在可信 F{attempted-1} 代表面 #{face}（从 0 起），纸样 ({paper[0]:.2f}, {paper[1]:.2f}) mm。\n'
               f'{details}该面面积：初摆 {areas["reference_mm2"]:.3f} → 拒步 {areas["attempted_mm2"]:.3f} mm²。\n'
               f'{areas["bad_faces"]} 个超限面计入 {areas["counted_mm2"]:.3f} mm²，限值 {areas["limit_mm2"]:.3f} mm²。')
    return dict(code='SEAM_UNSTABLE', message=message, piece_id=pid, world=world, paper_mm=paper,
                distortion=areas)


def material_edited(scene):
    """Keep the displayed geometry until the user explicitly starts a fresh solve."""
    from . import grain
    run = _session(scene)
    if run is None:
        return
    old, new = run.document, api.view(scene)
    run.material_changes = tuple(pid for pid in new['pieces'] if grain.material_key(old, pid) != grain.material_key(new, pid))
    if run.material_changes:
        run.state = PAUSED


def material_issue(scene):
    run = _session(scene)
    if run is None or not run.material_changes:
        return None
    pieces = api.view(scene)['pieces']
    names = '、'.join(pieces[pid]['name'] for pid in run.material_changes)
    return dict(code='MATERIAL_CHANGED', piece_ids=list(run.material_changes),
                message=f'裁向或面料已变：{names}。当前显示上轮布面，请从原摆位重算。')


def require_material_unchanged(scene):
    issue = material_issue(scene)
    if issue:
        raise LiveClothError(issue['message'], code=issue['code'])


def _avatar_error(scene, code, message, piece_id=None, world=None):
    if piece_id:
        name = api.view(scene)['pieces'].get(piece_id, {}).get('name', piece_id)
        message = f'裁片「{name}」：{message}'
    _avatar_issues[scene.session_uid] = dict(code=code, message=message, piece_id=piece_id, world=world)
    return LiveClothError(message, code=code)


def require_avatar_unchanged(scene):
    run = _session(scene)
    if run is None:
        return
    if run.blocked and run.blocked.code == 'AVATAR_CHANGED':
        raise run.blocked
    try:
        motion=getattr(run,'animated_tryon',None)
        same = motion.authoring_reference_matches(scene,run.avatar) if motion else avatar_reference.unchanged(scene,run.avatar)
    except (ValueError, ReferenceError, RuntimeError):
        same = False
    if not same:
        run.state = PAUSED
        run.blocked = _avatar_error(scene, 'AVATAR_CHANGED', '人台或碰撞设置已变，布面停在上轮。请从原摆位重算。')
        raise run.blocked


def _checked_surfaces(run, following, *, supported_travel=None):
    updated = _evaluate(run, following)
    for pin_id, target in run.pin_targets.items():
        if pin_id not in run.released_pins and math.dist(target, _pin_sample(updated, run.pin_bindings[pin_id])) > .000005:
            name = run.document['pins'][pin_id]['name']
            raise ValueError(f'固定点「{name}」偏离本轮起始位置。')
    if run.trust:
        supported = _supported_pieces(run.groups, run.solvers) if run.pin_bindings else ()
        run.trust.verify(updated, run.surfaces, run.document, anchored=supported, release_motion=run.release_motion, supported_travel=supported_travel)
    return updated


def _advance_avatar(run, following):
    if not run.frozen:
        return _advance_components(run, following)
    # Frozen-obstacle CCD can take over a native sheet before component
    # integration. Keep its modifier and original solver until the frame commits.
    original = {obj:solver for obj,solver in run.native.items() if run.solvers[obj] is solver}
    try:
        _promote_native_at_contact(run, following)
        return _advance_components(run, following)
    except (ValueError,RuntimeError,TypeError,ArithmeticError,ReferenceError):
        run.solvers.update(original)
        raise


def _advance_components(run, following):
    checkpoints = {obj:(s,s.checkpoint()) for obj,s in run.solvers.items()}
    steps = {obj:min(16,run.solver_substeps.get(obj,4)) for obj in run.solvers}
    groups = dict(run.groups)
    native = [obj for obj,s in run.native.items() if run.solvers[obj] is s]
    native_future = {}
    if native:
        import numpy as np
        with bpy.context.temp_override(scene=run.scene,view_layer=run.scene.view_layers[0]):
            run.scene.frame_set(following)
            graph = bpy.context.evaluated_depsgraph_get()
            native_future = {obj:np.asarray(_coordinates(obj.evaluated_get(graph).data)) for obj in native}
    contacts = run.layer_contacts
    components = contacts.components(run,FPS,native_future)
    pending = list(components)
    transfers = {}

    def restore(objects):
        for obj in objects:
            solver,saved = checkpoints[obj]
            run.solvers[obj] = solver
            solver.restore(saved)

    def refine(objects, failed):
        substeps = max(steps[obj] for obj in objects)
        if substeps >= 16:
            return False
        restore(objects)
        for obj in (set(objects) & failed or objects):
            steps[obj] = min(16,2*substeps)
        return True

    try:
        while True:
            for members,coupled in pending:
                while True:
                    future = {obj:native_future[obj] for obj in members if obj in native_future}
                    try:
                        changed = contacts.advance_component(run,members,coupled,FPS,steps,future,
                                                             lambda o:_promote_native(run,o,groups[o]))
                        transfers[members[0]] = changed
                        break
                    except (ContactError,seam_assembly.AssemblyError) as error:
                        failed = {run.objects.get(getattr(error,'piece_id',None))}
                        seams = set(getattr(error,'seam_ids',()))
                        failed.update(obj for obj in members if any(lane.seam_id in seams for lane in groups[obj].lanes))
                        if not refine(members,failed):
                            raise
            for obj,solver in run.solvers.items():
                if obj not in run.native:
                    _set_points(obj,solver.x)
            try:
                updated = _checked_surfaces(run,following)
            except seam_assembly.AssemblyError as error:
                seams = set(error.seam_ids)
                failed = {obj for obj,group in run.groups if any(lane.seam_id in seams for lane in group.lanes)}
                pending = [(members,coupled) for members,coupled in components if failed.intersection(members)]
                if not pending or not all(refine(members,failed) for members,_ in pending):
                    raise
                _rollback_frame(run)
                continue
            contacts.last = dict(groups=sum(coupled for _,coupled in components),
                                 affected=len(set().union(*transfers.values())))
            return updated
    except (ValueError,RuntimeError,TypeError,ArithmeticError,ReferenceError):
        restore(checkpoints)
        raise


def _require_notches_unchanged(scene, run):
    current = api.view(scene)
    if current is run.document:
        return
    old_token, current_token = _notch_token(run.document), _notch_token(current)
    if old_token == current_token:
        return
    seams, plans = current.get('seams', {}), current.get('notch_plans', {})
    changed = tuple(sorted(sid for sid in old_token.keys() | current_token.keys()
                           if old_token.get(sid) != current_token.get(sid)))
    details = []
    for sid in changed:
        name = seams.get(sid, run.document.get('seams', {}).get(sid, {})).get('name', sid)
        reason = plans.get(sid, {}).get('message') or '剪口对应或分段已变'
        details.append(_notch_detail(name, reason))
    run.state = PAUSED
    raise LiveClothError(f'{"；".join(details)}。请核对剪口后从原摆位重新开始。', code='NOTCH_PLAN',
                         seam_ids=changed)


def validate_fastener_sync(scene, document):
    """Check a proposed latch change without mutating the live session."""
    run = _session(scene)
    if run is None:
        return
    rows = document.get('fastener_pairs', {})
    if fastener_physics.structure(document) != run.fastener_structure or rows.keys() != run.fasteners.keys():
        raise LiveClothError('扣件或材料坐标已改变，请从已确认摆位重新开始试衣。', code='FASTENER_STRUCTURE')
    if any(type(row.get('closed')) is not bool for row in rows.values()):
        raise LiveClothError('扣合状态必须是明确的开或合。', code='FASTENER_STATE')
    if run.grab_solver is not None and any(run.fasteners[key].closed != row['closed'] for key, row in rows.items()):
        raise LiveClothError('请先结束或取消抓布，再切换扣合。', code='FASTENER_GRAB')


def sync_fastener_pairs(scene, document):
    """Apply all latches in place, preserving the solved frame, velocities and folds."""
    run = _session(scene)
    if run is None:
        return
    validate_fastener_sync(scene, document)
    for key, row in document.get('fastener_pairs', {}).items():
        run.fasteners[key].closed = row['closed']
    run.fastener_document = document


def _require_fasteners_current(scene, run):
    current = api.view(scene)
    if current is run.fastener_document:
        return
    try:
        sync_fastener_pairs(scene, current)
    except LiveClothError:
        run.state = PAUSED
        raise


def _advance_frame(run, following):
    from . import live_handoff

    if not getattr(run, 'using_ground_solver', False):
        if live_handoff.reason(run) is None:
            if getattr(run, 'material_handoff', None) is None:
                live_handoff.attach(run)
            try:
                return live_handoff.advance(run, following)
            except live_handoff.GroundContactRequired:
                # The proposed frame was rolled back. Continue from the same
                # positions and velocities with the solver that owns the floor.
                run.using_ground_solver = True
        run.material_handoff = None

    if (run.avatar or run.fasteners or run.grab_solver is not None or run.frozen or len(run.groups) > 1
            or (run.layer_enabled and run.layer_levels)):
        return _advance_avatar(run, following)
    for obj, solver in run.solvers.items():
        if solver is not run.native.get(obj):
            coords = solver.advance(FPS, run.solver_substeps.get(obj, 4))
            if obj not in run.native:
                _set_points(obj, coords)
    return _checked_surfaces(run, following)


def step(scene):
    """Solve and publish one consecutive private frame while running."""
    run = _session(scene)
    if run is None or run.state != RUNNING:
        return run.state if run else IDLE
    _discard_proposal(scene)
    _require_notches_unchanged(scene, run)
    _require_fasteners_current(scene, run)
    require_avatar_unchanged(scene)
    following = run.frame + 1
    if following > run.scene.frame_end:
        run.state = PAUSED
        raise LiveClothError('已到 Blender 原生缓存的帧上限，复位后可重新开始。', code='FRAME_LIMIT')
    if getattr(run,'gpu_playback',False):
        from . import gpu_playback
        try:
            gpu_playback.step(scene)
        except (ValueError, RuntimeError, OSError) as exc:
            if run.frame==1 and not hasattr(run,'gpu_first_frame'):
                reset(scene)
            else:
                run.state = PAUSED
            raise LiveClothError(str(exc),code='GPU') from exc
        return run.state
    # Includes mutable contact order, latch targets and the branch owning the
    # ground. A visible mesh alone cannot reproduce the step after a refusal.
    from . import saved_components
    history = None
    if not run.native:
        history = saved_components.capture_grab_history(run)
        solvers = [(solver, solver.checkpoint()) for solver in run.solvers.values()]
        material = getattr(run, 'material_handoff', None)
        ground = getattr(run, 'using_ground_solver', False)
    try:
        if getattr(run, "animated_tryon", None) is not None:
            updated = run.animated_tryon.advance(scene, run, following)
        else:
            updated = _advance_frame(run, following)
    except (ValueError, RuntimeError, TypeError, ArithmeticError, ReferenceError) as exc:
        run.state = PAUSED
        if isinstance(exc, ContactError):
            run.blocked = _avatar_error(scene, 'AVATAR_CROSSING', str(exc), exc.piece_id, exc.world)
        elif isinstance(exc, seam_assembly.AssemblyError):
            message = str(exc)
            if exc.material_issue is not None:
                pid, areas = exc.material_issue
                issue = distortion_issue(run, pid, areas, following)
                _avatar_issues[scene.session_uid] = issue
                message = issue['message']
            elif exc.motion_issue is not None:
                pid, motion = exc.motion_issue
                issue = motion_issue(run, pid, motion, following)
                _avatar_issues[scene.session_uid] = issue
                message = issue['message']
            run.blocked = LiveClothError(message, code='SEAM_UNSTABLE', seam_ids=exc.seam_ids)
        else:
            run.blocked = LiveClothError(f'布料预览在第 {following} 帧暂停：{exc}', code='SOLVER')
        if history is not None:
            for solver, state_before in solvers:
                solver.restore(state_before)
            saved_components.restore_grab_history(run, history)
            run.material_handoff = material
            run.using_ground_solver = ground
            run.blocked.retry_frame = following
        _rollback_frame(run)
        raise run.blocked from exc
    for obj, group in run.groups:
        if obj in run.native and run.solvers[obj] is run.native[obj]:
            pid = group.pieces[0][0]
            run.native[obj].publish(updated[pid][0], FPS)
    run.surfaces, run.frame = updated, following
    run.release_motion.clear()
    if run.document.get('fasteners'):
        from . import fastener_objects
        fastener_objects.sync(scene, pose_only=True)
    motion = getattr(run, 'animated_tryon', None)
    if motion is not None and motion.frame == motion.end:
        run.state = PAUSED
        return PAUSED
    return RUNNING


def pause(scene):
    run = _session(scene)
    if run is None:
        return IDLE
    _discard_proposal(scene)
    run.state = PAUSED
    return PAUSED


def motion_finished(scene):
    motion = getattr(_session(scene), 'animated_tryon', None)
    return motion is not None and motion.frame >= motion.end


def retry_frame(scene):
    """The exact rejected step that can be tried again from its committed state."""
    run = _session(scene)
    if run is not None and run.state == PAUSED and run.blocked is not None:
        if run.blocked.retry_frame == run.frame + 1:
            return run.blocked.retry_frame
    return None


def resume(scene, *, retry=False):
    run = _session(scene)
    if run is None:
        return IDLE
    require_material_unchanged(scene)
    _require_notches_unchanged(scene, run)
    _require_fasteners_current(scene, run)
    require_avatar_unchanged(scene)
    if run.blocked is not None:
        if not retry or retry_frame(scene) is None:
            raise run.blocked
        from . import saved_tryon
        saved_tryon.verified_inputs(scene, run)
    if motion_finished(scene):
        run.state = PAUSED
        return PAUSED
    from . import worked_passage
    doc = api.view(scene)
    try:
        worked_passage.check(doc, worked_passage.connected(doc), run.surfaces, run.material_charts, run.avatar)
    except ValueError as error:
        run.state = PAUSED
        raise LiveClothError(str(error), code='FASTENER_PASSAGE') from error
    if run.blocked is not None:
        run.blocked = None
        _avatar_issues.pop(scene.session_uid, None)
    run.state = RUNNING
    return RUNNING


def reset(scene):
    if scene:
        from . import gpu_playback
        gpu_playback.close(scene)
        _discard_proposal(scene)
        _avatar_issues.pop(scene.session_uid, None)
        avatar_reference._changes.pop(scene.session_uid, None)
    run = _sessions.pop(scene.as_pointer(), None) if scene else None
    if run is not None:
        _dispose(run.owner)
        if run.document.get('fasteners'):
            from . import fastener_objects
            fastener_objects.sync(scene)
    return IDLE


def state(scene):
    run = _session(scene)
    return run.state if run else IDLE


def frame(scene):
    run = _session(scene)
    return run.frame if run else 0


def approaching(scene):
    """Compatibility for callers from older builds that exposed guided placement."""
    return False


def surfaces(scene):
    run = _session(scene)
    return dict(run.surfaces) if run else {}


def material_chart(scene, piece_id):
    """Read the paper-space millimetres indexed by this preview's actual mesh."""
    run = _session(scene)
    return run.material_charts.get(piece_id, ()) if run else ()


def _validated_levels(levels,pieces):
    if not isinstance(levels,dict):
        raise LiveClothError('裁片层次须为片 ID 到整数的映射。',code='PANEL_LAYERS')
    out={}
    for pid,value in levels.items():
        if pid not in pieces or type(value) is not int:
            raise LiveClothError('层次中包含不存在的裁片或非整数层号。',code='PANEL_LAYERS')
        if value:
            out[pid]=value
    return out


def panel_layers(scene):
    run=_session(scene)
    if run:
        return dict(enabled=run.layer_enabled,levels=dict(run.layer_levels))
    doc=api.view(scene)
    return dict(enabled=True,levels=_validated_levels(doc.get('panel_layers',{}),doc['pieces']))


def configure_panel_layers(scene,levels=None,*,enabled=True):
    run=_interaction(scene)
    if run.grab_solver is not None:
        raise LiveClothError('请先松手或取消拉布，再改变试衣层次。',code='GRAB_ACTIVE')
    if type(enabled) is not bool:
        raise LiveClothError('层次辅助状态须为真或假。',code='PANEL_LAYERS')
    values=run.layer_levels if levels is None else _validated_levels(levels,run.surfaces)
    _discard_proposal(scene)
    run.layer_levels,run.layer_enabled=values,enabled
    return panel_layers(scene)


def _interaction(scene):
    run = _session(scene)
    if run is None or run.state not in (RUNNING, PAUSED):
        raise LiveClothError('请先开始试衣，待布面显示后再操作。', code='GRAB_SESSION')
    if run.blocked is not None:
        raise run.blocked
    require_material_unchanged(scene)
    _require_notches_unchanged(scene,run)
    require_avatar_unchanged(scene)
    if inputs_changed(scene):
        raise LiveClothError('裁片、网格或缝针已改变，请从已确认摆位重新开始试衣。',code='GRAB_STALE')
    return run


def _piece_solver(run, piece_id):
    for obj,group in run.groups:
        for pid,offset,count in group.pieces:
            if pid==piece_id:
                return run.solvers[obj],group,offset,count
    raise LiveClothError('当前布面中找不到这张裁片。',code='GRAB_PIECE')


def _promote_native(run, obj, group):
    current = run.solvers[obj]
    if current is not run.native.get(obj):
        return current
    solver = seam_physics.Solver(group)
    solver.x = current.x.copy()
    solver.velocity = current.velocity.copy()
    solver.crossing = current.crossing
    run.solvers[obj] = solver
    return solver


def _promote_native_at_contact(run, following):
    """Unaffected native pieces keep their solver until a frozen face interrupts a real step."""
    candidates = [(obj, group) for obj, group in run.groups if obj in run.native
                  and run.solvers[obj] is run.native[obj] and run.native[obj].crossing is not None]
    if not candidates:
        return
    import numpy as np
    view_layer = run.scene.view_layers[0]
    with bpy.context.temp_override(scene=run.scene, view_layer=view_layer):
        run.scene.frame_set(following)
        graph = bpy.context.evaluated_depsgraph_get()
        for obj, group in candidates:
            native = run.native[obj]
            proposed = np.asarray(_coordinates(obj.evaluated_get(graph).data))
            tested = proposed.copy()
            native.crossing.project(native.x, tested, np.ones(len(tested)), skin=1e-6)
            if not np.array_equal(tested, proposed):
                _promote_native(run, obj, group)


def _watch_moving_piece(solver, group, piece_id):
    """Preserve self-contact history for a panel driven by a grab or released from a freeze."""
    from .cloth_crossing import ClothCrossing
    pairs = solver.internal_crossing.pairs if solver.internal_crossing is not None else ()
    if (piece_id, piece_id) in pairs:
        return False
    solver.internal_crossing = ClothCrossing(group, (*pairs, (piece_id, piece_id)))
    if len(group.pieces) > 1 and solver.group_brush_contact is None:
        panel_pairs = [pair for pair in pairs if pair[0] != pair[1]]
        panel_pairs.extend((pid,pid) for pid,_,_ in group.pieces)
        solver.group_brush_contact = ClothCrossing(group, panel_pairs)
    return True


def grab_begin(scene, piece_id, paper_mm, radius_mm=35.0, *, expected_frame=None):
    from .grab_constraints import Grab
    from . import saved_components
    run = _interaction(scene)
    if expected_frame is not None and expected_frame != run.frame:
        raise LiveClothError('点选的布面已换帧，请重新拾取材料位置。',code='GRAB_FRAME')
    if run.grab_solver is not None:
        raise LiveClothError('已有拉布手势，请先松手或取消。',code='GRAB_ACTIVE')
    solver,group,offset,_ = _piece_solver(run,piece_id)
    if piece_id in run.frozen:
        raise LiveClothError('这张裁片已临时冻结，请先解冻再拉。',code='GRAB_FROZEN')
    try:
        brush = Grab(piece_id,paper_mm,radius_mm,run.material_charts[piece_id],
                     run.surfaces[piece_id][1],offset,solver.x)
    except (TypeError,ValueError,OverflowError) as err:
        raise LiveClothError(str(err),code='GRAB_INPUT') from err
    _discard_proposal(scene)
    if getattr(run,'gpu_playback',False):
        run.gpu_grab_checkpoint = (run.frame,run.state,run.surfaces,
            {obj:(s.x.copy(),s.velocity.copy()) for obj,s in run.solvers.items()})
        solver.grab = brush
        run.grab_solver = solver
        return brush.info(solver.x)
    saved = {obj:(s, s.checkpoint(), s.internal_crossing, s.crossing) for obj,s in run.solvers.items()}
    pin_state = {obj:(s.pins.rows,s.pins.clusters,s.pins.floor) for obj,s in run.solvers.items() if s.pins}
    handoff = getattr(run, 'material_handoff', None)
    material_state = None if handoff is None else (handoff, handoff.model.contacts.copy(),
                                                   handoff.model.lambda_s.copy(), handoff.latest)
    run.grab_checkpoint = (run.frame,run.state,run.surfaces,saved,pin_state,run.released_pins.copy(),
                           run.release_motion.copy(),run.frozen.copy(),avatar_issue(scene),
                           material_state, getattr(run, 'using_ground_solver', False),
                           saved_components.capture_grab_history(run))
    obj = run.objects[piece_id]
    solver = _promote_native(run, obj, group)
    if _watch_moving_piece(solver, group, piece_id):
        _apply_frozen(run, only=obj)
    run.grab_solver = solver
    solver.grab = brush
    return brush.info(solver.x)


def grab_info(scene):
    run = _session(scene)
    solver = run.grab_solver if run else None
    return solver.grab.info(solver.x) if solver is not None else None


def _active_grab(run):
    if run is None or run.grab_solver is None:
        raise LiveClothError('当前没有已抓住的材料点。',code='GRAB_INACTIVE')
    return run.grab_solver


def grab_update(scene,target_world):
    from .grab_constraints import vector
    solver = _active_grab(_interaction(scene))
    try:
        solver.grab.target = vector(target_world,3,'拉布的世界坐标').copy()
    except ValueError as err:
        raise LiveClothError(str(err),code='GRAB_INPUT') from err
    return solver.grab.info(solver.x)


def _end_grab(run):
    info = run.grab_solver.grab.info(run.grab_solver.x)
    run.grab_solver.grab = None
    run.grab_solver = None
    run.grab_checkpoint = None
    run.gpu_grab_checkpoint = None
    return info


def grab_release(scene):
    run = _session(scene)
    _active_grab(run)
    _discard_proposal(scene)
    return _end_grab(run)


def _apply_frozen(run, only=None):
    from .grab_constraints import FrozenContacts
    frozen_surfaces = {}
    for pid in run.frozen:
        solver, _, offset, count = _piece_solver(run, pid)
        frozen_surfaces[pid] = (solver.x[offset:offset + count].copy(), run.surfaces[pid][1])
    for obj, group in run.groups:
        if only is not None and obj != only:
            continue
        solver = run.solvers[obj]
        local = {pid for pid, _, _ in group.pieces}
        ids = [v for pid, offset, count in group.pieces if pid in run.frozen
               for v in range(offset, offset + count)]
        if ids:
            solver = _promote_native(run, obj, group)
        if solver is not run.native.get(obj):
            solver.freeze_vertices(ids)
        others = {pid: surface for pid, surface in frozen_surfaces.items() if pid not in local}
        mobile = local - run.frozen
        internal = solver.internal_crossing
        if (internal is not None and getattr(solver,'group_brush_contact',None) is not None
                and any(a == b for a,b in internal.pairs)):
            internal = solver.group_brush_contact
        solver.crossing = (FrozenContacts(group, mobile, others, internal)
                           if others and mobile else solver.internal_crossing)


def freeze_piece(scene,piece_id,frozen=True):
    run = _interaction(scene)
    if not isinstance(frozen,bool):
        raise LiveClothError('冻结状态须为真或假。',code='GRAB_INPUT')
    if frozen and run.grab_solver is not None and run.grab_solver.grab.piece_id==piece_id:
        raise LiveClothError('请先松开正在拉动的裁片，再冻结它。',code='GRAB_ACTIVE')
    if (piece_id in run.frozen)!=frozen:
        _discard_proposal(scene)
        if frozen:
            run.frozen.add(piece_id)
        else:
            if not getattr(run,'gpu_playback',False):
                solver,group,_,_ = _piece_solver(run,piece_id)
                _watch_moving_piece(solver, group, piece_id)
            run.frozen.remove(piece_id)
        if not getattr(run,'gpu_playback',False):
            _apply_frozen(run)
    return frozen_pieces(scene)


def frozen_pieces(scene):
    run = _session(scene)
    if run:
        return tuple(sorted(run.frozen))
    from . import craft_state
    doc = api.view(scene)
    return tuple(sorted(pid for pid in doc.get('pieces', {}) if craft_state.piece_state(doc, pid)['frozen']))


def snapshot_to_placement(scene):
    """Commit current live or arranged 3D cloth coordinates into joint placement authority for shape-preserving remesh."""
    import numpy as np
    from . import joint_arrangement_ui as joint

    doc = api.view(scene)
    names = sorted(doc['pieces'])
    if not names:
        raise ValueError('当前场景没有可保存布形的裁片。')
    run = _session(scene)
    if run is not None and run.state in (RUNNING, PAUSED):
        if run.grab_solver is not None:
            grab_release(scene)
        coords_list = []
        tris_list = []
        rest_list = []
        counts = []
        offset = 0
        for pid in names:
            pts, tris = run.surfaces[pid]
            pts_arr = np.asarray(pts, dtype=float)
            tris_arr = np.asarray(tris, dtype=np.int32) + offset
            chart_arr = np.asarray(run.material_charts[pid], dtype=float) * 0.001
            coords_list.append(pts_arr)
            tris_list.append(tris_arr)
            rest_list.append(chart_arr)
            counts.append(len(pts_arr))
            offset += len(pts_arr)
        data = {
            'piece_names': np.asarray(names),
            'piece_id': np.repeat(np.arange(len(names), dtype=np.int32), counts),
            'rest_xy_m': np.concatenate(rest_list),
            'tri': np.concatenate(tris_list),
            'x0_m': np.concatenate(coords_list),
        }
        reset(scene)
        joint._store_committed(scene, data)
        return len(names)

    # Idle scene: snapshot current managed piece mesh world coordinates directly
    objects = api.prepare_for_simulation(scene, names, actor='ui', push_undo=False)
    sources = {obj[piece_mesh.PIECE_ID]: obj for obj in objects}
    initial = _source_geometry(doc, objects)
    charts = _material_charts(sources)
    counts = [len(initial[p][0]) for p in names]
    offsets = dict(zip(names, np.cumsum([0] + counts[:-1]).tolist()))
    data = {
        'piece_names': np.asarray(names),
        'piece_id': np.repeat(np.arange(len(names), dtype=np.int32), counts),
        'rest_xy_m': np.concatenate([np.asarray(charts[p], dtype=float) * 0.001 for p in names]),
        'tri': np.concatenate([np.asarray(initial[p][1], dtype=np.int32) + offsets[p] for p in names]),
        'x0_m': np.concatenate([np.asarray(initial[p][0], dtype=float) for p in names]),
    }
    joint._store_committed(scene, data)
    return len(names)


def grab_cancel(scene):
    from . import saved_components
    run = _session(scene)
    _active_grab(run)
    _discard_proposal(scene)
    if getattr(run,'gpu_playback',False):
        run.frame,run.state,run.surfaces,cache = run.gpu_grab_checkpoint
        for obj,(q,v) in cache.items():
            run.solvers[obj].x,run.solvers[obj].velocity = q,v
        _restore_constraint_meshes(run)
        return _end_grab(run)
    (frame,state,surfaces,saved,pins,released,motion,frozen,issue,
     material_state, run.using_ground_solver, contact_history) = run.grab_checkpoint
    for obj,(s,checkpoint,internal,crossing) in saved.items():
        run.solvers[obj] = s
        s.restore(checkpoint)
        s.internal_crossing = internal
        if obj in pins:
            s.pins.rows,s.pins.clusters,s.pins.floor = pins[obj]
    run.frame,run.surfaces,run.released_pins,run.release_motion,run.frozen = frame,surfaces,released,motion,frozen
    run.material_handoff = None
    if material_state is not None:
        handoff, contacts, reactions, last = material_state
        handoff.model.contacts, handoff.model.lambda_s = contacts, reactions
        handoff.committed_frame, handoff.latest, handoff.failure = frame, last, None
        run.material_handoff = handoff
    _apply_frozen(run)
    for obj,(s,checkpoint,internal,crossing) in saved.items():
        s.crossing = crossing
    saved_components.restore_grab_history(run, contact_history)
    _restore_constraint_meshes(run)
    _evaluate(run,frame)
    info = _end_grab(run)
    if run.blocked is None or run.blocked.code!='AVATAR_CHANGED':
        run.blocked = None
        _avatar_issues.pop(scene.session_uid,None)
        if issue:
            _avatar_issues[scene.session_uid] = issue
    run.state = PAUSED if run.blocked or run.material_changes or inputs_changed(scene) else state
    if run.document.get('fasteners'):
        from . import fastener_objects
        fastener_objects.sync(scene, pose_only=True)
    return info


def pin_position(scene, pin_id):
    """Read the bound material point in world metres, even after its release."""
    run = _session(scene)
    binding = run.pin_bindings.get(pin_id) if run else None
    return _pin_sample(run.surfaces, binding) if binding is not None else None


def skipped_pins(scene):
    """Return the reasons saved points were skipped by the current preview."""
    run = _session(scene)
    return dict(run.skipped_pins) if run else {}


def released_pins(scene):
    """Return the IDs released during the current preview."""
    run = _session(scene)
    return set(run.released_pins) if run else set()


def release_pins(scene, ids=None):
    """Unlock paused point constraints without replacing the frame or velocity."""
    run = _session(scene)
    if run is None or run.state != PAUSED:
        raise LiveClothError('请先暂停布料预览，再释放固定点。', code='PIN_STATE')
    targets = set(run.pin_bindings) if ids is None else {ids} if isinstance(ids, str) else set(ids)
    released = set()
    for obj, group in run.groups:
        solver = run.solvers.get(obj)
        if solver is None or solver.pins is None:
            continue
        unlocked = solver.pins.release(targets)
        released.update(unlocked)
        if unlocked and not solver.pins.rows and group.has_sewing:
            for pid, offset, count in group.pieces:
                run.release_motion[pid] = solver.velocity[offset:offset + count].copy()
    run.released_pins.update(released)
    return released


def _sample(run, path, fraction):
    coords, _ = run.surfaces[path.piece_id]
    key = path, fraction
    binding = run.bindings.get(key)
    if binding is None:
        binding = seam_solver.bind_path(path, fraction, run.boundary[path.piece_id])
        run.bindings[key] = binding
    return seam_solver.sample_binding(binding, coords)


def side_point(scene, side, fraction):
    """World metres at a directed side fraction on the real simulated boundary."""
    run = _session(scene)
    if run is None:
        return None
    try:
        key = piece_mesh._json(side)
        if key not in run.lookup:
            run.lookup[key] = seam_solver.side_path(run.document, side)
        return _sample(run, run.lookup[key], fraction)
    except (ValueError, KeyError, TypeError):
        return None


def seam_point(scene, seam_id, side, fraction):
    """World metres at an arc-length fraction of the requested side."""
    run = _session(scene)
    paths = run.seam_paths.get(seam_id) if run else None
    if paths is None:
        return None
    return _sample(run, paths[side], fraction)


def seam_gaps_mm(scene, seam_id, fractions=tuple(index / 20 for index in range(21))):
    """Measure world-space gaps along A and the paired stations on B."""
    run = _session(scene)
    paths = run.seam_paths.get(seam_id) if run else None
    if paths is None:
        return ()
    stations = paths.get('stations')
    if not stations:
        return tuple(math.dist(_sample(run, paths['a'], f), _sample(run, paths['b'], f)) * 1000 for f in fractions)
    return tuple(math.dist(_sample(run, paths['a'], f),
                           _sample(run, paths['b'], seam_solver.mapped_fraction(stations, f))) * 1000
                 for f in fractions)


@persistent
def _clear_pre(*_):
    discard_all()


@persistent
def _clear_post(*_):
    discard_all()


_HOOKS = ((bpy.app.handlers.depsgraph_update_post, avatar_reference.geometry_changed),
          (bpy.app.handlers.save_pre, _clear_pre), (bpy.app.handlers.load_pre, _clear_pre),
          (bpy.app.handlers.undo_pre, _clear_pre), (bpy.app.handlers.redo_pre, _clear_pre),
          (bpy.app.handlers.load_post, _clear_post), (bpy.app.handlers.undo_post, _clear_post),
          (bpy.app.handlers.redo_post, _clear_post))


def register():
    discard_all()
    for hooks, callback in _HOOKS:
        if callback not in hooks:
            hooks.append(callback)


def unregister():
    for hooks, callback in _HOOKS:
        if callback in hooks:
            hooks.remove(callback)
    discard_all()
