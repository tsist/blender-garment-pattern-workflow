"""Blender canvas and panel interactions for independent linked mirror pieces."""

from copy import deepcopy
from dataclasses import dataclass, field
from math import ceil, degrees, hypot, radians
import re
from uuid import uuid4

import bpy
import gpu
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, CollectionProperty, FloatProperty, FloatVectorProperty, PointerProperty, StringProperty
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Euler, Quaternion, Vector

from . import api, geometry, layout_snap, live_cloth, placement, placement_view, snapping, workspace


CREATE = 'MIRROR_BEGIN'
CREATE_SEWN = 'MIRROR_BEGIN_SEWN'
_CYAN = (.35, 1., .89, 1.)
_INK = (1., .76, .36, 1.)
_GHOST_INK = (.72, 1., .92, .92)
_ISSUE = (1., .39, .34, 1.)
_GAP_CANDIDATE = (.37, .76, 1., .88)
_drafts = {}
_conflicts = {}
_edits = {}
_shader = None


@dataclass
class Draft:
    source: str
    target: str
    pair: str
    revision: int
    base_normal: tuple
    old_lock: bool
    anchor: tuple
    initial_layout: tuple
    document: dict | None = None
    shape: object = None
    gesture: object = None
    aim: object = None
    mode: str = 'LAYOUT'
    gap_edges: list = field(default_factory=list)
    previous_gap: tuple = ()
    gap_sign: float = 1.
    gap_preview_first: bool = False
    hover_edge: tuple | None = None
    manipulation: tuple | None = None
    before_plane: str = 'LAYOUT'
    options_open: bool = False
    options_role: str = '2D'
    shelf_was_visible: bool = False
    paper_shelf_was_visible: bool = False
    shelf_touched: bool = False
    plane_visible: bool = False
    issue: str = ''
    cycle: int = 0
    projected: dict = field(default_factory=dict)
    material: tuple | None = None
    surface: object = None
    seam_options: dict = field(default_factory=dict)


def _key(scene):
    return scene.session_uid


def current(context):
    return _drafts.get(_key(context.scene)) if context.scene else None


def pair_for(document, piece):
    for identifier, row in document.get('mirror_pairs', {}).items():
        if piece == row['source']:
            return identifier, row['target']
        if piece == row['target']:
            return identifier, row['source']
    return None


def _redraw(context):
    from . import canvas

    canvas.redraw(context)


def _normal(draft, settings):
    return Euler(tuple(radians(v) for v in settings.angles_deg), 'XYZ').to_matrix() @ Vector(draft.base_normal)


def _request(context, draft):
    settings = context.scene.gpw_mirror
    return dict(op='create', pair=draft.pair, source=draft.source, target=draft.target,
                expected_revision=draft.revision, name=settings.name.strip(),
                layout_mm=list(settings.layout_mm),
                plane=dict(origin=list(settings.origin_mm), normal=list(_normal(draft, settings))),
                seams=[row.seam for row in settings.seams if row.enabled])


def _refresh(context, draft):
    from . import canvas

    report = api.preview_mirror(context.scene, _request(context, draft), actor='ui')
    draft.document = report['document']
    if draft.shape is None:
        target = draft.document['pieces'][draft.target]
        draft.shape = canvas.Shape(dict(target, layout=(0., 0.)))
    draft.projected.clear()
    draft.issue = ''
    return report


def _seams(context, draft):
    from . import mirror_details, seams

    settings = context.scene.gpw_mirror
    document = draft.document
    candidates = mirror_details.copyable_seams(document, pair_ids=(draft.pair,))
    for candidate in candidates:
        row = settings.seams.add()
        row.seam = candidate['id']
        shores = [candidate[side] for side in ('a', 'b')]
        draft.seam_options[row.seam] = tuple(
            (shore['piece'], tuple(seams.sample_side(document, shore, i / 20.) for i in range(21)))
            for shore in shores)
        names = [document['pieces'][shore['piece']]['name'] for shore in shores]
        arrows = ['←' if shore.get('reverse') else '→' for shore in shores]
        row.caption = f'{candidate["name"]} · {names[0]} {arrows[0]} / {names[1]} {arrows[1]}'


def can_copy_seams(context, pid):
    document = api.view(context.scene)
    if pid not in document['pieces'] or pair_for(document, pid):
        return False
    for seam in document['seams'].values():
        if not seam['valid']:
            continue
        shores = seam['a']['piece'], seam['b']['piece']
        plan = document['notch_plans'].get(seam['id'])
        if plan and plan.get('enabled') and not plan.get('valid'):
            continue
        if pid in shores and all(shore == pid or pair_for(document, shore) for shore in shores):
            return True
    return False


def _opposite_name(source, pieces):
    name = source['name']
    chinese = {'左': '右', '右': '左'}
    if name and name[0] in chinese:
        proposal = chinese[name[0]] + name[1:]
    elif name and name[-1] in chinese:
        proposal = name[:-1] + chinese[name[-1]]
    elif match := re.search(r'(?:[ ._-]|^)(left|right|L|R)$', name, re.IGNORECASE):
        side = match[1]
        swap = {'left': 'right', 'right': 'left', 'l': 'r', 'r': 'l'}[side.lower()]
        opposite = swap.upper() if side.isupper() else swap.capitalize() if side.istitle() else swap
        proposal = name[:match.start(1)] + opposite
    else:
        proposal = f'{name} · 对称'
    names = {piece['name'] for piece in pieces.values()}
    result = proposal
    index = 2
    while result in names:
        result = f'{proposal} {index}'
        index += 1
    return result


def begin(context, *, with_sewing=False):
    from . import mirror_pose

    scene = context.scene
    if current(context) or workspace._has_pending(context):
        raise ValueError('请先完成或取消当前操作。')
    document = api.view(scene)
    pid = scene.gpw_ui.active_id
    source = document['pieces'].get(pid)
    if source is None or workspace.is_locked(context, pid, '2D') or pair_for(document, pid):
        raise ValueError('请先选择一张可编辑、尚未配对的原片。')
    plane = mirror_pose.default_plane(scene)
    identifier = uuid4().hex
    left, right = placement._projected_bounds(source, (1., 0.), (0., 0.))
    bottom, top = placement._projected_bounds(source, (0., 1.), (0., 0.))
    anchor = (-(left + right) / 2., (bottom + top) / 2.)
    initial_layout = (source['layout'][0] + 2. * right + 25., source['layout'][1])
    draft = Draft(pid, f'mirror-{identifier}', f'pair-{identifier}', document['revision'],
                  tuple(plane['normal']), api.is_edit_locked(scene), anchor, initial_layout)
    paper = _view_area(context, '2D')
    draft.paper_shelf_was_visible = bool(paper and paper.spaces.active.show_region_ui)
    area = _view_area(context, '3D')
    if area is not None:
        draft.options_role = '3D'
    else:
        area = paper
    draft.shelf_was_visible = bool(area and area.spaces.active.show_region_ui)
    settings = scene.gpw_mirror
    settings.name = _opposite_name(source, document['pieces'])
    settings.layout_mm = initial_layout
    settings.origin_mm, settings.angles_deg = plane['origin'], (0., 0., 0.)
    settings.seams.clear()
    _refresh(context, draft)
    draft.material = _source_material(context, draft)
    _seams(context, draft)
    if with_sewing:
        if not settings.seams:
            raise ValueError('当前没有能配到另一侧裁片的缝，可用「对称复制」先放纸样。')
        for seam in settings.seams:
            seam.enabled = True
    if live_cloth.state(scene) == 'RUNNING':
        live_cloth.pause(scene)
    _drafts[_key(scene)] = draft
    api.set_edit_lock(scene, True)
    _redraw(context)


def _view_area(context, role):
    return next((area for area in context.screen.areas
                 if area.type == 'VIEW_3D' and area.spaces.active.region_3d.lock_rotation == (role == '2D')), None)


def _open_options(context, draft):
    if _view_area(context, draft.options_role) is None and _view_area(context, '2D') is not None:
        draft.options_role = '2D'
        draft.shelf_was_visible = draft.paper_shelf_was_visible
    if draft.mode == 'LAYOUT':
        context.scene.gpw_mirror.layout_mm = draft.initial_layout
        draft.mode, draft.aim, draft.cycle = 'PARKED', None, 0
        draft.issue = ''
    if draft.options_role == '3D' and _view_area(context, '2D') is not None:
        workspace.toggle_shelf(context, '2D', show=False)
    workspace.toggle_shelf(context, draft.options_role, show=True)
    draft.shelf_touched = True
    draft.options_open = True


def _close_options(context, draft, *, restore_shelf=True):
    if not draft.options_open:
        return
    draft.options_open = draft.plane_visible = False
    draft.hover_edge = None
    if draft.mode.startswith('PLANE_'):
        draft.mode, draft.manipulation = draft.before_plane, None
    if restore_shelf and not draft.shelf_was_visible:
        workspace.toggle_shelf(context, draft.options_role, show=False)


def cancel(context):
    draft = _drafts.pop(_key(context.scene), None)
    if draft:
        if draft.shelf_touched:
            if _view_area(context, draft.options_role) is not None:
                workspace.toggle_shelf(context, draft.options_role, show=draft.shelf_was_visible)
            if draft.options_role != '2D' and _view_area(context, '2D') is not None:
                workspace.toggle_shelf(context, '2D', show=draft.paper_shelf_was_visible)
        api.set_edit_lock(context.scene, draft.old_lock)
    _redraw(context)


def _confirm(context, draft):
    request = _request(context, draft)
    api.commit_mirror(context.scene, request, actor='ui')
    cancel(context)
    workspace.set_tool(context, 'SELECT')
    workspace.request_selection(context, draft.target)


def _straight_edges(shape, offset):
    for index, edge in enumerate(shape.piece['edges']):
        if edge['kind'] != 'LINE':
            continue
        start, end = shape.samples[index][0][1], shape.samples[index][-1][1]
        if snapping.distance(start, end) > 1e-7:
            yield shape.piece['id'], index, snapping.add(start, offset), snapping.add(end, offset)


def _gap_edges(context, draft):
    from . import canvas

    _, shapes, _ = canvas._cached(context)
    for pid, shape in shapes.items():
        if workspace.is_visible(context, pid, '2D'):
            yield from _straight_edges(shape, shape.piece['layout'])
    yield from _straight_edges(draft.shape, context.scene.gpw_mirror.layout_mm)


def _parallel(first, second):
    a = snapping.subtract(first[3], first[2])
    b = snapping.subtract(second[3], second[2])
    # Ignore float round-off when comparing straight directions, in either orientation.
    return abs(snapping.cross(a, b)) <= 1e-7 * hypot(*a) * hypot(*b)


def _gap_candidates(context, draft):
    if draft.mode == 'GAP_A':
        return list(_gap_edges(context, draft))
    first = draft.gap_edges[0]
    first_is_preview = first[0] == draft.target
    return [edge for edge in _gap_edges(context, draft)
            if (edge[0] == draft.target) != first_is_preview and _parallel(first, edge)]


def _nearest_edge(candidates, point, radius):
    best, best_distance = None, radius
    for edge in candidates:
        nearest, _ = snapping.nearest_on_segment(point, edge[2], edge[3])
        distance = snapping.distance(point, nearest)
        if distance < best_distance:
            best, best_distance = edge, distance
    return best


def _gap_normal(edge):
    dx, dy = snapping.subtract(edge[3], edge[2])
    return snapping.scale((-dy, dx), 1. / hypot(dx, dy))


def _set_gap(context, draft, mm):
    fixed, moving = draft.gap_edges
    settings = context.scene.gpw_mirror
    sampled = draft.shape.samples[moving[1]]
    moving = moving[:2] + tuple(snapping.add(p, settings.layout_mm) for p in (sampled[0][1], sampled[-1][1]))
    normal = _gap_normal(fixed)
    signed = snapping.dot(snapping.subtract(moving[2], fixed[2]), normal)
    nudge = snapping.scale(normal, draft.gap_sign * mm - signed)
    settings.layout_mm = snapping.add(settings.layout_mm, nudge)
    draft.gap_edges[1] = moving[:2] + tuple(snapping.add(p, settings.layout_mm) for p in (sampled[0][1], sampled[-1][1]))
    draft.hover_edge = None
    draft.mode = 'GAP_FIXED'
    draft.issue = ''


def _move_layout(context, draft, pixel, event):
    from . import canvas

    region, rv3d = context.region, context.region_data
    point = canvas._paper(region, rv3d, pixel)
    if point is None:
        return
    radius = canvas._pick_radius(region, rv3d, pixel, point)
    if draft.mode in {'GAP_A', 'GAP_B'}:
        draft.hover_edge = _nearest_edge(_gap_candidates(context, draft), point, radius)
        if draft.hover_edge:
            draft.issue = ''
        return
    if draft.mode != 'LAYOUT' or draft.options_open:
        return
    doc, shapes, index = canvas._cached(context)
    if draft.gesture is None or draft.gesture.index is not index:
        available = frozenset(pid for pid in doc['pieces'] if pid in shapes and workspace.is_visible(context, pid, '2D'))
        marks = tuple(row for row in draft.shape.snap_records() if isinstance(row, snapping.Target))
        draft.gesture = layout_snap.Gesture(draft.target, draft.anchor, marks, None, shapes, index, available)
    translation = snapping.subtract(point, draft.anchor)
    draft.aim = layout_snap.aim(draft.gesture, translation, radius, no_snap=event.alt, cycle=draft.cycle)
    context.scene.gpw_mirror.layout_mm = draft.aim.delta


def _pick_gap_edge(context, draft, pixel, event):
    draft.hover_edge = None
    _move_layout(context, draft, pixel, event)
    edge = draft.hover_edge
    if edge is None:
        draft.issue = ('请点高亮的净样直边。' if draft.mode == 'GAP_A'
                       else '请点另一张纸样上高亮的平行直边。')
    elif draft.mode == 'GAP_A':
        draft.gap_edges = [edge]
        draft.hover_edge = None
        draft.mode = 'GAP_B'
    else:
        first = draft.gap_edges[0]
        draft.gap_preview_first = first[0] == draft.target
        fixed, moving = (edge, first) if draft.gap_preview_first else (first, edge)
        separation = snapping.subtract(moving[2], fixed[2])
        draft.gap_sign = -1. if snapping.dot(separation, _gap_normal(fixed)) < -1e-7 else 1.
        draft.gap_edges = [fixed, moving]
        _set_gap(context, draft, context.scene.gpw_mirror.gap_mm)


def _move_plane(context, draft, pixel):
    settings = context.scene.gpw_mirror
    region, rv3d = context.region, context.region_data
    if draft.manipulation is None:
        draft.manipulation = tuple(pixel), tuple(settings.origin_mm), tuple(settings.angles_deg)
        return
    start, origin, angles = draft.manipulation
    if draft.mode == 'PLANE_MOVE':
        center = Vector(origin) * .001
        start_world = view3d_utils.region_2d_to_location_3d(region, rv3d, start, center)
        end_world = view3d_utils.region_2d_to_location_3d(region, rv3d, pixel, center)
        settings.origin_mm = tuple(Vector(origin) + 1000. * (end_world - start_world))
    else:
        right = rv3d.view_rotation @ Vector((1., 0., 0.))
        up = rv3d.view_rotation @ Vector((0., 1., 0.))
        spin = Quaternion(up, radians((pixel[0] - start[0]) * .36)) @ Quaternion(right, radians((pixel[1] - start[1]) * .36))
        prior = Euler(tuple(radians(v) for v in angles), 'XYZ').to_quaternion()
        settings.angles_deg = tuple(degrees(v) for v in (spin @ prior).to_euler('XYZ'))

def _plane_mode(draft, mode):
    if not draft.mode.startswith('PLANE_'):
        draft.before_plane = draft.mode
    draft.mode, draft.manipulation = mode, None


def _outside_tools(context, pixel):
    buttons = [bounds for _, _, bounds in workspace._toolbar_rows(context)]
    if not buttons:
        return True
    x, y = pixel
    if workspace.role(context) == '2D' and current(context).mode == 'LAYOUT':
        return x > max(left + width for left, _, width, _ in buttons) + 7
    return not any(left <= x < left + width and bottom <= y < bottom + height
                   for left, bottom, width, height in buttons)


def _leave_gap_pick(draft):
    # Picking edges never moves the sheet until the pair has been accepted.
    draft.gap_edges = list(draft.previous_gap)
    draft.mode = 'GAP_FIXED' if draft.previous_gap else 'PARKED'
    draft.previous_gap, draft.hover_edge, draft.issue = (), None, ''


def _stop_plane(context, draft, *, restore):
    if restore and draft.manipulation is not None:
        settings = context.scene.gpw_mirror
        settings.origin_mm, settings.angles_deg = draft.manipulation[1:]
    draft.mode, draft.manipulation = draft.before_plane, None


def observe(context, event, pixel):
    draft = current(context)
    if draft is None:
        return False
    if draft.options_open:
        area = _view_area(context, draft.options_role)
        if area is not None and not area.spaces.active.show_region_ui:
            _close_options(context, draft, restore_shelf=False)
    role = workspace.role(context)
    if event.value == 'PRESS' and event.type in {'ESC', 'RIGHTMOUSE'}:
        if draft.mode.startswith('PLANE_'):
            _stop_plane(context, draft, restore=True)
            _redraw(context)
        elif draft.mode in {'GAP_A', 'GAP_B'}:
            _leave_gap_pick(draft)
            _redraw(context)
        else:
            cancel(context)
        return True
    if pixel is None:
        if draft.hover_edge is not None:
            draft.hover_edge = None
            _redraw(context)
        return False
    if event.value == 'PRESS' and draft.plane_visible and role == '3D' and event.type in {'G', 'R'}:
        _plane_mode(draft, 'PLANE_MOVE' if event.type == 'G' else 'PLANE_ROTATE')
        _redraw(context)
        return True
    if event.value == 'PRESS' and event.type in {'RET', 'NUMPAD_ENTER'}:
        if draft.mode.startswith('PLANE_'):
            _stop_plane(context, draft, restore=False)
            _redraw(context)
        elif draft.mode not in {'GAP_A', 'GAP_B'}:
            dispatch(context, 'MIRROR_CONFIRM')
        return True
    cycle = role == '2D' and not draft.options_open and draft.mode == 'LAYOUT' and event.type == 'TAB'
    if cycle and event.value == 'PRESS':
        draft.cycle += -1 if event.shift else 1
    if cycle or event.type in {'MOUSEMOVE', 'LEFT_ALT', 'RIGHT_ALT'}:
        canvas_input = _outside_tools(context, pixel)
        if role == '2D' and canvas_input:
            _move_layout(context, draft, pixel, event)
        elif role == '3D' and canvas_input and draft.mode.startswith('PLANE_'):
            _move_plane(context, draft, pixel)
        elif draft.hover_edge is not None:
            draft.hover_edge = None
        _redraw(context)
    return cycle


def click(context, event, pixel):
    draft = current(context)
    if draft is None:
        return False
    if workspace.role(context) == '3D':
        if draft.mode.startswith('PLANE_'):
            _stop_plane(context, draft, restore=False)
            _redraw(context)
        return True
    if not _outside_tools(context, pixel):
        return True
    if draft.mode in {'GAP_A', 'GAP_B'}:
        _pick_gap_edge(context, draft, pixel, event)
        _redraw(context)
    elif draft.mode in {'GAP_FIXED', 'PARKED', 'LAYOUT'} and not draft.options_open:
        if draft.mode == 'LAYOUT':
            _move_layout(context, draft, pixel, event)
        dispatch(context, 'MIRROR_CONFIRM')
    return True


def entry_rows(context):
    pid = context.scene.gpw_ui.active_id
    document = api.view(context.scene)
    if pid not in document['pieces']:
        return ()
    if pair_for(document, pid):
        return (('MIRROR_PAIR', '对称配对'),)
    return ((CREATE, '对称复制'),)


def rows(context):
    draft = current(context)
    if draft is not None:
        if workspace.role(context) == '3D':
            if draft.plane_visible:
                return (('MIRROR_PLANE_MOVE', '平移对称面'), ('MIRROR_PLANE_ROTATE', '转动对称面'))
            return ()
        if draft.mode in {'GAP_A', 'GAP_B'}:
            return (('MIRROR_GAP', '重选第一边'), ('MIRROR_GAP_EXIT', '退出选边'),
                    ('MIRROR_CANCEL', '取消复制'))
        actions = (('MIRROR_CONFIRM', '确认放下'), ('MIRROR_CANCEL', '取消'),
                   ('MIRROR_OPTIONS', '放置选项'))
        if draft.mode in {'PARKED', 'GAP_FIXED'} and not draft.options_open:
            actions += (('MIRROR_FREE', '改用鼠标摆放'),)
        return actions
    if workspace.role(context) != '2D' or not context.scene.gpw_ui.active_id:
        return ()
    scope = line_scope_row(context)
    buttons = (scope,) if scope else ()
    if _key(context.scene) in _conflicts:
        buttons += (('MIRROR_FOCUS', '定位失效引用'), ('MIRROR_RETRY', '重试镜像修改'),
                    ('MIRROR_DISCARD', '撤回镜像修改'))
    return buttons


def shelf_selected(context, action):
    if action == 'MIRROR_PAIR':
        return context.area.spaces.active.show_region_ui
    draft = current(context)
    if draft is None:
        return False
    if action == 'MIRROR_OPTIONS':
        return draft.options_open
    return draft.mode == {'MIRROR_PLANE_MOVE': 'PLANE_MOVE',
                          'MIRROR_PLANE_ROTATE': 'PLANE_ROTATE'}.get(action)


def local_line_action(context, action):
    if (action['op'] == 'put' and context.scene.gpw_mirror.local_line
            and pair_for(api.view(context.scene), action['record']['piece'])
            and action['record']['id'] not in api.read_source(context.scene)['internal_lines']):
        return dict(action, local_only=True)
    return action


def line_scope_row(context):
    scene = context.scene
    if (scene.gpw_ui.tool in {'INTERNAL_LINE', 'SURFACE_PEN'} and scene.gpw_ui.active_id
            and pair_for(api.view(scene), scene.gpw_ui.active_id)):
        return ('MIRROR_LOCAL_SCOPE', '新线仅本片' if scene.gpw_mirror.local_line else '新线双侧联动')
    return None


def line_is_local(document, line):
    pair = pair_for(document, line['piece'])
    return bool(pair and line['id'] in document['mirror_pairs'][pair[0]].get('local_lines', ()))


def _commit(context, request):
    from . import mirror_details

    try:
        return api.commit(context.scene, request, actor='ui')
    except mirror_details.DetailError as error:
        if error.record_id:
            _conflicts[_key(context.scene)] = (deepcopy(request), error.as_dict())
            _redraw(context)
        raise


def commit_edit(context, request):
    """Stage paused linked contour changes for confirmation. Preserve ordinary line commits."""
    scene = context.scene
    doc = api.view(scene)
    paired = {pid for row in doc.get('mirror_pairs', {}).values() for pid in (row['source'], row['target'])}
    contour = ('actions' in request or 'put' in request or 'set_params' in request) and paired
    if contour and live_cloth.state(scene) == 'PAUSED':
        from . import mirror_details

        try:
            preview = api.preview(scene, request, actor='ui')
        except mirror_details.DetailError as error:
            if error.record_id:
                _conflicts[_key(scene)] = (deepcopy(request), error.as_dict())
                _redraw(context)
            raise
        proposed = preview['document']
        changed = tuple(pid for pid in paired if doc['pieces'][pid]['points'] != proposed['pieces'][pid]['points']
                        or doc['pieces'][pid]['edges'] != proposed['pieces'][pid]['edges'])
        if changed:
            _edits[_key(scene)] = (dict(request, expected_revision=doc['revision']), proposed, changed)
            _redraw(context)
            bpy.ops.gpw.mirror_edit_confirm('INVOKE_DEFAULT')
            return None
    return _commit(context, request)


def _conflict_action(context, action):
    from . import internal_ui

    key = _key(context.scene)
    request, issue = _conflicts[key]
    if action == 'MIRROR_DISCARD':
        _conflicts.pop(key)
    elif action == 'MIRROR_RETRY':
        retry = dict(request, expected_revision=api.view(context.scene)['revision'])
        result = commit_edit(context, retry)
        if result is not None:
            _conflicts.pop(key, None)
    else:
        doc = api.view(context.scene)
        line = doc['internal_lines'].get(issue['record_id'])
        if line is None:
            raise ValueError('问题线已经移除，请重试或撤回本笔修改。')
        workspace.set_tool(context, 'INTERNAL_LINE')
        point = issue['point_id']
        internal_ui._select(context, doc, (line['id'], 'POINT' if point else 'NAME', point, ''))
        if action in {'MIRROR_REBIND', 'MIRROR_UNBIND'}:
            if not point:
                raise ValueError('请先选中具体的绑定点。')
            return bpy.ops.gpw.line_action(action=action.removeprefix('MIRROR_'))
    return {'FINISHED'}


def _world_batch(kind, points):
    global _shader
    if _shader is None:
        _shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    return batch_for_shader(_shader, kind, {'pos': points})


def _source_material(context, draft):
    from . import piece_mesh

    scene = context.scene
    record = piece_mesh._records(scene).get(draft.source)
    if record is None:
        return None
    doc = draft.document
    shape, _ = piece_mesh._targets(doc['pieces'][draft.source], doc['placements'][draft.source], record['spacing'])
    if shape != record['shape']:
        return None
    obj = piece_mesh.object_for(scene, draft.source)
    if obj is None:
        return None
    try:
        piece_mesh._check_protected(obj, record, cached=True)
        mesh = obj.data
        rest = piece_mesh._rest(mesh)
        triangles = piece_mesh._triangles(mesh)
    except (piece_mesh.MeshSyncError, ReferenceError):
        return None
    reflected = tuple((-x, y) for x, y in zip(rest[0::3], rest[1::3]))
    mirrored_faces = tuple(zip(triangles[0::3], triangles[2::3], triangles[1::3]))
    return reflected, mirrored_faces


def _preview_triangles(draft, evaluation):
    surface = draft.surface = placement_view.PaperSurface(draft.shape.boundary, evaluation, previous=draft.surface)
    if draft.material is None:
        return surface.outline, [surface.world[index] for face in surface.triangles for index in face]
    paper, faces = draft.material
    if evaluation.get('cylinder') is not None:
        coordinate, step = placement_view._strip_grid(paper, evaluation)
        paper, faces = placement_view._strip_topology(paper, faces, coordinate, step)
    world = [Vector(placement.map_point(evaluation, point)) * .001 for point in paper]
    return surface.outline, [world[index] for face in faces for index in face]


def _paint(batch, color):
    _shader.bind()
    _shader.uniform_float('color', color)
    batch.draw(_shader)


def _ghost_line_segments(draft, *, evaluation=None):
    """Display mirrored design lines on the same material chart as the ghost."""
    points = []
    for line in draft.document['internal_lines'].values():
        if line['piece'] != draft.target or not line['valid']:
            continue
        for path in line['paths']:
            for start, end in zip(path, path[1:]):
                if evaluation is None:
                    points.extend((start, end))
                else:
                    steps = max(1, ceil(snapping.distance(start, end) / 4.))
                    previous = Vector(placement.map_point(evaluation, start)) * .001
                    for step in range(1, steps + 1):
                        anchor = snapping.add(start, snapping.scale(snapping.subtract(end, start), step / steps))
                        following = Vector(placement.map_point(evaluation, anchor)) * .001
                        points.extend((previous, following))
                        previous = following
    return points


def draw_world(context, role):
    from . import canvas

    draft = current(context)
    if draft is None:
        ui = context.scene.gpw_ui
        if role == '2D' and ui.tool in {'SELECT', 'SELECT_PICK'}:
            document, shapes, _ = canvas._cached(context)
            pair = pair_for(document, ui.active_id)
            if pair and pair[1] in shapes and workspace.is_visible(context, pair[1], role):
                peer = shapes[pair[1]]
                with gpu.matrix.push_pop():
                    gpu.matrix.translate(canvas._world(peer.piece['layout']))
                    gpu.state.line_width_set(2.)
                    canvas._paint(peer.batch('lines'), _CYAN)
        return
    settings = context.scene.gpw_mirror
    if role == '2D':
        offset = tuple(settings.layout_mm)
        if 'paper_ink' not in draft.projected:
            draft.projected['paper_ink'] = canvas._batch('LINES', canvas._vertices(_ghost_line_segments(draft)))
        with gpu.matrix.push_pop():
            gpu.matrix.translate(canvas._world(offset))
            canvas._paint(draft.shape.batch('fill'), (.13, .65, .52, .38))
            gpu.state.line_width_set(2.)
            canvas._paint(draft.shape.batch('lines'), _CYAN)
            canvas._paint(draft.projected['paper_ink'], _GHOST_INK)
        if draft.aim:
            canvas._render_alignment(draft.aim.alignment)
            if draft.aim.target and not draft.aim.alignment:
                canvas._dots([draft.aim.target.point], _INK, 10.)
                if draft.aim.target.kind == 'EDGE':
                    pid, index = draft.aim.target.key
                    shape = draft.gesture.shapes[pid]
                    canvas._primitive('LINE_STRIP', [snapping.add(p, shape.piece['layout'])
                                                     for _, p in shape.samples[index]], _INK)
        return
    if 'ghost' not in draft.projected:
        state = draft.document['placements'][draft.target]
        mapped, triangles = _preview_triangles(draft, state)
        draft.projected['ghost'] = (
            _world_batch('TRIS', triangles),
            _world_batch('LINE_STRIP', [*mapped, mapped[0]]),
        )
        ink = _ghost_line_segments(draft, evaluation=state)
        draft.projected['world_ink'] = _world_batch('LINES', ink) if ink else None
    if draft.plane_visible and 'plane' not in draft.projected:
        normal = _normal(draft, settings)
        horizontal = normal.cross(Vector((0., 0., 1.)))
        if horizontal.length < .01:
            horizontal = normal.cross(Vector((0., 1., 0.)))
        horizontal.normalize()
        vertical = normal.cross(horizontal).normalized()
        center = Vector(settings.origin_mm) * .001
        size = max(.12, max(p.length for p in (Vector(point) * .001 for point in draft.shape.boundary)) * 1.55)
        corners = [center + size * (sx * horizontal + sy * vertical)
                   for sx, sy in ((-1., -1.), (1., -1.), (1., 1.), (-1., 1.))]
        draft.projected['plane'] = (
            _world_batch('TRIS', [corners[i] for i in (0, 1, 2, 0, 2, 3)]),
            _world_batch('LINE_STRIP', [*corners, corners[0]]),
        )
    if draft.plane_visible:
        fill, line = draft.projected['plane']
        _paint(fill, (.28, .71, 1., .15))
        _paint(line, (.45, .85, 1., .8))
    fill, line = draft.projected['ghost']
    _paint(fill, (.23, 1., .72, .24))
    _paint(line, _CYAN)
    if draft.projected['world_ink'] is not None:
        _paint(draft.projected['world_ink'], _GHOST_INK)


def _project(context, role, document, pid, point, *, proposed=False):
    from . import canvas, surface_pen_guides

    if role == '2D':
        return canvas._pixel(context.region, context.region_data, snapping.add(document['pieces'][pid]['layout'], point))
    if proposed:
        world = Vector(placement.map_point(document['placements'][pid], point)) * .001
        return view3d_utils.location_3d_to_region_2d(context.region, context.region_data, world)
    return surface_pen_guides.project(context, document, pid, point)


def _line_screen(context, role, document, pid, paths, color, *, outlined=False, proposed=False):
    projected = [[_project(context, role, document, pid, point, proposed=proposed) for point in path] for path in paths]
    vertices = [(point[0], point[1], 0.) for path in projected for a, b in zip(path, path[1:])
                if a is not None and b is not None for point in (a, b)]
    batch = placement_view._line_batch('LINES', vertices)
    placement_view._stroke(batch, color, 5.0 if outlined else 2.8)
    if outlined:
        placement_view._stroke(batch, (.06, .19, .23, 1.), 1.8)


def _piece_paths(piece):
    return tuple(geometry.sample_edge(piece, i, .35) for i in range(len(piece['edges'])))


def _mark_point(context, role, document, pid, xy, *, active, proposed=False):
    pixel = _project(context, role, document, pid, xy, proposed=proposed)
    if pixel is not None:
        if active:
            placement_view._screen_disk(pixel, 6., _INK)
            placement_view._screen_disk(pixel, 2.2, (.99, .99, 1., 1.))
        else:
            placement_view._screen_ring(pixel, 7., _CYAN, 2.3)


def _peer_item(mapping, identifier):
    reverse = next((a for a, b in mapping.items() if b == identifier), None)
    return mapping.get(identifier, reverse)


def _draw_seam_options(context, role, draft, label):
    from . import internal_ui, seam_ui

    settings = context.scene.gpw_mirror
    selected = [draft.seam_options[row.seam] for row in settings.seams if row.enabled]
    if not selected:
        return
    document = draft.document
    if role == '2D':
        pieces = dict(document['pieces'])
        pieces[draft.target] = dict(pieces[draft.target], layout=tuple(settings.layout_mm))
        document = dict(document, pieces=pieces)
    clear = internal_ui._clear_area(context, role)
    for shores in selected:
        paths = [[_project(context, role, document, pid, pt, proposed=True) for pt in points]
                 if workspace.is_visible(context, pid, role) else None for pid, points in shores]
        links = [(a, b) for a, b in seam_ui._links(paths, True) if clear(a) and clear(b)]
        placement_view._screen_lines(links, (.88, .88, .56, .74), 1.6)
        for path, other, shore, color in zip(paths, reversed(paths), 'AB', (seam_ui._A, seam_ui._B)):
            if path:
                seam_ui._shore(path, other, shore, color, 'PREVIEW', clear, label, context.region.width, True)


def _selected_detail(scene, document):
    from . import internal_ui, notch_ui, surface_pen_ui

    tool = scene.gpw_ui.tool
    if tool == 'NOTCH':
        identifier = notch_ui._state(scene).selected
        if identifier in document['notches']:
            return 'notches', identifier, '', ''
    if tool == 'SURFACE_PEN':
        state = surface_pen_ui._state(scene)
        if state.line in document['internal_lines']:
            return 'lines', state.line, state.point, state.edge
    elif tool in {'INTERNAL_LINE', 'SELECT', 'SELECT_PICK'}:
        state = internal_ui._state(scene)
        if state.line in document['internal_lines']:
            return 'lines', state.line, state.point, state.edge
    return None


def _draw_details(context, role, doc, row, selection):
    from . import internal_ui, surface_pen_ui

    kind, identifier, point_id, selected_edge = selection
    corresponding = _peer_item(row.get(kind, {}), identifier)
    table = doc['internal_lines' if kind == 'lines' else 'notches']
    for item, active in ((identifier, True), (corresponding, False)):
        if item not in table:
            continue
        value = table[item]
        pid = value['piece'] if 'piece' in value else value.get('side', {}).get('piece')
        if not pid or not workspace.is_visible(context, pid, role):
            continue
        if kind == 'lines':
            staged = None
            if context.scene.gpw_ui.tool == 'SURFACE_PEN':
                pen = surface_pen_ui._state(context.scene)
                if pen.drag and pen.drag.staged:
                    staged = surface_pen_ui._evaluate(doc, pen.drag.staged)
            else:
                line_state = internal_ui._state(context.scene)
                if line_state.preview:
                    staged = line_state.preview[1]
            if staged and staged['id'] == identifier:
                paths = staged['paths'] if active else tuple([(-point[0], point[1]) for point in path] for path in staged['paths'])
            else:
                paths = value['paths']
            index = next((i for i, edge in enumerate(value['edges']) if edge['id'] == selected_edge), None)
            if index is not None:
                paths = paths[index:index + 1]
            _line_screen(context, role, doc, pid, paths, _INK if active else _CYAN, outlined=not active)
            point = next((p for p in (staged['points'] if staged and active else value['points']) if p['id'] == point_id), None)
            if point is not None:
                xy = point['x'], point['y']
                if not active and staged:
                    peer_source = next((p for p in staged['points'] if p['id'] == point_id), None)
                    if peer_source:
                        xy = -peer_source['x'], peer_source['y']
                _mark_point(context, role, doc, pid, xy, active=active)
        else:
            xy = value.get('xy') or (value.get('geometry') or {}).get('xy')
            if xy is not None:
                _mark_point(context, role, doc, pid, xy, active=active)


def _draw_gap_edges(context, draft, label):
    from . import canvas

    region, view = context.region, context.region_data

    def project(edge):
        first = canvas._pixel(region, view, edge[2])
        second = canvas._pixel(region, view, edge[3])
        if first is not None and second is not None:
            return (first.x, first.y, 0.), (second.x, second.y, 0.)
        return ()

    candidates = _gap_candidates(context, draft) if draft.mode in {'GAP_A', 'GAP_B'} else []
    vertices = [point for edge in candidates for point in project(edge)]
    placement_view._stroke(placement_view._line_batch('LINES', vertices), _GAP_CANDIDATE, 3.5)
    if draft.hover_edge:
        hover = placement_view._line_batch('LINES', project(draft.hover_edge))
        placement_view._stroke(hover, (1., 1., 1., 1.), 5.)
    selected = draft.gap_edges
    if draft.mode == 'GAP_FIXED' and draft.gap_preview_first:
        selected = reversed(selected)
    for number, edge in enumerate(selected, 1):
        points = project(edge)
        if not points:
            continue
        placement_view._stroke(placement_view._line_batch('LINES', points), _INK, 5.)
        x = (points[0][0] + points[1][0]) / 2. + 7.
        y = (points[0][1] + points[1][1]) / 2. + 7.
        limit = placement_view.overlay_width(context, region, y)
        if 0 < x < limit - 16 and 0 < y < region.height - 15:
            label(str(number), x, y, color=_INK, background=True)
    return bool(candidates)


def draw_pixel(context, role, label):
    from . import canvas

    scene = context.scene
    document = api.view(scene)
    draft = current(context)
    if draft:
        settings = scene.gpw_mirror
        source_name = document['pieces'].get(draft.source, {}).get('name', '')
        seam_count = sum(seam.enabled for seam in settings.seams)
        title = f'{source_name} → {settings.name} · 待放置'
        if seam_count:
            title += f' · 同时复制 {seam_count} 道缝'
        if role == '2D':
            has_candidates = _draw_gap_edges(context, draft, label)
            notice = {
                'GAP_A': '第 1 步 · 点高亮的净样直边',
                'GAP_B': '第 2 步 · 点另一张纸样上高亮的平行边',
                'GAP_FIXED': f'两边相距 {settings.gap_mm:g} mm · 单击放下',
                'PARKED': '已停在初始位置 · 可确认放下或改用鼠标摆放',
            }.get(draft.mode, '单击纸样桌放下  ·  Esc 或右键取消')
            issue = draft.issue
            if draft.mode == 'GAP_A' and not has_candidates:
                issue = '画布上的纸样没有可选的直边。'
            elif draft.mode == 'GAP_B' and not has_candidates:
                issue = '另一侧没有平行边 · 可重选第一边'
        else:
            notice = {
                'PLANE_MOVE': '移鼠标平移对称面 · 单击完成 · Esc 恢复',
                'PLANE_ROTATE': '移鼠标转动对称面 · 单击完成 · Esc 恢复',
            }.get(draft.mode, '三维预览 · 到左窗放下纸样')
            issue = draft.issue
        limit = placement_view.overlay_width(context, context.region, 56.)
        label(title, 14, 79, color=_CYAN, background=True, limit=limit)
        label(issue or notice, 14, 56, color=_ISSUE if issue else _CYAN, background=True, limit=limit)
        _draw_seam_options(context, role, draft, label)
        return
    edit = _edits.get(_key(scene))
    if edit is not None:
        preview, changed = edit[1:]
        for pid in changed:
            _line_screen(context, role, preview, pid, _piece_paths(preview['pieces'][pid]), _CYAN,
                         outlined=pid != scene.gpw_ui.active_id, proposed=True)
    conflict = _conflicts.get(_key(scene))
    if conflict is not None:
        issue = conflict[1]
        line = document['internal_lines'].get(issue['record_id'])
        if line and workspace.is_visible(context, line['piece'], role):
            _line_screen(context, role, document, line['piece'], line['paths'], _ISSUE, outlined=True)
            bad_edge = next((i for i, e in enumerate(document['pieces'][line['piece']]['edges'])
                             if e['id'] == issue['edge_id']), None)
            if bad_edge is not None:
                path = geometry.sample_edge(document['pieces'][line['piece']], bad_edge, .35)
                _line_screen(context, role, document, line['piece'], (path,), _ISSUE, outlined=True)
        label(issue['message'], 14, 47, color=_ISSUE, background=True)
    ui = scene.gpw_ui
    pid = ui.active_id
    related = pair_for(document, pid)
    if related is None:
        return
    identifier, counterpart = related
    label(f'{document["pieces"][pid]["name"]} ↔ {document["pieces"][counterpart]["name"]}',
          14, 28, color=_CYAN, background=True)
    selection = _selected_detail(scene, document)
    if selection and (selection[0] != 'lines' or document['internal_lines'][selection[1]]['piece'] == pid):
        _draw_details(context, role, document, document['mirror_pairs'][identifier], selection)
        return
    drag = canvas._drags.get(canvas._scene_key(context))
    if drag and drag.shape is not None and drag.piece['id'] == pid and drag.mode in {'POINT', 'EDGE', 'HANDLE'}:
        outline = [[(-point[0], point[1]) for _, point in edge] for edge in drag.shape.samples]
        if workspace.is_visible(context, counterpart, role):
            _line_screen(context, role, document, counterpart, outline, _CYAN, outlined=True, proposed=True)
    for side, active in ((pid, True), (counterpart, False)):
        if not workspace.is_visible(context, side, role):
            continue
        piece = document['pieces'][side]
        for point in piece['points']:
            if point['id'] == ui.point_id:
                xy = point['x'], point['y']
                preview = False
                if drag and drag.shape is not None and drag.piece['id'] == pid:
                    moving = next((p for p in drag.shape.piece['points'] if p['id'] == ui.point_id), None)
                    if moving:
                        xy = (moving['x'] if active else -moving['x'], moving['y'])
                        preview = True
                _mark_point(context, role, document, side, xy, active=active, proposed=preview)
                break
        if ui.edge_id:
            index = next((i for i, e in enumerate(piece['edges']) if e['id'] == ui.edge_id), None)
            if index is not None:
                path = geometry.sample_edge(piece, index, .35)
                _line_screen(context, role, document, side, (path,), _INK if active else _CYAN, outlined=not active)


def dispatch(context, action):
    return bpy.ops.gpw.mirror_action(action=action)


def _panel_button(layout, action, label, icon='NONE'):
    layout.operator('gpw.mirror_action', text=label, icon=icon).action = action


def _axis_fields(layout, settings, property_name, label, axes):
    layout.label(text=label)
    row = layout.row(align=True)
    for index, axis in enumerate(axes):
        column = row.column(align=True)
        column.label(text=axis)
        column.prop(settings, property_name, text='', index=index)


def draw_panel(layout, context, document):
    scene = context.scene
    pid = scene.gpw_ui.active_id
    if pid not in document['pieces']:
        return
    draft = current(context)
    pair = pair_for(document, pid)
    settings = scene.gpw_mirror
    box = layout.box()
    if draft is not None:
        if workspace.role(context) != draft.options_role:
            box.label(text='在二维画布放置裁片', icon='MOD_MIRROR')
            return
        header = box.row()
        header.label(text='放置选项' if draft.options_open else '对称复制', icon='MOD_MIRROR')
        if not draft.options_open:
            _panel_button(box, 'MIRROR_OPTIONS', '放置选项')
            return
        _panel_button(header, 'MIRROR_OPTIONS_CLOSE', '关闭')
        box.label(text=document['pieces'][draft.source]['name'] + '  ↔  ' + settings.name)
        box.prop(settings, 'name')
        gap = box.box()
        gap.label(text='纸样间距', icon='DRIVER_DISTANCE')
        gap.label(text='沿两条平行直边的垂直方向量距')
        gap.prop(settings, 'gap_mm')
        if draft.mode == 'GAP_FIXED':
            gap.label(text=f'两边已相距 {settings.gap_mm:g} mm', icon='CHECKMARK')
            _panel_button(gap, 'MIRROR_GAP', '重选两条直边')
        elif draft.mode in {'GAP_A', 'GAP_B'}:
            tip = '点任一张纸样的直边' if draft.mode == 'GAP_A' else '点另一张纸样的平行直边'
            gap.label(text=tip)
            _panel_button(gap, 'MIRROR_GAP_EXIT', '退出选边')
        else:
            _panel_button(gap, 'MIRROR_GAP', '选择两条平行直边')
        spatial = box.box()
        spatial.label(text='三维对称面', icon='MOD_MIRROR')
        spatial.label(text='决定新片在三维里的初始位置')
        _panel_button(spatial, 'MIRROR_PLANE_SHOW',
                      '收起对称面' if draft.plane_visible else '查看与调整')
        if draft.plane_visible:
            _axis_fields(spatial, settings, 'origin_mm', '中心点（mm）', 'XYZ')
            _axis_fields(spatial, settings, 'angles_deg', '旋转（°）', 'XYZ')
            _panel_button(spatial, 'MIRROR_PLANE_RESET', '恢复默认对称面', 'LOOP_BACK')
        if settings.seams:
            sewn = box.box()
            sewn.label(text='一并复制的配缝', icon='LINKED')
            for seam in settings.seams:
                sewn.prop(seam, 'enabled', text=seam.caption)
        if draft.issue:
            box.label(text=draft.issue, icon='ERROR')
    elif pair:
        box.label(text=document['pieces'][pid]['name'] + '  ↔  ' + document['pieces'][pair[1]]['name'], icon='MOD_MIRROR')
        box.label(text='两片形状联动，可各自摆放')
        box.prop(settings, 'rename')
        row = box.row(align=True)
        _panel_button(row, 'MIRROR_RENAME', '重命名')
        _panel_button(row, 'MIRROR_UNLINK', '解除联动', 'UNLINKED')
        if scene.gpw_ui.tool in {'INTERNAL_LINE', 'SURFACE_PEN'}:
            box.prop(settings, 'local_line', text='新线仅本片')
    else:
        _panel_button(box, CREATE, '对称复制', 'MOD_MIRROR')
        if can_copy_seams(context, pid):
            _panel_button(box, CREATE_SEWN, '对称复制（含配缝）', 'LINKED')
    if _key(scene) in _conflicts:
        issue_box = layout.box()
        issue_box.label(text=_conflicts[_key(scene)][1]['message'], icon='ERROR')
        _panel_button(issue_box, 'MIRROR_FOCUS', '定位问题线')
        _panel_button(issue_box, 'MIRROR_REBIND', '重绑问题点')
        _panel_button(issue_box, 'MIRROR_UNBIND', '解绑问题点')
        _panel_button(issue_box, 'MIRROR_RETRY', '重试本笔')
        _panel_button(issue_box, 'MIRROR_DISCARD', '撤回本笔')


class GPW_MirrorSeam(bpy.types.PropertyGroup):
    seam: StringProperty()
    caption: StringProperty()
    enabled: BoolProperty(name='复制此缝', update=lambda _self, context: _redraw(context))


def _gap_values_changed(self, context):
    draft = current(context)
    if draft is not None and draft.mode == 'GAP_FIXED':
        _set_gap(context, draft, self.gap_mm)
        _redraw(context)


def _plane_values_changed(_self, context):
    draft = current(context)
    if draft is not None:
        try:
            _refresh(context, draft)
        except (ValueError, RuntimeError) as error:
            draft.issue = str(error)
        _redraw(context)


class GPW_MirrorSettings(bpy.types.PropertyGroup):
    name: StringProperty(name='新裁片名', options={'SKIP_SAVE'})
    rename: StringProperty(name='当前片新名字', options={'SKIP_SAVE'})
    layout_mm: FloatVectorProperty(name='二维放置 (mm)', size=2, precision=3, options={'SKIP_SAVE'})
    gap_mm: FloatProperty(name='间距（mm）', default=20., min=0., precision=3,
                          options={'SKIP_SAVE'}, update=_gap_values_changed)
    origin_mm: FloatVectorProperty(name='对称面中心点（mm）', size=3, precision=3,
                                  options={'SKIP_SAVE'}, update=_plane_values_changed)
    angles_deg: FloatVectorProperty(name='对称面旋转（°）', size=3, precision=2,
                                   options={'SKIP_SAVE'}, update=_plane_values_changed)
    local_line: BoolProperty(name='新线仅本片', options={'SKIP_SAVE'})
    seams: CollectionProperty(type=GPW_MirrorSeam)


class GPW_OT_mirror_action(bpy.types.Operator):
    bl_idname = 'gpw.mirror_action'
    bl_label = '镜像联动片'
    bl_description = '创建、切换查看或解除左右对称裁片的轮廓联动关系'
    bl_options = {'INTERNAL'}

    action: StringProperty(options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return workspace.role(context) is not None

    def execute(self, context):
        scene = context.scene
        draft, action = current(context), self.action
        try:
            if action in {CREATE, CREATE_SEWN}:
                begin(context, with_sewing=action == CREATE_SEWN)
            elif action == 'MIRROR_CANCEL':
                cancel(context)
            elif action == 'MIRROR_LOCAL_SCOPE':
                settings = scene.gpw_mirror
                settings.local_line = not settings.local_line
            elif action in {'MIRROR_RENAME', 'MIRROR_UNLINK'}:
                doc, pid = api.view(scene), scene.gpw_ui.active_id
                pair = pair_for(doc, pid)
                if pair is None:
                    raise ValueError('先选择一张已联动的裁片。')
                if action == 'MIRROR_UNLINK':
                    row = doc['mirror_pairs'][pair[0]]
                    api.commit_mirror(scene, dict(op='unlink', pair=pair[0], source=row['source'],
                                                  target=row['target'], expected_revision=doc['revision']), actor='ui')
                else:
                    name = scene.gpw_mirror.rename.strip()
                    if not name:
                        raise ValueError('请填写新的裁片名称。')
                    api.commit(scene, dict(actions=[dict(op='rename', piece=pid, name=name)]), actor='ui')
                    scene.gpw_mirror.rename = ''
            elif action in {'MIRROR_FOCUS', 'MIRROR_REBIND', 'MIRROR_UNBIND', 'MIRROR_RETRY', 'MIRROR_DISCARD'}:
                return _conflict_action(context, action)
            elif action == 'MIRROR_PAIR':
                workspace.toggle_shelf(context, workspace.role(context), show=True)
            elif draft is None:
                return {'CANCELLED'}
            elif action == 'MIRROR_CONFIRM':
                if draft.mode in {'GAP_A', 'GAP_B'}:
                    raise ValueError('选完两条直边，或退出选边后再放下。')
                _confirm(context, draft)
            elif action == 'MIRROR_OPTIONS':
                if draft.options_open:
                    _close_options(context, draft)
                else:
                    _open_options(context, draft)
            elif action == 'MIRROR_OPTIONS_CLOSE':
                _close_options(context, draft)
            elif action == 'MIRROR_PLANE_SHOW':
                if draft.mode.startswith('PLANE_'):
                    _stop_plane(context, draft, restore=False)
                draft.plane_visible = not draft.plane_visible
            elif action == 'MIRROR_PLANE_RESET':
                from . import mirror_pose

                plane = mirror_pose.default_plane(scene)
                draft.base_normal = tuple(plane['normal'])
                settings = scene.gpw_mirror
                settings.origin_mm, settings.angles_deg = plane['origin'], (0., 0., 0.)
            elif action in {'MIRROR_PLANE_MOVE', 'MIRROR_PLANE_ROTATE'}:
                _plane_mode(draft, action.removeprefix('MIRROR_'))
            elif action == 'MIRROR_GAP':
                if draft.mode.startswith('PLANE_'):
                    _stop_plane(context, draft, restore=False)
                if draft.mode not in {'GAP_A', 'GAP_B'}:
                    draft.previous_gap = tuple(draft.gap_edges) if draft.mode == 'GAP_FIXED' else ()
                _close_options(context, draft, restore_shelf=False)
                # Edge picking needs the full paper viewport, including previously covered edges.
                workspace.toggle_shelf(context, draft.options_role, show=False)
                draft.shelf_touched = True
                draft.mode, draft.gap_edges, draft.hover_edge = 'GAP_A', [], None
                draft.aim, draft.issue = None, ''
            elif action == 'MIRROR_GAP_EXIT':
                _leave_gap_pick(draft)
            elif action == 'MIRROR_FREE':
                draft.mode, draft.gap_edges, draft.hover_edge = 'LAYOUT', [], None
                draft.previous_gap, draft.aim, draft.issue = (), None, ''
                _close_options(context, draft)
            else:
                return {'CANCELLED'}
        except (ValueError, RuntimeError) as error:
            if draft:
                draft.issue = str(error)
            self.report({'WARNING'}, str(error))
            _redraw(context)
            return {'CANCELLED'}
        _redraw(context)
        return {'FINISHED'}


class GPW_OT_mirror_edit_confirm(bpy.types.Operator):
    bl_idname = 'gpw.mirror_edit_confirm'
    bl_label = '确认修改左右纸样并重新模拟'
    bl_description = '确认将对称联动改动同步到左右两片纸样并准备重新试衣'
    bl_options = {'INTERNAL'}

    def invoke(self, context, _event):
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        _, doc, changed = _edits[_key(context.scene)]
        column = self.layout.column()
        column.label(text='两窗已显示变更后的纸样轮廓。')
        for pid in changed:
            column.label(text=doc['pieces'][pid]['name'])
        column.label(text='确认后从各自已保存的摆位重新计算。')

    def cancel(self, context):
        _edits.pop(_key(context.scene), None)
        _redraw(context)

    def execute(self, context):
        from . import simulation_controls

        scene = context.scene
        key = _key(scene)
        read = _edits.pop(key, None)
        if read is None:
            return {'CANCELLED'}
        try:
            _commit(context, read[0])
            _conflicts.pop(key, None)
        except (ValueError, RuntimeError) as error:
            self.report({'WARNING'}, str(error))
            _redraw(context)
            return {'CANCELLED'}
        try:
            simulation_controls._start(context)
        except (ValueError, RuntimeError) as error:
            simulation_controls._remember(scene, error)
            self.report({'WARNING'}, str(error))
        _redraw(context)
        return {'FINISHED'}


@persistent
def clear(*_):
    for scene in bpy.data.scenes:
        draft = _drafts.get(_key(scene))
        if draft:
            api.set_edit_lock(scene, draft.old_lock)
    _drafts.clear()
    _conflicts.clear()
    _edits.clear()


_classes = (GPW_MirrorSeam, GPW_MirrorSettings, GPW_OT_mirror_action, GPW_OT_mirror_edit_confirm)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.gpw_mirror = PointerProperty(type=GPW_MirrorSettings)
    for hook in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        hook.append(clear)


def unregister():
    for hook in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        hook.remove(clear)
    clear()
    del bpy.types.Scene.gpw_mirror
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
