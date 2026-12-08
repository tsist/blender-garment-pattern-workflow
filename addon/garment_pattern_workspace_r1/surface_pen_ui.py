"""Interactive drawing and editing of a paper-space line from either viewport."""

from copy import deepcopy
from dataclasses import dataclass, field
from math import dist
from uuid import uuid4

from . import api, geometry, internal_lines, internal_ui, live_cloth, placement_view, workspace
from . import snapping
from . import surface_pen_core as core
from . import surface_pen_guides as guides

TOOL = 'SURFACE_PEN'
_STATES = {}
_DRAFT = (.70, .93, 1., 1.)
_ACTIVE = (1., .84, .36, 1.)
_BAD = (1., .36, .26, 1.)
_INK = (.05, .08, .12, 1.)
_GUIDE = (.49, .83, 1., 1.)
_HISTORY_FIELDS = ('record', 'repair', 'style', 'line', 'point', 'edge')


@dataclass
class State:
    mode: str = 'SELECT'
    style: str = 'LINE'
    record: dict | None = None
    repair: dict | None = None
    revision: int = 0
    line: str = ''
    point: str = ''
    edge: str = ''
    undo: list = field(default_factory=list)
    redo: list = field(default_factory=list)
    target: guides.Target | None = None
    pid: str = ''
    message: str = ''
    error: str = ''
    fixed: tuple | None = None
    fixed_piece: str = ''
    cycle: int = 0
    mouse: tuple | None = None
    hover: tuple | None = None
    drag: 'Drag | None' = None
    options: tuple = ()
    section_key: tuple | None = None
    sections: tuple | None = None
    hover_path: tuple | None = None
    hover_key: tuple | None = None


@dataclass
class Drag:
    piece: str
    index: int
    pixel: tuple
    original: dict
    evaluated: dict
    revision: int
    temporary: bool
    close_on_click: bool = False
    staged: dict | None = None
    moved: bool = False


def _state(scene):
    return _STATES.setdefault(scene.as_pointer(), State())


def draft(context):
    return _state(context.scene)


def current_line(scene):
    state = _STATES.get(scene.as_pointer())
    return api.view(scene)['internal_lines'].get(state.line) if state else None


def clear(*_):
    _STATES.clear()


def active(context):
    return context.scene is not None and context.scene.gpw_ui.tool == TOOL


def pending(context):
    state = _STATES.get(context.scene.as_pointer()) if context.scene is not None else None
    return bool(state and (state.record or state.repair or state.drag))


def has_history(context, redo=None):
    if not active(context):
        return False
    state = _STATES.get(context.scene.as_pointer())
    if state is None:
        return False
    source = (state.undo or state.redo) if redo is None else (state.redo if redo else state.undo)
    return bool(source and state.revision == api.view(context.scene)['revision'])


def forget_histories(*_):
    """Retire transient redo when Blender changes its native undo history."""
    for state in _STATES.values():
        state.undo.clear()
        state.redo.clear()


def button_active(context, action):
    state = draft(context)
    if action in {'BEGIN', 'SELECT', 'INSERT', 'REBIND'}:
        return state.mode == {'BEGIN': 'DRAW'}.get(action, action)
    if action in {'STRAIGHT', 'SMOOTH'}:
        return state.style == {'STRAIGHT': 'LINE'}.get(action, action)
    record = state.record or state.repair
    return action == 'CLOSED' and bool(record and record['closed'])


def _redraw(context):
    from . import canvas

    canvas.redraw(context)


def _id(prefix):
    return f'{prefix}-{uuid4().hex}'


def _xy(point):
    return point['x'], point['y']


def _unlocked(context, pid, role):
    return workspace.is_visible(context, pid, role) and not workspace.is_locked(context, pid, role)


def _ensure_editable(context, record, revision):
    if live_cloth.state(context.scene) == 'RUNNING':
        raise ValueError('请先暂停模拟。')
    if api.view(context.scene)['revision'] != revision:
        raise ValueError('纸样已改变，请取消本次草稿后重试。')
    role = workspace.role(context)
    if not _unlocked(context, record['piece'], role or '3D'):
        raise ValueError('请先解除当前裁片的隐藏或锁定。')


def _evaluate(doc, record):
    return internal_ui._evaluate(doc, record)


def _history_snapshot(state):
    mode = 'DRAW' if state.record is not None or state.mode == 'DRAW' else 'SELECT'
    return deepcopy(dict(mode=mode, **{key: getattr(state, key) for key in _HISTORY_FIELDS}))


def _remember(state, revision=None):
    if revision is not None and revision != state.revision:
        state.undo.clear()
        state.revision = revision
    state.undo.append(_history_snapshot(state))
    state.redo.clear()


def history(context, redo):
    if not has_history(context, redo):
        return False
    state = draft(context)
    source, destination = (state.redo, state.undo) if redo else (state.undo, state.redo)
    destination.append(_history_snapshot(state))
    for key, value in source.pop().items():
        setattr(state, key, value)
    record = state.record or state.repair
    state.error = _evaluate(api.view(context.scene), record)['message'] if record else ''
    state.target, state.hover, state.drag, state.message = None, None, None, ''
    _redraw(context)
    return True


def export_pending(scene):
    state = _STATES.get(scene.as_pointer())
    if state is None or not (state.record or state.repair):
        return None
    return deepcopy({key: getattr(state, key) for key in
                     ('mode', 'style', 'record', 'repair', 'revision', 'line', 'point', 'edge', 'undo', 'redo')})


def restore_pending(scene, data):
    doc = api.view(scene)
    record = data.get('record') or data.get('repair')
    if (not record or record.get('piece') not in doc['pieces']
            or data.get('revision') != doc['revision']):
        return False
    state = State(**deepcopy(data))
    for stack in (state.undo, state.redo):
        # Older temporary recovery files stored only the record.
        for index, snapshot in enumerate(stack):
            if snapshot is None or 'piece' in snapshot:
                normalized = _history_snapshot(state)
                normalized['record'] = snapshot if state.record is not None else None
                normalized['repair'] = snapshot if state.repair is not None else None
                stack[index] = normalized
    _STATES[scene.as_pointer()] = state
    return True


def _finish(context, record, revision):
    from . import mirror_ui

    _ensure_editable(context, record, revision)
    state = draft(context)
    if len(record['points']) < (3 if record['closed'] else 2):
        raise ValueError('闭合线至少三点。' if record['closed'] else '开放线至少两点。')
    request = {'record': record}
    preview = api.preview_surface_line(context.scene, request, actor='ui')
    if not preview['valid']:
        raise ValueError(preview['message'])
    action = mirror_ui.local_line_action(context, {'op': 'put', 'record': record})
    if action.get('local_only'):
        mirror_ui.commit_edit(context, {'expected_revision': revision, 'line_actions': [action]})
    else:
        api.commit_surface_line(context.scene, dict(request, expected_state=preview['expected_state']), actor='ui')
    state.line = record['id']
    state.mode, state.record, state.repair = 'SELECT', None, None
    state.undo.clear()
    state.redo.clear()
    state.target, state.error, state.message = None, '', ''
    workspace.clear_session_recovery(context.scene)


def _new_record(doc, pid):
    names = {row['name'] for row in doc['internal_lines'].values() if row['piece'] == pid}
    number = 1
    while (name := f'款式线 {number}') in names:
        number += 1
    return dict(id=_id('line'), piece=pid, name=name, points=[], edges=[], closed=False)


def _extend(record, style, target=None, *, close=False):
    old_points, old_edges = record['points'], record['edges']
    points = [_xy(point) for point in old_points]
    binds = [point.get('bind') for point in old_points]
    point_ids = [point['id'] for point in old_points]
    edge_ids = [edge['id'] for edge in old_edges]
    kinds = [edge['kind'] for edge in old_edges]
    if target is not None:
        points.append(target.xy)
        binds.append(target.bind)
        point_ids.append(_id('lp'))
    if len(points) == 1:
        only = dict(id=point_ids[0], x=points[0][0], y=points[0][1])
        if binds[0] is not None:
            only['bind'] = binds[0]
        return dict(record, points=[only])
    if close or len(points) > 1:
        edge_ids.append(_id('le'))
        kinds.append(style)
    changed = core.construct_line(record['piece'], record['id'], record['name'], points, kinds,
                                  binds=binds, point_ids=point_ids, edge_ids=edge_ids, closed=close)
    # Keep prior explicit handles. A new segment only recalculates adjacent smoothing.
    keep = max(0, len(old_edges) - 1)
    changed['edges'][:keep] = deepcopy(old_edges[:keep])
    return changed


def _select(context, doc, line, point='', edge=''):
    state = draft(context)
    if state.line != line:
        state.fixed, state.fixed_piece = None, ''
        if state.record is None and state.repair is None:
            state.undo.clear()
            state.redo.clear()
    state.line, state.point, state.edge = line, point, edge
    evaluated = doc['internal_lines'].get(line)
    if evaluated and not pending(context):
        workspace.request_selection(context, evaluated['piece'])


def _editable(context, doc, state):
    record = state.record or state.repair
    if record is None and state.line:
        record = internal_ui._source(context.scene, state.line)
    if record is None:
        raise ValueError('请先选中一条片内线。')
    revision = state.revision if pending(context) else doc['revision']
    _ensure_editable(context, record, revision)
    return record, revision


def _change(context, doc, state, record, revision):
    evaluated = _evaluate(doc, record)
    if state.record is not None:
        _remember(state)
        state.record = record
    elif not evaluated['valid'] or state.repair is not None:
        _remember(state, revision)
        state.repair, state.revision = record, revision
        if evaluated['valid']:
            _finish(context, record, revision)
    else:
        _finish(context, record, revision)
    state.error = '' if evaluated['valid'] else evaluated['message']


def _replace_point(record, index, target):
    changed = deepcopy(record)
    internal_ui._move_point(changed, index, target.xy)
    candidate = changed['points'][index]
    if target.bind is None:
        candidate.pop('bind', None)
    else:
        candidate['bind'] = target.bind
    return changed


def action(context, action):
    state = draft(context)
    try:
        if action in {'BEGIN', 'SELECT'}:
            if pending(context):
                raise ValueError('请先完成这条草稿，或放弃后重新起笔。')
            state.mode = 'DRAW' if action == 'BEGIN' else 'SELECT'
            state.target, state.fixed, state.fixed_piece, state.error = None, None, '', ''
            state.undo.clear()
            state.redo.clear()
            if action == 'BEGIN':
                state.line, state.point, state.edge = '', '', ''
        elif action in {'STRAIGHT', 'SMOOTH'}:
            state.style = 'LINE' if action == 'STRAIGHT' else 'SMOOTH'
            record = state.record or state.repair
            if record is not None and state.edge:
                index = internal_ui._edge_index(record, state.edge)
                if index is not None:
                    kinds = [edge['kind'] for edge in record['edges']]
                    kinds[index] = state.style
                    replacement = core.construct_line(
                        record['piece'], record['id'], record['name'], [_xy(point) for point in record['points']],
                        kinds, binds=[point.get('bind') for point in record['points']],
                        point_ids=[point['id'] for point in record['points']],
                        edge_ids=[edge['id'] for edge in record['edges']], closed=record['closed'])
                    changed = deepcopy(record)
                    changed['edges'][index] = replacement['edges'][index]
                    _change(context, api.view(context.scene), state, changed, state.revision)
        elif action == 'CLOSED':
            if state.record is None or len(state.record['points']) < 3:
                raise ValueError('请先画至少三个点。')
            _remember(state)
            if state.record['closed']:
                state.record = deepcopy(state.record)
                state.record['closed'] = False
                state.record['edges'].pop()
            else:
                state.record = _extend(state.record, state.style, close=True)
        elif action == 'FINISH':
            record = state.record or state.repair
            if record is None:
                state.mode = 'SELECT'
            else:
                _finish(context, record, state.revision)
        elif action == 'CANCEL':
            state.mode, state.record, state.repair = 'SELECT', None, None
            state.drag = None
            state.target, state.fixed, state.fixed_piece, state.message, state.error = None, None, '', '', ''
            state.undo.clear()
            state.redo.clear()
            workspace.clear_session_recovery(context.scene)
        elif action in {'UNDO', 'REDO'}:
            if not history(context, action == 'REDO'):
                return {'CANCELLED'}
        elif action == 'INSERT':
            doc = api.view(context.scene)
            _editable(context, doc, state)
            state.mode = 'INSERT'
        elif action in {'UNBIND', 'REBIND'}:
            doc = api.view(context.scene)
            record, revision = _editable(context, doc, state)
            index = internal_ui._point_index(record, state.point)
            if index is None:
                raise ValueError('请先选择点。')
            if action == 'REBIND':
                state.mode = 'REBIND'
            else:
                evaluated = _evaluate(doc, record)
                if not record['points'][index].get('bind'):
                    raise ValueError('当前点已是自由点。')
                changed = _replace_point(record, index, guides.Target(_xy(evaluated['points'][index])))
                _change(context, doc, state, changed, revision)
        else:
            return {'CANCELLED'}
    except (ValueError, KeyError, RuntimeError) as exc:
        state.error = str(exc)
        _redraw(context)
        return {'CANCELLED'}
    _redraw(context)
    return {'FINISHED'}


def _pick(context, doc, pixel, pid=None, *, selection_slop=False):
    if workspace.role(context) == '3D':
        ids = guides.visible_ids(context, doc)
        hit = core.pick_view(context, doc, pixel, visible_ids=ids, locked_piece=pid)
        if hit.status == 'HIT':
            return hit.piece_id, hit.paper, ''
        if hit.status == 'MISS' and selection_slop:
            # A glyph is pickable across a rasterized edge; new free points
            # still require a direct cloth hit at the event position.
            for dx, dy in ((1.5, 0.), (-1.5, 0.), (0., 1.5), (0., -1.5)):
                nearby = core.pick_view(context, doc, (pixel[0] + dx, pixel[1] + dy),
                                        visible_ids=ids, locked_piece=pid)
                if nearby.status == 'HIT':
                    return nearby.piece_id, nearby.paper, ''
        reasons = {'BLOCKED': '该处布面被遮挡，请转动视角或独显裁片。',
                   'HIDDEN': '当前裁片已隐藏，显示后可继续。',
                   'STALE': '暂停帧的布面已过期，请更新布面后继续。',
                   'RUNNING': '请先暂停模拟。'}
        miss = '在首点锁定的裁片上继续。' if pid else '将光标移到可见布面。'
        return None, None, reasons.get(hit.status, miss)
    if doc['pieces']:
        from . import canvas

        paper = canvas._paper(context.region, context.region_data, pixel)
        if paper is not None:
            if pid is None:
                radius = canvas._pick_radius(context.region, context.region_data, pixel, paper)
                _, _, hits = canvas._pick_pieces(context, paper, radius)
                pid = next(iter(reversed(hits)), None)
            if pid in doc['pieces']:
                return pid, snapping.subtract(paper, doc['pieces'][pid]['layout']), ''
    return None, None, ''


def _record_points(record, exclude=None):
    return [_xy(point) for index, point in enumerate(record['points']) if index != exclude] if record else []


def _hit(context, doc, pixel, pid, records, *, insert=False):
    """Use the displayed lines for picking and the material chart for exact subdivision."""
    role = workspace.role(context)
    selected = draft(context).line
    ids = guides.visible_ids(context, doc)
    visible = role == '3D'
    guesses = []
    for record in records:
        if record['piece'] != pid or not _unlocked(context, pid, role):
            continue
        line_id = record['id']
        active = line_id == selected
        if not insert:
            for point in record['points']:
                xy = _xy(point)
                at = guides.project(context, doc, pid, xy)
                if (at is not None and (gap := dist(pixel, at)) <= 9.
                        and (not visible or guides.visible_boundary(
                             context, doc, pid, xy, point.get('bind', {}).get('side', {}).get('edge'), ids=ids)
                             is not None)):
                    guesses.append((0, gap, not active, line_id, point['id'], ''))
        for index, edge in enumerate(record['edges']):
            path = geometry.sample_edge(record, index, .6)
            screen = [guides.project(context, doc, pid, xy) for xy in path]
            for xy0, xy1, a, b in zip(path, path[1:], screen, screen[1:]):
                if a is None or b is None:
                    continue
                at, ratio = snapping.nearest_on_segment(pixel, a, b)
                gap = dist(at, pixel)
                if gap > 7.:
                    continue
                local = snapping.add(xy0, snapping.scale(snapping.subtract(xy1, xy0), ratio))
                if visible and guides.project(context, doc, pid, local, visible=True, ids=ids) is None:
                    continue
                guesses.append((1, gap, not active, line_id, '', edge['id']))
    return min(guesses)[-3:] if guesses else None


def _resolve_aim(context, event, pixel, *, operation=None):
    doc, state = api.view(context.scene), draft(context)
    record = state.record or state.repair or current_line(context.scene)
    locked = operation.piece if operation else (
        record['piece'] if record and (pending(context) or state.mode in {'INSERT', 'REBIND'}) else None)
    pid, xy, problem = _pick(context, doc, pixel, locked,
                             selection_slop=operation is None and state.mode in {'SELECT', 'INSERT'})
    state.pid = pid or locked or ''
    state.target, state.message, state.options = None, problem, ()
    if xy is None or not _unlocked(context, pid, workspace.role(context)):
        if xy is not None:
            state.message = '当前裁片已锁定。'
        return doc, None, None
    if state.fixed_piece and pid != state.fixed_piece:
        state.fixed, state.fixed_piece = None, ''
    if operation is None and state.mode in {'SELECT', 'INSERT'}:
        return doc, pid, xy
    points = _record_points(operation.evaluated if operation else record, operation.index if operation else None)
    if len(points) > 1:
        origins = [(point, f'第 {i + 1} 点') for i, point in enumerate(points)]
    else:
        origins = [(point, '前一点') for point in points]
    close = points[0] if state.mode == 'DRAW' and operation is None and len(points) >= 3 else None
    bound = operation.original['points'][operation.index].get('bind') if operation else None
    no_snap, force = event.alt, event.shift
    state.options, state.message = guides.options(
        context, doc, pid, xy, pixel, origins=origins, fixed=state.fixed, no_snap=no_snap,
        force=force, close=close, only_edges=state.mode == 'REBIND', bound=bound,
        exclude_line=operation.original['id'] if operation else None,
        exclude_point=operation.original['points'][operation.index]['id'] if operation else None)
    if state.options:
        state.target = state.options[state.cycle % len(state.options)]
    return doc, pid, xy


def observe(context, event, pixel, inside=True):
    if not active(context) or context.region_data is None:
        return
    state = draft(context)
    if state.drag is not None:
        return
    old = state.pid, state.target, state.hover, state.message
    if not inside or pixel is None:
        state.target, state.hover, state.message = None, None, ''
    else:
        if state.mouse is None or dist(state.mouse, pixel) > 4.:
            state.mouse, state.cycle = tuple(pixel), 0
        doc, pid, _ = _resolve_aim(context, event, pixel)
        state.hover = None
        if pid and state.mode != 'REBIND':
            record = state.record or state.repair
            if record or state.mode != 'DRAW' or (workspace.role(context) == '3D' and not event.alt):
                records = [_render_data(doc, state, record)[0]] if record else doc['internal_lines'].values()
                state.hover = _hit(context, doc, pixel, pid, records, insert=state.mode == 'INSERT')
                if _selects_existing_body(context, event, state, state.hover):
                    state.target = None
                    state.message = '单击选中已有款式线'
    if old != (state.pid, state.target, state.hover, state.message):
        _redraw(context)


def _pick_record(context, doc, state, pid, pixel):
    record = state.record or state.repair
    choices = [_evaluate(doc, record)] if record else doc['internal_lines'].values()
    return _hit(context, doc, pixel, pid, choices, insert=state.mode == 'INSERT')


def _selects_existing_body(context, event, state, hit):
    return (workspace.role(context) == '3D' and state.mode == 'DRAW' and state.record is None
            and state.repair is None and not (event.alt or event.shift) and hit is not None and not hit[1]
            and (state.target is None or state.target.kind != 'LINE_POINT'))


def _insert(context, doc, state, record, revision, edge, xy):
    evaluated = _evaluate(doc, record)
    index = internal_ui._edge_index(evaluated, edge)
    t = internal_ui._nearest_t(evaluated, index, xy)
    if not .001 < t < .999:
        raise ValueError('请在两端之间补点。')
    point = _id('lp')
    changed = internal_lines.split(record, evaluated, edge, t, point, _id('le'))
    _change(context, doc, state, changed, revision)
    state.point = point
    state.edge = ''
    state.mode = 'DRAW' if state.record else 'SELECT'


def _begin_point_drag(context, doc, state, hit, pixel):
    line, point, edge = hit
    _select(context, doc, line, point, edge)
    state.target, state.error, state.message = None, '', ''
    if not point:
        _redraw(context)
        return {'FINISHED'}, None
    record, revision = _editable(context, doc, state)
    evaluated = _evaluate(doc, record)
    index = internal_ui._point_index(evaluated, point)
    if index is None:
        return {'FINISHED'}, None
    closing = (index == 0 and bool(state.record) and not record['closed']
               and len(record['points']) >= 3 and workspace.role(context) == '3D')
    drag = Drag(record['piece'], index, pixel, record, evaluated, revision, bool(state.record or state.repair), closing)
    state.drag = drag
    _redraw(context)
    return {'RUNNING_MODAL'}, drag


def start(context, event, pixel):
    if not active(context) or event.ctrl or event.oskey or context.region_data is None:
        return None, None
    state = draft(context)
    if live_cloth.state(context.scene) == 'RUNNING':
        return {'FINISHED'}, None
    if state.mouse is None or dist(state.mouse, pixel) > 4.:
        state.mouse, state.cycle = tuple(pixel), 0
    role = workspace.role(context)
    try:
        doc, pid, xy = _resolve_aim(context, event, pixel)
        if not pid or xy is None:
            _redraw(context)
            return {'FINISHED'}, None
        if state.mode == 'REBIND':
            record, revision = _editable(context, doc, state)
            index = internal_ui._point_index(record, state.point)
            if state.target is None or index is None:
                raise ValueError('请选择同片可见净边。')
            changed = _replace_point(record, index, state.target)
            _change(context, doc, state, changed, revision)
            state.mode = 'DRAW' if state.record else 'SELECT'
        else:
            hit = _pick_record(context, doc, state, pid, pixel)
            if _selects_existing_body(context, event, state, hit):
                state.mode = 'SELECT'
                return _begin_point_drag(context, doc, state, hit, pixel)
            if state.mode == 'INSERT':
                if not hit or not hit[2]:
                    raise ValueError('请点击这条片内线需要补点的位置。')
                record, revision = _editable(context, doc, state)
                if hit[0] != record['id']:
                    raise ValueError('请在选中片内线上补点。')
                _insert(context, doc, state, record, revision, hit[2], xy)
            elif hit and (state.mode != 'DRAW' or state.record is not None):
                return _begin_point_drag(context, doc, state, hit, pixel)
            elif state.mode == 'DRAW' and role == '3D':
                if state.record and state.record['closed']:
                    raise ValueError('草稿已闭合，可拖点或按 Enter 完成。')
                if state.record is not None:
                    _ensure_editable(context, state.record, state.revision)
                if state.record is None:
                    if not workspace.request_selection(context, pid):
                        raise ValueError('请先完成当前正在编辑的工具。')
                    _remember(state, doc['revision'])
                    state.record, state.revision = _new_record(doc, pid), doc['revision']
                    state.line = state.record['id']
                else:
                    _remember(state)
                target = state.target or guides.Target(tuple(xy))
                if target.kind == 'CLOSE':
                    state.record = _extend(state.record, state.style, close=True)
                else:
                    state.record = _extend(state.record, state.style, target)
                    state.point = state.record['points'][-1]['id']
                state.edge, state.target, state.error = '', None, ''
                if len(state.record['points']) >= 2:
                    evaluated = _render_data(doc, state, state.record)[0]
                    state.error = '' if evaluated['valid'] else evaluated['message']
            else:
                _select(context, doc, '')
    except (ValueError, KeyError, RuntimeError) as exc:
        state.error = str(exc)
    _redraw(context)
    return {'FINISHED'}, None


def modal(context, event, pixel, inside, drag):
    state = draft(context)
    if event.type == 'ESC' or not active(context) or state.drag is not drag:
        state.drag, state.target, state.error = None, None, ''
        _redraw(context)
        return {'CANCELLED'}
    release = event.type == 'LEFTMOUSE' and event.value == 'RELEASE'
    adjust = event.type in {'MOUSEMOVE', 'LEFT_ALT', 'RIGHT_ALT', 'LEFT_SHIFT', 'RIGHT_SHIFT', 'TAB'}
    if not (adjust or release):
        return {'PASS_THROUGH'}
    try:
        if event.type == 'TAB' and event.value == 'PRESS':
            state.cycle += -1 if event.shift else 1
        elif state.mouse is None or dist(state.mouse, pixel) > 4.:
            state.mouse, state.cycle = tuple(pixel), 0
        if inside and (drag.moved or dist(pixel, drag.pixel) > 4.):
            drag.moved = True
            doc, _, _ = _resolve_aim(context, event, pixel, operation=drag)
            drag.staged = None
            if state.target is not None:
                drag.staged = _replace_point(drag.original, drag.index, state.target)
                proposal = _evaluate(doc, drag.staged)
                state.error = '' if proposal['valid'] else proposal['message']
        if release:
            if inside and drag.moved and drag.staged is not None:
                _change(context, api.view(context.scene), state, drag.staged, drag.revision)
            elif inside and not drag.moved and drag.close_on_click:
                _remember(state)
                state.record = _extend(state.record, state.style, close=True)
                state.error = ''
            state.drag, state.target = None, None
    except (ValueError, KeyError, RuntimeError) as exc:
        state.error = str(exc)
        if release:
            state.drag = None
    _redraw(context)
    return {'FINISHED'} if release else {'RUNNING_MODAL'}


def end_drag(context, drag=None):
    state = draft(context)
    if drag is None or state.drag is drag:
        state.drag, state.target = None, None
        _redraw(context)


def key(context, event):
    if not active(context) or event.value != 'PRESS':
        return False
    state = draft(context)
    if event.ctrl and event.type in {'Z', 'Y'}:
        return history(context, event.shift or event.type == 'Y')
    if event.type == 'ESC':
        if state.mode in {'INSERT', 'REBIND'}:
            state.mode = 'DRAW' if state.record else 'SELECT'
            state.target, state.error = None, ''
            _redraw(context)
            return True
        if pending(context) or state.mode == 'DRAW':
            action(context, 'CANCEL')
            return True
    if event.type in {'RET', 'NUMPAD_ENTER'} and pending(context):
        action(context, 'FINISH')
        return True
    if event.type in {'G', 'TAB'} and workspace.role(context) == '3D' and (state.mode != 'SELECT' or state.line):
        from . import canvas

        pixel = canvas._mouse(event, context.region)
        if event.type == 'TAB':
            state.cycle += -1 if event.shift else 1
            state.mouse = tuple(pixel)
        else:
            doc = api.view(context.scene)
            record = state.record or state.repair or current_line(context.scene)
            pid, xy, _ = _pick(context, doc, pixel, record['piece'] if record else None)
            if pid:
                picked = guides.reference(context, doc, pid, xy, pixel, _record_points(record))
                state.fixed = picked if picked != state.fixed else None
                state.fixed_piece = pid if state.fixed else ''
        observe(context, event, pixel)
        _redraw(context)
        return True
    return False


def _render_data(doc, state, record):
    key = doc['revision'], record
    if state.section_key != key:
        line = _evaluate(doc, record)
        if line['valid']:
            sections = tuple((False, path) for path in line['paths'])
            crossings = ()
        else:
            try:
                sections, crossings = core.line_sections(doc, record)
            except (ValueError, ArithmeticError):
                sections = tuple((True, path) for path in internal_ui._paths(line))
                crossings = ()
        state.section_key, state.sections = key, (line, sections, crossings)
    return state.sections


def _paper_paths(context, doc, pid, paths):
    return [[(guides.project(context, doc, pid, xy), 0.) for xy in path] for path in paths]


def _mark(at, clear, color, *, radius=5., square=False):
    if at is None or not clear(at):
        return
    if square:
        x, y = at
        box = x - radius, y - radius, x + radius, y + radius
        internal_ui._fill(box, _INK, 1.5)
        internal_ui._fill(box, color)
    else:
        placement_view._screen_disk(at, radius + 2., _INK)
        placement_view._screen_disk(at, radius, color)


def _edge_path(doc, pid, edge_id):
    piece = doc['pieces'][pid]
    index = internal_ui._edge_index(piece, edge_id)
    return geometry.sample_edge(piece, index, .2) if index is not None else ()


def _draw_target(context, role, label, doc, state, clear):
    target, pid = state.target, state.pid
    if not target or pid not in doc['pieces'] or not workspace.is_visible(context, pid, role):
        return
    at = guides.project(context, doc, pid, target.xy)
    if at is None or not clear(at):
        return
    if role == '2D' and target.edge and target.kind in {'EDGE', 'EDGE_ALIGN'}:
        path = _edge_path(doc, pid, target.edge)
        internal_ui._path_lines(_paper_paths(context, doc, pid, [path]), _GUIDE, True)
    if target.origin is not None:
        origin = guides.project(context, doc, pid, target.origin)
        if origin is not None:
            placement_view._screen_lines(((origin, at),), _INK, 3.8)
            placement_view._screen_lines(((origin, at),), _GUIDE, 1.6)
            _mark(origin, clear, _GUIDE, radius=3.)
    if state.fixed is not None:
        fixed = guides.project(context, doc, pid, state.fixed[0])
        if fixed is not None and clear(fixed):
            placement_view._screen_ring(fixed, 8., _GUIDE, 2.)
    _mark(at, clear, _ACTIVE if target.kind != 'FREE' else _DRAFT,
          radius=4.5, square=target.kind in {'POINT', 'NOTCH'})
    title = target.label
    if target.bind and target.kind in {'POINT', 'NOTCH'}:
        title += f' · {guides.describe_binding(target.bind)}'
    if len(state.options) > 1:
        title += f' · {state.cycle % len(state.options) + 1}/{len(state.options)}'
    if title:
        x, y = at[0] + 11., min(at[1] + 12., context.region.height - 30.)
        label(title, x, y, color=_DRAFT, background=True, limit=placement_view.overlay_width(context, context.region, y))


def _draw_line(context, role, doc, state, record, clear, label):
    line, sections, crossings = _render_data(doc, state, record)
    pid = line['piece']
    if role == '2D':
        inside = [path for outside, path in sections if not outside]
        outside = [path for outside, path in sections if outside]
        internal_ui._path_lines(_paper_paths(context, doc, pid, inside), _DRAFT if state.record else _ACTIVE, True)
        internal_ui._path_lines(_paper_paths(context, doc, pid, outside), _BAD, True)
    markers = crossings or ([line['issue_xy']] if not line['valid'] and line['issue_xy'] is not None else [])
    ids = guides.visible_ids(context, doc) if role == '3D' else None
    transition = ['离布' if next_outside else '回布'
                  for (outside, _), (next_outside, _) in zip(sections, sections[1:]) if outside != next_outside]
    crossing_labels = []
    for index, point in enumerate(markers):
        at = guides.project(context, doc, pid, point, visible=(role == '3D'), ids=ids)
        if role == '3D' and at is None and index < len(transition):
            # At the exact crossing, use the near inside sample to confirm visibility.
            for outside, path in sections:
                if not outside and min(dist(point, path[0]), dist(point, path[-1])) <= 1e-4:
                    near = path[1] if dist(point, path[0]) <= 1e-4 else path[-2]
                    delta = dist(point, near)
                    if delta > 1e-7:
                        sample = snapping.add(point, snapping.scale(snapping.subtract(near, point), min(.5, .12 / delta)))
                        if guides.project(context, doc, pid, sample, visible=True, ids=ids) is not None:
                            at = guides.project(context, doc, pid, point)
                            break
        internal_ui._draw_warning(at, clear)
        if role == '3D' and at is not None and clear(at) and index < len(transition):
            name = transition[index]
            crossing_labels.append((name, at[0] + (-29. if name == '离布' else 9.), max(at[1] - 25., 26.)))
    caption_positions = []
    for i, point in enumerate(line['points']):
        edge = point.get('bind', {}).get('side', {}).get('edge')
        at = guides.visible_boundary(context, doc, pid, _xy(point), edge, ids=ids)
        selected = point['id'] == state.point
        hovered = state.hover is not None and state.hover[1] == point['id']
        active_line = state.record is None and state.line == line['id']
        square = bool(point.get('bind'))
        color = _ACTIVE if active_line or selected or hovered else _DRAFT
        _mark(at, clear, color, radius=6.3 if selected else 4.3 if active_line or hovered else 3.2, square=square)
        if selected and at is not None and clear(at):
            placement_view._screen_disk(at, 2.35, (.99, .99, 1., 1.))
        if role == '3D' and at is not None and clear(at):
            caption_positions.append((selected, at))
        if (i == 0 and state.record and len(line['points']) >= 3 and not line['closed']
                and at is not None and clear(at)):
            placement_view._screen_ring(at, 9., _DRAFT, 1.8)
    if role == '2D' and state.edge:
        index = internal_ui._edge_index(line, state.edge)
        if index is not None:
            path = geometry.sample_edge(line, index, .35)
            internal_ui._path_lines(_paper_paths(context, doc, pid, [path]), _ACTIVE, True)
    if state.line == line['id'] and state.record is None and caption_positions:
        from . import mirror_ui

        _, caption = max(caption_positions)
        y = min(caption[1] + 19., context.region.height - 30.)
        name = line['name'] + (' · 仅本片' if mirror_ui.line_is_local(doc, line) else '')
        label(name, caption[0] + 11., y, size=12, color=_ACTIVE, background=True,
              limit=placement_view.overlay_width(context, context.region, y))
    for name, x, y in crossing_labels:
        label(name, x, y, size=12, color=_BAD, background=True,
              limit=placement_view.overlay_width(context, context.region, y))


def _hover_segment(state):
    record, target = state.record, state.target
    if state.mode != 'DRAW' or not record or record['closed'] or state.drag is not None or target is None:
        return None
    if dist(target.xy, _xy(record['points'][-1])) < 1e-6:
        return None
    key = record, state.style, target
    if state.hover_key != key:
        closed = target.kind == 'CLOSE'
        preview = _extend(record, state.style, None if closed else target, close=closed)
        at = len(preview['edges']) - 1
        state.hover_key, state.hover_path = key, geometry.sample_edge(preview, at, .3)
    return state.hover_path


def _hint(state, role):
    if state.mode == 'INSERT':
        return '在线段内补点 · Esc 返回'
    if state.mode == 'REBIND':
        return '点同片可见净边换绑 · Esc 返回'
    if state.mode == 'DRAW':
        direction = '直段' if state.style == 'LINE' else '平滑弧'
        if role == '2D':
            return f'{direction} · 左窗核对材料坐标，草稿可选点修正'
        if state.record is None:
            return f'{direction} · 点布面或节点起笔 · 点已有线身选中'
        return f'{direction} · 单击落点 · G 定参考 · Tab 切候选 · Alt 暂停 · Enter 完成'
    return '点选片内线或拖点 · 可从右窗开始新线'


def draw(context, role, label):
    if not active(context):
        return
    doc, state = api.view(context.scene), draft(context)
    clear = internal_ui._clear_area(context, role)
    record = state.record or state.repair
    if state.drag is not None and state.drag.staged is not None:
        record = state.drag.staged
    if record is None and state.line:
        record = internal_ui._source(context.scene, state.line)
    if record and record['piece'] in doc['pieces'] and workspace.is_visible(context, record['piece'], role):
        _draw_line(context, role, doc, state, record, clear, label)
        if role == '2D' and (path := _hover_segment(state)) is not None:
            internal_ui._path_lines(_paper_paths(context, doc, record['piece'], [path]), _GUIDE)
    _draw_target(context, role, label, doc, state, clear)
    text = state.error or state.message or _hint(state, role)
    label(text, 12, 12, color=_BAD if state.error else _DRAFT, background=True, limit=context.region.width)
