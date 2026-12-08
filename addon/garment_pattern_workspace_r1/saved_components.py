"""Portable checkpoints for build-02's synchronous, editable constraint groups."""
import hashlib
import math
from copy import deepcopy
from dataclasses import asdict

import numpy as np

from . import live_cloth as cloth, sewing_history
from .cloth_crossing import _Tree
from .grab_constraints import FrozenContacts
from .panel_contacts import Pair

VERSION = ('gpw/tryon/2', 'coupled-cloth-groups/1')
COLLIDERS = ('internal_crossing', 'crossing', 'group_brush_contact', 'group_self_contact', 'floor_crossing')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unsupported(run):
    if run is None or run.state not in (cloth.RUNNING, cloth.PAUSED) or not run.groups:
        return '没有可记录的已发布试衣帧。'
    if run.native:
        return '布组含 Blender Cloth 私有点缓存。其积分历史尚不能从工程内记录无损恢复。'
    return ''


def _signature(group):
    """Hash the rebuilt directed stations, dart banks, crease signs and button shores."""
    h = hashlib.sha256()
    for row in (*group.lanes, *group.darts, *group.pleats, *group.fasteners):
        value = asdict(row)
        value.pop('closed', None)
        value.pop('name', None)
        h.update(repr(value).encode())
    h.update(repr(group.stitches).encode())
    h.update(np.asarray(group.triangles, dtype='<i4').tobytes())
    h.update(np.asarray(group.points, dtype='<f8').tobytes())
    return h.hexdigest()


def _trees(cross):
    return None if cross.trees is None else {k: t.ids for k, t in cross.trees.items()}


def _set_trees(cross, state):
    if state is None:
        cross.trees = None
        return
    require(state.keys() == cross.pieces.keys(), '碰撞树的裁片集合与约束不符。')
    if cross.trees is not None and all(ids.dtype == np.int32 and np.array_equal(ids, cross.trees[key].ids)
                                       for key, ids in state.items()):
        return
    size = 1 << (max(map(len, cross.pieces.values()))-1).bit_length()
    trees = {}
    for key, ids in state.items():
        faces = cross.pieces[key]
        require(ids.dtype == np.int32 and ids.shape == (size,)
                and np.array_equal(np.sort(ids[:len(faces)]), faces)
                and np.all(ids[len(faces):] == -1), '碰撞树的叶序或三角归属无效。')
        tree = object.__new__(_Tree)
        tree.ids = ids
        trees[key] = tree
    cross.trees = trees


def _colliders(sol):
    aliases, values = {}, {}
    seen = {}
    for name in COLLIDERS:
        collider = getattr(sol, name)
        key = None if collider is None else seen.setdefault(id(collider), name)
        aliases[name] = key
        if key == name:
            values[name] = collider
    return aliases, values


def _collision_record(sol):
    aliases, values = _colliders(sol)
    stored = {}
    for name, collider in values.items():
        wrapper = isinstance(collider, FrozenContacts)
        cross = collider.contact if wrapper else collider
        stored[name] = (cross.pairs, _trees(cross), collider.static if wrapper else None)
    return aliases, stored


def _set_collisions(sol, record):
    aliases, values = _colliders(sol)
    saved_aliases, entries = record
    require(aliases == saved_aliases and values.keys() == entries.keys(), '碰撞器类型或共用关系已改变。')
    for name, collider in values.items():
        pairs, trees, static = entries[name]
        wrapper = isinstance(collider, FrozenContacts)
        cross = collider.contact if wrapper else collider
        require(cross.pairs == pairs, '布面碰撞的有向片对与源状态不符。')
        if wrapper:
            require(_vectors(static, collider.static.shape), '冻结障碍顶点状态无效。')
            collider.static = static.copy()
        else:
            require(static is None, '布面出现无归属的冻结障碍。')
        _set_trees(cross, trees)


def capture_grab_history(run):
    """Remember the contact ordering and sewing targets at the start of a reversible gesture."""
    solvers = []
    for obj, solver in run.solvers.items():
        if obj in run.native and solver is run.native[obj]:
            continue
        colliders = tuple(getattr(solver, name) for name in COLLIDERS)
        solvers.append((solver, colliders, deepcopy(_collision_record(solver)), solver.split_ground_contact))
    pairs = {key: (pair, pair.capture, deepcopy(_trees(pair.cross)))
             for key, pair in run.layer_contacts.pairs.items()}
    targets = {key: link.target for key, link in run.fasteners.items()}
    return solvers, pairs, dict(run.layer_contacts.last), targets


def restore_grab_history(run, history):
    solvers, pairs, last, targets = history
    for solver, colliders, data, split in solvers:
        for name, collider in zip(COLLIDERS, colliders):
            setattr(solver, name, collider)
        _set_collisions(solver, data)
        solver.split_ground_contact = split
    restored = {}
    for key, (pair, distance, trees) in pairs.items():
        pair.capture = distance
        _set_trees(pair.cross, trees)
        restored[key] = pair
    run.layer_contacts.pairs = restored
    run.layer_contacts.last = last
    for key, target in targets.items():
        run.fasteners[key].target = target


def _vectors(a, shape):
    return isinstance(a, np.ndarray) and a.dtype == np.float64 and a.shape == shape and np.isfinite(a).all()


def _checkpoint(sol, data):
    require(isinstance(data, tuple) and len(data) == (6 if sol.hinges is not None else 5), '褶裥时钟与求解组不符。')
    q, v = data[:2]
    require(_vectors(q, sol.x.shape) and _vectors(v, sol.velocity.shape), '节点位置或速度无效。')
    require(all(type(x) in (float, int, np.float64) and math.isfinite(x) and x >= 0 for x in data[2:-1]),
            '收线进度或折叠时钟无效。')
    require(len(data[-1]) == len(sol.thread_lengths) and all(_vectors(t, ref.shape) and (t >= 0).all()
            for t, ref in zip(data[-1], sol.thread_lengths)), '逐站目标线长无效。')


def _expected_fixed(sol, group, frozen):
    local = [np.arange(first, first + count) for pid, first, count in group.pieces if pid in frozen]
    return np.unique(np.concatenate([sol.permanent_fixed, *local]))


def _links(run, doc):
    rows = doc.get('fastener_pairs', {})
    require(rows.keys() == run.fasteners.keys(), '扣子与扣眼的配对已改变。')
    out = {}
    for key, link in run.fasteners.items():
        require(type(link.closed) is bool and link.closed is rows[key]['closed'], '文档和当前试衣的扣合状态不一致。')
        require(math.isfinite(link.target) and link.target >= link.stem, '扣件的当前目标缝脚无效。')
        out[key] = link.closed, link.target
    return out


def _common(run, state, frame):
    require(type(state['frame']) is int and 1 <= frame == state['frame'] <= run.scene.frame_end, '试衣帧号无效。')
    require(isinstance(state['ground'], (bool, np.bool_)) and type(state['layer_enabled']) is bool, '层序或地面开关无效。')
    cloth._validated_levels(state['levels'], run.surfaces)
    for name, source in [('frozen',run.surfaces), ('released',run.pin_bindings)]:
        ids = state[name]
        require(isinstance(ids, tuple) and len(set(ids)) == len(ids) and set(ids).issubset(source),
                '冻结片或释放固定点的归属无效。')
    for pid, velocity in state['motion'].items():
        require(pid in run.surfaces and _vectors(velocity, (len(run.surfaces[pid][0]), 3)), '放针时的材料速度无效。')
    last = state['contacts_last']
    require(isinstance(last, dict) and set(last).issubset({'groups','affected'}) and
            all(type(v) is int and v >= 0 for v in last.values()), '跨片接触计数无效。')


def capture(run, document):
    groups = []
    for obj, group in run.groups:
        solver = run.solvers[obj]
        data = solver.checkpoint()
        _checkpoint(solver, data)
        require(np.array_equal(solver.fixed, _expected_fixed(solver, group, run.frozen)), '冻结顶点与裁片不符。')
        require(isinstance(solver.split_ground_contact, (bool, np.bool_)), '分组地面接触标志无效。')
        groups.append(dict(pieces=group.pieces, constraints=_signature(group), checkpoint=data,
                           fixed=solver.fixed.copy(), split=solver.split_ground_contact,
                           collisions=_collision_record(solver), **sewing_history.capture(solver)))
    state = dict(frame=run.frame, groups=groups, latches=_links(run, document),
                 frozen=tuple(sorted(run.frozen)), released=tuple(sorted(run.released_pins)),
                 motion=dict(run.release_motion), levels=dict(run.layer_levels), layer_enabled=run.layer_enabled,
                 ground=getattr(run, 'using_ground_solver', False), contacts_last=dict(run.layer_contacts.last),
                 pairs={ids:(pair.capture, _trees(pair.cross)) for ids,pair in run.layer_contacts.pairs.items()})
    _common(run, state, run.frame)
    return state


def install(run, state, frame):
    """Only called on an isolated candidate; changing this run never touches the current cloth."""
    require(not unsupported(run), '试衣使用了不兼容的求解组。')
    _common(run, state, frame)
    groups = state['groups']
    require(len(groups) == len(run.groups), '活动求解组数量已改变。')
    released = set(state['released'])
    freed = set(run.released_pins)
    require(freed.issubset(released), '重新固定的针需要从新的试衣会话恢复。')
    for (obj, group), entry in zip(run.groups, groups):
        sol = run.solvers[obj]
        require(entry['pieces'] == group.pieces and entry['constraints'] == _signature(group),
                '裁片分组、原始节点、缝线方向或扣件的材料支点已改变。')
        sewing_history.install(sol, entry)
        _checkpoint(sol, entry['checkpoint'])
        sol.restore(entry['checkpoint'])
        if sol.pins is not None:
            freed.update(sol.pins.release(released))
        aliases, entries = entry['collisions']
        internal = aliases['internal_crossing']
        if internal is not None:
            own = {pid for pid, _, _ in group.pieces}
            for a,b in entries[internal][0]:
                if a == b and a in own:
                    cloth._watch_moving_piece(sol, group, a)
    require(freed == released, '已放固定点无法按原归属恢复。')
    run.released_pins.update(freed)
    run.release_motion = dict(state['motion'])
    run.frozen = set(state['frozen'])
    cloth._apply_frozen(run)
    for (obj, group), entry in zip(run.groups, groups):
        sol = run.solvers[obj]
        fixed = entry['fixed']
        require(fixed.dtype.kind in 'iu' and np.array_equal(fixed, sol.fixed), '冻结顶点与裁片范围不符。')
        require(isinstance(entry['split'], (bool, np.bool_)), '分组地面接触标志无效。')
        _set_collisions(sol, entry['collisions'])
        sol.split_ground_contact = entry['split']
        # Setting the freeze mask clears velocities at constrained vertices.
        # Restore the committed velocity after rebuilding the constraint response.
        sol.restore(entry['checkpoint'])
        cloth._set_points(obj, sol.x)
    current = _links(run, run.fastener_document or run.document)
    require(current.keys() == state['latches'].keys(), '扣件集合已改变。')
    for key, (closed, target) in state['latches'].items():
        link = run.fasteners[key]
        require(type(closed) is bool and closed is link.closed and math.isfinite(target) and target >= link.stem,
                '扣子开合或缝脚目标与工程不符。')
        link.target = target
    run.layer_levels = cloth._validated_levels(state['levels'],run.surfaces)
    run.layer_enabled = state['layer_enabled']
    run.layer_contacts.last = dict(state['contacts_last'])
    panels = {p.pid: (i, p) for i,p in enumerate(run.layer_contacts.panels)}
    restored_pairs = {}
    for (aid,bid),(distance,trees) in state['pairs'].items():
        i,a = panels[aid]
        j,b = panels[bid]
        require(i < j and .006 <= distance <= .025, '跨片接触顺序或捕获距离无效。')
        pair = run.layer_contacts.pairs.get((aid, bid))
        if pair is None:
            pose = np.vstack((run.solvers[a.obj].x[a.segment], run.solvers[b.obj].x[b.segment]))
            pair = Pair(a, b, pose)
        pair.capture = distance
        _set_trees(pair.cross, trees)
        restored_pairs[aid,bid] = pair
    run.layer_contacts.pairs = restored_pairs
    run.using_ground_solver = state['ground']
    run.surfaces = cloth._evaluate(run, frame)
    run.frame = frame

