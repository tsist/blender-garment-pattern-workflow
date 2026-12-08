"""Numeric IPC for a single sewn material group. No executable serialization."""
import hashlib
import json
import os

import numpy as np

from . import live_cloth as cloth, live_handoff, sewing_history
from .grab_constraints import Grab
from .cloth_crossing import _Tree


class _MaterialMirror:
    """The UI retains exact physical state; build its local factor only for a synchronous step."""
    def __init__(self, solver, seed):
        object.__setattr__(self, '_solver', solver)
        object.__setattr__(self, '_values', {'x0': seed})
        object.__setattr__(self, '_model', None)

    def __getattr__(self, key):
        if self._model is None:
            if key in self._values:
                return self._values[key]
            solver = self._solver
            current = solver.x
            try:
                solver.x = self._values['x0']
                model = live_handoff.AreaLimited(solver)
            finally:
                solver.x = current
            if not np.isfinite(model.rest_area).all() or model.rest_area.min() <= 0:
                raise ValueError('本地恢复的材料静止面积无效')
            for name, value in self._values.items():
                setattr(model, name, value)
            object.__setattr__(self, '_model', model)
            self._values.clear()
        return getattr(self._model, key)

    def __setattr__(self, key, value):
        if self._model is None:
            self._values[key] = value
        else:
            setattr(self._model, key, value)


def _colliders(sol):
    seen = set()
    for name in ('internal_crossing', 'crossing', 'group_brush_contact', 'group_self_contact', 'floor_crossing'):
        value = getattr(sol, name)
        if value is not None and id(value) not in seen:
            seen.add(id(value))
            yield name, value


def _tree_state(sol):
    return {name: None if collider.trees is None else
            {key: tree.ids for key, tree in collider.trees.items()} for name, collider in _colliders(sol)}


def _install_trees(sol, states):
    colliders = dict(_colliders(sol))
    if set(colliders) != set(states):
        raise ValueError('布布碰撞组已改变，需从新会话重新提议')
    for name, order in states.items():
        collider = colliders[name]
        if order is None:
            collider.trees = None
            continue
        if set(order) != set(collider.pieces):
            raise ValueError('碰撞树面片归属与当前裁片不符')
        if collider.trees is not None and all(np.array_equal(order[p], collider.trees[p].ids) for p in order):
            continue
        rebuilt = {}
        depth = (max(map(len, collider.pieces.values()))-1).bit_length()
        for key, ids in order.items():
            if (ids.dtype != np.int32 or ids.shape != (1 << depth,) or (ids < -1).any()
                    or not np.array_equal(np.sort(ids[ids >= 0]), collider.pieces[key])):
                raise ValueError('材质碰撞树的三角索引无效')
            tree = object.__new__(_Tree)
            tree.ids = ids
            rebuilt[key] = tree
        collider.trees = rebuilt


def write(path, value):
    arrays = {}

    def encode(item):
        if isinstance(item, np.ndarray):
            key = str(len(arrays))
            if item.dtype.kind not in 'bifu' or not np.isfinite(item).all():
                raise ValueError('试衣状态包含无效的数值数组')
            arrays[key] = item
            return {'array': key}
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, tuple):
            return {'tuple': [encode(v) for v in item]}
        if isinstance(item, dict):
            return {'pairs': [[encode(k), encode(v)] for k, v in item.items()]}
        if isinstance(item, list):
            return [encode(v) for v in item]
        return item

    meta = json.dumps(encode(value), ensure_ascii=False, allow_nan=False).encode('utf8')
    temp = path.with_suffix('.part')
    with temp.open('wb') as stream:
        np.savez(stream, meta=np.frombuffer(meta, dtype=np.uint8), **arrays)
    os.replace(temp, path)


def read(path):
    with np.load(path, allow_pickle=False) as arrays:
        def decode(value):
            if isinstance(value, dict):
                if 'array' in value:
                    return arrays[value['array']]
                if 'tuple' in value:
                    return tuple(decode(v) for v in value['tuple'])
                return {decode(k): decode(v) for k, v in value['pairs']}
            if isinstance(value, list):
                return [decode(v) for v in value]
            return value
        return decode(json.loads(arrays['meta'].tobytes()))


def quick(run):
    obj, _ = run.groups[0]
    sol = run.solvers[obj]
    g = sol.grab
    return (run.owner, run.frame, run.state, id(sol), id(sol.x), id(sol.velocity),
            id(run.surfaces), tuple(sorted(run.released_pins)), tuple(sorted(run.frozen)),
            run.layer_enabled, tuple(sorted(run.layer_levels.items())), id(run.grab_checkpoint),
            None if g is None else g.grab_id, getattr(run, 'using_ground_solver', False),
            None if g is None else tuple(g.target))


def digest(run):
    obj, _ = run.groups[0]
    solver = run.solvers[obj]
    result = hashlib.sha256()
    arrays = [solver.x, solver.velocity, *solver.thread_lengths, *run.release_motion.values()]
    result.update(repr((solver.split_ground_contact, getattr(solver.pins, 'rows', None))).encode())
    for _, collider in _colliders(solver):
        if collider.trees:
            arrays.extend(t.ids for t in collider.trees.values())
    if solver.grab is not None:
        arrays.extend((solver.grab.nodes, solver.grab.weights, solver.grab.support, solver.grab.bary))
    h = getattr(run, 'material_handoff', None)
    if h is not None:
        arrays.append(h.model.lambda_s)
        for key, values in h.model.contacts.items():
            result.update(repr(key).encode())
            arrays.extend(values[:2])
            result.update(repr(values[2:]).encode())
    for array in arrays:
        result.update(np.ascontiguousarray(array).view(np.uint8))
    result.update(repr((solver.contraction, solver.draw_elapsed)).encode())
    return result.digest()


def capture(run, include_latest=True):
    obj, group = run.groups[0]
    sol = run.solvers[obj]
    handoff = getattr(run, 'material_handoff', None)
    material = None
    if handoff is not None:
        model = handoff.model
        material = dict(seed=model.x0, contacts=model.contacts, reactions=model.lambda_s,
                        latest=handoff.latest if include_latest else {})
    return dict(frame=run.frame, pieces=tuple(group.pieces), checkpoint=sol.checkpoint(),
                released=tuple(sorted(run.released_pins)), motion=dict(run.release_motion),
                grab=None if sol.grab is None else vars(sol.grab).copy(),
                ground=getattr(run, 'using_ground_solver', False), material=material,
                contacts_last=run.layer_contacts.last.copy(), trees=_tree_state(sol),
                split_ground=sol.split_ground_contact, **sewing_history.capture(sol))


def install(run, state, child=False):
    obj, group = run.groups[0]
    sol = run.solvers[obj]
    q, v, contraction, draw, lengths = state['checkpoint']
    if (tuple(group.pieces) != state['pieces'] or q.shape != sol.x.shape or v.shape != q.shape
            or len(lengths) != len(sol.thread_lengths)
            or any(a.shape != b.shape for a, b in zip(lengths, sol.thread_lengths))
            or not np.isfinite(q).all() or not np.isfinite(v).all()):
        raise ValueError('子进程的布片、节点或线长与当前工程不符')
    if set(state['released']) != run.released_pins:
        raise ValueError('子进程固定点状态与本帧不符')
    sewing_history.install(sol, state)
    if child:
        grab = state['grab']
        sol.grab = None
        if grab is not None:
            brush = object.__new__(Grab)
            brush.__dict__.update(grab)
            sol.grab = brush
            if cloth._watch_moving_piece(sol, group, brush.piece_id):
                cloth._apply_frozen(run, only=obj)
        run.grab_solver = sol if sol.grab is not None else None
    # Refits preserve the original Morton leaf ordering. Rebuilding at the later
    # deformed pose changes simultaneous contact processing and its impulses.
    _install_trees(sol, state['trees'])
    sol.split_ground_contact = state['split_ground']
    h = getattr(run, 'material_handoff', None)
    material = state['material']
    if material is None:
        run.material_handoff = None
    elif h is None or not np.array_equal(h.model.x0, material['seed']):
        # Area compression limits and reference gravity are defined at first handoff.
        # Build at that exact position even when resuming several frames later.
        run.material_handoff = None
        if child:
            sol.restore((material['seed'], v, contraction, draw, lengths))
            h = live_handoff.attach(run)
        else:
            h = live_handoff.Handoff(obj, sol, _MaterialMirror(sol, material['seed']),
                                     tuple(sol.native_sewing), tuple(t.copy() for t in lengths),
                                     state['frame'])
            run.material_handoff = h
    if material is not None:
        h.model.contacts = material['contacts']
        h.model.lambda_s = material['reactions']
        h.committed_frame, h.latest, h.failure = state['frame'], material['latest'], None
    sol.restore((q, v, contraction, draw, lengths))
    cloth._set_points(obj, q)
    run.surfaces = cloth._evaluate(run, state['frame'])
    run.frame = state['frame']
    run.using_ground_solver = state['ground']
    run.release_motion = state['motion'].copy()
    run.layer_contacts.last = state['contacts_last'].copy()
