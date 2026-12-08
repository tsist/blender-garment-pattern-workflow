"""Exchange committed states for cloth groups with buttons, folds and cross-panel contacts."""
import hashlib

import numpy as np

from . import saved_components
from .grab_constraints import Grab


def latch_states(run):
    return tuple((key, link.closed) for key, link in run.fasteners.items())


def quick(run):
    brush = run.grab_solver.grab if run.grab_solver is not None else None
    solvers = tuple((id(solver), id(solver.x), id(solver.velocity)) for solver in run.solvers.values())
    return (run.owner, run.frame, run.state, id(run.surfaces), solvers, latch_states(run),
            tuple(sorted(run.released_pins)), tuple(sorted(run.frozen)),
            run.layer_enabled, tuple(sorted(run.layer_levels.items())), id(run.grab_checkpoint),
            None if brush is None else brush.grab_id,
            None if brush is None else tuple(brush.target))


def capture(run, include_latest=True):
    state = saved_components.capture(run, run.fastener_document or run.document)
    brush = run.grab_solver.grab if run.grab_solver is not None else None
    state['grab'] = None if brush is None else vars(brush).copy()
    return state


def checksum(state):
    """Detect in-place changes without invalidating a proposal on cursor motion alone."""
    h = hashlib.sha256()
    def add(value):
        if isinstance(value, np.ndarray):
            h.update(repr((value.dtype.str, value.shape)).encode())
            h.update(np.ascontiguousarray(value).view(np.uint8))
        elif isinstance(value, dict):
            h.update(b'{')
            for key, item in value.items():
                add(key)
                add(item)
            h.update(b'}')
        elif isinstance(value, (tuple, list)):
            h.update(b'[')
            for item in value:
                add(item)
            h.update(b']')
        else:
            h.update(repr(value).encode())
        h.update(b'\0')
    content = state.copy()
    if content['grab'] is not None:
        content['grab'] = {k: v for k, v in content['grab'].items() if k != 'target'}
    add(content)
    return h.digest()


def digest(run):
    return checksum(capture(run))


def verify_controls(before, answer):
    """A private integration step cannot edit the user's controls or sew a new group."""
    for field in ('released', 'frozen', 'levels', 'layer_enabled'):
        if before[field] != answer[field]:
            raise ValueError('工作进程改变了当前固定针、冻结片或层序。')
    if {key: value[0] for key, value in before['latches'].items()} != {
            key: value[0] for key, value in answer['latches'].items()}:
        raise ValueError('工作进程改变了扣件的开合状态。')
    for source, result in zip(before['groups'], answer['groups'], strict=True):
        if source['constraints'] != result['constraints'] or not np.array_equal(source['fixed'], result['fixed']):
            raise ValueError('工作进程改变了缝组或固定节点。')
        source_alias, source_contacts = source['collisions']
        alias, contacts = result['collisions']
        if (source_alias != alias or source_contacts.keys() != contacts.keys() or
                any(value[0] != contacts[key][0] for key, value in source_contacts.items())):
            raise ValueError('工作进程改变了组内接触关系。')


def install(run, state, child=False):
    # The owner keeps its live gesture, target and cancellation checkpoint. Only the
    # private solver needs a brush reconstructed from numeric material coordinates.
    if child:
        for solver in run.solvers.values():
            solver.grab = None
        run.grab_solver = None
        row = state['grab']
        if row is not None:
            solver = run.solvers[run.objects[row['piece_id']]]
            brush = object.__new__(Grab)
            brush.__dict__.update(row)
            solver.grab = brush
            run.grab_solver = solver
    saved_components.install(run, state, state['frame'])
