"""Save the sewing lengths set when paused cloth receives a new seam."""
import numpy as np


def capture(solver):
    if not getattr(solver, 'staged_sewing', False):
        return {}
    return {'sewing_origins': tuple(row.rest.copy() for row in solver.stitch_constraints)}


def install(solver, state):
    if 'sewing_origins' not in state:
        if getattr(solver, 'staged_sewing', False):
            raise ValueError('试衣状态缺少当前分段启缝的起始线长。')
        return
    rows = solver.stitch_constraints
    lengths = state['sewing_origins']
    if not isinstance(lengths, tuple) or len(lengths) != len(rows) or not rows:
        raise ValueError('分段启缝的测站数量与当前裁片不符。')
    for row, values in zip(rows, lengths):
        if (not isinstance(values, np.ndarray) or values.dtype != np.float64 or
                values.shape != row.rest.shape or not np.isfinite(values).all() or
                (values < 0).any()):
            raise ValueError('分段启缝的起始线长无效。')
    for row, values in zip(rows, lengths):
        row.rest[:] = values
    solver.maximum_gap = max(float(values.max()) for values in lengths)
    solver.staged_sewing = True
