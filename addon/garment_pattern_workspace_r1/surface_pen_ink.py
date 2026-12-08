"""Depth-tested cloth markings for the right-hand surface pen viewport."""

from collections import OrderedDict

import gpu
from mathutils import Matrix

from . import api, geometry, internal_surface, internal_ui, placement_view, surface_pen_ui as pen, workspace
from . import surface_pen_marks


# Displace toward the eye by only 0.025 mm, below the material picking tolerance.
_DEPTH_OFFSET = Matrix.Translation((0., 0., .000025))
_BATCH_LIMIT = 128
_batches = OrderedDict()


def clear():
    """Release cached GPU batches on file changes and add-on teardown."""
    _batches.clear()
    surface_pen_marks.clear()


def _batch(scene, doc, pid, paths):
    paths = tuple(tuple(map(tuple, path)) for path in paths if len(path) > 1)
    if not paths:
        return None
    surface = internal_surface._surface(scene, doc, pid)
    if surface is None:
        return None
    vertices, chart, _ = surface
    key = scene.session_uid, pid, paths
    previous = _batches.get(key)
    if previous is None or previous[0] is not vertices or previous[1] is not chart:
        runs = internal_surface.paths(scene, doc, {'piece': pid, 'paths': paths})
        points = tuple(point for run in runs for segment in zip(run, run[1:]) for point in segment)
        previous = _batches[key] = vertices, chart, placement_view._line_batch('LINES', points)
        if len(_batches) > _BATCH_LIMIT:
            _batches.popitem(last=False)
    _batches.move_to_end(key)
    return previous[2]


def _stroke(scene, doc, pid, paths, color, *, heavy=False):
    batch = _batch(scene, doc, pid, paths)
    if batch is not None:
        placement_view._stroke(batch, pen._INK, 6.3 if heavy else 4.8)
        placement_view._stroke(batch, color, 3.4 if heavy else 2.)


def _current(doc, state):
    staged = state.drag.staged if state.drag is not None else None
    preview = staged or state.record or state.repair
    if preview is not None:
        line, sections, _ = pen._render_data(doc, state, preview)
        return line, (path for outside, path in sections if not outside), pen._DRAFT if state.record else pen._ACTIVE
    line = doc['internal_lines'].get(state.line)
    if line is not None:
        return line, line['paths'], pen._ACTIVE
    return None, (), pen._ACTIVE


def draw_world(context):
    """Draw after the cloth and reference have written the right viewport's depth."""
    if workspace.role(context) != '3D' or not pen.active(context):
        return
    scene = context.scene
    doc, state = api.view(scene), pen.draft(context)
    active, active_paths, color = _current(doc, state)
    visible = {pid for pid in doc['pieces'] if workspace.is_visible(context, pid, '3D')}
    depth, depth_mask, blend = gpu.state.depth_test_get(), gpu.state.depth_mask_get(), gpu.state.blend_get()
    try:
        gpu.state.depth_test_set('LESS_EQUAL')
        gpu.state.depth_mask_set(False)
        gpu.state.blend_set('ALPHA')
        with gpu.matrix.push_pop():
            gpu.matrix.load_matrix(_DEPTH_OFFSET @ gpu.matrix.get_model_view_matrix())
            for line in doc['internal_lines'].values():
                if line['piece'] in visible and (active is None or active['id'] != line['id']):
                    ordinary = internal_ui._NORMAL if line['valid'] else internal_ui._BAD
                    _stroke(scene, doc, line['piece'], line['paths'], ordinary)
            if active is not None and active['piece'] in visible:
                pid = active['piece']
                _stroke(scene, doc, pid, active_paths, color, heavy=True)
                if state.edge:
                    index = internal_ui._edge_index(active, state.edge)
                    if index is not None:
                        _stroke(scene, doc, pid, (geometry.sample_edge(active, index, .35),), pen._ACTIVE, heavy=True)
                hover = pen._hover_segment(state)
                if hover is not None:
                    _stroke(scene, doc, pid, (hover,), pen._GUIDE)
            target = state.target
            if target is not None and target.kind in {'EDGE', 'EDGE_ALIGN'} and target.edge and state.pid in visible:
                edge = pen._edge_path(doc, state.pid, target.edge)
                _stroke(scene, doc, state.pid, (edge,), pen._GUIDE, heavy=True)
            surface_pen_marks.draw_world(context, doc, state, visible)
    finally:
        gpu.state.blend_set(blend)
        gpu.state.depth_mask_set(depth_mask)
        gpu.state.depth_test_set(depth)
