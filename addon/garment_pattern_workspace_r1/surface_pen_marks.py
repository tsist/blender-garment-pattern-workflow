"""Depth-tested, screen-sized guide marks on the currently pickable cloth."""

from collections import OrderedDict

import gpu
from gpu_extras.batch import batch_for_shader

from . import live_cloth, surface_pen_core, surface_pen_guides, workspace

_CACHE_LIMIT = 12
_cache = OrderedDict()
_shader = None
_STYLES = {
    'POINT': ((.65, .90, 1., 1.), 5.3, 1.),
    'NOTCH': ((.69, 1., .81, 1.), 6.0, 2.),
    'LINE_POINT': ((.46, .96, .85, 1.), 4.7, 0.),
}
_CORNERS = ((-1., -1.), (1., -1.), (1., 1.), (-1., -1.), (1., 1.), (-1., 1.))


def clear():
    _cache.clear()


def _marker_shader():
    global _shader
    if _shader is not None:
        return _shader
    interface = gpu.types.GPUStageInterfaceInfo('gpw_surface_pen_marks')
    interface.no_perspective('VEC2', 'markerCoord')
    source = gpu.types.GPUShaderCreateInfo()
    source.push_constant('MAT4', 'viewProjection')
    source.push_constant('VEC2', 'pixelSize')
    source.push_constant('FLOAT', 'glyphRadius')
    source.push_constant('FLOAT', 'glyphShape')
    source.push_constant('VEC4', 'glyphColor')
    source.vertex_in(0, 'VEC3', 'position')
    source.vertex_in(1, 'VEC2', 'corner')
    source.vertex_out(interface)
    source.fragment_out(0, 'VEC4', 'fragColor')
    source.vertex_source('''
        void main() {
            vec4 center = viewProjection * vec4(position, 1.0);
            center.xy += corner * glyphRadius * pixelSize * center.w;
            gl_Position = center;
            markerCoord = corner;
        }
    ''')
    source.fragment_source('''
        void main() {
            vec2 coord = abs(markerCoord);
            float radius = length(coord);
            if (glyphShape > 1.5) {
                radius = coord.x + coord.y;
            } else if (glyphShape > 0.5) {
                radius = max(coord.x, coord.y);
            }
            if (radius > 1.0) {
                discard;
            }
            vec4 dark = vec4(0.04, 0.07, 0.10, 1.0);
            float band = smoothstep(0.38, 0.58, radius) * (1.0 - smoothstep(0.76, 0.94, radius));
            fragColor = mix(dark, glyphColor, band);
            fragColor.a *= 1.0 - smoothstep(0.90,1.0,radius);
        }
    ''')
    _shader = gpu.shader.create_from_info(source)
    return _shader


def _batches(context, document, scope, visible, selected):
    scene = context.scene
    reference = scene.gpw_place.reference if scene.gpw_place.show_reference else None
    reference_key = (reference.session_uid, tuple(value for row in reference.matrix_world for value in row)) if reference else None
    view = tuple(value for row in context.region_data.perspective_matrix for value in row)
    key = (scene.session_uid, document['revision'], scope, visible, selected,
           live_cloth.state(scene), live_cloth.frame(scene),
           context.region.width, context.region.height, view, reference_key)
    if key not in _cache:
        world_points = {kind: [] for kind in _STYLES}
        for pid in scope:
            for target in surface_pen_guides.point_targets(context, document, pid, exclude_line=selected):
                world = surface_pen_core.paper_to_world(scene, document, pid, target.xy, context=context)
                if (world is not None and surface_pen_guides.visible_boundary(
                        context, document, pid, target.xy, target.edge, ids=visible) is not None):
                    world_points[target.kind].append(world)
        shader = _marker_shader()
        _cache[key] = {
            kind: batch_for_shader(shader, 'TRIS', {
                'position': [point for point in points for _ in _CORNERS],
                'corner': list(_CORNERS) * len(points),
            })
            for kind, points in world_points.items() if points
        }
        if len(_cache) > _CACHE_LIMIT:
            _cache.popitem(last=False)
    _cache.move_to_end(key)
    return _cache[key]


def draw_world(context, document, state, visible):
    if state.mode not in {'DRAW', 'SELECT', 'REBIND', 'INSERT'}:
        return
    locked = state.drag.original if state.drag is not None else state.record or state.repair
    scope = tuple(sorted(pid for pid in visible if (locked is None or pid == locked['piece'])
                         and not workspace.is_locked(context, pid, '3D')))
    if not scope:
        return
    selected = locked['id'] if locked is not None and locked['id'] in document['internal_lines'] else None
    batches = _batches(context, document, scope, tuple(sorted(visible)), selected)
    if not batches:
        return
    shader = _marker_shader()
    shader.bind()
    width, height = gpu.state.viewport_get()[2:]
    shader.uniform_float('viewProjection', gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix())
    shader.uniform_float('pixelSize', (2. / width, 2. / height))
    for kind, batch in batches.items():
        color, radius, shape = _STYLES[kind]
        shader.uniform_float('glyphColor', color)
        shader.uniform_float('glyphRadius', radius)
        shader.uniform_float('glyphShape', shape)
        batch.draw(shader)
