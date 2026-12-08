"""World guides and the live Cloth result in the dedicated right viewport."""

from functools import lru_cache
from math import cos, floor, log10, sin, tau

import gpu
from bpy_extras import view3d_utils
from mathutils import Vector

from . import placement_view, strain_inspection, workspace


RESTORE_HINT = '先还原摆位，再在右窗选片或编辑摆位。'
_ORIGIN = Vector((0., 0., 0.))
_AXES = tuple(Vector(direction) for direction in ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
_COLORS = ((.96, .39, .37, 1.), (.50, .85, .41, 1.), (.40, .65, 1., 1.))
_shader = None
_vertex_format = None
_frames = {}
_strain = {}


def state(scene):
    from . import live_cloth, worn_grab
    return 'PAUSED' if worn_grab.active(scene) else live_cloth.state(scene)


def _line_batch(points):
    return placement_view._line_batch('LINES', points)


@lru_cache(maxsize=12)
def _ground(step, x_index, y_index):
    major, minor = [], []
    x0, x1 = x_index - 18, x_index + 18
    y0, y1 = y_index - 18, y_index + 18
    for i in range(x0, x1 + 1):
        if i:
            target = major if i % 5 == 0 else minor
            target.extend(((i * step, y0 * step, 0.), (i * step, y1 * step, 0.)))
    for i in range(y0, y1 + 1):
        if i:
            target = major if i % 5 == 0 else minor
            target.extend(((x0 * step, i * step, 0.), (x1 * step, i * step, 0.)))
    return _line_batch(minor), _line_batch(major)


def _grid_step(distance):
    ideal = distance / 15.
    power = 10. ** floor(log10(ideal))
    return power * next(n for n in (1., 2., 5., 10.) if power * n >= ideal)


@lru_cache(maxsize=1)
def _guides():
    axes = [(_line_batch((-axis, _ORIGIN)), _line_batch((_ORIGIN, axis))) for axis in _AXES]
    ring = [(cos(tau * i / 28.), sin(tau * i / 28.), 0.) for i in range(29)]
    return axes, placement_view._line_batch('LINE_STRIP', ring)


def draw_world_guides(context):
    """Anchor subdued ground lines, the three axes and an origin ring in world space."""
    region, view = context.region, context.region_data
    if region is None or view is None or not region.width or not region.height:
        return
    center = view.view_location
    distance = max(view.view_distance, .0001)
    rotation = view.view_rotation
    normal = rotation @ _AXES[2]
    step = _grid_step(distance)
    depth, mask = gpu.state.depth_test_get(), gpu.state.depth_mask_get()
    gpu.state.depth_test_set('LESS_EQUAL')
    gpu.state.depth_mask_set(False)
    try:
        # A floor viewed edge-on projects the entire grid onto a single line.
        if abs(normal.z) > .075 or view.is_perspective:
            floor_center = center
            if abs(normal.z) > .075:
                offset = max(-distance * 2., min(distance * 2., center.z / normal.z))
                floor_center = center - normal * offset
            minor, major = _ground(step, round(floor_center.x / step), round(floor_center.y / step))
            placement_view._stroke(minor, (.24, .34, .41, .28), width=1.)
            placement_view._stroke(major, (.35, .47, .54, .36), width=1.)
        axes, ring = _guides()
        span = max(abs(value) for value in center) + distance * 2.4
        with gpu.matrix.push_pop():
            gpu.matrix.scale_uniform(span)
            for (negative, positive), color in zip(axes, _COLORS):
                placement_view._stroke(negative, (*color[:3], .32), width=1.)
                placement_view._stroke(positive, (*color[:3], .66), width=1.25)
        pixel = view3d_utils.location_3d_to_region_2d(region, view, _ORIGIN)
        if pixel is not None and 0 <= pixel.x < region.width and 0 <= pixel.y < region.height:
            offset = distance * .01
            shifted = view3d_utils.location_3d_to_region_2d(region, view, rotation @ (_AXES[0] * offset))
            if shifted is not None and (projected := (shifted - pixel).length) > 1e-5:
                with gpu.matrix.push_pop():
                    gpu.matrix.multiply_matrix(rotation.to_matrix().to_4x4())
                    gpu.matrix.scale_uniform(offset * 7. / projected)
                    placement_view._stroke(ring, (.056, .085, .11, .95), width=3.5)
                    placement_view._stroke(ring, (.91, .95, .98, .88), width=1.4)
    finally:
        gpu.state.depth_mask_set(mask)
        gpu.state.depth_test_set(depth)


def draw_axis_key(context, label):
    """Identify the world guide colors even when the actual origin is off-screen."""
    region, view = context.region, context.region_data
    width = placement_view.overlay_width(context, region, region.height - 46)
    if width < 178 or region.height < 180:
        return
    x, y = width - 46, region.height - 43
    orientation = view.view_rotation.inverted()
    directions = sorted(((orientation @ axis, name, color)
                         for axis, name, color in zip(_AXES, 'XYZ', _COLORS)), key=lambda row: row[0].z)
    placement_view._screen_disk((x, y), 34., (.035, .054, .073, .87))
    placement_view._screen_disk((x, y), 2., (.89, .94, .98, 1.))
    for direction, name, color in directions:
        if direction.xy.length < .16:
            label(name, x + 5, y - 10, color=color, size=11, limit=width)
            continue
        end_x, end_y = x + 22. * direction.x, y + 22. * direction.y
        placement_view._screen_lines((((x, y), (end_x, end_y)),), color, 1.8)
        placement_view._screen_disk((end_x, end_y), 2.6, color)
        dx, dy = direction.xy.normalized() * 7.
        label(name, end_x + dx - 3., end_y + dy - 3., color=color, size=11, limit=width)


def _program():
    global _shader, _vertex_format
    if _shader is None:
        outgoing = gpu.types.GPUStageInterfaceInfo('gpw_live_surface_position')
        outgoing.smooth('VEC3', 'worldPosition')
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4', 'viewProjection')
        info.push_constant('VEC4', 'frontColor')
        info.push_constant('VEC4', 'backColor')
        info.push_constant('FLOAT', 'lineBias')
        info.vertex_in(0, 'VEC3', 'pos')
        info.vertex_out(outgoing)
        info.fragment_out(0, 'VEC4', 'fragColor')
        info.vertex_source('''
            void main()
            {
                worldPosition = pos;
                gl_Position = viewProjection * vec4(pos, 1.0);
                gl_Position.z -= lineBias * gl_Position.w;
            }
        ''')
        info.fragment_source('''
            void main()
            {
                if (lineBias > 0.0) {
                    fragColor = frontColor;
                } else {
                    vec4 tint = gl_FrontFacing ? frontColor : backColor;
                    vec3 normal = normalize(cross(dFdx(worldPosition), dFdy(worldPosition)));
                    vec3 light = normalize(vec3(-0.32, -0.60, 0.73));
                    float shade = 0.68 + 0.32 * max(0.0, dot(normal, light));
                    fragColor = vec4(tint.rgb * shade, tint.a);
                }
            }
        ''')
        _shader = gpu.shader.create_from_info(info)
        _vertex_format = gpu.types.GPUVertFormat()
        _vertex_format.attr_add(id='pos', comp_type='F32', len=3, fetch_mode='FLOAT')
    return _shader


class _Surface:
    def __init__(self, triangles):
        self.triangles = triangles
        self.faces = gpu.types.GPUIndexBuf(type='TRIS', seq=triangles)
        self.edges = None
        self.outline = None
        self.points = None
        self.buffer = None
        self.fill = self.wire = self.boundary = None
        self.strain_reading = self.strain_batches = None

    def update(self, points):
        if self.points is points:
            return
        self.points = points
        self.buffer = gpu.types.GPUVertBuf(len=len(points), format=_vertex_format)
        self.buffer.attr_fill(id='pos', data=points)
        self.fill = gpu.types.GPUBatch(type='TRIS', buf=self.buffer, elem=self.faces)
        self.wire = self.boundary = None
        self.strain_reading = self.strain_batches = None

    def draw_strain(self, program, piece, reading):
        if self.strain_reading is not reading:
            groups = []
            for index, (_, color) in enumerate(strain_inspection.BANDS):
                faces = piece.chart.triangles[reading.bands == index]
                if len(faces):
                    elements = gpu.types.GPUIndexBuf(type='TRIS', seq=faces.tolist())
                    groups.append((color, gpu.types.GPUBatch(type='TRIS', buf=self.buffer, elem=elements)))
            self.strain_batches, self.strain_reading = groups, reading
        for color, batch in self.strain_batches:
            program.uniform_float('frontColor', color)
            program.uniform_float('backColor', color)
            batch.draw(program)

    def lines(self, triangulation):
        if self.edges is None:
            counts = {}
            for a, b, c in self.triangles:
                for p, q in ((a, b), (b, c), (c, a)):
                    edge = (p, q) if p < q else (q, p)
                    counts[edge] = counts.get(edge, 0) + 1
            self.edges = gpu.types.GPUIndexBuf(type='LINES', seq=tuple(counts))
            outline = tuple(edge for edge, count in counts.items() if count == 1)
            if outline:
                self.outline = gpu.types.GPUIndexBuf(type='LINES', seq=outline)
        if triangulation and self.wire is None:
            self.wire = gpu.types.GPUBatch(type='LINES', buf=self.buffer, elem=self.edges)
        if not triangulation and self.boundary is None and self.outline is not None:
            self.boundary = gpu.types.GPUBatch(type='LINES', buf=self.buffer, elem=self.outline)
        return self.wire if triangulation else self.boundary


def strain_readings(scene):
    from . import live_cloth, worn_grab
    cache = _strain.setdefault(scene.as_pointer(), {})
    backend = worn_grab if worn_grab.active(scene) else live_cloth
    snapshot = backend.surfaces(scene)
    for pid in cache.keys() - snapshot.keys():
        del cache[pid]
    readings = {}
    for pid, (points, triangles) in snapshot.items():
        if points is None or not len(points) or not len(triangles):
            continue
        paper = backend.material_chart(scene, pid)
        piece = cache.get(pid)
        if piece is None or piece.triangles is not triangles or piece.paper is not paper:
            piece = cache[pid] = strain_inspection.Piece(paper, triangles)
        readings[pid] = piece, piece.measure(points)
    return readings


def draw_strain_legend(context, label):
    from . import api, cloth_grab_ui
    scene = context.scene
    readings = strain_readings(scene)
    if not readings:
        return
    area = sum(r.area_mm2 for _, r in readings.values())
    over = sum(r.over_mm2 for _, r in readings.values())
    invalid = sum(r.invalid for _, r in readings.values())
    region = context.region
    y = region.height - 75
    width = placement_view.overlay_width(context, region, y)
    # Reserve the actual right-viewport tool column. Its button hit boxes
    # cover the lower-left of short, narrow windows as well as the top.
    from . import spatial_toolbar
    buttons = spatial_toolbar.rows(context)
    x = max((left + w + 10 for _, _, (left, _, w, _) in buttons), default=12)

    def line(message):
        nonlocal y
        label(message, x, y, size=12, background=True, limit=width, min_x=x)
        y -= 20

    line('最大主伸长 (%) · 相对二维纸样')
    sx = x
    for title, color in strain_inspection.BANDS:
        if title == '无效' and not invalid:
            continue
        size = 32 + 4 * len(title)
        if sx > x and sx + size > width - 5:
            sx = x
            y -= 20
        placement_view._screen_disk((sx + 4, y + 4), 4., color)
        label(title, sx + 12, y, size=11, background=True, limit=width, min_x=sx + 11)
        sx += size
    y -= 20
    line('全衣 >20% 面积 ' + strain_inspection.percent(over, area))
    pid = scene.gpw_ui.active_id
    if pid in readings:
        reading = readings[pid][1]
        name = api.view(scene)['pieces'][pid]['name']
        line(name + ' · >20% 面积 ' + strain_inspection.percent(reading.over_mm2, reading.area_mm2))
        hit = cloth_grab_ui.state(scene).selected
        if hit and hit.piece_id == pid and hit.face_index is not None and 0 <= hit.face_index < len(reading.stretch):
            f = hit.face_index
            value = reading.stretch[f]
            zone = strain_inspection.BANDS[reading.bands[f]][0]
            amount = f'{100. * (value - 1.):+.1f}%' if reading.bands[f] != 5 else '无效'
            line(f'三角面 {f + 1} · {amount} · 色区 {zone}')
            line(f'纸样 X {hit.paper[0]:.1f}  Y {hit.paper[1]:.1f} mm')
        else:
            line('选择工具下单击布面查看该点')
    else:
        line('选择工具下单击布面查看该点')
    if invalid:
        line(f'{invalid} 个无效三角面已排除')


def draw_cloth(context):
    from . import api, live_cloth, panel_layers_ui, worn_grab

    scene = context.scene
    is_worn = worn_grab.active(scene)
    snapshot = worn_grab.surfaces(scene) if is_worn else live_cloth.surfaces(scene)
    cache = _frames.setdefault(scene.as_pointer(), {})
    for pid in cache.keys() - snapshot.keys():
        del cache[pid]
    program = _program()
    active = scene.gpw_ui.active_id
    doc = api.view(scene)
    piece_states = doc.get('piece_states', {})
    grab = worn_grab.info(scene) if is_worn else live_cloth.grab_info(scene)
    grabbed = grab['piece_id'] if grab else None
    frozen = set(worn_grab.frozen_pieces(scene) if is_worn else live_cloth.frozen_pieces(scene))
    frozen.update(pid for pid, st in piece_states.items() if st.get('frozen'))
    strengthened = {pid for pid, st in piece_states.items() if st.get('strengthened')}
    deactivated = {pid for pid, st in piece_states.items() if st.get('deactivated')}
    layers = doc.get('panel_layers', {})
    show_lines = scene.gpw_mesh_ui.wire_3d
    readings = strain_readings(scene) if scene.gpw_mesh_ui.show_strain else {}
    preview = []
    for pid, (points, triangles) in snapshot.items():
        if points is None or not len(points) or not len(triangles) or not workspace.is_visible(context, pid, '3D'):
            continue
        surface = cache.get(pid)
        if surface is None or surface.triangles is not triangles:
            surface = cache[pid] = _Surface(triangles)
        surface.update(points)
        preview.append((surface, pid))

    blend, depth, mask = gpu.state.blend_get(), gpu.state.depth_test_get(), gpu.state.depth_mask_get()
    try:
        gpu.state.depth_test_set('LESS_EQUAL')
        gpu.state.depth_mask_set(True)
        gpu.state.blend_set('NONE')
        settings = scene.gpw_place
        motion = getattr(live_cloth._session(scene), 'animated_tryon', None)
        if settings.show_reference and motion is not None:
            # Only the published skin and cloth may be drawn. The authoring
            # timeline can be scrubbed while another pose is being computed.
            skin = getattr(motion, 'display_surface', None)
            if skin is None:
                skin = motion.display_surface = _Surface(motion.triangles.tolist())
            if getattr(motion, 'display_points', None) is not motion.points:
                skin.update(motion.points.astype('float32'))
                motion.display_points = motion.points
            program.bind()
            program.uniform_float('viewProjection', gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix())
            program.uniform_float('lineBias', 0.)
            program.uniform_float('frontColor', (.44, .45, .48, 1.))
            program.uniform_float('backColor', (.37, .38, .42, 1.))
            skin.fill.draw(program)
        elif settings.show_reference and settings.reference:
            reference = placement_view._reference_batch(context, settings.reference.name)
            placement_view._surface_color(reference, (.44, .45, .48, 1.), (.37, .38, .42, 1.))
        if not preview:
            return
        program.bind()
        program.uniform_float('viewProjection', gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix())
        program.uniform_float('lineBias', 0.)
        for surface, pid in preview:
            if pid in readings:
                surface.draw_strain(program, *readings[pid])
                continue
            if pid == grabbed:
                front, back = (.93, .66, .20, 1.), (.73, .39, .17, 1.)
            elif pid in deactivated:
                front, back = (.35, .37, .40, 1.), (.28, .30, .33, 1.)
            elif pid in frozen:
                front, back = (.44, .78, .96, 1.), (.34, .55, .78, 1.)
            elif pid in strengthened:
                front, back = (.95, .64, .18, 1.), (.76, .46, .14, 1.)
            elif pid in layers:
                front, back = panel_layers_ui.colors(layers[pid])
            elif pid == active:
                front, back = (.23, .69, .70, 1.), (.72, .50, .29, 1.)
            else:
                front, back = (.26, .51, .64, 1.), (.53, .38, .30, 1.)
            program.uniform_float('frontColor', front)
            program.uniform_float('backColor', back)
            surface.fill.draw(program)
        gpu.state.depth_mask_set(False)
        gpu.state.blend_set('ALPHA')
        program.uniform_float('lineBias', .000009)
        for surface, pid in preview:
            lines = surface.lines(show_lines)
            if lines is None:
                continue
            color = (.52, .90, .91, 1.) if pid == active else (.49, .68, .76, .89)
            if show_lines:
                color = (.32, .73, .74, .85) if pid == active and pid in layers else (.12, .26, .30, .64)
            program.uniform_float('frontColor', color)
            lines.draw(program)
    finally:
        gpu.state.depth_mask_set(mask)
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)


def discard(scene):
    _strain.pop(scene.as_pointer(), None)
    _frames.pop(scene.as_pointer(), None)


def reset(*, clear_shader=False):
    global _shader, _vertex_format
    _frames.clear()
    _strain.clear()
    _ground.cache_clear()
    _guides.cache_clear()
    if clear_shader:
        _shader = _vertex_format = None
