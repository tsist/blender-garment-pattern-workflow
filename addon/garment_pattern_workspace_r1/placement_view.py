"""Display-only three-dimensional paper surfaces and their viewport ray picking."""

from dataclasses import dataclass
import json
from math import acos, ceil, cos, floor, pi, sin, tau

import bpy
import gpu
from bpy.app.handlers import persistent
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import tessellate_polygon

from . import placement, placement_handles, point_marks, workspace


_MM = .001
_SAGITTA_MM = .05
_WELD_MM = 1e-7
_EPS = 1e-9
_AXIS = (.38, .79, 1., 1.)
_MUTED_AXIS = (.38, .79, 1., .19)
_BASE = (1., .72, .27, 1.)
_ERROR = (1., .49, .43, 1.)
_WORLD_LIGHT = Vector((-.32, -.60, .73))
_sheet_shader = None
_line_shader = None
_badge_shader = None
_surfaces = {}
_reference_meshes = {}
_guide_cache = {}
_screen_cache = {}
_candidate_cache = {}


@dataclass(frozen=True)
class Hit:
    piece_id: str | None
    paper: tuple[float, float] | None
    world: tuple[float, float, float]
    distance: float
    normal: tuple[float, float, float]
    reference: str | None = None
    face_index: int | None = None


@dataclass(frozen=True)
class Candidate:
    hit: Hit
    point_id: str | None = None


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _lerp2(a, b, t):
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t


def _poly_clip(polygon, cut, coordinate, keep_upper):
    """Clip a convex polygon against one transverse line in paper coordinates."""
    if not polygon:
        return []
    clipped = []
    previous = polygon[-1]
    before = coordinate(previous) - cut
    for point in polygon:
        after = coordinate(point) - cut
        before_in = before >= -_EPS if keep_upper else before <= _EPS
        after_in = after >= -_EPS if keep_upper else after <= _EPS
        if before_in != after_in:
            clipped.append(_lerp2(previous, point, before / (before - after)))
        if after_in:
            clipped.append(point)
        previous, before = point, after
    return clipped


def _flat_topology(boundary):
    triangles = []
    for a, b, c in tessellate_polygon([[Vector(p) for p in boundary]]):
        orientation = _cross(boundary[a], boundary[b], boundary[c])
        if abs(orientation) <= _EPS:
            continue
        triangles.append((a, b, c) if orientation > 0 else (a, c, b))
    return triangles


def _strip_grid(boundary, evaluation):
    ux, uy = evaluation['axis_uv']
    ox, oy = evaluation['axis_xy']

    def coordinate(p):
        return -(p[0] - ox) * uy + (p[1] - oy) * ux

    values = [coordinate(p) for p in boundary]
    span = max(values) - min(values)
    radius = evaluation['cylinder']['radius']
    stop_angle = min(pi / 24, 2.0 * acos(max(-1.0, 1.0 - _SAGITTA_MM / radius)))
    step = min(4.0, radius * stop_angle)
    return coordinate, max(step, span / 192.0, 1e-6)


def _strip_topology(boundary, triangles, coordinate, step):
    lookup, points, split = {}, [], []

    def vertex(p):
        key = round(p[0] / _WELD_MM), round(p[1] / _WELD_MM)
        index = lookup.get(key)
        if index is None:
            index = lookup[key] = len(points)
            points.append(p)
        return index

    for triangle in triangles:
        polygon = [boundary[i] for i in triangle]
        values = [coordinate(p) for p in polygon]
        lower = floor(min(values) / step)
        upper = floor(max(values) / step)
        for slab in range(lower, upper + 1):
            fragment = _poly_clip(polygon, slab * step, coordinate, True)
            fragment = _poly_clip(fragment, (slab + 1) * step, coordinate, False)
            if len(fragment) < 3:
                continue
            first = fragment[0]
            for i in range(1, len(fragment) - 1):
                b, c = fragment[i:i + 2]
                if _cross(first, b, c) > _EPS:
                    split.append((vertex(first), vertex(b), vertex(c)))
    return points, split


def _strip_outline(boundary, coordinate, step):
    outline = []
    for i, start in enumerate(boundary):
        end = boundary[(i + 1) % len(boundary)]
        outline.append(start)
        u, v = coordinate(start), coordinate(end)
        if abs(v - u) <= _EPS:
            continue
        first = floor(min(u, v) / step) + 1
        last = ceil(max(u, v) / step)
        parameters = ((slab * step - u) / (v - u) for slab in range(first, last))
        outline.extend(_lerp2(start, end, t) for t in sorted(parameters) if _EPS < t < 1.0 - _EPS)
    return outline


def _meters(point):
    return tuple(coordinate * _MM for coordinate in point)


def _bounds(points):
    ranges = tuple((min(p[i] for p in points), max(p[i] for p in points)) for i in range(3))
    center = Vector(tuple((a + b) * .5 for a, b in ranges))
    span = Vector(tuple(b - a for a, b in ranges))
    return center, span.length * .5


def _barycentric(point, a, b, c):
    ab, ac, ap = b - a, c - a, point - a
    dot00, dot01, dot11 = ab.dot(ab), ab.dot(ac), ac.dot(ac)
    dot20, dot21 = ap.dot(ab), ap.dot(ac)
    denominator = dot00 * dot11 - dot01 * dot01
    if denominator <= 1e-30:
        return (1., 0., 0.)
    second = (dot11 * dot20 - dot01 * dot21) / denominator
    third = (dot00 * dot21 - dot01 * dot20) / denominator
    return 1.0 - second - third, second, third


class PaperSurface:
    def __init__(self, boundary, evaluation, flat=False, previous=None):
        self.source_boundary = tuple(boundary)
        self.evaluation = evaluation
        self.flat = flat
        cylinder = evaluation.get('cylinder')
        curved = not flat and cylinder is not None and evaluation.get('axis_uv') is not None
        bend_key = None
        if curved:
            coordinate, step = _strip_grid(boundary, evaluation)
            # Use the actual paper subdivision, which can be identical for many radii.
            bend_key = tuple(evaluation['axis_xy']), tuple(evaluation['axis_uv']), step
        self.topology_key = self.source_boundary, bend_key
        if previous is not None and previous.topology_key == self.topology_key:
            paper, triangles, outline = previous.paper, previous.triangles, previous.paper_outline
        elif curved:
            paper, triangles = _strip_topology(boundary, _flat_topology(boundary), coordinate, step)
            outline = _strip_outline(boundary, coordinate, step)
        else:
            paper, outline = boundary, boundary
            triangles = _flat_topology(boundary)
        self.paper = tuple(paper)
        self.paper_outline = tuple(outline)
        self.world = [Vector(_meters(placement.map_point(evaluation, point, flat=flat))) for point in paper]
        self.bounds = _bounds(self.world) if self.world else None
        self.outline = [_meters(placement.map_point(evaluation, point, flat=flat)) for point in outline]
        self.triangles = triangles
        self.bvh = None
        self.fill = None
        self.stroke = None

    def cast(self, piece_id, origin, direction):
        if not self.triangles:
            return None
        if self.bvh is None:
            self.bvh = BVHTree.FromPolygons(self.world, self.triangles, all_triangles=True)
        point, normal, i, distance = self.bvh.ray_cast(origin, direction)
        if point is None:
            return None
        face = self.triangles[i]
        weights = _barycentric(point, *(self.world[index] for index in face))
        paper = tuple(sum(self.paper[index][axis] * weight for index, weight in zip(face, weights)) for axis in range(2))
        return Hit(piece_id, paper, tuple(point), distance, tuple(normal))

    def fill_batch(self):
        if self.fill is None and self.triangles:
            normals = [placement.front_normal(self.evaluation, point, flat=self.flat) for point in self.paper]
            self.fill = batch_for_shader(_paper_shader(), 'TRIS', {'pos': self.world, 'normal': normals},
                                         indices=self.triangles)
        return self.fill

    def outline_batch(self):
        if self.stroke is None and self.outline:
            self.stroke = _line_batch('LINE_STRIP', self.outline + self.outline[:1])
        return self.stroke


class FoldedSurface(PaperSurface):
    """One arranged material mesh shared by visible cloth, wire, marks and picking."""
    def __init__(self, piece, evaluation, spacing, previous=None,flat=False):
        from . import internal_surface, mesh_geometry, pleat_physics
        self.piece,self.evaluation,self.spacing = piece,evaluation,spacing
        if isinstance(previous,FoldedSurface) and previous.piece == piece and previous.spacing == spacing:
            mesh,chart = previous.material_mesh,previous.chart
        else:
            mesh = mesh_geometry.build(piece,spacing)
            chart = internal_surface._Chart(mesh['xy'],mesh['faces'])
        self.material_mesh,self.chart = mesh,chart
        self.paper,self.triangles = mesh['xy'],mesh['faces']
        if evaluation.get('wrap') and not flat:
            from . import wrap_chart
            placed = wrap_chart.world(evaluation,self.paper)*.001
        else:
            placed = [_meters(placement.map_point(evaluation,xy,flat=flat)) for xy in self.paper]
        if not flat and mesh.get('pleat_stations'):
            placed=pleat_physics.arranged_world(piece,self.paper,placed,mesh['pleat_stations'])
        self.world = [Vector(xyz) for xyz in placed]
        indices = list(dict.fromkeys(i for i,_,_ in mesh['boundary']))
        self.outline = [self.world[i] for i in indices]
        self.bounds = _bounds(self.world)
        self.bvh = self.fill = self.stroke = self.wire = None

    def fill_batch(self):
        if self.fill is None:
            points,normals = [],[]
            for i,j,k in self.triangles:
                a,b,c = self.world[i],self.world[j],self.world[k]
                normal = (b-a).cross(c-a).normalized()
                points.extend((a,b,c))
                normals.extend((normal,normal,normal))
            self.fill = batch_for_shader(_paper_shader(),'TRIS',{'pos':points,'normal':normals})
        return self.fill

    def wire_batch(self):
        if self.wire is None:
            edges = {tuple(sorted((a,b))) for i,j,k in self.triangles for a,b in ((i,j),(j,k),(k,i))}
            self.wire = batch_for_shader(_stroke_shader(),'LINES',{'pos':self.world},indices=sorted(edges))
        return self.wire


class CommittedSurface(FoldedSurface):
    """Viewport geometry and paper anchors from the mesh used to start simulation."""

    def __init__(self, obj, token):
        from . import piece_mesh

        mesh = obj.data
        self.token = token
        self.world = [v.co.copy() for v in mesh.vertices]
        self.point_ids = json.loads(mesh[piece_mesh.POINT_MAP])
        self.anchor_normals = {point_id: tuple(mesh.vertices[i].normal) for point_id, i in self.point_ids.items()}
        rest = piece_mesh._rest(mesh)
        self.paper = tuple(zip(rest[::3], rest[1::3]))
        faces = piece_mesh._triangles(mesh)
        self.triangles = tuple(zip(faces[::3], faces[1::3], faces[2::3]))
        boundary = json.loads(mesh[piece_mesh.BOUNDARY_MAP])
        self.material_mesh = {'boundary': boundary}
        self.outline = [self.world[i] for i in dict.fromkeys(row[0] for row in boundary)]
        self.bounds = _bounds(self.world)
        self.bvh = self.fill = self.stroke = self.wire = None


def view_hints(context):
    from . import api, placement_ui

    hints = placement_ui.view_hints(context)
    if context.scene.gpw_ui.tool == 'PLEAT':
        from . import pleat_ui
        s = pleat_ui.state(context.scene)
        if s.phase == 'EDIT' and 'placement' in s.preview:
            hints.update(piece=s.piece, preview=dict(s.preview['placement'],piece=s.preview['piece'],_pleat_trial=True), flat=False)
    if context.scene.gpw_ui.tool == 'SURFACE_PEN':
        settings = context.scene.gpw_place
        # Even unplaced swatches need the same depth-tested sheets used for picking.
        hints.update(selecting=True, reference=settings.reference.name if settings.reference else None,
                     show_reference=bool(settings.reference and settings.show_reference))
    if context.scene.gpw_ui.tool == 'SELECT_PICK':
        settings = context.scene.gpw_place
        pid = context.scene.gpw_ui.active_id
        pose = api.view(context.scene)['placements'].get(pid)
        hints.update(selecting=True, piece=pid, preview=pose if settings.flat else None, flat=settings.flat,
                     reference=settings.reference.name if settings.reference else None,
                     show_reference=bool(settings.reference and settings.show_reference))
    return hints


def _evaluated_piece(document, pid, shape, preview):
    targeted = preview is not None and preview[0] == pid
    if targeted and preview[1] is not None:
        return preview[1], preview[2]
    if preview is not None and len(preview) > 3 and pid in preview[3]:
        return preview[3][pid], False
    evaluation = document.get('placements', {}).get(pid)
    return (evaluation if evaluation is not None else placement.evaluate(shape.piece)), bool(targeted and preview[2])


def _boundary_for(shape, evaluation):
    piece = evaluation.get('piece')
    if piece is None or piece is shape.piece or piece == shape.piece:
        return shape.boundary
    from . import canvas

    return canvas.Shape(piece, fill=False).boundary


def _surface(scene, pid, shape, evaluation, flat):
    by_piece = _surfaces.setdefault(scene.as_pointer(), {})
    category = (pid, flat, bool(evaluation.get('_pleat_trial')))
    current = by_piece.get(category)
    from . import api, joint_arrangement_ui, piece_mesh
    if not flat and evaluation is api.view(scene)['placements'].get(pid):
        token = joint_arrangement_ui.committed_view_token(scene, pid)
        if token is not None:
            if isinstance(current, CommittedSurface) and current.token == token:
                return current
            obj = piece_mesh.object_for(scene, pid)
            if obj is not None:
                by_piece[category] = CommittedSurface(obj, token)
                return by_piece[category]
    if isinstance(current, CommittedSurface):
        current = None
    piece = evaluation.get('piece') or shape.piece
    if shape.piece.get('worked_holes'):
        piece=dict(piece,worked_holes=shape.piece['worked_holes'])
    curved_mesh = evaluation.get('wrap') or any(row['arrange'] for row in piece.get('pleats',{}).values())
    if piece.get('worked_holes') or (not flat and curved_mesh):
        from . import piece_mesh
        stored = piece_mesh._requests(scene).get(pid) or piece_mesh._records(scene).get(pid)
        spacing = stored['spacing'] if stored else piece_mesh.DEFAULT_SPACING_MM
        if (isinstance(current,FoldedSurface) and current.evaluation == evaluation and current.piece == piece
                and current.spacing == spacing):
            return current
        by_piece[category] = FoldedSurface(piece,evaluation,spacing,current,flat=flat)
        return by_piece[category]
    if isinstance(current,FoldedSurface):
        current = None
    if current is not None and current.evaluation == evaluation:
        if evaluation.get('piece') is not None or current.source_boundary == tuple(shape.boundary):
            return current
    boundary = _boundary_for(shape, evaluation)
    created = PaperSurface(boundary, evaluation, flat, previous=current)
    by_piece[category] = created
    return created


def _ray(region, rv3d, pixel, bounds):
    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, pixel)
    direction.normalize()
    clamp = None
    if not rv3d.is_perspective:
        center = view3d_utils.region_2d_to_origin_3d(region, rv3d, pixel, clamp=0.0)
        near = max(((center - point).dot(direction) + radius for point, radius in bounds), default=0.)
        # Orthographic far clips are often hundreds of metres away from millimetre work.
        clamp = max(.25, near + .1)
    origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, pixel, clamp=clamp)
    return origin, direction


def pick_pieces(context, region, rv3d, pixel, document=None, shapes=None, preview=None):
    """Return one frontmost actual surface hit per selectable piece, by depth."""
    if document is None or shapes is None:
        from . import canvas

        document, shapes, _ = canvas._cached(context)
    if preview is None:
        preview = preview_tuple(view_hints(context))
    prepared = []
    for pid, shape in shapes.items():
        if not workspace.is_visible(context, pid, '3D') or workspace.is_locked(context, pid, '3D'):
            continue
        evaluation, flat = _evaluated_piece(document, pid, shape, preview)
        surface = _surface(context.scene, pid, shape, evaluation, flat)
        if surface.bounds is not None:
            prepared.append((pid, surface))
    origin, direction = _ray(region, rv3d, pixel, (surface.bounds for _, surface in prepared))
    hits = [hit for pid, surface in prepared if (hit := surface.cast(pid, origin, direction)) is not None]
    return sorted(hits, key=lambda hit: (hit.distance, hit.piece_id))


def _reference_object(context, name):
    if not name:
        return None
    obj = context.scene.objects.get(name)
    if obj is None or obj.type != 'MESH':
        return None
    return obj.evaluated_get(context.evaluated_depsgraph_get())


def pick_reference(context, region, rv3d, pixel, reference_name):
    """Ray cast on the explicitly chosen evaluated mesh, including open surfaces."""
    obj = _reference_object(context, reference_name)
    if obj is None:
        return None
    matrix = obj.matrix_world
    world_limits = [matrix @ Vector(point) for point in obj.bound_box]
    origin, direction = _ray(region, rv3d, pixel, [_bounds(world_limits)])
    inverse = matrix.inverted_safe()
    local_direction = inverse.to_3x3() @ direction
    if local_direction.length_squared <= 1e-20:
        return None
    hit, point, normal, _ = obj.ray_cast(inverse @ origin, local_direction.normalized())
    if not hit:
        return None
    world = matrix @ point
    normal = (inverse.to_3x3().transposed() @ normal).normalized()
    return Hit(None, None, tuple(world), max(0.0, (world - origin).dot(direction)), tuple(normal), reference_name)


def _handles(context, region, rv3d, evaluation, manip, mode, tab, piece_id):
    if (not piece_id or not workspace.is_visible(context, piece_id, '3D') or
            workspace.is_locked(context, piece_id, '3D')):
        return ()
    key = context.scene.as_pointer(), region.as_pointer()
    signature = _screen_signature(context, region, rv3d), piece_id, manip, mode, tab
    cached = _screen_cache.get(key)
    if cached is not None and cached[:2] == (signature, evaluation):
        return cached[2]
    handles = placement_handles.layout(region, rv3d, evaluation, area=context.area, manip=manip, mode=mode, tab=tab)
    _screen_cache[key] = signature, evaluation, handles
    return handles


def pick_handle(context, region, rv3d, pixel, evaluation, manip='MOVE', mode='IDLE', tab='TRANSFORM', piece_id=None):
    """Hit exactly the screen shapes generated for drawing, in region pixels."""
    if not placement_handles.visible_area(region, context.area)(pixel):
        return None
    active = piece_id or context.scene.gpw_ui.active_id
    return placement_handles.pick(_handles(context, region, rv3d, evaluation, manip, mode, tab, active), pixel)


def _vertex_screen(region, rv3d, piece_id, piece, evaluation, flat, surface):
    for point in piece['points']:
        paper = point['x'], point['y']
        if isinstance(surface, CommittedSurface):
            index = surface.point_ids.get(point['id'])
            if index is None:
                continue
            world = tuple(surface.world[index])
            normal = surface.anchor_normals[point['id']]
        else:
            world = _meters(placement.map_point(evaluation, paper, flat=flat))
            normal = placement.front_normal(evaluation, paper, flat=flat)
        pixel = view3d_utils.location_3d_to_region_2d(region, rv3d, world)
        if pixel is not None:
            yield tuple(pixel), Candidate(Hit(piece_id, paper, world, 0., normal), point['id'])


def _screen_signature(context, region, rv3d):
    area = context.area
    ui = area is not None and area.spaces.active.show_region_ui
    shelf = tuple((part.x, part.y, part.width, part.height) for part in area.regions if part.type == 'UI') if ui else ()
    return region.width, region.height, shelf, tuple(value for row in rv3d.perspective_matrix for value in row)


def _visible_candidates(context, region, rv3d, document, shapes, piece_id, evaluation, flat, clear):
    key = context.scene.as_pointer(), region.as_pointer()
    pane = context.scene.gpw_ui.pane_3d
    shape = shapes[piece_id]
    surface = _surface(context.scene, piece_id, shape, evaluation, flat)
    signature = (_screen_signature(context, region, rv3d), id(document), piece_id, flat, pane.hidden, pane.locked,
                 pane.solo, getattr(surface, 'token', None))
    cached = _candidate_cache.get(key)
    if cached is not None and cached[:2] == (signature, evaluation):
        return cached[2]
    piece = evaluation.get('piece') or shape.piece
    preview = (piece_id, evaluation, flat)
    vertices = tuple((pixel, marker) for pixel, marker in _vertex_screen(region, rv3d, piece_id, piece, evaluation, flat, surface)
                     if clear(pixel, 8) and _piece_front_clear(context, region, rv3d, pixel, marker, document, shapes, preview))
    _candidate_cache[key] = signature, evaluation, vertices
    return vertices


def _piece_front_clear(context, region, rv3d, pixel, marker, document, shapes, preview):
    targets = pick_pieces(context, region, rv3d, pixel, document, shapes, preview)
    if not targets:
        return True
    # The exact corner can straddle the rim, so allow a small numeric margin.
    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, pixel)
    if targets[0].piece_id == marker.hit.piece_id:
        return (Vector(marker.hit.world) - Vector(targets[0].world)).dot(direction) < .0005
    return (Vector(marker.hit.world) - Vector(targets[0].world)).dot(direction) < .0001


def pick_candidate(context, region, rv3d, pixel, *, mode, piece_id,
                   evaluation=None, flat=False, reference_name=None, hits=None):
    """Resolve one highlighted paper or reference surface point from the current pointer."""
    clear = placement_handles.visible_area(region, context.area)
    if not clear(pixel):
        return None
    if mode == 'PICK_REFERENCE_AXIS':
        result = pick_reference(context, region, rv3d, pixel, reference_name)
        return Candidate(result) if result is not None else None
    if (mode not in {'PICK_BASE', 'PICK_PIECE_AXIS'} or not piece_id or
            not workspace.is_visible(context, piece_id, '3D') or workspace.is_locked(context, piece_id, '3D')):
        return None
    from . import canvas

    document, shapes, _ = canvas._cached(context)
    shape = shapes.get(piece_id)
    if shape is None:
        return None
    evaluation = evaluation if evaluation is not None else _evaluated_piece(document, piece_id, shape, None)[0]
    preview = (piece_id, evaluation, flat)
    if hits is None:
        hits = pick_pieces(context, region, rv3d, pixel, document, shapes, preview)
    cursor = Vector(pixel)
    near = ((delta, marker) for point, marker in _visible_candidates(context, region, rv3d, document, shapes,
                piece_id, evaluation, flat, clear) if (delta := (cursor - Vector(point)).length) <= 9.)
    closest = min(near, key=lambda entry: entry[0], default=None)
    if closest:
        return closest[1]
    if hits and hits[0].piece_id == piece_id:
        return Candidate(hits[0])
    return None


def preview_tuple(hints):
    if hints.get('piece') and hints.get('preview') is not None:
        single = hints['piece'], hints['preview'], bool(hints.get('flat'))
        return (*single, hints['group_preview']) if hints.get('group_preview') else single
    return None


def needs_placement_view(document, hints):
    return (hints.get('active') or hints.get('selecting') or hints.get('show_reference') or hints.get('axis_points') or
            preview_tuple(hints) is not None or any(item.get('placed') for item in document.get('placements', {}).values())
            or any(p.get('pleats') for p in document['pieces'].values()))


def _paper_shader():
    global _sheet_shader
    if _sheet_shader is None:
        interface = gpu.types.GPUStageInterfaceInfo('gpw_placement_sheet')
        interface.smooth('VEC3', 'surfaceNormal')
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4', 'viewProjection')
        info.push_constant('VEC3', 'lightDirection')
        info.push_constant('VEC4', 'frontColor')
        info.push_constant('VEC4', 'backColor')
        info.vertex_in(0, 'VEC3', 'pos')
        info.vertex_in(1, 'VEC3', 'normal')
        info.vertex_out(interface)
        info.fragment_out(0, 'VEC4', 'fragColor')
        info.vertex_source('''
            void main()
            {
                surfaceNormal = normal;
                gl_Position = viewProjection * vec4(pos, 1.0);
            }
        ''')
        info.fragment_source('''
            void main()
            {
                vec4 tint = gl_FrontFacing ? frontColor : backColor;
                vec3 n = normalize(surfaceNormal) * (gl_FrontFacing ? 1.0 : -1.0);
                vec3 light = normalize(lightDirection);
                float lighting = 0.76 + 0.24 * max(0.0, dot(n, light));
                fragColor = vec4(tint.rgb * lighting, tint.a);
            }
        ''')
        _sheet_shader = gpu.shader.create_from_info(info)
    return _sheet_shader


def _surface_color(batch, front, back, transform=None):
    if batch is None:
        return
    shader = _paper_shader()
    shader.bind()
    view_projection = gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix()
    light = _WORLD_LIGHT
    if transform is not None:
        view_projection = view_projection @ transform
        light = transform.to_3x3().transposed() @ light
    shader.uniform_float('viewProjection', view_projection)
    shader.uniform_float('lightDirection', light)
    shader.uniform_float('frontColor', front)
    shader.uniform_float('backColor', back)
    batch.draw(shader)


def _stroke_shader():
    global _line_shader
    if _line_shader is None:
        _line_shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    return _line_shader


def _line_batch(kind, points):
    return batch_for_shader(_stroke_shader(), kind, {'pos': points}) if points else None


def _stroke(batch, color, width=1.75):
    if batch is None:
        return
    shader = _stroke_shader()
    shader.bind()
    shader.uniform_float('viewportSize', gpu.state.viewport_get()[2:])
    shader.uniform_float('lineWidth', width)
    shader.uniform_float('color', color)
    batch.draw(shader)


def _reference_batch(context, name):
    obj = _reference_object(context, name)
    if obj is None:
        return None
    model = obj.matrix_world
    model_key = tuple(value for row in model for value in row)
    stable = obj.original
    cache_key = (context.scene.as_pointer(), stable.as_pointer())
    signature = obj.data.as_pointer(), model_key
    cached = _reference_meshes.get(cache_key)
    if cached is not None and cached[0] == signature:
        return cached[1]
    mesh = obj.to_mesh()
    if mesh is None:
        return None
    try:
        mesh.calc_loop_triangles()
        normal_matrix = model.to_3x3().inverted_safe().transposed()
        coordinates = [model @ vertex.co for vertex in mesh.vertices]
        normals = [(normal_matrix @ vertex.normal).normalized() for vertex in mesh.vertices]
        triangles = [tuple(triangle.vertices) for triangle in mesh.loop_triangles]
        batch = batch_for_shader(_paper_shader(), 'TRIS', {'pos': coordinates, 'normal': normals},
                                 indices=triangles) if triangles else None
        _reference_meshes[cache_key] = signature, batch, stable.data.as_pointer()
        return batch
    finally:
        obj.to_mesh_clear()


def _axis_batches(scene, cylinder):
    key = (tuple(cylinder['axis_origin']), tuple(cylinder['axis_direction']), cylinder['radius'], tuple(cylinder['span']))
    cached = _guide_cache.get(scene.as_pointer())
    if cached is not None and cached[0] == key:
        return cached[1:]
    origin, direction = Vector(_meters(cylinder['axis_origin'])), Vector(cylinder['axis_direction']).normalized()
    radius = cylinder['radius'] * _MM
    lo, hi = [distance * _MM for distance in cylinder['span']]
    pad = min(.03, max(.006, radius * .25))
    bottom, top = origin + direction * (lo - pad), origin + direction * (hi + pad)
    across = direction.cross(Vector((1.0, 0.0, 0.0)))
    if across.length_squared < .1:
        across = direction.cross(Vector((0.0, 1.0, 0.0)))
    across.normalize()
    second = direction.cross(across).normalized()
    count = 48
    radials = [across * cos(tau * i / count) + second * sin(tau * i / count) for i in range(count)]
    # The display guide sits slightly inside the paper tessellation. True-radius rims
    # are retained at the ends, beyond the sheet, so the two surfaces do not compete.
    guide_radius = radius - min(.00022, radius * .055)
    points = [center + v * guide_radius for center in (bottom, top) for v in radials]
    normals = radials * 2
    triangles = []
    for i in range(count):
        j = (i + 1) % count
        triangles.extend(((i, j, count + j), (i, count + j, count + i)))
    fill = batch_for_shader(_paper_shader(), 'TRIS', {'pos': points, 'normal': normals}, indices=triangles)
    rings = [center + vertex * radius for center in (bottom, top) for i in range(count)
             for vertex in (radials[i], radials[(i + 1) % count])]
    rims = _line_batch('LINES', rings)
    axis = _line_batch('LINES', [bottom - direction * pad, top + direction * pad])
    _guide_cache[scene.as_pointer()] = key, fill, rims, axis
    return fill, rims, axis


def _theme(active, evaluation):
    if evaluation.get('status') in {'FROZEN', 'INVALID'}:
        return (.69, .32, .23, 1.0), (.44, .26, .23, 1.0), _ERROR
    if active:
        return (.21, .66, .69, 1.0), (.68, .46, .25, 1.0), (.57, .96, .96, 1.0)
    return (.20, .44, .55, 1.0), (.54, .33, .21, 1.0), (.66, .82, .88, 1.0)


def _pose_delta(original, preview):
    """World-to-world rigid transform between two poses of an unchanged sheet."""
    rotation = Matrix(preview['rotation_columns']).transposed() @ Matrix(original['rotation_columns'])
    result = rotation.to_4x4()
    result.translation = (Vector(preview['position']) - rotation @ Vector(original['position'])) * _MM
    return result


def draw_world(context, document, shapes, hints, drag=None):
    """Draw occluding paper surfaces plus optional references and translucent guides."""
    active = context.scene.gpw_ui.active_id
    from . import spatial_select
    group = set(spatial_select.ids(context)) if hints.get('active') or hints.get('selecting') else set()
    preview = preview_tuple(hints)
    pending = []
    for pid in sorted(shapes, key=lambda key: key == active):
        if not workspace.is_visible(context, pid, '3D'):
            continue
        shape = shapes[pid]
        evaluation, flat = _evaluated_piece(document, pid, shape, preview)
        if drag is not None and drag.moved and drag.piece['id'] == pid and preview is None:
            if drag.mode == 'LAYOUT' and not evaluation.get('placed'):
                dx, dy = drag.delta
                x, y = shape.piece['layout']
                evaluation = placement.evaluate(dict(shape.piece, layout=[x + dx, y + dy]))
            elif drag.shape is not None:
                shape = drag.shape
                evaluation = placement.evaluate_preview(evaluation, shape.piece, prior_piece=drag.piece)
        transform = None
        source = evaluation
        if pid in (hints.get('group_preview') or {}):
            source = document['placements'][pid]
            transform = _pose_delta(source, evaluation)
        pending.append((pid, _surface(context.scene, pid, shape, source, flat), evaluation, transform))
    blend, depth = gpu.state.blend_get(), gpu.state.depth_test_get()
    depth_mask = gpu.state.depth_mask_get()
    try:
        gpu.state.depth_test_set('LESS_EQUAL')
        gpu.state.depth_mask_set(True)
        gpu.state.blend_set('NONE')
        if hints.get('show_reference'):
            mannequin = _reference_batch(context, hints.get('reference'))
            _surface_color(mannequin, (.44, .45, .48, 1.), (.37, .38, .42, 1.))
        pstates = document.get('piece_states') or {}
        for pid, surface, evaluation, transform in pending:
            front, back, _ = _theme(pid == active, evaluation)
            st = pstates.get(pid) or {}
            level = document.get('panel_layers', {}).get(pid)
            if evaluation['status'] == 'OK':
                if st.get('deactivated'):
                    front, back = (.35, .37, .40, 1.0), (.28, .30, .33, 1.0)
                elif st.get('frozen'):
                    front, back = (.44, .78, .96, 1.0), (.34, .55, .78, 1.0)
                elif st.get('strengthened'):
                    front, back = (.95, .64, .18, 1.0), (.76, .46, .14, 1.0)
                elif level:
                    from . import panel_layers_ui
                    front, back = panel_layers_ui.colors(level)
            _surface_color(surface.fill_batch(), front, back, transform)
        gpu.state.depth_mask_set(False)
        gpu.state.blend_set('ALPHA')
        for pid, surface, evaluation, transform in pending:
            _, _, line = _theme(pid == active, evaluation)
            if pid in group and pid != active and evaluation['status'] == 'OK':
                line = (1.0, .79, .36, 1.0)
            with gpu.matrix.push_pop():
                if transform is not None:
                    gpu.matrix.multiply_matrix(transform)
                _stroke(surface.outline_batch(), line, width=2.5 if pid == active or pid in group else 1.5)
        active_evaluation = next((evaluation for pid, _, evaluation, _ in pending if pid == active), None)
        if hints.get('active') and active_evaluation is not None and active_evaluation.get('cylinder'):
            fill, rims, axis = _axis_batches(context.scene, active_evaluation['cylinder'])
            _surface_color(fill, _MUTED_AXIS, _MUTED_AXIS)
            _stroke(rims, (.43, .78, 1., .48), width=1.35)
            _stroke(axis, _AXIS, width=2.1)
        points = hints.get('axis_points') or ()
        if len(points) >= 2:
            _stroke(_line_batch('LINE_STRIP', points), _AXIS, width=2.3)
    finally:
        gpu.state.depth_mask_set(depth_mask)
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)


def _screen_lines(segments, color, width):
    vertices = [(x, y, 0.) for segment in segments for x, y in segment]
    _stroke(_line_batch('LINES', vertices), color, width=width)


def _screen_ring(pixel, radius, color, width=2.):
    x, y = pixel
    vertices = [(x + radius * cos(tau * i / 32), y + radius * sin(tau * i / 32), 0.) for i in range(33)]
    _stroke(_line_batch('LINE_STRIP', vertices), color, width=width)


def _screen_disk(pixel, radius, color):
    global _badge_shader
    if _badge_shader is None:
        _badge_shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    x, y = pixel
    points = [(x, y, 0.)]
    points.extend((x + radius * cos(tau * i / 24), y + radius * sin(tau * i / 24), 0.) for i in range(24))
    polygons = [(0, i + 1, (i + 1) % 24 + 1) for i in range(24)]
    _badge_shader.bind()
    _badge_shader.uniform_float('color', color)
    batch_for_shader(_badge_shader, 'TRIS', {'pos': points}, indices=polygons).draw(_badge_shader)


def overlay_width(context, region, y=36):
    if context.area is None or not context.area.spaces.active.show_region_ui:
        return region.width
    shelf = next((item for item in context.area.regions if item.type == 'UI' and item.width > 1), None)
    if shelf is not None and shelf.y - region.y - 8 < y < shelf.y - region.y + shelf.height + 8:
        return max(80, min(region.width, shelf.x - region.x - 8))
    return region.width


def _draw_handles(context, handles, cursor, region, label):
    hovered = placement_handles.pick(handles, cursor) if cursor is not None else None
    for handle in handles:
        if handle.segments:
            _screen_lines(handle.segments, (.036, .047, .067, .93), 4.6)
            _screen_lines(handle.segments, handle.color, 3.2 if hovered is handle else 2.0)
    for handle in handles:
        x, y = handle.pixel
        hot = hovered is handle
        if handle.kind in {'MOVE_AXIS', 'ROTATE_AXIS'}:
            _screen_disk(handle.pixel, handle.radius, (.036, .047, .067, 1.))
        _screen_ring(handle.pixel, handle.radius, (.036, .047, .067, 1.), width=4.)
        _screen_ring(handle.pixel, handle.radius, handle.color, width=2.8 if hot else 1.5)
        if handle.kind in {'MOVE_AXIS', 'ROTATE_AXIS'}:
            label(handle.caption, x - 3.45, y - 4, color=handle.color, size=11, limit=overlay_width(context, region, y))
            continue
        text_x = x + handle.radius + 4
        if handle.kind == 'BEND_RADIUS' and handle.segments and x < handle.segments[0][0][0]:
            text_x = x - handle.radius - 30
        label(handle.caption, text_x, y - 4, color=handle.color,
              background=True, size=12, limit=overlay_width(context, region, y))


_PICK_TEXT = {
    'PICK_BASE': '候选基点',
    'PICK_PIECE_AXIS': '候选片上轴点',
    'PICK_REFERENCE_AXIS': '候选参考面点',
}


def _draw_candidates(context, region, rv3d, document, shapes, piece_id, evaluation, hints, label):
    mode, pointer = hints.get('mode'), hints.get('pointer')
    clear = placement_handles.visible_area(region, context.area)
    if mode in {'PICK_BASE', 'PICK_PIECE_AXIS'} and evaluation is not None and piece_id in shapes:
        if workspace.is_visible(context, piece_id, '3D') and not workspace.is_locked(context, piece_id, '3D'):
            flat = bool(hints.get('flat'))
            vertices = _visible_candidates(context, region, rv3d, document, shapes, piece_id, evaluation, flat, clear)
            point_marks.draw(point_marks.batch([(pixel, 'point') for pixel, _ in vertices]))
    if pointer is None:
        return
    candidate = pick_candidate(context, region, rv3d, pointer, mode=mode, piece_id=piece_id,
                               evaluation=evaluation, flat=bool(hints.get('flat')), reference_name=hints.get('reference'))
    if candidate is None:
        if clear(pointer, 18):
            _screen_ring(pointer, 7, _ERROR, width=1.3)
        return
    pixel = view3d_utils.location_3d_to_region_2d(region, rv3d, candidate.hit.world)
    if pixel is None or not clear(pixel, 13):
        return
    color = (1., .79, .29, 1.)
    _screen_ring(pixel, 12., (.025, .045, .055, 1.), width=4.)
    _screen_ring(pixel, 12., color, width=2.7)
    point_marks.draw(point_marks.batch([(tuple(pixel), 'selected')]))
    label(_PICK_TEXT[mode], pixel[0] + 16, pixel[1] + 11, size=12, color=color, background=True,
          limit=overlay_width(context, region, pixel[1] + 11))


def draw_annotations(context, region, rv3d, document, shapes, hints, label):
    preview = preview_tuple(hints)
    active = context.scene.gpw_ui.active_id
    shape = shapes.get(active)
    current = None
    if shape is not None and workspace.is_visible(context, active, '3D'):
        current, _ = _evaluated_piece(document, active, shape, preview)
    glyphs = []
    clear = placement_handles.visible_area(region, context.area)

    def mark(world, style, text, color):
        pixel = view3d_utils.location_3d_to_region_2d(region, rv3d, world)
        if pixel is None:
            return
        if not clear(pixel, 9):
            return
        x, y = pixel
        glyphs.append((tuple(pixel), style))
        label(text, x + 12, y + 12, size=12, color=color, background=True,
              limit=overlay_width(context, region, y + 12))

    editing = bool(hints.get('active'))
    mode, manip, tab = hints.get('mode', 'IDLE'), hints.get('manip', 'MOVE'), hints.get('tab', 'TRANSFORM')
    handles = ()
    if editing and current is not None and not workspace.is_locked(context, active, '3D'):
        handles = _handles(context, region, rv3d, current, manip, mode, tab, active)
        if not any(handle.kind == 'MOVE_FREE' for handle in handles):
            mark(_meters(current['position']), 'selected', '' if tab == 'TRANSFORM' and handles else '摆位基点', _BASE)
    for i, xyz in enumerate(hints.get('axis_points') or ()):
        mark(xyz, 'handle-hover', f'轴采样点 {i + 1}', _AXIS)
    point_marks.draw(point_marks.batch(glyphs))
    _draw_handles(context, handles, hints.get('pointer'), region, label)
    if editing and mode in _PICK_TEXT:
        _draw_candidates(context, region, rv3d, document, shapes, active, current, hints, label)
    message = hints.get('error') or (current.get('warning') if current is not None else '')
    if message:
        label(message, 12, 59, color=_ERROR, background=True, limit=overlay_width(context, region, 59))
    if current is None:
        return
    cylinder = current.get('cylinder')
    if hints.get('active') and cylinder is not None:
        direction = '正向' if cylinder['direction'] > 0 else '反向'
        flat = ' · 暂看平片' if preview is not None and preview[2] else ''
        label(f"半径 {cylinder['radius']:.1f} mm · 卷角 {cylinder['angle_deg']:.1f}° · {direction}{flat}",
              12, 36, color=_AXIS, background=True, limit=overlay_width(context, region))


@persistent
def reference_geometry_changed(scene, depsgraph):
    if not _reference_meshes:
        return
    changed = set()
    for update in depsgraph.updates:
        original = update.id.original
        if isinstance(original, bpy.types.Mesh) or (isinstance(original, bpy.types.Object) and update.is_updated_geometry):
            changed.add(original.as_pointer())
    if changed:
        for key, item in list(_reference_meshes.items()):
            if key[1] in changed or item[2] in changed:
                del _reference_meshes[key]


def reset(clear_shaders=False):
    global _sheet_shader, _line_shader, _badge_shader
    _surfaces.clear()
    _reference_meshes.clear()
    _guide_cache.clear()
    _screen_cache.clear()
    _candidate_cache.clear()
    if clear_shaders:
        _sheet_shader = _line_shader = _badge_shader = None
