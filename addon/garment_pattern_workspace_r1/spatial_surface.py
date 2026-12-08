"""Place an existing paper anchor at an evaluated reference surface."""

from dataclasses import dataclass
from math import degrees, isfinite, pi, radians

import bpy
from bpy.app.handlers import persistent
from bpy.props import FloatProperty, PointerProperty
from bpy_extras import view3d_utils
from mathutils import Euler, Quaternion, Vector

from . import api, placement, placement_handles, placement_ui, placement_view, point_marks, spatial_select, workspace


_MODE = 'PICK_SURFACE'
_PIN = (1.0, .75, .25, 1.0)
_NORMAL = (.36, .93, 1., 1.)
_WARN = (1., .44, .39, 1.)
_INK = (.05, .08, .11, 1.)
_sessions = {}
_registered = []
_restoring = set()


@dataclass
class _Session:
    area: int | None = None
    pointer: tuple | None = None
    sample: object | None = None
    reference_ptr: int | None = None
    issue: str = ''


def _session(context):
    return _sessions.setdefault(context.scene.as_pointer(), _Session())


def active(context):
    return placement_ui.active(context) and placement_ui.mode(context) == _MODE


def _redraw(context):
    from . import canvas

    canvas.redraw(context)


def _reference(context):
    settings = context.scene.gpw_place
    reference = settings.reference
    if (reference is None or reference.type != 'MESH'
            or context.scene.objects.get(reference.name) != reference):
        raise ValueError('请先在右侧「参考物」选择一个网格。')
    if not settings.show_reference:
        raise ValueError('请先显示指定参考物，再点取它的表面。')
    if not reference.data.polygons and not reference.modifiers:
        raise ValueError('指定参考物没有可拾取的网格表面。')
    return reference


def _selected(context):
    pieces = tuple(spatial_select.ids(context))
    if len(pieces) != 1:
        raise ValueError('贴到参考表面一次只处理一张裁片，请先单独选中一片。')
    piece = pieces[0]
    if not workspace.is_visible(context, piece, '3D') or workspace.is_locked(context, piece, '3D'):
        raise ValueError('请在三维窗显示所选裁片并解除锁定。')
    return piece


def _gap(value):
    if not isfinite(value) or value < 0.:
        raise ValueError('离面间距必须是大于或等于零的有限毫米数。')
    return value


def start(context):
    """Arm a normal placement trial and wait for a visible surface click."""
    if workspace.role(context) != '3D':
        raise ValueError('请在右侧三维视口使用「放到参考表面」。')
    _selected(context)
    _reference(context)
    _gap(context.scene.gpw_surface.gap_mm)
    placement_ui.begin_external_pick(context, _MODE)
    context.scene.gpw_place.flat = False
    _sessions[context.scene.as_pointer()] = _Session()
    _redraw(context)
    return {'FINISHED'}


def _window_point(context, event):
    region = context.region
    if workspace.role(context) != '3D' or not region or region.type != 'WINDOW' or context.region_data is None:
        return None
    pixel = (event.mouse_x - region.x, event.mouse_y - region.y)
    if placement_handles.visible_area(region, context.area)(pixel):
        return pixel
    return None


def observe(context, event):
    if not active(context):
        return
    session = _session(context)
    pixel = _window_point(context, event)
    area = context.area.as_pointer() if pixel is not None else None
    if session.pointer != pixel or session.area != area:
        session.pointer, session.area = pixel, area
        _redraw(context)


def _normal_rotation(evaluation, target):
    half_epsilon = 1e-7
    previous = Euler(tuple(radians(value) for value in evaluation['rotation_deg']), 'XYZ')
    paper_front = Vector(placement.front_normal(evaluation, evaluation['anchor_xy'])).normalized()
    aligned = paper_front.dot(target)
    if aligned > 1. - half_epsilon and paper_front.cross(target).length < half_epsilon:
        return list(evaluation['rotation_deg'])
    if aligned < -1. + half_epsilon and paper_front.cross(target).length < half_epsilon:
        # Antiparallel normals have equally short rotations about every tangent.
        local_x = previous.to_quaternion() @ Vector((1., 0., 0.))
        tangent = local_x - paper_front * local_x.dot(paper_front)
        if tangent.length_squared < 1e-8:
            tangent = paper_front.orthogonal()
        delta = Quaternion(tangent.normalized(), pi)
    else:
        delta = paper_front.rotation_difference(target)
    result = (delta @ previous.to_quaternion()).to_euler('XYZ', previous)
    return [degrees(component) for component in result]


def transform_action(evaluation, point_world_m, normal_world, gap_mm):
    """Create a rigid placement action. World input uses metres; the core uses millimetres."""
    gap = _gap(gap_mm)
    point = Vector(point_world_m)
    direction = Vector(normal_world)
    if len(point) != 3 or len(direction) != 3 or not all(isfinite(x) for x in (*point, *direction)):
        raise ValueError('取样位置或表面法线无效。')
    if direction.length_squared <= 1e-12:
        raise ValueError('该表面没有可用法线，请换一处取样。')
    direction.normalize()
    return {'op': 'placement_transform', 'position': list(point * 1000 + direction * gap),
            'rotation_deg': _normal_rotation(evaluation, direction)}


def _stage(context, hit):
    piece = _selected(context)
    reference = _reference(context)
    if hit.reference != reference.name:
        raise ValueError('指定参考物已更换，请在当前参考物表面重新取点。')
    evaluated = api.view(context.scene)['placements'].get(piece)
    if evaluated is None:
        raise ValueError('所选裁片已失效。')
    if evaluated['status'] == 'FROZEN':
        raise ValueError(evaluated['warning'])
    values = transform_action(evaluated, hit.world, hit.normal, context.scene.gpw_surface.gap_mm)
    return placement_ui.preview_external(context, values, next_mode=_MODE)


def _in_view(rv3d, point):
    x, y, z, w = rv3d.perspective_matrix @ Vector((*point, 1.))
    return w > 0 and -w <= x <= w and -w <= y <= w and -w <= z <= w


def _visible_hit(context, region, rv3d, pixel, reference):
    hit = placement_view.pick_reference(context, region, rv3d, pixel, reference.name)
    if hit is None:
        raise ValueError('没有点到指定参考物表面，请移动视角后重试。')
    if not _in_view(rv3d, hit.world):
        raise ValueError('参考表面位于当前视口裁切范围外，请调整视角后重试。')
    from . import canvas

    document, shapes, _ = canvas._cached(context)
    preview = placement_view.preview_tuple(placement_ui.view_hints(context))
    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, pixel).normalized()
    sheets = []
    for pid, shape in shapes.items():
        if not workspace.is_visible(context, pid, '3D'):
            continue
        evaluation, flat = placement_view._evaluated_piece(document, pid, shape, preview)
        surface = placement_view._surface(context.scene, pid, shape, evaluation, flat)
        if surface.bounds is None:
            continue
        center, radius = surface.bounds
        offset = center - Vector(hit.world)
        depth = offset.dot(direction)
        if depth < radius and (offset - depth * direction).length_squared <= radius * radius:
            sheets.append((pid, surface))
    if sheets:
        origin, direction = placement_view._ray(region, rv3d, pixel, (surface.bounds for _, surface in sheets))
        target_depth = (Vector(hit.world) - origin).dot(direction)
        for pid, surface in sheets:
            covered = surface.cast(pid, origin, direction)
            if covered is not None and covered.distance < target_depth - .0001 and _in_view(rv3d, covered.world):
                raise ValueError('当前位置的参考表面被裁片挡住，请绕看或暂时隐藏遮挡片。')
    return hit


def _invalidate(context, session, message):
    session.sample = session.reference_ptr = None
    session.issue = message
    placement_ui.invalidate_external(context, message)


def click(context, event):
    if not active(context) or event.type != 'LEFTMOUSE' or event.value != 'PRESS':
        return None
    pixel = _window_point(context, event)
    if pixel is None:
        return None
    session = _session(context)
    try:
        reference = _reference(context)
        hit = _visible_hit(context, context.region, context.region_data, pixel, reference)
        if _stage(context, hit):
            session.sample = hit
            session.reference_ptr = reference.as_pointer()
        else:
            session.sample = session.reference_ptr = None
        session.issue = ''
    except ValueError as issue:
        _invalidate(context, session, str(issue))
    _redraw(context)
    return {'FINISHED'}


def confirm(context):
    if not active(context):
        return False
    if not placement_ui.resolve(context, True):
        _redraw(context)
        return False
    _sessions.pop(context.scene.as_pointer(), None)
    return True


def cancel(context):
    if not active(context):
        return False
    placement_ui.resolve(context, False)
    _sessions.pop(context.scene.as_pointer(), None)
    return True


def validate_confirmation(context):
    """Protect all confirmation paths, including the workspace save dialog."""
    session = _session(context)
    _selected(context)
    gap = _gap(context.scene.gpw_surface.gap_mm)
    try:
        reference = _reference(context)
        if session.sample is None and placement_ui.preview_pose(context) is None:
            raise ValueError(session.issue or '还没有有效的参考面取样，请重新点取。')
        sample = session.sample or _recovered_sample(context, gap)
        if (sample is None or sample.reference != reference.name or
                (session.reference_ptr is not None and session.reference_ptr != reference.as_pointer())):
            raise ValueError('指定参考物已更换，请在新参考物表面重新点取。')
    except ValueError as issue:
        _invalidate(context, session, str(issue))
        raise
    return True


def reference_changed(context):
    """Drop stale samples immediately, even if the user soon restores the setting."""
    if not active(context):
        return
    session = _session(context)
    if session.sample is None:
        return
    try:
        reference = _reference(context)
        if reference.name != session.sample.reference or (session.reference_ptr is not None
                                                           and reference.as_pointer() != session.reference_ptr):
            raise ValueError('指定参考物已更换，请在新参考物表面重新点取。')
    except ValueError as issue:
        _invalidate(context, session, str(issue))
        _redraw(context)


def _recovered_sample(context, gap):
    """Read the sampled pose from the ordinary in-progress placement after reopening."""
    evaluation = placement_ui.preview_pose(context)
    reference = context.scene.gpw_place.reference
    if evaluation is None or reference is None:
        return None
    normal = Vector(placement.front_normal(evaluation, evaluation['anchor_xy']))
    point = (Vector(evaluation['position']) - normal * gap) / 1000
    return placement_view.Hit(None, None, tuple(point), 0., tuple(normal), reference.name)


def export_state(scene):
    session = _sessions.get(scene.as_pointer())
    if session is None or session.sample is None:
        return None
    sample = session.sample
    return {'world': list(sample.world), 'normal': list(sample.normal), 'reference': sample.reference,
            'gap_mm': scene.gpw_surface.gap_mm}


def restore_state(scene, data):
    if not isinstance(data, dict):
        return False
    try:
        x, y, z = (float(value) for value in data['world'])
        direction = Vector(tuple(float(value) for value in data['normal']))
        name = data['reference']
        gap = _gap(float(data['gap_mm']))
        if (len(direction) != 3 or direction.length_squared <= 1e-12 or
                not all(isfinite(v) for v in (x, y, z, *direction)) or not isinstance(name, str) or not name):
            return False
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    key = scene.as_pointer()
    _restoring.add(key)
    try:
        scene.gpw_surface.gap_mm = gap
        obj = scene.objects.get(name)
        _sessions[key] = _Session(sample=placement_view.Hit(None, None, (x, y, z), 0., tuple(direction.normalized()), name),
                                  reference_ptr=obj.as_pointer() if obj is not None else None)
    finally:
        _restoring.discard(key)
    return True


def _gap_changed(settings, context):
    if context.scene is None or context.scene.as_pointer() in _restoring or not active(context):
        return
    session = _session(context)
    if session.sample is None:
        _redraw(context)
        return
    try:
        reference = _reference(context)
        if session.reference_ptr is not None and session.reference_ptr != reference.as_pointer():
            raise ValueError('指定参考物已更换，请在新参考物表面重新点取。')
        if not _stage(context, session.sample):
            session.sample = session.reference_ptr = None
        session.issue = ''
    except ValueError as error:
        _invalidate(context, session, str(error))
    _redraw(context)


def _normal_arrow(region, rv3d, hit, clear, color, radius):
    center = view3d_utils.location_3d_to_region_2d(region, rv3d, hit.world)
    if center is None or not clear(center, radius):
        return None
    direction = Vector(hit.normal).normalized()
    projected = view3d_utils.location_3d_to_region_2d(region, rv3d, Vector(hit.world) + direction * .025)
    placement_view._screen_ring(center, radius, _INK, width=4.)
    placement_view._screen_ring(center, radius, color, width=2.)
    if projected is None or (projected - center).length < 2:
        placement_view._screen_disk(center, 3., color)
        return center
    step = (projected - center).normalized()
    across = Vector((-step.y, step.x))
    tip = center + step * 37.
    if clear(tip, 5):
        inner = center + step * radius
        base = tip - step * 8
        lines = ((inner, tip), (base + across * 4, tip), (tip, base - across * 4))
        placement_view._screen_lines(lines, _INK, 4.)
        placement_view._screen_lines(lines, color, 2.25)
    return center


def draw(context, region, rv3d, label):
    """Draw the point and normal that the real ray picker will accept."""
    if not active(context) or workspace.role(context) != '3D':
        return
    session = _session(context)
    clear = placement_handles.visible_area(region, context.area)
    labels = placement_view.overlay_width(context, region, 108)
    gap = context.scene.gpw_surface.gap_mm
    saved = placement_ui.preview_pose(context)
    sample = session.sample or (_recovered_sample(context, gap) if saved is not None and gap >= 0 else None)
    status = f'离面 {gap:g} mm · ' + ('Enter 确认 · Esc 取消' if sample else '单击参考表面取点 · Esc 取消')
    label(status, 12, 105, size=13, color=_NORMAL, background=True, limit=labels)
    if session.issue:
        label(session.issue, 12, 128, size=13, color=_WARN, background=True,
              limit=placement_view.overlay_width(context, region, 128))
    if sample is not None:
        mark = _normal_arrow(region, rv3d, sample, clear, _PIN, 12.)
        if mark is not None:
            label('采样点 · 外法线', mark[0] + 15, mark[1] + 10, size=12, color=_PIN, background=True,
                  limit=placement_view.overlay_width(context, region, mark[1] + 10))
        if saved is not None:
            pin = view3d_utils.location_3d_to_region_2d(region, rv3d, Vector(saved['position']) / 1000)
            if pin is not None and clear(pin, 4):
                point_marks.draw(point_marks.batch([(tuple(pin), 'selected')]))
    cursor = session.pointer
    if cursor is None or session.area != context.area.as_pointer() or not clear(cursor, 9):
        return
    try:
        reference = _reference(context)
        hit = _visible_hit(context, region, rv3d, cursor, reference)
    except ValueError:
        placement_view._screen_ring(cursor, 7, _WARN, width=1.5)
        return
    if sample is None or (Vector(hit.world) - Vector(sample.world)).length > .002:
        _normal_arrow(region, rv3d, hit, clear, _NORMAL, 8.)


class GPW_SurfaceSettings(bpy.types.PropertyGroup):
    gap_mm: FloatProperty(name='离面间距（mm）', description='沿参考网格的外法线离开表面', default=2.,
                          min=0., soft_max=50., precision=2, update=_gap_changed)


class GPW_OT_surface_gap(bpy.types.Operator):
    bl_idname = 'gpw.surface_gap'
    bl_label = '设置离面间距'
    bl_description = '设置裁片吸附到参考人台表面时自动预留的离肤毫米间隙'
    bl_options = {'INTERNAL'}

    distance_mm: FloatProperty(name='离面间距（mm）', default=2., precision=2, soft_min=0., soft_max=50.)

    @classmethod
    def poll(cls, context):
        return workspace.role(context) == '3D'

    def invoke(self, context, event):
        self.distance_mm = context.scene.gpw_surface.gap_mm
        return context.window_manager.invoke_props_dialog(self, title='设置离面间距', confirm_text='应用')

    def execute(self, context):
        try:
            context.scene.gpw_surface.gap_mm = _gap(self.distance_mm)
        except ValueError as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


@persistent
def _clear(*_):
    _sessions.clear()
    _restoring.clear()


def register():
    try:
        for cls in (GPW_SurfaceSettings, GPW_OT_surface_gap):
            bpy.utils.register_class(cls)
            _registered.append(cls)
        bpy.types.Scene.gpw_surface = PointerProperty(type=GPW_SurfaceSettings)
        bpy.app.handlers.load_pre.append(_clear)
    except Exception:
        unregister()
        raise


def unregister():
    if _clear in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_clear)
    if hasattr(bpy.types.Scene, 'gpw_surface'):
        del bpy.types.Scene.gpw_surface
    while _registered:
        bpy.utils.unregister_class(_registered.pop())
    _clear()
