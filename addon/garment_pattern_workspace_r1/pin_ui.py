"""Right-viewport placement and inspection of temporary cloth pins."""

from dataclasses import dataclass, field

import bpy
from bpy.app.handlers import persistent
from bpy.props import StringProperty
from bpy_extras import view3d_utils
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import api, live_cloth, pins, placement_handles, placement_view, point_marks, workspace


TOOL = 'PIN'
MENU = 'GPW_MT_pin_list'
_RADIUS = 12
_MARKER_DEPTH_EPSILON = .000025
_HIGHLIGHT = (.32, .99, .94, 1.)
_RELEASED = (.67, .71, .77, 1.)
_INK = (.035, .06, .082, 1.)
_sessions = {}
_menu_pressed = {}
_keys = []


@dataclass
class _State:
    selected: str = ''
    replace: str = ''
    area: int | None = None
    pointer: tuple | None = None
    notice: str = ''
    surfaces: dict = field(default_factory=dict)
    paper_markers: dict = field(default_factory=dict)


@dataclass
class _LiveSurface:
    points: tuple
    triangles: tuple
    bounds: tuple
    bvh: object = None

    def cast(self, pid, origin, direction):
        if self.bvh is None:
            self.bvh = BVHTree.FromPolygons(self.points, self.triangles, all_triangles=True)
        point, normal, _, distance = self.bvh.ray_cast(origin, direction)
        if point is not None:
            return placement_view.Hit(pid, None, tuple(point), distance, tuple(normal))
        return None


def active(context):
    return workspace.role(context) == '3D' and context.scene.gpw_ui.tool == TOOL


def _state(context):
    return _sessions.setdefault(context.scene.session_uid, _State())


def _cancel_replacement(state):
    if state.replace:
        state.selected = state.replace = state.notice = ''


def _right_window(context):
    return (workspace.role(context) == '3D' and context.region is not None
            and context.region.type == 'WINDOW' and context.region_data is not None)


def _redraw(context):
    from . import canvas

    canvas.redraw(context)


def paper_hints(context, hints):
    """Show confirmed paper surfaces and the same reference used by the picker."""
    if active(context):
        settings = context.scene.gpw_place
        hints = dict(hints, selecting=True,
                     reference=settings.reference.name if settings.reference else None,
                     show_reference=bool(settings.reference and settings.show_reference))
    return hints


def _pixel(context, event):
    region = context.region
    return event.mouse_x - region.x, event.mouse_y - region.y


def observe(context, event):
    state = _state(context)
    pointer = _pixel(context, event) if active(context) and _right_window(context) else None
    area = context.area.as_pointer() if pointer is not None else None
    if (pointer, area) != (state.pointer, state.area):
        state.pointer, state.area = pointer, area
        if pointer is None:
            _redraw(context)
        else:
            context.area.tag_redraw()


def _surfaces(context, mode):
    if mode == 'IDLE':
        from . import canvas

        state = _state(context)
        state.surfaces.clear()
        document, shapes, _ = canvas._cached(context)
        chosen = context.scene.gpw_ui.active_id
        return [(pid, placement_view._surface(context.scene, pid, shapes[pid], document['placements'][pid], False))
                for pid in sorted(shapes, key=lambda pid: pid == chosen) if workspace.is_visible(context, pid, '3D')]

    cache = _state(context).surfaces
    visible = []
    for pid, (points, triangles) in live_cloth.surfaces(context.scene).items():
        if not points or not triangles or not workspace.is_visible(context, pid, '3D'):
            continue
        surface = cache.get(pid)
        if surface is None or surface.points is not points or surface.triangles is not triangles:
            surface = cache[pid] = _LiveSurface(points, triangles, placement_view._bounds(points))
        visible.append((pid, surface))
    for pid in cache.keys() - {pid for pid, _ in visible}:
        del cache[pid]
    return visible


def _inside_clip(view, point):
    x, y, z, w = view.perspective_matrix @ Vector((*point, 1.))
    return w > 0 and -w <= x <= w and -w <= y <= w and -w <= z <= w


def _front_hit(context, pixel, surfaces):
    region, view = context.region, context.region_data
    if not surfaces:
        return None
    bounds = (surface.bounds for _, surface in surfaces if surface.bounds is not None)
    origin, direction = placement_view._ray(region, view, pixel, bounds)
    front, depth = None, float('inf')
    settings = context.scene.gpw_place
    if settings.show_reference and settings.reference is not None:
        hit = placement_view.pick_reference(context, region, view, pixel, settings.reference.name)
        if hit is not None and _inside_clip(view, hit.world):
            front, depth = hit, (Vector(hit.world) - origin).dot(direction)
    for pid, surface in surfaces:
        if surface.bounds is None:
            continue
        center, radius = surface.bounds
        offset = center - origin
        axis = offset.dot(direction)
        if axis - radius > depth or (offset - axis * direction).length_squared > (radius + 1e-6) ** 2:
            continue
        hit = surface.cast(pid, origin, direction)
        if hit is not None and hit.distance <= depth and _inside_clip(view, hit.world):
            front, depth = hit, hit.distance
    return front


def _paper_position(state, ident, surface, xy):
    cached = state.paper_markers.get(ident)
    key = surface, tuple(xy)
    if cached is not None and cached[:2] == key:
        return cached[2]
    binding = pins.bind_triangle(xy, surface.paper, surface.triangles,
                                 boundary_tolerance_mm=placement_view._SAGITTA_MM)
    world = None
    if binding is not None:
        vertices, weights = binding
        world = sum((surface.world[index] * weight for index, weight in zip(vertices, weights)),
                    Vector((0., 0., 0.)))
    state.paper_markers[ident] = (*key, world)
    return world


def _positions(context, records, mode, clear, surfaces):
    scene, region, view = context.scene, context.region, context.region_data
    paper = dict(surfaces) if mode == 'IDLE' else None
    state = _state(context)
    for ident in state.paper_markers.keys() - records.keys():
        del state.paper_markers[ident]
    for ident, record in records.items():
        if not record['valid'] or not workspace.is_visible(context, record['piece'], '3D'):
            continue
        if paper is not None:
            surface = paper.get(record['piece'])
            world = _paper_position(state, ident, surface, record['xy']) if surface is not None else None
        else:
            world = live_cloth.pin_position(scene, ident)
        if world is None or not _inside_clip(view, world):
            continue
        center = view3d_utils.location_3d_to_region_2d(region, view, world)
        if center is not None and clear(center, _RADIUS):
            yield ident, center, Vector(world)


def _is_front(context, center, world, record, surfaces):
    hit = _front_hit(context, center, surfaces)
    return (hit is None or
            (hit.piece_id == record['piece'] and (Vector(hit.world) - world).length <= _MARKER_DEPTH_EPSILON))


def _nearest(context, pixel, projected, records, surfaces):
    cursor = Vector(pixel)
    candidates = [(distance, ident, center, world) for ident, center, world in projected
                  if (distance := (cursor - center).length_squared) <= _RADIUS ** 2
                  and not workspace.is_locked(context, records[ident]['piece'], '3D')]
    for _, ident, center, world in sorted(candidates, key=lambda item: item[:2]):
        if _is_front(context, center, world, records[ident], surfaces):
            return ident
    return ''


def _surface_hit(context, pixel, surfaces, document):
    hit = _front_hit(context, pixel, surfaces)
    if (hit is None or hit.piece_id is None or hit.paper is None
            or workspace.is_locked(context, hit.piece_id, '3D')
            or document['placements'][hit.piece_id]['status'] != 'OK'):
        return None
    return hit


def click(context, event, pixel):
    if not active(context) or not _right_window(context):
        return None
    if event.shift or event.alt or event.ctrl or event.oskey:
        return {'PASS_THROUGH'}
    clear = placement_handles.visible_area(context.region, context.area)
    if not clear(pixel):
        return {'FINISHED'}
    scene = context.scene
    state = _state(context)
    mode = live_cloth.state(scene)
    if mode != 'IDLE':
        _cancel_replacement(state)
    document = api.view(scene)
    records = document['pins']
    surfaces = _surfaces(context, mode)
    selected = _nearest(context, pixel, _positions(context, records, mode, clear, surfaces), records, surfaces)
    state.notice = ''
    try:
        if selected and not state.replace:
            if mode == 'PAUSED' and selected not in live_cloth.released_pins(scene):
                live_cloth.release_pins(scene, (selected,))
            state.selected = selected
        elif mode == 'IDLE':
            hit = _surface_hit(context, pixel, surfaces, document)
            if hit is not None:
                state.selected = pins.put(scene, hit.piece_id, hit.paper, pin_id=state.replace or None, actor='ui')['id']
                state.replace = ''
            else:
                state.notice = '请点击可见且未锁定的有效裁片表面。'
        else:
            state.selected = ''
    except (ValueError, RuntimeError) as issue:
        state.notice = str(issue)
    _redraw(context)
    return {'FINISHED'}


def cancel(context):
    if not active(context):
        return False
    state = _state(context)
    if state.replace:
        _cancel_replacement(state)
        _redraw(context)
    else:
        workspace.set_tool(context, 'SELECT_PICK')
    return True


def leave(context):
    _sessions.pop(context.scene.session_uid, None)


def _status(record, released, skipped, mode):
    if not record['valid']:
        return '失效'
    if record['id'] in skipped:
        return '本轮未固定'
    if record['id'] in released:
        return '本轮已释'
    return '待固定' if mode == 'IDLE' else '固定中'


def draw(context, region, label):
    scene = context.scene
    mode = live_cloth.state(scene)
    editing = active(context)
    if mode == 'IDLE' and not editing:
        return
    document = api.view(scene)
    records = document['pins']
    if not records and not editing:
        return
    state = _state(context)
    if mode != 'IDLE':
        _cancel_replacement(state)
    released = live_cloth.released_pins(scene) if mode != 'IDLE' else set()
    if not editing:
        records = {ident: record for ident, record in records.items() if ident not in released}
        if not records:
            return
    skipped = live_cloth.skipped_pins(scene) if mode != 'IDLE' else {}
    clear = placement_handles.visible_area(region, context.area)
    pointer = state.pointer if state.area == context.area.as_pointer() else None
    if pointer is not None and not clear(pointer, _RADIUS):
        pointer = None
    visible = []
    if records or (pointer is not None and mode == 'IDLE'):
        surfaces = _surfaces(context, mode)
        visible = [(ident, center, world) for ident, center, world in _positions(context, records, mode, clear, surfaces)
                   if _is_front(context, center, world, records[ident], surfaces)]
        if not editing:
            for _, center, _ in visible:
                placement_view._screen_disk(center, 4.5, _INK)
                placement_view._screen_disk(center, 2.6, point_marks.PIN_COLOR)
            return
        hovered = ''
        if pointer is not None and not state.replace:
            cursor = Vector(pointer)
            nearby = [((cursor - center).length_squared, ident) for ident, center, _ in visible
                      if not workspace.is_locked(context, records[ident]['piece'], '3D')]
            gap, ident = min(nearby, default=(float('inf'), ''))
            if gap <= _RADIUS ** 2:
                hovered = ident
        point_marks.draw(point_marks.batch([(center, 'pinned') for ident, center, _ in visible
                                           if ident not in released]))
        for ident, center, _ in visible:
            if ident in released:
                placement_view._screen_ring(center, 8, _INK, 4.)
                placement_view._screen_ring(center, 8, _RELEASED, 1.75)
                placement_view._screen_lines(((center + Vector((-4, -4)), center + Vector((4, 4))),),
                                             _RELEASED, 1.75)
            if ident == state.selected or ident == hovered:
                placement_view._screen_ring(center, 14, _INK, 4.)
                placement_view._screen_ring(center, 14, _HIGHLIGHT if ident == hovered else (1., 1., 1., 1.), 2.)
        if mode == 'IDLE' and pointer is not None and not hovered:
            hit = _surface_hit(context, pointer, surfaces, document)
            if hit is not None:
                placement_view._screen_ring(pointer, 8, _INK, 4.)
                placement_view._screen_ring(pointer, 8, _HIGHLIGHT, 2.)
                placement_view._screen_disk(pointer, 2.5, _HIGHLIGHT)

    instruction = {
        'IDLE': '点布面落针 · 选针后 Delete 删除 · Esc 退出',
        'RUNNING': '点针查看 · 空格暂停',
        'PAUSED': '点针释放 · 已释放的针可点选查看 · 空格继续',
    }[mode]
    replacing = records.get(state.replace) if mode == 'IDLE' else None
    if replacing is not None:
        instruction = f'重放 {replacing["name"]} · 点有效布面 · Esc 取消'
    label(instruction, 12, 12, background=True, limit=placement_view.overlay_width(context, region, 12))
    selected = records.get(state.selected)
    notice = state.notice
    if not notice and selected is not None:
        notice = f'{selected["name"]} · {_status(selected, released, skipped, mode)}'
    label(notice, 12, 34, color=_HIGHLIGHT, background=True, limit=placement_view.overlay_width(context, region, 34))


def _button(layout, action, text, *, pin_id='', icon='NONE', depress=False):
    command = layout.operator('gpw.pin_action', text=text, icon=icon, depress=depress)
    command.action, command.pin_id = action, pin_id


def draw_panel(layout, context):
    scene, state = context.scene, _state(context)
    document = api.view(scene)
    mode = live_cloth.state(scene)
    released = live_cloth.released_pins(scene) if mode != 'IDLE' else set()
    skipped = live_cloth.skipped_pins(scene) if mode != 'IDLE' else {}
    if mode == 'PAUSED':
        row = layout.row()
        row.enabled = any(record['valid'] and ident not in released and ident not in skipped
                          for ident, record in document['pins'].items())
        _button(row, 'RELEASE_ALL', '释放全部', icon='UNPINNED')
    if not document['pins']:
        layout.label(text='暂无固定点')
        return
    for ident, record in document['pins'].items():
        piece = document['pieces'].get(record['piece'])
        title = f'{record["name"]} · {_status(record, released, skipped, mode)}'
        box = layout.box()
        row = box.row(align=True)
        _button(row, 'SELECT', title, pin_id=ident, depress=state.selected == ident,
                icon='PINNED' if record['valid'] else 'ERROR')
        if mode == 'IDLE':
            if not record['valid']:
                _button(row, 'REPLACE', '重放', pin_id=ident)
            _button(row, 'REMOVE', '', pin_id=ident, icon='X')
        x, y = record['xy']
        box.label(text=f'{piece["name"] if piece is not None else "原裁片缺失"} · {x:.2f}, {y:.2f} mm')
        if mode == 'IDLE':
            cur_mode = record.get('mode', 'TEMP')
            mrow = box.row(align=True)
            for m_key, m_lbl in (('TEMP', '临时'), ('PERMANENT', '永久'), ('AVATAR', '随人台')):
                op = mrow.operator('gpw.pin_mode_set', text=m_lbl, depress=(cur_mode == m_key))
                op.pin_id = ident
                op.mode = m_key


def draw_toggle(layout, context):
    _button(layout, 'TOGGLE', '固定点', icon='PINNED', depress=active(context))


def arm_menu(context):
    _menu_pressed[context.window.as_pointer()] = context.area.as_pointer()


class GPW_OT_pin_menu_release(bpy.types.Operator):
    bl_idname = 'gpw.pin_menu_release'
    bl_label = '打开固定点清单'
    bl_description = '松开鼠标后打开当前布面上全部固定点的管理菜单'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return _right_window(context)

    def invoke(self, context, event):
        from . import spatial_toolbar

        area = _menu_pressed.pop(context.window.as_pointer(), None)
        if area != context.area.as_pointer():
            return {'PASS_THROUGH'}
        pixel = _pixel(context, event)
        rects = (rect for action, _, rect in spatial_toolbar.rows(context) if action == 'PIN_LIST')
        if spatial_toolbar.in_rectangles(pixel, rects):
            bpy.ops.wm.call_menu(name=MENU)
            return {'FINISHED'}
        return {'PASS_THROUGH'}


class GPW_MT_pin_list(bpy.types.Menu):
    bl_idname = MENU
    bl_label = '固定点清单'

    def draw(self, context):
        layout, scene = self.layout, context.scene
        document = api.view(scene)
        mode = live_cloth.state(scene)
        released = live_cloth.released_pins(scene)
        skipped = live_cloth.skipped_pins(scene)
        if mode == 'PAUSED':
            _button(layout, 'RELEASE_ALL', '释放全部', icon='UNPINNED')
            layout.separator()
        if not document['pins']:
            layout.label(text='暂无固定点')
        for ident, record in document['pins'].items():
            title = f'{record["name"]} · {_status(record, released, skipped, mode)}'
            if record['valid'] or mode != 'IDLE':
                _button(layout, 'SELECT', title, pin_id=ident, icon='PINNED' if record['valid'] else 'ERROR')
            else:
                layout.label(text=title, icon='ERROR')
                _button(layout, 'REPLACE', f'重放 {record["name"]}', pin_id=ident, icon='EYEDROPPER')
                _button(layout, 'REMOVE', f'删除 {record["name"]}', pin_id=ident, icon='X')
                layout.separator()


class GPW_OT_pin_action(bpy.types.Operator):
    bl_idname = 'gpw.pin_action'
    bl_label = '布料固定点'
    bl_description = '进入三维固定点模式、在布面扎针固定或释放已选固定点'
    bl_options = {'INTERNAL'}

    action: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    pin_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return workspace.role(context) == '3D'

    def execute(self, context):
        scene, state = context.scene, _state(context)
        mode = live_cloth.state(scene)
        if self.action == 'TOGGLE':
            workspace.set_tool(context, 'SELECT_PICK' if active(context) else TOOL)
            return {'FINISHED'}
        if not active(context):
            return {'CANCELLED'}
        records = api.view(scene)['pins']
        ident = state.selected if self.action == 'REMOVE_SELECTED' else self.pin_id
        record = records.get(ident)
        try:
            if self.action == 'RELEASE_ALL' and mode == 'PAUSED':
                live_cloth.release_pins(scene)
            elif self.action == 'SELECT' and record is not None:
                state.selected, state.replace = self.pin_id, ''
            elif self.action == 'REPLACE' and mode == 'IDLE' and record is not None and not record['valid']:
                state.selected = state.replace = self.pin_id
            elif self.action in {'REMOVE', 'REMOVE_SELECTED'} and mode == 'IDLE' and record is not None:
                if record['valid'] and workspace.is_locked(context, record['piece'], '3D'):
                    raise ValueError('这张裁片已锁定，请先解锁再删除固定点。')
                pins.remove(scene, ident, actor='ui')
                if ident == state.selected:
                    state.selected = state.replace = ''
            else:
                return {'CANCELLED'}
        except (ValueError, RuntimeError) as issue:
            self.report({'WARNING'}, str(issue))
            return {'CANCELLED'}
        state.notice = ''
        _redraw(context)
        return {'FINISHED'}


@persistent
def _clear(*_):
    _sessions.clear()
    _menu_pressed.clear()


_HOOKS = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)
_registered = []


def register():
    try:
        for cls in (GPW_OT_pin_action, GPW_MT_pin_list, GPW_OT_pin_menu_release):
            bpy.utils.register_class(cls)
            _registered.append(cls)
        config = bpy.context.window_manager.keyconfigs.addon
        if config is not None:
            keymap = config.keymaps.new(name='3D View', space_type='VIEW_3D')
            key = keymap.keymap_items.new(GPW_OT_pin_menu_release.bl_idname, 'LEFTMOUSE', 'RELEASE', head=True)
            _keys.append((keymap, key))
        for hook in _HOOKS:
            hook.append(_clear)
    except Exception:
        unregister()
        raise


def unregister():
    for hook in _HOOKS:
        if _clear in hook:
            hook.remove(_clear)
    while _keys:
        keymap, key = _keys.pop()
        keymap.keymap_items.remove(key)
    while _registered:
        bpy.utils.unregister_class(_registered.pop())
    _clear()
