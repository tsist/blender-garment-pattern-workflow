"""Ephemeral selection of pattern pieces in the right viewport."""

from dataclasses import dataclass

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import api, placement_handles, placement_view, workspace


@dataclass
class Selection:
    pieces: tuple[str, ...]
    active: str


_selected = {}
_applying = set()
_boxes = {}
_draw_handle = _shader = None


def _key(context):
    return context.scene.as_pointer()


def _eligible(context, pid):
    return (pid in api.view(context.scene)["pieces"] and workspace.is_visible(context, pid, "3D")
            and not workspace.is_locked(context, pid, "3D"))


def ids(context):
    """Return valid, visible, unlocked IDs with the active member last."""
    scene = context.scene
    if scene is None or not hasattr(scene, "gpw_ui"):
        return ()
    active = scene.gpw_ui.active_id
    entry = _selected.get(_key(context))
    stored = entry.pieces if entry is not None and entry.active == active else (active,)
    return tuple(pid for pid in stored if _eligible(context, pid))


def active_id(context):
    selected = ids(context)
    return selected[-1] if selected else ""


def _redraw(context):
    from . import canvas
    canvas.redraw(context)


def set_ids(context, selected, *, active=None):
    """Replace the current selection while retaining one shared active piece."""
    key = _key(context)
    ordered = tuple(dict.fromkeys(pid for pid in selected if _eligible(context, pid)))
    if active in ordered:
        ordered = (*[pid for pid in ordered if pid != active], active)
    next_active = ordered[-1] if ordered else ""
    prior = _selected.get(key)
    value = Selection(ordered, next_active)
    _selected[key] = value
    if context.scene.gpw_ui.active_id != next_active:
        _applying.add(key)
        try:
            workspace._select(context, next_active)
        finally:
            _applying.discard(key)
    elif value != prior:
        _redraw(context)
    return ordered


def selection_changed(context):
    """Mirror a selection made in the left pane or a list."""
    key = _key(context)
    if key in _applying:
        return
    pid = context.scene.gpw_ui.active_id
    _selected[key] = Selection((pid,) if _eligible(context, pid) else (), pid)


def reconcile(context):
    # Never destroy an open group trial merely because a member was locked.
    # The placement operator validates the entire original set before commit.
    from . import placement_ui

    if placement_ui.pending(context):
        return
    if context.scene is None or context.scene.gpw_ui.tool not in {"SELECT_PICK", "PLACE"}:
        return
    key = _key(context)
    current = context.scene.gpw_ui.active_id
    entry = _selected.get(key)
    if entry is not None and entry.active == current:
        if any(not _eligible(context, pid) for pid in entry.pieces):
            set_ids(context, ids(context), active=entry.active)
    elif current and not _eligible(context, current):
        clear(context)


def clear(context):
    return set_ids(context, ())


@persistent
def reset(*_args):
    _selected.clear()
    _applying.clear()
    _boxes.clear()


def _right_view(context):
    if context.workspace is None or context.screen is None:
        return None
    return next((area for area in context.screen.areas
                 if area.type == "VIEW_3D" and not area.spaces.active.region_3d.lock_rotation), None)


def _event_pixel(event, region):
    return Vector((event.mouse_x - region.x, event.mouse_y - region.y))


def _direct_allowed(context):
    from . import placement_ui, spatial_inspect, spatial_surface

    return (context.scene.gpw_ui.tool in {"SELECT_PICK", "PLACE"} and not placement_ui.pending(context)
            and not spatial_inspect.active(context) and not spatial_surface.active(context))


def click(context, event):
    region = context.region
    if region is None or region.type != "WINDOW":
        return {"PASS_THROUGH"}
    pixel = _event_pixel(event, region)
    if not placement_handles.visible_area(region, context.area)(pixel):
        return {"PASS_THROUGH"}
    if (event.type == "LEFTMOUSE" and event.value == "PRESS" and event.shift
            and not (event.alt or event.ctrl or event.oskey)):
        if not _direct_allowed(context):
            return {"PASS_THROUGH"}
        result = bpy.ops.gpw.spatial_select("INVOKE_DEFAULT", action="BOX", direct_add=True)
        # The nested select operator owns the modal handler. The dispatching
        # canvas operator completes immediately.
        return {"FINISHED"} if "RUNNING_MODAL" in result else result
    return _select_at(context, region, pixel, additive=event.shift, cycle=event.alt)


def _select_at(context, region, pixel, *, additive=False, cycle=False):
    hits = list(dict.fromkeys(hit.piece_id for hit in
                placement_view.pick_pieces(context, region, context.space_data.region_3d, pixel)))
    if not hits:
        if not additive:
            clear(context)
        return {"FINISHED"}
    selected = ids(context)
    current = context.scene.gpw_ui.active_id
    index = (hits.index(current) + 1) % len(hits) if cycle and current in hits else 0
    pid = hits[index]
    if additive and pid in selected:
        set_ids(context, (item for item in selected if item != pid), active=current)
    elif additive:
        set_ids(context, (*selected, pid), active=pid)
    else:
        set_ids(context, (pid,), active=pid)
    return {"FINISHED"}


def _rect(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))


def _intersects(triangle, bounds):
    """2D projected triangle vs rectangle, including crossing edges."""
    left, bottom, right, top = bounds
    if (max(p[0] for p in triangle) < left or min(p[0] for p in triangle) > right
            or max(p[1] for p in triangle) < bottom or min(p[1] for p in triangle) > top):
        return False
    center = ((left + right) / 2, (bottom + top) / 2)
    for a, b in zip(triangle, (*triangle[1:], triangle[0])):
        x, y = b[1] - a[1], a[0] - b[0]
        origin = center[0] * x + center[1] * y
        radius = (abs(x) * (right - left) + abs(y) * (top - bottom)) / 2
        dots = [(p[0] * x + p[1] * y) - origin for p in triangle]
        if min(dots) > radius or max(dots) < -radius:
            return False
    return True


def _box_hits(context, area, region, rectangle):
    from . import canvas

    document, shapes, _ = canvas._cached(context)
    view = area.spaces.active.region_3d
    preview = placement_view.preview_tuple(placement_view.view_hints(context))
    for pid, shape in sorted(shapes.items()):
        if not _eligible(context, pid):
            continue
        evaluation, flat = placement_view._evaluated_piece(document, pid, shape, preview)
        surface = placement_view._surface(context.scene, pid, shape, evaluation, flat)
        projected = [location_3d_to_region_2d(region, view, point) for point in surface.world]
        for face in surface.triangles:
            triangle = tuple(projected[index] for index in face)
            if all(point is not None for point in triangle) and _intersects(triangle, rectangle):
                yield pid
                break


def box_rect(context):
    if context.area is None:
        return None
    return _boxes.get(context.area.as_pointer())


def _draw_box():
    global _shader
    context = bpy.context
    rect = box_rect(context)
    if rect is None or workspace.role(context) != "3D":
        return
    if _shader is None:
        _shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    x1, y1, x2, y2 = rect
    corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    fill = batch_for_shader(_shader, "TRIS", {"pos": corners}, indices=((0, 1, 2), (0, 2, 3)))
    stroke = batch_for_shader(_shader, "LINE_STRIP", {"pos": corners + corners[:1]})
    previous = gpu.state.blend_get()
    try:
        gpu.state.blend_set("ALPHA")
        _shader.bind()
        _shader.uniform_float("color", (0.32, 0.85, 0.91, 0.18))
        fill.draw(_shader)
        _shader.uniform_float("color", (0.54, 0.95, 0.98, 0.9))
        stroke.draw(_shader)
    finally:
        gpu.state.blend_set(previous)


class GPW_OT_spatial_select(bpy.types.Operator):
    bl_idname = "gpw.spatial_select"
    bl_label = "选择三维裁片"
    bl_description = '在三维视口单击、加减或 Shift+拖框选择一张或多张裁片'

    action: EnumProperty(items=[("PICK", "单击选择", ""), ("BOX", "框选", ""),
                                ("ALL", "全选", ""), ("CLEAR", "清空", "")])
    direct_add: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return (context.scene is not None and hasattr(context.scene, "gpw_ui")
                and workspace.role(context) == "3D"
                and (context.scene.gpw_ui.tool == "SELECT_PICK" or _direct_allowed(context)))

    def execute(self, context):
        if context.scene.gpw_ui.tool != "SELECT_PICK":
            return {"CANCELLED"}
        if self.action == "ALL":
            set_ids(context, sorted(api.view(context.scene)["pieces"]), active=context.scene.gpw_ui.active_id)
        elif self.action == "CLEAR":
            clear(context)
        else:
            return {"CANCELLED"}
        return {"FINISHED"}

    def invoke(self, context, event):
        if self.action == "PICK":
            return click(context, event) if context.scene.gpw_ui.tool == "SELECT_PICK" else {"CANCELLED"}
        if self.action != "BOX":
            return self.execute(context)
        area = _right_view(context)
        if area is None or not context.window:
            return {"CANCELLED"}
        if not self.direct_add and context.scene.gpw_ui.tool != "SELECT_PICK":
            return {"CANCELLED"}
        self.area_id = area.as_pointer()
        self.window_id = context.window.as_pointer()
        self.screen_id = context.screen.as_pointer()
        self.scene_id = _key(context)
        self.start = None
        self.last = None
        self.dragging = False
        if self.direct_add:
            region = context.region
            if (not _direct_allowed(context) or region is None or region.type != "WINDOW"
                    or event.type != "LEFTMOUSE" or event.value != "PRESS"):
                return {"CANCELLED"}
            pixel = _event_pixel(event, region)
            if not placement_handles.visible_area(region, area)(pixel):
                return {"CANCELLED"}
            self.start = self.last = tuple(pixel)
            self.mode = "ADD"
            preferences = context.preferences
            threshold = preferences.inputs.drag_threshold_tablet if event.is_tablet else preferences.inputs.drag_threshold_mouse
            self.threshold = int(threshold * preferences.system.ui_scale)
        else:
            self.report({"INFO"}, "在右窗按住左键拖框。Shift 增选，Ctrl 减选。")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _finish(self, area):
        _boxes.pop(self.area_id, None)
        if area is not None:
            area.tag_redraw()

    def modal(self, context, event):
        area = _right_view(context)
        if (area is None or area.as_pointer() != self.area_id or context.screen.as_pointer() != self.screen_id
                or not context.window or context.window.as_pointer() != self.window_id
                or context.scene is None or _key(context) != self.scene_id
                or context.workspace.get(workspace.WORKSPACE_MARKER) != 1):
            self._finish(area)
            return {"CANCELLED"}
        if event.type == "WINDOW_DEACTIVATE" or (event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS"):
            self._finish(area)
            return {"CANCELLED"}
        region = next((item for item in area.regions if item.type == "WINDOW"), None)
        if region is None:
            self._finish(area)
            return {"CANCELLED"}
        with context.temp_override(area=area, region=region):
            allowed = _direct_allowed(context) if self.direct_add else context.scene.gpw_ui.tool == "SELECT_PICK"
        if not allowed:
            self._finish(area)
            return {"CANCELLED"}
        pixel = _event_pixel(event, region)
        visible = placement_handles.visible_area(region, area)
        if event.type == "LEFTMOUSE" and event.value == "PRESS" and self.start is None:
            if not visible(pixel):
                return {"PASS_THROUGH"}
            self.start = self.last = tuple(pixel)
            self.mode = "ADD" if event.shift else "SUBTRACT" if event.ctrl else "REPLACE"
            self.dragging = True
            _boxes[self.area_id] = _rect(self.start, self.last)
            area.tag_redraw()
            return {"RUNNING_MODAL"}
        if self.start is None:
            return {"PASS_THROUGH"}
        release = event.type == "LEFTMOUSE" and event.value == "RELEASE"
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"} or release:
            if not visible(pixel) and (self.direct_add or release):
                self._finish(area)
                return {"CANCELLED"}
            if self.direct_add and not self.dragging:
                # Blender's mouse threshold uses the larger absolute pixel delta.
                self.dragging = max(abs(a - b) for a, b in zip(pixel, self.start)) > self.threshold
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            if self.dragging and visible(pixel):
                self.last = tuple(pixel)
                _boxes[self.area_id] = _rect(self.start, self.last)
                area.tag_redraw()
            return {"RUNNING_MODAL"}
        if release:
            self._finish(area)
            with context.temp_override(area=area, region=region):
                if self.direct_add and not self.dragging:
                    return _select_at(context, region, self.start, additive=True)
                if not self.direct_add and (pixel - Vector(self.start)).length < 3:
                    return _select_at(context, region, pixel, additive=event.shift, cycle=event.alt)
                hits = tuple(_box_hits(context, area, region, _rect(self.start, pixel)))
            current = ids(context)
            if self.mode == "ADD":
                hits = (*current, *hits)
            elif self.mode == "SUBTRACT":
                removed = set(hits)
                hits = tuple(pid for pid in current if pid not in removed)
            set_ids(context, hits, active=context.scene.gpw_ui.active_id)
            return {"FINISHED"}
        return {"PASS_THROUGH"}


def register():
    global _draw_handle
    bpy.utils.register_class(GPW_OT_spatial_select)
    _draw_handle = bpy.types.SpaceView3D.draw_handler_add(_draw_box, (), "WINDOW", "POST_PIXEL")
    bpy.app.handlers.load_pre.append(reset)


def unregister():
    global _draw_handle, _shader
    bpy.app.handlers.load_pre.remove(reset)
    if _draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, "WINDOW")
    _draw_handle = _shader = None
    bpy.utils.unregister_class(GPW_OT_spatial_select)
    reset()
