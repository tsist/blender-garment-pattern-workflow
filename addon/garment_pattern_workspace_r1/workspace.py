"""Blender workspace, viewport roles, and transient editor controls."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from uuid import uuid4

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
import gpu
from gpu_extras.batch import batch_for_shader


TEMPLATE_NAME = "服装打板"
WORKSPACE_MARKER = "gpw_workspace_schema"
TEMPLATE = Path(__file__).with_name("workspace_template.blend")
_keymaps = []
_pending_windows = {}
_fillet_previews = {}
_returned_workspaces = {}
_offered_recoveries = set()
_recovery_session = uuid4().hex
_shelf_widths = {}
_shelf_sizes = {}
_shelf_categories = set()
_new_workspace_windows = set()
_toolbar_hover = {}
_shelf_draw = None
_shelf_shader = None
_RECOVERY_LIMIT = 2 * 1024 * 1024
_FRONT = (sqrt(0.5), sqrt(0.5), 0.0, 0.0)


def _redraw(context=None):
    from . import canvas
    canvas.redraw(context)


def configure_area(area, viewport_role):
    """Configure only an area that belongs to the dedicated workspace."""
    space = area.spaces.active
    space.show_region_header = False
    space.show_region_tool_header = False
    space.show_region_toolbar = False
    space.show_region_ui = False
    space.show_gizmo = False
    space.overlay.show_overlays = False
    space.shading.type = "SOLID"
    space.shading.background_type = "VIEWPORT"
    space.shading.background_color = (0.032, 0.042, 0.052)
    for prop in space.bl_rna.properties:
        if prop.identifier.startswith(("show_object_viewport_", "show_object_select_")):
            setattr(space, prop.identifier, False)
    region = space.region_3d
    region.lock_rotation = viewport_role == "2D"
    region.view_perspective = "ORTHO"
    region.view_rotation = _FRONT
    region.view_location = (0.0, 0.0, 0.0)
    region.view_distance = 1.0
    if viewport_role == "3D":
        from . import spatial_inspect
        spatial_inspect._orient(region, "ISO")
    # Keep the 3D property sidebar optional. The canvas remains usable at full width.


def _is_workspace(workspace):
    return bool(workspace and workspace.get(WORKSPACE_MARKER) == 1)


def role(context):
    area = context.area
    if not _is_workspace(context.workspace) or area is None or area.type != "VIEW_3D":
        return None
    return "2D" if area.spaces.active.region_3d.lock_rotation else "3D"


def _initialize_right_view(window, area):
    from . import spatial_inspect

    view = area.spaces.active.region_3d
    if view.lock_rotation:
        return
    if (view.view_perspective != "ORTHO" or abs(view.view_distance - 1.) > 1e-6
            or view.view_location.length_squared > 1e-12
            or any(abs(a - b) > 1e-6 for a, b in zip(view.view_rotation, _FRONT))):
        return
    spatial_inspect._orient(view, "ISO")
    region = next((r for r in area.regions if r.type == 'WINDOW'), None)
    if region is not None:
        with bpy.context.temp_override(window=window, area=area, region=region):
            try:
                spatial_inspect._fit(bpy.context, area, region, view, False)
            except ValueError:
                # A blank document or narrow window has no frameable extent.
                pass
        area.tag_redraw()


def toggle_shelf(context, desired_role, *, show=None):
    area = next((area for area in context.screen.areas if area.type == "VIEW_3D"
                 and area.spaces.active.region_3d.lock_rotation == (desired_role == "2D")), None)
    if area is None:
        area = context.area
    if area is not None:
        space = area.spaces.active
        space.show_region_ui = not space.show_region_ui if show is None else show
        if space.show_region_ui:
            _shelf_categories.discard(area.as_pointer())


_DOCK_PAD_X = 6
_DOCK_PAD_Y = 7
_DOCK_LEFT = 10
_BTN_LEFT = _DOCK_LEFT + _DOCK_PAD_X
_BTN_WIDTH = 114
_BTN_HEIGHT = 24
_BTN_GAP = 3
_GROUP_HDR = 15
_GROUP_GAP = 7
_DOCK_TOP_MARGIN = 16


def dock_right_x(context) -> int:
    rows = _toolbar_rows(context)
    if not rows:
        return 12
    return max(left + width for _, _, (left, _, width, _) in rows) + _DOCK_PAD_X


def _pack_groups(region_height: int, groups, *, default_width: int = _BTN_WIDTH, top_margin: int = _DOCK_TOP_MARGIN):
    """Pack grouped (mode, title) rows into pixel-aligned (group_name, [(mode, title, rect), ...])."""
    y = region_height - top_margin - _DOCK_PAD_Y
    packed = []
    for g_idx, (g_title, items) in enumerate(groups):
        if not items:
            continue
        if g_idx > 0:
            y -= _GROUP_GAP
        if g_title:
            y -= _GROUP_HDR
        g_rows = []
        for item in items:
            mode, title = item[0], item[1]
            w = item[2] if len(item) > 2 else default_width
            bottom = y - _BTN_HEIGHT
            if bottom < 38:
                break
            g_rows.append((mode, title, (_BTN_LEFT, bottom, w, _BTN_HEIGHT)))
            y = bottom - _BTN_GAP
        if g_rows:
            packed.append((g_title, tuple(g_rows)))
    return tuple(packed)


def _tool_groups(context):
    from . import allowance_ui, api, cut_ui, dart_ui, pleat_ui, grain_ui, internal_ui, mirror_ui, notch_ui, precise_tryon, spatial_toolbar

    if role(context) == "3D":
        return spatial_toolbar.grouped_rows(context)
    if context.scene.get(precise_tryon.SOURCE):
        return _pack_groups(context.region.height, (("审看", (("PRECISE_RETURN", "返回制版场景", 118),)),))
    if mirror_ui.current(context):
        return _pack_groups(context.region.height, (("镜像联动", mirror_ui.rows(context)),), default_width=124)
    if cut_ui.pending(context):
        return _pack_groups(context.region.height, (("沿线切片", cut_ui.rows(context)),), default_width=118)
    tool = context.scene.gpw_ui.tool
    if tool == 'FASTENER':
        from . import fastener_ui
        return _pack_groups(context.region.height, (("开合件", fastener_ui.rows(context.scene)),), default_width=124)
    if tool == allowance_ui.TOOL:
        actions = [*allowance_ui.rows(context), ('PAPER_DXF', '导出足尺纸样')]
        return _pack_groups(context.region.height, (("缝份设置", actions),), default_width=124)
    if tool == pleat_ui.TOOL:
        actions = [(pleat_ui.TOOL, '折线／褶裥'), *pleat_ui.rows(context)]
        return _pack_groups(context.region.height, (("折线与褶裥", actions),), default_width=126)
    if tool == dart_ui.TOOL:
        actions = [('DART', '省道 · 当前'), *dart_ui.rows(context)]
        return _pack_groups(context.region.height, (("省道编辑", actions),), default_width=120)

    # Focused sub-tool mode rows
    if tool == "SEAM":
        from . import seam_ui
        return _pack_groups(
            context.region.height,
            (
                ("配缝", (("SEAM", "配缝 · 当前"), *seam_ui.rows(context.scene), ("SEAM_LIST", "缝清单"))),
                ("返回", (("SELECT", "选片／排版"), ("EDIT", "修点／边"))),
            ),
            default_width=118,
        )
    if tool == notch_ui.TOOL:
        return _pack_groups(
            context.region.height,
            (
                ("剪口", ((notch_ui.TOOL, "剪口 · 当前"), *notch_ui.rows(context.scene))),
                ("返回", (("SELECT", "选片／排版"), ("EDIT", "修点／边"))),
            ),
            default_width=118,
        )
    if tool == internal_ui.TOOL:
        return _pack_groups(
            context.region.height,
            (
                ("片内线", ((internal_ui.TOOL, "片内线 · 当前"), *internal_ui.rows(context))),
                ("返回", (("SELECT", "选片／排版"), ("EDIT", "修点／边"))),
            ),
            default_width=118,
        )
    if tool == grain_ui.TOOL:
        return _pack_groups(
            context.region.height,
            (
                ("布纹与面料", ((grain_ui.TOOL, "布纹 · 当前"), (grain_ui.ANGLE, "数值角度"), (grain_ui.FABRIC, "面料设置"))),
                ("返回", (("SELECT", "选片／排版"), ("EDIT", "修点／边"))),
            ),
            default_width=118,
        )

    # Standard 2D Pattern Drafting Dock (cleanly grouped into 4 commercial sections)
    draft_items = [("SELECT", "选片／排版"), ("DRAW", "画轮廓"), ("EDIT", "修点／边")]
    mirror_entries = list(mirror_ui.entry_rows(context))
    if mirror_entries:
        draft_items.extend(mirror_entries)
    draft_items.extend(cut_ui.rows(context))
    draft_items.extend(mirror_ui.rows(context))

    craft_items = [
        (dart_ui.TOOL, "省道"),
        (pleat_ui.TOOL, "折线／褶裥"),
        (allowance_ui.TOOL, "缝份"),
        ("FASTENER_ENTER", "开合件"),
        (notch_ui.TOOL, "剪口"),
        (internal_ui.TOOL, "片内线"),
    ]
    seam_items = [
        ("SEAM", "配缝"),
        ("SEAM_LIST", "缝清单"),
        (grain_ui.TOOL, "布纹／面料"),
        ("MESH_TOOLS", "裁片网格"),
    ]
    details = "尺寸与偏移" if tool == "EDIT" else "侧边工作台"
    out_items = [("DETAILS", details)]
    if tool == 'SELECT':
        out_items.append(('PAPER_DXF', '导出足尺纸样'))
    if api.is_edit_locked(context.scene):
        out_items.append(("HANDOFF", "完成编辑"))

    return _pack_groups(
        context.region.height,
        (("制版", draft_items), ("工艺", craft_items), ("缝合与网格", seam_items), ("输出", out_items)),
        default_width=_BTN_WIDTH,
    )


def _toolbar_groups(context):
    groups = list(_tool_groups(context))
    if role(context) == '2D' and bpy.ops.gpw.canvas_redo.poll() and groups:
        last_rows = groups[-1][1]
        x, y, width, height = last_rows[-1][2]
        ny = y - height - _BTN_GAP
        if ny >= 40:
            groups[-1] = (groups[-1][0], (*last_rows, ('REDO', '重做  Ctrl Y', (x, ny, width, height))))
    return tuple(groups)


def _tool_rows(context):
    return [row for _, rows in _tool_groups(context) for row in rows]


def _toolbar_rows(context):
    return [row for _, rows in _toolbar_groups(context) for row in rows]


def observe_toolbar_hover(context, event):
    """Track pointer hover over the custom 2D/3D floating toolbars for smooth highlights & tooltips."""
    from . import notice
    notice.track(context, event)
    if role(context) is None or context.region is None or context.region.type != "WINDOW":
        return
    key = (context.window.as_pointer(), context.area.as_pointer())
    x, y = event.mouse_x - context.region.x, event.mouse_y - context.region.y
    found = None
    for mode, title, rect in _toolbar_rows(context):
        left, bottom, width, height = rect
        if left <= x < left + width and bottom <= y < bottom + height:
            found = (mode, title, rect)
            break
    previous = _toolbar_hover.get(key)
    if (previous[0] if previous else None) != (found[0] if found else None):
        if found is None:
            _toolbar_hover.pop(key, None)
        else:
            _toolbar_hover[key] = found
        context.area.tag_redraw()


def route_toolbar_event(context, event):
    if event.type != "LEFTMOUSE" or event.value != "PRESS" or role(context) is None:
        return False
    if context.region.type != "WINDOW":
        return False
    x, y = event.mouse_x - context.region.x, event.mouse_y - context.region.y
    for mode, _title, (left, bottom, width, height) in _toolbar_rows(context):
        if left <= x < left + width and bottom <= y < bottom + height:
            if mode == 'REDO':
                bpy.ops.gpw.canvas_redo()
            elif mode == 'PRECISE_RETURN':
                bpy.ops.gpw.view_precise_tryon()
            elif mode.startswith('FASTENER_'):
                from . import fastener_ui
                fastener_ui.dispatch(context, mode)
            elif mode.startswith('SA_'):
                bpy.ops.gpw.allowance_action(action=mode.removeprefix('SA_'))
            elif mode.startswith('PLEAT_'):
                bpy.ops.gpw.pleat_action(action=mode.removeprefix('PLEAT_'))
            elif mode.startswith('DART_'):
                bpy.ops.gpw.dart_action(action=mode.removeprefix('DART_'))
            elif mode.startswith('CUT_'):
                from . import cut_ui

                cut_ui.dispatch(context, mode)
            elif mode.startswith('MIRROR_'):
                from . import mirror_ui

                mirror_ui.dispatch(context, mode)
            elif role(context) == "3D":
                from . import spatial_toolbar
                spatial_toolbar.dispatch(context, mode)
            elif mode == 'PAPER_DXF':
                if bpy.ops.gpw.export_paper_dxf.poll():
                    bpy.ops.gpw.export_paper_dxf('INVOKE_DEFAULT')
            elif mode == "MESH_TOOLS":
                bpy.ops.gpw.mesh_tools("INVOKE_DEFAULT")
            elif mode == "DETAILS":
                toggle_shelf(context, "3D")
            elif mode in {"GRAIN_ANGLE", "GRAIN_FABRIC"}:
                from . import grain_ui
                grain_ui.arm_popup(context, mode)
            elif mode.startswith("INTERNAL_LINE_"):
                from . import internal_ui

                internal_ui.dispatch(context, mode, pointer=True)
            elif mode.startswith("NOTCH_"):
                from . import notch_ui
                notch_ui.dispatch(context, mode)
            elif mode in {"SEAM_LIST", "SEAM_RANGE", "SEAM_RANGE_A", "SEAM_RANGE_B", "SEAM_DELETE"}:
                # Open native popups on mouse release, so the opening click cannot select a control in them.
                from . import seam_ui
                seam_ui.arm_popup(context, mode)
            elif mode.startswith("SEAM_"):
                from . import seam_ui
                seam_ui.dispatch(context, mode)
            else:
                set_tool(context, mode)
            return True
    return False


_PRIMARY_MODES = frozenset((
    "SIM_TOGGLE", "AUTO_FIT_STATIC", "AUTO_FIT_ARRANGE", "UNIVERSAL_ARRANGE", "PRECISE_RETURN", "PAPER_DXF",
))
_WARN_MODES = frozenset((
    "CLEAR_STALE_PLACEMENT", "AVATAR_RESTART", "AVATAR_FOCUS", "GRAIN_RESTART", "AUTO_FIT_CANCEL",
))


def _draw_tools():
    from . import internal_ui, mirror_ui, notch_ui, simulation_view, spatial_toolbar, ui_chrome

    context = bpy.context
    if role(context) is None or context.region.type != "WINDOW":
        return
    groups = _toolbar_groups(context)
    if not groups:
        return
    all_rows = [row for _, rows in groups for row in rows]
    if not all_rows:
        return

    current_mode = context.scene.gpw_ui.tool
    is_3d = role(context) == "3D"
    hover_entry = _toolbar_hover.get((context.window.as_pointer(), context.area.as_pointer()))
    hover_mode = hover_entry[0] if hover_entry else None
    sim_running = is_3d and simulation_view.state(context.scene) == "RUNNING"

    # Outer translucent Blender-5.3 glass dock container
    min_x = min(r[0] for _, _, r in all_rows) - _DOCK_PAD_X
    max_x = max(r[0] + r[2] for _, _, r in all_rows) + _DOCK_PAD_X
    min_y = min(r[1] for _, _, r in all_rows) - _DOCK_PAD_Y
    first_hdr = _GROUP_HDR if groups[0][0] else 0
    max_y = max(r[1] + r[3] for _, _, r in all_rows) + first_hdr + _DOCK_PAD_Y

    prev_blend = gpu.state.blend_get()
    gpu.state.blend_set("ALPHA")
    try:
        ui_chrome.draw_rounded_rect(min_x, min_y, max_x - min_x, max_y - min_y, ui_chrome.DOCK_BG, radius=7.0)
        ui_chrome.draw_rounded_border(min_x, min_y, max_x - min_x, max_y - min_y, ui_chrome.DOCK_BORDER, radius=7.0, line_width=1.0)

        for g_idx, (g_title, rows) in enumerate(groups):
            top_row_y = rows[0][2][1] + rows[0][2][3]
            if g_idx > 0:
                div_y = top_row_y + (_GROUP_HDR if g_title else 0) + _GROUP_GAP * 0.55
                ui_chrome.draw_line(min_x + 7, div_y, max_x - 7, div_y, ui_chrome.DOCK_DIVIDER, line_width=1.0)
            if g_title:
                ui_chrome.draw_text(g_title, min_x + 9, top_row_y + 4, size=10, color=ui_chrome.DOCK_GROUP_TEXT)

            for mode, title, (left, bottom, width, height) in rows:
                selected = spatial_toolbar.selected(context, mode) if is_3d else mode == current_mode
                if mode.startswith("FASTENER_"):
                    from . import fastener_ui
                    selected = current_mode == fastener_ui.TOOL and mode == fastener_ui.PREFIX + fastener_ui.state(context.scene).mode
                elif mode.startswith("PLEAT_"):
                    from . import pleat_ui
                    selected = mode == "PLEAT_" + pleat_ui.state(context.scene).kind
                elif mode.startswith("MIRROR_"):
                    selected = mirror_ui.shelf_selected(context, mode)
                elif mode == "SEAM_ALIGN":
                    selected = context.scene.gpw_seam_align
                if not is_3d and mode.startswith("NOTCH_"):
                    selected = notch_ui.shelf_selected(context.scene, mode)
                elif not is_3d and mode.startswith("INTERNAL_LINE_"):
                    selected = internal_ui.shelf_selected(context, mode)

                hovered = (mode == hover_mode)
                is_running_btn = (mode == "SIM_TOGGLE" and sim_running)
                is_primary = (mode in _PRIMARY_MODES)
                is_warn = (mode in _WARN_MODES)

                if is_running_btn:
                    bg, border, accent = ui_chrome.BTN_RUNNING_BG, ui_chrome.BTN_RUNNING_BORDER, ui_chrome.BTN_RUNNING_ACCENT
                elif is_warn:
                    bg, border, accent = ui_chrome.BTN_WARN_BG, ui_chrome.BTN_WARN_BORDER, ui_chrome.BTN_WARN_ACCENT
                elif selected:
                    bg, border, accent = ui_chrome.BTN_ACTIVE_BG, ui_chrome.BTN_ACTIVE_BORDER, ui_chrome.BTN_ACTIVE_ACCENT
                elif is_primary:
                    bg = ui_chrome.BTN_PRIMARY_HOVER_BG if hovered else ui_chrome.BTN_PRIMARY_BG
                    border, accent = ui_chrome.BTN_PRIMARY_BORDER, ui_chrome.BTN_PRIMARY_ACCENT
                elif hovered:
                    bg, border, accent = ui_chrome.BTN_HOVER_BG, ui_chrome.BTN_HOVER_BORDER, None
                else:
                    bg, border, accent = ui_chrome.BTN_IDLE_BG, ui_chrome.BTN_IDLE_BORDER, None

                ui_chrome.draw_rounded_rect(left, bottom, width, height, bg, radius=4.5)
                ui_chrome.draw_rounded_border(left, bottom, width, height, border, radius=4.5, line_width=1.0)
                if accent is not None:
                    ui_chrome.draw_rounded_rect(left + 2.0, bottom + 4.0, 2.8, height - 8.0, accent, radius=1.4)
                if is_running_btn:
                    ui_chrome.draw_disk(left + width - 9.0, bottom + height * 0.5, 3.2, ui_chrome.BTN_RUNNING_ACCENT)

                text_x = left + (10 if accent is not None else 8)
                text_w = width - (24 if is_running_btn else 14)
                ui_chrome.draw_text(title, text_x, bottom + 7, size=12, color=ui_chrome.TEXT_PRIMARY, max_width=text_w)

        # Render sleek contextual hover tooltip card beside the hovered button
        if hover_entry is not None:
            h_mode, h_title, (hl, hb, hw, hh) = hover_entry
            tip_title, tip_body = ui_chrome.tooltip_for(h_mode, h_title)
            ui_chrome.draw_tooltip(
                max_x + 10.0,
                hb + hh * 0.5,
                tip_title,
                tip_body,
                context.region.width,
                context.region.height,
            )
    finally:
        gpu.state.blend_set(prev_blend)


def _pane_state(context, viewport_role=None):
    viewport_role = viewport_role or role(context)
    if not viewport_role or context.scene is None:
        return None
    return getattr(context.scene.gpw_ui, "pane_" + viewport_role.lower())


def _ids(text):
    return set(text.splitlines())


def is_visible(context, pid, viewport_role=None):
    pane = _pane_state(context, viewport_role)
    return pane is None or (pid not in _ids(pane.hidden) and (not pane.solo or pid in _ids(pane.solo)))


def is_locked(context, pid, viewport_role=None):
    pane = _pane_state(context, viewport_role)
    return pane is not None and pid in _ids(pane.locked)


def change_visibility(context, pid, operation, view):
    change_group_visibility(context, (pid,) if pid else (), operation, view)


def change_group_visibility(context, pieces, operation, view):
    from . import spatial_select
    targets = set(pieces)
    for viewport_role in (("2D", "3D") if view == "BOTH" else (view,)):
        state = _pane_state(context, viewport_role)
        if operation == "RESTORE":
            state.hidden = ""
            state.solo = ""
        elif operation == "UNLOCK":
            state.locked = ""
        elif operation == "SOLO":
            state.solo = "" if _ids(state.solo) == targets else "\n".join(sorted(targets))
            state.hidden = "\n".join(sorted(_ids(state.hidden) - targets))
        else:
            attr = "hidden" if operation == "HIDE" else "locked"
            current = _ids(getattr(state, attr))
            updated = current - targets if targets <= current else current | targets
            setattr(state, attr, "\n".join(sorted(updated)))
    if view in {"3D", "BOTH"}:
        spatial_select.reconcile(context)


def fillet_preview(context):
    from . import api

    if context.scene is None:
        return None
    preview = _fillet_previews.get(context.scene.as_pointer())
    if preview is None:
        return None
    ui = context.scene.gpw_ui
    if (preview["piece"], preview["point"], preview["revision"]) != (
        ui.active_id, ui.point_id, api.view(context.scene)["revision"]
    ):
        return None
    return preview


def set_fillet_preview(context, preview=None):
    key = context.scene.as_pointer()
    if preview is None:
        _fillet_previews.pop(key, None)
    else:
        _fillet_previews[key] = preview
    _redraw(context)


def _select(context, pid):
    from . import placement_ui, spatial_select
    ui = context.scene.gpw_ui
    ui.active_id, ui.point_id, ui.edge_id = pid, "", ""
    if ui.tool == 'ALLOWANCE':
        from . import allowance_ui
        allowance_ui.selection_changed(context, pid)
    spatial_select.selection_changed(context)
    if ui.tool == "PLACE":
        placement_ui.selection_changed(context)
    elif ui.tool == "SELECT_PICK":
        context.scene.gpw_place.flat = False
    set_fillet_preview(context)


def request_selection(context, pid, *, allowance_pick=None):
    """Resolve a pending edit before switching pieces."""

    if pid == context.scene.gpw_ui.active_id:
        from . import spatial_select
        if len(spatial_select.ids(context)) > 1 and not _has_pending(context):
            spatial_select.set_ids(context, (pid,))
        return True
    if pid and is_locked(context, pid):
        return False
    from . import mirror_ui
    if mirror_ui.current(context):
        return False
    if _has_pending(context):
        from . import allowance_ui
        if context.scene.gpw_ui.tool == allowance_ui.TOOL and allowance_ui.pending(context):
            allowance_ui.request_switch(context,pid,allowance_pick)
        else:
            bpy.ops.gpw.resolve_draft("INVOKE_DEFAULT", intent="SELECT", target=pid)
        return False
    _select(context, pid)
    return True


def _has_pending(context):
    from . import allowance_ui, fastener_ui
    from . import canvas, cut_ui, internal_ui, placement_ui, surface_pen_ui
    from . import dart_ui
    from . import pleat_ui
    return (fastener_ui.pending(context) or allowance_ui.pending(context) or pleat_ui.pending(context) or dart_ui.pending(context) or canvas.has_draft(context) or placement_ui.pending(context)
            or internal_ui.pending(context) or cut_ui.pending(context) or surface_pen_ui.pending(context))


def set_tool(context, tool, *, open_placement_shelf=True):
    from . import api, grain_ui, internal_ui, live_cloth, mirror_ui, notch_ui, pin_ui, placement_ui, spatial_inspect, surface_pen_ui

    ui = context.scene.gpw_ui
    if ui.tool == 'ALLOWANCE' and tool != ui.tool:
        from . import allowance_ui
        if allowance_ui.state(context.scene).switch:
            _redraw(context);return
    if tool != ui.tool and mirror_ui.current(context):
        mirror_ui.cancel(context)
    if tool != ui.tool and _has_pending(context):
        bpy.ops.gpw.resolve_draft("INVOKE_DEFAULT", intent="TOOL", target=tool)
        return
    if ui.tool == 'FASTENER' and tool != ui.tool:
        from . import fastener_ui
        fastener_ui.leave(context.scene)
    if ui.tool == 'PLEAT' and tool != 'PLEAT':
        from . import pleat_ui
        pleat_ui.reset(context)
    if ui.tool == 'ALLOWANCE' and tool != 'ALLOWANCE':
        from . import allowance_ui
        allowance_ui.reset(context)
    if ui.tool == 'DART' and tool != 'DART':
        from . import dart_ui
        dart_ui._clear_preview(context, keep=False)
    if ui.tool == "PLACE" and tool != "PLACE":
        placement_ui.leave(context)
    if ui.tool == pin_ui.TOOL and tool != pin_ui.TOOL:
        pin_ui.leave(context)
    if ui.tool == grain_ui.TOOL and tool != grain_ui.TOOL:
        grain_ui.leave(context)
    if tool != ui.tool and internal_ui.TOOL in {tool, ui.tool}:
        internal_ui.leave(context)
    if tool != ui.tool and notch_ui.TOOL in {tool, ui.tool}:
        notch_ui.leave(context)
    if ui.tool == "SEAM" and tool != "SEAM":
        from . import seam_ui
        seam_ui.cancel(context.scene)
    if tool != ui.tool:
        spatial_inspect.cancel_measure(context)
    previous = ui.tool
    surface_line = surface_pen_ui.current_line(context.scene) if previous == 'SURFACE_PEN' else None
    entering = tool == "PLACE" and previous != "PLACE"
    ui.tool = "SELECT" if tool == "HANDOFF" else tool
    api.set_edit_lock(context.scene, tool in {"DRAW", "EDIT", "PLACE", "SEAM", "DART", "PLEAT", "ALLOWANCE", "FASTENER", "SURFACE_PEN", pin_ui.TOOL, grain_ui.TOOL, notch_ui.TOOL, internal_ui.TOOL})
    if tool == 'FASTENER' and live_cloth.state(context.scene) == 'RUNNING':
        live_cloth.pause(context.scene)
    if tool == 'ALLOWANCE' and previous != tool:
        from . import allowance_ui
        allowance_ui.selection_changed(context,ui.active_id)
        if live_cloth.state(context.scene) == 'RUNNING':
            live_cloth.pause(context.scene)
        toggle_shelf(context,'3D',show=True)
    if tool == 'PLEAT' and live_cloth.state(context.scene) == 'RUNNING':
        live_cloth.pause(context.scene)
    if tool == "SURFACE_PEN":
        if live_cloth.state(context.scene) == 'RUNNING':
            live_cloth.pause(context.scene)
        if previous != tool:
            surface_pen_ui.action(context, 'BEGIN')
    elif ui.tool in {internal_ui.TOOL, 'SELECT', 'SELECT_PICK'} and surface_line:
        state = surface_pen_ui.draft(context)
        kind = 'POINT' if state.point else 'EDGE'
        internal_ui._select(context, api.view(context.scene), (surface_line['id'], kind, state.point or state.edge, 0.))
    if entering:
        placement_ui.enter(context)
        for area in context.screen.areas:
            if open_placement_shelf and previous != "SELECT_PICK" and area.type == "VIEW_3D" and not area.spaces.active.region_3d.lock_rotation:
                area.spaces.active.show_region_ui = True
                _shelf_categories.discard(area.as_pointer())
    _redraw(context)


def _switch_after_confirm(window, destination):
    workspace = bpy.data.workspaces.get(destination)
    if workspace is not None:
        window.workspace = workspace


def _release_otherwise_idle(window):
    from . import api, placement_ui

    scene = window.scene
    if not any(other.scene == scene and _is_workspace(other.workspace)
               for other in bpy.context.window_manager.windows):
        if scene.gpw_ui.tool == "PLACE":
            with bpy.context.temp_override(window=window):
                placement_ui.leave(bpy.context)
        elif scene.gpw_ui.tool == "SEAM":
            from . import seam_ui
            seam_ui.cancel(scene)
        scene.gpw_ui.tool = "SELECT"
        api.set_edit_lock(scene, False)


@persistent
def _reset_on_load(_filepath):
    global _recovery_session
    _recovery_session = uuid4().hex
    _pending_windows.clear()
    _returned_workspaces.clear()
    _fillet_previews.clear()
    _shelf_widths.clear()
    _shelf_sizes.clear()
    _shelf_categories.clear()
    _new_workspace_windows.clear()
    _toolbar_hover.clear()
    for scene in bpy.data.scenes:
        scene.gpw_ui.tool = "SELECT"
        for pane in (scene.gpw_ui.pane_2d, scene.gpw_ui.pane_3d):
            pane.hidden = pane.locked = pane.solo = ""


def _recovery_dir():
    return Path(bpy.utils.user_resource("CONFIG")) / "garment_pattern_workspace_r1" / "recovery"


def _project_file():
    return str(Path(bpy.data.filepath).resolve()).casefold() if bpy.data.filepath else ""


def _file_stamp():
    if not bpy.data.filepath:
        return None
    try:
        info = Path(bpy.data.filepath).stat()
    except OSError:
        return None
    return [info.st_size, info.st_mtime_ns]


def _recovery_prefix(scene):
    project = _project_file()
    identity = sha256(f"{project}\0{scene.name}".encode()).hexdigest()[:24]
    return f"named-{identity}" if project else "unnamed"


def _session_record_path(scene):
    token = sha256(scene.name.encode()).hexdigest()[:12]
    return _recovery_dir() / f"{_recovery_prefix(scene)}-{_recovery_session}-{token}.json"


def clear_session_recovery(scene):
    """Delete only a recovery written by this run, after the stroke is resolved."""
    path = _session_record_path(scene)
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        print(f"服装打板：无法清理本轮笔画恢复记录：{error}")


def _store_unfinished():
    from . import canvas, cut_ui, internal_ui, placement_ui, surface_pen_ui

    if bpy.app.background:
        return
    for scene in bpy.data.scenes:
        try:
            payload = canvas.export_draft(scene)
            kind = "outline"
            if payload is None:
                kind = "placement"
                payload = placement_ui.export_pending(scene)
            if payload is None:
                kind = "internal_line"
                payload = internal_ui.export_pending(scene)
            if payload is None:
                kind = 'cut'
                payload = cut_ui.export_pending(scene)
            if payload is None:
                from . import dart_ui
                kind = 'dart'
                payload = dart_ui.export_pending(scene)
            if payload is None:
                from . import pleat_ui
                kind = 'pleat'
                payload = pleat_ui.export_pending(scene)
            if payload is None:
                from . import allowance_ui
                kind = 'allowance'
                payload = allowance_ui.export_pending(scene)
            if payload is None:
                kind = 'surface_pen'
                payload = surface_pen_ui.export_pending(scene)
            if payload is None:
                continue
            path = _session_record_path(scene)
            document = {
                "schema": 1, "project": _project_file(), "stamp": _file_stamp(),
                "scene": scene.name, "created": datetime.now(timezone.utc).isoformat(),
                "kind": kind, "payload": payload,
            }
            encoded = json.dumps(document, allow_nan=False, ensure_ascii=False).encode("utf-8")
            if len(encoded) > _RECOVERY_LIMIT:
                raise ValueError("未提交编辑超出本地恢复容量")
            path.parent.mkdir(parents=True, exist_ok=True)
            staging = path.with_suffix(".tmp")
            staging.write_bytes(encoded)
            staging.replace(path)
        except (OSError, ValueError, TypeError) as error:
            print(f"服装打板：无法写入本地恢复记录：{error}")


@persistent
def _recover_on_exit(user_exit):
    if user_exit:
        _store_unfinished()


@persistent
def _recover_before_load(_filepath):
    _store_unfinished()


def _read_recovery(scene, path):
    project = _project_file()
    try:
        if path.stat().st_size > _RECOVERY_LIMIT:
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("schema") != 1 or record.get("project") != project:
        return None
    if record.get("stamp") != _file_stamp():
        return None
    if project and record.get("scene") != scene.name:
        return None
    if not isinstance(record.get("payload"), dict):
        return None
    try:
        datetime.fromisoformat(record["created"])
    except (KeyError, TypeError, ValueError):
        return None
    return record


def _recoveries(scene):
    paths = _recovery_dir().glob(f"{_recovery_prefix(scene)}-*.json")
    matches = [(path, _read_recovery(scene, path)) for path in paths]
    matches = [(path, record) for path, record in matches if record]
    return sorted(matches, key=lambda item: item[1].get("created", ""), reverse=True)


def _show_named_recovery(window):
    with bpy.context.temp_override(window=window):
        pending = _has_pending(bpy.context)
    if not _project_file() or pending:
        return
    options = _recoveries(window.scene)
    if not options or options[0][0].name in _offered_recoveries:
        return
    _offered_recoveries.add(options[0][0].name)
    with bpy.context.temp_override(window=window):
        bpy.ops.gpw.recover_draft("INVOKE_DEFAULT")


def _ask_window(window, intent, destination=""):
    """Run the confirmation after Blender has settled a native window change."""
    try:
        areas = [area for area in window.screen.areas if area.type == "VIEW_3D"]
        if _is_workspace(window.workspace) and areas:
            area = next((a for a in areas if a.spaces.active.region_3d.lock_rotation), areas[0])
            with bpy.context.temp_override(window=window, area=area):
                bpy.ops.gpw.resolve_draft("INVOKE_DEFAULT", intent=intent, target=destination)
    except ReferenceError:
        pass
    return None


@persistent
def _notice_native_save(_filepath):

    window = bpy.context.window
    if window is not None and _is_workspace(window.workspace) and _has_pending(bpy.context):
        # An unguarded File menu save leaves the current stroke alive in the UI.
        # Ask whether to finish and resave once Blender closes its save dialog.
        bpy.app.timers.register(lambda: _ask_window(window, "NATIVE_SAVE"), first_interval=0.15)


def _watch_workspace():
    """Give Blender's native workspace tabs a draft-resolution opportunity."""
    from . import canvas

    wm = bpy.context.window_manager
    if wm is None:
        return 0.15
    existing_windows = set()
    for window in wm.windows:
        key = window.as_pointer()
        existing_windows.add(key)
        current = window.workspace
        previous = _pending_windows.get(key)
        _pending_windows[key] = current.name
        if _is_workspace(current):
            if previous != current.name:
                if previous and not _is_workspace(bpy.data.workspaces.get(previous)):
                    _returned_workspaces[key] = previous
                for area in window.screen.areas:
                    if area.type == "VIEW_3D":
                        area.spaces.active.show_region_tool_header = False
                        area.spaces.active.show_region_header = False
                        if key in _new_workspace_windows:
                            _initialize_right_view(window, area)
                _new_workspace_windows.discard(key)
                _show_named_recovery(window)
            _adapt_shelf(window)
            continue
        if not previous:
            continue
        before = bpy.data.workspaces.get(previous)
        if not _is_workspace(before):
            continue
        canvas.clear_pen_hover(window.scene)
        with bpy.context.temp_override(window=window):
            pending = _has_pending(bpy.context)
        if not pending:
            _release_otherwise_idle(window)
            continue
        destination = current.name
        window.workspace = before
        _pending_windows[key] = before.name

        bpy.app.timers.register(lambda w=window, d=destination: _ask_window(w, "LEAVE", d),
                                first_interval=0.15)
    for key in set(_pending_windows) - existing_windows:
        del _pending_windows[key]
    return 0.15


def _adapt_shelf(window):
    from . import placement_ui
    trial = placement_ui._trials.get(window.scene.as_pointer())
    fitting_sleeve = window.scene.gpw_ui.tool == 'PLACE' and trial is not None and trial.mode == 'PICK_LIMB'
    scale = bpy.context.preferences.system.ui_scale
    for area in window.screen.areas:
        if area.type != "VIEW_3D" or area.width <= 0:
            continue
        space = area.spaces.active
        key = area.as_pointer()
        region = next((region for region in area.regions if region.type == "UI"), None)
        if region is None:
            continue
        if not space.region_3d.lock_rotation and not fitting_sleeve and window.scene.gpw_ui.tool not in {'DART', 'PLEAT','ALLOWANCE'}:
            state = _shelf_widths.get(key)
            if space.show_region_ui and region.width > 12:
                _shelf_sizes[key] = region.width
            occupied = _shelf_sizes.get(key, 350 * scale)
            available = area.width - occupied
            wide = available >= max(420 * scale, area.width / 2 + 32 * scale)
            _shelf_widths[key] = wide
            if not wide and state != wide:
                space.show_region_ui = False
            elif wide and not window.workspace.get("gpw_right_shelf_opened"):
                window.workspace["gpw_right_shelf_opened"] = True
                space.show_region_ui = True
        if space.show_region_ui and key not in _shelf_categories:
            if space.region_3d.lock_rotation:
                from . import cut_ui, internal_ui

                if cut_ui.current(window.scene) is not None or internal_ui.wants_position_shelf(window.scene):
                    continue
            _show_drafting_category(area, region, key)


def _show_drafting_category(area, region, key):
    if region.is_property_readonly("active_panel_category"):
        return
    # Blender supplies the writable category list after the first sidebar draw.
    try:
        region.active_panel_category = "服装打板"
    except TypeError:
        return
    _shelf_categories.add(key)
    area.tag_redraw()


class GPW_PaneState(bpy.types.PropertyGroup):
    hidden: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    locked: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    solo: StringProperty(options={"HIDDEN", "SKIP_SAVE"})


class GPW_UIState(bpy.types.PropertyGroup):
    active_id: StringProperty(options={"SKIP_SAVE"})
    point_id: StringProperty(options={"SKIP_SAVE"})
    edge_id: StringProperty(options={"SKIP_SAVE"})
    tool: EnumProperty(items=[
        ("SELECT", "选片／排版", ""), ("DRAW", "画轮廓", ""), ("EDIT", "修点／边", ""),
        ("PLACE", "三维摆片", ""), ("SELECT_PICK", "三维选片", ""), ("SEAM", "配缝", ""),
        ("PIN", "固定点", ""), ("GRAIN", "布纹", ""), ("NOTCH", "剪口", ""),
        ("INTERNAL_LINE", "片内线", ""), ("SURFACE_PEN", "三维画款式线", ""), ("DART", "省道", ""), ("PLEAT", "折线／褶裥", ""), ("ALLOWANCE", "缝份", ""), ("FASTENER", "开合件", ""),
    ], default="SELECT", options={"SKIP_SAVE"})
    curve_mode: EnumProperty(items=[
        ("CORNER", "角点", ""), ("PASS", "通过点", ""),
    ], default="CORNER", options={"SKIP_SAVE"})
    length_mm: FloatProperty(name="长度 (mm)", default=120, min=0.001, precision=3)
    angle_deg: FloatProperty(name="角度 (°)", default=0, precision=2)
    lock_length: BoolProperty(name="定长")
    lock_angle: BoolProperty(name="定角")
    pane_2d: PointerProperty(type=GPW_PaneState)
    pane_3d: PointerProperty(type=GPW_PaneState)
    search: StringProperty(name="搜索裁片", options={"SKIP_SAVE"})
    piece_page: IntProperty(default=0, min=0, options={"SKIP_SAVE"})
    show_pieces: BoolProperty(name="裁片", default=True, options={"SKIP_SAVE"})
    show_precision: BoolProperty(name="精确编辑", options={"SKIP_SAVE"})
    show_formula: BoolProperty(name="公式与手调", options={"SKIP_SAVE"})
    show_measure: BoolProperty(name="量测", default=True, options={"SKIP_SAVE"})
    show_tools: BoolProperty(name="画笔", default=True, options={"SKIP_SAVE"})
    stage: EnumProperty(
        name="工序阶段",
        description="按实际制版与试衣流程切换工作台功能区",
        items=(
            ("DRAFT", "制版", "二维净样轮廓、裁片清单、精确编辑与工艺工具（省道／褶裥／缝份／剪口／开合件）"),
            ("ARRANGE", "摆位", "碰撞人台设置、一键通用人体智能包裹摆位、单片槽位微调与三维手工摆片"),
            ("SEAM", "缝合", "配缝管理、缝路检查、布纹与物理面料、裁片网格及 15 mm／10 mm 保形密度切换"),
            ("TRYON", "试衣", "GPU 实时试衣拉布、固定点、高精度静立试穿与动态动作精算及结果回看"),
            ("EXPORT", "导出", "1∶1 足尺纸样 DXF 导出、试衣状态保存恢复、视口标注开关与工程管理"),
        ),
        default="DRAFT",
        options={"SKIP_SAVE"},
    )
    show_guide: BoolProperty(
        name="显示操作引导",
        description="在各工序卡片顶部显示简洁的一行功能说明与操作提示",
        default=True,
    )
    show_notch_labels: BoolProperty(
        name="常显剪口与片内线标签",
        description="关闭时仅保留简洁几何刻线与定位线，并在选中、悬停或进入对应工具时显示文字标签，避免遮挡画面",
        default=False,
    )
    point_dx: FloatProperty(name="横移 (mm)", precision=3)
    point_dy: FloatProperty(name="纵移 (mm)", precision=3)
    edge_distance: FloatProperty(name="沿边距离 (mm)", default=20, min=0.001, precision=3)
    fillet_radius: FloatProperty(name="半径 (mm)", default=20, min=0.001, precision=3)
    fillet_formula: StringProperty(name="半径公式")
    edge_sweep: FloatProperty(name="圆弧转角 (°)", default=90, min=-359, max=359, precision=2)
    formula_axis: EnumProperty(name="坐标轴", items=[("x", "X", ""), ("y", "Y", "")])
    formula: StringProperty(name="公式")
    param_name: StringProperty(name="变量名")
    param_value: FloatProperty(name="变量值 (mm)", precision=3)


class GPW_OT_open_workspace(bpy.types.Operator):
    bl_idname = "gpw.open_workspace"
    bl_label = "进入服装打板工作区"
    bl_description = "打开独立的双视图服装打板工作区"

    @classmethod
    def poll(cls, context):
        return context.window is not None and not bpy.app.background

    def execute(self, context):
        if not _is_workspace(context.workspace):
            _returned_workspaces[context.window.as_pointer()] = context.workspace.name
        existing = next((workspace for workspace in bpy.data.workspaces if _is_workspace(workspace)), None)
        if existing is not None:
            context.window.workspace = existing
            return {"FINISHED"}
        if not TEMPLATE.is_file():
            self.report({"ERROR"}, "没有找到服装打板工作区模板")
            return {"CANCELLED"}
        result = bpy.ops.workspace.append_activate(idname=TEMPLATE_NAME, filepath=str(TEMPLATE))
        if 'FINISHED' in result:
            _new_workspace_windows.add(context.window.as_pointer())
        return result


class GPW_OT_resolve_draft(bpy.types.Operator):
    bl_idname = "gpw.resolve_draft"
    bl_label = "处理未提交的编辑"
    bl_description = "完成、放弃，或返回继续编辑"

    intent: EnumProperty(items=[
        ("SELECT", "", ""), ("TOOL", "", ""), ("SAVE", "", ""),
        ("SAVE_AS", "", ""), ("LEAVE", "", ""), ("NATIVE_SAVE", "", ""), ("QUIT", "", ""),
        ("PLAY", "", ""), ("RESET_SIM", "", ""),
    ])
    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    decision: EnumProperty(name="当前编辑", items=[
        ("CONTINUE", "返回继续", ""), ("FINISH", "完成", ""), ("DISCARD", "放弃", ""),
    ], default="CONTINUE", options={"SKIP_SAVE"})

    def draw(self, context):
        from . import cut_ui, internal_ui, placement_ui, surface_pen_ui
        if self.intent == "NATIVE_SAVE":
            self.layout.label(text="已保存上次提交的版本。完成编辑后将再次保存。", icon="INFO")
        text = "摆位预览尚未提交。完成时会校验摆位。" if placement_ui.pending(context) else "完成时会先校验轮廓。"
        if internal_ui.pending(context):
            text = "片内线的更改尚未提交。可返回调整、完成或放弃这次更改。"
        if cut_ui.pending(context):
            text = '切片尚未确认。可继续处理冲突、确认切片或放弃预览。'
        if surface_pen_ui.pending(context):
            text = '布面款式线还在绘制。请选择完成、放弃或返回继续画。'
        from . import dart_ui
        if dart_ui.pending(context):
            text = '省道预览尚未提交。可继续、完成或放弃本次更改。'
        from . import pleat_ui
        if pleat_ui.pending(context):
            text = '褶裥尚未确认，可回到预览、完成或放弃。'
        from . import allowance_ui
        if allowance_ui.pending(context):
            text = '缝份尚未确认。可返回修改、确认裁线或放弃。'
        from . import fastener_ui
        if fastener_ui.pending(context):
            text = '扣列仍在预览。可返回检查落点、确认整列或放弃本次调整。'
        self.layout.label(text=text, icon="INFO")
        self.layout.prop(self, "decision", expand=True)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=330, confirm_text="确认")

    def execute(self, context):
        from . import canvas, cut_ui, internal_ui, placement_ui, surface_pen_ui

        if self.decision == "CONTINUE":
            return {"CANCELLED"}
        from . import dart_ui
        from . import pleat_ui
        from . import allowance_ui, fastener_ui
        if fastener_ui.pending(context):
            operation = 'CONFIRM_ROW' if self.decision == 'FINISH' else 'CANCEL'
            if 'FINISHED' not in bpy.ops.gpw.fastener_action(action=operation):
                return {'CANCELLED'}
        elif allowance_ui.pending(context):
            if not allowance_ui.resolve(context,self.decision=='FINISH'):
                return {'CANCELLED'}
        elif pleat_ui.pending(context):
            if not pleat_ui.resolve(context, self.decision == 'FINISH'):
                return {'CANCELLED'}
        elif dart_ui.pending(context):
            if not dart_ui.resolve(context, self.decision == 'FINISH'):
                return {'CANCELLED'}
        elif surface_pen_ui.pending(context):
            choice = 'FINISH' if self.decision == 'FINISH' else 'CANCEL'
            if 'FINISHED' not in surface_pen_ui.action(context, choice):
                return {'CANCELLED'}
        elif placement_ui.pending(context):
            if not placement_ui.resolve(context, self.decision == "FINISH"):
                return {"CANCELLED"}
        elif cut_ui.pending(context):
            if self.decision == 'FINISH':
                if not cut_ui.finish(context):
                    return {'CANCELLED'}
            else:
                cut_ui.cancel(context)
        elif internal_ui.pending(context):
            if self.decision == "FINISH":
                if not internal_ui.finish(context):
                    return {"CANCELLED"}
            else:
                internal_ui.cancel(context)
        elif self.decision == "FINISH":
            if not canvas.finish_draft(context):
                return {"CANCELLED"}
        else:
            canvas.cancel_draft(context)
        if self.intent == "SELECT":
            _select(context, self.target)
        elif self.intent == "TOOL":
            set_tool(context, self.target)
        elif self.intent == "LEAVE":
            _switch_after_confirm(context.window, self.target)
        elif self.intent == "QUIT":
            bpy.ops.wm.quit_blender("INVOKE_DEFAULT")
        elif self.intent in {"PLAY", "RESET_SIM"}:
            operator = bpy.ops.gpw.sim_toggle if self.intent == "PLAY" else bpy.ops.gpw.sim_reset
            return operator()
        elif self.intent != "NATIVE_SAVE" or self.decision == "FINISH":
            _save(self.intent == "SAVE_AS")
        return {"FINISHED"}


def _save(save_as):
    from . import fitting_save_ui
    if not fitting_save_ui.can_save_from_workspace(bpy.context.scene):
        return {'CANCELLED'}
    if save_as or not bpy.data.filepath:
        return bpy.ops.wm.save_as_mainfile("INVOKE_DEFAULT")
    return bpy.ops.wm.save_mainfile("INVOKE_DEFAULT")


class GPW_OT_guard_save(bpy.types.Operator):
    bl_idname = "gpw.guard_save"
    bl_label = "保存服装打板工程"
    bl_description = "先检查未提交的笔画或摆位预览，再安全保存当前 Blender 工程文件（Ctrl+S）"

    save_as: BoolProperty(options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return _is_workspace(context.workspace)

    def invoke(self, context, event):
        if _has_pending(context):
            return bpy.ops.gpw.resolve_draft("INVOKE_DEFAULT", intent="SAVE_AS" if self.save_as else "SAVE")
        from . import fitting_save_ui
        reason = fitting_save_ui.busy_reason(context.scene)
        if reason:
            self.report({'WARNING'}, reason)
            return {'CANCELLED'}
        return _save(self.save_as)


class GPW_OT_guard_quit(bpy.types.Operator):
    bl_idname = "gpw.guard_quit"
    bl_label = "退出 Blender（服装打板）"
    bl_description = "退出前检查未提交的纸样或摆位编辑，防止意外丢失改动"

    @classmethod
    def poll(cls, context):
        return _is_workspace(context.workspace)

    def invoke(self, context, event):
        if _has_pending(context):
            return bpy.ops.gpw.resolve_draft("INVOKE_DEFAULT", intent="QUIT")
        return bpy.ops.wm.quit_blender("INVOKE_DEFAULT")


class GPW_OT_leave_workspace(bpy.types.Operator):
    bl_idname = "gpw.leave_workspace"
    bl_label = "离开服装打板"
    bl_description = "切回进入服装打板前的上一个工作区，若有未提交编辑会先提示处理"

    @classmethod
    def poll(cls, context):
        return _is_workspace(context.workspace)

    def invoke(self, context, event):
        preferred = bpy.data.workspaces.get(_returned_workspaces.get(context.window.as_pointer(), ""))
        destination = preferred or next((w for w in bpy.data.workspaces if not _is_workspace(w)), None)
        if destination is None:
            self.report({"WARNING"}, "工程没有其他工作区。")
            return {"CANCELLED"}
        if _has_pending(context):
            return bpy.ops.gpw.resolve_draft("INVOKE_DEFAULT", intent="LEAVE", target=destination.name)
        context.window.workspace = destination
        return {"FINISHED"}


class GPW_OT_recover_draft(bpy.types.Operator):
    bl_idname = "gpw.recover_draft"
    bl_label = "恢复未提交的编辑"
    bl_description = "从本地自动恢复记录中找回上次意外退出前未提交的纸样轮廓或摆位草稿"

    index: IntProperty(name="记录序号", default=1, min=1, options={"SKIP_SAVE"})
    decision: EnumProperty(name="处理方式", items=[
        ("LATER", "稍后", ""), ("RESTORE", "恢复", ""), ("DISCARD", "放弃", ""),
    ], default="LATER", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return _is_workspace(context.workspace)

    def invoke(self, context, event):
        if _has_pending(context):
            self.report({"WARNING"}, "请先完成或放弃当前编辑。")
            return {"CANCELLED"}
        self.records = _recoveries(context.scene)
        self.index = 1
        self.decision = "LATER"
        if not self.records:
            self.report({"INFO"}, "没有与当前工程匹配的恢复记录。")
            return {"CANCELLED"}
        return context.window_manager.invoke_props_dialog(self, width=400, confirm_text="确认")

    def draw(self, context):
        layout = self.layout
        records = self.records
        if len(records) > 1:
            layout.prop(self, "index")
        _, record = records[min(self.index, len(records)) - 1]
        created = datetime.fromisoformat(record["created"]).astimezone()
        title = {"placement": "整片摆位预览", "internal_line": "未完成的片内线", 'cut': '未确认的切片预览',
                 'surface_pen': '未完成的布面款式线'}.get(record.get("kind"), "未完成的净样轮廓")
        layout.label(text=title)
        layout.label(text=f"场景 {record['scene']}  ·  {created:%Y-%m-%d %H:%M:%S}")
        if not record["project"]:
            layout.label(text="来自一个未命名会话。恢复到当前场景需要确认。", icon="INFO")
        layout.prop(self, "decision", expand=True)

    def execute(self, context):
        from . import api, canvas, cut_ui, internal_ui, placement_ui

        if self.decision == "LATER" or not getattr(self, "records", None):
            return {"CANCELLED"}
        path, _ = self.records[min(self.index, len(self.records)) - 1]
        record = _read_recovery(context.scene, path)
        if record is None:
            self.report({"WARNING"}, "恢复记录已变更，请重新选择。")
            return {"CANCELLED"}
        if self.decision == "RESTORE":
            if _has_pending(context):
                return {"CANCELLED"}
            if record.get("kind") == "placement":
                restored = placement_ui.restore_pending(context, record["payload"])
            elif record.get("kind") == "internal_line":
                restored = internal_ui.restore_pending(context.scene, record["payload"])
            elif record.get('kind') == 'cut':
                restored = cut_ui.restore_pending(context, record['payload'])
            elif record.get('kind') == 'allowance':
                from . import allowance_ui
                restored = allowance_ui.restore_pending(context, record['payload'])
            elif record.get('kind') == 'pleat':
                from . import pleat_ui
                restored = pleat_ui.restore_pending(context, record['payload'])
            elif record.get('kind') == 'dart':
                from . import dart_ui
                restored = dart_ui.restore_pending(context, record['payload'])
            elif record.get('kind') == 'surface_pen':
                from . import surface_pen_ui
                restored = surface_pen_ui.restore_pending(context.scene, record['payload'])
                if restored:
                    context.scene.gpw_ui.tool = 'SURFACE_PEN'
            else:
                restored = canvas.restore_draft(context.scene, record["payload"])
            if not restored:
                self.report({"ERROR"}, "无法恢复这项编辑，已保留恢复记录。")
                return {"CANCELLED"}
            api.set_edit_lock(context.scene, True)
            _redraw(context)
        try:
            path.unlink()
        except OSError as error:
            self.report({"WARNING"}, f"无法清理已处理的恢复记录：{error}")
        return {"FINISHED"}


class GPW_OT_block_native_edit(bpy.types.Operator):
    bl_idname = "gpw.block_native_edit"
    bl_label = "服装打板视口"
    bl_description = "服装打板双视图专用右键菜单与快捷键调度"

    @classmethod
    def poll(cls, context):
        return role(context) is not None and context.region is not None and context.region.type == "WINDOW"

    def execute(self, context):
        return {"FINISHED"}

    def invoke(self, context, event):
        if event.type == "RIGHTMOUSE":
            from . import canvas, mirror_ui
            if not canvas._inside_canvas(event, context.area, context.region):
                return {"PASS_THROUGH"}
            if mirror_ui.current(context):
                if mirror_ui.observe(context, event, canvas._mouse(event, context.region)):
                    return {"FINISHED"}
            if context.scene.gpw_ui.tool in {'DART', 'SELECT', 'SELECT_PICK'}:
                from . import dart_ui
                if dart_ui.context_menu(context, event):
                    return {'FINISHED'}
            if role(context) == "2D" and context.scene.gpw_ui.tool in {"SELECT", "SELECT_PICK"}:
                if event.shift or event.ctrl or event.alt or event.oskey or _has_pending(context):
                    return {"PASS_THROUGH"}
                pid = canvas.context_piece(context, event)
                if pid is None:
                    return {"PASS_THROUGH"}
                if request_selection(context, pid):
                    bpy.ops.wm.call_menu(name=GPW_MT_pattern_context.bl_idname)
                return {"FINISHED"}
        if event.type == "DEL" and role(context) == "3D":
            from . import canvas, pin_ui, spatial_inspect
            if not canvas._inside_canvas(event, context.area, context.region):
                return {"PASS_THROUGH"}
            if pin_ui.active(context):
                bpy.ops.gpw.pin_action(action="REMOVE_SELECTED")
                return {"FINISHED"}
            spatial_inspect.clear_measure_key(context)
            return {"FINISHED"}
        if event.type == "RIGHTMOUSE" and role(context) == "3D":
            from . import canvas, placement_ui, spatial_inspect, spatial_surface, spatial_toolbar
            if not canvas._inside_canvas(event, context.area, context.region):
                return {"PASS_THROUGH"}
            if spatial_inspect.cancel_measure(context) or spatial_surface.cancel(context):
                return {"FINISHED"}
            if placement_ui.pending(context):
                placement_ui.resolve(context, False)
            elif context.scene.gpw_ui.tool in {"PLACE", "SELECT_PICK", "PIN"}:
                bpy.ops.wm.call_menu(name=spatial_toolbar.MENU)
        return {"FINISHED"}


class GPW_OT_mirror_copy(bpy.types.Operator):
    bl_idname = "gpw.mirror_copy"
    bl_label = "对称复制"
    bl_description = "复制一张左右对称的联动裁片，移动鼠标后单击放下"
    bl_options = {"INTERNAL"}

    plain: BoolProperty(default=False, options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return (role(context) == "2D" and context.region is not None and context.region.type == "WINDOW"
                and context.scene.gpw_ui.tool in {"SELECT", "SELECT_PICK"})

    def invoke(self, context, event):
        from . import canvas
        if not canvas._inside_canvas(event, context.area, context.region):
            return {"PASS_THROUGH"}
        return self.execute(context)

    def execute(self, context):
        from . import api, mirror_ui, spatial_select

        pid = context.scene.gpw_ui.active_id
        document = api.view(context.scene)
        if (mirror_ui.current(context) or _has_pending(context) or len(spatial_select.ids(context)) > 1
                or pid not in document["pieces"] or is_locked(context, pid, "2D")
                or not is_visible(context, pid, "2D") or mirror_ui.pair_for(document, pid)):
            return {"PASS_THROUGH"}
        sew = not self.plain and mirror_ui.can_copy_seams(context, pid)
        return mirror_ui.dispatch(context, mirror_ui.CREATE_SEWN if sew else mirror_ui.CREATE)


class GPW_MT_pattern_context(bpy.types.Menu):
    bl_idname = "GPW_MT_pattern_context"
    bl_label = "裁片操作"

    def draw(self, context):
        from . import api, mirror_ui

        document = api.view(context.scene)
        uid = context.scene.gpw_ui.active_id
        piece = document["pieces"].get(uid)
        if piece is None:
            return
        layout = self.layout
        layout.label(text=piece["name"])
        layout.separator()
        pair = mirror_ui.pair_for(document, uid)
        if pair:
            peer_name = document["pieces"][pair[1]]["name"]
            layout.operator("gpw.mirror_action", text=f"对称片 · {peer_name}", icon="LINKED").action = "MIRROR_PAIR"
            layout.operator("gpw.mirror_action", text="解除联动", icon="UNLINKED").action = "MIRROR_UNLINK"
        else:
            sewn = mirror_ui.can_copy_seams(context, uid)
            normal = layout.operator("gpw.mirror_copy", icon="MOD_MIRROR")
            if sewn:
                normal.plain = True
                layout.operator("gpw.mirror_copy", text="对称复制（含配缝）", icon="LINKED")


def _menu(self, context):
    self.layout.separator()
    if _is_workspace(context.workspace):
        row = self.layout.row(align=True)
        row.operator("gpw.leave_workspace", text="服装打板中 · 返回", icon="MOD_CLOTH", depress=True)
    else:
        self.layout.operator("gpw.open_workspace", text="进入服装打板工作区", icon="MOD_CLOTH")


def _file_menu(self, context):
    if _is_workspace(context.workspace):
        self.layout.separator()
        self.layout.operator_context = "INVOKE_DEFAULT"
        self.layout.operator("gpw.guard_save")
        self.layout.operator("gpw.guard_quit")
        self.layout.operator("gpw.recover_draft")


def _file_menu_warn(self, context):

    if not _is_workspace(context.workspace) or not _has_pending(context):
        return
    self.layout.label(text="有未提交的编辑", icon="INFO")
    self.layout.operator_context = "INVOKE_DEFAULT"
    self.layout.operator("gpw.guard_save", text="处理当前编辑并保存", icon="FILE_TICK")
    self.layout.label(text="下方原生保存先写入已提交的裁片。")
    self.layout.separator()


_classes = [GPW_PaneState, GPW_UIState, GPW_OT_open_workspace, GPW_OT_resolve_draft,
            GPW_OT_guard_save, GPW_OT_guard_quit, GPW_OT_leave_workspace,
            GPW_OT_recover_draft, GPW_OT_block_native_edit, GPW_OT_mirror_copy, GPW_MT_pattern_context]


def register():
    from . import panels, placement_ui, spatial_actions, spatial_inspect, spatial_select, spatial_surface, spatial_toolbar
    global _shelf_draw

    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.gpw_ui = PointerProperty(type=GPW_UIState)
    bpy.types.TOPBAR_MT_editor_menus.append(_menu)
    bpy.types.TOPBAR_MT_file.prepend(_file_menu_warn)
    bpy.types.TOPBAR_MT_file.append(_file_menu)
    placement_ui.register()
    spatial_select.register()
    spatial_inspect.register()
    spatial_surface.register()
    bpy.utils.register_class(spatial_actions.GPW_OT_spatial_action)
    spatial_toolbar.register()
    panels.register()
    _shelf_draw = bpy.types.SpaceView3D.draw_handler_add(_draw_tools, (), "WINDOW", "POST_PIXEL")
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc is not None:
        view = kc.keymaps.new(name="3D View", space_type="VIEW_3D")
        screen = kc.keymaps.new(name="Window", space_type="EMPTY")
        _keymaps.append((view, view.keymap_items.new("gpw.interact", "LEFTMOUSE", "PRESS", any=True, head=True)))
        _keymaps.append((view, view.keymap_items.new("gpw.exit_edit", "ESC", "PRESS", head=True)))
        _keymaps.append((view, view.keymap_items.new("gpw.placement_cancel", "ESC", "PRESS", head=True)))
        _keymaps.append((view, view.keymap_items.new("gpw.mirror_copy", "D", "PRESS", ctrl=True, head=True)))
        _keymaps.append((view,view.keymap_items.new("gpw.pending_history","Z","PRESS",ctrl=True,head=True)))
        for key,shift in (("Y",False),("Z",True)):
            _keymaps.append((view,view.keymap_items.new("gpw.redo_shortcut",key,"PRESS",ctrl=True,shift=shift,head=True)))
        # Draw tools own canvas clicks. Keep native camera navigation.
        for key in ("RIGHTMOUSE", "S", "X", "DEL"):
            _keymaps.append((view, view.keymap_items.new(
                "gpw.block_native_edit", key, "PRESS", any=key == "RIGHTMOUSE", head=True)))
        # Object keymaps can receive right-click and Delete before the View3D map.
        for name in ("Object Mode", "Object Non-modal"):
            objects = kc.keymaps.new(name=name, space_type="EMPTY")
            for key,shift in (("Y",False),("Z",True)):
                _keymaps.append((objects,objects.keymap_items.new("gpw.redo_shortcut",key,"PRESS",ctrl=True,shift=shift,head=True)))
            for key in ("RIGHTMOUSE", "DEL"):
                _keymaps.append((objects, objects.keymap_items.new(
                    "gpw.block_native_edit", key, "PRESS", head=True)))
        for shift in (False, True):
            item = screen.keymap_items.new("gpw.guard_save", "S", "PRESS", ctrl=True, shift=shift, head=True)
            item.properties.save_as = shift
            _keymaps.append((screen, item))
        _keymaps.append((screen, screen.keymap_items.new("gpw.guard_quit", "Q", "PRESS", ctrl=True, head=True)))
    bpy.app.timers.register(_watch_workspace, first_interval=0.15, persistent=True)
    bpy.app.handlers.load_post.append(_reset_on_load)
    bpy.app.handlers.save_post.append(_notice_native_save)
    bpy.app.handlers.load_pre.insert(0, _recover_before_load)
    bpy.app.handlers.exit_pre.append(_recover_on_exit)


def unregister():
    from . import panels, placement_ui, spatial_actions, spatial_inspect, spatial_select, spatial_surface, spatial_toolbar
    global _shelf_draw, _shelf_shader

    if bpy.app.timers.is_registered(_watch_workspace):
        bpy.app.timers.unregister(_watch_workspace)
    bpy.app.handlers.load_post.remove(_reset_on_load)
    bpy.app.handlers.save_post.remove(_notice_native_save)
    bpy.app.handlers.load_pre.remove(_recover_before_load)
    bpy.app.handlers.exit_pre.remove(_recover_on_exit)
    _pending_windows.clear()
    _fillet_previews.clear()
    _returned_workspaces.clear()
    _offered_recoveries.clear()
    _shelf_widths.clear()
    _shelf_sizes.clear()
    _shelf_categories.clear()
    _new_workspace_windows.clear()
    _toolbar_hover.clear()
    from . import ui_chrome
    ui_chrome.reset_gpu()
    if _shelf_draw is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_shelf_draw, "WINDOW")
        _shelf_draw = _shelf_shader = None
    for keymap, item in _keymaps:
        keymap.keymap_items.remove(item)
    _keymaps.clear()
    panels.unregister()
    spatial_toolbar.unregister()
    bpy.utils.unregister_class(spatial_actions.GPW_OT_spatial_action)
    spatial_surface.unregister()
    spatial_inspect.unregister()
    spatial_select.unregister()
    placement_ui.unregister()
    bpy.types.TOPBAR_MT_editor_menus.remove(_menu)
    bpy.types.TOPBAR_MT_file.remove(_file_menu_warn)
    bpy.types.TOPBAR_MT_file.remove(_file_menu)
    del bpy.types.Scene.gpw_ui
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
