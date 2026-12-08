"""Discoverable tools for the right paper viewport, without a hover-expanded overlay."""

import bpy
from bpy.app.handlers import persistent


MENU = "GPW_MT_spatial_tools"
_MORE = "SPATIAL_MENU"
_SIM_TOGGLE = "SIM_TOGGLE"
_SIM_RESET = "SIM_RESET"
_SIM_LIFT = "SIM_LIFT"
_SIM_WIRE = "SIM_WIRE"
_PIN_TOOL = "PIN"
_PIN_LIST = "PIN_LIST"
_PIN_RELEASE_ALL = "PIN_RELEASE_ALL"
_BUTTON_WIDTH = 109
_BUTTON_HEIGHT = 26
_BUTTON_STEP = 30
_BUTTON_X = 9
_MIN_WIDTH = 190
_MIN_HEIGHT = 125
_EXPANDED_MIN_HEIGHT = 300
_explicit = {}
_registered = []

_QUICK = (
    ("SELECT_MOVE", "移动   G"),
    ("SELECT_ROTATE", "旋转   R"),
    ("SELECT_BEND", "预弯半径   B"),
    ("FLAT", "暂看平片   F"),
    ("DETAILS", "摆位参数"),
)

_SECTIONS = {
    "selection": (
        (("SELECT_PICK", "选择裁片  Q", "RESTRICT_SELECT_OFF"),
         ("BOX", "框选裁片  Shift 拖框", "SELECT_SET"),
         ("ALL", "全选可选裁片", "CHECKBOX_HLT"),
         ("CLEAR", "清空选择", "CHECKBOX_DEHLT")),
    ),
    "view": (
        (("FIT_SELECTED", "框显所选", "ZOOM_SELECTED"),
         ("FIT_ALL", "框显全部", "VIEWZOOM")),
        (("FRONT", "正视", "NONE"), ("BACK", "后视", "NONE"),
         ("LEFT", "左视", "NONE"), ("RIGHT", "右视", "NONE"),
         ("TOP", "顶视", "NONE"), ("BOTTOM", "底视", "NONE"),
         ("ISO", "初始斜视", "NONE")),
        (("TOGGLE_PROJECTION", "正交／透视", "CAMERA_DATA"),),
    ),
    "visibility": (
        (("HIDE", "隐藏所选", "HIDE_ON"),
         ("SOLO", "独显所选", "SOLO_ON"),
         ("RESTORE_VISIBLE", "恢复显示", "HIDE_OFF")),
        (("LOCK", "锁定所选", "LOCKED"),
         ("UNLOCK", "解除本窗锁定", "UNLOCKED"),
         ("TOGGLE_REFERENCE", "显示／隐藏参考物", "OUTLINER_OB_MESH")),
    ),
    "placement": (
        (("SELECT_MOVE", "移动  G", "NONE"),
         ("SELECT_ROTATE", "旋转  R", "DRIVER_ROTATIONAL_DIFFERENCE"),
         ("FLIP", "裁片翻面 180°", "ARROW_LEFTRIGHT"),
         ("PICK_BASE", "从裁片取基点", "EYEDROPPER"),
         ("PLACE_ON_REFERENCE", "放到参考表面", "SNAP_FACE")),
        (("SELECT_BEND", "预弯半径  B", "MOD_SIMPLEDEFORM"),
         ("PICK_PIECE_AXIS", "从片上两点取轴", "EMPTY_AXIS"),
         ("PICK_REFERENCE_AXIS", "从参考面两点取轴", "EYEDROPPER"),
         ("FLAT", "暂看平片  F", "MOD_SOLIDIFY")),
        (("DETAILS", "摆位参数", "PREFERENCES"),
         ("APPLY", "确认试摆", "CHECKMARK"),
         ("CANCEL", "取消试摆", "X")),
    ),
    "restore": (
        (("CLEAR_BEND", "清除预弯", "MOD_SIMPLEDEFORM"),
         ("RESTORE", "恢复本轮起点", "LOOP_BACK"),
         ("SPREAD", "按二维位置摊回", "FILE_REFRESH")),
    ),
    "measure": (
        (("MEASURE", "两点测直距  M", "DRIVER_DISTANCE"),
         ("CLEAR_MEASURE", "清除测量  Delete", "X")),
    ),
}
_ACTIONS = {action for groups in _SECTIONS.values() for group in groups for action, _, _ in group}


def _right_area(area, region):
    return (area is not None and area.type == "VIEW_3D" and region is not None and region.type == "WINDOW"
            and not area.spaces.active.region_3d.lock_rotation)


def _can_show(context):
    from . import workspace

    return (context.scene is not None and _right_area(context.area, context.region)
            and workspace.role(context) == "3D")


def _width(region, area):
    for part in area.regions:
        if part.type == "UI" and area.spaces.active.show_region_ui and part.width > 1:
            offset = part.x - region.x
            if offset > 0:
                return min(region.width, offset)
    return region.width


def _expanded(region, area):
    usable_width = _width(region, area)
    if usable_width < _MIN_WIDTH or region.height < _EXPANDED_MIN_HEIGHT:
        return False
    return _explicit.get(area.as_pointer(), usable_width >= 455 and region.height >= 360)


def _review_rows(scene):
    from . import precise_tryon

    source = scene.get(precise_tryon.SOURCE)
    result = scene.get(precise_tryon.RESULT)
    if isinstance(source, bpy.types.Scene):
        rows = (("PRECISE_RETURN", "返回制版"),)
        # A standing snapshot receives its own result only when its job finishes.
        if (precise_tryon.STANDING in scene and isinstance(result, bpy.types.Scene)
                and result.get(precise_tryon.SOURCE) == source):
            rows += (("PRECISE_FULL", "完整动作"),)
        return rows
    rows = ()
    static_result = scene.get(precise_tryon.STATIC_RESULT)
    if isinstance(static_result, bpy.types.Scene) and static_result.get(precise_tryon.SOURCE) == scene:
        rows += (("PRECISE_STATIC", "回看静立"),)
    if isinstance(result, bpy.types.Scene) and result.get(precise_tryon.SOURCE) == scene:
        rows += (("PRECISE_REVIEW", "回看精算"),)
    return rows


def _grouped_layout(region, area, scene):
    from . import api, automatic_fit, avatar_ui, body_section_ui, cloth_grab_ui, cut_ui, design_reference_ui
    from . import fastener_ui, fitting_save_ui, grain_ui, live_cloth, notch_ui, panel_layers_ui
    from . import precise_tryon, simulation_controls, simulation_view, workspace, worn_grab

    usable_width = _width(region, area)
    if usable_width < 75 or region.height < _MIN_HEIGHT:
        return ()

    # Dedicated clean Review-Mode dock when viewing a static/motion fitting result scene
    if isinstance(scene.get(precise_tryon.SOURCE), bpy.types.Scene):
        rev_items = list(_review_rows(scene))
        return workspace._pack_groups(region.height, (("审看模式", rev_items),), default_width=118)

    width = min(114, max(86, usable_width - 24))
    more = (_MORE, "更多工具  ▾" if width >= 100 else "工具  ▾")

    # Specialized modal/sub-mode toolbars take full focus cleanly
    if body_section_ui.active(bpy.context):
        return workspace._pack_groups(region.height, (("围度／包覆", body_section_ui.toolbar_rows(bpy.context)),), default_width=width)
    if design_reference_ui.active(bpy.context):
        return workspace._pack_groups(region.height, (("设计图对照", design_reference_ui.rows(bpy.context)),), default_width=width)
    if scene.gpw_ui.tool == fastener_ui.TOOL:
        return workspace._pack_groups(region.height, (("开合件", fastener_ui.rows(scene)),), default_width=122)

    state = simulation_view.state(scene)
    if worn_grab.active(scene):
        grab = cloth_grab_ui.state(scene)
        if not worn_grab.ready(scene) or grab.release_pending:
            items = (("CLOTH_GRAB_EXIT", "取消拉布"),)
        elif grab.holding:
            items = (("CLOTH_GRAB_RELEASE", "松手"), ("CLOTH_GRAB_CANCEL", "取消抓取"),
                     ("CLOTH_GRAB_SETTINGS", "精确位移 mm"), ("CLOTH_GRAB_EXIT", "退出拉布"))
        else:
            items = (("CLOTH_GRAB_SETTINGS", "范围／位移 mm"), ("CLOTH_GRAB_EXIT", "退出拉布"))
        return workspace._pack_groups(region.height, (("已穿拉布", items), ("工具", (more,))), default_width=120)

    if state == "IDLE":
        from . import placement_ui
        trial = placement_ui._trials.get(scene.as_pointer()) if scene.gpw_ui.tool == "PLACE" else None
        if trial and trial.mode == "PICK_LIMB":
            from . import limb_ui
            items = (
                ("LIMB_OPTIONS", "人台／摆袖参数"),
                ("LIMB_APPLY", limb_ui.confirm_label(trial)),
                ("LIMB_CANCEL", "取消试摆"),
                ("LIMB_BACK", "退一点"),
                ("LIMB_SITE0", "重取 1 腕"),
                ("LIMB_SITE1", "重取 2 肘"),
                ("LIMB_SITE2", "重取 3 上臂"),
                ("LIMB_PREVIEW", "更新试摆"),
            )
            return workspace._pack_groups(region.height, (("沿手臂摆袖", items), ("工具", (more,))), default_width=120)

    issue = live_cloth.avatar_issue(scene)
    material_changed = grain_ui.restart_required(scene)
    waiting = avatar_ui.needs_restart(issue) or material_changed
    sim_toggle = (_SIM_TOGGLE, "等待重算" if waiting else simulation_controls.playback_label(scene, shortcut=True))
    sim_reset = (_SIM_RESET, "还原摆位")

    # Cloth-grab focused dock during active live simulation
    if cloth_grab_ui.enabled(scene) and state != 'IDLE' and cloth_grab_ui.available(bpy.context):
        grab = cloth_grab_ui.state(scene)
        if grab.release_pending:
            grab_items = [("CLOTH_GRAB_CANCEL", "取消这次拉布")]
        elif grab.holding:
            grab_items = [
                ("CLOTH_GRAB_RELEASE", "松手"),
                ("CLOTH_GRAB_CANCEL", "取消抓取"),
                ("CLOTH_GRAB_SETTINGS", "精确位移 mm"),
                ("CLOTH_GRAB_MENU", "拉布操作  ▾"),
            ]
        else:
            grab_items = [
                ("CLOTH_GRAB_SETTINGS", "范围／位移 mm"),
                ("CLOTH_GRAB_MENU", "拉布操作  ▾"),
            ]
        frozen = scene.gpw_ui.active_id in live_cloth.frozen_pieces(scene)
        grab_items.extend([
            ("CLOTH_GRAB_FREEZE", "解冻所选片" if frozen else "冻结所选片"),
            ("CLOTH_GRAB_EXIT", "退出拉布"),
        ])
        return workspace._pack_groups(
            region.height,
            (("实时试衣", (sim_toggle, sim_reset)), ("拉布交互", grab_items), ("更多", (more,))),
            default_width=120,
        )

    # Surface Pen focused dock
    if scene.gpw_ui.tool == 'SURFACE_PEN':
        from . import mirror_ui, surface_pen_controls as controls
        ctx = bpy.context
        pen_rows = tuple((controls.PREFIX + action, controls.TITLES[action]) for action in controls.actions(ctx))
        scope = mirror_ui.line_scope_row(ctx)
        pen_group = [('SURFACE_PEN', '布面画线 · 当前'), *cut_ui.right_rows(ctx), *pen_rows]
        if scope:
            pen_group.append(scope)
        return workspace._pack_groups(
            region.height,
            (("布面款式线", pen_group), ("试衣", (sim_toggle, sim_reset)), ("更多", (more,))),
            default_width=120,
        )

    # Standard streamlined commercial 3D dock (4 clean sections instead of 21 cluttered flat boxes!)
    sim_group = [sim_toggle]
    if state != 'IDLE':
        if not cut_ui.pending(bpy.context):
            sim_group.append(('CLOTH_GRAB_ENTER', '拉布理顺'))
        sim_group.append(('STRAIN_VIEW', '伸长图'))
        sim_group.append(sim_reset)
        fitting = fitting_save_ui.action(scene)
        if fitting:
            sim_group.append(fitting)
    else:
        if simulation_controls.ground_lift_mm(scene) > 0.:
            sim_group.append((_SIM_LIFT, '抬高并模拟'))
        has_pieces = bool(api.view(scene).get("pieces"))
        if has_pieces and scene.gpw_place.reference is not None:
            sim_group.append(('UNIVERSAL_ARRANGE', '智能包裹摆位'))
        sim_group.extend(automatic_fit.toolbar_rows(scene))
        sim_group.extend(_review_rows(scene))
        fitting = fitting_save_ui.action(scene)
        if fitting:
            sim_group.append(fitting)
        sim_group.append(sim_reset)

    if issue is not None:
        sim_group.append((avatar_ui.RESTART, "从原摆位重算"))
        if issue.get('world') is not None:
            sim_group.append((avatar_ui.FOCUS, "查看问题点"))
    if material_changed:
        sim_group.append((grain_ui.RESTART, "按面料重算"))

    # Group 2: 3D Placement & Direct Authoring
    place_group = []
    if state == "IDLE":
        if scene.gpw_ui.tool == "PLACE":
            place_group.extend(_QUICK)
        else:
            place_group.extend((("SELECT_MOVE", "三维摆片"), ("SELECT_PICK", "选择裁片  Q")))
        place_group.extend(((_PIN_TOOL, "固定点"), ('SURFACE_PEN', '三维画款式线')))
        if scene.gpw_ui.tool in {'SELECT', 'SELECT_PICK', 'INTERNAL_LINE'}:
            place_group = [*cut_ui.right_rows(bpy.context), *place_group]
    else:
        place_group.append((_PIN_TOOL, "固定点"))
        if scene.gpw_ui.tool == _PIN_TOOL:
            if state == "PAUSED":
                place_group.append((_PIN_RELEASE_ALL, "释放全部"))
            place_group.append((_PIN_LIST, "固定点清单"))
        place_group.append((_SIM_WIRE, "三维三角线"))

    # Group 3: Avatar, Layering, Craft States & Mesh
    setup_group = [(avatar_ui.SETTINGS, "人台与精算")]
    if (scene.gpw_ui.tool in {'SELECT', 'SELECT_PICK', 'PLACE'} or cloth_grab_ui.enabled(scene)) and not cut_ui.pending(bpy.context):
        from . import craft_state
        active_pid = scene.gpw_ui.active_id
        doc_cur = api.view(scene)
        if active_pid and active_pid in doc_cur.get('pieces', {}):
            st = craft_state.piece_state(doc_cur, active_pid)
            setup_group.append(('CRAFT_FREEZE', '解冻所选' if st['frozen'] else '冻结所选'))
            setup_group.append(('CRAFT_STRENGTHEN', '取消硬化' if st['strengthened'] else '硬化所选'))
        setup_group.extend(panel_layers_ui.toolbar_rows(scene))
    setup_group.append(("MESH_TOOLS", "裁片网格"))

    groups = [("试衣", sim_group), ("摆片", place_group), ("配置", setup_group), ("工具", (more,))]
    return workspace._pack_groups(region.height, groups, default_width=width)


def _layout(region, area, scene):
    return tuple(row for _, group_rows in _grouped_layout(region, area, scene) for row in group_rows)


def grouped_rows(context):
    """Return grouped visible button actions, labels and region-pixel rectangles."""
    return _grouped_layout(context.region, context.area, context.scene) if _can_show(context) else ()


def rows(context):
    """Return visible button actions, labels and region-pixel rectangles."""
    return _layout(context.region, context.area, context.scene) if _can_show(context) else ()


def blocked_rectangles(region, area):
    """Return actual button rectangles once per overlay or pointer layout."""
    from . import workspace

    context = bpy.context
    if not (_right_area(area, region) and context.scene is not None
            and workspace._is_workspace(context.workspace)):
        return ()
    return tuple(rect for _, _, rect in _layout(region, area, context.scene))


def in_rectangles(pixel, rectangles, margin=0):
    x, y = pixel
    return any(left - margin <= x < left + width + margin and bottom - margin <= y < bottom + height + margin
               for left, bottom, width, height in rectangles)


def blocks(region, area, pixel, margin=0):
    """Share only actual button rectangles, excluding the transparent gaps."""
    return in_rectangles(pixel, blocked_rectangles(region, area), margin)


def selected(context, mode):
    if not _can_show(context):
        return False
    ui = context.scene.gpw_ui
    if mode.startswith("LIMB_"):
        from . import placement_ui
        trial = placement_ui._trial(context)
        if trial and trial.mode == "PICK_LIMB":
            target = trial.limb["target"]
            return mode == (f"LIMB_SITE{target}" if target is not None else "LIMB_APPLY") and (
                target is not None or trial.valid)
        return False
    if mode == 'LAYER_TOGGLE':
        return context.scene.gpw_layers_expanded
    if mode.startswith('DESIGN_REF'):
        from . import design_reference_ui
        return design_reference_ui.selected(context, mode)
    if mode == 'BODY_SECTION':
        from . import body_section_ui
        return body_section_ui.active(context)
    if mode == 'BODY_SECTION_COVER':
        from . import body_section_ui
        state = body_section_ui._session(context)
        return bool(state and state.coverage_mode)
    if mode == 'SURFACE_PEN':
        return ui.tool == mode
    if mode.startswith('SURFACE_PEN_'):
        from . import surface_pen_ui
        return surface_pen_ui.button_active(context, mode.removeprefix('SURFACE_PEN_'))
    if mode == _SIM_TOGGLE:
        from . import simulation_view
        return simulation_view.state(context.scene) == "RUNNING"
    if mode == _SIM_WIRE:
        return context.scene.gpw_mesh_ui.wire_3d
    if mode == 'STRAIN_VIEW':
        return context.scene.gpw_mesh_ui.show_strain
    if mode == _PIN_TOOL:
        return ui.tool == _PIN_TOOL
    from . import avatar_ui, grain_ui, notch_ui
    if mode == notch_ui.TOOL:
        return ui.tool == notch_ui.TOOL
    if mode == avatar_ui.SETTINGS:
        return context.scene.gpw_place.avatar_collision_enabled
    if mode == grain_ui.SHOW:
        return context.scene.gpw_grain_ui.show_3d
    if mode == "DETAILS":
        return context.space_data.show_region_ui
    if mode == "SELECT_PICK":
        return ui.tool == "SELECT_PICK"
    if ui.tool != "PLACE":
        return False
    settings = context.scene.gpw_place
    return ((settings.page == "POSE" and mode == "SELECT_" + settings.manip)
            or (settings.page == "BEND" and mode == "SELECT_BEND")
            or (mode == "FLAT" and settings.flat))


def dispatch(context, mode):
    """Use the same action operator as shortcuts, sidebar and native menus."""
    if not _can_show(context):
        return False
    if mode == "UNIVERSAL_ARRANGE":
        bpy.ops.gpw.universal_arrange('INVOKE_DEFAULT', mode='SMART')
        return True
    if mode == "CLEAR_STALE_PLACEMENT":
        bpy.ops.gpw.joint_arrange_clear(stale_only=True)
        return True
    if mode == "AUTO_FIT_INFO":
        bpy.ops.gpw.avatar_settings('INVOKE_DEFAULT')
        return True
    if mode.startswith("AUTO_FIT_"):
        bpy.ops.gpw.automatic_fit('INVOKE_DEFAULT', mode=mode.removeprefix("AUTO_FIT_"))
        return True
    if mode in {"PRECISE_RETURN", "PRECISE_FULL", "PRECISE_REVIEW", "PRECISE_STATIC"}:
        bpy.ops.gpw.view_precise_tryon(completed=mode == "PRECISE_FULL", standing_only=mode == "PRECISE_STATIC")
        return True
    if mode.startswith('LIMB_'):
        if mode == 'LIMB_OPTIONS':
            bpy.ops.gpw.limb_options("INVOKE_DEFAULT")
        else:
            bpy.ops.gpw.limb_arrange(action=mode.removeprefix('LIMB_'))
        return True
    if mode == 'TRYON_SAVE':
        bpy.ops.gpw.save_fitting('INVOKE_DEFAULT')
        return True
    if mode == 'TRYON_RESTORE':
        bpy.ops.gpw.restore_fitting()
        return True
    if mode.startswith('ROUTE_'):
        bpy.ops.gpw.seam_action(action=mode)
        return True
    if mode.startswith('LAYER_'):
        from . import panel_layers_ui
        panel_layers_ui.dispatch(context, mode)
        return True
    if mode.startswith('CLOTH_GRAB_'):
        from . import cloth_grab_ui
        cloth_grab_ui.dispatch(context, mode)
        return True
    if mode.startswith('DESIGN_REF'):
        from . import design_reference_ui
        design_reference_ui.dispatch(context, mode)
        return True
    if mode == 'BODY_SECTION' or mode.startswith('BODY_SECTION_'):
        from . import body_section_ui
        if mode == body_section_ui.TOOL and not body_section_ui.active(context):
            bpy.ops.gpw.body_section_pick('INVOKE_DEFAULT')
        else:
            action = 'PANEL' if mode == body_section_ui.TOOL else mode.removeprefix('BODY_SECTION_')
            bpy.ops.gpw.body_section_action(action=action)
        return True
    if mode == 'SURFACE_PEN' or mode.startswith('SURFACE_PEN_'):
        bpy.ops.gpw.surface_pen_action(action='ENTER' if mode == 'SURFACE_PEN' else mode.removeprefix('SURFACE_PEN_'))
        return True
    if mode == _MORE:
        bpy.ops.wm.call_menu(name=MENU)
        return True
    from . import avatar_ui, grain_ui, notch_ui
    if mode == notch_ui.TOOL:
        bpy.ops.gpw.notch_command(action="MODE")
        return True
    if mode == notch_ui.DETAILS:
        notch_ui.arm_popup(context)
        return True
    if mode in {grain_ui.SHOW, grain_ui.RESTART}:
        bpy.ops.gpw.grain_command(action="SHOW" if mode == grain_ui.SHOW else "RESTART")
        return True
    if mode == avatar_ui.SETTINGS:
        avatar_ui.arm_popup(context)
        return True
    if mode in {avatar_ui.FOCUS, avatar_ui.RESTART}:
        bpy.ops.gpw.avatar_command(action="FOCUS" if mode == avatar_ui.FOCUS else "RESTART")
        return True
    if mode in {_PIN_TOOL, _PIN_LIST, _PIN_RELEASE_ALL}:
        from . import pin_ui

        if mode == _PIN_LIST:
            pin_ui.arm_menu(context)
        else:
            bpy.ops.gpw.pin_action(action="TOGGLE" if mode == _PIN_TOOL else "RELEASE_ALL")
        return True
    if mode in {_SIM_TOGGLE, _SIM_RESET, _SIM_LIFT}:
        if mode == _SIM_TOGGLE:
            from . import live_cloth

            if avatar_ui.needs_restart(live_cloth.avatar_issue(context.scene)) or grain_ui.restart_required(context.scene):
                return True
        operator = {_SIM_TOGGLE: bpy.ops.gpw.sim_toggle, _SIM_RESET: bpy.ops.gpw.sim_reset,
                    _SIM_LIFT: bpy.ops.gpw.sim_lift_start}[mode]
        if operator.poll():
            operator()
        return True
    if mode == _SIM_WIRE:
        settings = context.scene.gpw_mesh_ui
        settings.wire_3d = not settings.wire_3d
        return True
    if mode == 'STRAIN_VIEW':
        settings = context.scene.gpw_mesh_ui
        settings.show_strain = not settings.show_strain
        return True
    if mode == 'CRAFT_FREEZE':
        bpy.ops.gpw.craft_piece_toggle(action='FREEZE')
        return True
    if mode == 'CRAFT_STRENGTHEN':
        bpy.ops.gpw.craft_piece_toggle(action='STRENGTHEN')
        return True
    if mode == "MESH_TOOLS":
        bpy.ops.gpw.mesh_tools("INVOKE_DEFAULT")
        return True
    if mode not in _ACTIONS:
        return False
    if bpy.ops.gpw.spatial_action.poll():
        bpy.ops.gpw.spatial_action("INVOKE_DEFAULT", action=mode)
    return True


def _section(layout, name):
    layout.operator_context = "INVOKE_DEFAULT"
    for index, group in enumerate(_SECTIONS[name]):
        if index:
            layout.separator()
        for action, title, icon in group:
            layout.operator("gpw.spatial_action", text=title, icon=icon).action = action


class GPW_MT_spatial_selection(bpy.types.Menu):
    bl_idname = "GPW_MT_spatial_selection"
    bl_label = "选择"

    def draw(self, context):
        _section(self.layout, "selection")


class GPW_MT_spatial_view(bpy.types.Menu):
    bl_idname = "GPW_MT_spatial_view"
    bl_label = "视图"

    def draw(self, context):
        _section(self.layout, "view")


class GPW_MT_spatial_visibility(bpy.types.Menu):
    bl_idname = "GPW_MT_spatial_visibility"
    bl_label = "显隐、锁定与参考"

    def draw(self, context):
        _section(self.layout, "visibility")
        self.layout.prop(context.scene.gpw_mesh_ui, 'show_strain')


class GPW_MT_spatial_placement(bpy.types.Menu):
    bl_idname = "GPW_MT_spatial_placement"
    bl_label = "摆位、基点与预弯"

    def draw(self, context):
        from . import joint_arrangement_ui
        self.layout.operator("gpw.limb_arrange", text="沿手臂摆袖").action="START"
        joint_arrangement_ui.draw(self.layout, context)
        _section(self.layout, "placement")
        self.layout.separator()
        self.layout.operator("gpw.surface_gap", text="设置离面间距", icon="DRIVER_DISTANCE")


class GPW_MT_spatial_restore(bpy.types.Menu):
    bl_idname = "GPW_MT_spatial_restore"
    bl_label = "恢复摆位"

    def draw(self, context):
        _section(self.layout, "restore")


class GPW_MT_spatial_measure(bpy.types.Menu):
    bl_idname = "GPW_MT_spatial_measure"
    bl_label = "测量"

    def draw(self, context):
        _section(self.layout, "measure")
        self.layout.operator('gpw.body_section_pick', text='量人台围度', icon='DRIVER_DISTANCE')


class GPW_OT_spatial_shelf_toggle(bpy.types.Operator):
    bl_idname = "gpw.spatial_shelf_toggle"
    bl_label = "展开或收起常用三维工具"
    bl_description = "在三维视口左侧展开或收起快捷摆片按钮"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return (_can_show(context) and _width(context.region, context.area) >= _MIN_WIDTH
                and context.region.height >= _EXPANDED_MIN_HEIGHT)

    def execute(self, context):
        _explicit[context.area.as_pointer()] = not _expanded(context.region, context.area)
        context.area.tag_redraw()
        return {"FINISHED"}


class GPW_MT_spatial_tools(bpy.types.Menu):
    bl_idname = MENU
    bl_label = "三维工具"

    def draw(self, context):
        from . import avatar_ui, grain_ui, live_cloth, pin_ui, simulation_controls, simulation_view

        layout = self.layout
        layout.operator_context = "INVOKE_DEFAULT"
        layout.operator('gpw.fastener_action', text='开合件').action = 'ENTER'
        from . import fitting_save_ui
        fitting = fitting_save_ui.action(context.scene)
        if fitting:
            op = 'gpw.save_fitting' if fitting[0] == 'TRYON_SAVE' else 'gpw.restore_fitting'
            title = fitting[1] if fitting[0] == 'TRYON_SAVE' else fitting[1].replace('恢复', '恢复试衣帧')
            layout.operator(op, text=title)
        layout.operator("gpw.cloth_grab_action", text="拉布", icon='HAND').action = 'ENTER'
        layout.operator('gpw.panel_layer_value', text='设置所选片的叠穿层次', icon='MOD_CLOTH')
        layout.operator('gpw.design_reference_tool', text='设计图对照', icon='IMAGE_DATA')
        layout.operator('gpw.body_section_pick', text='量人台围度', icon='DRIVER_DISTANCE')
        layout.operator('gpw.surface_pen_action', text='三维画款式线', icon='GREASEPENCIL')
        layout.operator("gpw.avatar_settings", text="人台与试穿精算", icon="PHYSICS")
        layout.operator("gpw.seam_action", text="检查缝路", icon="LINKED").action = "ROUTE_CHECK"
        layout.operator("gpw.notch_command", text="剪口选择", icon="EDGESEL").action = "MODE"
        layout.operator("gpw.notch_details", text="剪口与分段", icon="MOD_CLOTH")
        layout.operator("gpw.line_action", text="片内线清单", icon="CURVE_DATA").action = "PANEL"
        layout.prop(context.scene.gpw_grain_ui, "show_3d", text="显示三维经纬标记")
        layout.prop(context.scene.gpw_ui, "show_notch_labels", text="常显剪口文字标签")
        state = simulation_view.state(context.scene)
        if context.scene.gpw_ui.tool == _PIN_TOOL:
            layout.menu(pin_ui.MENU, icon="PINNED")
        if state != "IDLE":
            if avatar_ui.needs_restart(live_cloth.avatar_issue(context.scene)):
                layout.operator("gpw.avatar_command", text="从原摆位重算", icon="FILE_REFRESH").action = "RESTART"
            elif grain_ui.restart_required(context.scene):
                layout.operator("gpw.grain_command", text="按面料重算", icon="FILE_REFRESH").action = "RESTART"
            else:
                from . import simulation_controls
                if live_cloth.motion_finished(context.scene) and not live_cloth.inputs_changed(context.scene):
                    layout.label(text="动作已结束", icon='CHECKMARK')
                else:
                    layout.operator("gpw.sim_toggle", text=simulation_controls.playback_label(context.scene, shortcut=True))
            layout.operator("gpw.sim_reset", text="还原摆位", icon="LOOP_BACK")
            layout.separator()
            layout.prop(context.scene.gpw_mesh_ui, "wire_3d")
            layout.prop(context.scene.gpw_mesh_ui, 'show_strain')
            layout.operator("gpw.mesh_tools", text="裁片网格", icon="MESH_DATA")
            layout.menu(GPW_MT_spatial_view.bl_idname, icon="VIEWZOOM")
            layout.menu(GPW_MT_spatial_visibility.bl_idname, icon="HIDE_OFF")
            layout.separator()
            layout.label(text='单击选片、拖动拉布；还原后可改摆位。', icon="INFO")
            return
        if simulation_controls.ground_lift_mm(context.scene) > 0.:
            layout.operator("gpw.sim_lift_start", text="抬高并模拟")
            layout.separator()
        layout.menu(GPW_MT_spatial_selection.bl_idname, icon="RESTRICT_SELECT_OFF")
        layout.menu(GPW_MT_spatial_view.bl_idname, icon="VIEWZOOM")
        layout.menu(GPW_MT_spatial_visibility.bl_idname, icon="HIDE_OFF")
        layout.menu(GPW_MT_spatial_placement.bl_idname, icon="ORIENTATION_GLOBAL")
        layout.menu(GPW_MT_spatial_restore.bl_idname, icon="LOOP_BACK")
        layout.menu(GPW_MT_spatial_measure.bl_idname, icon="DRIVER_DISTANCE")
        layout.operator_context = "INVOKE_DEFAULT"
        layout.operator("gpw.mesh_tools", text="裁片网格", icon="MESH_DATA")
        if GPW_OT_spatial_shelf_toggle.poll(context):
            layout.separator()
            text = "收起常用工具" if _expanded(context.region, context.area) else "展开常用工具"
            layout.operator(GPW_OT_spatial_shelf_toggle.bl_idname, text=text, icon="MENU_PANEL")


@persistent
def _clear_shelves(*_):
    _explicit.clear()


def register():
    classes = (
        GPW_OT_spatial_shelf_toggle, GPW_MT_spatial_selection, GPW_MT_spatial_view,
        GPW_MT_spatial_visibility, GPW_MT_spatial_placement, GPW_MT_spatial_restore,
        GPW_MT_spatial_measure, GPW_MT_spatial_tools,
    )
    try:
        for cls in classes:
            bpy.utils.register_class(cls)
            _registered.append(cls)
        bpy.app.handlers.load_pre.append(_clear_shelves)
    except Exception:
        unregister()
        raise


def unregister():
    if _clear_shelves in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_clear_shelves)
    while _registered:
        bpy.utils.unregister_class(_registered.pop())
    _clear_shelves()
