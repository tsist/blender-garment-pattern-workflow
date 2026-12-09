"""Controls for the first garment drafting tool."""

from math import cos, radians, sin

import bpy
from bpy.props import IntProperty, StringProperty
from mathutils import Vector

from . import api, canvas, geometry, placement_ui, workspace


def _active(document, ui):
    return document["pieces"].get(ui.active_id)


def _index(items, key):
    return next((index for index, item in enumerate(items) if item["id"] == key), None)


def _controls(layout, label, action, *, target="", view="", choice=0, icon="NONE", depress=False):
    button = layout.operator("gpw.action", text=label, icon=icon, depress=depress)
    button.action = action
    button.target = target
    button.view = view
    button.choice = choice
    return button


def _section(layout, state, field, title, icon="NONE"):
    value = getattr(state, field)
    box = layout.box()
    header = box.row(align=True)
    header.alignment = "LEFT"
    header.prop(state, field, text=title, icon="TRIA_DOWN" if value else "TRIA_RIGHT",
                emboss=False, toggle=True)
    if icon != "NONE":
        sub = header.row(align=True)
        sub.alignment = "RIGHT"
        sub.enabled = False
        sub.label(text="", icon=icon)
    return box if value else None


def _submit(context, piece, revision, **action):
    from . import mirror_ui

    request = {"expected_revision": revision, "actions": [{"piece": piece["id"], **action}]}
    mirror_ui.commit_edit(context, request)
    canvas.redraw(context)


def _first_fit(context, piece):
    if not piece:
        return
    edge_count = len(piece["edges"])
    sampled = [point for i in range(edge_count) for point in geometry.sample_edge(piece, i)]
    if not sampled:
        return
    xs, ys = zip(*sampled)
    x_offset, y_offset = piece.get("layout", (0.0, 0.0))
    region = context.area.spaces.active.region_3d
    region.view_location = Vector(((0.5 * (min(xs) + max(xs)) + x_offset) / 1000, 0,
                                   (0.5 * (min(ys) + max(ys)) + y_offset) / 1000))
    region.view_distance = max(0.12, max(max(xs) - min(xs), max(ys) - min(ys)) / 450)
    canvas.redraw(context)


_ACTION_DESCRIPTIONS = {
    "TOOL": "切换到指定制版或三维交互工具",
    "SELECT": "选中该裁片并在二维与三维视图中高亮显示",
    "HIDE": "切换该裁片在当前视口中的显示或隐藏状态",
    "SOLO": "仅独显当前裁片以便专注编辑，再次点击恢复全部显示",
    "LOCK": "锁定或解锁该裁片，防止在排版或修形时误碰改动",
    "RESTORE": "恢复所有被隐藏或独显过滤的裁片显示",
    "UNLOCK": "一键解除当前视口中全部裁片的锁定状态",
    "FOCUS": "将视口镜头居中缩放到当前选中的裁片",
    "SPLIT": "按输入的沿边距离在当前净边上精确插入新顶点",
    "SET_LINE": "按指定长度与角度移动直边终点，实现精确尺寸定型",
    "EDGE_KIND": "将当前选中的净边切换为直线、自由曲线或真圆弧",
    "OFFSET": "按输入的横纵毫米偏移量精确移动当前选点",
    "CLEAR_OFFSET": "清除当前选点的手工偏移，回到公式或原始坐标",
    "FORMULA": "将参数表达式绑定到当前选点的 X 或 Y 坐标",
    "PARAM": "新增或更新全服装共用的命名尺寸变量（毫米）",
    "REMOVE_POINT": "删除当前选中的轮廓顶点并保持净样闭合",
    "MERGE_POINTS": "将当前选点与相邻顶点合并为一个点",
    "SMOOTH": "将当前选点切换为光顺切向，两侧曲线自然过渡",
    "CORNER": "将当前选点切换为尖角，两侧边互不影响",
    "FOLLOW_IN": "让后一条边的切向跟随前一条边方向",
    "FOLLOW_OUT": "让前一条边的切向跟随后一条边方向",
    "PREVIEW_FILLET": "按输入半径在当前尖角处预览圆角过渡方案",
    "CHOOSE_FILLET": "在多个可行圆角方案之间切换选择",
    "APPLY_FILLET": "确认应用当前预览的圆角到净样轮廓",
    "CANCEL_FILLET": "取消当前圆角预览并保持原轮廓不变",
    "SHOW_PANELS": "展开或收起另一侧视口的侧边栏面板",
    "PAGE": "翻阅裁片列表的上一页或下一页",
    "DRAFT_MERGE": "预览或确认合并草稿中距离过近的重合顶点",
    "CANCEL_DRAFT_MERGE": "取消重合点合并预览",
}


class GPW_OT_action(bpy.types.Operator):
    bl_idname = "gpw.action"
    bl_label = "服装打板操作"
    bl_description = "执行服装打板工具切换、裁片管理与精确轮廓编辑操作"

    action: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    view: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    choice: IntProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        return _ACTION_DESCRIPTIONS.get(properties.action, cls.bl_description)

    @classmethod
    def poll(cls, context):
        return workspace.role(context) is not None

    def execute(self, context):
        try:
            self._run(context)
        except (KeyError, ValueError, IndexError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}

    def _run(self, context):
        ui = context.scene.gpw_ui
        action, target = self.action, self.target
        if action == "TOOL":
            workspace.set_tool(context, target)
            return
        if action == "SELECT":
            workspace.request_selection(context, target)
            return
        if action in {"HIDE", "SOLO", "LOCK", "RESTORE", "UNLOCK"}:
            workspace.change_visibility(context, target, action, self.view or workspace.role(context))
            canvas.redraw(context)
            return
        if action == "CANCEL_FILLET":
            workspace.set_fillet_preview(context)
            return
        if action == "PAGE":
            ui.piece_page = max(0, ui.piece_page + self.choice)
            return
        if action == "SHOW_PANELS":
            workspace.toggle_shelf(context, target)
            return
        if action in {"DRAFT_MERGE", "CANCEL_DRAFT_MERGE"}:
            canvas.run_draft_merge(context, "CANCEL" if action.startswith("CANCEL") else "TOGGLE")
            return
        document = api.read(context.scene)
        piece = _active(document, ui)
        if action == "FOCUS":
            if workspace.role(context) == "3D":
                bpy.ops.gpw.spatial_inspect(action="FIT_SELECTED")
            else:
                _first_fit(context, piece)
            return
        if action == "PARAM":
            from . import mirror_ui

            mirror_ui.commit_edit(context, {
                "expected_revision": document["revision"],
                "set_params": {ui.param_name.strip(): ui.param_value},
                "actions": [],
            })
            canvas.redraw(context)
            return
        if piece is None:
            raise ValueError("请先选中一张裁片")
        if workspace.is_locked(context, piece["id"], "2D"):
            raise ValueError("裁片在二维视图中已锁定")
        if workspace.is_locked(context, piece["id"]):
            raise ValueError("裁片在当前视图中已锁定")
        if canvas.has_draft(context):
            raise ValueError("请先完成或放弃当前笔画")
        point_index = _index(piece["points"], ui.point_id)
        edge_index = _index(piece["edges"], ui.edge_id)
        revision = document["revision"]
        if action == "SPLIT":
            if edge_index is None:
                raise ValueError("请先选中一条边")
            _submit(context, piece, revision, op="split_edge", edge=ui.edge_id, distance=ui.edge_distance)
            return
        if action == "SET_LINE":
            self._set_line(context, piece, revision, edge_index)
            return
        if action == "EDGE_KIND":
            if edge_index is None:
                raise ValueError("请先选中一条边")
            values = {"kind": target}
            if target == "ARC":
                values["sweep"] = radians(ui.edge_sweep)
            _submit(context, piece, revision, op="set_edge", edge=ui.edge_id, values=values)
            return
        if point_index is None:
            raise ValueError("请先选中一个点")
        if action == "OFFSET":
            _submit(context, piece, revision, op="move_point", point=ui.point_id, dx=ui.point_dx, dy=ui.point_dy)
        elif action == "CLEAR_OFFSET":
            _submit(context, piece, revision, op="clear_offset", point=ui.point_id)
        elif action == "FORMULA":
            _submit(context, piece, revision, op="set_formula", point=ui.point_id, axis=ui.formula_axis, expr=ui.formula)
        elif action in {"REMOVE_POINT", "MERGE_POINTS"}:
            _submit(context, piece, revision, op=action.lower(), point=ui.point_id)
            ui.point_id = ""
        elif action in {"SMOOTH", "CORNER", "FOLLOW_IN", "FOLLOW_OUT"}:
            _submit(context, piece, revision, op="tangent", vertex=ui.point_id, mode=action)
        elif action == "PREVIEW_FILLET":
            self._prepare_fillet(context, piece, revision, point_index)
        elif action == "CHOOSE_FILLET":
            preview = workspace.fillet_preview(context)
            if preview is not None:
                workspace.set_fillet_preview(context, {**preview, "choice": self.choice})
        elif action == "APPLY_FILLET":
            preview = workspace.fillet_preview(context)
            if preview is None or preview["piece"] != piece["id"] or preview["point"] != ui.point_id:
                raise ValueError("请先预览当前选点的圆角")
            if preview["request_radius"] != (ui.fillet_formula.strip() or ui.fillet_radius):
                raise ValueError("半径已改变，请重新预览圆角。")
            _submit(context, piece, preview["revision"], op="fillet", vertex=ui.point_id,
                    radius=preview["request_radius"], choice=preview["choice"])
            workspace.set_fillet_preview(context)
            ui.point_id = ""

    def _set_line(self, context, piece, revision, index):
        if index is None or piece["edges"][index]["kind"] != "LINE":
            raise ValueError("请选择需要定长或定角的直边")
        ui = context.scene.gpw_ui
        start = piece["points"][index]
        end = piece["points"][(index + 1) % len(piece["points"])]
        direction = radians(ui.angle_deg)
        dx = start["x"] + ui.length_mm * cos(direction) - end["x"]
        dy = start["y"] + ui.length_mm * sin(direction) - end["y"]
        _submit(context, piece, revision, op="move_point", point=end["id"], dx=dx, dy=dy)

    def _prepare_fillet(self, context, piece, revision, point_index):
        ui = context.scene.gpw_ui
        workspace.set_fillet_preview(context)
        request_radius = ui.fillet_formula.strip() or ui.fillet_radius
        radius = api.resolve_value(context.scene, piece["id"], request_radius)
        options = geometry.fillet_options(piece, point_index, radius)
        if not options:
            raise ValueError(f"点 {ui.point_id} 在这个半径下没有可用圆角")
        workspace.set_fillet_preview(context, {
            "piece": piece["id"], "point": ui.point_id, "radius": radius, "request_radius": request_radius,
            "options": options, "choice": 0, "revision": revision,
        })


class GPW_OT_edit_dimension(bpy.types.Operator):
    bl_idname = "gpw.edit_dimension"
    bl_label = "修改共用尺寸"
    bl_description = "修改全衣共用的命名尺寸毫米值或公式，引用该尺寸的裁片自动联动更新"

    name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    value: StringProperty(name="毫米值或公式", options={"SKIP_SAVE"})
    revision: IntProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return workspace.role(context) is not None and context.scene.gpw_ui.tool == "EDIT"

    def invoke(self, context, event):
        document = api.view(context.scene)
        source = document.get("param_formulas", {})
        if self.name not in source:
            self.report({"ERROR"}, f"共用尺寸 {self.name} 已失效")
            return {"CANCELLED"}
        self.value = str(source[self.name])
        self.revision = document["revision"]
        return context.window_manager.invoke_props_dialog(self, width=330, confirm_text="应用")

    def draw(self, context):
        self.layout.label(text=self.name)
        row = self.layout.row()
        row.activate_init = True
        row.prop(self, "value")

    def execute(self, context):
        if canvas.has_draft(context):
            self.report({"ERROR"}, "请先完成或放弃当前笔画")
            return {"CANCELLED"}
        value = self.value.strip()
        try:
            try:
                value = float(value)
            except ValueError:
                pass
            from . import mirror_ui

            mirror_ui.commit_edit(context, {
                "expected_revision": self.revision,
                "set_params": {self.name: value},
            })
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


def _shared_dimensions(layout, document):
    if not document["params"]:
        return
    box = layout.box()
    box.label(text="共用尺寸", icon="DRIVER")
    box.operator_context = "INVOKE_DEFAULT"
    for name, value in document["params"].items():
        label = f"{name}  ·  {value:g} mm"
        box.operator("gpw.edit_dimension", text=label, icon="GREASEPENCIL").name = name


def _tool_controls(layout, context, ui):
    from . import ui_chrome

    if api.is_edit_locked(context.scene):
        done_row = layout.row()
        done_row.scale_y = 1.2
        _controls(done_row, "完成当前编辑并返回选片", "TOOL", target="HANDOFF", icon="CHECKMARK")
    if ui.tool == "DRAW":
        box = _section(layout, ui, "show_tools", "画笔约束", icon="GREASEPENCIL")
        if box:
            box.prop(ui, "curve_mode", expand=True)
            row = box.row(align=True)
            row.prop(ui, "lock_length")
            row.prop(ui, "length_mm", text="mm")
            row = box.row(align=True)
            row.prop(ui, "lock_angle")
            row.prop(ui, "angle_deg", text="°")
            merge_preview = canvas.draft_merge_preview(context)
            if canvas.has_draft(context):
                _controls(box, "确认合并重合点 (M)" if merge_preview else "预览合并重合点 (M)", "DRAFT_MERGE", icon="AUTOMERGE_ON")
                if merge_preview:
                    _controls(box, "取消合并预览", "CANCEL_DRAFT_MERGE", icon="X")
        ui_chrome.draw_wrapped_labels(layout, "左键单击落点，按住拖出曲线手柄，回到起点闭合生成裁片。", max_units=34.0, icon="INFO")
    elif ui.tool == "EDIT":
        ui_chrome.draw_wrapped_labels(layout, "点击顶点或净边拖动修形，下方可输入精确毫米偏移与圆角；Esc 返回选片。", max_units=34.0, icon="INFO")
    elif ui.tool == "GRAIN" and workspace.role(context) == "2D":
        layout.operator_context = "INVOKE_DEFAULT"
        layout.operator("gpw.grain_settings", text="打开布纹与面料卡片", icon="MATERIAL")
    elif ui.tool == "NOTCH":
        layout.operator_context = "INVOKE_DEFAULT"
        layout.operator("gpw.notch_details", text="打开剪口与分段面板", icon="MOD_CLOTH")
    elif ui.tool == "INTERNAL_LINE" and workspace.role(context) == "3D":
        ui_chrome.draw_wrapped_labels(layout, "点击三维布面上的片内线、定位点或名称即可高亮查看。", max_units=34.0, icon="INFO")
    elif ui.tool == "SURFACE_PEN":
        from . import surface_pen_controls
        surface_pen_controls.sidebar(layout, context)


def _piece_list(layout, context, ui, document):
    total_count = len(document["pieces"])
    box = _section(layout, ui, "show_pieces", f"裁片清单（{total_count}）", icon="OUTLINER_COLLECTION")
    if box is None:
        return
    box.prop(ui, "search", text="", icon="VIEWZOOM", placeholder="搜索裁片名称…")
    needle = ui.search.strip().casefold()
    pieces = sorted(document["pieces"].values(), key=lambda p: (p["name"].casefold(), p["id"]))
    pieces = [piece for piece in pieces if needle in (piece["name"] + " " + piece["id"]).casefold()]
    page_size = 10
    last = max(0, (len(pieces) - 1) // page_size)
    page = min(last, ui.piece_page)
    view = workspace.role(context)
    from . import spatial_select, ui_chrome
    selected_ids = set(spatial_select.ids(context)) if ui.tool in {"SELECT_PICK", "PLACE"} else {ui.active_id}
    for piece in pieces[page * page_size:(page + 1) * page_size]:
        pid = piece["id"]
        row = box.row(align=True)
        visible = workspace.is_visible(context, pid)
        locked = workspace.is_locked(context, pid)
        _controls(row, piece["name"], "SELECT", target=pid, depress=pid in selected_ids)
        _controls(row, "", "HIDE", target=pid, view=view,
                  icon="HIDE_OFF" if visible else "HIDE_ON")
        _controls(row, "", "SOLO", target=pid, view=view, icon="SOLO_ON")
        _controls(row, "", "LOCK", target=pid, view=view,
                  icon="LOCKED" if locked else "UNLOCKED")
    if not pieces:
        msg = "未找到匹配名称的裁片。" if needle else "暂无裁片。点击上方「画轮廓」在左侧画布绘出首张净样。"
        ui_chrome.draw_wrapped_labels(box, msg, max_units=32.0, icon="INFO")
    if last:
        row = box.row(align=True)
        _controls(row, "", "PAGE", choice=-1 if page == ui.piece_page else -(ui.piece_page - page + 1),
                  icon="TRIA_LEFT")
        page_lbl = row.row()
        page_lbl.alignment = "CENTER"
        page_lbl.label(text=f"第 {page + 1} / {last + 1} 页")
        _controls(row, "", "PAGE", choice=1 if page < last else 0, icon="TRIA_RIGHT")
    if ui.active_id in document["pieces"]:
        _controls(box, "镜头定位到所选裁片", "FOCUS", icon="ZOOM_SELECTED")
    row = box.row(align=True)
    _controls(row, "恢复本窗显示", "RESTORE", view=view, icon="HIDE_OFF")
    _controls(row, "两窗恢复", "RESTORE", view="BOTH")
    _controls(row, "", "UNLOCK", view=view, icon="UNLOCKED")


def _point_summary(layout, piece, point):
    box = layout.box()
    box.label(text=f"选中 {point['id']}  ·  {piece['name']}", icon="VERTEXSEL")
    box.label(text=f"X {point['x']:.3f} mm  ·  Y {point['y']:.3f} mm")
    for axis in ("x", "y"):
        expression = point.get("formula", {}).get(axis)
        if expression is not None:
            box.label(text=f"{axis.upper()} ＝ {expression}")
    dx, dy = point.get("offset", (0, 0))
    box.label(text=f"手调偏移 X {dx:+g} / Y {dy:+g} mm")
    row = box.row()
    row.enabled = bool(dx or dy)
    _controls(row, "清除手调偏移", "CLEAR_OFFSET", icon="LOOP_BACK")


def _selected_details(layout, context, ui, piece):
    index = _index(piece["edges"], ui.edge_id)
    point_index = _index(piece["points"], ui.point_id)
    point_edit = ui.tool == "EDIT" and point_index is not None
    measure = None if point_edit and index is None else _section(layout, ui, "show_measure", "量测")
    if measure:
        measure.label(text=piece["name"])
        if index is not None:
            measure.label(text=f"{ui.edge_id}  ·  净边 {geometry.edge_length(piece, index):.3f} mm")
        if point_index is not None and not point_edit:
            point = piece["points"][point_index]
            measure.label(text=f"{ui.point_id}  ·  X {point['x']:.3f} / Y {point['y']:.3f} mm")
        if index is None and point_index is None:
            measure.label(text="在二维修形模式中选点或边。")
    if ui.tool != "EDIT":
        return
    if workspace.is_locked(context, piece["id"], "2D"):
        layout.label(text="裁片已锁定", icon="LOCKED")
        return
    if point_index is not None:
        _point_summary(layout, piece, piece["points"][point_index])
    detail = _section(layout, ui, "show_precision", "精确编辑")
    if detail:
        if index is not None:
            detail.prop(ui, "edge_distance")
            _controls(detail, "按沿边距离插点", "SPLIT")
            row = detail.row(align=True)
            for kind, label in (("LINE", "直线"), ("CUBIC", "自由曲线"), ("ARC", "真圆弧")):
                _controls(row, label, "EDGE_KIND", target=kind,
                          depress=piece["edges"][index]["kind"] == kind)
            detail.prop(ui, "edge_sweep")
            _controls(detail, "应用圆弧转角", "EDGE_KIND", target="ARC")
            if piece["edges"][index]["kind"] == "LINE":
                detail.prop(ui, "length_mm")
                detail.prop(ui, "angle_deg")
                _controls(detail, "定长定角应用到终点", "SET_LINE")
        if point_index is not None:
            point = piece["points"][point_index]
            names = {"CORNER": "角点", "SMOOTH": "光顺", "PASS": "通过点", "FOLLOW_IN": "后边跟随前边",
                     "FOLLOW_OUT": "前边跟随后边"}
            detail.label(text=f"切向：{names.get(point.get('mode', 'CORNER'), '角点')}")
            detail.prop(ui, "point_dx")
            detail.prop(ui, "point_dy")
            _controls(detail, "应用偏移", "OFFSET")
            row = detail.row(align=True)
            _controls(row, "光顺", "SMOOTH")
            _controls(row, "角点", "CORNER")
            _controls(detail, "后边切向跟随前边", "FOLLOW_IN")
            _controls(detail, "前边切向跟随后边", "FOLLOW_OUT")
            row = detail.row(align=True)
            _controls(row, "去点", "REMOVE_POINT")
            _controls(row, "合并相邻点", "MERGE_POINTS")
            detail.prop(ui, "fillet_radius")
            detail.prop(ui, "fillet_formula")
            _controls(detail, "预览圆角", "PREVIEW_FILLET")
            preview = workspace.fillet_preview(context)
            if preview and preview["piece"] == piece["id"] and preview["point"] == ui.point_id:
                for i, option in enumerate(preview["options"]):
                    _controls(detail, f"方案 {i + 1}  ·  剪去 {option['trim_mm']:.2f} mm",
                              "CHOOSE_FILLET", choice=i, depress=preview["choice"] == i)
                row = detail.row(align=True)
                _controls(row, "确认圆角", "APPLY_FILLET")
                _controls(row, "取消预览", "CANCEL_FILLET")
    formula = _section(layout, ui, "show_formula", "编辑公式／新增尺寸")
    if formula:
        row = formula.row(align=True)
        row.prop(ui, "param_name", text="")
        row.prop(ui, "param_value", text="mm")
        _controls(formula, "新增尺寸", "PARAM")
        if point_index is not None:
            formula.prop(ui, "formula_axis", expand=True)
            formula.prop(ui, "formula")
            _controls(formula, "应用到选点", "FORMULA")
            formula.label(text="可按点、边长或沿边位置引用。")


class GPW_OT_sidebar_sim(bpy.types.Operator):
    """Route sidebar simulation buttons safely to the workspace's 3D viewport window region."""

    bl_idname = "gpw.sidebar_sim"
    bl_label = "工作台试衣控制"
    bl_description = "从侧边工作台启动、暂停、还原实时 GPU 试衣或进入拉布交互模式"

    command: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        return {
            "TOGGLE": "启动、暂停或继续实时 GPU 试衣模拟（快捷键 空格）",
            "RESET": "结束当前模拟并立即还原到三维初始摆位（快捷键 Shift+空格）",
            "GRAB": "在模拟运行或暂停状态下开启拉布拖拽，整理领口、袖窿与衣摆",
            "SEAM_LIST": "弹出当前工程全部配缝清单，支持启停、反向与删缝",
            "ROUTE_CHECK": "在三维视口高亮检视选中裁片的缝合连接路径",
        }.get(properties.command, cls.bl_description)

    @classmethod
    def poll(cls, context):
        return context.window is not None and workspace._is_workspace(context.workspace)

    def execute(self, context):
        area_3d = next(
            (a for a in context.screen.areas if a.type == "VIEW_3D" and not a.spaces.active.region_3d.lock_rotation),
            context.area,
        )
        win_reg = next((r for r in area_3d.regions if r.type == "WINDOW"), None) if area_3d else None
        if area_3d is None or win_reg is None:
            self.report({"WARNING"}, "未找到三维试衣视口。")
            return {"CANCELLED"}
        with context.temp_override(window=context.window, area=area_3d, region=win_reg):
            if self.command == "TOGGLE":
                return bpy.ops.gpw.sim_toggle()
            if self.command == "RESET":
                return bpy.ops.gpw.sim_reset()
            if self.command == "GRAB":
                return bpy.ops.gpw.cloth_grab_action(action="ENTER")
            if self.command == "SEAM_LIST":
                return bpy.ops.gpw.seam_tools("INVOKE_DEFAULT")
            if self.command == "ROUTE_CHECK":
                return bpy.ops.gpw.seam_action(action="ROUTE_CHECK")
        return {"CANCELLED"}


def _draw_launcher_outside_workspace(layout, context):
    from . import gpu_playback, ui_chrome

    box = layout.box()
    ui_chrome.draw_card_header(box, "服装打板工作台", icon="MOD_CLOTH", badge="双视图")
    ui_chrome.draw_wrapped_labels(
        box,
        "提供左侧毫米级二维净样制版与右侧三维人台包裹、GPU 实时试衣拉布和 1∶1 足尺 DXF 导出。",
        max_units=33.0,
    )
    cta = box.row()
    cta.scale_y = 1.45
    cta.operator("gpw.open_workspace", text="进入服装打板工作区", icon="MOD_CLOTH")

    env_box = layout.box()
    ok, msg = gpu_playback.probe_runtime(force=False)
    ui_chrome.draw_card_header(env_box, "GPU 试衣引擎", icon="PHYSICS", badge="已就绪" if ok else "需配置")
    ui_chrome.draw_wrapped_labels(env_box, msg, max_units=32.0, icon="CHECKMARK" if ok else "ERROR", alert=not ok)
    env_box.operator("gpw.check_gpu_runtime", text="检测 GPU 运行环境", icon="VIEWZOOM")


def garment_lifecycle_state(scene, document) -> tuple[str, str]:
    """Compute the explicit 4-state garment lifecycle: 平片 / 已摆位 / 已调姿 / 已试穿."""
    from . import joint_arrangement_ui, live_cloth, precise_tryon, saved_tryon

    if not document.get("pieces"):
        return ("FLAT", "平片")
    sim_state = live_cloth.state(scene)
    has_review = (
        isinstance(scene.get(precise_tryon.STATIC_RESULT), bpy.types.Scene)
        or isinstance(scene.get(precise_tryon.RESULT), bpy.types.Scene)
    )
    if sim_state != "IDLE" or has_review or saved_tryon.KEY in scene:
        return ("TRYON", "已试穿")

    arranged = bool(joint_arrangement_ui._AUTHORITY in scene)
    if not arranged:
        placements = document.get("placements") or {}
        for pl in placements.values():
            if not isinstance(pl, dict):
                continue
            bend = float(pl.get("bend_radius_mm") or 0.0)
            rot = pl.get("rotation_deg") or (0.0, 0.0, 0.0)
            if abs(bend) > 1e-3 or any(abs(float(r)) > 1e-2 for r in rot):
                arranged = True
                break
    if not arranged:
        return ("FLAT", "平片")

    # Detect posed avatar (non-identity armature pose or active motion clip).
    posed = bool(getattr(scene, "gpw_motion_source", None) is not None)
    ref = getattr(scene.gpw_place, "reference", None)
    if not posed and ref is not None:
        arm = getattr(ref, "parent", None)
        if arm is None or arm.type != "ARMATURE":
            arm = next((m.object for m in getattr(ref, "modifiers", ()) if m.type == "ARMATURE" and m.object), None)
        if arm is not None and getattr(arm, "pose", None) is not None:
            for pb in arm.pose.bones:
                if (pb.location.length > 1e-4) or (abs(pb.rotation_quaternion.angle) > 1e-3 if pb.rotation_mode == "QUATERNION" else any(abs(a) > 1e-3 for a in pb.rotation_euler)):
                    posed = True
                    break
    return ("POSED", "已调姿") if posed else ("ARRANGED", "已摆位")


def _draw_status_strip(layout, context, document):
    from . import live_cloth, piece_mesh, precise_tryon, ui_chrome

    scene = context.scene
    n_pieces = len(document.get("pieces", {}))
    n_seams = len(document.get("seams", {}))
    avatar_ok = bool(scene.gpw_place.reference and scene.gpw_place.avatar_collision_enabled)
    sim_state = live_cloth.state(scene)
    state_code, state_label = garment_lifecycle_state(scene, document)

    spacings = []
    for pid in document.get("pieces", {}):
        st = piece_mesh.status(scene, pid)
        if st.get("managed") and st.get("spacing_mm"):
            spacings.append(float(st["spacing_mm"]))
    mesh_tag = f"{min(spacings):g} mm" if spacings else "未生成网格"

    strip = layout.box()
    if n_pieces == 0:
        ui_chrome.draw_card_header(strip, "空白服装工程", icon="INFO", badge="平片 · 待建版")
        ui_chrome.draw_wrapped_labels(strip, "先点击「画轮廓」绘制首张裁片，或打开已有纸样工程。", max_units=33.0)
        return

    if sim_state == "RUNNING":
        badge = f"{state_label} · 模拟 F{live_cloth.frame(scene)}"
    elif sim_state == "PAUSED":
        badge = f"{state_label} · 暂停 F{live_cloth.frame(scene)}"
    else:
        badge = state_label
    ui_chrome.draw_card_header(
        strip,
        f"{n_pieces} 张裁片 · {n_seams} 条配缝",
        icon="MOD_CLOTH",
        badge=badge,
    )
    meta = strip.row(align=True)
    meta.scale_y = 0.85
    meta.label(text=f"网格：{mesh_tag}", icon="MESH_DATA")
    meta.label(text="人台：已就绪" if avatar_ok else "人台：未指定", icon="CHECKMARK" if avatar_ok else "ERROR")
    if state_code == "TRYON":
        quick = strip.row(align=True)
        quick.scale_y = 0.95
        if sim_state != "IDLE":
            quick.operator("gpw.sidebar_sim", text="回到摆位", icon="LOOP_BACK").command = "RESET"
        if isinstance(scene.get(precise_tryon.STATIC_RESULT), bpy.types.Scene):
            quick.operator("gpw.view_precise_tryon", text="看静立", icon="HIDE_OFF").standing_only = True


def _draw_stage_draft(layout, context, ui, current_role, document, piece):
    from . import cut_ui, mirror_ui, ui_chrome

    ui_chrome.draw_guide_box(
        layout,
        context.scene,
        "左侧画布绘制和修整毫米级净样，双击裁片进入修点；右侧三维视口实时同步预览。",
    )
    # Compact 2-column craft tool grid
    tools_box = layout.box()
    ui_chrome.draw_card_header(tools_box, "制版与工艺工具", icon="GREASEPENCIL")
    grid = tools_box.grid_flow(row_major=True, columns=2, even_columns=True, even_rows=True, align=True)
    _controls(grid, "选片／排版", "TOOL", target="SELECT", icon="RESTRICT_SELECT_OFF", depress=ui.tool == "SELECT")
    _controls(grid, "画轮廓", "TOOL", target="DRAW", icon="GREASEPENCIL", depress=ui.tool == "DRAW")
    _controls(grid, "修点／边", "TOOL", target="EDIT", icon="VERTEXSEL", depress=ui.tool == "EDIT")
    grid.operator("gpw.dart_action", text="省道", icon="MOD_SIMPLEDEFORM", depress=ui.tool == "DART").action = "ENTER"
    grid.operator("gpw.pleat_action", text="折线／褶裥", icon="MOD_ARRAY", depress=ui.tool == "PLEAT").action = "ENTER"
    grid.operator("gpw.allowance_action", text="缝份", icon="MOD_SOLIDIFY", depress=ui.tool == "ALLOWANCE").action = "ENTER"
    grid.operator("gpw.fastener_action", text="开合件", icon="PINNED", depress=ui.tool == "FASTENER").action = "ENTER"
    grid.operator("gpw.notch_command", text="剪口", icon="EDGESEL", depress=ui.tool == "NOTCH").action = "MODE"
    _controls(grid, "片内线", "TOOL", target="INTERNAL_LINE", icon="CURVE_DATA", depress=ui.tool == "INTERNAL_LINE")
    _controls(grid, "配缝", "TOOL", target="SEAM", icon="LINKED", depress=ui.tool == "SEAM")
    if current_role == "2D":
        cut_ui.entry_controls(tools_box, context)
    elif cut_ui.right_rows(context):
        if cut_ui.available(context):
            cut_ui.entry_controls(tools_box, context)
        else:
            tools_box.operator("gpw.cut_action", text="查看切片条件", icon="INFO").action = "CONDITIONS"
    mirror_ui.draw_panel(tools_box, context, document)

    _tool_controls(layout, context, ui)
    from . import garment_measure, pattern_tools_2d
    pattern_tools_2d.draw_2d_tailor_card(layout, context)
    garment_measure.draw_measure_card(layout, context)
    if ui.tool == "EDIT":
        _shared_dimensions(layout, document)
        if piece:
            _selected_details(layout, context, ui, piece)
        _piece_list(layout, context, ui, document)
    else:
        _piece_list(layout, context, ui, document)
        if piece:
            _selected_details(layout, context, ui, piece)


def _draw_stage_arrange(layout, context, ui, document, piece):
    from . import avatar_ui, joint_arrangement_ui, panel_layers_ui, pin_ui, ui_chrome

    ui_chrome.draw_guide_box(
        layout,
        context.scene,
        "先指定碰撞人台，点击「智能包裹摆位」自动环抱贴合；局部可用「三维摆片」或「沿手臂摆袖」精细微调。",
    )
    avatar_ui.draw_avatar_box(layout, context)
    joint_arrangement_ui.draw(layout, context)

    manual_box = layout.box()
    ui_chrome.draw_card_header(manual_box, "三维手工摆片与辅助", icon="ORIENTATION_LOCAL")
    row = manual_box.row(align=True)
    row.scale_y = 1.15
    _controls(row, "三维摆片", "TOOL", target="PLACE", icon="ORIENTATION_LOCAL", depress=ui.tool == "PLACE")
    _controls(row, "选择裁片", "TOOL", target="SELECT_PICK", icon="RESTRICT_SELECT_OFF", depress=ui.tool == "SELECT_PICK")
    grid = manual_box.grid_flow(row_major=True, columns=2, even_columns=True, even_rows=True, align=True)
    grid.operator("gpw.limb_arrange", text="沿手臂摆袖", icon="ARMATURE_DATA").action = "START"
    pin_ui.draw_toggle(grid, context)
    grid.operator("gpw.surface_pen_action", text="三维画款式线", icon="GREASEPENCIL", depress=ui.tool == "SURFACE_PEN")
    grid.operator("gpw.body_section_pick", text="量人台围度", icon="DRIVER_DISTANCE")
    grid.operator("gpw.design_reference_tool", text="设计图对照", icon="IMAGE_DATA")
    grid.menu("GPW_MT_spatial_tools", text="更多三维工具", icon="VIEW3D")

    if piece:
        layer_box = layout.box()
        ui_chrome.draw_card_header(layer_box, f"叠穿层次 · {piece['name']}", icon="MOD_CLOTH")
        panel_layers_ui.draw_properties(layer_box, context.scene, piece)

    from . import craft_ui
    craft_ui.draw_craft_card(layout, context, document, piece)


def _draw_stage_seam(layout, context, ui, document):
    from . import grain_ui, mesh_ui, ui_chrome

    ui_chrome.draw_guide_box(
        layout,
        context.scene,
        "配好缝线并设定布纹面料；先用 15 mm 粗网快速摆位与交互，合体后再保形切换 10 mm 细网精算褶皱。",
    )
    seam_box = layout.box()
    ui_chrome.draw_card_header(seam_box, "配缝与对位剪口", icon="LINKED", badge=f"{len(document.get('seams', {}))} 条缝")
    grid = seam_box.grid_flow(row_major=True, columns=2, even_columns=True, even_rows=True, align=True)
    _controls(grid, "进入配缝工具", "TOOL", target="SEAM", icon="LINKED", depress=ui.tool == "SEAM")
    grid.operator("gpw.sidebar_sim", text="打开缝清单", icon="OUTLINER_DATA_CURVE").command = "SEAM_LIST"
    grid.operator("gpw.sidebar_sim", text="检查三维缝路", icon="VIEWZOOM").command = "ROUTE_CHECK"
    grid.operator("gpw.notch_details", text="剪口与分段", icon="EDGESEL")
    sc_row = seam_box.row(align=True)
    sc_row.operator_context = "INVOKE_DEFAULT"
    sc_row.operator("gpw.seam_craft_edit", text="缝线折角／牵条／分段启缝", icon="MOD_SIMPLEDEFORM")

    fabric_box = layout.box()
    ui_chrome.draw_card_header(fabric_box, "布纹与物理面料", icon="MATERIAL")
    grain_ui.draw_panel(fabric_box, context)

    mesh_box = layout.box()
    ui_chrome.draw_card_header(mesh_box, "裁片网格与密度切换", icon="MOD_REMESH")
    mesh_ui._draw_panel(mesh_box, context)


def _draw_stage_tryon(layout, context, ui):
    from . import avatar_ui, live_cloth, pin_ui, simulation_controls, simulation_view, ui_chrome

    scene = context.scene
    ui_chrome.draw_guide_box(
        layout,
        scene,
        "按空格键启动或暂停实时 GPU 试衣，暂停后可点「拉布理顺」拖拽布面；满意后提交下方静态或动态动作精算。",
    )
    sim_state = simulation_view.state(scene)
    live_box = layout.box()
    state_badge = {"IDLE": "就绪", "RUNNING": f"运行中 · F{live_cloth.frame(scene)}", "PAUSED": f"已暂停 · F{live_cloth.frame(scene)}"}.get(sim_state, "")
    ui_chrome.draw_card_header(live_box, "实时 GPU 试衣与拉布", icon="PLAY", badge=state_badge)

    play_row = live_box.row()
    play_row.scale_y = 1.4
    play_label = simulation_controls.playback_label(scene, shortcut=True)
    play_icon = "PAUSE" if sim_state == "RUNNING" else "PLAY"
    op_play = play_row.operator("gpw.sidebar_sim", text=play_label, icon=play_icon, depress=sim_state == "RUNNING")
    op_play.command = "TOGGLE"

    sub = live_box.row(align=True)
    sub.scale_y = 1.15
    grab_col = sub.row(align=True)
    grab_col.enabled = sim_state != "IDLE"
    grab_col.operator("gpw.sidebar_sim", text="拉布理顺", icon="HAND").command = "GRAB"
    pin_ui.draw_toggle(sub, context)
    sub.operator("gpw.sidebar_sim", text="还原摆位", icon="LOOP_BACK").command = "RESET"

    notice = simulation_controls.message(scene)
    if notice:
        ui_chrome.draw_wrapped_labels(live_box, notice, max_units=33.0, icon="INFO")

    from . import craft_ui, garment_diagnosis, garment_measure
    document = api.view(scene)
    craft_ui.draw_craft_card(layout, context, document, _active(document, ui))

    avatar_ui.draw_tryon_box(layout, context)
    garment_diagnosis.draw_diagnosis_card(layout, context)
    garment_measure.draw_measure_card(layout, context)


def _draw_stage_export(layout, context, ui, current_role, document):
    from . import fitting_save_ui, saved_tryon, ui_chrome

    scene = context.scene
    ui_chrome.draw_guide_box(
        layout,
        scene,
        "支持按 1∶1 真实毫米导出足尺 DXF 制作纸样、保存试衣状态快照，并统一控制视口标注显示。",
    )
    exp_box = layout.box()
    ui_chrome.draw_card_header(exp_box, "足尺生产纸样导出", icon="EXPORT", badge="1∶1 mm")
    cta = exp_box.row()
    cta.scale_y = 1.35
    cta.operator_context = "INVOKE_DEFAULT"
    cta.operator("gpw.export_paper_dxf", text="导出足尺纸样 (DXF)", icon="EXPORT")
    ui_chrome.draw_wrapped_labels(exp_box, "包含净样轮廓、裁线缝份、对位剪口与 100 mm 校准尺，每片独立成块。", max_units=33.0)

    snap_box = layout.box()
    ui_chrome.draw_card_header(snap_box, "试衣状态快照", icon="FILE_TICK")
    snap_row = snap_box.row(align=True)
    snap_row.scale_y = 1.15
    snap_row.operator_context = "INVOKE_DEFAULT"
    snap_row.operator("gpw.save_fitting", text="保存当前试衣", icon="FILE_TICK")
    restore_col = snap_row.row(align=True)
    restore_col.enabled = saved_tryon.KEY in scene
    restore_col.operator("gpw.restore_fitting", text="恢复试衣帧", icon="RECOVER_LAST")
    if fitting_save_ui.action(scene):
        ui_chrome.draw_wrapped_labels(snap_box, f"当前可用操作：{fitting_save_ui.action(scene)[1]}", max_units=33.0)

    view_box = layout.box()
    ui_chrome.draw_card_header(view_box, "视口标注与显示偏好", icon="OVERLAY")
    col = view_box.column(align=True)
    col.prop(scene.gpw_grain_ui, "show_3d", text="显示三维经纬纱向箭头")
    col.prop(ui, "show_notch_labels", text="常显剪口与片内线标签")
    row = view_box.row(align=True)
    row.prop(scene.gpw_mesh_ui, "wire_2d", text="二维网格", toggle=True)
    row.prop(scene.gpw_mesh_ui, "wire_3d", text="三维网格", toggle=True)
    row.prop(scene.gpw_mesh_ui, "show_strain", text="伸长图", toggle=True)

    proj_box = layout.box()
    ui_chrome.draw_card_header(proj_box, "工程与工作区管理", icon="WORKSPACE")
    r1 = proj_box.row(align=True)
    other_role = "3D" if current_role == "2D" else "2D"
    _controls(r1, f"开关 {other_role} 侧栏", "SHOW_PANELS", target=other_role, icon="WINDOW")
    r1.operator("gpw.guard_save", text="保存工程", icon="FILE_TICK")
    r2 = proj_box.row(align=True)
    r2.operator("gpw.recover_draft", text="恢复未提交编辑", icon="RECOVER_LAST")
    r2.operator("gpw.leave_workspace", text="离开工作区", icon="SCREEN_BACK")


class GPW_PT_controls(bpy.types.Panel):
    bl_idname = "GPW_PT_controls"
    bl_label = "服装打板工作台"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "服装打板"

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D"

    def draw(self, context):
        from . import avatar_ui, cut_ui, dart_ui, fastener_ui, mirror_ui, pin_ui, pleat_ui, precise_tryon, ui_chrome

        layout = self.layout
        current_role = workspace.role(context)
        if current_role is None:
            _draw_launcher_outside_workspace(layout, context)
            return

        scene = context.scene
        if isinstance(scene.get(precise_tryon.SOURCE), bpy.types.Scene):
            avatar_ui.draw_review_card(layout, context)
            layout.operator("gpw.leave_workspace", text="离开服装打板工作区", icon="SCREEN_BACK")
            return

        ui = scene.gpw_ui
        document = api.view(scene)
        piece = _active(document, ui)

        # Top Workbench Header Row + Guide Toggle
        hdr = layout.row(align=True)
        hdr.label(text="二维净样" if current_role == "2D" else "三维试衣工作台", icon="MOD_CLOTH")
        g_row = hdr.row(align=True)
        g_row.alignment = "RIGHT"
        g_row.prop(ui, "show_guide", text="引导", icon="QUESTION", toggle=True)

        _draw_status_strip(layout, context, document)

        # Active modal / dedicated sub-tool focus take priority cleanly
        if ui.tool == fastener_ui.TOOL:
            fastener_ui.panel(layout, context)
            return
        if ui.tool == "ALLOWANCE":
            from . import allowance_ui
            allowance_ui.panel(layout, context)
            return
        if ui.tool == "PLEAT":
            pleat_ui.panel(layout, context)
            return
        if ui.tool == "DART":
            dart_ui.panel(layout, context)
            return
        if mirror_ui.current(context):
            mirror_ui.draw_panel(layout, context, document)
            return
        if cut_ui.pending(context):
            box = layout.box()
            box.label(text="沿款式线分片预览中", icon="INFO")
            box.operator("gpw.cut_action", text="返回切片预览面板", icon="MOD_CLOTH").action = "PANEL"
            return

        # 5-Stage Commercial Workflow Segmented Tabs
        tabs = layout.row(align=True)
        tabs.scale_y = 1.2
        tabs.prop(ui, "stage", expand=True)

        # Dedicated inline focus card for active 3D placement / pin / surface-pen modes
        if current_role == "3D" and ui.tool == "PLACE":
            done = layout.row()
            done.scale_y = 1.2
            _controls(done, "完成三维摆片并返回选片", "TOOL", target="HANDOFF", icon="CHECKMARK")
            placement_ui.draw_panel(layout, context)
            if scene.gpw_place.page == "POSE":
                row = layout.row(align=True)
                row.operator("gpw.spatial_action", text="吸附到参考表面", icon="SNAP_FACE").action = "PLACE_ON_REFERENCE"
                row.prop(scene.gpw_surface, "gap_mm", text="间距 mm")
            return
        if pin_ui.active(context):
            pin_ui.draw_panel(layout, context)
            return
        if ui.tool == "SURFACE_PEN":
            _tool_controls(layout, context, ui)
            return

        # Render the active workflow stage
        if ui.stage == "DRAFT":
            _draw_stage_draft(layout, context, ui, current_role, document, piece)
        elif ui.stage == "ARRANGE":
            _draw_stage_arrange(layout, context, ui, document, piece)
        elif ui.stage == "SEAM":
            _draw_stage_seam(layout, context, ui, document)
        elif ui.stage == "TRYON":
            _draw_stage_tryon(layout, context, ui)
        else:
            _draw_stage_export(layout, context, ui, current_role, document)


_CLASSES = [GPW_OT_action, GPW_OT_edit_dimension, GPW_OT_sidebar_sim, GPW_PT_controls]


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
