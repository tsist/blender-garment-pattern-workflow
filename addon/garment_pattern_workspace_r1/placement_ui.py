"""Right viewport placement controls. Persisted edits use the Blender API."""

from copy import deepcopy
from dataclasses import dataclass, field
from math import degrees, radians

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, PointerProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d, region_2d_to_location_3d
from mathutils import Euler, Quaternion, Vector

from . import api, spatial_select, workspace
from . import placement_transform as transform
from . import limb_ui


@dataclass
class Trial:
    piece: str
    mode: str = "IDLE"
    points: list = field(default_factory=list)
    axis_points: list = field(default_factory=list)
    axis: dict | None = None
    request: dict | None = None
    preview: dict | None = None
    error: str = ""
    valid: bool = False
    new_round: bool = True
    syncing: bool = False
    baseline_revision: int | None = None
    baseline_signature: str | None = None
    pointer: tuple | None = None
    input_text: str = ""
    group_preview: dict = field(default_factory=dict)
    limb: dict = field(default_factory=dict)


_trials = {}


def _redraw(context):
    from . import canvas
    canvas.redraw(context)


def active(context):
    return bool(context.scene and hasattr(context.scene, "gpw_ui") and context.scene.gpw_ui.tool == "PLACE")


def _trial(context):
    return _trials.get(context.scene.as_pointer()) if context.scene is not None else None


def mode(context):
    trial = _trial(context)
    return trial.mode if trial is not None else "IDLE"


def pending(context):
    trial = _trial(context)
    return trial is not None and (trial.request is not None or trial.mode != "IDLE")


def preview_pose(context, pid=None):
    trial = _trial(context)
    if trial is None:
        return None
    return trial.preview if pid is None or pid == trial.piece else trial.group_preview.get(pid)


def view_hints(context):
    trial = _trial(context) if active(context) else None
    if trial is None:
        return {"active": False, "piece": None, "preview": None, "flat": False,
                "reference": None, "show_reference": False, "axis_points": []}
    ui = context.scene.gpw_place
    reference = ui.reference
    evaluation = trial.preview or _evaluated(context, trial.piece)
    return {
        "active": True, "piece": trial.piece,
        "preview": evaluation if ui.flat else trial.preview, "flat": ui.flat,
        "group_preview": trial.group_preview,
        "evaluation": evaluation, "manip": ui.manip, "mode": trial.mode,
        "tab": "TRANSFORM" if ui.page == "POSE" else ui.page,
        "pointer": trial.pointer, "input_text": trial.input_text, "error": trial.error,
        "reference": reference.name if reference else None,
        "show_reference": bool(reference and ui.show_reference),
        "axis_points": trial.axis_points,
    }


def observe_pointer(context, event):
    from . import placement_handles

    trial = _trial(context)
    if trial is None:
        return
    region = context.region
    pointer = None
    if active(context) and workspace.role(context) == "3D" and region and region.type == "WINDOW":
        pixel = _pixel(event, region)
        if placement_handles.visible_area(region, context.area)(pixel):
            pointer = tuple(pixel)
    if trial.pointer != pointer:
        trial.pointer = pointer
        for area in context.screen.areas if context.screen is not None else ():
            if area.type == "VIEW_3D" and not area.spaces.active.region_3d.lock_rotation:
                area.tag_redraw()


def _evaluated(context, pid):
    from . import placement

    document = api.view(context.scene)
    piece = document["pieces"].get(pid)
    if piece is None:
        return None
    return document.get("placements", {}).get(pid) or placement.evaluate(piece)


def _read_inputs(context, trial):
    ui = context.scene.gpw_place
    evaluation = _evaluated(context, trial.piece)
    if evaluation is None:
        return
    trial.syncing = True
    try:
        ui.position_mm = evaluation["position"]
        ui.rotation_deg = evaluation["rotation_deg"]
        bend = evaluation.get("bend")
        if bend and bend.get("axis"):
            trial.axis = deepcopy(bend["axis"])
            ui.radius_mm = bend["radius"]
            ui.reverse = bend["direction"] < 0
            ui.axis_source = trial.axis["kind"]
            ui.axis_shift_mm = trial.axis.get("shift", (0, 0, 0))
        else:
            trial.axis = None
            ui.axis_source = "PAPER_Y"
            ui.axis_shift_mm = (0, 0, 0)
    finally:
        trial.syncing = False


def selection_changed(context):
    trial = Trial(context.scene.gpw_ui.active_id)
    _trials[context.scene.as_pointer()] = trial
    context.scene.gpw_place.flat = False
    if len(spatial_select.ids(context)) > 1:
        context.scene.gpw_place.page = "POSE"
    _read_inputs(context, trial)
    _redraw(context)


def enter(context):
    selection_changed(context)


def leave(context):
    _trials.pop(context.scene.as_pointer(), None)
    context.scene.gpw_place.flat = False
    _redraw(context)


def _cancel(context, trial):
    trial.request = trial.preview = None
    trial.limb.clear()
    trial.group_preview.clear()
    trial.valid = False
    trial.mode = "IDLE"
    trial.error = ""
    trial.input_text = ""
    trial.points.clear()
    trial.axis_points.clear()
    trial.baseline_revision = trial.baseline_signature = None
    _read_inputs(context, trial)
    spatial_select.reconcile(context)
    _redraw(context)


def resolve(context, apply):
    """Resolve the current work before saving, changing selection, or leaving."""
    trial = _trial(context)
    if trial is None or not pending(context):
        return True
    if not apply:
        _cancel(context, trial)
        return True
    if trial.request is None or not trial.valid:
        trial.error = trial.error or "取轴或试摆尚未完成，请继续操作或放弃。"
        _redraw(context)
        return False
    try:
        if trial.mode == limb_ui.MODE:
            limb_ui.validate(context, trial)
        if trial.mode == "PICK_SURFACE":
            from . import spatial_surface
            spatial_surface.validate_confirmation(context)
        for pid in _request_ids(trial):
            _piece_for_edit(context, trial, pid)
    except ValueError as error:
        trial.error = str(error)
        _redraw(context)
        return False
    try:
        api.commit(context.scene, trial.request, actor="ui")
    except ValueError as error:
        trial.error = str(error)
        trial.valid = False
        _redraw(context)
        return False
    trial.new_round = False
    _cancel(context, trial)
    return True


def _request_ids(trial):
    return tuple((trial.request or {}).get("piece_ids", (trial.piece,)))


def _piece_for_edit(context, trial, pid=None):
    pid = pid if pid is not None else trial.piece
    piece = api.view(context.scene)["pieces"].get(pid)
    if piece is None:
        raise ValueError(f"裁片 {pid} 已失效。" if pid else "请先在右窗选一张裁片。")
    if workspace.is_locked(context, pid, "3D"):
        raise ValueError(f"裁片「{piece['name']}」在三维视图中已锁定。")
    if not workspace.is_visible(context, pid, "3D"):
        raise ValueError(f"请在三维视图中显示裁片「{piece['name']}」。")
    return piece


def _request(context, trial, action, *, revision=None, begin=True, pid=None):
    document = api.view(context.scene)
    pid = trial.piece if pid is None else pid
    current = document.get("placements", {}).get(pid, {})
    actions = []
    if begin and trial.new_round and current.get("round_start") is not None:
        actions.append({"op": "placement_begin", "piece": pid})
    actions.append({"piece": pid, **action})
    return {"expected_revision": document["revision"] if revision is None else revision, "actions": actions}


def _preview(context, trial, action, revision=None):
    from . import placement

    _piece_for_edit(context, trial)
    trial.request = _request(context, trial, action, revision=revision)
    trial.valid, trial.preview, trial.error = False, None, ""
    trial.group_preview.clear()
    try:
        expected = trial.request["expected_revision"]
        if trial.baseline_revision != expected:
            baseline = api.preview(context.scene, {"expected_revision": expected}, actor="ui")
            trial.baseline_revision = expected
            trial.baseline_signature = baseline["signature"]
        trial.preview = api.preview_placement(context.scene, trial.request, actor="ui")["placement"]
        trial.valid = True
    except placement.PlacementError as error:
        trial.preview = getattr(error, "evaluation", None)
        trial.error = str(error)
    except ValueError as error:
        trial.error = str(error)
    if trial.baseline_revision == trial.request["expected_revision"]:
        trial.request["expected_signature"] = trial.baseline_signature
    _redraw(context)
    return trial.valid


def _preview_group(context, trial, actions, revision):
    """Evaluate all member poses before publishing a single transient preview."""
    trial.valid, trial.preview, trial.error = False, None, ""
    trial.group_preview.clear()
    ids = tuple(actions)
    combined = []
    trial.request = {"expected_revision": revision, "piece_ids": list(ids), "actions": combined}
    try:
        if trial.baseline_revision != revision:
            baseline = api.preview(context.scene, {"expected_revision": revision}, actor="ui")
            trial.baseline_revision, trial.baseline_signature = revision, baseline["signature"]
        preview = {}
        for pid, action in actions.items():
            _piece_for_edit(context, trial, pid)
            member = _request(context, trial, action, revision=revision, pid=pid)
            combined.extend(member["actions"])
            preview[pid] = api.preview_placement(context.scene, member, actor="ui")["placement"]
        trial.group_preview = preview
        trial.preview = preview[trial.piece]
        trial.request["expected_signature"] = trial.baseline_signature
        trial.valid = True
    except ValueError as error:
        trial.error = f"整组摆位未提交：{error}"
        trial.request = None
    _redraw(context)
    return trial.valid


def _group_poses(context):
    return {pid: _evaluated(context, pid) for pid in spatial_select.ids(context)}


def _group_required_single(context):
    trial = _trial(context)
    if len(spatial_select.ids(context)) > 1 or (trial is not None and len(_request_ids(trial)) > 1):
        raise ValueError("此操作只适用于一张裁片。请回到三维选择并只留一片。")


def _quaternion(rotation):
    return Euler(tuple(radians(component) for component in rotation), "XYZ").to_quaternion()


def _rigid_actions(poses, pivot, delta, rotation=None):
    actions = {}
    for pid, evaluation in poses.items():
        base = Vector(evaluation["position"])
        if rotation is None:
            actions[pid] = {"op": "placement_transform", "position": list(base + delta)}
            continue
        source = Euler(tuple(radians(value) for value in evaluation["rotation_deg"]), "XYZ")
        oriented = (rotation @ source.to_quaternion()).to_euler("XYZ", source)
        actions[pid] = {"op": "placement_transform", "position": list(pivot + rotation @ (base - pivot) + delta),
                        "rotation_deg": [degrees(value) for value in oriented]}
    return actions


def _absolute(context, trial, ui):
    poses = _group_poses(context)
    if len(poses) < 2:
        _immediate(context, trial, {"op": "placement_transform", "position": list(ui.position_mm),
                                    "rotation_deg": list(ui.rotation_deg)})
        return
    if pending(context):
        raise ValueError("请先完成或取消当前预览。")
    active_pose = poses[trial.piece]
    position = Vector(active_pose["position"])
    delta = Vector(ui.position_mm) - position
    rotation = _quaternion(ui.rotation_deg) @ _quaternion(active_pose["rotation_deg"]).inverted()
    angle = min(abs(rotation.angle), abs(2 * radians(180) - rotation.angle))
    if angle < 1e-6:
        if delta.length < 1e-6:
            return
        rotation = None
    actions = _rigid_actions(poses, position, delta, rotation)
    if not _preview_group(context, trial, actions, api.view(context.scene)["revision"]):
        raise ValueError(trial.error)
    if not resolve(context, True):
        raise ValueError(trial.error)


def _immediate(context, trial, action, *, begin=True):
    _piece_for_edit(context, trial)
    if pending(context):
        raise ValueError("请先完成或取消当前预览。")
    api.commit(context.scene, _request(context, trial, action, begin=begin), actor="ui")
    trial.new_round = action["op"] == "placement_spread"
    _cancel(context, trial)


def _bend_axis(context, trial):
    ui = context.scene.gpw_place
    if ui.axis_source in {"PAPER_X", "PAPER_Y"}:
        return {"kind": ui.axis_source}
    axis = trial.axis
    if not axis or axis["kind"] != ui.axis_source:
        raise ValueError("请先在右窗取两个点来定义轴方向。")
    axis = deepcopy(axis)
    if axis["kind"] == "WORLD_POINTS":
        axis["shift"] = list(ui.axis_shift_mm)
    return axis


def _bend_preview(context, trial, revision=None):
    ui = context.scene.gpw_place
    trial.axis = _bend_axis(context, trial)
    return _preview(context, trial, {
        "op": "placement_bend", "axis": trial.axis,
        "radius": ui.radius_mm, "direction": -1 if ui.reverse else 1,
    }, revision)


def _begin_pick(context, trial, pick_mode, source=None):
    _group_required_single(context)
    _piece_for_edit(context, trial)
    if pending(context):
        if trial.mode in {"PICK_SURFACE", limb_ui.MODE} or len(_request_ids(trial)) > 1:
            raise ValueError("请先确认或取消当前试摆，再开始取点。")
        _cancel(context, trial)
    ui = context.scene.gpw_place
    if source == "WORLD_POINTS":
        if ui.reference is None:
            raise ValueError("请先选择要参照的网格。")
        ui.show_reference = True
    trial.mode = pick_mode
    if source is not None:
        ui.axis_source = source
    _redraw(context)


def begin_external_pick(context, pick_mode):
    """Give another right-viewport tool a temporary single-piece pick."""
    if not active(context) or workspace.role(context) != "3D" or not pick_mode.startswith("PICK_"):
        raise ValueError("请在三维摆片模式中启动取样。")
    if pending(context):
        raise ValueError("请先完成或取消当前预览。")
    trial = _trial(context)
    if trial is None:
        selection_changed(context)
        trial = _trial(context)
    _begin_pick(context, trial, pick_mode)


def preview_external(context, action, *, next_mode="IDLE"):
    """Preview an external pick using the shared placement confirmation."""
    trial = _trial(context)
    if trial is None or not trial.mode.startswith("PICK_"):
        raise ValueError("三维取样已经结束。")
    trial.mode = next_mode
    return _preview(context, trial, action)


def invalidate_external(context, message):
    trial = _trial(context)
    if trial is None or trial.mode != "PICK_SURFACE":
        return
    trial.valid = False
    trial.preview = trial.request = None
    trial.error = str(message)
    _redraw(context)


def _bend_input_changed(_settings, context):
    trial = _trial(context)
    if (trial is None or not active(context) or trial.syncing
            or trial.mode.startswith("PICK_") or trial.mode.startswith("DRAG_")
            or trial.mode == "ADJUST" or not trial.piece
            or context.scene.gpw_place.page != "BEND" or len(spatial_select.ids(context)) > 1):
        return
    revision = trial.request["expected_revision"] if trial.request else None
    try:
        _bend_preview(context, trial, revision)
    except ValueError as error:
        trial.error = str(error)
        trial.valid = False
        trial.request = trial.preview = None
        _redraw(context)


def _display_changed(_settings, context):
    _redraw(context)


def _reference_visibility_changed(_settings, context):
    trial = _trial(context)
    if trial is not None and not trial.syncing and trial.mode == limb_ui.MODE:
        limb_ui.reference_changed(context, trial)
    if trial is not None and not trial.syncing and trial.mode == "PICK_SURFACE":
        from . import spatial_surface
        spatial_surface.reference_changed(context)
    _redraw(context)


def _reference_changed(_settings, context):
    trial = _trial(context)
    if trial is not None and trial.mode == "PICK_REFERENCE_AXIS":
        trial.points.clear()
        trial.axis_points.clear()
    if trial and not trial.syncing and trial.mode == limb_ui.MODE and _settings.reference:
        _settings.show_reference = True
    _reference_visibility_changed(_settings, context)


class GPW_PlaceUI(bpy.types.PropertyGroup):
    limb_paper_direction: EnumProperty(name="袖口到袖山", items=[
        ("UP", "纸样向上", "+Y"), ("DOWN", "纸样向下", "−Y"),
        ("LEFT", "纸样向左", "−X"), ("RIGHT", "纸样向右", "+X")],
        default="UP", update=limb_ui.option_changed)
    limb_clearance_mm: FloatProperty(name="人台净空 (mm)", min=0., default=8., precision=2,
                                      update=limb_ui.option_changed)
    limb_opening_mm: FloatProperty(name="袖管开口 (mm)", min=0., default=8., precision=2,
                                    update=limb_ui.option_changed)
    limb_roll_deg: FloatProperty(name="环向转角 (°)", default=0., precision=1,
                                  update=limb_ui.option_changed)
    page: EnumProperty(items=[
        ("POSE", "平移／旋转", ""), ("BEND", "预弯", ""), ("RESTORE", "恢复", ""),
    ], default="POSE")
    manip: EnumProperty(items=[
        ("MOVE", "拖动移动", ""), ("ROTATE", "拖动旋转", ""),
    ], default="MOVE")
    position_mm: FloatVectorProperty(name="位置 (mm)", size=3, precision=2, subtype="XYZ")
    rotation_deg: FloatVectorProperty(name="旋转 (°)", size=3, precision=2, subtype="XYZ")
    reference: PointerProperty(name="参考物", type=bpy.types.Object,
                               poll=lambda self, obj: obj.type == "MESH", update=_reference_changed)
    show_reference: BoolProperty(name="显示参考物", update=_reference_visibility_changed)
    avatar_collision_enabled: BoolProperty(
        name="参与碰撞", default=False, update=_display_changed,
        description="将所选参考网格作为布料模拟的静态人台")
    avatar_clearance_mm: FloatProperty(
        name="表面留距 (mm)", default=2., min=.1, max=20., precision=2, update=_display_changed,
        description="布面与人台外表面的毫米留距")
    flat: BoolProperty(name="暂看平片", update=_display_changed)
    axis_source: EnumProperty(name="轴来源", items=[
        ("PAPER_X", "片横轴", ""), ("PAPER_Y", "片竖轴", ""),
        ("PAPER_POINTS", "片上两点", ""), ("WORLD_POINTS", "参考物表面两点", ""),
    ], default="PAPER_Y", update=_bend_input_changed)
    axis_shift_mm: FloatVectorProperty(name="轴心偏移 (mm)", size=3, precision=2, subtype="XYZ",
                                      update=_bend_input_changed)
    radius_mm: FloatProperty(name="半径 (mm)", default=20, min=0.01, precision=2, update=_bend_input_changed)
    reverse: BoolProperty(name="反向卷绕", update=_bend_input_changed)


class GPW_OT_placement_command(bpy.types.Operator):
    bl_idname = "gpw.placement_command"
    bl_label = "三维摆片操作"
    bl_description = '切换三维摆片子工具（移动／旋转／预弯）、翻面或确认提交摆位'

    action: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        from . import live_cloth
        return active(context) and workspace.role(context) == "3D" and live_cloth.state(context.scene) == 'IDLE'

    def execute(self, context):
        trial = _trial(context)
        if trial is None:
            selection_changed(context)
            trial = _trial(context)
        ui = context.scene.gpw_place
        action = self.action
        try:
            if trial.mode == limb_ui.MODE and action not in {"APPLY","CANCEL"}:
                raise ValueError("请先确认或取消沿手臂摆袖。")
            if action in {"SELECT_MOVE", "SELECT_ROTATE", "SELECT_BEND"}:
                if trial.mode == "PICK_SURFACE":
                    raise ValueError("请先确认或取消参考表面上的试摆。")
                if action == "SELECT_BEND":
                    _group_required_single(context)
                    ui.page = "BEND"
                    current = _evaluated(context, trial.piece)
                    if (current and not current.get("bend") and not pending(context)
                            and workspace.is_visible(context, trial.piece, "3D")
                            and not workspace.is_locked(context, trial.piece, "3D")):
                        _bend_preview(context, trial)
                else:
                    ui.page = "POSE"
                    ui.manip = "ROTATE" if action == "SELECT_ROTATE" else "MOVE"
                _redraw(context)
            elif action == "APPLY":
                if not resolve(context, True):
                    return {"CANCELLED"}
            elif action == "CANCEL":
                resolve(context, False)
            elif action == "ABSOLUTE":
                _absolute(context, trial, ui)
            elif action == "PICK_BASE":
                _begin_pick(context, trial, "PICK_BASE")
            elif action == "PICK_PIECE_AXIS":
                _begin_pick(context, trial, "PICK_PIECE_AXIS", "PAPER_POINTS")
            elif action == "PICK_REFERENCE_AXIS":
                _begin_pick(context, trial, "PICK_REFERENCE_AXIS", "WORLD_POINTS")
            elif action == "MOVE_AXIS":
                _group_required_single(context)
                if not trial.axis or trial.axis["kind"] != "WORLD_POINTS":
                    raise ValueError("请先从参考物表面取轴。")
                trial.mode = "MOVE_AXIS"
                _redraw(context)
            elif action == "PREVIEW_BEND":
                _group_required_single(context)
                _bend_preview(context, trial)
            else:
                _group_required_single(context)
                op = {"CLEAR_BEND": "placement_clear_bend", "RESTORE": "placement_restore",
                      "SPREAD": "placement_spread", "FLIP": "placement_flip"}[action]
                _immediate(context, trial, {"op": op}, begin=action in {"CLEAR_BEND", "FLIP"})
        except (ValueError, KeyError) as error:
            trial.error = str(error)
            self.report({"ERROR"}, trial.error)
            _redraw(context)
            return {"CANCELLED"}
        return {"FINISHED"}


class GPW_OT_placement_cancel(bpy.types.Operator):
    bl_idname = "gpw.placement_cancel"
    bl_label = "取消三维试摆"
    bl_description = '取消当前未确认的三维试摆并返回调整前位置（Esc）'

    @classmethod
    def poll(cls, context):
        return active(context) and pending(context) and workspace.role(context) == "3D"

    def execute(self, context):
        resolve(context, False)
        return {"FINISHED"}


def _pixel(event, region):
    return Vector((event.mouse_x - region.x, event.mouse_y - region.y))


def _screen_center(region, view, depth):
    return location_3d_to_region_2d(region, view, depth, default=Vector((0.0, 0.0)))


def _pick_axis_point(context, trial, hit):
    ui = context.scene.gpw_place
    point = hit.paper if trial.mode == "PICK_PIECE_AXIS" else [1000 * value for value in hit.world]
    if point is None:
        return
    if trial.points and (Vector(trial.points[0]) - Vector(point)).length < 0.01:
        trial.error = "两点重合，请在另一处点击。"
        _redraw(context)
        return
    trial.points.append(list(point))
    trial.axis_points.append(tuple(hit.world))
    if len(trial.points) == 2:
        trial.axis = {"kind": ui.axis_source, "points": deepcopy(trial.points)}
        if ui.axis_source == "WORLD_POINTS":
            ui.axis_shift_mm = (0, 0, 0)
        trial.mode = "IDLE"
        trial.points.clear()
        _bend_preview(context, trial)
    else:
        trial.error = ""
        _redraw(context)


def _set_base(context, trial, hit, point_id):
    if hit.paper is None:
        return
    anchor = {"kind": "POINT", "point": point_id} if point_id else {
        "kind": "LOCAL", "xy": list(hit.paper),
    }
    trial.mode = "IDLE"
    _immediate(context, trial, {"op": "placement_anchor", "anchor": anchor})


class _Motion:
    def _start(self, context, event, trial, operation, *, handle=None, keyboard=False,
               keep_axis_preview=False):
        _piece_for_edit(context, trial)
        self.poses = _group_poses(context)
        if operation not in {"MOVE", "ROTATE"}:
            _group_required_single(context)
        evaluation = trial.preview or _evaluated(context, trial.piece)
        cylinder = evaluation.get("cylinder")
        ui = context.scene.gpw_place
        if operation == "MOVE_AXIS" and not cylinder:
            raise ValueError("请先生成预弯预览，再横移圆柱轴心。")
        self.owner = trial
        self.original = deepcopy(trial)
        self.area = context.area.as_pointer()
        self.window = context.window.as_pointer()
        self.start_px = self.last_px = _pixel(event, context.region)
        self.revision = trial.request["expected_revision"] if trial.request else api.view(context.scene)["revision"]
        self.operation = operation
        self.keyboard = keyboard
        self.keep_axis_preview = keep_axis_preview
        self.pose = evaluation
        self.pivot = Vector(evaluation["position"])
        self.shift = Vector(ui.axis_shift_mm)
        self.axis_seed = Vector(handle.axis).normalized() if handle and handle.axis else None
        self.axis_name = next((name for name, axis in transform.WORLD_AXES.items()
                               if self.axis_seed is not None and axis == tuple(self.axis_seed)), "")
        self.axis = self.axis_seed
        default_center = evaluation["position"]
        if operation in {"MOVE_AXIS", "BEND_RADIUS"} and cylinder:
            default_center = cylinder["axis_origin"]
        self.center = Vector(handle.origin) if handle else Vector(default_center) / 1000
        view = context.space_data.region_3d
        self.screen_center = _screen_center(context.region, view, self.center)
        self.origin = region_2d_to_location_3d(context.region, view, self.start_px, self.center)
        self.normal = view.view_rotation @ Vector((0, 0, 1))
        self.initial_radius = cylinder["radius"] if cylinder else float(ui.radius_mm)
        self.original_radius = float(ui.radius_mm)
        self.numeric = ""
        self.select_all = False
        self.modified = False
        trial.mode = "ADJUST" if keyboard else ("DRAG_AXIS" if operation == "MOVE_AXIS" else "DRAG_POSE")
        trial.error = ""
        self._prompt(trial)
        context.window_manager.modal_handler_add(self)
        _redraw(context)
        return {"RUNNING_MODAL"}

    def _prompt(self, trial, value=None):
        label = {"MOVE": "移动", "ROTATE": "旋转", "BEND_RADIUS": "半径", "MOVE_AXIS": "移动轴心"}[self.operation]
        if len(self.poses) > 1:
            label = f"整组{label}（{len(self.poses)} 片）"
        unit = "°" if self.operation == "ROTATE" else " mm"
        axis = f" · {self.axis_name}" if self.axis_name else ""
        if self.numeric:
            text = f"{'R ' if self.operation == 'BEND_RADIUS' else ''}{self.numeric}{unit}"
        elif value is None:
            text = "鼠标或数值"
        elif self.operation == "BEND_RADIUS":
            text = f"R {value:.2f}{unit}"
        else:
            text = f"{value:+.2f}{unit}"
        confirm = "Enter／左键确认" if self.keyboard else "松开左键确认"
        trial.input_text = f"{label}{axis}  {text} · {confirm} · Esc／右键取消"

    def _restore(self, context):
        scene = context.scene
        restore = self.original
        if restore.mode == "MOVE_AXIS":
            restore.mode = "IDLE"
        _trials[scene.as_pointer()] = restore
        restore.syncing = True
        try:
            scene.gpw_place.axis_shift_mm = self.shift
            scene.gpw_place.radius_mm = self.original_radius
        finally:
            restore.syncing = False
        spatial_select.reconcile(context)
        _redraw(context)

    def _update(self, context, trial, pixel):
        view = context.space_data.region_3d
        region = context.region
        ui = context.scene.gpw_place
        self._prompt(trial)
        try:
            number = transform.value_of(self.numeric) if self.numeric else None
            if self.operation == "ROTATE":
                axis = self.axis if self.axis is not None else self.normal
                angle = radians(number) if number is not None else transform.mouse_angle(
                    self.start_px, pixel, self.screen_center, axis, self.normal)
                self._prompt(trial, degrees(angle))
                if abs(angle) < 1e-8:
                    return self._zero_pose(context, trial)
                if len(self.poses) > 1:
                    actions = _rigid_actions(self.poses, self.pivot, Vector((0, 0, 0)), Quaternion(axis, angle))
                    return _preview_group(context, trial, actions, self.revision)
                action = {"op": "placement_transform",
                          "rotation_deg": transform.rotate_pose(self.pose["rotation_deg"], axis, angle)}
                return _preview(context, trial, action, self.revision)
            if self.operation == "BEND_RADIUS":
                radius = number
                if radius is None:
                    if self.axis is not None:
                        delta = transform.axis_motion(region, view, self.start_px, pixel, self.center, self.axis)
                    else:
                        world = region_2d_to_location_3d(region, view, pixel, self.center)
                        delta = (world - self.origin).dot(view.view_rotation @ Vector((1, 0, 0))) * 1000
                    radius = self.initial_radius + delta
                self._prompt(trial, radius)
                if radius < 0.01:
                    raise ValueError("半径须至少为 0.01 mm。")
                trial.syncing = True
                try:
                    ui.radius_mm = radius
                finally:
                    trial.syncing = False
                return _bend_preview(context, trial, self.revision)
            world = region_2d_to_location_3d(region, view, pixel, self.center)
            motion = (world - self.origin) * 1000
            if self.operation == "MOVE_AXIS":
                axis = Vector(self.pose["cylinder"]["axis_direction"]).normalized()
                offset = motion - motion.dot(axis) * axis
                self._prompt(trial, offset.length)
                trial.syncing = True
                try:
                    ui.axis_shift_mm = self.shift + offset
                finally:
                    trial.syncing = False
                return _bend_preview(context, trial, self.revision)
            if self.axis is not None:
                distance = number if number is not None else transform.axis_motion(
                    region, view, self.start_px, pixel, self.center, self.axis)
                motion = self.axis * distance
            elif number is not None:
                direction = motion.normalized() if motion.length > 0.01 else view.view_rotation @ Vector((1, 0, 0))
                motion = direction * number
            self._prompt(trial, motion.dot(self.axis) if self.axis is not None else motion.length)
            if motion.length < 1e-6:
                return self._zero_pose(context, trial)
            if len(self.poses) > 1:
                actions = _rigid_actions(self.poses, self.pivot, motion)
                return _preview_group(context, trial, actions, self.revision)
            action = {"op": "placement_transform", "position": list(Vector(self.pose["position"]) + motion)}
            return _preview(context, trial, action, self.revision)
        except (KeyError, ValueError) as error:
            trial.error = str(error)
            trial.valid = False
            _redraw(context)
            return False

    def _zero_pose(self, context, trial):
        trial.request, trial.preview, trial.error = None, None, ""
        trial.group_preview.clear()
        trial.valid = True
        _redraw(context)
        return True

    def _inside_start_view(self, context, event):
        from . import placement_handles

        if context.screen is None or context.window is None or context.window.as_pointer() != self.window:
            return False
        area = next((area for area in context.screen.areas if area.as_pointer() == self.area), None)
        if area is None or area.type != "VIEW_3D":
            return False
        region = next((region for region in area.regions if region.type == "WINDOW"), None)
        if region is None:
            return False
        pixel = _pixel(event, region)
        return placement_handles.visible_area(region, area)(pixel)

    def modal(self, context, event):
        trial = _trial(context)
        if trial is not self.owner or not active(context) or trial.mode not in {"ADJUST", "DRAG_POSE", "DRAG_AXIS"}:
            return {"CANCELLED"}
        inside = self._inside_start_view(context, event)
        if event.value == "PRESS" and (event.type == "ESC" or (inside and event.type == "RIGHTMOUSE")):
            self._restore(context)
            return {"CANCELLED"}
        confirms = (event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS"
                    and not (event.ctrl or event.alt or event.oskey)) or (
            event.type == "LEFTMOUSE" and event.value == ("PRESS" if self.keyboard else "RELEASE")
            and (not self.keyboard or not (event.ctrl or event.alt or event.oskey)))
        if confirms:
            if not inside:
                if not self.keyboard and event.type == "LEFTMOUSE":
                    self._restore(context)
                    return {"CANCELLED"}
                return {"PASS_THROUGH"}
            if not self.modified:
                if self.keyboard and self.operation == "BEND_RADIUS":
                    self._update(context, trial, self.last_px)
                else:
                    trial.mode = "IDLE"
                    trial.input_text = ""
                    _redraw(context)
                    return {"FINISHED"}
            if not trial.valid:
                if not self.keyboard and event.type == "LEFTMOUSE" and event.value == "RELEASE":
                    trial.mode = "IDLE"
                    trial.input_text = ""
                    _redraw(context)
                    return {"FINISHED"}
                return {"RUNNING_MODAL"}
            if trial.request is None:
                trial.mode = "IDLE"
                trial.input_text = ""
                _redraw(context)
                return {"FINISHED"}
            if self.keep_axis_preview:
                trial.mode = "IDLE"
                trial.input_text = ""
                _redraw(context)
                return {"FINISHED"}
            return {"FINISHED"} if resolve(context, True) else {"RUNNING_MODAL"}
        if not inside or context.area is None or context.area.as_pointer() != self.area or context.region is None:
            return {"PASS_THROUGH"}
        if event.type == "MOUSEMOVE":
            observe_pointer(context, event)
            self.last_px = _pixel(event, context.region)
            if self.numeric or (not self.modified and (self.last_px - self.start_px).length < 2):
                return {"RUNNING_MODAL"}
        elif event.value == "PRESS":
            if event.ctrl and event.type == "A":
                self.select_all = True
                return {"RUNNING_MODAL"}
            if self.operation in {"MOVE", "ROTATE"} and event.type in transform.WORLD_AXES and not (
                event.ctrl or event.alt or event.oskey
            ):
                self.axis_name = "" if self.axis_name == event.type else event.type
                self.axis = Vector(transform.WORLD_AXES[self.axis_name]) if self.axis_name else None
            else:
                typed = transform.typed_number(event, self.numeric, self.select_all)
                if typed is None:
                    return {"PASS_THROUGH"}
                self.numeric = typed
                self.select_all = False
        else:
            return {"PASS_THROUGH"}
        self.modified = True
        self._update(context, trial, self.last_px)
        return {"RUNNING_MODAL"}


class GPW_OT_placement_adjust(_Motion, bpy.types.Operator):
    bl_idname = "gpw.placement_adjust"
    bl_label = "调节三维摆位"
    bl_description = '按毫米与角度数值精确调节当前裁片的三维位置、旋转与预弯半径'

    action: EnumProperty(items=[("MOVE", "移动", ""), ("ROTATE", "旋转", ""),
                                ("BEND_RADIUS", "预弯半径", "")], options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return GPW_OT_place_pointer.poll(context)

    def invoke(self, context, event):
        trial = _trial(context)
        if trial is None:
            selection_changed(context)
            trial = _trial(context)
        try:
            if trial.mode != "IDLE" or (trial.request is not None and self.action != "BEND_RADIUS"):
                raise ValueError("请先处理当前试摆。")
            ui = context.scene.gpw_place
            if self.action == "BEND_RADIUS":
                _group_required_single(context)
                _bend_axis(context, trial)
                ui.page = "BEND"
            else:
                ui.page = "POSE"
                ui.manip = self.action
            return self._start(context, event, trial, self.action, keyboard=True)
        except ValueError as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}


class GPW_OT_place_pointer(_Motion, bpy.types.Operator):
    bl_idname = "gpw.place_pointer"
    bl_label = "三维裁片鼠标操作"
    bl_description = '在三维视口中用鼠标拖动坐标轴、旋转环或预弯手柄摆正裁片'

    @classmethod
    def poll(cls, context):
        from . import live_cloth
        return (active(context) and workspace.role(context) == "3D"
                and context.region is not None and context.region.type == "WINDOW"
                and live_cloth.state(context.scene) == 'IDLE')

    def invoke(self, context, event):
        from . import placement_view

        trial = _trial(context)
        if trial is None:
            selection_changed(context)
            trial = _trial(context)
        region = context.region
        view = context.space_data.region_3d
        pixel = _pixel(event, region)
        ui = context.scene.gpw_place
        if trial.mode == limb_ui.MODE:
            return limb_ui.click(context, event, trial)
        try:
            evaluation = trial.preview or _evaluated(context, trial.piece)
            if event.alt and trial.mode == "IDLE":
                preview = (trial.piece, evaluation, ui.flat) if trial.piece else None
                pieces = [hit.piece_id for hit in placement_view.pick_pieces(context, region, view, pixel, preview=preview)]
                if not pieces:
                    return {"PASS_THROUGH"}
                index = (pieces.index(trial.piece) + 1) % len(pieces) if trial.piece in pieces else 0
                picked = pieces[index]
                group = spatial_select.ids(context)
                if picked in group and not pending(context):
                    spatial_select.set_ids(context, group, active=picked)
                else:
                    workspace.request_selection(context, picked)
                return {"FINISHED"}
            if trial.mode in {"PICK_BASE", "PICK_PIECE_AXIS", "PICK_REFERENCE_AXIS"}:
                candidate = placement_view.pick_candidate(
                    context, region, view, pixel, mode=trial.mode, piece_id=trial.piece,
                    evaluation=evaluation, flat=ui.flat,
                    reference_name=ui.reference.name if ui.reference else None,
                )
                if candidate is None:
                    trial.error = ("没有点到指定参考物的表面。" if trial.mode == "PICK_REFERENCE_AXIS"
                                   else "请点在当前裁片表面。")
                    _redraw(context)
                elif trial.mode == "PICK_BASE":
                    _set_base(context, trial, candidate.hit, candidate.point_id)
                else:
                    _pick_axis_point(context, trial, candidate.hit)
                return {"FINISHED"}

            if trial.mode == "MOVE_AXIS":
                return self._start(context, event, trial, "MOVE_AXIS", keep_axis_preview=True)
            handle = placement_view.pick_handle(context, region, view, pixel, evaluation,
                                                manip=ui.manip, mode=trial.mode,
                                                tab="TRANSFORM" if ui.page == "POSE" else ui.page)
            if handle is not None:
                operation = {"MOVE_AXIS": "MOVE", "MOVE_FREE": "MOVE", "ROTATE_AXIS": "ROTATE",
                             "ROTATE_VIEW": "ROTATE", "BEND_RADIUS": "BEND_RADIUS",
                             "BEND_AXIS": "MOVE_AXIS"}[handle.kind]
                if not pending(context) or operation in {"BEND_RADIUS", "MOVE_AXIS"}:
                    return self._start(context, event, trial, operation, handle=handle)
                return {"FINISHED"}
            preview = (trial.piece, evaluation, ui.flat) if trial.piece else None
            hits = placement_view.pick_pieces(context, region, view, pixel, preview=preview)
            if not hits:
                return {"PASS_THROUGH"}
            hit = hits[0]
            if hit.piece_id != trial.piece and hit.piece_id not in spatial_select.ids(context):
                if not workspace.request_selection(context, hit.piece_id):
                    return {"FINISHED"}
                trial = _trial(context)
            if pending(context) or ui.page != "POSE":
                return {"FINISHED"}
            return self._start(context, event, trial, ui.manip)
        except (KeyError, ValueError) as error:
            trial.error = str(error)
            self.report({"ERROR"}, trial.error)
            _redraw(context)
            return {"CANCELLED"}

def begin_interaction(context, event):
    if active(context) and GPW_OT_place_pointer.poll(context):
        trial = _trial(context)
        if trial is not None and trial.mode == limb_ui.MODE:
            return limb_ui.click(context, event, trial)
        return bpy.ops.gpw.place_pointer("INVOKE_DEFAULT")
    return None


def _button(layout, action, label, icon="NONE"):
    layout.operator("gpw.placement_command", text=label, icon=icon).action = action


_PROMPTS = {
    "PICK_BASE": "点选当前裁片的基点。",
    "PICK_PIECE_AXIS": "在当前裁片点两点。",
    "PICK_REFERENCE_AXIS": "在指定参考物表面点两点。",
    "MOVE_AXIS": "在右窗拖动轴心，方向保持不变。",
}


def draw_panel(layout, context):
    from . import live_cloth, joint_arrangement_ui
    if live_cloth.state(context.scene) != 'IDLE':
        layout.label(text="在右窗还原摆位后可继续摆片。", icon='INFO')
        return
    ui = context.scene.gpw_place
    joint_arrangement_ui.draw(layout, context)
    trial = _trial(context)
    if trial is None:
        return
    piece = api.view(context.scene)["pieces"].get(trial.piece)
    if piece is None:
        layout.label(text="先在右窗点一张裁片。")
        return
    if trial.mode == limb_ui.MODE:
        limb_ui.panel(layout, context, trial)
        return
    if len(spatial_select.ids(context)) == 1:
        layout.operator("gpw.limb_arrange", text="沿手臂摆袖").action="START"
    evaluation = trial.preview or _evaluated(context, trial.piece)
    selected = _request_ids(trial) if len(_request_ids(trial)) > 1 else spatial_select.ids(context)
    grouped = len(selected) > 1
    if grouped:
        layout.label(text=f"已选 {len(selected)} 片 · 以「{piece['name']}」基点旋转", icon="PIVOT_ACTIVE")
    if evaluation.get("status") == "FROZEN":
        layout.label(text=(evaluation.get("warning") or "摆位已冻结，请复核基点或预弯轴。")[:64], icon="ERROR")
    if trial.error:
        layout.label(text=trial.error[:64], icon="ERROR")
    if trial.input_text:
        layout.label(text=trial.input_text[:64], icon="KEYINGSET")
    prompt = _PROMPTS.get(trial.mode)
    if prompt:
        layout.label(text=prompt, icon="EYEDROPPER")
        if trial.mode in {"PICK_PIECE_AXIS", "PICK_REFERENCE_AXIS"}:
            layout.label(text=f"已取 {len(trial.points)} / 2 点")
    if not grouped:
        layout.prop(ui, "page", expand=True)
    if ui.page == "POSE" or grouped:
        layout.prop(ui, "manip", expand=True)
        cols = layout.column(align=True)
        cols.prop(ui, "position_mm")
        cols.prop(ui, "rotation_deg")
        _button(layout, "ABSOLUTE", "应用整组数值姿态" if grouped else "应用数值姿态")
        if not grouped:
            _button(layout, "PICK_BASE", "选择／重选片上基点", "EYEDROPPER")
        anchor = evaluation.get("anchor") or {}
        if anchor.get("kind") == "POINT":
            layout.label(text=f"基点 {anchor['point']}")
        elif anchor.get("kind") == "LOCAL":
            x, y = anchor["xy"]
            layout.label(text=f"基点 X {x:.2f} / Y {y:.2f} mm")
        layout.prop(ui, "reference")
        layout.prop(ui, "show_reference")
        if grouped:
            layout.label(text="预弯、翻片与恢复请只选一片。")
    elif ui.page == "BEND":
        layout.prop(ui, "axis_source")
        if ui.axis_source == "WORLD_POINTS":
            layout.prop(ui, "reference")
            layout.prop(ui, "show_reference")
            _button(layout, "PICK_REFERENCE_AXIS", "从参考物表面取轴", "EYEDROPPER")
            if trial.axis and trial.axis["kind"] == "WORLD_POINTS":
                layout.prop(ui, "axis_shift_mm")
                _button(layout, "MOVE_AXIS", "拖动圆柱轴心")
        elif ui.axis_source == "PAPER_POINTS":
            _button(layout, "PICK_PIECE_AXIS", "从片上取两点", "EYEDROPPER")
        row = layout.row(align=True)
        row.prop(ui, "radius_mm")
        row.prop(ui, "reverse")
        _button(layout, "PREVIEW_BEND", "更新预弯预览")
        cylinder = evaluation.get("cylinder")
        if cylinder:
            layout.label(text=f"R {cylinder['radius']:.2f} mm  ·  卷角 {abs(cylinder['angle_deg']):.2f}°")
            direction = "反向卷绕" if cylinder["direction"] < 0 else "正向卷绕"
            faces = "  ·  青色正面／棕色反面" if evaluation["status"] == "OK" else ""
            layout.label(text=direction + faces)
    else:
        _button(layout, "CLEAR_BEND", "清除预弯")
        row = layout.row()
        row.enabled = evaluation.get("round_start") is not None
        _button(row, "RESTORE", "恢复本轮起点")
        _button(layout, "SPREAD", "按二维位置摊回所选")
    if not grouped:
        layout.prop(ui, "flat")
    if pending(context):
        selectable = all(workspace.is_visible(context, pid, "3D") and not workspace.is_locked(context, pid, "3D")
                         for pid in _request_ids(trial))
        if grouped and not selectable:
            layout.label(text="整组有裁片隐藏或锁定，请先恢复。", icon="ERROR")
        row = layout.row(align=True)
        apply = row.row(align=True)
        apply.enabled = trial.valid and selectable
        _button(apply, "APPLY", "确认试摆", "CHECKMARK")
        _button(row, "CANCEL", "取消", "X")


def export_pending(scene):
    trial = _trials.get(scene.as_pointer())
    if trial is None or (trial.request is None and trial.mode in {"IDLE", "DRAG_POSE", "DRAG_AXIS", "ADJUST"}):
        return None
    ui = scene.gpw_place
    recovery = {
        "piece": trial.piece, "mode": trial.mode, "points": trial.points,
        "axis_points": trial.axis_points, "axis": trial.axis, "request": trial.request,
        "group": list(_request_ids(trial)),
        "new_round": trial.new_round, "signature": api._signature(api.read_source(scene)),
        "fields": {"page": ui.page, "manip": ui.manip, "position_mm": list(ui.position_mm),
                   "rotation_deg": list(ui.rotation_deg), "show_reference": ui.show_reference,
                   "flat": ui.flat, "axis_source": ui.axis_source, "axis_shift_mm": list(ui.axis_shift_mm),
                   "radius_mm": ui.radius_mm, "reverse": ui.reverse},
        "reference": ui.reference.name if ui.reference else None,
    }
    if trial.mode == limb_ui.MODE:
        recovery["limb"] = limb_ui.freeze(scene, trial)
        recovery["request"] = None  # Re-fit from the verified source points after reopening.
    if trial.mode == "PICK_SURFACE":
        from . import spatial_surface
        recovery["surface"] = spatial_surface.export_state(scene)
    return recovery


def restore_pending(context, payload):
    """Rebuild a trial, then let the operator validate it again before committing."""
    from . import placement
    scene = context.scene
    pid = payload.get("piece")
    if (not isinstance(pid, str) or pid not in api.view(scene)["pieces"]
            or payload.get("signature") != api._signature(api.read_source(scene))):
        return False
    request = payload.get("request")
    preview = None
    previews = {}
    error = ""
    group = payload.get("group", [pid])
    if (not isinstance(group, list) or not group or group[-1] != pid
            or any(not isinstance(key, str) or key not in api.view(scene)["pieces"] for key in group)
            or len(set(group)) != len(group)):
        return False
    if request is not None:
        if (not isinstance(request, dict) or set(request) - {"actions", "expected_revision", "expected_signature", "piece_ids"}
                or not isinstance(request.get("actions"), list) or not request["actions"]
                or any(not isinstance(a, dict) or a.get("piece") not in group
                       or a.get("op") not in placement.OPERATIONS for a in request["actions"])
                or {a["piece"] for a in request["actions"]} != set(group)
                or (len(group) > 1 and (request.get("piece_ids") != group or any(
                    a["op"] not in {"placement_begin", "placement_transform"} for a in request["actions"])))):
            return False
        try:
            placements = api.preview(scene, request, actor="ui")["document"]["placements"]
            preview = placements[pid]
            if len(group) > 1:
                previews = {key: placements[key] for key in group}
        except placement.PlacementError as exc:
            if len(group) > 1 or exc.code != "OVERWRAP":
                return False
            error, preview = str(exc), exc.evaluation
        except ValueError:
            return False
    mode = payload.get("mode")
    if mode in {"DRAG_POSE", "DRAG_AXIS", "ADJUST"}:
        mode = "IDLE"
    if mode == limb_ui.MODE and (request is not None or len(group) != 1):
        return False
    picking = mode in {limb_ui.MODE,"PICK_BASE", "PICK_PIECE_AXIS", "PICK_REFERENCE_AXIS", "PICK_SURFACE", "MOVE_AXIS"}
    if not picking and (mode != "IDLE" or request is None):
        return False
    reference = scene.objects.get(payload["reference"]) if isinstance(payload.get("reference"), str) else None
    if mode == limb_ui.MODE and reference != scene.gpw_place.reference:
        return False
    if mode == "PICK_REFERENCE_AXIS" and (reference is None or reference.type != "MESH"):
        return False
    fields = payload.get("fields", {})
    allowed = {"page", "manip", "position_mm", "rotation_deg", "show_reference", "flat",
               "axis_source", "axis_shift_mm", "radius_mm", "reverse"}
    if not isinstance(fields, dict) or set(fields) != allowed:
        return False
    if any(not workspace.is_visible(context, key, "3D") or workspace.is_locked(context, key, "3D") for key in group):
        return False
    spatial_select.set_ids(context, group, active=pid)
    workspace.set_tool(context, "PLACE")
    trial = _trial(context)
    if trial is None:
        # PLACE can be saved in the scene, while its transient Trial cannot.
        selection_changed(context)
        trial = _trial(context)
    ui = scene.gpw_place
    trial.syncing = True
    try:
        for name, value in fields.items():
            setattr(ui, name, value)
        ui.reference = reference
        trial.mode, trial.request, trial.preview, trial.error = mode, request, preview, error
        trial.group_preview = previews
        trial.valid = request is not None and not error
        trial.new_round = bool(payload.get("new_round"))
        trial.points = payload.get("points", [])
        trial.axis_points = payload.get("axis_points", [])
        trial.axis = payload.get("axis")
        if mode == limb_ui.MODE and not limb_ui.recover(context, trial, payload):
            _cancel(context, trial)
            return False
        if mode == "PICK_SURFACE" and payload.get("surface") is not None:
            from . import spatial_surface
            if not spatial_surface.restore_state(scene, payload["surface"]):
                _cancel(context, trial)
                return False
    except (KeyError, TypeError, ValueError):
        _cancel(context, trial)
        return False
    finally:
        trial.syncing = False
    _redraw(context)
    return True


@persistent
def _reset(*_args):
    _trials.clear()


@persistent
def _history(*_args):
    context = bpy.context
    if active(context):
        selection_changed(context)


_CLASSES = [GPW_PlaceUI, GPW_OT_placement_command, GPW_OT_placement_cancel, GPW_OT_place_pointer,
            GPW_OT_placement_adjust, limb_ui.GPW_OT_limb_arrange, limb_ui.GPW_OT_limb_options]


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.gpw_place = PointerProperty(type=GPW_PlaceUI)
    bpy.app.handlers.load_pre.append(_reset)
    bpy.app.handlers.undo_post.append(_history)
    bpy.app.handlers.redo_post.append(_history)


def unregister():
    bpy.app.handlers.load_pre.remove(_reset)
    bpy.app.handlers.undo_post.remove(_history)
    bpy.app.handlers.redo_post.remove(_history)
    _reset()
    del bpy.types.Scene.gpw_place
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
