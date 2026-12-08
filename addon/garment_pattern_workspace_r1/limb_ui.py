"""Transient three-station sleeve placement in the right viewport."""
from copy import deepcopy
from math import cos, sin, tau, isfinite

import bpy
from bpy.props import StringProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

from . import api, body_section, limb_fit, placement_handles, placement_ui as place
from . import placement_view, spatial_inspect, spatial_select, spatial_surface, workspace

MODE = "PICK_LIMB"
STATIONS = ("腕", "肘", "上臂")
OPTIONS = ("paper_direction", "clearance_mm", "opening_mm", "roll_deg")
TEAL = (.25, 1., .88, 1.)
GOLD = (1., .73, .18, 1.)
WARN = (1., .42, .20, 1.)


def fresh():
    return {"picks": [None, None, None], "order": [], "target": 0, "binding": None}


def invalidate(trial, message=""):
    trial.preview = trial.request = None
    trial.valid = False
    trial.error = message


def reference_changed(context, trial):
    trial.limb = fresh()
    invalidate(trial, "人台或显示状态已更改，请从腕部重新取点。")
    place._redraw(context)


def _binding(context):
    ref = spatial_surface._reference(context)
    mesh = body_section._geometry(context.scene, ref, fresh=True)
    return ref, (ref.session_uid, mesh.signature)


def _verify_reference(context, trial):
    try:
        ref, binding = _binding(context)
        if trial.limb["binding"] is not None and trial.limb["binding"] != binding:
            raise ValueError("人台或几何已更改，请重新取三站。")
    except ValueError as exc:
        trial.limb = fresh()
        invalidate(trial, str(exc))
        raise
    trial.limb["binding"] = binding
    return ref


def parameters(ui):
    return {name: getattr(ui, "limb_" + name) for name in OPTIONS}


def _stage(context, trial):
    invalidate(trial)
    if any(p is None for p in trial.limb["picks"]):
        return
    ref = _verify_reference(context, trial)
    piece = place._piece_for_edit(context, trial)
    profile = limb_fit.fit(context.scene, ref, piece, trial.limb["picks"], **parameters(context.scene.gpw_place))
    if not place._preview(context, trial, {"op": "placement_wrap", "profile": profile}):
        raise ValueError(trial.error)


def validate(context, trial):
    _verify_reference(context, trial)
    if tuple(spatial_select.ids(context)) != (trial.piece,):
        invalidate(trial, "所选袖片已更改，请重新试摆。")
        raise ValueError(trial.error)


def option_changed(_settings, context):
    trial = place._trial(context)
    if trial and trial.mode == MODE and not trial.syncing:
        invalidate(trial, "参数已更改，请更新试摆。" if all(trial.limb["picks"]) else "")
        place._redraw(context)


def start(context):
    ids = spatial_select.ids(context)
    if len(ids) != 1:
        raise ValueError("先在右窗单独选中要摆放的袖片。")
    if context.scene.gpw_ui.tool != "PLACE":
        workspace.set_tool(context, "PLACE", open_placement_shelf=False)
        if not place.active(context):
            return
    spatial_inspect.cancel_measure(context)
    place.begin_external_pick(context, MODE)
    trial = place._trial(context)
    trial.limb = fresh()
    settings = context.scene.gpw_place
    settings.flat = False
    if settings.reference:
        settings.show_reference = True
    trial.error = ""
    place._redraw(context)


def _retake(trial, index):
    d = trial.limb
    invalidate(trial)
    d["picks"][index] = None
    d["order"] = [i for i in d["order"] if i != index]
    d["target"] = index


def _store_pick(context, trial, hit):
    d = trial.limb
    index = d["target"]
    if index is None:
        raise ValueError("请先选择要重取的站。")
    d["picks"][index] = [float(x)*1000. for x in hit.world]
    d["order"].append(index)
    d["target"] = next((i for i,p in enumerate(d["picks"]) if p is None), None)
    _stage(context, trial)


def click(context, event, trial):
    if event.type != "LEFTMOUSE" or event.value != "PRESS" or event.alt:
        return {"PASS_THROUGH"}
    pixel = spatial_surface._window_point(context, event)
    if pixel is None:
        return {"PASS_THROUGH"}
    if trial.limb["target"] is None:
        return {"FINISHED"}
    try:
        ref = _verify_reference(context, trial)
        hit = spatial_surface._visible_hit(context, context.region, context.region_data, pixel, ref)
        _store_pick(context, trial, hit)
    except ValueError as exc:
        invalidate(trial, str(exc))
    place._redraw(context)
    return {"FINISHED"}


def recover(context, trial, payload):
    d = payload.get("limb")
    if not isinstance(d, dict):
        return False
    picks, order, target = d.get("picks"), d.get("order"), d.get("target")
    if not isinstance(picks, list) or len(picks) != 3 or not isinstance(order, list):
        return False
    if any(p is not None and (not isinstance(p, list) or len(p)!=3 or
               not all(type(x) in (float,int) and isfinite(x) for x in p)) for p in picks):
        return False
    filled = {i for i,p in enumerate(picks) if p is not None}
    if any(type(i) is not int for i in order) or len(order)!=len(filled) or set(order)!=filled:
        return False
    if (target is None) != (len(filled)==3) or (target is not None and (type(target) is not int or target not in set(range(3))-filled)):
        return False
    options = d.get("options", {})
    if set(options)!=set(OPTIONS) or options["paper_direction"] not in {"UP","DOWN","LEFT","RIGHT"}:
        return False
    if any(type(options[n]) not in (int,float) or not isfinite(options[n]) for n in OPTIONS[1:]):
        return False
    if min(options["clearance_mm"], options["opening_mm"])<0:
        return False
    trial.limb = fresh()
    invalidate(trial)
    for name, value in options.items():
        setattr(context.scene.gpw_place, "limb_"+name, value)
    if filled:
        ref,binding = _binding(context)
        if ref.name != payload.get("reference") or binding[1] != d.get("signature"):
            trial.error = "人台或几何已更改，请重新取三站。"
            return True
        trial.limb["binding"] = binding
    trial.limb.update(picks=deepcopy(picks), order=list(order), target=target)
    if d.get("ready") and len(filled)==3:
        try:
            _stage(context, trial)
        except ValueError as exc:
            invalidate(trial, str(exc))
    return True


def freeze(scene, trial):
    d = trial.limb
    return dict(picks=deepcopy(d["picks"]), order=list(d["order"]), target=d["target"],
                signature=d["binding"][1] if d["binding"] else None,
                options=parameters(scene.gpw_place), ready=trial.valid)


def confirm_label(trial):
    if trial.valid:
        return "确认摆袖"
    if any(point is None for point in trial.limb["picks"]):
        return "待取齐三站"
    return "待有效试摆"


def _buttons(layout, context, trial):
    settings = context.scene.gpw_place
    layout.prop(settings, "reference", text="人台")
    layout.prop(settings, "show_reference", text="显示人台")
    layout.prop(settings, "limb_paper_direction")
    for name in OPTIONS[1:]:
        layout.prop(settings, "limb_"+name)
    row = layout.row(align=True)
    for i,label in enumerate(STATIONS):
        row.operator("gpw.limb_arrange",text=f"重取{label}").action = f"SITE{i}"
    row = layout.row(align=True)
    row.operator("gpw.limb_arrange",text="退一点").action = "BACK"
    row.operator("gpw.limb_arrange",text="更新试摆").action = "PREVIEW"
    row = layout.row(align=True)
    apply = row.row()
    apply.enabled = trial.valid
    apply.operator("gpw.limb_arrange", text=confirm_label(trial), icon="CHECKMARK").action="APPLY"
    row.operator("gpw.limb_arrange",text="取消").action="CANCEL"


def panel(layout, context, trial):
    piece = api.view(context.scene)["pieces"].get(trial.piece, {})
    layout.label(text="沿手臂摆袖 · "+piece.get("name",trial.piece))
    target = trial.limb["target"]
    hint = f"在右窗点 {target + 1} {STATIONS[target]}" if target is not None else "三站已取，可确认或调整参数。"
    status = layout.row(align=True)
    status.alert = bool(trial.error)
    status.label(text=trial.error or hint, icon="ERROR" if trial.error else "INFO")
    _buttons(layout, context, trial)


class GPW_OT_limb_options(bpy.types.Operator):
    bl_idname = "gpw.limb_options"
    bl_label = "摆袖参数与人台"
    bl_description = '设置沿手臂摆袖时的碰撞人台、袖筒离肤留距与环抱微调参数'
    def invoke(self, context, event):
        return context.window_manager.invoke_popup(self, width=328)
    def draw(self, context):
        trial=place._trial(context)
        if trial and trial.mode==MODE:
            panel(self.layout,context,trial)
    def execute(self,context):
        return {"FINISHED"}


class GPW_OT_limb_arrange(bpy.types.Operator):
    bl_idname = "gpw.limb_arrange"
    bl_label = "沿手臂摆袖"
    bl_description = "选单片，在人台表面依次拾取腕、肘、上臂，用三站试摆袖片"
    action: StringProperty(default="START", options={"SKIP_SAVE"})
    @classmethod
    def poll(cls, context):
        from . import live_cloth
        return workspace.role(context)=="3D" and live_cloth.state(context.scene)=="IDLE"
    def execute(self, context):
        try:
            if self.action=="START":
                start(context)
            else:
                trial=place._trial(context)
                if trial is None or trial.mode!=MODE:
                    raise ValueError("请先开始沿手臂摆袖。")
                if self.action in {"APPLY","CANCEL"}:
                    if not place.resolve(context,self.action=="APPLY"):
                        raise ValueError(trial.error)
                elif self.action=="PREVIEW":
                    _stage(context,trial)
                elif self.action=="BACK":
                    if trial.limb["order"]:
                        _retake(trial,trial.limb["order"][-1])
                elif self.action in {"SITE0","SITE1","SITE2"}:
                    _retake(trial,int(self.action[-1]))
                else:
                    raise ValueError("未知摆袖操作。")
        except ValueError as exc:
            trial=place._trial(context)
            if trial and trial.mode==MODE:
                trial.error=str(exc)
            self.report({"WARNING"},str(exc))
            place._redraw(context)
            return {"CANCELLED"}
        place._redraw(context)
        return {"FINISHED"}


def draw(context, region, view, label):
    trial=place._trial(context)
    if not trial or not place.active(context):
        return
    if trial.mode != MODE:
        if trial.mode == "IDLE" and not place.pending(context) and trial.piece and not context.scene.gpw_place.flat:
            doc = api.view(context.scene)
            pose = doc["placements"].get(trial.piece, {})
            if pose.get("wrap") and workspace.is_visible(context, trial.piece, "3D"):
                title = doc["pieces"][trial.piece]["name"]
                label(f"{title} · 已应用沿臂摆位", 12, 106, size=13, color=TEAL, background=True,
                      limit=placement_view.overlay_width(context,region,106))
        return
    d=trial.limb
    clear=placement_handles.visible_area(region,context.area)
    def project(point):
        return location_3d_to_region_2d(region,view,Vector(point)*.001)
    def mark(p,i,color):
        if p is not None and clear(p,8):
            placement_view._screen_ring(p,8,color,2.5)
            label(f"{i+1} {STATIONS[i]}",p.x+11,p.y+7,size=13,color=color,background=True)
    for i,point in enumerate(d["picks"]):
        if point is not None:
            mark(project(point),i,GOLD)
    target=d["target"]
    ref=context.scene.gpw_place.reference
    title=api.view(context.scene)["pieces"].get(trial.piece,{}).get("name",trial.piece)
    hint="请在「人台／参数」中选择并显示人台" if not ref or not context.scene.gpw_place.show_reference else (
         f"点 {target+1} {STATIONS[target]} · 中键绕看／滚轮缩放" if target is not None else
         ("已试摆 · 确认或重取一站" if trial.valid else "可重取一站或更新试摆"))
    label(f"{title} · {hint}",12,106,size=13,color=TEAL,background=True,limit=placement_view.overlay_width(context,region,106))
    if trial.error:
        label(trial.error,12,130,size=12,color=WARN,background=True,limit=placement_view.overlay_width(context,region,130))
    if target is not None and trial.pointer and ref and context.scene.gpw_place.show_reference and clear(trial.pointer,8):
        try:
            hit=spatial_surface._visible_hit(context,region,view,trial.pointer,ref)
            mark(location_3d_to_region_2d(region,view,Vector(hit.world)),target,TEAL)
        except ValueError:
            placement_view._screen_ring(trial.pointer,6,WARN)
    if trial.valid and trial.preview:
        sections=trial.preview["wrap"]["sections"]
        for i in set(min(range(len(sections)),key=lambda j:(Vector(sections[j]["center_mm"])-Vector(p)).length) for p in d["picks"]):
            row=sections[i]
            center=Vector(row["center_mm"]);outer=Vector(row["outer"]);side=Vector(row["normal"]).cross(outer)
            a,b=row["radii_mm"]
            ring=[project(center+a*cos(tau*j/48)*outer+b*sin(tau*j/48)*side) for j in range(48)]
            segments=[(p,q) for p,q in zip(ring,ring[1:]+ring[:1]) if p is not None and q is not None and clear(p,1) and clear(q,1)]
            if segments:
                placement_view._screen_lines(segments,TEAL,1.5)

