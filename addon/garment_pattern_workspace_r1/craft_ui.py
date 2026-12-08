"""Commercial Blender-native UI for Style3D/CLO-grade garment craft controls:
Freeze, Deactivate, Strengthen, Whole/Localized Non-Split Bonding, Pressure, Warp/Weft Shrinkage,
Edge Elastic/Stay-Taping, Seam Fold Angle/Stage, Pin Modes (Temp/Permanent/Avatar), and Cloth-to-Cloth Tacks.
"""
from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from . import api, craft_state, pins, seams, ui_chrome


def _bond_items(_self, _context):
    return [(k, v['label'], '') for k, v in craft_state.BOND_PRESETS.items()]


def _zone_bond_items(_self, _context):
    return [(k, v['label'], '') for k, v in craft_state.BOND_PRESETS.items() if k != 'NONE']


def _active_edge_items(_self, context):
    doc = api.view(context.scene)
    pid = context.scene.gpw_ui.active_id
    piece = doc['pieces'].get(pid)
    if not piece:
        return [('NONE', '（无可用净边）', '')]
    return [(e['id'], f"边 {e['id']}（{e.get('kind', 'LINE')}）", '') for e in piece.get('edges', ())]


def _active_line_items(_self, context):
    doc = api.view(context.scene)
    pid = context.scene.gpw_ui.active_id
    rows = [(k, f"{v.get('name', k)} ({k})", '') for k, v in (doc.get('internal_lines') or {}).items()
            if v.get('piece') == pid]
    return rows or [('NONE', '（当前裁片无片内线）', '')]


def _piece_items(_self, context):
    doc = api.view(context.scene)
    items = [(pid, f"{p['name']} ({pid})", '') for pid, p in sorted(doc['pieces'].items())]
    return items or [('NONE', '（无裁片）', '')]


def _seam_items(_self, context):
    doc = api.view(context.scene)
    items = [(sid, f"{s.get('name', sid)} ({sid})", '') for sid, s in sorted(doc.get('seams', {}).items())]
    return items or [('NONE', '（无配缝）', '')]


class GPW_OT_craft_piece_toggle(bpy.types.Operator):
    bl_idname = 'gpw.craft_piece_toggle'
    bl_label = '裁片装衣状态开关'
    bl_description = '切换当前裁片的冻结、临时硬化或停用状态，或一键全部解除（自动写入工程支持冷重开）'
    action: EnumProperty(items=[
        ('FREEZE', '冻结／解冻所选片', '锁定裁片位置与速度，作为刚性碰撞体供外层叠穿'),
        ('STRENGTHEN', '硬化／恢复所选片', '临时大幅提高挺括度防自纠缠，归位后再一键恢复'),
        ('DEACTIVATE', '停用／激活所选片', '暂停参与当前试衣与关联配缝，方便先穿稳内层再激活外层'),
        ('UNFREEZE_ALL', '全部解冻', '解除全部裁片的冻结状态'),
        ('UNSTRENGTHEN_ALL', '全部取消硬化', '恢复全部裁片的正常面料手感'),
        ('ACTIVATE_ALL', '全部激活', '重新启用全部已停用裁片与关联配缝'),
    ])

    def execute(self, context):
        scene = context.scene
        doc = api.view(scene)
        pid = scene.gpw_ui.active_id
        try:
            if self.action == 'FREEZE':
                if not pid or pid not in doc['pieces']:
                    raise ValueError('请先选择一张裁片。')
                res = api.toggle_freeze(scene, pid, actor='ui')
                is_f = craft_state.piece_state(api.view(scene), pid)['frozen']
                from . import worn_grab
                if worn_grab.active(scene):
                    try:
                        worn_grab.freeze_piece(scene, pid, frozen=is_f)
                    except Exception:
                        pass
                self.report({'INFO'}, f"已{'冻结' if is_f else '解冻'}裁片「{doc['pieces'][pid]['name']}」")
            elif self.action == 'STRENGTHEN':
                if not pid or pid not in doc['pieces']:
                    raise ValueError('请先选择一张裁片。')
                api.toggle_strengthen(scene, pid, actor='ui')
                is_s = craft_state.piece_state(api.view(scene), pid)['strengthened']
                self.report({'INFO'}, f"已{'开启临时硬化' if is_s else '取消临时硬化'}：「{doc['pieces'][pid]['name']}」")
            elif self.action == 'DEACTIVATE':
                if not pid or pid not in doc['pieces']:
                    raise ValueError('请先选择一张裁片。')
                api.toggle_deactivate(scene, pid, actor='ui')
                is_d = craft_state.piece_state(api.view(scene), pid)['deactivated']
                self.report({'INFO'}, f"已{'停用' if is_d else '激活'}裁片「{doc['pieces'][pid]['name']}」")
            elif self.action == 'UNFREEZE_ALL':
                targets = [k for k in doc['pieces'] if craft_state.piece_state(doc, k)['frozen']]
                if targets:
                    api.toggle_freeze(scene, targets, frozen=False, actor='ui')
                self.report({'INFO'}, f'已解冻全部裁片（{len(targets)} 片）')
            elif self.action == 'UNSTRENGTHEN_ALL':
                targets = [k for k in doc['pieces'] if craft_state.piece_state(doc, k)['strengthened']]
                if targets:
                    api.toggle_strengthen(scene, targets, strengthened=False, actor='ui')
                self.report({'INFO'}, f'已取消全部裁片临时硬化（{len(targets)} 片）')
            elif self.action == 'ACTIVATE_ALL':
                targets = [k for k in doc['pieces'] if craft_state.piece_state(doc, k)['deactivated']]
                if targets:
                    api.toggle_deactivate(scene, targets, deactivated=False, actor='ui')
                self.report({'INFO'}, f'已重新激活全部裁片（{len(targets)} 片）')
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class GPW_OT_craft_piece_props(bpy.types.Operator):
    bl_idname = 'gpw.craft_piece_props'
    bl_label = '整片粘合衬、充气压、阶段与密度'
    bl_description = '为当前裁片设置整片粘合衬预设、表里隔离充气压（Pa）、经纬缩烫百分比、分步装衣阶段号与单片独立网格间距'
    bond_preset: EnumProperty(name='整片粘合衬', items=_bond_items)
    pressure_pa: FloatProperty(name='内部充气压 (Pa)', min=-150.0, max=150.0, default=0.0, precision=1)
    shrink_warp_pct: FloatProperty(name='经向缩率 (%)', min=70.0, max=130.0, default=100.0, precision=1)
    shrink_weft_pct: FloatProperty(name='纬向缩率 (%)', min=70.0, max=130.0, default=100.0, precision=1)
    dressing_stage: IntProperty(name='分步装衣阶段 (0=自动)', min=0, max=5, default=0)
    particle_spacing_mm: FloatProperty(name='单片独立粒距 (0=随整衣)', min=0.0, max=25.0, default=0.0, precision=1)
    apply_all: BoolProperty(name='同步应用至全部裁片', default=False)

    def invoke(self, context, _event):
        doc = api.view(context.scene)
        pid = context.scene.gpw_ui.active_id
        if not pid or pid not in doc['pieces']:
            self.report({'WARNING'}, '请先选择一张裁片。')
            return {'CANCELLED'}
        st = craft_state.piece_state(doc, pid)
        self.bond_preset = st['bond_preset']
        self.pressure_pa = st['pressure_pa']
        self.shrink_warp_pct = st['shrink_warp_pct']
        self.shrink_weft_pct = st['shrink_weft_pct']
        self.dressing_stage = int(st.get('dressing_stage', 0))
        sp = st.get('particle_spacing_mm')
        self.particle_spacing_mm = float(sp) if sp is not None else 0.0
        self.apply_all = False
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, _context):
        layout = self.layout
        layout.prop(self, 'bond_preset')
        layout.prop(self, 'pressure_pa')
        row = layout.row(align=True)
        row.prop(self, 'shrink_warp_pct')
        row.prop(self, 'shrink_weft_pct')
        row2 = layout.row(align=True)
        row2.prop(self, 'dressing_stage')
        row2.prop(self, 'particle_spacing_mm')
        layout.prop(self, 'apply_all')

    def execute(self, context):
        scene = context.scene
        doc = api.view(scene)
        pid = scene.gpw_ui.active_id
        targets = sorted(doc['pieces']) if self.apply_all else [pid]
        sp_val = None if self.particle_spacing_mm < 3.5 else float(self.particle_spacing_mm)
        patch = dict(
            bond_preset=self.bond_preset,
            pressure_pa=float(self.pressure_pa),
            shrink_warp_pct=float(self.shrink_warp_pct),
            shrink_weft_pct=float(self.shrink_weft_pct),
            dressing_stage=int(self.dressing_stage),
            particle_spacing_mm=sp_val,
        )
        try:
            api.set_piece_states(scene, {k: patch for k in targets}, actor='ui')
            if sp_val is not None:
                api.set_piece_spacings(scene, {k: sp_val for k in targets}, preserve_shape=True, actor='ui')
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f'已更新 {len(targets)} 片裁片的粘合衬／缩率／阶段与密度参数')
        return {'FINISHED'}


class GPW_OT_bonding_zone_add(bpy.types.Operator):
    bl_idname = 'gpw.bonding_zone_add'
    bl_label = '新增免切分局部贴衬区'
    bl_description = '在不切开裁片的前提下，沿净边或片内线添加局部粘合衬带（例如一体门襟衬、领口衬条、口袋补强）'
    name: StringProperty(name='衬区名称', default='门襟局部衬')
    kind: EnumProperty(name='贴衬范围方式', items=[
        ('EDGE_STRIP', '沿净边向内衬条', '沿选定净边向裁片内部延伸指定毫米宽度的衬条'),
        ('INTERNAL_STRIP', '沿片内线双向衬带', '沿选定片内线左右对称铺设指定毫米宽度的衬带'),
    ], default='EDGE_STRIP')
    preset: EnumProperty(name='粘合衬硬度', items=_zone_bond_items)
    edge_id: EnumProperty(name='目标净边', items=_active_edge_items)
    line_id: EnumProperty(name='目标片内线', items=_active_line_items)
    width_mm: FloatProperty(name='衬带宽度 (mm)', min=2.0, max=200.0, default=30.0, precision=1)
    start_fraction: FloatProperty(name='起点比例', min=0.0, max=0.99, default=0.0, precision=2)
    end_fraction: FloatProperty(name='终点比例', min=0.01, max=1.0, default=1.0, precision=2)

    def invoke(self, context, _event):
        doc = api.view(context.scene)
        pid = context.scene.gpw_ui.active_id
        if not pid or pid not in doc['pieces']:
            self.report({'WARNING'}, '请先选择要加局部粘合衬的裁片。')
            return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self, width=340)

    def draw(self, _context):
        layout = self.layout
        layout.prop(self, 'name')
        layout.prop(self, 'kind')
        layout.prop(self, 'preset')
        if self.kind == 'EDGE_STRIP':
            layout.prop(self, 'edge_id')
            row = layout.row(align=True)
            row.prop(self, 'start_fraction')
            row.prop(self, 'end_fraction')
        else:
            layout.prop(self, 'line_id')
        layout.prop(self, 'width_mm')

    def execute(self, context):
        scene = context.scene
        pid = scene.gpw_ui.active_id
        rec = dict(
            name=self.name or '局部衬区',
            piece=pid,
            kind=self.kind,
            preset=self.preset,
            width_mm=float(self.width_mm),
            enabled=True,
        )
        if self.kind == 'EDGE_STRIP':
            if self.edge_id == 'NONE':
                self.report({'WARNING'}, '当前裁片没有可用净边。')
                return {'CANCELLED'}
            rec.update(edge_id=self.edge_id, start_fraction=float(self.start_fraction), end_fraction=float(self.end_fraction))
        else:
            if self.line_id == 'NONE':
                self.report({'WARNING'}, '当前裁片尚未绘制片内线。')
                return {'CANCELLED'}
            rec['line_id'] = self.line_id
        try:
            api.put_bonding_zone(scene, rec, actor='ui')
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"已添加局部贴衬区「{rec['name']}」")
        return {'FINISHED'}


class GPW_OT_bonding_zone_remove(bpy.types.Operator):
    bl_idname = 'gpw.bonding_zone_remove'
    bl_label = '删除局部贴衬区'
    bl_description = '移除指定的免切分局部粘合衬区'
    zone_id: StringProperty()

    def execute(self, context):
        try:
            api.remove_bonding_zone(context.scene, self.zone_id, actor='ui')
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class GPW_OT_edge_craft_add(bpy.types.Operator):
    bl_idname = 'gpw.edge_craft_add'
    bl_label = '新增边线橡筋／抽褶／牵条'
    bl_description = '为选定净边或片内线添加橡筋收缩、抽褶收量或止口牵条防拉长工艺'
    name: StringProperty(name='工艺名称', default='橡筋收口')
    target_kind: EnumProperty(name='目标类型', items=[
        ('EDGE', '净边', '作用于裁片外轮廓净边'),
        ('INTERNAL_LINE', '片内线', '作用于裁片内部结构线'),
    ], default='EDGE')
    edge_id: EnumProperty(name='目标净边', items=_active_edge_items)
    line_id: EnumProperty(name='目标片内线', items=_active_line_items)
    elastic_ratio: FloatProperty(name='收缩比率 (1.0=原长)', min=0.35, max=1.25, default=0.80, precision=2)
    elastic_stiffness: FloatProperty(name='橡筋刚度', min=5.0, max=1000.0, default=140.0, precision=1)
    taping: BoolProperty(name='止口牵条防拉长', default=False)

    def invoke(self, context, _event):
        doc = api.view(context.scene)
        pid = context.scene.gpw_ui.active_id
        if not pid or pid not in doc['pieces']:
            self.report({'WARNING'}, '请先选择一张裁片。')
            return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self, width=340)

    def draw(self, _context):
        layout = self.layout
        layout.prop(self, 'name')
        layout.prop(self, 'target_kind')
        layout.prop(self, 'edge_id' if self.target_kind == 'EDGE' else 'line_id')
        layout.prop(self, 'elastic_ratio')
        layout.prop(self, 'elastic_stiffness')
        layout.prop(self, 'taping')

    def execute(self, context):
        scene = context.scene
        pid = scene.gpw_ui.active_id
        rec = dict(
            name=self.name or '边线工艺',
            piece=pid,
            target_kind=self.target_kind,
            elastic_ratio=float(self.elastic_ratio),
            elastic_stiffness=float(self.elastic_stiffness),
            taping=bool(self.taping),
            enabled=True,
        )
        if self.target_kind == 'EDGE':
            if self.edge_id == 'NONE':
                self.report({'WARNING'}, '当前裁片没有可用净边。')
                return {'CANCELLED'}
            rec['edge_id'] = self.edge_id
        else:
            if self.line_id == 'NONE':
                self.report({'WARNING'}, '当前裁片没有片内线。')
                return {'CANCELLED'}
            rec['line_id'] = self.line_id
        try:
            api.put_edge_craft(scene, rec, actor='ui')
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"已添加边线工艺「{rec['name']}」")
        return {'FINISHED'}


class GPW_OT_edge_craft_remove(bpy.types.Operator):
    bl_idname = 'gpw.edge_craft_remove'
    bl_label = '删除边线工艺'
    bl_description = '移除指定的边线橡筋收缩或牵条工艺'
    craft_id: StringProperty()

    def execute(self, context):
        try:
            api.remove_edge_craft(context.scene, self.craft_id, actor='ui')
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class GPW_OT_seam_craft_edit(bpy.types.Operator):
    bl_idname = 'gpw.seam_craft_edit'
    bl_label = '设置缝线折角、牵条与分段'
    bl_description = '为指定配缝设置跨缝翻折角（如翻领 45°）、止口牵条防拉长及分段启缝阶段号'
    seam_id: EnumProperty(name='目标配缝', items=_seam_items)
    fold_angle_deg: FloatProperty(name='缝线翻折角 (°)', min=0.0, max=360.0, default=180.0, precision=1)
    fold_strength: FloatProperty(name='折角强度 (0=平缝)', min=0.0, max=2.5, default=0.0, precision=2)
    taping: BoolProperty(name='缝线止口牵条防拉长', default=False)
    stage: IntProperty(name='分段启缝阶段 (0=立即)', min=0, max=5, default=0)

    def invoke(self, context, _event):
        doc = api.view(context.scene)
        if not doc.get('seams'):
            self.report({'WARNING'}, '当前场景尚无配缝。')
            return {'CANCELLED'}
        sid = self.seam_id if self.seam_id in doc['seams'] else sorted(doc['seams'])[0]
        self.seam_id = sid
        s = doc['seams'][sid]
        self.fold_angle_deg = float(s.get('fold_angle_deg', 180.0))
        self.fold_strength = float(s.get('fold_strength', 0.0))
        self.taping = bool(s.get('taping', False))
        self.stage = int(s.get('stage', 0))
        return context.window_manager.invoke_props_dialog(self, width=340)

    def draw(self, _context):
        layout = self.layout
        layout.prop(self, 'seam_id')
        layout.prop(self, 'fold_angle_deg')
        layout.prop(self, 'fold_strength')
        layout.prop(self, 'taping')
        layout.prop(self, 'stage')

    def execute(self, context):
        scene = context.scene
        doc = api.view(scene)
        if self.seam_id not in doc.get('seams', {}):
            self.report({'WARNING'}, '找不到所选配缝。')
            return {'CANCELLED'}
        try:
            seams.put(
                scene,
                dict(
                    id=self.seam_id,
                    fold_angle_deg=float(self.fold_angle_deg),
                    fold_strength=float(self.fold_strength),
                    taping=bool(self.taping),
                    stage=int(self.stage),
                ),
                actor='ui',
            )
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f'已更新配缝「{self.seam_id}」的折角／牵条／分段设置')
        return {'FINISHED'}


class GPW_OT_tack_add(bpy.types.Operator):
    bl_idname = 'gpw.tack_add'
    bl_label = '新增布对布暗针'
    bl_description = '在两张裁片指定毫米坐标之间加一颗可逆的布对布暗针（用于固定偏襟搭袢、防止表里错位）'
    name: StringProperty(name='暗针名称', default='布对布暗针')
    piece_a: EnumProperty(name='甲片', items=_piece_items)
    ax_mm: FloatProperty(name='甲片 X (mm)', default=0.0, precision=1)
    ay_mm: FloatProperty(name='甲片 Y (mm)', default=0.0, precision=1)
    piece_b: EnumProperty(name='乙片', items=_piece_items)
    bx_mm: FloatProperty(name='乙片 X (mm)', default=0.0, precision=1)
    by_mm: FloatProperty(name='乙片 Y (mm)', default=0.0, precision=1)
    rest_mm: FloatProperty(name='层间净距 (mm)', min=0.0, max=50.0, default=2.0, precision=1)
    stiffness: FloatProperty(name='暗针刚度', min=10.0, max=1500.0, default=220.0, precision=1)

    def invoke(self, context, _event):
        doc = api.view(context.scene)
        if not doc['pieces']:
            self.report({'WARNING'}, '当前场景无裁片。')
            return {'CANCELLED'}
        ids = sorted(doc['pieces'])
        self.piece_a = context.scene.gpw_ui.active_id if context.scene.gpw_ui.active_id in doc['pieces'] else ids[0]
        self.piece_b = ids[1] if len(ids) > 1 and ids[1] != self.piece_a else ids[0]
        for pid, ax_attr, ay_attr in ((self.piece_a, 'ax_mm', 'ay_mm'), (self.piece_b, 'bx_mm', 'by_mm')):
            pts = doc['pieces'][pid]['points']
            setattr(self, ax_attr, sum(p['x'] for p in pts) / len(pts))
            setattr(self, ay_attr, sum(p['y'] for p in pts) / len(pts))
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, _context):
        layout = self.layout
        layout.prop(self, 'name')
        layout.prop(self, 'piece_a')
        r1 = layout.row(align=True)
        r1.prop(self, 'ax_mm')
        r1.prop(self, 'ay_mm')
        layout.prop(self, 'piece_b')
        r2 = layout.row(align=True)
        r2.prop(self, 'bx_mm')
        r2.prop(self, 'by_mm')
        r3 = layout.row(align=True)
        r3.prop(self, 'rest_mm')
        r3.prop(self, 'stiffness')

    def execute(self, context):
        try:
            api.put_tack(
                context.scene,
                dict(
                    name=self.name or '暗针',
                    a=dict(piece=self.piece_a, xy=[float(self.ax_mm), float(self.ay_mm)]),
                    b=dict(piece=self.piece_b, xy=[float(self.bx_mm), float(self.by_mm)]),
                    rest_mm=float(self.rest_mm),
                    stiffness=float(self.stiffness),
                    enabled=True,
                ),
                actor='ui',
            )
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f'已添加布对布暗针「{self.name}」')
        return {'FINISHED'}


class GPW_OT_tack_remove(bpy.types.Operator):
    bl_idname = 'gpw.tack_remove'
    bl_label = '删除布对布暗针'
    bl_description = '移除指定的布对布暗针'
    tack_id: StringProperty()

    def execute(self, context):
        try:
            api.remove_tack(context.scene, self.tack_id, actor='ui')
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class GPW_OT_pin_mode_set(bpy.types.Operator):
    bl_idname = 'gpw.pin_mode_set'
    bl_label = '切换定针类型'
    bl_description = '在装配临时针、永久世界定针与随人台运动定针之间切换'
    pin_id: StringProperty()
    mode: EnumProperty(items=[
        ('TEMP', '临时针', '装配稳态后自动释放'),
        ('PERMANENT', '永久针', '全程保持世界坐标锁定'),
        ('AVATAR', '随体针', '绑定至最近人台表面随动作移动'),
    ])

    def execute(self, context):
        try:
            pins.set_mode(context.scene, self.pin_id, self.mode, actor='ui')
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class GPW_OT_audit_preflight(bpy.types.Operator):
    bl_idname = 'gpw.audit_preflight'
    bl_label = '模拟前三合一体检'
    bl_description = '模拟前一键检查二维缝长匹配、三维 8 字扭结缝以及里布与表布袖山尺寸嵌套，并给出红黄绿灯提示'

    def execute(self, context):
        import json
        scene = context.scene
        try:
            report = api.audit_garment_preflight(scene)
            scene['gpw_preflight_last'] = json.dumps(dict(
                status=report['status'],
                error_count=report['error_count'],
                warning_count=report['warning_count'],
                twisted_count=sum(1 for x in report['seam_twist_issues'] if x.get('kind') == 'TWISTED'),
                summary=report['summary'],
            ), ensure_ascii=False)
            lvl = {'PASS': 'INFO', 'WARN': 'WARNING', 'FAIL': 'ERROR'}.get(report['status'], 'INFO')
            self.report({lvl}, report['summary'])
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class GPW_OT_fix_twisted_seams(bpy.types.Operator):
    bl_idname = 'gpw.fix_twisted_seams'
    bl_label = '一键反转三维扭结缝'
    bl_description = '自动将模拟前体检标出的三维 8 字扭结配缝乙岸缝向反转，消除袖口与肩缝扭绞'

    def execute(self, context):
        import json
        scene = context.scene
        try:
            res = api.fix_twisted_seams(scene, actor='ui')
            after = res['after']
            scene['gpw_preflight_last'] = json.dumps(dict(
                status=after['status'],
                error_count=after['error_count'],
                warning_count=after['warning_count'],
                twisted_count=res['remaining_twisted'],
                summary=after['summary'],
            ), ensure_ascii=False)
            self.report({'INFO'}, f"已反转 {len(res['fixed_seams'])} 条扭结缝，剩余扭结 {res['remaining_twisted']} 条")
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class GPW_OT_run_staged_dressing(bpy.types.Operator):
    bl_idname = 'gpw.run_staged_dressing'
    bl_label = '由内向外分步冻结装衣'
    bl_description = '按装衣阶段或层序从内向外依次落布、自动检测开襟补假缝、冻结内层后穿外层，最后解冻精算并自动将层排斥归零'
    settle_per_stage: IntProperty(name='每阶段落布帧数', min=12, max=60, default=28)
    final_settle: IntProperty(name='终版解冻精算帧数', min=16, max=80, default=36)
    strengthen_outer: BoolProperty(name='外层粗穿期临时硬化', default=False)
    auto_baste_open_front: BoolProperty(name='开襟内里自动补防滑假缝', default=True)

    def invoke(self, context, _event):
        return context.window_manager.invoke_props_dialog(self, width=350)

    def draw(self, _context):
        layout = self.layout
        layout.prop(self, 'settle_per_stage')
        layout.prop(self, 'final_settle')
        layout.prop(self, 'strengthen_outer')
        layout.prop(self, 'auto_baste_open_front')

    def execute(self, context):
        scene = context.scene
        try:
            res = api.run_staged_dressing(
                scene,
                settle_per_stage=int(self.settle_per_stage),
                final_settle=int(self.final_settle),
                strengthen_outer=bool(self.strengthen_outer),
                auto_baste_open_front=bool(self.auto_baste_open_front),
                actor='ui',
            )
            self.report({'INFO'}, f"分步冻结装衣完成：{res['stage_count']} 阶段，耗时 {res['total_wall_s']:.1f} 秒")
        except (ValueError, RuntimeError, TimeoutError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


def draw_craft_card(layout, context, document, piece):
    """Draw the unified Style3D-grade Piece State, Bonding, Elastic, Preflight & Staged Dressing card."""
    import json
    pstates = document.get('piece_states') or {}
    n_frz = sum(1 for v in pstates.values() if v.get('frozen'))
    n_str = sum(1 for v in pstates.values() if v.get('strengthened'))
    n_dea = sum(1 for v in pstates.values() if v.get('deactivated'))
    badge_parts = []
    if n_frz:
        badge_parts.append(f'冻结 {n_frz}')
    if n_str:
        badge_parts.append(f'硬化 {n_str}')
    if n_dea:
        badge_parts.append(f'停用 {n_dea}')
    badge = ' · '.join(badge_parts) if badge_parts else '全部活跃'

    box = layout.box()
    ui_chrome.draw_card_header(box, '装衣状态与专业工艺', icon='LOCKED', badge=badge)

    if piece:
        pid = piece['id']
        st = craft_state.piece_state(document, pid)
        row = box.row(align=True)
        row.scale_y = 1.2
        row.operator('gpw.craft_piece_toggle', text='已冻结' if st['frozen'] else '冻结',
                     icon='LOCKED' if st['frozen'] else 'UNLOCKED', depress=st['frozen']).action = 'FREEZE'
        row.operator('gpw.craft_piece_toggle', text='已硬化' if st['strengthened'] else '硬化',
                     icon='MOD_SOLIDIFY', depress=st['strengthened']).action = 'STRENGTHEN'
        row.operator('gpw.craft_piece_toggle', text='已停用' if st['deactivated'] else '停用',
                     icon='HIDE_ON' if st['deactivated'] else 'HIDE_OFF', depress=st['deactivated']).action = 'DEACTIVATE'

        bond_lbl = craft_state.BOND_PRESETS.get(st['bond_preset'], craft_state.BOND_PRESETS['NONE'])['label'].split('（')[0]
        sp_val = st.get('particle_spacing_mm')
        sp_tag = f"{sp_val:g}mm" if sp_val is not None else "整衣"
        stg_tag = f"阶{st.get('dressing_stage', 0)}" if st.get('dressing_stage', 0) > 0 else "自动阶"
        summary = f"衬:{bond_lbl} · {stg_tag} · 网:{sp_tag} · 压{st['pressure_pa']:+.0f}Pa"
        ui_chrome.draw_wrapped_labels(box, summary, max_units=36.0)

        p_row = box.row(align=True)
        p_row.operator_context = 'INVOKE_DEFAULT'
        p_row.operator('gpw.craft_piece_props', text='衬／阶段／密度', icon='MOD_CLOTH')
        p_row.operator('gpw.bonding_zone_add', text='免切局部衬', icon='MESH_GRID')

        # Active piece localized bonding zones
        zones = [z for z in (document.get('bonding_zones') or {}).values() if z.get('piece') == pid]
        if zones:
            for z in zones[:4]:
                zr = box.row(align=True)
                zr.label(text=f"局部衬 · {z['name']} ({z.get('width_mm', 0):.0f}mm)", icon='MESH_GRID')
                zr.operator('gpw.bonding_zone_remove', text='', icon='X').zone_id = z['id']

        e_row = box.row(align=True)
        e_row.operator_context = 'INVOKE_DEFAULT'
        e_row.operator('gpw.edge_craft_add', text='边线橡筋／牵条', icon='CURVE_PATH')
        e_row.operator('gpw.tack_add', text='布对布暗针', icon='PINNED')

        ec_rows = [c for c in (document.get('edge_craft') or {}).values() if c.get('piece') == pid]
        if ec_rows:
            for c in ec_rows[:3]:
                cr = box.row(align=True)
                tag = '牵条' if c.get('taping') else f"×{c.get('elastic_ratio', 1.0):.2f}"
                cr.label(text=f"边工艺 · {c['name']} ({tag})", icon='CURVE_PATH')
                cr.operator('gpw.edge_craft_remove', text='', icon='X').craft_id = c['id']
    else:
        ui_chrome.draw_wrapped_labels(box, '请先点选一张裁片以设置冻结、硬化、停用、粘合衬、装衣阶段或单片密度。', max_units=33.0)

    tacks = list((document.get('tacks') or {}).values())
    if tacks:
        for tk in tacks[:3]:
            tr = box.row(align=True)
            tr.label(text=f"暗针 · {tk['name']} ({tk['a']['piece']}↔{tk['b']['piece']})", icon='PINNED')
            tr.operator('gpw.tack_remove', text='', icon='X').tack_id = tk['id']

    # Preflight gate & Guided Staged Dressing bar
    wf_row = box.row(align=True)
    wf_row.scale_y = 1.15
    wf_row.operator('gpw.audit_preflight', text='模拟前体检', icon='CHECKMARK')
    wf_row.operator_context = 'INVOKE_DEFAULT'
    wf_row.operator('gpw.run_staged_dressing', text='分步冻结穿衣', icon='PLAY')

    raw_pf = context.scene.get('gpw_preflight_last')
    if raw_pf:
        try:
            pf = json.loads(raw_pf)
            ic = {'PASS': 'CHECKMARK', 'WARN': 'INFO', 'FAIL': 'ERROR'}.get(pf.get('status'), 'INFO')
            ui_chrome.draw_wrapped_labels(box, pf.get('summary', ''), max_units=34.0, icon=ic, alert=(pf.get('status') == 'FAIL'))
            if pf.get('twisted_count', 0) > 0:
                box.operator('gpw.fix_twisted_seams', text=f"一键反转 {pf['twisted_count']} 条三维扭结缝", icon='FILE_REFRESH')
        except (TypeError, ValueError):
            pass

    if n_frz or n_str or n_dea:
        clr = box.row(align=True)
        if n_frz:
            clr.operator('gpw.craft_piece_toggle', text='全解冻', icon='UNLOCKED').action = 'UNFREEZE_ALL'
        if n_str:
            clr.operator('gpw.craft_piece_toggle', text='全消硬', icon='LOOP_BACK').action = 'UNSTRENGTHEN_ALL'
        if n_dea:
            clr.operator('gpw.craft_piece_toggle', text='全激活', icon='HIDE_OFF').action = 'ACTIVATE_ALL'


_CLASSES = (
    GPW_OT_craft_piece_toggle,
    GPW_OT_craft_piece_props,
    GPW_OT_bonding_zone_add,
    GPW_OT_bonding_zone_remove,
    GPW_OT_edge_craft_add,
    GPW_OT_edge_craft_remove,
    GPW_OT_seam_craft_edit,
    GPW_OT_tack_add,
    GPW_OT_tack_remove,
    GPW_OT_pin_mode_set,
    GPW_OT_audit_preflight,
    GPW_OT_fix_twisted_seams,
    GPW_OT_run_staged_dressing,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
