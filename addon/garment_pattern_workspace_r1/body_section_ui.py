"""Pick a visible mannequin section and explicitly save its circumference to the pattern."""

from dataclasses import dataclass

import bpy
from bpy.app.handlers import persistent
from bpy.props import EnumProperty, FloatProperty, StringProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

from . import api, canvas, panels, placement_handles, placement_view, surface_pen_core, workspace


TOOL = 'BODY_SECTION'
_sessions = {}
_registered = []
_handler = None
_panel_attached = False
_HOVER = (.18, .98, .92, 1.)
_FROZEN = (1., .76, .17, 1.)


@dataclass
class _Session:
    window: int
    area: int
    shelf_open: bool
    shelf_category: str
    sample: dict | None = None
    anchor: tuple | None = None
    snap_enabled: bool = True
    snap_name: str = ''
    syncing_height: bool = False
    manual_height: bool = False
    height_invalid: bool = False
    frozen: bool = False
    saved_name: str = ''
    message: str = ''
    coverage_mode: bool = False
    coverage: dict | None = None
    measured_surface: tuple | None = None
    choosing: bool = False
    close_after_choice: bool = False


def _session(context):
    if workspace.role(context) != '3D' or context.scene.gpw_ui.tool != 'SELECT':
        return None
    state = _sessions.get(context.scene.session_uid)
    if state and state.window == context.window.as_pointer() and state.area == context.area.as_pointer():
        return state
    return None


def active(context):
    return _session(context) is not None


def _close(scene):
    state = _sessions.pop(scene.session_uid, None)
    if state is None:
        return
    if scene.gpw_ui.tool == 'SELECT':
        api.set_edit_lock(scene, False)
    for window in bpy.context.window_manager.windows:
        if window.as_pointer() != state.window:
            continue
        for area in window.screen.areas:
            if area.as_pointer() == state.area and area.type == 'VIEW_3D':
                area.spaces.active.show_region_ui = state.shelf_open
                sidebar = next((r for r in area.regions if r.type == 'UI'), None)
                if state.shelf_open and state.shelf_category and sidebar and not sidebar.is_property_readonly('active_panel_category'):
                    try:
                        sidebar.active_panel_category = state.shelf_category
                    except TypeError:
                        pass
                area.tag_redraw()


def _set_shelf(context, visible):
    context.area.spaces.active.show_region_ui = visible
    if visible:
        workspace._shelf_categories.discard(context.area.as_pointer())
    context.area.tag_redraw()


def _records(scene):
    return api.view(scene).get('body_measurements', {})


def _reference(scene):
    settings = scene.gpw_place
    reference = settings.reference
    if reference is None or reference.type != 'MESH' or scene.objects.get(reference.name) != reference:
        raise ValueError('请在右侧「人台网格」指定本场景中的网格。')
    if not settings.show_reference:
        raise ValueError('请在右侧勾选「显示人台」，再到人台表面取点。')
    return reference


def _nearest_height(context, sample):
    """Pick the closest saved height on this same evaluated mannequin within eight view pixels."""
    z = sample['pick_mm'][2]
    comparable = ((abs(record['pick_mm'][2] - z), name, record['pick_mm'][2])
                  for name, record in _records(context.scene).items()
                  if record['reference_name'] == sample['reference_name']
                  and record['geometry_signature'] == sample['geometry_signature'])
    nearest = min(comparable, default=None)
    if nearest is None:
        return None
    distance, name, height = nearest
    point = Vector(sample['pick_mm']) * .001
    project = location_3d_to_region_2d
    here = project(context.region, context.region_data, point)
    step = project(context.region, context.region_data, point + Vector((0, 0, .01)))
    if here is None or step is None:
        return None
    scale = (here - step).length / 10.
    if distance <= (min(15., 8. / scale) if scale > .1 else 1.):
        return name, height
    return None


def _sync_height(scene, state):
    state.syncing_height = True
    try:
        scene.gpw_body_section_height = state.sample['pick_mm'][2]
    finally:
        state.syncing_height = False


def _change_height(scene, context):
    from . import body_section

    state = _sessions.get(scene.session_uid)
    if not state or state.syncing_height or not state.frozen or not state.anchor or state.saved_name:
        return
    state.snap_name = ''
    state.coverage = None
    state.manual_height = True
    try:
        # Preserve the actual clicked branch even when several loops share a height.
        ref = _reference(scene)
        if ref.session_uid != state.sample['reference_uid']:
            raise ValueError('已换人台，请重新取点。')
        sample = body_section.preview_at_height(scene, ref, state.anchor, scene.gpw_body_section_height)
        if sample['geometry_signature'] != state.sample['geometry_signature']:
            raise ValueError('原人台表面已经改变，请重新取点。')
        state.sample = sample
        state.height_invalid = False
        state.message = ('已更新截线，点「检查包覆」复量。' if state.coverage_mode
                         else '已按输入高度更新截线，可直接保存。')
    except ValueError as error:
        state.height_invalid = True
        state.message = str(error)
    if context and context.area:
        context.area.tag_redraw()


def _snap_from_anchor(context, state, reference, *, frozen=False):
    from . import body_section

    state.snap_name = ''
    target = _nearest_height(context, state.sample)
    if not target:
        if frozen:
            state.message = '已启用高度吸附，原取点附近没有参照高度，保留原截线。'
        return
    name, height = target
    try:
        state.sample = body_section.preview_at_height(context.scene, reference, state.anchor, height)
    except ValueError:
        state.message = f'本部位无法吸附「{name}」高度，保留原取点的截线。'
    else:
        state.snap_name = name
        state.message = '截线已固定，可直接保存。' if frozen else ''


def _measure(context, state, pixel):
    from . import body_section

    state.sample, state.anchor, state.snap_name = None, None, ''
    state.height_invalid = False
    state.manual_height = False
    try:
        reference = _reference(context.scene)
        hit = surface_pen_core.pick_view(context, api.view(context.scene), pixel,
                                         visible_ids=() if state.coverage_mode else None)
        if hit.status == 'RUNNING':
            raise ValueError('请先暂停模拟，再选取可见的人台表面。')
        if hit.status == 'STALE':
            raise ValueError('当前试衣结果已过期，请还原摆位后再量。')
        if hit.piece_id is not None:
            raise ValueError('人台被裁片遮住，请绕看或暂时隐藏遮挡片。')
        if hit.status != 'BLOCKED' or hit.blocker != reference.name or hit.world is None:
            raise ValueError('请移到可见的人台表面。')
        state.anchor = tuple(v * 1000. for v in hit.world)
        state.sample = body_section.preview(context.scene, reference, state.anchor)
        state.message = ''
        if state.snap_enabled:
            _snap_from_anchor(context, state, reference)
    except ValueError as error:
        state.message = str(error)


def _dimension_text(sample):
    return f"高度 {sample['pick_mm'][2]:.3f} mm    周长 {sample['length_mm']:.2f} mm"


def _inspect(scene, state):
    from . import live_cloth

    state.coverage = None
    state.measured_surface = None
    state.message = ''
    try:
        if not state.frozen or state.height_invalid or not state.sample:
            raise ValueError('单击要检查的人台部位，固定水平截线。')
        ref = _reference(scene)
        if ref.session_uid != state.sample['reference_uid']:
            raise ValueError('人台已更换，请重新取截线。')
        state.coverage = api.inspect_section_coverage(
            scene, ref, state.anchor, scene.gpw_ui.active_id, height_mm=state.sample['pick_mm'][2],
            reach_mm=scene.gpw_coverage_reach, expected_geometry=state.sample['geometry_signature'])
        run = live_cloth._session(scene)
        if run:
            state.measured_surface = run.surfaces[scene.gpw_ui.active_id]
    except ValueError as error:
        state.message = str(error)


def _current_result(scene, state):
    from . import body_section, live_cloth
    result = state.coverage
    if not result or not state.sample or state.height_invalid:
        return None
    ref = scene.gpw_place.reference
    run = live_cloth._session(scene)
    surface = run.surfaces.get(result['piece_id']) if run else None
    if (surface is not state.measured_surface or ref is None or not scene.gpw_place.show_reference
            or ref.session_uid != state.sample['reference_uid']
            or scene.gpw_ui.active_id != result['piece_id'] or scene.gpw_coverage_reach != result['reach_mm']
            or live_cloth.frame(scene) != result['frame'] or live_cloth.state(scene) == live_cloth.RUNNING
            or api.view(scene)['revision'] != result['revision'] or live_cloth.inputs_changed(scene)
            or state.sample['pick_mm'][2] != result['height_mm']):
        return None
    try:
        return result if body_section._geometry(scene, ref, fresh=False).signature == result['geometry_signature'] else None
    except ValueError:
        return None


def _coverage_text(result):
    return f"{result['piece_name']} · {result['reach_mm']:g} mm 内有布 {result['covered']}/{result['total']}"


def _draw():
    context = bpy.context
    state = _session(context)
    if state is None:
        return
    region, view = context.region, context.region_data
    sample = state.sample
    color = _FROZEN if state.frozen else _HOVER
    result = _current_result(context.scene, state)
    if sample and context.scene.gpw_place.show_reference:
        reference = context.scene.gpw_place.reference
        if reference and reference.name == sample['reference_name']:
            clear = placement_handles.visible_area(region, context.area)
            def project(xyz):
                return location_3d_to_region_2d(region, view, Vector(xyz) * .001)
            points = [project(p) for p in sample['points_mm']]
            segments = [(a, b) for a, b in zip(points, points[1:] + points[:1])
                        if a is not None and b is not None and clear(a) and clear(b)]
            if segments:
                placement_view._screen_lines(segments, (.04, .05, .07, 1.), 4.)
                placement_view._screen_lines(segments, color, 2.3)
            if result:
                hits, misses = [], []
                marks = [project(row['skin_mm']) for row in result['stations']]
                for i, row in enumerate(result['stations']):
                    a, b = marks[i], marks[(i+1) % len(marks)]
                    if a is None or b is None or not clear(a, 5) or not clear(b, 5):
                        continue
                    if row['status'] == 'FABRIC':
                        hits.append((a, b))
                    else:
                        misses.append((a, b))
                        if i % 4 == 0:
                            misses.extend([(a+Vector((-3,-3)),a+Vector((3,3))), (a+Vector((-3,3)),a+Vector((3,-3)))])
                if hits:
                    placement_view._screen_lines(hits, (.12, 1., .66, 1.), 3.)
                if misses:
                    placement_view._screen_lines(misses, (1., .22, .08, 1.), 3.)
            pick = project(sample['pick_mm'])
            if pick is not None and clear(pick, 6):
                placement_view._screen_ring(pick, 6, color, 2.3)
            if state.snap_name and (record := _records(context.scene).get(state.snap_name)):
                ref_point = project(record['pick_mm'])
                if ref_point is not None and clear(ref_point, 9):
                    placement_view._screen_ring(ref_point, 9, _FROZEN, 2.)
                    canvas.draw_label(f'高度参照 · {state.snap_name}', ref_point.x + 12, ref_point.y + 10,
                                      color=_FROZEN, background=True,
                                      limit=placement_view.overlay_width(context, region, ref_point.y + 10))
    label = '水平截面·贴体  ' + (_dimension_text(sample) if sample else '移动指针选取高度')
    status = state.message or ('已固定 · 可直接保存或打开「尺寸与高度」' if state.frozen else '单击固定截线 · 中键绕看 · Esc 退出')
    if state.snap_name:
        status = f'已吸附「{state.snap_name}」高度 · ' + status
    if state.height_invalid:
        label = '上次有效截线  ' + _dimension_text(sample)
    if state.coverage_mode:
        label = _coverage_text(result) if result else '裁片包覆 · ' + (_dimension_text(sample) if sample else '点人台取截线')
        status = state.message or ('绿线有布 · 红叉处未检出' if result else
                                  ('点「检查包覆」刷新读数' if state.frozen else '透过裁片取人台 · 单击固定 · 中键绕看'))
    for text, y in ((label, 78), (status, 55)):
        canvas.draw_label(text, 15, y, size=13, color=color, background=True,
                          limit=placement_view.overlay_width(context, region, y))


class GPW_OT_body_section_pick(bpy.types.Operator):
    bl_idname = 'gpw.body_section_pick'
    bl_label = '量人台围度'
    bl_description = '选择可见人台的水平贴体截面，固定后可存为版型命名尺寸'

    @classmethod
    def poll(cls, context):
        return workspace.role(context) == '3D' and context.mode == 'OBJECT'

    def invoke(self, context, event):
        if active(context):
            _set_shelf(context, True)
            return {'FINISHED'}
        if context.scene.session_uid in _sessions:
            self.report({'WARNING'}, '当前人台围度工具已在另一个窗口使用。')
            return {'CANCELLED'}
        from . import mirror_ui
        if workspace._has_pending(context) or mirror_ui.current(context):
            self.report({'WARNING'}, '请先完成或取消当前预览，再量人台围度。')
            return {'CANCELLED'}
        region = next((r for r in context.area.regions if r.type == 'WINDOW'), None)
        if region is None:
            return {'CANCELLED'}
        workspace.set_tool(context, 'SELECT')
        self.scene_uid = context.scene.session_uid
        shelf = next((r for r in context.area.regions if r.type == 'UI'), None)
        self.state = _Session(context.window.as_pointer(), context.area.as_pointer(),
                              context.area.spaces.active.show_region_ui,
                              shelf.active_panel_category if shelf else '')
        _sessions[self.scene_uid] = self.state
        api.set_edit_lock(context.scene, True)
        try:
            _reference(context.scene)
        except ValueError:
            _set_shelf(context, True)
        else:
            _set_shelf(context, False)
        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        state = self.state
        if _sessions.get(self.scene_uid) is not state:
            return {'FINISHED', 'PASS_THROUGH'}
        if not active(context):
            owner = next((s for s in bpy.data.scenes if s.session_uid == self.scene_uid), None)
            if owner is not None:
                _close(owner)
            return {'FINISHED', 'PASS_THROUGH'}
        area = context.area
        region = next((r for r in area.regions if r.type == 'WINDOW'), None)
        if region is None or not canvas._inside_canvas(event, area, region):
            return {'PASS_THROUGH'}
        pixel = (event.mouse_x - region.x, event.mouse_y - region.y)
        if event.type == 'ESC' and event.value == 'PRESS':
            _close(context.scene)
            area.tag_redraw()
            return {'FINISHED'}
        from . import spatial_toolbar
        if spatial_toolbar.blocks(region, area, pixel):
            if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
                with context.temp_override(region=region):
                    workspace.route_toolbar_event(context, event)
                return {'RUNNING_MODAL'}
            return {'PASS_THROUGH'}
        if not placement_handles.visible_area(region, area)(pixel):
            return {'PASS_THROUGH'}
        if event.type == 'MOUSEMOVE' and not state.frozen:
            with context.temp_override(region=region):
                _measure(context, state, pixel)
            area.tag_redraw()
            return {'PASS_THROUGH'}
        if event.type == 'LEFTMOUSE' and not event.alt:
            if event.value == 'PRESS' and not state.frozen:
                with context.temp_override(region=region):
                    _measure(context, state, pixel)
                state.frozen = state.sample is not None
                if state.frozen:
                    _sync_height(context.scene, state)
                    if state.coverage_mode:
                        _inspect(context.scene, state)
                area.tag_redraw()
            return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}

    def cancel(self, context):
        if _sessions.get(self.scene_uid) is self.state:
            _close(context.scene)


class GPW_OT_body_section_action(bpy.types.Operator):
    bl_idname = 'gpw.body_section_action'
    bl_label = '人台围度操作'
    bl_description = '冻结人台围度截面、检查成衣松量包覆或将测量围度存为版型尺寸'
    action: EnumProperty(items=(('PANEL', '尺寸面板', ''), ('REPICK', '重新取围度', ''),
                                ('HIDE', '收起面板', ''), ('SNAP', '切换高度吸附', ''), ('STATUS', '保存状态', ''),
                                ('SAVE', '保存为版型命名尺寸', ''), ('REPLACE', '替换已量尺寸', ''),
                                ('COVER', '检查包覆', ''), ('CHOOSE', '选择裁片', ''), ('TARGET', '切换检查裁片', ''),
                                ('EXIT', '退出量围度', '')))
    piece_id: StringProperty(options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return active(context)

    def execute(self, context):
        from . import body_section

        state = _session(context)
        scene = context.scene
        if self.action == 'STATUS':
            return {'FINISHED'}
        if self.action == 'EXIT':
            _close(scene)
        elif self.action == 'PANEL':
            _set_shelf(context, True)
        elif self.action == 'HIDE':
            _set_shelf(context, False)
        elif self.action == 'REPICK':
            state.coverage = None
            state.frozen, state.sample, state.message, state.saved_name = False, None, '', ''
            state.snap_name, state.anchor, state.height_invalid = '', None, False
            _set_shelf(context, False)
        elif self.action == 'CHOOSE':
            if not state.choosing:
                state.close_after_choice = not context.area.spaces.active.show_region_ui
            state.choosing = not state.choosing
            _set_shelf(context, state.choosing or not state.close_after_choice)
        elif self.action == 'TARGET':
            if self.piece_id not in api.view(scene)['pieces'] or not workspace.request_selection(context, self.piece_id):
                self.report({'WARNING'}, '当前无法切换到该裁片。')
                return {'CANCELLED'}
            state.coverage_mode = True
            state.choosing = False
            if state.close_after_choice:
                _set_shelf(context, False)
            if state.frozen:
                _inspect(scene, state)
        elif self.action == 'COVER':
            state.coverage_mode = True
            if state.frozen:
                _inspect(scene, state)
            else:
                state.message = '单击要检查的人台部位，允许透过裁片取点。'
        elif self.action == 'SNAP':
            state.coverage = None
            state.snap_enabled = not state.snap_enabled
            if state.frozen and not state.saved_name and state.manual_height:
                if not state.height_invalid:
                    setting = '启用' if state.snap_enabled else '解除'
                    state.message = f'已{setting}高度吸附，当前保留手动输入的高度。'
            elif state.frozen and not state.saved_name:
                state.snap_name = ''
                try:
                    reference = _reference(scene)
                    if reference.session_uid != state.sample['reference_uid']:
                        raise ValueError('已换人台，请重新取点。')
                    free = body_section.preview(scene, reference, state.anchor)
                    if free['geometry_signature'] != state.sample['geometry_signature']:
                        raise ValueError('原人台表面已经改变，请重新取点。')
                    state.sample = free
                    state.height_invalid = False
                    if state.snap_enabled:
                        region = next(r for r in context.area.regions if r.type == 'WINDOW')
                        with context.temp_override(region=region):
                            _snap_from_anchor(context, state, reference, frozen=True)
                    else:
                        state.message = '已解除吸附，恢复鼠标原取点的高度。'
                    _sync_height(scene, state)
                except ValueError as error:
                    state.height_invalid = True
                    state.message = str(error)
            elif not state.saved_name:
                state.snap_name = ''
                state.message = '高度吸附已启用。' if state.snap_enabled else '高度吸附已解除。'
        else:
            try:
                if not state.frozen or state.sample is None or state.height_invalid:
                    raise ValueError('请先固定有效截线，核对高度后再保存。')
                if state.saved_name:
                    return {'CANCELLED'}
                name = scene.gpw_body_section_name.strip()
                body_section.commit(scene, _reference(scene), state.sample, name,
                                    actor='ui', replace=self.action == 'REPLACE')
                state.saved_name = name
                state.message = f'已保存「{name}」· 点「重新取围度」可再量一次。'
            except ValueError as error:
                state.message = str(error)
                context.area.tag_redraw()
                self.report({'WARNING'}, str(error))
                return {'CANCELLED'}
        context.area.tag_redraw()
        return {'FINISHED'}


def _button(layout, action, title):
    layout.operator('gpw.body_section_action', text=title).action = action


def toolbar_rows(context):
    state = _session(context)
    if state is None:
        return ()
    name = context.scene.gpw_body_section_name.strip()
    rows = []
    pieces = api.view(context.scene)['pieces']
    if state.coverage_mode:
        name = pieces.get(context.scene.gpw_ui.active_id, {}).get('name', '选择裁片')
        rows.extend([('BODY_SECTION_CHOOSE', f'裁片 · {name}'), ('BODY_SECTION_COVER', '检查包覆')])
        rows.append(('BODY_SECTION_HIDE', '收起参数') if context.area.spaces.active.show_region_ui else (TOOL, '距离与高度'))
        rows.append(('BODY_SECTION_SNAP', '解除高度吸附' if state.snap_enabled else '启用高度吸附'))
        if state.frozen:
            rows.append(('BODY_SECTION_REPICK', '重新取截线'))
        rows.append(('BODY_SECTION_EXIT', '退出检查'))
        return tuple(rows)
    rows.append(('BODY_SECTION_COVER', '检查裁片包覆'))
    if state.frozen:
        if state.saved_name:
            rows.append(('BODY_SECTION_STATUS', f'已保存「{state.saved_name}」'))
        elif state.height_invalid or not name:
            rows.append(('BODY_SECTION_STATUS', '请修改高度' if state.height_invalid else '请填写尺寸名'))
        else:
            replace = name in _records(context.scene)
            rows.append(('BODY_SECTION_REPLACE' if replace else 'BODY_SECTION_SAVE',
                         f'替换「{name}」' if replace else f'保存「{name}」'))
    if context.area.spaces.active.show_region_ui:
        rows.append(('BODY_SECTION_HIDE', '收起尺寸面板'))
    else:
        rows.append((TOOL, '尺寸与高度'))
    rows.append(('BODY_SECTION_SNAP', '解除高度吸附' if state.snap_enabled else '启用高度吸附'))
    if state.frozen:
        rows.append(('BODY_SECTION_REPICK', '重新取围度'))
    rows.append(('BODY_SECTION_EXIT', '退出量围度'))
    return tuple(rows)


def _panel(self, context):
    state = _session(context)
    if state is None:
        return
    scene = context.scene
    box = self.layout.box()
    box.label(text='检查裁片包覆' if state.coverage_mode else '量人台围度 · 水平截面·贴体', icon='DRIVER_DISTANCE')
    box.prop(scene.gpw_place, 'reference', text='人台网格')
    box.prop(scene.gpw_place, 'show_reference', text='显示人台')
    if state.coverage_mode:
        title = api.view(scene)['pieces'].get(scene.gpw_ui.active_id, {}).get('name', '选择裁片')
        _button(box, 'CHOOSE', '裁片 · ' + title)
        if state.choosing:
            choices = box.column(align=True)
            choices.prop(scene, 'gpw_coverage_filter', text='', icon='VIEWZOOM')
            needle = scene.gpw_coverage_filter.strip().casefold()
            matches = [(pid, piece['name']) for pid, piece in api.view(scene)['pieces'].items()
                       if needle in (piece['name'] + ' ' + pid).casefold()]
            for pid, name in sorted(matches, key=lambda item: item[1]):
                op = choices.operator('gpw.body_section_action', text=name, depress=pid == scene.gpw_ui.active_id)
                op.action, op.piece_id = 'TARGET', pid
            if not matches:
                choices.label(text='没有匹配的裁片')
        box.prop(scene, 'gpw_coverage_reach', text='从皮肤向外查找 (mm)')
        if state.frozen:
            box.prop(scene, 'gpw_body_section_height', text='截面高度 (mm)')
            _button(box, 'COVER', '检查包覆')
        result = _current_result(scene, state)
        if result:
            box.label(text=_coverage_text(result))
        if state.message:
            box.label(text=state.message)
        row = box.row(align=True)
        _button(row, 'REPICK', '重新取截线')
        _button(row, 'EXIT', '退出检查')
        return
    _button(box, 'COVER', '检查裁片包覆')
    _button(box, 'HIDE', '收起面板看截线' if state.frozen else '收起面板并取点')
    box.label(text='沿世界水平面量取体表截线。')
    box.label(text=_dimension_text(state.sample) if state.sample else '悬停预览，单击固定。')
    field = box.row()
    field.enabled = not state.saved_name
    field.prop(scene, 'gpw_body_section_name', text='尺寸名')
    if state.frozen and not state.saved_name:
        box.prop(scene, 'gpw_body_section_height', text='精确高度 (mm)')
        if state.height_invalid:
            box.label(text='输入高度未生效，请改值或重新取点。', icon='ERROR')
        else:
            box.label(text='输入后更新截线，可绕看再保存。')
    if state.snap_name:
        box.label(text=f'已吸附「{state.snap_name}」高度', icon='SNAP_ON')
    name = scene.gpw_body_section_name.strip()
    records = _records(scene)
    row = box.row()
    row.enabled = state.frozen and bool(name) and not state.saved_name and not state.height_invalid
    if state.saved_name:
        row.label(text=f'已保存「{state.saved_name}」', icon='CHECKMARK')
    elif name in records:
        _button(row, 'REPLACE', f'用本次围度替换「{name}」')
    else:
        _button(row, 'SAVE', '保存为版型命名尺寸')
    row = box.row(align=True)
    _button(row, 'REPICK', '重新取围度')
    _button(row, 'EXIT', '退出量围度')
    if state.message:
        box.label(text=state.message, icon='INFO')
    if records:
        box.label(text='已量尺寸')
        for key, record in records.items():
            box.label(text=f"{key}  {record['length_mm']:.1f} mm · {record['reference_name']}")


@persistent
def _clear(*_):
    for scene in getattr(bpy.data, 'scenes', ()):
        _close(scene)
    _sessions.clear()


def register():
    global _handler, _panel_attached
    try:
        for cls in (GPW_OT_body_section_pick, GPW_OT_body_section_action):
            bpy.utils.register_class(cls)
            _registered.append(cls)
        bpy.types.Scene.gpw_body_section_name = StringProperty(name='围度名称', default='腰围', options={'SKIP_SAVE'})
        bpy.types.Scene.gpw_coverage_reach = FloatProperty(name='查找距离 (mm)', min=.01, default=80., options={'SKIP_SAVE'})
        bpy.types.Scene.gpw_coverage_filter = StringProperty(name='筛选裁片', options={'SKIP_SAVE'})
        bpy.types.Scene.gpw_body_section_height = FloatProperty(name='世界水平高度 (mm)', precision=3,
                                                               update=_change_height, options={'SKIP_SAVE'})
        panels.GPW_PT_controls.prepend(_panel)
        _panel_attached = True
        _handler = bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW', 'POST_PIXEL')
        bpy.app.handlers.load_pre.append(_clear)
        bpy.app.handlers.undo_pre.append(_clear)
        bpy.app.handlers.redo_pre.append(_clear)
    except Exception:
        unregister()
        raise


def unregister():
    global _handler, _panel_attached
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if _clear in handlers:
            handlers.remove(_clear)
    _clear()
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler, 'WINDOW')
        _handler = None
    if _panel_attached:
        panels.GPW_PT_controls.remove(_panel)
        _panel_attached = False
    if hasattr(bpy.types.Scene, 'gpw_body_section_name'):
        del bpy.types.Scene.gpw_body_section_name
    if hasattr(bpy.types.Scene, 'gpw_coverage_reach'):
        del bpy.types.Scene.gpw_coverage_reach
    if hasattr(bpy.types.Scene, 'gpw_coverage_filter'):
        del bpy.types.Scene.gpw_coverage_filter
    if hasattr(bpy.types.Scene, 'gpw_body_section_height'):
        del bpy.types.Scene.gpw_body_section_height
    while _registered:
        bpy.utils.unregister_class(_registered.pop())
