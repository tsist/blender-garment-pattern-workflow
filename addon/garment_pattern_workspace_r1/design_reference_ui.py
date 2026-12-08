"""Right-viewport reference-image comparison. Screen points are WINDOW pixels throughout."""

from dataclasses import dataclass, field
from heapq import nsmallest
from math import hypot, sqrt
from os.path import join
from pathlib import Path

import bpy
from bpy.app.handlers import persistent
from bpy.props import FloatProperty, StringProperty
import gpu
from gpu_extras.batch import batch_for_shader

from . import api, canvas, placement_handles, placement_view, point_marks, surface_pen_core, workspace


TOOL = 'DESIGN_REF'
_PREFIX = TOOL + '_'
_IMAGE = (.20, .94, .96, 1.)
_MODEL = (1., .72, .19, 1.)
_DIAGONAL = 1. / sqrt(2.)
_sessions = {}
_classes = []
_draw_handle = None
_shader = None
_titles = {
    'LOAD': '导入设计图', 'MORE': '对照设置 ▾', 'ORIGINAL': '原图', 'CURRENT': '试衣',
    'OVERLAY': '叠看', 'ALIGN': '两点对齐', 'CHECK': '第三点偏差', 'MOVE': '移图与缩放',
    'NUMBERS': '精确调整图位', 'OPACITY': '叠看透明度', 'SAVE_VIEW': '记住当前视角',
    'RESTORE': '回到对照视角', 'EXIT': '退出对照', 'CANCEL': '放弃本次取点',
    'BACK': '重选上一步', 'STORE': '保存这次偏差', 'SNAP': '参照吸附', 'DONE': '结束移动',
    'RETURN': '返回对照', 'RECORDS': '原图与偏差',
}


@dataclass
class _State:
    window: int
    area: int
    task: str = ''
    points: list = field(default_factory=list)
    hover: tuple | None = None
    hint: str = ''
    view: dict | None = None
    result: dict | None = None
    drag: tuple | None = None
    offset: tuple = (0., 0.)
    snap: bool = True
    outline: tuple = ()
    nearby_piece: str = ''
    guide: tuple | None = None
    settings_open: bool = False
    pressed_button: str | None = None
    workspace_id: int = 0
    space_id: int = 0
    projection: tuple | None = None


def _owns_area(state, area):
    if not area or area.type != 'VIEW_3D':
        return False
    if state.space_id:
        # Maximizing an editor moves its SpaceView3D into a temporary Area.
        return area.spaces.active.as_pointer() == state.space_id
    return area.as_pointer() == state.area


def _state(context):
    if workspace.role(context) != '3D' or context.scene.gpw_ui.tool != 'SELECT':
        return None
    value = _sessions.get(context.scene.session_uid)
    if (value and value.window == context.window.as_pointer() and _owns_area(value, context.area)
            and (not value.workspace_id or value.workspace_id == context.workspace.as_pointer())):
        return value
    return None


def active(context):
    return _state(context) is not None


def _record(scene):
    from . import design_reference as core
    data = core.read(scene)
    return data['references'].get(data.get('active_id'))


def _right_window(context):
    state = _sessions.get(context.scene.session_uid)
    if state is None:
        raise ValueError('请先在右侧试衣窗进入设计图对照。')
    for win in context.window_manager.windows:
        if win.as_pointer() == state.window and (not state.workspace_id or state.workspace_id == win.workspace.as_pointer()):
            for area in win.screen.areas:
                if _owns_area(state, area):
                    region = next(r for r in area.regions if r.type == 'WINDOW')
                    return context.temp_override(window=win, area=area, region=region)
    raise ValueError('原试衣窗口已经关闭。')


def _reset(state, task=''):
    state.settings_open = False
    state.pressed_button = None
    state.projection = None
    state.task, state.hover, state.hint, state.view = task, None, '', None
    state.points.clear()
    state.drag, state.offset, state.result = None, (0., 0.), None
    state.outline, state.nearby_piece, state.guide = (), '', None


def rows(context):
    state = _state(context)
    record = _record(context.scene)
    if state.task in {'ALIGN', 'CHECK'}:
        actions = (('STORE',) if state.result else ()) + ('BACK', 'SNAP', 'CANCEL', 'RESTORE', 'EXIT')
    elif state.task == 'MOVE':
        actions = ('DONE', 'NUMBERS', 'SNAP', 'EXIT')
    elif state.settings_open:
        actions = ('RETURN', 'OPACITY', 'NUMBERS', 'SAVE_VIEW', 'RESTORE', 'LOAD', 'RECORDS', 'EXIT')
    elif record:
        actions = ('MORE', 'ORIGINAL', 'CURRENT', 'OVERLAY', 'ALIGN', 'CHECK', 'MOVE', 'RESTORE', 'EXIT')
    else:
        actions = ('LOAD', 'EXIT')
    return tuple((_PREFIX + a, ('关闭参照吸附' if state.snap else '启用参照吸附') if a == 'SNAP' else _titles[a])
                 for a in actions)


def selected(context, mode):
    state = _state(context)
    if state is None:
        return False
    if mode == TOOL:
        return True
    action = mode.removeprefix(_PREFIX)
    if action == 'SNAP':
        return state.snap
    if action in {'ORIGINAL', 'CURRENT', 'OVERLAY'}:
        rec = _record(context.scene)
        return bool(rec and rec['mode'] == action)
    return state.task == action


def dispatch(context, mode):
    if mode == TOOL:
        bpy.ops.gpw.design_reference_tool('INVOKE_DEFAULT')
        return
    action = mode.removeprefix(_PREFIX)
    if action == 'LOAD':
        bpy.ops.gpw.design_reference_import('INVOKE_DEFAULT')
    elif action == 'RECORDS':
        bpy.ops.wm.call_menu(name=GPW_MT_design_reference.bl_idname)
    elif action in {'NUMBERS', 'OPACITY'}:
        bpy.ops.gpw.design_reference_numbers('INVOKE_DEFAULT', action=action)
    else:
        bpy.ops.gpw.design_reference_action(action=action)


def _program():
    global _shader
    if _shader is not None:
        return _shader
    vary = gpu.types.GPUStageInterfaceInfo('gpw_reference_uv')
    vary.smooth('VEC2', 'uv')
    info = gpu.types.GPUShaderCreateInfo()
    info.push_constant('MAT4', 'mvp')
    info.push_constant('FLOAT', 'opacity')
    info.push_constant('INT', 'premultiplied')
    info.sampler(0, 'FLOAT_2D', 'sourceImage')
    info.vertex_in(0, 'VEC2', 'pos')
    info.vertex_in(1, 'VEC2', 'texCoord')
    info.vertex_out(vary)
    info.fragment_out(0, 'VEC4', 'fragColor')
    info.vertex_source('void main(){ uv=texCoord; gl_Position=mvp*vec4(pos,0.0,1.0); }')
    # The viewport framebuffer applies the display transfer. Leave the sampled RGB linear.
    info.fragment_source('''
        void main(){
            vec4 t=texture(sourceImage,uv);
            vec3 c=max(vec3(0.0),t.rgb);
            if(premultiplied!=0 && t.a>0.0) c/=t.a;
            fragColor=vec4(c,t.a*opacity);
        }''')
    _shader = gpu.shader.create_from_info(info)
    return _shader


def _texture(context, rec, offset, alpha):
    from . import design_reference as core
    w, h = rec['width'], rec['height']
    points = [core.image_to_screen(context, rec['id'], p) for p in ((0,h),(w,h),(w,0),(0,0))]
    vertices = [(x + offset[0], y + offset[1]) for x, y in points]
    image = core.get_image(context.scene, rec['id'])
    shader = _program()
    batch = batch_for_shader(shader, 'TRIS', {'pos':vertices, 'texCoord':((0,0),(1,0),(1,1),(0,1))},
                             indices=((0,1,2),(0,2,3)))
    shader.bind()
    shader.uniform_float('mvp', gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix())
    shader.uniform_float('opacity', alpha)
    shader.uniform_int('premultiplied', int(image.alpha_mode == 'PREMUL'))
    shader.uniform_sampler('sourceImage', gpu.texture.from_image(image))
    batch.draw(shader)


def _image_step(state):
    return state.task in {'ALIGN', 'CHECK'} and not state.result and len(state.points) % 2 == 0


def _prompt(state):
    if state.task in {'ALIGN', 'CHECK'}:
        if state.result:
            return _deviation(state.result)
        letter = 'C' if state.task == 'CHECK' else 'AB'[min(1, len(state.points)//2)]
        return f'点原图上的 {letter}' if _image_step(state) else f'点试衣模型上对应的 {letter}'
    if state.task == 'MOVE':
        return '左键拖图 · 滚轮围绕指针缩放 · 中键绕看'
    return ''


def _deviation(result):
    dx, dy = result['delta_px']
    return f"偏差 {result['distance_px']:.2f} 原图 px · 图高 {result['height_percent']:.2f}% · Δx {dx:+.1f}, Δy {dy:+.1f}"


def _mark(context, p, label, color, chosen=False):
    if not placement_handles.visible_area(context.region, context.area)(p, 7):
        return
    placement_view._screen_ring(p, 8 if chosen else 6, (.035,.04,.06,1.), 4.)
    placement_view._screen_ring(p, 8 if chosen else 6, color, 2.)
    if chosen:
        placement_view._screen_disk(p, 2.5, color)
    canvas.draw_label(label, p[0]+11, p[1]+9, color=color, background=True,
                      limit=placement_view.overlay_width(context, context.region, p[1]+9))


def _draw():
    from . import design_reference as core
    ctx = bpy.context
    state = _state(ctx)
    if state is None:
        return
    rec = _record(ctx.scene)
    label = _prompt(state)
    notice = state.hint
    old_blend = gpu.state.blend_get()
    gpu.state.blend_set('ALPHA')
    try:
        if rec and rec.get('transform'):
            _sync_projection(ctx, state, rec)
            mode = rec['mode']
            if state.result or (state.task == 'MOVE' and mode == 'CURRENT'):
                mode = 'OVERLAY'
            elif state.task in {'CHECK', 'ALIGN'}:
                mode = 'ORIGINAL' if _image_step(state) else 'CURRENT'
            if mode == 'ORIGINAL':
                w,h = ctx.region.width,ctx.region.height
                canvas._paint(canvas._batch('TRIS', [(0,0,0),(w,0,0),(w,h,0),(0,0,0),(w,h,0),(0,h,0)]),
                              (.035,.045,.055,1.))
            if mode != 'CURRENT':
                _texture(ctx, rec, state.offset, 1. if mode == 'ORIGINAL' else rec['opacity'])
            matches = core.view_matches(ctx, rec['view'])
            if not matches:
                notice = '当前取景有变化 · 点「回到对照视角」可继续同机位比较。'
            if matches and rec.get('alignment') and mode in {'OVERLAY','ORIGINAL'} and not state.task:
                for letter, xy in zip('AB', rec['alignment']['image_px']):
                    _mark(ctx, core.image_to_screen(ctx, rec['id'], xy), f'对齐 {letter}', _IMAGE, True)
            if matches and state.task in {'CHECK', 'ALIGN'} and not state.result and state.snap:
                clear = placement_handles.visible_area(ctx.region, ctx.area)
                if not _image_step(state):
                    dots = [(pos,'point-idle') for pos, _ in state.outline if clear(pos, 6)]
                    point_marks.draw(point_marks.batch(dots))
                if state.guide:
                    _draw_guide(state.guide, clear)
            for i, (image_point, observed) in enumerate(state.points):
                image_side = image_point is not None
                if (image_side and mode != 'CURRENT') or (not image_side and mode != 'ORIGINAL' and matches):
                    p = core.image_to_screen(ctx, rec['id'], image_point if image_side else observed)
                    letter = 'C' if state.task == 'CHECK' else 'AB'[min(1, i//2)]
                    _mark(ctx, p, ('图 ' if image_side else '模型 ') + letter, _IMAGE if image_side else _MODEL, True)
            if matches and state.hover and state.task in {'CHECK','ALIGN'} and not state.result:
                _mark(ctx, state.hover[0], state.hover[1], _IMAGE if _image_step(state) else _MODEL)
            if state.result:
                a = core.image_to_screen(ctx, rec['id'], state.result['image_px'])
                b = core.image_to_screen(ctx, rec['id'], state.result['observed_image_px'])
                placement_view._screen_lines([(a,b)], _MODEL, 2.)
            if not label:
                label = rec['name'] + ' · ' + _titles[mode]
        elif not label:
            label = '从本地导入设计图 · 原图将打包到当前工程'
    except (ValueError, RuntimeError, ReferenceError) as exc:
        notice = str(exc)
    finally:
        gpu.state.blend_set(old_blend)
    for msg, y in ((label,81),(notice,58)):
        canvas.draw_label(msg, 15, y, size=13, color=_IMAGE, background=True,
                          limit=placement_view.overlay_width(ctx, ctx.region, y))


def _draw_guide(guide, clear):
    origin, end = guide
    dx, dy = end[0]-origin[0], end[1]-origin[1]
    span = hypot(dx,dy)
    if span < 1.:
        return
    ux,uy = dx/span,dy/span
    length = min(45., span)
    tail = (end[0]-ux*length, end[1]-uy*length)
    head = (origin[0]+ux*min(length,17.), origin[1]+uy*min(length,17.))
    segments = [(a,b) for a,b in ((tail,end),(origin,head)) if clear(a) and clear(b)]
    if segments:
        placement_view._screen_lines(segments, (.04,.06,.08,1.), 4.)
        placement_view._screen_lines(segments, _IMAGE, 1.7)


def _sync_projection(context, state, rec):
    if state.task not in {'ALIGN', 'CHECK'} or state.result:
        return
    from . import design_reference as core
    region = context.region
    stamp = (region.as_pointer(), region.width, region.height,
             tuple(v for row in context.region_data.perspective_matrix for v in row))
    if stamp == state.projection:
        return
    state.projection = stamp
    state.hover, state.guide, state.outline = None, None, ()
    if state.points and not _image_step(state) and state.snap:
        pixel = core.image_to_screen(context, rec['id'], state.points[-1][0])
        document = api.view(context.scene)
        hit = surface_pen_core.pick_view(context, document, pixel)
        state.outline = _outline_candidates(context, document, pixel, hit, state)


def _constrain(pixel, anchors):
    x,y = pixel
    choices = []
    for a,b in anchors:
        dx,dy = x-a,y-b
        length = hypot(dx,dy)
        if length <= 7.:
            choices.append((0,length,0.,(a,b),'已有点',None))
            continue
        for ux,uy,title in ((1.,0.,'水平对齐'), (0.,1.,'竖直对齐'),
                            (_DIAGONAL,_DIAGONAL,'+45° 对齐'),
                            (_DIAGONAL,-_DIAGONAL,'−45° 对齐')):
            error = abs(dx*uy-dy*ux)
            if error <= 5.:
                along = dx*ux+dy*uy
                end = (a+along*ux, b+along*uy)
                choices.append((1,error,length,end,title,((a,b),end)))
    if choices:
        choice = min(choices, key=lambda option: option[:3])
        return choice[3:]
    return pixel, '', None


def _candidate(context, state, rec, pixel):
    from . import design_reference as core
    image_side = _image_step(state)
    state.guide = None
    anchors = []
    if rec.get('alignment') and state.task == 'ALIGN':
        anchors.extend(core.image_to_screen(context, rec['id'], p) for p in rec['alignment']['image_px'])
    for image, observed in state.points:
        if image_side and image is not None:
            anchors.append(core.image_to_screen(context, rec['id'], image))
        elif not image_side and observed is not None:
            anchors.append(core.image_to_screen(context, rec['id'], observed))
    label = '原图取点' if image_side else '模型取点'
    document = api.view(context.scene)
    if not image_side and state.snap:
        hit = surface_pen_core.pick_view(context, document, pixel)
        state.outline = _outline_candidates(context, document, pixel, hit, state)
        for pos, point_name in state.outline:
            if hypot(pos[0]-pixel[0], pos[1]-pixel[1]) <= 8.:
                return pos, '裁片点 ' + point_name, None
        anchors.extend(pos for pos,_ in state.outline)
    else:
        state.outline = ()
    if state.snap and anchors:
        position, constrained, state.guide = _constrain(pixel, anchors)
        label = constrained or label
    else:
        position = pixel
    if image_side:
        a,b = core.screen_to_image(context, rec['id'], position)
        if not (0 <= a <= rec['width'] and 0 <= b <= rec['height']):
            raise ValueError('请在原图范围内选点。')
        return position,label,(a,b)
    if not state.snap or position != pixel:
        hit = surface_pen_core.pick_view(context, document, position)
        if hit.world is None and position != pixel:
            # A projected line can leave the visible cloth at a silhouette.
            position, label, state.guide = pixel, '模型取点', None
            hit = surface_pen_core.pick_view(context, document, pixel)
    if hit.world is None:
        raise ValueError('请点可见人台或裁片表面。' if hit.status != 'RUNNING' else '请先暂停模拟再取模型点。')
    return position,label,None


def _outline_candidates(context, document, pixel, hit, state):
    from . import surface_pen_guides as guides
    if hit.status in {'RUNNING','STALE'}:
        return ()
    pid = hit.piece_id if hit.status == 'HIT' else None
    ids = guides.visible_ids(context, document)
    if not pid and len(ids) == 1:
        pid = ids[0]
    if not pid:
        x,y = pixel
        for dx,dy in ((8,0),(-8,0),(0,8),(0,-8),(25,0),(-25,0),(0,25),(0,-25)):
            nearby = surface_pen_core.pick_view(context, document, (x+dx,y+dy))
            if nearby.status == 'HIT':
                pid = nearby.piece_id
                break
    if not pid:
        pid = state.nearby_piece if state.nearby_piece in ids else None
    if not pid:
        return ()
    state.nearby_piece = pid
    piece = document['pieces'][pid]
    towards = hit.paper if hit.piece_id == pid else None
    # The existing pen cache follows paper revision, simulation frame, view and visibility.
    query = guides._Query(context, document, pid, towards or (0.,0.), pixel)
    cache, _ = query._viewport_cache()
    if 'design_outline' not in cache:
        projected = []
        for index, point in enumerate(piece['points']):
            xy = (point['x'],point['y'])
            point_px = query.at(xy)
            if point_px is not None:
                projected.append((tuple(point_px),index,xy))
        cache['design_outline'] = projected
    def distance(entry):
        return hypot(entry[0][0]-pixel[0], entry[0][1]-pixel[1])
    visible = []
    for point_px,index,xy in nsmallest(14, cache['design_outline'], key=distance):
        if not hit.piece_id and len(ids)>1 and distance((point_px,index,xy))>120.:
            break
        checked = guides.visible_boundary(context, document, pid, xy, piece['edges'][index]['id'],
                                          ids=ids, towards=towards)
        if checked is not None:
            visible.append((tuple(checked),piece['points'][index]['id']))
            if len(visible)==7:
                break
    return tuple(visible)


def _take(context, state, rec, pixel):
    from . import design_reference as core
    if not core.view_matches(context, state.view):
        raise ValueError('取点途中视角已改变，请先回到对照视角。')
    screen, _, image = _candidate(context, state, rec, pixel)
    observed = None if image is not None else core.screen_to_image(context, rec['id'], screen)
    picked = (image, observed)
    if state.task == 'CHECK' and rec.get('alignment'):
        value = image if image is not None else observed
        if any(hypot(value[0]-a,value[1]-b) < 1. for a,b in rec['alignment']['image_px']):
            raise ValueError('此点已用于双点对齐，请另选独立的第三处标志。')
    combined = state.points + [picked]
    if state.task == 'ALIGN' and len(combined) == 4:
        targets = [core.image_to_screen(context, rec['id'], combined[i][1]) for i in (1,3)]
        core.align(context, rec['id'], [combined[0][0],combined[2][0]], targets, actor='ui')
        core.set_display(context.scene, rec['id'], mode='OVERLAY', actor='ui')
        _reset(state)
        state.hint = '两点已对齐 · 可用独立的第三点复量。'
    elif state.task == 'CHECK' and len(combined) == 2:
        state.result = core.measure(context, rec['id'], combined[0][0], screen, actor='ui')
        state.points = combined
        state.hover, state.hint = None, ''
    else:
        state.points, state.hover, state.hint = combined, None, ''
        state.outline, state.guide = (), None
        if state.snap and not _image_step(state):
            document = api.view(context.scene)
            hit = surface_pen_core.pick_view(context, document, pixel)
            state.outline = _outline_candidates(context, document, pixel, hit, state)


def _operation(context, state, action):
    from . import design_reference as core
    rec = _record(context.scene)
    if action in {'MORE', 'RETURN'}:
        state.settings_open = action == 'MORE'
        return
    if action == 'EXIT':
        _close(context.scene)
        return
    if action in {'DONE','CANCEL'}:
        _reset(state)
        return
    if action == 'SNAP':
        state.snap = not state.snap
        state.hover, state.outline, state.guide = None, (), None
        return
    if not rec:
        raise ValueError('请先导入本地设计图。')
    ident = rec['id']
    if action in {'ORIGINAL','CURRENT','OVERLAY'}:
        core.set_display(context.scene, ident, mode=action, actor='ui')
    elif action == 'SAVE_VIEW':
        core.save_view(context, ident, actor='ui')
        state.hint = '已记住当前取景。'
    elif action == 'RESTORE':
        core.restore_view(context, rec['view'], actor='ui')
        state.hint = '已回到对照视角。'
    elif action in {'ALIGN','CHECK','MOVE'}:
        if action in {'ALIGN','CHECK'} and not core.view_matches(context, rec['view']):
            raise ValueError('请先恢复对照视角，或在设置中记住当前视角。')
        _reset(state, action)
        state.view = core.capture_view(context)
    elif action == 'BACK':
        if state.points:
            state.points.pop()
        state.result, state.hover, state.hint = None, None, ''
        state.outline, state.guide = (), None
    elif action == 'STORE' and state.result and len(state.points) == 2:
        name = '偏差 ' + str(len(rec['measurements']) + 1)
        model_px = core.image_to_screen(context, ident, state.points[1][1])
        value = core.measure(context, ident, state.points[0][0], model_px, name=name, actor='ui')
        _reset(state)
        state.hint = f'已保存{name} · ' + _deviation(value)


def _close(scene):
    if _sessions.pop(scene.session_uid, None) and scene.gpw_ui.tool == 'SELECT':
        api.set_edit_lock(scene, False)


class GPW_OT_design_reference_action(bpy.types.Operator):
    bl_idname = 'gpw.design_reference_action'
    bl_label = '设计图对照操作'
    bl_description = '调整参考设计图的透明度、对齐机位、标记偏差点或退出对照模式'
    action: StringProperty()
    ref_id: StringProperty()

    def execute(self, context):
        try:
            with _right_window(context):
                state = _state(context)
                if self.ref_id:
                    from . import design_reference as core
                    rec = core.select(context.scene, self.ref_id, actor='ui')
                    if rec['transform'] is None:
                        core.initialize(context, self.ref_id, actor='ui')
                    _reset(state)
                else:
                    _operation(context, state, self.action)
                context.area.tag_redraw()
            return {'FINISHED'}
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}


class GPW_OT_design_reference_import(bpy.types.Operator):
    bl_idname = 'gpw.design_reference_import'
    bl_label = '导入并打包设计图'
    bl_description = '选择本地原图，按原像素比例显示，并将源文件打包到当前工程'
    filepath: StringProperty(subtype='FILE_PATH')
    directory: StringProperty(subtype='DIR_PATH', options={'HIDDEN'})
    filename: StringProperty(subtype='FILE_NAME', options={'HIDDEN'})
    filter_glob: StringProperty(default='*.png;*.jpg;*.jpeg', options={'HIDDEN'})

    def invoke(self, context, _event):
        directory = self.directory or str(Path(bpy.data.filepath).parent if bpy.data.filepath else Path.home())
        self.directory = join(directory, '')
        self.filename = ''
        self.filepath = self.directory
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        from . import design_reference as core
        try:
            with _right_window(context):
                rec = core.import_image(context.scene, bpy.path.abspath(self.filepath), actor='ui')
                core.initialize(context, rec['id'], actor='ui')
                if (_record(context.scene) or {}).get('id') != rec['id']:
                    core.select(context.scene, rec['id'], actor='ui')
                state = _state(context)
                _reset(state)
                state.hint = f"原图已打包 · {rec['width']} × {rec['height']} px"
                context.area.tag_redraw()
            return {'FINISHED'}
        except (OSError, ValueError, RuntimeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class GPW_OT_design_reference_numbers(bpy.types.Operator):
    bl_idname = 'gpw.design_reference_numbers'
    bl_label = '设计图数值设置'
    bl_description = '按数值精确设置设计参考图的缩放、偏移与不透明度参数'
    action: StringProperty()
    opacity: FloatProperty(name='图像不透明度', subtype='FACTOR', min=0., max=1., default=.5)
    dx: FloatProperty(name='右移 (视口 px)', precision=2)
    dy: FloatProperty(name='上移 (视口 px)', precision=2)
    scale: FloatProperty(name='等比倍率', min=.001, default=1., precision=4)
    rotation: FloatProperty(name='逆时针旋转 (°)', precision=2)

    def invoke(self, context, _event):
        rec = _record(context.scene)
        if not rec:
            return {'CANCELLED'}
        self.opacity = rec['opacity']
        return context.window_manager.invoke_props_dialog(self, width=260, title=_titles[self.action])

    def draw(self, context):
        props = ('opacity',) if self.action == 'OPACITY' else ('dx','dy','scale','rotation')
        for prop in props:
            self.layout.prop(self, prop)

    def execute(self, context):
        from . import design_reference as core
        try:
            with _right_window(context):
                ident = _record(context.scene)['id']
                if self.action == 'OPACITY':
                    core.set_display(context.scene, ident, mode='OVERLAY', opacity=self.opacity, actor='ui')
                else:
                    core.set_transform(context, ident, offset_px=(self.dx,self.dy), scale=self.scale,
                                       rotation_deg=self.rotation, actor='ui')
                context.area.tag_redraw()
            return {'FINISHED'}
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}


class GPW_MT_design_reference(bpy.types.Menu):
    bl_idname = 'GPW_MT_design_reference'
    bl_label = '原图与偏差记录'

    def draw(self, context):
        from . import design_reference as core
        layout = self.layout
        layout.operator_context = 'INVOKE_DEFAULT'
        for rec in core.read(context.scene)['references'].values():
            layout.operator('gpw.design_reference_action', text=rec['name'], icon='IMAGE_DATA').ref_id = rec['id']
        rec = _record(context.scene)
        if rec and rec['measurements']:
            layout.separator()
            for name, item in rec['measurements'].items():
                layout.label(text=name + ' · ' + _deviation(item))


class GPW_OT_design_reference_tool(bpy.types.Operator):
    bl_idname = 'gpw.design_reference_tool'
    bl_label = '设计图对照'
    bl_description = '在当前右窗用打包原图对齐试衣画面并比较独立标志点'

    @classmethod
    def poll(cls, context):
        return workspace.role(context) == '3D' and context.mode == 'OBJECT'

    def invoke(self, context, _event):
        from . import body_section_ui, mirror_ui
        if active(context):
            return {'FINISHED'}
        if (context.scene.session_uid in _sessions or workspace._has_pending(context) or mirror_ui.current(context)
                or body_section_ui.active(context)):
            self.report({'WARNING'}, '请先完成或退出当前工具，再进行设计图对照。')
            return {'CANCELLED'}
        workspace.set_tool(context, 'SELECT')
        self.scene_uid = context.scene.session_uid
        self.state = _State(context.window.as_pointer(), context.area.as_pointer(),
                            workspace_id=context.workspace.as_pointer(), space_id=context.area.spaces.active.as_pointer())
        _sessions[self.scene_uid] = self.state
        api.set_edit_lock(context.scene, True)
        rec = _record(context.scene)
        if rec and rec['transform'] is None:
            from . import design_reference as core
            try:
                with _right_window(context):
                    core.initialize(context, rec['id'], actor='ui')
            except ValueError as exc:
                _close(context.scene)
                self.report({'WARNING'}, str(exc))
                return {'CANCELLED'}
        context.area.tag_redraw()
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        state = self.state
        if _sessions.get(self.scene_uid) is not state:
            return {'FINISHED','PASS_THROUGH'}
        win = context.window
        if (win.as_pointer() == state.window and win.workspace.as_pointer() == state.workspace_id
                and win.scene.session_uid == self.scene_uid and win.scene.gpw_ui.tool == 'SELECT'):
            # Blender can continue to deliver modal events with the Area in which the operator started.
            # The visible editor and its WINDOW region are the authority for both hit testing and drawing.
            area = next((a for a in win.screen.areas if _owns_area(state, a)), None)
            if area is not None:
                region = next((r for r in area.regions if r.type == 'WINDOW'), None)
                if region is not None:
                    with context.temp_override(window=win, area=area, region=region):
                        return self._viewport_event(context, event, area, region)
            if win.screen.show_fullscreen or any(a.type == 'FILE_BROWSER' for a in win.screen.areas):
                return {'PASS_THROUGH'}
        owner = next((s for s in bpy.data.scenes if s.session_uid==self.scene_uid), None)
        if owner is not None:
            _close(owner)
        return {'FINISHED','PASS_THROUGH'}

    def _viewport_event(self, context, event, area, region):
        from . import design_reference as core, spatial_toolbar
        state = self.state
        px = (event.mouse_x-region.x,event.mouse_y-region.y)
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE' and state.pressed_button:
            pressed, state.pressed_button = state.pressed_button, None
            if canvas._inside_canvas(event, area, region):
                with context.temp_override(region=region):
                    if any(action == pressed and spatial_toolbar.in_rectangles(px, (rect,))
                           for action, _, rect in spatial_toolbar.rows(context)):
                        dispatch(context, pressed)
            area.tag_redraw()
            return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE' and state.drag:
            start = state.drag
            shift = state.offset
            if canvas._inside_canvas(event, area, region) and placement_handles.visible_area(region, area)(px):
                shift = _translation(state, start, px)
            state.drag, state.offset = None, (0.,0.)
            try:
                with context.temp_override(region=region):
                    rec = _record(context.scene)
                    core.set_transform(context, rec['id'], offset_px=shift, actor='ui')
            except ValueError as exc:
                state.hint = str(exc)
            area.tag_redraw()
            return {'RUNNING_MODAL'}
        if not canvas._inside_canvas(event,area,region):
            return {'PASS_THROUGH'}
        if event.type == 'ESC' and event.value == 'PRESS':
            if state.task or state.settings_open:
                _reset(state)
            else:
                _close(context.scene)
                area.tag_redraw()
                return {'FINISHED'}
            area.tag_redraw()
            return {'RUNNING_MODAL'}
        with context.temp_override(region=region):
            if spatial_toolbar.blocks(region,area,px):
                if event.type == 'LEFTMOUSE' and event.value=='PRESS':
                    state.pressed_button = next((action for action, _, rect in spatial_toolbar.rows(context)
                                                 if spatial_toolbar.in_rectangles(px, (rect,))), None)
                    return {'RUNNING_MODAL'}
                return {'PASS_THROUGH'}
            if not placement_handles.visible_area(region,area)(px):
                return {'PASS_THROUGH'}
            try:
                rec = _record(context.scene)
                if rec and state.task == 'MOVE':
                    if event.type in {'WHEELUPMOUSE','WHEELDOWNMOUSE'} and event.value=='PRESS':
                        core.set_transform(context,rec['id'],scale=1.1 if event.type=='WHEELUPMOUSE' else 1/1.1,
                                           pivot_px=px, actor='ui')
                    elif event.type=='LEFTMOUSE' and event.value=='PRESS' and not event.alt:
                        p = core.screen_to_image(context,rec['id'],px)
                        if 0<=p[0]<=rec['width'] and 0<=p[1]<=rec['height']:
                            state.drag = px
                        else:
                            state.hint = '请从设计图内开始拖移。'
                    elif event.type=='MOUSEMOVE' and state.drag:
                        state.offset = _translation(state,state.drag,px)
                    else:
                        return {'PASS_THROUGH'}
                elif rec and state.task in {'CHECK','ALIGN'} and not state.result:
                    _sync_projection(context, state, rec)
                    if event.type=='MOUSEMOVE':
                        q,mark,_ = _candidate(context,state,rec,px)
                        state.hover,state.hint = (q,mark),''
                    elif event.type=='LEFTMOUSE' and event.value=='PRESS' and not event.alt:
                        _take(context,state,rec,px)
                    else:
                        return {'PASS_THROUGH'}
                elif event.type=='LEFTMOUSE' and not event.alt:
                    return {'RUNNING_MODAL'}
                else:
                    return {'PASS_THROUGH'}
            except (ValueError,RuntimeError) as exc:
                state.hover,state.hint = None,str(exc)
        area.tag_redraw()
        return {'RUNNING_MODAL'}


def _translation(state, origin, cursor):
    dx,dy = cursor[0]-origin[0], cursor[1]-origin[1]
    if state.snap:
        if abs(dx) <= 5 and abs(dy) > abs(dx):
            return 0.,dy
        if abs(dy) <= 5:
            return dx,0.
    return dx,dy


@persistent
def _clear(*_):
    for scene in bpy.data.scenes:
        _close(scene)
    _sessions.clear()


def register():
    global _draw_handle
    try:
        for cls in (GPW_OT_design_reference_action,GPW_OT_design_reference_import,GPW_OT_design_reference_numbers,
                    GPW_MT_design_reference,GPW_OT_design_reference_tool):
            bpy.utils.register_class(cls)
            _classes.append(cls)
        _draw_handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW','POST_PIXEL')
        for handlers in (bpy.app.handlers.load_pre,bpy.app.handlers.undo_pre,bpy.app.handlers.redo_pre):
            handlers.append(_clear)
    except Exception:
        unregister()
        raise


def unregister():
    global _draw_handle, _shader
    for handlers in (bpy.app.handlers.load_pre,bpy.app.handlers.undo_pre,bpy.app.handlers.redo_pre):
        if _clear in handlers:
            handlers.remove(_clear)
    _clear()
    if _draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle,'WINDOW')
        _draw_handle = None
    while _classes:
        bpy.utils.unregister_class(_classes.pop())
    _shader = None
