"""Interactive dart placement, editing and transfer on the pattern workspace."""
from dataclasses import dataclass, field
from math import hypot
from uuid import uuid4

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty

from . import api, canvas, dart_geometry, geometry, internal_ui, live_cloth, placement_view, seam_ui, snapping, workspace

TOOL = 'DART'
INK = (.29, .83, .94, 1.)
PICK = (1., .75, .23, 1.)
EDGE = (.42, .96, .66, 1.)
FOLD = (.95, .98, 1., 1.)
RIM = (.035, .055, .075, .95)
ERROR = (1., .46, .36, 1.)
_fields = ('dart_name', 'along_mm', 'width_mm', 'depth_mm', 'tip_offset_mm', 'fold_side', 'enabled',
           'target_along_mm', 'pivot_x', 'pivot_y', 'stationary_side', 'tip_setback_mm')
_states = {}


@dataclass
class Draft:
    piece: str = ''
    ident: str = ''
    edge: str = ''
    target: str = ''
    phase: str = 'PICK'
    revision: int = -1
    hover: object = None
    hover_caption: str = ''
    hover_leg: tuple = ()
    pivot_hover: object = None
    preview: dict = field(default_factory=dict)
    message: str = ''
    error: str = ''
    changing: bool = False
    archive: dict = field(default_factory=dict)
    archive_revision: int = -1


def _state(scene):
    return _states.setdefault(scene.session_uid, Draft())


def pending(context):
    if not context.scene:
        return False
    state = _states.get(context.scene.session_uid)
    return bool(state and state.phase in {'EDIT', 'MOUTH', 'TIP', 'TARGET', 'PIVOT', 'TRANSFER', 'DELETE'})


def _updated(_, context):
    if context is None or context.scene is None:
        return
    state = _states.get(context.scene.session_uid)
    if state and not state.changing and state.phase in {'EDIT', 'TRANSFER'}:
        refresh(context)


def _number(name, default=0., minimum=-1000000.):
    return FloatProperty(name=name, default=default, min=minimum, precision=3,
                         options={'SKIP_SAVE'}, update=_updated)


class GPW_DartSettings(bpy.types.PropertyGroup):
    dart_name: StringProperty(name='省道名', default='边省', options={'SKIP_SAVE'}, update=_updated)
    along_mm: _number('省口中心沿边 mm', 0., 0.)
    width_mm: _number('省宽 mm', 20., .001)
    depth_mm: _number('省深 mm', 50., .001)
    tip_offset_mm: _number('省尖横向偏移 mm')
    fold_side: EnumProperty(name='倒向', items=[('A','单侧 A',''),('B','单侧 B','')], options={'SKIP_SAVE'}, update=_updated)
    enabled: BoolProperty(name='参与真实试缝', default=True, options={'SKIP_SAVE'}, update=_updated)
    target_along_mm: _number('新口中心沿边 mm', 0., 0.)
    pivot_x: _number('枢轴 X mm')
    pivot_y: _number('枢轴 Y mm')
    stationary_side: EnumProperty(name='固定岸', items=[('A','固定 A',''),('B','固定 B','')], options={'SKIP_SAVE'}, update=_updated)
    tip_setback_mm: _number('新省尖退量 mm', 0., 0.)


def _assign(context, **values):
    state = _state(context.scene)
    state.changing = True
    try:
        for key, value in values.items():
            if key == 'name':
                key = 'dart_name'
            if key in _fields:
                setattr(context.scene.gpw_dart, key, value)
    finally:
        state.changing = False


def _payload(scene):
    s, f = _state(scene), scene.gpw_dart
    if s.phase == 'DELETE':
        return 'delete', {'id':s.ident}
    if s.phase == 'TRANSFER':
        return 'transfer', dict(id=s.ident, target_edge_id=s.target, target_along_mm=f.target_along_mm,
                                pivot_mm=[f.pivot_x,f.pivot_y], stationary_side=f.stationary_side,
                                tip_setback_mm=f.tip_setback_mm)
    if s.phase != 'EDIT':
        raise ValueError('请先选定新省口与枢轴。')
    return 'upsert', dict(id=s.ident, name=f.dart_name, edge_id=s.edge, along_mm=f.along_mm,
                          width_mm=f.width_mm, depth_mm=f.depth_mm, tip_offset_mm=f.tip_offset_mm,
                          fold_side=f.fold_side, enabled=f.enabled)


def _guard(context, state):
    if api.view(context.scene)['revision'] != state.revision:
        raise ValueError('纸样已经更改，请取消预览，重新选择省道。')
    if workspace.is_locked(context,state.piece,'2D'):
        raise ValueError('裁片已锁定，请解锁后编辑。')
    if live_cloth.state(context.scene) == 'RUNNING':
        raise ValueError('请先暂停试缝，再编辑省道。')


def refresh(context):
    s = _state(context.scene)
    s.preview, s.error = {}, ''
    try:
        _guard(context,s)
        operation, record = _payload(context.scene)
        s.preview = api.preview_dart(context.scene, s.piece, record, operation=operation, actor='ui', expected_revision=s.revision)
    except (ValueError, KeyError, RuntimeError) as exc:
        s.error = str(exc)
    canvas.redraw(context)
    return bool(s.preview)


def _clear_preview(context, keep=True):
    scene = context.scene
    s = _state(scene)
    entry = api.view(scene)['pieces'].get(s.piece,{}).get('darts',{}).get(s.ident)
    if not keep or not entry:
        s.piece = s.ident = s.edge = ''
    s.phase = 'SELECTED' if keep and entry else 'PICK'
    s.preview, s.error, s.target = {}, '', ''
    s.hover = s.pivot_hover = None
    s.hover_leg = ()
    s.message = ''
    canvas.redraw(context)


def resolve(context, finish):
    if not finish:
        _clear_preview(context)
        return True
    if not refresh(context):
        return False
    s = _state(context.scene)
    operation, record = _payload(context.scene)
    try:
        api.commit_dart(context.scene, s.piece, record, operation=operation, actor='ui',
                        expected_revision=s.revision, expected_signature=s.preview['signature'])
    except (ValueError, KeyError, RuntimeError) as exc:
        s.error=str(exc)
        canvas.redraw(context)
        return False
    _clear_preview(context,keep=operation!='delete')
    s.message = {'upsert':'已保存省道','transfer':'已完成全量转省','delete':'已删除省道'}[operation]
    workspace.clear_session_recovery(context.scene)
    return True


def _saved(scene, doc, pid, ident):
    s = _state(scene)
    if s.archive_revision != doc['revision']:
        s.archive.clear()
        s.archive_revision = doc['revision']
    key = pid, ident
    if key not in s.archive:
        record = doc['pieces'][pid]['darts'][ident]
        try:
            result = dart_geometry.resolve(doc['pieces'][pid], record)
        except (KeyError, ValueError):
            result = {}
        s.archive[key] = result
    return s.archive[key]


def _existing(context):
    s=_state(context.scene)
    doc=api.view(context.scene)
    record=doc['pieces'].get(s.piece,{}).get('darts',{}).get(s.ident)
    if record is None:
        raise ValueError('请先点选一条已有省腿。')
    return s, doc, record


def _choose(context, pid, ident):
    if not workspace.request_selection(context,pid):
        return
    s=_state(context.scene)
    s.piece,s.ident,s.phase=pid,ident,'SELECTED'
    s.preview,s.error,s.message={},'',''
    canvas.redraw(context)


def _start_insert(context,hit):
    if not workspace.request_selection(context,hit.piece):
        return
    s=_state(context.scene)
    s.piece,s.edge,s.ident=hit.piece,hit.edge,'dart_'+uuid4().hex[:12]
    s.phase,s.revision='EDIT',api.view(context.scene)['revision']
    _assign(context,name='边省',along_mm=hit.mm)
    refresh(context)


def action(context, operation):
    s=_state(context.scene)
    if operation=='ENTER':
        workspace.set_tool(context,TOOL)
    elif operation=='EXIT':
        workspace.set_tool(context,'SELECT')
    elif operation=='CANCEL':
        _clear_preview(context)
    elif operation=='CONFIRM':
        return resolve(context,True)
    elif operation=='PARAMS':
        workspace.toggle_shelf(context,'3D',show=True)
    elif operation=='NEW':
        _clear_preview(context,False)
    elif operation in {'MOUTH', 'TIP'}:
        s.phase = operation
        s.hover = s.pivot_hover = None
        s.hover_leg = ()
    elif operation=='BACK':
        s.phase = 'EDIT'
        refresh(context)
    elif operation=='USE_TIP':
        s.phase='TRANSFER'
        refresh(context)
    else:
        s,doc,record=_existing(context)
        s.revision=doc['revision']
        s.edge=record['edge_id']
        s.error,s.message='',''
        if operation=='EDIT':
            s.phase='EDIT'
            _assign(context,**record)
            refresh(context)
        elif operation=='TRANSFER':
            tip=_saved(context.scene,doc,s.piece,s.ident).get('tip')
            if tip is None:
                raise ValueError('原省尖无有效位置。')
            s.phase,s.target,s.preview='TARGET','',{}
            _assign(context,pivot_x=tip[0],pivot_y=tip[1],tip_setback_mm=0.)
        elif operation=='DELETE':
            s.phase='DELETE'
            refresh(context)
    canvas.redraw(context)
    return True


class GPW_OT_dart_action(bpy.types.Operator):
    bl_idname='gpw.dart_action'
    bl_label='省道操作'
    bl_description = '在裁片上放置、调整省尖与省量，或确认与删除省道结构'
    action: StringProperty(options={'HIDDEN','SKIP_SAVE'})

    @classmethod
    def poll(cls,context):
        return workspace.role(context) is not None

    def execute(self,context):
        try:
            return {'FINISHED'} if action(context,self.action) else {'CANCELLED'}
        except (KeyError,ValueError,RuntimeError) as exc:
            _state(context.scene).error=str(exc)
            self.report({'WARNING'},str(exc))
            canvas.redraw(context)
            return {'CANCELLED'}


def _pick_edge(context,pixel,alt):
    s=_state(context.scene)
    doc=api.view(context.scene)
    allowed=None
    if s.phase in {'TARGET', 'MOUTH'}:
        allowed={(s.piece,e['id']) for e in doc['pieces'][s.piece]['edges']}
    hit=seam_ui._pick(context,'2D',pixel,allowed=allowed)
    if hit is None or alt:
        return hit,''
    piece=doc['pieces'][hit.piece]
    idx=next(i for i,e in enumerate(piece['edges']) if e['id']==hit.edge)
    candidates=((0.,'起点'),(hit.length*.5,'中点'),(hit.length,'终点'))
    for mm,label in candidates:
        t=geometry.edge_parameter_at_distance(piece,idx,mm)
        point=internal_ui._paper_pixel(context,piece,geometry.point_at(piece,idx,t))
        if point is not None and snapping.distance(pixel,point)<=8.:
            return seam_ui.Hit(hit.piece,hit.edge,mm,hit.length,hit.reverse),label
    from . import internal_line_snap

    aim = internal_line_snap.aim(context, pixel, hit.piece)
    if aim and aim.alignment:
        aligned = internal_ui._paper_pixel(context, piece, aim.xy)
        if aligned is not None:
            edge_hit = seam_ui._pick(context, '2D', aligned, allowed={(hit.piece, hit.edge)})
            if edge_hit is not None:
                parameter = geometry.edge_parameter_at_distance(piece, idx, edge_hit.mm)
                actual = internal_ui._paper_pixel(context, piece, geometry.point_at(piece, idx, parameter))
                if actual and snapping.distance(actual, aligned) < .3:
                    axes = '/'.join('水平' if g.axis == 'H' else '垂直' for g in aim.alignment.guides)
                    return edge_hit, axes + '对齐'
    return hit, ''


def _pivot(context,pixel,alt):
    s=_state(context.scene)
    doc=api.view(context.scene)
    piece=doc['pieces'][s.piece]
    xy=canvas._paper(context.region,context.region_data,pixel)
    if xy is None:
        return None,''
    local=tuple(a-b for a,b in zip(xy,piece['layout']))
    if alt:
        return local,'自由点'
    current_geo = s.preview.get('geometry')
    if not current_geo and s.ident in piece.get('darts', {}):
        current_geo = _saved(context.scene, doc, s.piece, s.ident)
    candidates = [(current_geo['tip'], '原省尖')] if current_geo else []
    candidates.extend(((p['x'],p['y']),'轮廓点') for p in piece['points'])
    for point,caption in candidates:
        p=internal_ui._paper_pixel(context,piece,point)
        if p is not None and snapping.distance(pixel,p)<=8.:
            return tuple(point),caption
    from . import internal_line_snap

    aim = internal_line_snap.aim(context, pixel, s.piece, origin=candidates[0][0] if candidates else None)
    if aim and (aim.target or aim.alignment):
        return tuple(aim.xy), '对齐' if aim.alignment else '吸附点'
    return tuple(round(v, 3) for v in local), '枢轴 / BP'


def _project(context,doc,pid,xy,role):
    return internal_ui._projector(context,doc,{'piece':pid},role)(xy)[0]


def _leg_paths(context,doc,pid,geo,role):
    if not geo:
        return []
    out=[]
    for key in ('mouth_a','mouth_b','center'):
        a,b=geo[key],geo['tip']
        n=1 if role=='2D' else 8
        path=[_project(context,doc,pid,tuple(x+(y-x)*i/n for x,y in zip(a,b)),role) for i in range(n+1)]
        out.append(path)
    return out


def _leg_hit(context,pixel,role):
    doc=api.view(context.scene)
    best=None
    for pid,piece in doc['pieces'].items():
        if not workspace.is_visible(context,pid,role) or workspace.is_locked(context,pid,role):
            continue
        for ident in piece.get('darts',{}):
            for path in _leg_paths(context,doc,pid,_saved(context.scene,doc,pid,ident),role)[:2]:
                for a,b in zip(path,path[1:]):
                    if a is None or b is None:
                        continue
                    nearest,_=snapping.nearest_on_segment(pixel,a,b)
                    candidate=(snapping.distance(nearest,pixel),pid,ident)
                    if candidate[0]<=9. and (best is None or candidate<best):
                        best=candidate
    return best[1:] if best else ()


def observe(context,pixel,alt=False):
    s=_state(context.scene)
    previous=(s.hover,s.hover_caption,s.hover_leg,s.pivot_hover)
    s.hover,s.hover_caption,s.hover_leg,s.pivot_hover=None,'',(),None
    role=workspace.role(context)
    if pixel is not None and canvas._mark_gutter(context,context.region.width,context.region.height)(pixel):
        if role=='2D' and s.phase in {'PIVOT','TIP'}:
            s.pivot_hover,s.hover_caption=_pivot(context,pixel,alt)
        elif s.phase in {'PICK','SELECTED','TARGET','MOUTH'}:
            if s.phase not in {'TARGET', 'MOUTH'}:
                s.hover_leg=_leg_hit(context,pixel,role)
            if role=='2D' and not s.hover_leg:
                s.hover,s.hover_caption=_pick_edge(context,pixel,alt)
    if previous!=(s.hover,s.hover_caption,s.hover_leg,s.pivot_hover):
        canvas.redraw(context)


def click(context,event,pixel,quick=False):
    if event.type!='LEFTMOUSE' or event.value!='PRESS' or event.ctrl or event.oskey:
        return False
    if not canvas._mark_gutter(context,context.region.width,context.region.height)(pixel):
        return False
    role=workspace.role(context)
    s=_state(context.scene)
    if quick:
        found=_leg_hit(context,pixel,role)
        if not found or event.shift or event.alt:
            return False
        workspace.set_tool(context,TOOL)
        if context.scene.gpw_ui.tool==TOOL:
            _choose(context,*found)
        return True
    observe(context,pixel,event.alt)
    if s.hover_leg:
        _choose(context,*s.hover_leg)
    elif role=='2D':
        if s.phase == 'MOUTH' and s.hover:
            s.edge, s.phase = s.hover.edge, 'EDIT'
            _assign(context, along_mm=s.hover.mm)
            refresh(context)
        elif s.phase == 'TIP' and s.pivot_hover is not None:
            piece = api.view(context.scene)['pieces'][s.piece]
            edge_index = next(i for i, edge in enumerate(piece['edges']) if edge['id'] == s.edge)
            curve = geometry._curve(piece, edge_index)
            t = geometry.edge_parameter_at_distance(piece, edge_index, context.scene.gpw_dart.along_mm)
            tangent = curve.velocity(t)
            speed = hypot(*tangent)
            if speed < 1e-9:
                s.error = '省口切线退化，请重新定位省口。'
                return True
            axis = geometry._scale(tangent, 1. / speed)
            from . import internal_lines
            normal = geometry._scale(geometry._left(axis), internal_lines._winding(piece))
            delta = snapping.subtract(s.pivot_hover, curve.point(t))
            depth = geometry._dot(delta, normal)
            if depth <= 0.:
                s.error = '省尖须在净边内侧。'
                return True
            s.phase = 'EDIT'
            _assign(context, depth_mm=depth, tip_offset_mm=geometry._dot(delta, axis))
            refresh(context)
        elif s.phase=='PIVOT' and s.pivot_hover is not None:
            _assign(context,pivot_x=s.pivot_hover[0],pivot_y=s.pivot_hover[1])
            s.phase='TRANSFER'
            refresh(context)
        elif s.phase=='TARGET' and s.hover:
            s.target,s.phase=s.hover.edge,'PIVOT'
            _assign(context,target_along_mm=s.hover.mm)
        elif s.phase in {'PICK','SELECTED'} and s.hover:
            _start_insert(context,s.hover)
    canvas.redraw(context)
    return True


def context_menu(context, event):
    if event.ctrl or event.shift or event.alt or event.oskey or pending(context):
        return False
    pixel = canvas._mouse(event, context.region)
    if not canvas._mark_gutter(context, context.region.width, context.region.height)(pixel):
        return False
    found = _leg_hit(context, pixel, workspace.role(context))
    if not found:
        return False
    if context.scene.gpw_ui.tool != TOOL:
        workspace.set_tool(context, TOOL)
    if context.scene.gpw_ui.tool == TOOL:
        _choose(context, *found)
        bpy.ops.wm.call_menu(name='GPW_MT_dart_context')
    return True


class GPW_MT_dart_context(bpy.types.Menu):
    bl_idname = 'GPW_MT_dart_context'
    bl_label = '省道'
    def draw(self, context):
        for op, title in (('EDIT', '编辑省道'), ('TRANSFER', '转移省道'), ('DELETE', '删除省道')):
            self.layout.operator('gpw.dart_action', text=title).action = op


def _buttons(layout, context):
    for op,title in rows(context):
        layout.operator('gpw.dart_action',text=title).action=op.removeprefix('DART_')


def rows(context):
    s=_state(context.scene)
    mode=s.phase
    if mode=='SELECTED':
        return [('DART_EDIT','编辑省道'),('DART_TRANSFER','转移省道'),('DART_DELETE','删除省道'),
                ('DART_NEW','新增省道'),('DART_EXIT','退出省道')]
    if mode in {'TIP', 'MOUTH'}:
        return [('DART_BACK','返回省道参数'), ('DART_CANCEL','取消预览')]
    if mode in {'EDIT','TRANSFER','DELETE'}:
        pick = [('DART_MOUTH','重选省口'), ('DART_TIP','点取省尖')] if mode == 'EDIT' else []
        return [*pick, ('DART_PARAMS','省道参数'),('DART_CONFIRM','确认'+{'EDIT':'省道','TRANSFER':'转省','DELETE':'删除'}[mode]),('DART_CANCEL','取消预览')]
    if mode=='PIVOT':
        return [('DART_USE_TIP','使用原省尖'),('DART_CANCEL','取消转省')]
    if mode=='TARGET':
        return [('DART_CANCEL','取消转省')]
    return [('DART_EXIT','退出省道')]


def _hint(s):
    return {'PICK':'在二维点净边插省，或点已有省腿','SELECTED':'已选省道，可编辑、删除或转移',
            'MOUTH':'在同片净边重选省口中心', 'TIP':'在片内点新省尖',
            'EDIT':'调整毫米参数，Enter 确认 / Esc 取消','TARGET':'转省 1/3 · 在同片净边点新口',
            'PIVOT':'转省 2/3 · 点枢轴 / BP，或使用原省尖','TRANSFER':'转省 3/3 · 核对固定侧、退量和影响后确认',
            'DELETE':'确认删除所选省道 / Esc 取消'}[s.phase]


def _impact(affected):
    if isinstance(affected,dict):
        for key,value in affected.items():
            if value:
                yield str(key)+' · '+', '.join(map(str,value)) if isinstance(value,(list,tuple)) else str(key)+' · '+str(value)
    elif affected:
        yield from map(str,affected) if isinstance(affected,(list,tuple)) else (str(affected),)


def panel(layout,context):
    s=_state(context.scene)
    form=context.scene.gpw_dart
    layout.label(text='省道 · '+_hint(s),icon='MOD_CLOTH')
    if s.piece:
        doc=api.view(context.scene)
        piece=doc['pieces'].get(s.piece,{})
        record=piece.get('darts',{}).get(s.ident,{})
        layout.label(text=piece.get('name',s.piece)+' · '+record.get('name',form.dart_name))
    if s.phase=='EDIT':
        for field in ('dart_name','along_mm','width_mm','depth_mm','tip_offset_mm','fold_side','enabled'):
            layout.prop(form,field)
    if s.phase=='TRANSFER':
        for field in ('target_along_mm','pivot_x','pivot_y','stationary_side','tip_setback_mm'):
            layout.prop(form,field)
    if s.error:
        layout.label(text=s.error,icon='ERROR')
    if s.preview:
        geo=s.preview.get('geometry') or {}
        if geo and 'leg_a_mm' in geo:
            layout.label(text=f"省腿 A {geo['leg_a_mm']:.3f} / B {geo['leg_b_mm']:.3f} mm")
        if s.preview.get('message'):
            layout.label(text=str(s.preview['message']))
        for line in _impact(s.preview.get('affected')):
            layout.label(text=line)
    if s.message:
        layout.label(text=s.message)
    if not api.view(context.scene)['pieces']:
        layout.label(text='当前没有裁片，请先用画轮廓闭合一张裁片。')
    _buttons(layout,context)


def _stroke(path,color,width=2.):
    segs=[(a,b) for a,b in zip(path,path[1:]) if a is not None and b is not None]
    if segs:
        placement_view._screen_lines(segs,color,width)


def _dashed(path, dash=6., period=11.):
    """Dashes stay the same pixel size on both flat and triangulated surfaces."""
    segments = []
    phase = 0.
    for start, end in zip(path, path[1:]):
        if start is None or end is None:
            phase = 0.
            continue
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = hypot(dx, dy)
        if length < 1e-6:
            continue
        pos = -phase
        while pos < length:
            lo, hi = max(0., pos), min(length, pos + dash)
            if hi > lo:
                segments.append(((start[0]+dx*lo/length, start[1]+dy*lo/length),
                                 (start[0]+dx*hi/length, start[1]+dy*hi/length)))
            pos += period
        phase = (phase + length) % period
    return segments


def _draw_geo(context, doc, pid, geo, role, selected):
    paths = _leg_paths(context, doc, pid, geo, role)
    if not paths:
        return
    width = 2.8 if selected else 1.6
    for path, color in zip(paths[:2], (INK, PICK)):
        _stroke(path, RIM, width + 1.8)
        _stroke(path, color, width)
    dashed = _dashed(paths[2])
    if dashed:
        placement_view._screen_lines(dashed, RIM, 3.)
        placement_view._screen_lines(dashed, FOLD, 1.3)
    for point, color in ((paths[0][0],INK), (paths[1][0],PICK), (paths[0][-1],FOLD)):
        if point is not None:
            placement_view._screen_ring(point, 4. if selected else 3., RIM, 3.2)
            placement_view._screen_ring(point, 4. if selected else 3., color, 1.6)


def _fold_arrow(context, doc, pid, geo, record):
    if not geo or not record:
        return
    receiving = 'mouth_' + record.get('fold_side', 'A').lower()
    middle = _project(context, doc, pid, geo['center'], '2D')
    end = _project(context, doc, pid, geo[receiving], '2D')
    apex = _project(context, doc, pid, geo['tip'], '2D')
    if middle is None or end is None or apex is None:
        return
    dx, dy = snapping.subtract(end, middle)
    length = hypot(dx, dy)
    if length < .01:
        return
    dx, dy = dx / length, dy / length
    nx, ny = -dy, dx
    if (apex[0]-middle[0]) * nx + (apex[1]-middle[1]) * ny > 0.:
        nx, ny = -nx, -ny
    # Offset the entire arrow to the outside of the mouth, including on curved rims.
    a = (middle[0]+16*nx, middle[1]+16*ny)
    b = (a[0]+22*dx, a[1]+22*dy)
    wings = [(b[0]-7*dx+k*dy, b[1]-7*dy-k*dx) for k in (-3,3)]
    shape = [(a,b), (b,wings[0]), (b,wings[1])]
    placement_view._screen_lines(shape, RIM, 3.5)
    placement_view._screen_lines(shape, INK if receiving=='mouth_a' else PICK, 1.7)


def draw(context,role,label):
    scene=context.scene
    active=scene.gpw_ui.tool==TOOL
    doc=api.view(scene)
    s=_state(scene)
    for pid,piece in doc['pieces'].items():
        if not workspace.is_visible(context,pid,role):
            continue
        for ident in piece.get('darts',{}):
            selected=active and ((pid,ident) in ((s.piece,s.ident),s.hover_leg))
            _draw_geo(context,doc,pid,_saved(scene,doc,pid,ident),role,selected)
    if not active:
        return
    geo=s.preview.get('geometry')
    if geo and s.phase in {'EDIT','TIP','MOUTH','TRANSFER'} and workspace.is_visible(context,s.piece,role):
        _draw_geo(context,doc,s.piece,geo,role,True)
    if role == '2D' and s.piece in doc['pieces'] and workspace.is_visible(context,s.piece,role):
        selected = doc['pieces'][s.piece].get('darts', {}).get(s.ident)
        if geo:
            _fold_arrow(context, doc, s.piece, geo, s.preview.get('dart'))
        elif selected:
            _fold_arrow(context, doc, s.piece, _saved(scene,doc,s.piece,s.ident), selected)
    if role=='2D' and s.phase=='TRANSFER':
        candidate=s.preview.get('piece',{})
        if isinstance(candidate,dict) and candidate.get('edges'):
            for i in range(len(candidate['edges'])):
                _stroke([_project(context,doc,s.piece,xy,role) for xy in geometry.sample_edge(candidate,i)],EDGE,1.5)
    text=s.error or s.message or _hint(s)
    if not doc['pieces']:
        text = '尚无裁片 · 退出省道，再用画轮廓闭合第一张裁片'
    if role=='2D' and s.hover and s.phase in {'PICK','SELECTED','TARGET','MOUTH'}:
        hit=s.hover
        for pid,eid,_,path in seam_ui._screen_edges(context,role):
            if (hit.piece,hit.edge)==(pid,eid):
                _stroke([row[1] for row in path],EDGE,3.)
                break
        piece=doc['pieces'][hit.piece]
        idx=next(i for i,e in enumerate(piece['edges']) if e['id']==hit.edge)
        t=geometry.edge_parameter_at_distance(piece,idx,hit.mm)
        xy=geometry.point_at(piece,idx,t)
        point=_project(context,doc,hit.piece,xy,role)
        if point is not None:
            placement_view._screen_ring(point,6.,PICK)
            label(f"{s.hover_caption or '净边'} · {hit.mm:.3f} / {hit.length:.3f} mm",
                  point[0]+10,point[1]+9,background=True,limit=context.region.width)
    if role=='2D' and s.pivot_hover is not None and s.phase in {'PIVOT','TIP'}:
        p=_project(context,doc,s.piece,s.pivot_hover,role)
        if p is not None:
            placement_view._screen_ring(p,7.,PICK)
            label(f'{s.hover_caption} · {s.pivot_hover[0]:.2f}, {s.pivot_hover[1]:.2f} mm',p[0]+8,p[1]+8,background=True,limit=context.region.width)
    if s.ident and s.piece in doc['pieces']:
        record = doc['pieces'][s.piece].get('darts', {}).get(s.ident)
        if record:
            text = record.get('name', '省道') + ' · ' + text
    if geo and s.preview.get('dart'):
        record = s.preview['dart']
        text = '倒向 ' + record['fold_side'] + (' · 试缝开 · ' if record['enabled'] else ' · 试缝关 · ') + text
    if role=='3D':
        text=('上一布态' if live_cloth.state(scene)!='IDLE' else '摆片预览')+' · '+text
    label('省道 · '+text,12,38,background=True,color=ERROR if s.error else PICK,limit=context.region.width)


def export_pending(scene):
    s=_states.get(scene.session_uid)
    if not s or s.phase not in {'EDIT','MOUTH','TIP','DELETE','TARGET','PIVOT','TRANSFER'}:
        return None
    return dict(piece=s.piece,ident=s.ident,edge=s.edge,target=s.target,phase=s.phase,
                revision=s.revision,form={k:getattr(scene.gpw_dart,k) for k in _fields})


def restore_pending(context,payload):
    s=_state(context.scene)
    doc=api.view(context.scene)
    if payload.get('piece') not in doc['pieces'] or payload.get('revision')!=doc['revision']:
        return False
    if payload.get('phase') not in {'EDIT','MOUTH','TIP','DELETE','TARGET','PIVOT','TRANSFER'}:
        return False
    for key in ('piece','ident','edge','target','phase','revision'):
        setattr(s,key,payload[key])
    _assign(context,**payload['form'])
    context.scene.gpw_ui.tool=TOOL
    if s.phase in {'EDIT','DELETE','TRANSFER','TIP','MOUTH'}:
        phase = s.phase
        if phase in {'TIP','MOUTH'}:
            s.phase = 'EDIT'
        refresh(context)
        s.phase = phase
    return True


@persistent
def clear(*_):
    _states.clear()


CLASSES=(GPW_DartSettings, GPW_OT_dart_action, GPW_MT_dart_context)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.gpw_dart=bpy.props.PointerProperty(type=GPW_DartSettings,options={'SKIP_SAVE'})
    bpy.app.handlers.undo_post.append(clear)
    bpy.app.handlers.redo_post.append(clear)


def unregister():
    for handlers in (bpy.app.handlers.undo_post,bpy.app.handlers.redo_post):
        if clear in handlers:
            handlers.remove(clear)
    clear()
    if hasattr(bpy.types.Scene,'gpw_dart'):
        del bpy.types.Scene.gpw_dart
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
