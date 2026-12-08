"""Edit seam allowance widths and shared corners without changing the sewing boundary."""
from copy import deepcopy
from dataclasses import dataclass, field
import math
import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, PointerProperty, StringProperty
from . import allowances, api, canvas, dart_ui, internal_ui, live_cloth, placement_view, seam_ui, seams, workspace

TOOL = 'ALLOWANCE'
CUT = (.12, .90, .91, 1.)
PICK = (1., .72, .16, 1.)
HOVER = (.70, .98, .41, 1.)
FOLD = (.88, .55, 1., 1.)
CORNER_MODES = [('MITER','延长交角','两侧裁线延长至交点'),('BEVEL','截平尖角','以直线连接两侧裁线'),
                ('FOLD_PREV','沿前一条净边折返','按轮廓有向顺序的入边折回'),('FOLD_NEXT','沿后一条净边折返','按轮廓有向顺序的出边折回')]
DEFAULT = dict(start_mm=10.,end_mm=10.,enabled=True)
_states = {}
_screen_paths = {}
SWITCH_ACTIONS = (('SWITCH_FINISH','完成并切换'),('SWITCH_DISCARD','放弃并切换'),('SWITCH_STAY','留在原片'))


@dataclass(frozen=True)
class SwitchTarget:
    piece: str
    edges: tuple
    endpoint: str | None
    toggle: bool
    source_endpoint: str


@dataclass
class Draft:
    piece: str = ''
    selected: list = field(default_factory=list)
    revision: int = -1
    base: dict = field(default_factory=dict)
    changes: dict = field(default_factory=dict)
    hover: object = None
    geom: dict = field(default_factory=dict)
    error: str = ''
    error_edges: tuple = ()
    error_xy: object = None
    message: str = ''
    box: object = None
    syncing: bool = False
    varied: set = field(default_factory=set)
    hover_source: dict = field(default_factory=dict)
    double_spacing: dict = field(default_factory=dict)
    switch: SwitchTarget | None = None


def state(scene):
    return _states.setdefault(scene.session_uid,Draft())


def pending(context):
    s=_states.get(context.scene.session_uid) if context.scene else None
    return bool(s and any(s.changes.values()))


def reset(context):
    _states.pop(context.scene.session_uid,None)
    canvas.redraw(context)


def _value(s,group,key,defaults):
    row=deepcopy(defaults)
    edit=s.changes.get(group,{}).get(key,{})
    if edit is not None:
        row.update(s.base.get(group,{}).get(key,{}))
        row.update(edit)
    return row


def _width(s,eid):
    return _value(s,'edges',eid,DEFAULT)


def _configured(s,eid):
    edits=s.changes.get('edges',{})
    return edits[eid] is not None if eid in edits else eid in s.base.get('edges',{})


def _mm(text):
    try:
        v=float(str(text).strip().replace('，','.').replace(',','.'))
    except ValueError:
        raise ValueError('毫米值需要有效数字，请改正后再确认。') from None
    if not math.isfinite(v) or v<0:
        raise ValueError('毫米数必须有限且大于或等于零。')
    return v


def _payload(s):
    result=deepcopy(s.changes)
    for section in ('edges','notches'):
        for item in result.get(section,{}).values():
            if item is None:continue
            for k in item:
                if k!='enabled':item[k]=_mm(item[k])
    return result


def _refresh(context):
    s=state(context.scene)
    s.error_edges=();s.error_xy=None
    try:
        if workspace.is_locked(context,s.piece,'2D'):raise ValueError('裁片已锁定，可解锁后继续。')
        if live_cloth.state(context.scene)=='RUNNING':raise ValueError('请先暂停试缝，再修改缝份。')
        r=api.preview_allowance(context.scene,s.piece,_payload(s),actor='ui',expected_revision=s.revision)
        if not r['geometry']['valid']:raise ValueError('裁剪轮廓无效，请调整宽度或共角。')
        s.geom=r['geometry'];s.error=''
    except (ValueError,KeyError,RuntimeError) as e:
        s.error=str(e);s.error_edges=tuple(getattr(e,'edge_ids',()))
        s.error_xy=getattr(e,'xy',None)
    canvas.redraw(context)
    return not s.error


def _corner_id(context):
    s=state(context.scene)
    if not s.selected:return ''
    p=api.view(context.scene)['pieces'].get(s.piece)
    if not p:return ''
    i=next((i for i,e in enumerate(p['edges']) if e['id']==s.selected[-1]),None)
    if i is None:return ''
    return p['points'][(i+(context.scene.gpw_allowance.endpoint=='END'))%len(p['points'])]['id']


def _notches(context):
    s=state(context.scene)
    return [n for n,r in api.view(context.scene).get('notches',{}).items()
            if r.get('piece')==s.piece and r.get('edge') in s.selected]


def _sync(context):
    s=state(context.scene)
    if not s.selected:return
    f=context.scene.gpw_allowance;eid=s.selected[-1];row=_width(s,eid)
    s.syncing=True
    try:
        f.start=str(row['start_mm']);f.end=str(row['end_mm'])
        f.varied=eid in s.varied or f.start!=f.end and _different(f.start,f.end)
        f.enabled=row['enabled']
        corner=_corner_id(context)
        corner_mode=s.changes.get('corners',{}).get(corner,s.base.get('corners',{}).get(corner,'MITER'))
        f.corner=corner_mode if corner_mode in {k for k,_,_ in CORNER_MODES} else 'MITER'
        notches=_notches(context)
        if notches:
            notch=_value(s,'notches',notches[0],dict(depth_mm=3.,double_spacing_mm=0.))
            f.depth=str(notch['depth_mm']);f.spacing=str(notch['double_spacing_mm'])
            f.double=_different(f.spacing,0)
    finally:s.syncing=False


def _different(a,b):
    try:return _mm(a)!=_mm(b)
    except ValueError:return str(a)!=str(b)


def _updated(field):
    def update(f,context):
        if context is None or not context.scene:return
        s=state(context.scene)
        if s.syncing or not s.selected or context.scene.gpw_ui.tool!=TOOL:return
        if s.piece!=context.scene.gpw_ui.active_id:return
        if s.switch:
            s.syncing=True
            try:f.endpoint=s.switch.source_endpoint
            finally:s.syncing=False
            _sync(context);return
        if field=='endpoint':
            _sync(context);canvas.redraw(context);return
        if field=='corner':s.changes.setdefault('corners',{})[_corner_id(context)]=f.corner
        elif field=='double':
            for n in _notches(context):
                current=_value(s,'notches',n,dict(double_spacing_mm=0.))['double_spacing_mm']
                if f.double:
                    value=s.double_spacing.get(n,3.)
                else:
                    if _different(current,0):s.double_spacing[n]=current
                    value=0.
                s.changes.setdefault('notches',{}).setdefault(n,{})['double_spacing_mm']=value
            _sync(context)
        elif field in ('depth','spacing'):
            key='depth_mm' if field=='depth' else 'double_spacing_mm'
            for n in _notches(context):s.changes.setdefault('notches',{}).setdefault(n,{})[key]=getattr(f,field)
            if field=='spacing':_sync(context)
        else:
            for eid in s.selected:
                if field=='varied':
                    if f.varied:
                        s.varied.add(eid)
                        continue
                    s.varied.discard(eid)
                    prior=_width(s,eid)
                    if not _different(prior['start_mm'],prior['end_mm']):continue
                edits=s.changes.setdefault('edges',{})
                if eid in edits and edits[eid] is None:edits[eid]=dict(DEFAULT)
                row=edits.setdefault(eid,{})
                if field=='enabled':row['enabled']=f.enabled
                if field=='varied':row['end_mm']=prior['start_mm']
                if field=='start':
                    row['start_mm']=f.start
                    if not f.varied:row['end_mm']=f.start
                if field=='end':row['end_mm']=f.end
            if field=='varied' or (field=='start' and not f.varied):_sync(context)
        _refresh(context)
    return update


class GPW_AllowanceSettings(bpy.types.PropertyGroup):
    start: StringProperty(name='起宽 mm',default='10',options={'SKIP_SAVE'},update=_updated('start'))
    end: StringProperty(name='终宽 mm',default='10',options={'SKIP_SAVE'},update=_updated('end'))
    varied: BoolProperty(name='两端不同',options={'SKIP_SAVE'},update=_updated('varied'))
    enabled: BoolProperty(name='启用所选边缝份',default=True,options={'SKIP_SAVE'},update=_updated('enabled'))
    endpoint: EnumProperty(name='编辑共角',items=[('START','起端',''),('END','终端','')],options={'SKIP_SAVE'},update=_updated('endpoint'))
    corner: EnumProperty(name='裁角',items=CORNER_MODES,options={'SKIP_SAVE'},update=_updated('corner'))
    depth: StringProperty(name='刀深 mm',default='3',options={'SKIP_SAVE'},update=_updated('depth'))
    double: BoolProperty(name='双刀',default=False,options={'SKIP_SAVE'},update=_updated('double'))
    spacing: StringProperty(name='双刀间距 mm',default='0',options={'SKIP_SAVE'},update=_updated('spacing'))


def _saved_settings(scene,pid):
    raw,document=api._entry(scene)
    saved=raw.get('allowances',{}).get(pid,{})
    try:return allowances._current(document['pieces'][pid],saved)
    except ValueError:return deepcopy(saved)


def _stale_settings(scene,pid):
    raw,doc=api._entry(scene)
    if doc.get('allowances',{}).get(pid,{}).get('valid') is not False:return {}
    saved=raw.get('allowances',{}).get(pid,{})
    piece=doc['pieces'][pid]
    current={e['id'] for e in piece['edges']}
    stale={}
    for eid in saved.get('edges',{}):
        binding=saved.get('bindings',{}).get(eid)
        try:
            if eid not in current:raise ValueError
            if binding:tuple(seams._edge_spans(piece,(eid,*binding)))
        except ValueError:stale.setdefault('edges',{})[eid]=None
    points={p['id'] for p in piece['points']}
    for point in saved.get('corners',{}).keys()-points:stale.setdefault('corners',{})[point]=None
    for key in saved.get('notches',{}):
        notch=doc.get('notches',{}).get(key)
        if not notch or not notch.get('valid'):stale.setdefault('notches',{})[key]=None
    return stale


def _base(context,pid):
    sc=context.scene;doc=api.view(sc);s=state(sc)
    s.piece=pid;s.revision=doc['revision'];s.selected.clear();s.changes.clear();s.varied.clear()
    s.geom=doc.get('allowances',{}).get(pid,{})
    s.base=_saved_settings(sc,pid)
    s.switch=None
    s.error=s.message='';s.error_xy=None;s.error_edges=();s.hover_source.clear();s.double_spacing.clear()


def selection_changed(context,pid):
    s=state(context.scene)
    if s.piece!=pid and not pending(context):
        if pid in api.view(context.scene)['pieces']:_base(context,pid)
        else:reset(context)


def choose(context,pid,edges,*,toggle=False,endpoint=None):
    s=state(context.scene)
    if not edges:return False
    if s.switch and s.piece==pid:return False
    if workspace.is_locked(context,pid,'2D'):s.error='裁片已锁定。';canvas.redraw(context);return False
    piece=api.view(context.scene)['pieces'].get(pid)
    if not piece or not set(edges).issubset({e['id'] for e in piece['edges']}):return False
    pick=dict(edges=list(edges),toggle=toggle,endpoint=endpoint)
    if not workspace.request_selection(context,pid,allowance_pick=pick):return False
    if s.piece!=pid or (not pending(context) and s.revision!=api.view(context.scene)['revision']):_base(context,pid)
    if not toggle:s.selected=[]
    for eid in edges:
        if toggle and eid in s.selected:
            s.selected.remove(eid)
        elif eid not in s.selected:
            s.selected.append(eid)
    if s.selected:
        context.scene.gpw_ui.edge_id=s.selected[-1]
        if endpoint:
            s.syncing=True
            try:context.scene.gpw_allowance.endpoint=endpoint
            finally:s.syncing=False
        _sync(context)
    else:context.scene.gpw_ui.edge_id=''
    canvas.redraw(context);return True


def request_switch(context,pid,pick=None):
    s=state(context.scene)
    pick=pick or {}
    s.switch=SwitchTarget(pid,tuple(pick.get('edges',())),pick.get('endpoint'),pick.get('toggle',False),
                          context.scene.gpw_allowance.endpoint)
    canvas.redraw(context)


def _switch_labels(context,s):
    pieces=api.view(context.scene)['pieces']
    source=pieces.get(s.piece,{}).get('name',s.piece)
    target=pieces.get(s.switch.piece,{}).get('name',s.switch.piece or '取消选片')
    return ('原片有待确认修改 · '+source,'切换到 · '+target,
            '目标净边 · '+('、'.join(s.switch.edges) or '整片'))


def switch_decision(context,op):
    s=state(context.scene);target=s.switch
    if not target:return False
    if op=='SWITCH_STAY':
        s.switch=None;_sync(context);canvas.redraw(context);return True
    if op not in ('SWITCH_FINISH','SWITCH_DISCARD'):return False
    if target.piece:
        piece=api.view(context.scene)['pieces'].get(target.piece)
        if (not piece or workspace.is_locked(context,target.piece,'2D') or
                not workspace.is_visible(context,target.piece,'2D') or
                not set(target.edges).issubset({edge['id'] for edge in piece['edges']})):
            s.error='目标裁片或净边已改变、隐藏或锁定。请留在原片或另选目标。';canvas.redraw(context);return False
    if not resolve(context,op=='SWITCH_FINISH',switching=True):return False
    if target.edges:return choose(context,target.piece,target.edges,toggle=target.toggle,endpoint=target.endpoint)
    return workspace.request_selection(context,target.piece)


def resolve(context,finish,*,switching=False):
    s=state(context.scene)
    if s.switch and not switching:return False
    if finish and pending(context):
        if context.scene.gpw_ui.active_id!=s.piece:
            s.error='当前裁片已切换，请重新选择要修改的净边。';canvas.redraw(context);return False
        if live_cloth.state(context.scene)=='RUNNING':
            s.error='请先暂停试缝，再修改缝份。';canvas.redraw(context);return False
        try:api.commit_allowance(context.scene,s.piece,_payload(s),actor='ui',expected_revision=s.revision)
        except (KeyError,ValueError,RuntimeError) as e:
            s.error=str(e);canvas.redraw(context);return False
    selected=s.selected[:];pid=s.piece
    if pid in api.view(context.scene)['pieces']:
        _base(context,pid)
        s.selected=[e for e in selected if e in {r['id'] for r in api.view(context.scene)['pieces'][pid]['edges']}]
        _sync(context)
    else:reset(context)
    s.message='缝份已确认' if finish else '已还原到确认的裁线'
    workspace.clear_session_recovery(context.scene);canvas.redraw(context)
    return True


def export_pending(scene):
    s=_states.get(scene.session_uid)
    if not s or not any(s.changes.values()):return None
    return dict(piece=s.piece,selected=s.selected[:],revision=s.revision,changes=deepcopy(s.changes),varied=sorted(s.varied),endpoint=scene.gpw_allowance.endpoint)


def restore_pending(context,data):
    doc=api.view(context.scene);pid=data.get('piece')
    if pid not in doc['pieces'] or data.get('revision')!=doc['revision']:return False
    workspace.set_tool(context,TOOL)
    if not workspace.request_selection(context,pid):return False
    _base(context,pid);s=state(context.scene);s.selected=list(data['selected']);s.changes=deepcopy(data['changes']);s.varied=set(data.get('varied',()))
    s.syncing=True
    try:context.scene.gpw_allowance.endpoint=data.get('endpoint','START')
    finally:s.syncing=False
    _sync(context);_refresh(context);return True


def observe(context,pixel):
    s=state(context.scene);hit=seam_ui._pick(context,'2D',pixel) if pixel is not None else None
    if hit!=s.hover:s.hover=hit;canvas.redraw(context)


def click(context,pixel):
    hit=seam_ui._pick(context,'2D',pixel)
    if hit:
        end='START' if hit.mm<=hit.length/2 else 'END'
        choose(context,hit.piece,[hit.edge],endpoint=end)
    return True


def _box_hits(context,a,b):
    lo=(min(a[0],b[0]),min(a[1],b[1]));hi=(max(a[0],b[0]),max(a[1],b[1]))
    groups={}
    for pid,eid,_,points in seam_ui._screen_edges(context,'2D'):
        if not workspace.is_visible(context,pid,'2D') or workspace.is_locked(context,pid,'2D'):continue
        if points and all(p is not None and lo[0]<=p[0]<=hi[0] and lo[1]<=p[1]<=hi[1] for _,p,_ in points):
            groups.setdefault(pid,[]).append(eid)
    return groups


class GPW_OT_allowance_box(bpy.types.Operator):
    bl_idname='gpw.allowance_box'
    bl_label='增减净边或框选整条边'
    bl_description = '在二维画布中单击或框选需要单独设置缝份宽度的净边'
    bl_options={'INTERNAL'}
    def invoke(self,context,event):
        self.origin=canvas._mouse(event,context.region);self.area=context.area.as_pointer()
        state(context.scene).box=(self.origin,self.origin)
        context.window_manager.modal_handler_add(self);return {'RUNNING_MODAL'}
    def modal(self,context,event):
        s=state(context.scene)
        if context.area is None or context.area.as_pointer()!=self.area or event.type in {'ESC','RIGHTMOUSE'}:
            s.box=None;canvas.redraw(context);return {'CANCELLED'}
        pixel=canvas._mouse(event,context.region)
        if event.type=='MOUSEMOVE':
            s.box=(self.origin,pixel);canvas.redraw(context);return {'RUNNING_MODAL'}
        if event.type=='LEFTMOUSE' and event.value=='RELEASE':
            s.box=None
            if math.dist(self.origin,pixel)<5:
                hit=seam_ui._pick(context,'2D',pixel)
                if hit:choose(context,hit.piece,[hit.edge],toggle=True)
            else:
                groups=_box_hits(context,self.origin,pixel)
                pid=s.piece if s.piece in groups else next(iter(groups),'')
                if pid:
                    additions=[eid for eid in groups[pid] if eid not in s.selected or pid!=s.piece]
                    if additions:choose(context,pid,additions,toggle=True)
                    if len(groups)>1:s.message='已选当前裁片的框内净边；每次提交一片。'
            canvas.redraw(context);return {'FINISHED'}
        return {'PASS_THROUGH'}


def rows(context):
    if state(context.scene).switch:
        return [('ALLOWANCE','缝份 · 等待切换')]+[('SA_'+op,title) for op,title in SWITCH_ACTIONS]
    return [('ALLOWANCE','缝份 · 当前工具'),('SA_PARAMS','宽度与共角'),('SA_ALL','整片净边'),
            ('SA_CONFIRM','确认缝份'),('SA_CANCEL','取消改动'),('SA_EXIT','退出缝份')]


def act(context,op):
    s=state(context.scene)
    if s.switch:return switch_decision(context,op)
    if op=='PARAMS':workspace.toggle_shelf(context,'3D',show=True)
    elif op=='CONFIRM':return resolve(context,True)
    elif op=='CANCEL':return resolve(context,False)
    elif op=='EXIT':workspace.set_tool(context,'SELECT')
    elif op=='DEFAULT':
        if not s.selected or s.piece!=context.scene.gpw_ui.active_id:return False
        for eid in s.selected:
            if not _configured(s,eid):
                s.changes.setdefault('edges',{})[eid]=dict(DEFAULT)
        _sync(context);return _refresh(context)
    elif op=='REMOVE':
        if not s.selected or s.piece!=context.scene.gpw_ui.active_id:return False
        edits=s.changes.setdefault('edges',{})
        for eid in s.selected:
            if eid in s.base.get('edges',{}):edits[eid]=None
            else:edits.pop(eid,None)
            s.varied.discard(eid)
        _sync(context);return _refresh(context)
    elif op=='REMOVE_STALE':
        if s.piece!=context.scene.gpw_ui.active_id:return False
        stale=_stale_settings(context.scene,s.piece)
        if not stale:return False
        for group,edits in stale.items():s.changes.setdefault(group,{}).update(edits)
        _sync(context);return _refresh(context)
    elif op=='ALL':
        doc=api.view(context.scene);pid=s.piece or context.scene.gpw_ui.active_id
        if pid not in doc['pieces']:
            s.message='请先点选一条净边，指定要处理的裁片。'
        else:choose(context,pid,[e['id'] for e in doc['pieces'][pid]['edges']])
    canvas.redraw(context);return True


class GPW_OT_allowance_action(bpy.types.Operator):
    bl_idname='gpw.allowance_action'
    bl_label='缝份与裁剪线'
    bl_description = '为当前裁片或所选净边添加、调整、确认或清除裁剪缝份与外扩裁线'
    action: StringProperty(options={'SKIP_SAVE'})
    edge: StringProperty(options={'SKIP_SAVE'})
    def execute(self,context):
        if self.action=='PICK':
            s=state(context.scene)
            return {'FINISHED'} if choose(context,s.piece,[self.edge]) else {'CANCELLED'}
        return {'FINISHED'} if act(context,self.action) else {'CANCELLED'}


def panel(layout,context):
    s=state(context.scene);f=context.scene.gpw_allowance
    layout.label(text='缝份与裁剪线',icon='MOD_SOLIDIFY')
    if s.switch:
        box=layout.box()
        for text in _switch_labels(context,s):box.label(text=text)
        for op,title in SWITCH_ACTIONS:box.operator('gpw.allowance_action',text=title).action=op
        if s.error:
            for i in range(0,len(s.error),20):box.label(text=s.error[i:i+20])
        return
    if not s.selected:layout.label(text='左窗点净边；Shift 点选或拖框加选。')
    else:
        piece=api.view(context.scene)['pieces'].get(s.piece)
        if not piece:return
        layout.label(text=f"{piece['name']} · 已选 {len(s.selected)} 条净边")
        if any(not _configured(s,eid) for eid in s.selected):
            layout.operator('gpw.allowance_action',text='给未设置的所选边添加 10 mm 缝份').action='DEFAULT'
        if any(_configured(s,eid) for eid in s.selected):
            layout.operator('gpw.allowance_action',text='移除所选边的缝份').action='REMOVE'
        row=layout.row(align=True);row.prop(f,'start',text='起宽 mm' if f.varied else '等宽 mm')
        if f.varied:row.prop(f,'end')
        layout.prop(f,'varied');layout.prop(f,'enabled')
        box=layout.box();box.prop(f,'endpoint',expand=True)
        point=_corner_id(context)
        box.label(text='共角 '+point);box.prop(f,'corner',text='')
        index=next((i for i,p in enumerate(piece['points']) if p['id']==point),None)
        if index is not None:
            box.label(text='前一边 '+piece['edges'][index-1]['id'])
            box.label(text='后一边 '+piece['edges'][index]['id'])
        if _notches(context):
            box=layout.box();box.label(text=f'所选边上的 {len(_notches(context))} 个剪口')
            box.prop(f,'depth');box.prop(f,'double',text='双刀' if f.double else '单刀 · 启用双刀')
            if f.double:box.prop(f,'spacing')
            else:box.label(text='单刀 · 间距 0 mm')
    if pending(context):
        for group,title in (('edges','待确认净边'),('corners','待确认共角'),('notches','待确认剪口')):
            ids=[key+('（移除）' if value is None else '') for key,value in s.changes.get(group,{}).items()]
            if ids:layout.label(text=f'{title} {len(ids)} · '+', '.join(ids[:3])+('…' if len(ids)>3 else ''))
    saved=api.view(context.scene).get('allowances',{}).get(s.piece,{})
    if saved.get('valid') is False:
        box=layout.box();box.alert=True
        box.label(text='已确认的裁线失效 · '+api.view(context.scene)['pieces'][s.piece]['name'])
        if saved.get('edge_ids'):box.label(text='净边 '+', '.join(saved['edge_ids']))
        if saved.get('point_ids'):box.label(text='共角 '+', '.join(saved['point_ids']))
        if saved.get('mark_id'):box.label(text='剪口 '+saved['mark_id'])
        reason=saved.get('message') or '请检查净边、共角与剪口。'
        for i in range(0,len(reason),20):box.label(text=reason[i:i+20])
        stale=_stale_settings(context.scene,s.piece)
        if stale:
            for group,edits in stale.items():
                title={'edges':'失效净边 ','corners':'失效共角 ','notches':'失效刀口设置 '}[group]
                box.label(text=title+', '.join(edits))
            box.operator('gpw.allowance_action',text='移除这些失效设置').action='REMOVE_STALE'
    if s.error:
        col=layout.column();col.alert=True
        for i in range(0,len(s.error),20):col.label(text=s.error[i:i+20])
    elif s.message:layout.label(text=s.message)
    row=layout.row(align=True)
    row.operator('gpw.allowance_action',text='确认',icon='CHECKMARK').action='CONFIRM'
    row.operator('gpw.allowance_action',text='取消',icon='X').action='CANCEL'
    row.operator('gpw.allowance_action',text='退出').action='EXIT'
    if s.selected:
        box=layout.box();box.label(text='所选净边')
        for eid in s.selected:
            op=box.operator('gpw.allowance_action',text=eid,depress=eid==s.selected[-1]);op.action='PICK';op.edge=eid


def _line_batch(segments):
    return placement_view._line_batch('LINES',[(x,y,0.) for pair in segments for x,y in pair])


def _segments(path):
    return [(a,b) for a,b in zip(path,path[1:]) if a is not None and b is not None]


def _draw_geom(context,piece,geo,color,dashed,cache):
    if not geo or not geo.get('valid'):return
    key=piece['id'],dashed
    layout=tuple(piece['layout'])
    cached=cache.get(key)
    if cached and cached[0] is geo and cached[1]==layout:
        placement_view._stroke(cached[2],color,width=2.)
        placement_view._stroke(cached[3],color,width=2.5)
        return
    pixel=lambda pt:internal_ui._paper_pixel(context,piece,pt)
    outline=geo.get('outline',[])
    boundary=[]
    if outline:
        path=[pixel(v) for v in outline]
        path.append(path[0])
        boundary=dart_ui._dashed(path) if dashed else _segments(path)
    marks=[]
    for notch in geo.get('notches',[]):
        for stroke in notch.get('strokes',[]):marks.extend(_segments([pixel(v) for v in stroke]))
    outline_batch,notch_batch=_line_batch(boundary),_line_batch(marks)
    cache[key]=geo,layout,outline_batch,notch_batch
    placement_view._stroke(outline_batch,color,width=2.)
    placement_view._stroke(notch_batch,color,width=2.5)


def draw(context,document,label):
    active=context.scene.gpw_ui.tool==TOOL
    s=state(context.scene) if active else None
    region=context.region
    token=context.scene.session_uid,context.window.as_pointer(),context.area.as_pointer(),region.as_pointer()
    transform=(region.width,region.height,tuple(value for row in context.region_data.perspective_matrix for value in row))
    entry=_screen_paths.get(token)
    if entry is None or entry[0]!=transform:
        entry=_screen_paths[token]=transform,{}
    cache=entry[1]
    saved=document.get('allowances',{})
    for pid,dashed in tuple(cache):
        if (dashed and (not s or pid!=s.piece or not pending(context))) or (not dashed and pid not in saved):
            del cache[pid,dashed]
    for pid,geo in document.get('allowances',{}).items():
        if workspace.is_visible(context,pid,'2D') and pid in document['pieces']:
            piece=document['pieces'][pid]
            if geo.get('valid') is False:
                xy=geo.get('xy')
                if xy is None and piece['points']:
                    xy=canvas._data_point(piece['points'][0])
                pixel=internal_ui._paper_pixel(context,piece,xy) if xy is not None else None
                if pixel is not None:
                    canvas._ring(pixel,6.,(1.,.30,.24,1.))
                    label(piece['name']+' · 裁线失效',pixel[0]+9,pixel[1]+9,size=12,
                          color=(1.,.48,.34,1.),background=True,limit=region.width)
            else:_draw_geom(context,piece,geo,(.18,.70,.79,.80),False,cache)
    if not active:return
    region=context.region;p=document['pieces'].get(s.piece)
    if p and workspace.is_visible(context,s.piece,'2D') and pending(context):
        _draw_geom(context,p,s.geom,CUT,True,cache)
        if s.error_xy is not None:
            bad=internal_ui._paper_pixel(context,p,s.error_xy)
            if bad is not None:canvas._ring(bad,9.,(1.,.30,.24,1.))
    focus=(s.hover.piece,s.hover.edge) if s.hover else ((s.piece,s.selected[-1]) if s.selected else None)
    if s.switch and s.switch.edges:focus=(s.switch.piece,s.switch.edges[-1])
    if s.selected and p and workspace.is_visible(context,s.piece,'2D'):
        point=_corner_id(context);cut=(s.geom or {}).get('corners',{}).get(point,[])
        xy=lambda v:internal_ui._paper_pixel(context,p,v)
        if cut:
            pts=[xy(v) for v in cut];dart_ui._stroke(pts,FOLD,3.)
            for v in [pts[0],pts[-1]]:
                if v is not None:canvas._ring(v,4.,FOLD)
        extra=(s.geom or {}).get('corner_details',{}).get(point,{})
        for field in ('fold_axis','folded'):
            path=[xy(v) for v in extra.get(field,[])]
            if field=='fold_axis':
                seg=dart_ui._dashed(path)
                if seg:placement_view._screen_lines(seg,FOLD,2.)
            else:dart_ui._stroke(path,FOLD,2.)
    shared=set()
    if p and s.selected:
        ci=_corner_id(context);pi=next((i for i,pt in enumerate(p['points']) if pt['id']==ci),None)
        if pi is not None:shared={p['edges'][pi]['id'],p['edges'][pi-1]['id']}
    if focus or s.selected:
        for pid,eid,_,samples in seam_ui._screen_edges(context,'2D'):
            if not workspace.is_visible(context,pid,'2D'):continue
            selected=pid==s.piece and eid in s.selected
            joint=pid==s.piece and eid in shared
            conflict=pid==s.piece and eid in s.error_edges
            if not selected and not joint and not conflict and (pid,eid)!=focus:continue
            path=[v for _,v,_ in samples]
            color=HOVER if (pid,eid)==focus and s.hover else (PICK if selected else FOLD)
            if conflict:color=(1.,.30,.24,1.)
            dart_ui._stroke(path,color,3. if selected or (pid,eid)==focus else 1.6)
            if (pid,eid)!=focus:continue
            for n,v in zip(('起','终'),(path[0],path[-1])):
                if v is not None:
                    canvas._ring(v,4.5,color);label(n,v[0]+7,v[1]+6,size=12,color=color,background=True,limit=region.width)
            piece=document['pieces'][pid]
            if pid==s.piece:
                row=_width(s,eid)
            else:
                key=(document['revision'],pid)
                if key not in s.hover_source:
                    s.hover_source.clear()
                    s.hover_source[key]={}
                    if pid in document.get('allowances',{}):
                        try:s.hover_source[key]=_saved_settings(context.scene,pid)['edges']
                        except (KeyError,ValueError,RuntimeError):pass
                row=s.hover_source[key].get(eid,DEFAULT)
            mid=path[len(path)//2] if len(path)>2 else tuple((a+b)/2 for a,b in zip(path[0],path[-1])) if all(v is not None for v in path) else None
            if mid:
                caption=f"{piece['name']} · {eid} · {row.get('start_mm',10)} → {row.get('end_mm',10)} mm"
                if not row.get('enabled',True):caption+=' · 停用'
                label(caption,mid[0]+10,mid[1]+17,size=12,color=color,background=True,limit=region.width)
    if s.box:
        (x,y),(u,v)=s.box
        dart_ui._stroke([(x,y),(u,y),(u,v),(x,v),(x,y)],HOVER,1.5)
    if s.switch:
        for i,text in enumerate(_switch_labels(context,s)):
            label(text,10,region.height-193-21*i,size=13,color=PICK,background=True,limit=region.width)
    msg=s.error or ('请选择左侧切换操作；Esc 留在原片' if s.switch else s.message) or ('Shift 点选增减，Shift 拖框加选整条边' if s.selected else '点选净边，Shift 点选增减或拖框')
    label(msg,10,13,size=13,color=(1.,.49,.38,1.) if s.error else HOVER,background=True,limit=region.width)


@persistent
def _clear_paths(*_):
    _screen_paths.clear()


@persistent
def _load_cleanup(*_):
    _states.clear()
    _clear_paths()


@persistent
def _history_changed(*_):
    c=bpy.context
    if c.scene is None:return
    s=_states.get(c.scene.session_uid)
    if not s or not s.selected or pending(c) or c.scene.gpw_ui.tool!=TOOL:return
    doc=api.view(c.scene)
    if s.piece not in doc['pieces']:
        reset(c);return
    selected=s.selected[:]
    _base(c,s.piece)
    ids={e['id'] for e in doc['pieces'][s.piece]['edges']}
    s.selected=[eid for eid in selected if eid in ids]
    _sync(c);canvas.redraw(c)


def register():
    for cls in (GPW_AllowanceSettings,GPW_OT_allowance_action,GPW_OT_allowance_box):bpy.utils.register_class(cls)
    bpy.types.Scene.gpw_allowance=PointerProperty(type=GPW_AllowanceSettings)
    bpy.app.handlers.undo_post.append(_history_changed)
    bpy.app.handlers.redo_post.append(_history_changed)
    bpy.app.handlers.load_pre.append(_load_cleanup)
    for hook in (bpy.app.handlers.undo_pre,bpy.app.handlers.redo_pre):hook.append(_clear_paths)


def unregister():
    for hook,handler in ((bpy.app.handlers.load_pre,_load_cleanup),(bpy.app.handlers.undo_pre,_clear_paths),(bpy.app.handlers.redo_pre,_clear_paths)):
        if handler in hook:hook.remove(handler)
    _clear_paths()
    for hooks in (bpy.app.handlers.undo_post,bpy.app.handlers.redo_post):
        if _history_changed in hooks:hooks.remove(_history_changed)
    _states.clear()
    del bpy.types.Scene.gpw_allowance
    for cls in (GPW_OT_allowance_box,GPW_OT_allowance_action,GPW_AllowanceSettings):bpy.utils.unregister_class(cls)


