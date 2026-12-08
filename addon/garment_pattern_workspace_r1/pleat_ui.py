"""Blender workspace gestures for material folds, knife pleats and box pleats."""
from copy import deepcopy
from dataclasses import dataclass, field
from uuid import uuid4

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty

from . import pleat_receiver_ui as receiver_ui
from . import api, canvas, gestures, internal_line_snap, internal_ui, live_cloth, pleat_view as view, workspace

TOOL = 'PLEAT'
NAMES = {'CREASE':'折线', 'KNIFE':'刀褶', 'BOX_IN':'内工字褶', 'BOX_OUT':'外工字褶'}
FIELDS = ('name_text','start_mm','end_mm','depth_mm','count','pitch_mm','angle_deg','end_angle_deg','strength','reverse','arrange',
          'stitch_start_mm','stitch_end_mm','face_width_mm','use_cut_allowance')
STAGES = {'END','SIDE','EDIT','DELETE'} | receiver_ui.STAGES
HINTS = {
    **receiver_ui.HINTS,
    'START':'点第一处净边开始，或点已有折线编辑',
    'END':'点同一裁片的另一处净边',
    'SIDE':'点基准线一侧的布面，选择向哪边加布',
    'EDIT':'核对预览，可改参数后确认',
    'DELETE':'核对要移除的褶与受影响部位，然后确认',
    'SELECTED':'点编辑调整，或选另一种褶继续制作',
}
_states = {}


@dataclass
class Draft:
    phase: str = 'START'
    kind: str = 'KNIFE'
    piece: str = ''
    ident: str = ''
    revision: int = -1
    anchors: list = field(default_factory=list)
    points: list = field(default_factory=list)
    source_line: str = ''
    add_side: str = 'LEFT'
    hover: object = None
    over_fold: tuple = ()
    over_line: str = ''
    side: str = ''
    sew_end: str = ''
    head_hover: str = ''
    range_mode: bool = False
    receiver: dict | None = None
    range_start: dict | None = None
    reference: object = None
    preview: dict = field(default_factory=dict)
    error: str = ''
    changing: bool = False
    previous: list = field(default_factory=list)
    following: list = field(default_factory=list)


def state(scene):
    return _states.setdefault(scene.session_uid, Draft())


def pending(context):
    s = _states.get(context.scene.session_uid) if context.scene else None
    return bool(s and s.phase in STAGES)


def updated(_, context):
    if context and context.scene:
        s = _states.get(context.scene.session_uid)
        if s and s.phase == 'EDIT' and not s.changing:
            refresh(context)


def number(label, default, minimum=0., maximum=100000.):
    return FloatProperty(name=label,default=default,min=minimum,max=maximum,precision=2,update=updated,
                         options={'SKIP_SAVE'})


class GPW_PleatSettings(bpy.types.PropertyGroup):
    name_text: StringProperty(name='名称',default='刀褶',update=updated,options={'SKIP_SAVE'})
    start_mm: number('起点沿净边 mm',0.)
    end_mm: number('末点沿净边 mm',0.)
    depth_mm: number('单侧折入深度 mm',20.,.001)
    use_cut_allowance: BoolProperty(name='使用已裁褶量',description='在现有净样上取两道折棱，保持裁边和袖山原长',update=updated,options={'SKIP_SAVE'})
    face_width_mm: number('中央面宽 mm',40.,.001)
    count: IntProperty(name='道数',default=1,min=1,update=updated,options={'SKIP_SAVE'})
    pitch_mm: number('相邻基准线间距 mm',30.,.001)
    angle_deg: number('起端折角 °',0.,0.,360.)
    end_angle_deg: number('末端折角 °',0.,0.,360.)
    strength: number('折线强度',1.)
    reverse: BoolProperty(name='反向折叠',update=updated,options={'SKIP_SAVE'})
    arrange: BoolProperty(name='从折叠摆位开始模拟',default=True,update=updated,options={'SKIP_SAVE'})
    stitch_start_mm: number('从起端压缝 mm',0.)
    stitch_end_mm: number('从末端压缝 mm',0.)


def form(scene):
    return {k:getattr(scene.gpw_pleat,k) for k in FIELDS}


def assign(scene, values):
    s = state(scene)
    s.changing = True
    try:
        for key, value in values.items():
            name = 'name_text' if key=='name' else key
            if name in FIELDS:
                setattr(scene.gpw_pleat,name,value)
    finally:
        s.changing = False


def reset(context, *, keep=False, kind=None):
    scene = context.scene
    old = state(scene)
    selected = api.view(scene)['pieces'].get(old.piece,{}).get('pleats',{}).get(old.ident)
    s = _states[scene.session_uid] = Draft(kind=kind or old.kind)
    if keep and selected:
        s.phase, s.piece, s.ident, s.kind = 'SELECTED',old.piece,old.ident,selected['kind']
    canvas.redraw(context)


def capture(scene):
    s = state(scene)
    keys = ('phase','kind','piece','ident','revision','anchors','points','source_line','add_side','sew_end','receiver','range_mode','range_start')
    return {**{k:deepcopy(getattr(s,k)) for k in keys}, 'form':form(scene)}


def remember(scene):
    s = state(scene)
    s.previous.append(capture(scene))
    s.following.clear()


def restore(context, data):
    s = state(context.scene)
    for key,value in data.items():
        if key != 'form':
            setattr(s,key,deepcopy(value))
    assign(context.scene,data['form'])
    s.hover,s.over_fold,s.over_line,s.side,s.preview,s.error = None,(),'', '',{},''
    if s.phase in {'EDIT','DELETE','SEW','UNSEW'}:
        refresh(context)
    canvas.redraw(context)


def history(context,redo):
    s = state(context.scene)
    source,dest = (s.following,s.previous) if redo else (s.previous,s.following)
    if source:
        dest.append(capture(context.scene))
        restore(context,source.pop())
        return True
    return False


def has_redo(context):
    s = _states.get(context.scene.session_uid)
    return bool(s and s.following and context.scene.gpw_ui.tool==TOOL)


def payload(scene):
    s = state(scene)
    if s.phase=='DELETE':
        return 'delete',dict(id=s.ident)
    if s.phase!='EDIT':
        raise ValueError(HINTS[s.phase])
    record = form(scene)
    distances = [record.pop(k) for k in ('start_mm','end_mm')]
    record.update(id=s.ident,kind=s.kind,name=record.pop('name_text'),add_side=s.add_side)
    if s.kind!='KNIFE' or not record['use_cut_allowance']:
        record.pop('use_cut_allowance')
    if s.kind not in ('BOX_IN','BOX_OUT'):
        record.pop('face_width_mm')
    if s.source_line:
        record['internal_line_id']=s.source_line
    elif len(s.anchors)==2:
        record['start'],record['end']=[dict(anchor,along_mm=distance) for anchor,distance in zip(s.anchors,distances)]
    return 'upsert',record


def refresh(context):
    s = state(context.scene)
    s.preview,s.error = {},''
    try:
        if s.phase in ('SEW','UNSEW'):
            s.preview=api.preview_pleat_sewing(context.scene,s.piece,s.ident,s.receiver,end=s.sew_end,
                                              operation='delete' if s.phase=='UNSEW' else 'upsert',
                                              actor='ui',expected_revision=s.revision)
        else:
            action,record = payload(context.scene)
            s.preview = api.preview_pleat(context.scene,s.piece,record,operation=action,actor='ui',expected_revision=s.revision)
    except (KeyError,ValueError,RuntimeError) as err:
        s.error = str(err)
    canvas.redraw(context)
    return bool(s.preview)


def resolve(context,finish):
    s = state(context.scene)
    if not finish:
        reset(context,keep=True)
        workspace.clear_session_recovery(context.scene)
        return True
    if not refresh(context):
        return False
    try:
        options=dict(actor='ui',expected_revision=s.revision,expected_signature=s.preview['signature'])
        if s.phase in ('SEW','UNSEW'):
            api.commit_pleat_sewing(context.scene,s.piece,s.ident,s.receiver,end=s.sew_end,
                                    operation='delete' if s.phase=='UNSEW' else 'upsert',**options)
        else:
            operation,record=payload(context.scene)
            api.commit_pleat(context.scene,s.piece,record,operation=operation,**options)
    except (KeyError,ValueError,RuntimeError) as err:
        s.error = str(err)
        canvas.redraw(context)
        return False
    reset(context,keep=s.phase!='DELETE')
    workspace.clear_session_recovery(context.scene)
    return True


def choose(context,pid,ident):
    if workspace.request_selection(context,pid):
        reset(context)
        s = state(context.scene)
        s.piece,s.ident,s.phase = pid,ident,'SELECTED'
        s.kind = api.view(context.scene)['pieces'][pid]['pleats'][ident]['kind']


def begin(context,pid):
    scene = context.scene
    if not workspace.request_selection(context,pid):
        return False
    remember(scene)
    s = state(scene)
    s.piece,s.ident,s.revision = pid,'pleat_'+uuid4().hex[:12],api.view(scene)['revision']
    angle = 90. if s.kind=='CREASE' else 0.
    assign(scene,dict(name=NAMES[s.kind],use_cut_allowance=False,depth_mm=20.,face_width_mm=40.,count=1,pitch_mm=30.,angle_deg=angle,
                      end_angle_deg=angle,strength=1.,reverse=False,arrange=True,stitch_start_mm=0.,stitch_end_mm=0.))
    return True


def action(context, op):
    scene,s = context.scene,state(context.scene)
    if op in {'JOIN','START_HEAD','END_HEAD','RANGE','UNLINK','FLIP_BAND'}:
        return receiver_ui.receive(context,s,op)
    if op=='ENTER':
        workspace.set_tool(context,TOOL)
    elif op=='EXIT':
        workspace.set_tool(context,'SELECT')
    elif op in NAMES:
        reset(context,kind=op)
    elif op=='PARAMS':
        workspace.toggle_shelf(context,'3D',show=True)
    elif op=='BACK':
        return history(context,False)
    elif op in ('CONFIRM','CANCEL'):
        return resolve(context,op=='CONFIRM')
    elif op=='REVERSE':
        scene.gpw_pleat.reverse = not scene.gpw_pleat.reverse
    elif op=='FLIP_SIDE':
        remember(scene)
        s.add_side = 'RIGHT' if s.add_side=='LEFT' else 'LEFT'
        refresh(context)
    elif op in ('EDIT','DELETE'):
        doc = api.view(scene)
        record = doc['pieces'].get(s.piece,{}).get('pleats',{}).get(s.ident)
        if not record:
            raise ValueError('请先点选已有折线或褶裥。')
        remember(scene)
        s.phase,s.kind,s.revision=op,record['kind'],doc['revision']
        s.source_line,s.add_side=record.get('internal_line_id',''),record['add_side']
        s.anchors = [deepcopy(record[k]) for k in ('start','end')]
        assign(scene,dict(record,use_cut_allowance=record.get('use_cut_allowance',False),start_mm=s.anchors[0]['along_mm'],end_mm=s.anchors[1]['along_mm']))
        refresh(context)
    canvas.redraw(context)
    return True


class GPW_OT_pleat_action(bpy.types.Operator):
    bl_idname = 'gpw.pleat_action'
    bl_label = '折线与褶裥'
    bl_description = '在裁片上绘制折线、刀褶或工字褶并设定折角与压褶刚度'
    action: StringProperty(options={'HIDDEN','SKIP_SAVE'})
    def execute(self,context):
        try:
            return {'FINISHED'} if action(context,self.action) else {'CANCELLED'}
        except (ValueError,KeyError,RuntimeError) as err:
            state(context.scene).error = str(err)
            self.report({'WARNING'},str(err))
            canvas.redraw(context)
            return {'CANCELLED'}


def observe(context,pixel,alt=False):
    s = state(context.scene)
    earlier = (s.hover,s.over_fold,s.over_line,s.side,s.head_hover)
    s.head_hover=''
    s.hover,s.over_fold,s.over_line,s.side = None,(),'', ''
    if pixel and canvas._mark_gutter(context,context.region.width,context.region.height)(pixel):
        doc,role = api.view(context.scene),workspace.role(context)
        if s.phase in receiver_ui.STAGES:
            receiver_ui.observe(context,doc,s,pixel,alt)
        if s.phase in ('START','SELECTED'):
            s.over_fold = view.pick_fold(context,doc,pixel,role)
        if role == '2D' and not s.over_fold:
            if s.phase in ('START','END'):
                s.hover = view.pick_edge(context,doc,pixel,s.piece if s.phase=='END' else '',
                                         s.points[-1] if s.points else None,alt,s.reference)
                if s.kind=='CREASE' and s.phase=='START' and not s.hover and doc.get('internal_lines'):
                    hit = internal_ui._hit(context,'2D',doc,pixel)
                    s.over_line = hit[0] if hit else ''
            elif s.phase=='SIDE':
                s.side = view.side_at(context,doc['pieces'][s.piece],*s.points,pixel) or ''
    if earlier!=(s.hover,s.over_fold,s.over_line,s.side,s.head_hover):
        canvas.redraw(context)


def click(context,event,pixel,quick=False):
    if event.type!='LEFTMOUSE' or event.value!='PRESS' or event.ctrl or event.oskey:
        return False
    if not canvas._mark_gutter(context,context.region.width,context.region.height)(pixel):
        return False
    doc = api.view(context.scene)
    if quick:
        if event.shift or event.alt:
            return False
        fold = view.pick_fold(context,doc,pixel,workspace.role(context))
        if not fold:
            return False
        workspace.set_tool(context,TOOL)
        if context.scene.gpw_ui.tool==TOOL:
            choose(context,*fold)
        return True
    observe(context,pixel,event.alt)
    s = state(context.scene)
    if s.phase in receiver_ui.STAGES:
        receiver_ui.click(context,s)
    elif s.over_fold:
        choose(context,*s.over_fold)
    elif s.over_line:
        line = doc['internal_lines'][s.over_line]
        if begin(context,line['piece']):
            s.source_line,s.phase = line['id'],'EDIT'
            refresh(context)
    elif s.hover:
        mark = s.hover
        if s.phase=='START':
            if not begin(context,mark.hit.piece):
                return True
        else:
            remember(context.scene)
        s.anchors.append(mark.anchor())
        assign(context.scene,{'start_mm' if len(s.anchors)==1 else 'end_mm':mark.hit.mm})
        s.points.append(mark.xy)
        s.hover,s.error = None,''
        if len(s.anchors)==1:
            s.phase = 'END'
        elif s.kind=='CREASE':
            s.phase = 'EDIT'
            refresh(context)
        else:
            s.phase = 'SIDE'
    elif s.phase=='SIDE' and s.side:
        remember(context.scene)
        s.add_side,s.phase = s.side,'EDIT'
        refresh(context)
    canvas.redraw(context)
    return True


def key(context,event,pixel):
    if event.value!='PRESS' or event.ctrl or event.oskey:
        return False
    s = state(context.scene)
    if event.type=='ESC':
        if pending(context):
            resolve(context,False)
        else:
            workspace.set_tool(context,'SELECT')
        return True
    if event.type in {'RET','NUMPAD_ENTER'} and pending(context):
        resolve(context,True)
        return True
    if event.type=='G' and s.phase in {'START','END'} and workspace.role(context)=='2D':
        pid = s.piece or (s.hover.hit.piece if s.hover else context.scene.gpw_ui.active_id)
        s.reference = internal_line_snap.pin(context,pixel,pid,knots=[gestures.Knot(p) for p in s.points],
                                             reference=s.reference)
        observe(context,pixel,event.alt)
        canvas.redraw(context)
        return True
    return False


def rows(context):
    s = state(context.scene)
    if s.phase in receiver_ui.STAGES:
        actions=[*receiver_ui.rows(api.view(context.scene),s),('BACK','退回一步'),('CANCEL','取消配缝')]
    elif s.phase in ('START','SELECTED'):
        actions = [(key,('新建' if s.phase=='SELECTED' else '')+name) for key,name in NAMES.items()]
        if s.phase=='SELECTED':
            actions[:0] = [('EDIT','编辑所选'),('DELETE','移除所选')]
            if s.kind != 'CREASE':
                actions.insert(1,('JOIN','接到腰／袖口带'))
        actions.append(('EXIT','退出工具'))
    elif s.phase in ('END','SIDE'):
        actions = [('BACK','退回一步'),('CANCEL','取消本次')]
    else:
        actions = [('PARAMS','参数与压缝长度'),('REVERSE','反向折叠')] if s.phase=='EDIT' else []
        if s.phase=='EDIT' and s.kind!='CREASE':
            actions.append(('FLIP_SIDE','换加布侧'))
        existing = s.ident in api.view(context.scene)['pieces'].get(s.piece,{}).get('pleats',{})
        confirm = '确认移除' if s.phase=='DELETE' else '保存修改' if existing else '确认折线' if s.kind=='CREASE' else '确认插褶'
        actions.extend([('CONFIRM',confirm),
                        ('BACK','退回一步'),('CANCEL','取消预览')])
    return [('PLEAT_'+key,label) for key,label in actions]


def panel(layout,context):
    s = state(context.scene)
    layout.label(text=NAMES[s.kind]+' · '+HINTS[s.phase],icon='MOD_CLOTH')
    if s.phase=='EDIT':
        fields = ['name_text']
        if not s.source_line:
            fields.extend(('start_mm','end_mm'))
        if s.kind!='CREASE':
            fields.extend(['depth_mm','count'])
            if s.kind=='KNIFE':
                fields.append('use_cut_allowance')
            if context.scene.gpw_pleat.count>1:
                fields.append('pitch_mm')
        if s.kind.startswith('BOX'):
            fields.append('face_width_mm')
        fields.extend(['angle_deg','end_angle_deg','strength','reverse','arrange'])
        if s.kind!='CREASE':
            fields.extend(['stitch_start_mm','stitch_end_mm'])
        for key in fields:
            layout.prop(context.scene.gpw_pleat,key)
        if s.kind != 'CREASE':
            layout.label(text='压缝长度控制两层从端部缝合的范围。')
        for item in s.preview.get('affected',()):
            layout.label(text=str(item))
    if s.error:
        layout.label(text=s.error,icon='ERROR')
    for op,label in rows(context):
        layout.operator('gpw.pleat_action',text=label).action=op.removeprefix('PLEAT_')


def draw(context,role,label):
    scene = context.scene
    doc = api.view(scene)
    active = scene.gpw_ui.tool==TOOL
    s = state(scene)
    for pid,piece in doc['pieces'].items():
        if workspace.is_visible(context,pid,role):
            for ident,group in piece.get('pleat_guides',{}).items():
                selected = active and (pid,ident) in {(s.piece,s.ident),s.over_fold}
                view.draw_group(context,doc,pid,group,role,active=selected)
    if not active:
        return
    group = s.preview.get('geometry')
    if group and s.phase=='EDIT':
        view.outline(context,doc,s.piece,s.preview['piece'],role)
        view.draw_group(context,doc,s.piece,group,role,active=True,trial=True)
    if s.over_line and role=='2D':
        line = doc['internal_lines'].get(s.over_line)
        if line:
            for path in line['paths']:
                for chain in view.paths(context,doc,line['piece'],path,role):
                    view.dart_ui._stroke(chain,view.NEW,3.)
    view.markers(context,doc,s,role,label)
    if s.phase in receiver_ui.STAGES:
        receiver_ui.draw(context,doc,s,role,label)
    hint = s.error or HINTS[s.phase]
    if s.phase=='SEW' and s.preview:
        hint = f"展开 {s.preview['flat_length_mm']:g} → 折后 {s.preview['finished_length_mm']:g} / 接收 {s.preview['receiver_length_mm']:g} mm · {hint}"
    if s.phase=='START' and s.kind=='CREASE':
        hint = '点两处净边，或点已有贯通直片内线赋角'
    if s.phase=='SIDE' and s.kind.startswith('BOX'):
        hint = f'点中央面所在侧 · 从第一道开量线保留 {scene.gpw_pleat.face_width_mm:g} mm 原布'
    if s.phase=='EDIT' and not s.error:
        settings = scene.gpw_pleat
        width = (2 if s.kind=='KNIFE' else 4)*settings.depth_mm*settings.count
        amount = f'加布 {width:g} mm · ' if s.kind!='CREASE' else ''
        if s.kind=='KNIFE' and settings.use_cut_allowance:
            amount=f'使用原布 {width:g} mm · '
        direction = '反向' if settings.reverse else '正向'
        hint = amount + f'{direction} · 起端 {settings.angle_deg:g}° · '+hint
        if role=='3D':
            hint = ('折叠摆位 · ' if settings.arrange else '摊平摆位 · ')+hint
    if s.reference:
        hint += ' · 已锁参考点 G'
    label(NAMES[s.kind]+' · '+hint,12,38,background=True,color=view.WARN if s.error else view.RIDGE,limit=context.region.width)


def export_pending(scene):
    return capture(scene) if state(scene).phase in STAGES else None


def restore_pending(context,payload):
    doc = api.view(context.scene)
    if (payload.get('phase') not in STAGES or payload.get('piece') not in doc['pieces']
            or payload.get('revision')!=doc['revision']):
        return False
    restore(context,payload)
    context.scene.gpw_ui.tool=TOOL
    return True


@persistent
def clear(*_):
    _states.clear()


def register():
    for cls in (GPW_PleatSettings,GPW_OT_pleat_action):
        bpy.utils.register_class(cls)
    bpy.types.Scene.gpw_pleat=bpy.props.PointerProperty(type=GPW_PleatSettings,options={'SKIP_SAVE'})
    bpy.app.handlers.undo_post.append(clear)
    bpy.app.handlers.redo_post.append(clear)


def unregister():
    for handlers in (bpy.app.handlers.undo_post,bpy.app.handlers.redo_post):
        if clear in handlers:
            handlers.remove(clear)
    clear()
    del bpy.types.Scene.gpw_pleat
    for cls in (GPW_OT_pleat_action,GPW_PleatSettings):
        bpy.utils.unregister_class(cls)
