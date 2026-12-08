"""Choose the folded end and its receiving band in the ordinary pattern canvas."""
from math import dist

import blf

from . import api, canvas, internal_ui, pleat_view as view, seams, snapping, workspace

STAGES = {'HEAD','BAND','BAND_END','SEW','UNSEW'}
HINTS = {'HEAD':'点标出的起端或末端', 'BAND':'在另一片上点接收净边，靠近哪端就从哪端配',
         'BAND_END':'点这条接收边的另一端，确定局部缝段',
         'SEW':'核对材料折返段、缝向与两岸净长，再确认',
         'UNSEW':'确认解除这端的褶头缝，原有的普通缝保留'}


def ends(doc,s):
    group=doc['pieces'][s.piece]['pleat_guides'][s.ident]
    axis=group['units'][0]['lines'][0]
    return {'start':axis[0],'end':axis[-1]}


def saved(doc,s):
    return next((head for head in doc.get('pleat_receivers',{}).values()
                 if (head['piece'],head['pleat'],head['end'])==(s.piece,s.ident,s.sew_end)),None)


def receive(context,s,op):
    from . import pleat_ui as ui
    scene=context.scene
    doc=api.view(scene)
    if op=='JOIN':
        ui.remember(scene)
        s.phase,s.revision,s.sew_end='HEAD',doc['revision'],''
        s.receiver,s.range_start,s.range_mode=None,None,False
    elif op in ('START_HEAD','END_HEAD'):
        ui.remember(scene)
        s.sew_end='start' if op=='START_HEAD' else 'end'
        s.phase='BAND'
        s.receiver,s.range_start,s.range_mode=None,None,False
    elif op=='RANGE':
        ui.remember(scene)
        s.range_mode=not s.range_mode
        s.range_start=None
        s.phase='BAND'
    elif op=='UNLINK':
        ui.remember(scene)
        s.phase='UNSEW'
    elif op=='FLIP_BAND':
        ui.remember(scene)
        s.receiver=dict(s.receiver,reverse=not s.receiver['reverse'])
    else:
        return False
    s.error,s.hover,s.preview='',None,{}
    if s.phase in {'SEW','UNSEW'}:
        ui.refresh(context)
    canvas.redraw(context)
    return True


def rows(doc,s):
    if s.phase=='HEAD':
        return [('START_HEAD','选起端'),('END_HEAD','选末端')]
    if s.phase in ('BAND','BAND_END'):
        items=[('RANGE','改取整边' if s.range_mode else '只缝一段')]
        if saved(doc,s):
            items.append(('UNLINK','解除此端的缝'))
        return items
    if s.phase=='SEW':
        return [('FLIP_BAND','翻转接收方向'),('CONFIRM','确认接到带上')]
    return [('CONFIRM','确认解除')]


def observe(context,doc,s,pixel,alt):
    s.head_hover=''
    if workspace.role(context)!='2D':
        return
    if s.phase=='HEAD':
        choices=[]
        piece=doc['pieces'][s.piece]
        for key,xy in ends(doc,s).items():
            at=internal_ui._paper_pixel(context,piece,xy)
            if at and dist(at,pixel)<=17.:
                choices.append((dist(at,pixel),key))
        s.head_hover=min(choices)[1] if choices else ''
    elif s.phase in ('BAND','BAND_END'):
        pid=s.range_start['piece'] if s.range_start else ''
        mark=view.pick_edge(context,doc,pixel,pid,alt=alt)
        if mark and mark.hit.piece!=s.piece and (not s.range_start or mark.hit.edge==s.range_start['edge']):
            s.hover=mark


def click(context,s):
    from . import pleat_ui as ui
    if s.phase=='HEAD' and s.head_hover:
        receive(context,s,'START_HEAD' if s.head_hover=='start' else 'END_HEAD')
        return
    if s.phase not in ('BAND','BAND_END') or not s.hover:
        return
    mark=s.hover.hit
    ui.remember(context.scene)
    if s.range_mode and not s.range_start:
        s.range_start=dict(piece=mark.piece,edge=mark.edge,mm=mark.mm)
        s.phase='BAND_END'
    else:
        if s.range_start:
            start=s.range_start['mm']
            s.receiver=mark.span(start,mark.mm)
        else:
            s.receiver=mark.whole()
        s.phase='SEW'
        ui.refresh(context)
    s.hover=None
    canvas.redraw(context)


def _station_labels(context, stations, occupied, label):
    """Keep the numbers for both banks attached to their actual material stations."""
    groups = []
    for side, number, at, color in stations:
        group = next((item for item in groups if item['side'] == side and dist(at, item['at']) <= 3.), None)
        if group is None:
            groups.append(dict(side=side, numbers=[number], at=at, color=color))
        else:
            group['numbers'].append(number)

    blf.size(canvas._BLF_FONT, 13)
    width, height = context.region.width, context.region.height
    for group in groups:
        at = group['at']
        caption = '/'.join(map(str, group['numbers']))
        span = blf.dimensions(canvas._BLF_FONT, caption)[0]
        # Opposite label rows keep the two banks legible even when the band sits on the cloth.
        direction = -1 if group['side'] == 'source_side' else 1
        choices = []
        for row in (1, 2, -1, 3, -2, 4):
            for shift in (0., -14., 14.):
                x = max(6., min(width - span - 6., at[0] - span * .5 + shift))
                y = max(8., min(height - 20., at[1] + direction * row * 24. - 6.))
                box = (x - 6., y - 5., x + span + 6., y + 17.)
                overlap = sum(max(0., min(box[2], b[2]) - max(box[0], b[0])) *
                              max(0., min(box[3], b[3]) - max(box[1], b[1])) for b in occupied)
                choices.append((overlap, x, y, box))
                if overlap == 0.:
                    break
            if choices[-1][0] == 0.:
                break
        _, x, y, box = min(choices, key=lambda item: item[0])
        occupied.append(box)
        anchor = (min(max(at[0], box[0]), box[2]), min(max(at[1], box[1]), box[3]))
        view.placement_view._screen_lines([(at, anchor)], group['color'], 1.)
        label(caption, x, y, background=True, limit=width)


def draw(context,doc,s,role,label):
    if not s.piece in doc['pieces'] or s.ident not in doc['pieces'][s.piece].get('pleat_guides',{}):
        return
    occupied = []
    for key,xy in ends(doc,s).items():
        if s.sew_end and key!=s.sew_end:
            continue
        project=internal_ui._projector(context,doc,{'piece':s.piece},role)
        at=project(xy)[0]
        if at:
            color=view.NEW if key in (s.sew_end,s.head_hover) else view.RIDGE
            view.ring(at,color,7.)
            label('起端' if key=='start' else '末端',at[0]+9,at[1]+9,background=True,limit=context.region.width)
            occupied.append((at[0]+3, at[1]+4, at[0]+44, at[1]+26))
    if s.phase=='SEW':
        stations = []
        for index,segment in enumerate(s.preview.get('segments',())):
            pair=[]
            color=view.RIDGE if segment['reversed'] else view.FOLD
            for side in ('source_side','receiver_side'):
                edge=segment[side]
                points=[seams.sample_side(doc,edge,t/8) for t in range(9)]
                chain=view.paths(context,doc,edge['piece'],points,role)
                for line in chain:
                    view.dart_ui._stroke(line,color,2.5)
                at=internal_ui._projector(context,doc,{'piece':edge['piece']},role)(points[4])[0]
                if at:
                    pair.append(at)
                    stations.append((side, index+1, at, color))
            if len(pair)==2:
                view.placement_view._screen_lines(view.dart_ui._dashed(pair),color,1.)
        _station_labels(context, stations, occupied, label)
