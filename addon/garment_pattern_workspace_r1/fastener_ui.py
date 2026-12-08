"""Material-space button and buttonhole tools shared by the two pattern viewports."""

from dataclasses import dataclass
from math import cos, dist, hypot, radians, sin
from uuid import uuid4

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from . import api, internal_ui, placement_view, snapping, surface_pen_core, surface_pen_guides, worked_holes, workspace


TOOL = 'FASTENER'
PREFIX = 'FASTENER_'
NORMAL = {'SELECT', 'SELECT_PICK'}
INK = (.045, .075, .085, 1.)
BUTTON_COLOR = (.26, .83, .90, 1.)
HOLE_COLOR = (.99, .71, .32, 1.)
HIGHLIGHT = (1., .95, .39, 1.)
GUIDE = (.76, .85, .9, .88)
_states = {}


@dataclass
class Session:
    selected: str = ''
    mode: str = 'SELECT'
    area: int = 0
    hover: str = ''
    landing: tuple | None = None
    notice: str = ''
    row_request: dict | None = None
    row_preview: dict | None = None
    fit: dict | None = None
    fit_key: tuple | None = None
    fit_index: int = -1
    gap_key: tuple | None = None
    gap_text: str = ''


def state(scene):
    return _states.setdefault(scene.session_uid, Session())


def clear(*_):
    _states.clear()


def leave(scene):
    _states.pop(scene.session_uid, None)


def pending(context):
    session = _states.get(context.scene.session_uid)
    return (context.scene.gpw_ui.tool == TOOL and session is not None
            and session.mode == 'ROW' and session.row_request is not None)


def _records(doc):
    return doc.get('fasteners', {})


def _relation(doc, identifier):
    return next((p for p in doc.get('fastener_pairs', {}).values()
                 if identifier in (p['button'], p['hole'])), None)


def _status(pair):
    if not pair:
        return '未配对'
    if not pair['valid']:
        return pair.get('reason') or '配对失效'
    return '扣点连接已启用' if pair['closed'] else '已解开'


def _project(context, doc, pid, xy, *, visible=False, ids=None):
    if workspace.role(context) == '2D':
        return internal_ui._paper_pixel(context, doc['pieces'][pid], xy)
    if visible:
        world = surface_pen_core.visible_point(context, doc, pid, xy, visible_ids=ids, allow_running=True)
    else:
        world = surface_pen_core.paper_to_world(context.scene, doc, pid, xy, context=context, allow_running=True)
    return internal_ui._world_pixel(context, world)[0]


def _glyph(context, doc, record, ids):
    pid, xy = record['piece'], record['xy']
    if record.get('worked') and workspace.role(context)=='3D':
        from .worked_holes import shores
        banks=[_project(context,doc,pid,q,visible=True,ids=ids) for q in shores(record)]
        if any(b is None for b in banks):
            return None
        c=tuple((a+b)*.5 for a,b in zip(*banks))
    else:
        c = _project(context, doc, pid, xy, visible=True, ids=ids)
    if c is None:
        return None
    angle = radians(record['angle_deg'])
    axis = (cos(angle), sin(angle))
    half = record['size_mm'] / 2
    offsets = []
    for sign in (1, -1):
        point = (xy[0] + sign * half * axis[0], xy[1] + sign * half * axis[1])
        edge = _project(context, doc, pid, point)
        if edge is not None:
            offsets.append(((edge[0]-c[0])*sign, (edge[1]-c[1])*sign))
    if offsets:
        dx, dy = (sum(values)/len(offsets) for values in zip(*offsets))
        length = hypot(dx, dy)
        if length > .01:
            axis = (dx/length, dy/length)
    else:
        length = 0.
    radius = max(6. if record['kind'] == 'BUTTON' else 8., length)
    return c, axis, radius


def _glyphs(context, doc):
    role = workspace.role(context)
    records = _records(doc)
    if not records:
        return {}
    ids = surface_pen_guides.visible_ids(context, doc) if role == '3D' else None
    clear_area = internal_ui._clear_area(context, role)
    result = {}
    for ident, record in records.items():
        if not record['valid'] or not workspace.is_visible(context, record['piece'], role):
            continue
        glyph = _glyph(context, doc, record, ids)
        if glyph and clear_area(glyph[0]):
            result[ident] = glyph
    return result


def _ends(glyph):
    (cx, cy), (dx, dy), r = glyph
    return (cx-dx*r, cy-dy*r), (cx+dx*r, cy+dy*r)


def _pick(context, doc, pixel):
    records = _records(doc)
    selected = state(context.scene).selected
    choices = []
    for ident, glyph in _glyphs(context, doc).items():
        rec = records[ident]
        if workspace.is_locked(context, rec['piece']):
            continue
        center = dist(pixel, glyph[0])
        if rec['kind'] == 'BUTTON':
            gap = max(0., center-glyph[2])
        else:
            point, _ = snapping.nearest_on_segment(pixel, *_ends(glyph))
            gap = dist(point, pixel)
        if gap <= 5.5:
            choices.append((gap, center, ident != selected, ident))
    return min(choices)[-1] if choices else ''


def _landing(context, doc, event, pixel):
    from . import surface_pen_ui

    pid, xy, reason = surface_pen_ui._pick(context, doc, pixel)
    if not pid:
        return None, reason or '请指向裁片布面。'
    if workspace.is_locked(context, pid):
        return None, '这片裁片已锁定。'
    origins = [(r['xy'], r['name']) for r in _records(doc).values() if r['piece'] == pid and r['valid']]
    options, warning = surface_pen_guides.options(context, doc, pid, xy, pixel, origins=origins,
                                                 no_snap=event.alt, force=event.shift)
    if not options:
        return None, warning or '此处无法放置。'
    piece = doc['pieces'][pid]
    target = next((candidate for candidate in options if not worked_holes.opening_at(piece, candidate.xy)), None)
    if target is None:
        return None, '吸附落点在锁眼开口内，请移到有布的位置。'
    return (pid, tuple(target.xy), target.label or warning or '自由落点', target.origin), ''


def observe(context, event, pixel):
    s = state(context.scene)
    area = context.area.as_pointer()
    if not _records(api.view(context.scene)) and context.scene.gpw_ui.tool != TOOL:
        return
    if pixel is None:
        if area == s.area:
            s.hover, s.landing, s.area = '', None, 0
            context.area.tag_redraw()
        return
    doc = api.view(context.scene)
    s.area = area
    s.hover = _pick(context, doc, pixel)
    s.landing = None
    if context.scene.gpw_ui.tool == TOOL and s.mode in {'BUTTON', 'HOLE'}:
        s.landing, s.notice = _landing(context, doc, event, pixel)
    context.area.tag_redraw()


def _select(context, doc, ident):
    rec = _records(doc).get(ident)
    if not rec or workspace.is_locked(context, rec['piece']):
        return False
    if context.scene.gpw_ui.tool != TOOL:
        workspace.set_tool(context, TOOL)
    if context.scene.gpw_ui.tool != TOOL or not workspace.request_selection(context, rec['piece']):
        return False
    s = state(context.scene)
    s.fit = None
    s.selected, s.mode, s.notice, s.landing = ident, 'SELECT', '', None
    return True


def click(context, event, pixel):
    from . import canvas, fasteners

    tool = context.scene.gpw_ui.tool
    if tool not in NORMAL | {TOOL} or event.ctrl or event.oskey:
        return False
    if tool in NORMAL and (event.alt or event.shift):
        return False
    doc = api.view(context.scene)
    s = state(context.scene)
    ident = _pick(context, doc, pixel)
    try:
        if tool in NORMAL:
            if not ident:
                return False
            _select(context, doc, ident)
        elif s.mode == 'ROW':
            s.notice = '请确认或取消扣列预览。'
        elif s.mode == 'PAIR':
            if ident and _records(doc)[ident]['kind'] == 'HOLE':
                if _relation(doc, ident):
                    s.notice = '这个扣眼已有对岸，请先解除其配对。'
                else:
                    fasteners.pair(context.scene, s.selected, ident, actor='ui')
                    s.mode, s.notice = 'SELECT', '已配对，扣点连接已启用'
            else:
                s.notice = '请单击接收这颗纽扣的扣眼。'
        elif s.mode in {'BUTTON', 'HOLE'}:
            landing, reason = _landing(context, doc, event, pixel)
            if not landing:
                s.notice = reason
            elif ident:
                s.notice = '这里已有开合件，请选择空白布面。'
            else:
                pid, xy, *_ = landing
                new_id = uuid4().hex
                fasteners.put(context.scene, pid, xy, kind=s.mode, fastener_id=new_id, actor='ui')
                _select(context, api.view(context.scene), new_id)
        elif ident:
            _select(context, doc, ident)
        else:
            s.selected, s.notice = '', ''
    except (ValueError, RuntimeError, KeyError) as exc:
        s.notice = str(exc)
    canvas.redraw(context)
    return True


def _draw_glyph(glyph, kind, highlighted):
    c, (dx, dy), r = glyph
    color = BUTTON_COLOR if kind == 'BUTTON' else HOLE_COLOR
    if highlighted:
        color = HIGHLIGHT
    if kind == 'BUTTON':
        placement_view._screen_disk(c, r, color)
        placement_view._screen_ring(c, r, INK, 1.5)
        for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            hole = (c[0]+(i*dx-j*dy)*r*.29, c[1]+(i*dy+j*dx)*r*.29)
            placement_view._screen_disk(hole, max(1., r*.15), INK)
    else:
        start, end = _ends(glyph)
        cap = max(2.5, min(5., r*.22))
        lines = [(start, end)]
        for x, y in (start, end):
            lines.append(((x-dy*cap, y+dx*cap), (x+dy*cap, y-dx*cap)))
        placement_view._screen_lines(lines, INK, 5.)
        placement_view._screen_lines(lines, color, 2.4)
    if highlighted:
        placement_view._screen_ring(c, r+3., color, 1.6)


def _dashes(start, end, color):
    length = dist(start, end)
    if length < 1:
        return
    dx, dy = ((b-a)/length for a, b in zip(start, end))
    lines = [((start[0]+at*dx, start[1]+at*dy),
              (start[0]+min(at+6., length)*dx, start[1]+min(at+6., length)*dy))
             for at in range(0, int(length)+1, 11)]
    placement_view._screen_lines(lines, color, 1.5)


def _fit_rows(scene, doc, s):
    from . import closure_fit
    if s.fit and s.fit_key == closure_fit.snapshot_key(scene, doc) and s.selected and s.mode == 'SELECT':
        return s.fit['comparisons']
    if s.fit and s.mode == 'SELECT' and s.selected:
        s.notice = '扣位或试衣状态已变化，请重新检查。'
    s.fit = None
    return ()


def _fit_caption(doc, row):
    names = [doc['fasteners'][doc['fastener_pairs'][i]['button']]['name'] for i in row['pairs']]
    title = ' / '.join(names)
    bound = row['minimum_extension_pct']
    if bound is None:
        return f"{title} · 两岸纸样扣位间距差 {row['paper_difference_mm']:.2f} mm"
    return f"{title} · 两扣位间材料至少需伸长 {bound:.1f}%"


def _gap_label(scene, pair_id):
    from . import closure_fit, fasteners
    s = state(scene)
    doc = api.view(scene)
    key = (pair_id, closure_fit.snapshot_key(scene, doc))
    if s.gap_key == key:
        return s.gap_text
    row = fasteners.inspect_fit(scene, pair_id, compare=False)
    value = row['gap_mm']
    source = f"F{row['frame']}" if row['frame'] else '摆位'
    actual = '不可读' if value is None else f'{value:.2f} mm'
    s.gap_key = key
    button = _records(doc)[doc['fastener_pairs'][row['pair']]['button']]['name']
    s.gap_text = f"{button} · {source} · 两扣点相距 {actual} / 目标缝脚 {row['target_stem_mm']:g} mm"
    return s.gap_text


def draw(context, role, label):
    doc = api.view(context.scene)
    active = context.scene.gpw_ui.tool == TOOL
    if not active and not _records(doc):
        return
    s = state(context.scene)
    same_area = s.area == context.area.as_pointer()
    hover = s.hover if same_area else ''
    records, glyphs = _records(doc), _glyphs(context, doc)
    selected = s.selected if active else ''
    pair = _relation(doc, selected) if selected else None
    comparisons = _fit_rows(context.scene, doc, s) if active else ()
    focused = comparisons[s.fit_index] if comparisons and s.fit_index >= 0 else None
    if focused:
        for bank in (0, 1):
            a,b = focused['endpoints'][bank], focused['endpoints'][bank+2]
            if a in glyphs and b in glyphs:
                _dashes(glyphs[a][0], glyphs[b][0], GUIDE)
    if pair and pair['button'] in glyphs and pair['hole'] in glyphs:
        _dashes(glyphs[pair['button']][0], glyphs[pair['hole']][0], HIGHLIGHT if pair['closed'] else GUIDE)
    if active and s.mode == 'PAIR' and selected in glyphs and hover in glyphs:
        _dashes(glyphs[selected][0], glyphs[hover][0], GUIDE)
    for ident, glyph in glyphs.items():
        rec = records[ident]
        highlight = ident in {hover, selected} or bool(focused and ident in focused['endpoints'])
        _draw_glyph(glyph, rec['kind'], highlight)
        if active or highlight:
            text = rec['name']
            if highlight:
                text += ' · '+_status(_relation(doc, ident))
                if s.mode == 'PAIR' and ident == hover:
                    text += ' · '+doc['pieces'][rec['piece']]['name']
            x, y = glyph[0]
            label(text, x+glyph[2]+6, y+5, size=12, color=HIGHLIGHT if highlight else GUIDE,
                  background=highlight, limit=placement_view.overlay_width(context, context.region, y))
    if not active:
        return
    if pair and s.mode == 'SELECT':
        label(_gap_label(context.scene, pair['id']), 12, 36, background=True,
              limit=placement_view.overlay_width(context, context.region, 36))
    if focused:
        label(_fit_caption(doc, focused), 12, 60, background=True,
              limit=placement_view.overlay_width(context, context.region, 60))
        if focused['reason']:
            label(focused['reason'], 12, 84, background=True,
                  limit=placement_view.overlay_width(context, context.region, 84))
    if s.mode == 'ROW' and s.row_request:
        actions = s.row_request['fastener_actions']
        for index, change in enumerate(actions, 1):
            removed = change['op'] == 'remove'
            item = (records if removed else s.row_preview).get(change['id'])
            if item is None:
                continue
            if not workspace.is_visible(context, item['piece'], role):
                continue
            glyph = _glyph(context, doc, item, None)
            if glyph:
                _draw_glyph(glyph, item['kind'], True)
                (x, y), _, radius = glyph
                if removed:
                    color = (1., .35, .28, 1.)
                    placement_view._screen_lines([((x-radius,y-radius),(x+radius,y+radius)),
                                                  ((x-radius,y+radius),(x+radius,y-radius))], color, 2.5)
                    caption = '移除 · 解除配对' if _relation(doc, item['id']) else '移除'
                else:
                    color, caption = HIGHLIGHT, str(index)
                label(caption, x+radius+4, y+4, size=12, color=color)
    notice = s.notice
    if s.landing and same_area and s.mode in {'BUTTON','HOLE'}:
        pid, xy, snap, origin = s.landing
        target = _project(context, doc, pid, xy)
        if target:
            placement_view._screen_ring(target, 8., HIGHLIGHT)
            if origin:
                start = _project(context, doc, pid, origin)
                if start:
                    _dashes(start, target, GUIDE)
            notice = f"{doc['pieces'][pid]['name']} · {xy[0]:.2f}, {xy[1]:.2f} mm · {snap}"
    if not notice:
        notice = {'BUTTON':'单击布面放纽扣 · Alt 暂停吸附', 'HOLE':'单击布面放扣眼 · Alt 暂停吸附',
                  'PAIR':'单击对岸扣眼 · Esc 取消'}.get(s.mode, '单击纽扣或扣眼 · Esc 退出')
    label(notice, 12, 12, background=True, limit=placement_view.overlay_width(context, context.region, 12))


def rows(scene):
    s = state(scene)
    doc = api.view(scene)
    record = _records(doc).get(s.selected)
    if s.mode == 'ROW' and s.row_request:
        return [(PREFIX+'CONFIRM_ROW','确认整列'), (PREFIX+'CANCEL','取消扣列'), (PREFIX+'EXIT','退出开合件'), (PREFIX+'WAIT','完成或取消后模拟')]
    result = [('EXIT','退出开合件'), ('BUTTON','放纽扣'), ('HOLE','放扣眼')]
    if s.mode != 'SELECT':
        result.insert(1, ('CANCEL','取消本次操作'))
    if record:
        pair = _relation(doc, s.selected)
        if pair:
            if s.mode == 'SELECT':
                result.insert(1, ('FIT','检查扣距'))
                comparisons = _fit_rows(scene, doc, s)
                if comparisons and (len(comparisons) > 1 or s.fit_index < 0):
                    result.insert(2, ('FIT_NEXT','下一组扣位'))
            result.append(('TOGGLE', '解开' if pair['closed'] else '复扣'))
            result.append(('OTHER','选对岸'))
            result.append(('UNPAIR','解除配对'))
        elif record['kind'] == 'BUTTON':
            result.append(('PAIR','配扣眼'))
        result.append(('EDIT','精调开合件'))
        if record.get('layout_row'):
            result.append(('EDIT_ROW','调整整列'))
    if s.mode == 'SELECT':
        from . import simulation_controls
        result[1:1] = [('SIM', simulation_controls.playback_label(scene)), ('RESET','还原摆位')]
    else:
        result.append(('WAIT','完成或取消后模拟'))
    result.extend([('ROW','沿线等分扣列'), ('LIST','开合件清单')])
    return [(PREFIX+action,title) for action,title in result]


def action(context, operation, target=''):
    from . import canvas, fasteners
    scene = context.scene
    if operation in {'SIM','RESET','WAIT'}:
        if state(scene).mode != 'SELECT':
            state(scene).notice = '请先完成或取消当前操作，再切换模拟。'
        else:
            operator = bpy.ops.gpw.sim_toggle if operation == 'SIM' else bpy.ops.gpw.sim_reset
            if operation != 'WAIT' and operator.poll():
                operator()
        canvas.redraw(context)
        return
    if operation == 'EXIT':
        workspace.set_tool(context, 'SELECT')
        return
    if context.scene.gpw_ui.tool != TOOL:
        workspace.set_tool(context, TOOL)
        if context.scene.gpw_ui.tool != TOOL:
            return
    doc = api.view(scene)
    s = state(scene)
    rec = _records(doc).get(s.selected)
    pair = _relation(doc, s.selected) if rec else None
    s.landing, s.notice = None, ''
    if operation == 'FIT' and pair:
        from . import closure_fit, live_cloth
        if live_cloth.state(scene) == live_cloth.RUNNING:
            from . import cloth_grab_ui
            if cloth_grab_ui.state(scene).holding:
                cloth_grab_ui.finish(scene)
            live_cloth.pause(scene)
        s.fit = fasteners.inspect_fit(scene, pair['id'])
        s.fit_key = closure_fit.snapshot_key(scene, doc)
        comparisons = s.fit['comparisons']
        s.fit_index = next((i for i, row in enumerate(comparisons) if pair['id'] in row['pairs']), -1)
        if s.fit_index < 0:
            s.notice = f"{rec['name']} 没有可比较的扣位组"
            if s.fit['note']:
                s.notice += ' · ' + s.fit['note']
        else:
            s.notice = f"已检查 {len(comparisons)} 组扣位 · 清单可点选"
    elif operation in {'FIT_FOCUS', 'FIT_NEXT'}:
        comparisons = _fit_rows(scene, doc, s)
        if comparisons:
            index = (s.fit_index+1) % len(comparisons) if operation == 'FIT_NEXT' else int(target)
            if not 0 <= index < len(comparisons):
                raise ValueError('扣位清单已变化，请重新检查。')
            current, key = s.fit, s.fit_key
            if not _select(context, doc, comparisons[index]['endpoints'][0]):
                raise ValueError('该组扣位的所属裁片已锁定。')
            s.fit, s.fit_key, s.fit_index = current, key, index
    elif operation == 'CONFIRM_ROW' and s.row_request:
        request = s.row_request
        api.commit(scene, request, actor='ui')
        s.row_request, s.row_preview, s.mode = None, None, 'SELECT'
        _select(context, api.view(scene), request['fastener_actions'][0]['id'])
    elif operation in {'ENTER','CANCEL','BUTTON','HOLE'}:
        s.row_request, s.row_preview = None, None
        s.mode = operation if operation in {'BUTTON','HOLE'} else 'SELECT'
    elif operation == 'SELECT':
        _select(context, doc, target)
    elif operation == 'PAIR' and rec and rec['kind'] == 'BUTTON' and not pair:
        s.mode = 'PAIR'
    elif operation == 'TOGGLE' and pair:
        fasteners.set_closed(scene, pair['id'], not pair['closed'], actor='ui')
        s.mode = 'SELECT'
    elif operation == 'UNPAIR' and pair:
        fasteners.unpair(scene, pair['id'], actor='ui')
        s.mode = 'SELECT'
    elif operation == 'OTHER' and pair:
        _select(context, doc, pair['hole'] if pair['button'] == s.selected else pair['button'])
    elif operation == 'DELETE' and rec:
        fasteners.remove(scene, s.selected, actor='ui')
        s.selected, s.mode = '', 'SELECT'
    elif operation == 'LIST':
        workspace.toggle_shelf(context, workspace.role(context), show=True)
    canvas.redraw(context)


def _open_settings(context, mode):
    operation = mode.removeprefix(PREFIX)
    if operation in {'ROW','EDIT_ROW'}:
        bpy.ops.gpw.fastener_row('INVOKE_DEFAULT', edit_current=operation == 'EDIT_ROW')
    else:
        bpy.ops.gpw.fastener_edit('INVOKE_DEFAULT')


def dispatch(context, mode):
    operation = mode.removeprefix(PREFIX)
    if operation in {'ROW','EDIT_ROW','EDIT'}:
        from . import seam_ui
        seam_ui.arm_popup(context, mode, _open_settings)
    else:
        bpy.ops.gpw.fastener_action(action=operation)


def panel(layout, context):
    doc = api.view(context.scene)
    s = state(context.scene)
    pair = _relation(doc, s.selected)
    if pair:
        for line in _gap_label(context.scene, pair['id']).rsplit(' / ', 1):
            layout.label(text=line)
    comparisons = _fit_rows(context.scene, doc, s)
    if s.fit and s.fit_index < 0:
        layout.label(text=s.notice, icon='INFO')
    if comparisons:
        box = layout.box()
        box.label(text='同两片上两组扣位之间的材料')
        for i, row in enumerate(comparisons):
            bound = row['minimum_extension_pct']
            value = (f"至少需伸长 {bound:.1f}%" if bound is not None else f"纸样间距差 {row['paper_difference_mm']:.2f} mm")
            names = ' / '.join(doc['fasteners'][key]['name'] for key in row['endpoints'][::2])
            op = box.operator('gpw.fastener_action', text=value+' · '+names, depress=i==s.fit_index)
            op.action, op.target = 'FIT_FOCUS', str(i)
        if s.fit_index >= 0:
            row = comparisons[s.fit_index]
            for pid, length in row['paper_distances_mm'].items():
                box.label(text=f"{doc['pieces'][pid]['name']} · 纸样站距 {length:.2f} mm")
            if row['reason']:
                box.label(text=row['reason'])
            else:
                box.label(text=f"固定岸弦长 {row['fixed_chord_mm']:.2f} mm")
                box.label(text=f"可动岸直达材料路径 {row['material_path_mm']:.2f} mm")
                box.label(text=f"两颗纽扣的缝脚合计 {row['stem_sum_mm']:.2f} mm")
    for key, title in rows(context.scene):
        op = key.removeprefix(PREFIX)
        if op in {'ROW','EDIT_ROW'}:
            layout.operator_context = 'INVOKE_DEFAULT'
            layout.operator('gpw.fastener_row', text=title).edit_current = op == 'EDIT_ROW'
        elif op == 'EDIT':
            layout.operator_context = 'INVOKE_DEFAULT'
            layout.operator('gpw.fastener_edit', text=title)
        elif op != 'LIST':
            layout.operator('gpw.fastener_action', text=title, depress=op == s.mode).action = op
    rec = _records(doc).get(s.selected)
    if rec:
        box = layout.box()
        box.label(text=rec['name']+' · '+_status(_relation(doc, s.selected)))
        xy = rec['xy']
        box.label(text=f"{doc['pieces'][rec['piece']]['name']} · {xy[0]:.2f}, {xy[1]:.2f} mm")
        dimension = '直径' if rec['kind']=='BUTTON' else '长度'
        box.label(text=f"{dimension} {rec['size_mm']:g} mm · {rec['angle_deg']:g}°")
        if rec['kind'] == 'BUTTON':
            box.label(text=f"缝脚 {rec['stem_mm']:g} mm")
            from . import fastener_objects
            style = fastener_objects.template(context.scene, rec['id'])
            label = '四孔树脂纽扣'
            if style and style.snapshot:
                label = style.source.name if style.source else style.snapshot.name + '（已存外形）'
            box.label(text='五金外形 · '+label)
            box.operator_context = 'INVOKE_DEFAULT'
            box.operator('gpw.fastener_template', text='选择五金模板')
        if rec.get('reason'):
            box.label(text=rec['reason'], icon='ERROR')
        box.operator('gpw.fastener_action', text='删除此开合件', icon='TRASH').action='DELETE'
    layout.label(text='开合件清单')
    for ident, item in _records(doc).items():
        title = item['name']+' · '+_status(_relation(doc, ident))
        op = layout.operator('gpw.fastener_action', text=title, depress=ident==s.selected)
        op.action, op.target = 'SELECT', ident


class GPW_OT_fastener_action(bpy.types.Operator):
    bl_idname = 'gpw.fastener_action'
    bl_label = '开合件'
    bl_description = '放置、移动、配对或删除纽扣与扣眼等服装开合件结构'
    action: StringProperty(default='ENTER', options={'SKIP_SAVE'})
    target: StringProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        try:
            action(context, self.action, self.target)
        except (ValueError, RuntimeError, KeyError) as exc:
            state(context.scene).notice = str(exc)
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class GPW_OT_fastener_edit(bpy.types.Operator):
    bl_idname = 'gpw.fastener_edit'
    bl_label = '精调开合件'
    bl_description = '按精确数值调整选中纽扣或扣眼的沿边距离、内缩量与开合状态'
    ident: StringProperty(options={'HIDDEN'})
    name_value: StringProperty(name='名称')
    x: FloatProperty(name='片内 X (mm)', precision=3)
    y: FloatProperty(name='片内 Y (mm)', precision=3)
    size: FloatProperty(name='尺寸 (mm)', min=.001, precision=3)
    angle: FloatProperty(name='角度 (°)', precision=2)
    stem: FloatProperty(name='缝脚长度 (mm)', min=0., precision=3)
    worked: BoolProperty(name='沿锁眼实开槽',default=False)

    def invoke(self, context, event):
        rec = _records(api.view(context.scene)).get(state(context.scene).selected)
        if not rec:
            return {'CANCELLED'}
        self.ident, self.name_value = rec['id'], rec['name']
        self.worked = rec.get('worked',False)
        self.x, self.y = rec['xy']
        self.size, self.angle, self.stem = rec['size_mm'], rec['angle_deg'], rec['stem_mm']
        return context.window_manager.invoke_props_dialog(self, width=330)

    def draw(self, context):
        rec = _records(api.view(context.scene)).get(self.ident)
        if not rec:
            return
        layout = self.layout
        layout.prop(self, 'name_value')
        row = layout.row(align=True)
        row.prop(self, 'x')
        row.prop(self, 'y')
        layout.prop(self, 'size', text='直径 (mm)' if rec['kind']=='BUTTON' else '扣眼长度 (mm)')
        layout.prop(self, 'angle')
        if rec['kind'] == 'BUTTON':
            layout.prop(self, 'stem')
        else:
            layout.prop(self,'worked')
        layout.label(text='确认后更新两窗标记和材料定位。')

    def execute(self, context):
        from . import canvas, fasteners
        rec = _records(api.view(context.scene)).get(self.ident)
        if not rec or workspace.is_locked(context, rec['piece']):
            return {'CANCELLED'}
        try:
            fasteners.put(context.scene, rec['piece'], (self.x, self.y), kind=rec['kind'],
                          fastener_id=self.ident, name=self.name_value, size_mm=self.size,
                          angle_deg=self.angle, stem_mm=self.stem, worked=self.worked, actor='ui')
        except (ValueError, RuntimeError, KeyError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        canvas.redraw(context)
        return {'FINISHED'}


# Dynamic Blender enums retain identifiers and UI labels by reference.
_enum_text = {}


def _choices(items):
    return [tuple(_enum_text.setdefault(text, text) for text in item) for item in items]


def _pieces(self, context):
    if context is None:
        return []
    return _choices((p['id'], p['name'], '') for p in api.view(context.scene)['pieces'].values()
                    if workspace.is_visible(context, p['id']) and not workspace.is_locked(context, p['id']))


def _guides(self, context):
    if context is None:
        return []
    doc = api.view(context.scene)
    piece = doc['pieces'].get(self.piece)
    if not piece:
        return []
    if self.guide_kind == 'EDGE':
        return _choices((e['id'], f"净边 {i} · {e['id']}", '') for i,e in enumerate(piece['edges'],1))
    return _choices((line['id'], line['name'], '') for line in doc['internal_lines'].values()
                    if line['valid'] and not line['closed'] and line['piece'] == self.piece)


class GPW_OT_fastener_row(bpy.types.Operator):
    bl_idname = 'gpw.fastener_row'
    bl_label = '预览等分扣列'
    bl_description = '沿所选净边按数量或间距自动等分排布一列纽扣与对应扣眼'
    edit_current: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})
    row_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    piece: EnumProperty(name='裁片', items=_pieces)
    guide_kind: EnumProperty(name='基准类型', items=[('LINE','片内线',''), ('EDGE','净边','')])
    guide: EnumProperty(name='基准线', items=_guides)
    kind: EnumProperty(name='开合件', items=[('BUTTON','纽扣',''), ('HOLE','扣眼','')])
    count: IntProperty(name='数量', default=5, min=2)
    start_mm: FloatProperty(name='首端留距 (mm)', default=5., min=0., precision=2)
    end_mm: FloatProperty(name='末端留距 (mm)', default=5., min=0., precision=2)
    size: FloatProperty(name='直径／长度 (mm)', default=12., min=.001, precision=2)
    angle: FloatProperty(name='角度 (°)', precision=2)

    def invoke(self, context, event):
        pieces = _pieces(self, context)
        if not pieces:
            self.report({'WARNING'}, '请先准备可见且未锁定的裁片。')
            return {'CANCELLED'}
        active = context.scene.gpw_ui.active_id
        self.piece = active if active in {p[0] for p in pieces} else pieces[0][0]
        self.row_id = uuid4().hex
        if self.edit_current:
            record = _records(api.view(context.scene)).get(state(context.scene).selected)
            row = record and record.get('layout_row')
            if not row or record['piece'] not in {p[0] for p in pieces}:
                self.report({'WARNING'}, '请选择可见、未锁定的一列扣件。')
                return {'CANCELLED'}
            self.piece, self.kind = record['piece'], record['kind']
            self.row_id, self.count = row['id'], row['count']
            self.start_mm, self.end_mm = row['start_mm'], row['end_mm']
            self.guide_kind = row['guide_kind']
            if row['guide'] in {g[0] for g in _guides(self, context)}:
                self.guide = row['guide']
            else:
                self.report({'WARNING'}, '原基准线已改变，请重新选择一条线后预览。')
        elif not _guides(self, context):
            self.guide_kind = 'EDGE'
        return context.window_manager.invoke_props_dialog(self, width=340, confirm_text='预览全部落点')

    def draw(self, context):
        layout = self.layout
        if self.edit_current:
            layout.label(text=api.view(context.scene)['pieces'][self.piece]['name']+' · 调整整列')
        else:
            layout.prop(self, 'piece')
        layout.prop(self, 'guide_kind', expand=True)
        layout.prop(self, 'guide')
        if not self.edit_current:
            layout.prop(self, 'kind', expand=True)
        layout.prop(self, 'count')
        row = layout.row(align=True)
        row.prop(self, 'start_mm')
        row.prop(self, 'end_mm')
        if not self.edit_current:
            layout.prop(self, 'size')
            layout.prop(self, 'angle')

    def execute(self, context):
        from . import canvas, fasteners
        if not self.piece or not self.guide:
            self.report({'WARNING'}, '请选择裁片和有效基准线。')
            return {'CANCELLED'}
        try:
            doc = api.view(context.scene)
            options = {} if self.edit_current else dict(size_mm=self.size, angle_deg=self.angle)
            actions = fasteners.row_actions(context.scene, self.piece, self.guide, kind=self.kind,
                                           count=self.count, start_mm=self.start_mm, end_mm=self.end_mm,
                                           row_id=self.row_id or uuid4().hex, guide_kind=self.guide_kind,
                                           allow_unpair=True, **options)
            request = {'fastener_actions':actions, 'expected_revision':doc['revision']}
            preview = api.preview(context.scene, request, actor='ui')['document']['fasteners']
        except (ValueError, RuntimeError, KeyError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        s = state(context.scene)
        s.row_request, s.row_preview, s.mode, s.landing = request, preview, 'ROW', None
        removed = [a['id'] for a in actions if a['op'] == 'remove']
        releases = sum(_relation(doc, key) is not None for key in removed)
        s.notice = f'{self.count} 个落点 · 检查编号后确认整列。'
        if removed:
            s.notice = f'保留 {self.count} 处，移除 {len(removed)} 处，解除 {releases} 对。确认后生效。'
        canvas.redraw(context)
        return {'FINISHED'}


class GPW_OT_fastener_template(bpy.types.Operator):
    bl_idname = 'gpw.fastener_template'
    bl_label = '选择纽扣五金模板'
    bl_description = '为当前开合件切换预设纽扣外观与五金尺寸模板'
    bl_options = {'UNDO'}
    ident: StringProperty(options={'HIDDEN'})
    source: StringProperty(name='网格模板', options={'SKIP_SAVE'})

    def invoke(self, context, event):
        from . import fastener_objects
        self.ident = state(context.scene).selected
        existing = fastener_objects.template(context.scene, self.ident)
        self.source = existing.source.name if existing and existing.source else ''
        return context.window_manager.invoke_props_dialog(self, width=355)

    def draw(self, context):
        self.layout.prop_search(self, 'source', bpy.data, 'objects')
        self.layout.label(text='局部 XY 为扣面，按直径缩放。清空后恢复四孔纽扣。')

    def execute(self, context):
        from . import fastener_objects
        try:
            source = bpy.data.objects.get(self.source) if self.source else None
            if self.source and source is None:
                raise ValueError('找不到这个五金模板。')
            fastener_objects.set_template(context.scene,self.ident,source)
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


def register():
    bpy.utils.register_class(GPW_OT_fastener_template)
    bpy.utils.register_class(GPW_OT_fastener_action)
    bpy.utils.register_class(GPW_OT_fastener_edit)
    bpy.utils.register_class(GPW_OT_fastener_row)


def unregister():
    bpy.utils.unregister_class(GPW_OT_fastener_row)
    bpy.utils.unregister_class(GPW_OT_fastener_edit)
    bpy.utils.unregister_class(GPW_OT_fastener_action)
    bpy.utils.unregister_class(GPW_OT_fastener_template)
    clear()
    _enum_text.clear()

