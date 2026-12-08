"""Show the selected material point and an independent, lighter hover preview."""
from math import cos, dist, sin, tau

from bpy_extras import view3d_utils
from mathutils import Vector

from . import api, cloth_grab_ui, internal_ui, placement_view, spatial_toolbar, workspace, worn_grab


_POINT = (.12, .77, 1., 1.)
_RANGE = (.25, .80, 1., .78)
_HOVER = (.61, .84, .91, .56)
_TARGET = (1., .65, .16, 1.)


def inspecting(scene, st):
    return (scene.gpw_mesh_ui.show_strain and not st.holding and not st.release_pending
            and not cloth_grab_ui.enabled(scene))


def sample_pixel(context, role, hit):
    if hit is None or hit.face_index is None or not workspace.is_visible(context, hit.piece_id, role):
        return None
    doc = api.view(context.scene)
    if hit.piece_id not in doc['pieces']:
        return None
    region = context.region
    if role == '2D':
        from . import canvas
        pixel = internal_ui._paper_pixel(context, doc['pieces'][hit.piece_id], hit.paper)
        if pixel is None or not canvas._mark_gutter(context, region.width, region.height)(pixel):
            return None
    else:
        world = cloth_grab_ui.visible_point(context, doc, hit.piece_id, hit.paper)
        pixel = _world_pixel(context, world)
        if pixel is None or spatial_toolbar.blocks(region, context.area, pixel, margin=3):
            return None
    x, y = pixel
    if 0 <= x < region.width and 0 <= y < region.height:
        return Vector((x, y))
    return None


def draw_sample(context, role, label):
    scene = context.scene
    if not scene.gpw_mesh_ui.show_strain or not cloth_grab_ui.available(context):
        return
    st = cloth_grab_ui.sync_selection(scene)
    if not inspecting(scene, st):
        return
    center = sample_pixel(context, role, st.selected)
    if center is not None:
        x, y = center
        arms = (((x - 11, y), (x - 4, y)), ((x + 4, y), (x + 11, y)),
                ((x, y - 11), (x, y - 4)), ((x, y + 4), (x, y + 11)))
        placement_view._screen_lines(arms, (.015, .018, .028, 1.), 5.)
        placement_view._screen_lines(arms, (1., .91, 1., 1.), 2.)
        placement_view._screen_disk(center, 3.5, (.08, .02, .09, 1.))
        placement_view._screen_disk(center, 1.8, (1., .18, .88, 1.))
    if role == '3D':
        hint = ('取样点在当前视角不可见' if st.selected and center is None else
                '十字为取样点 · 单击取样 · 拖动拉布')
        label(hint, 12, 12, background=True, limit=placement_view.overlay_width(context, context.region, 12))


def _world_pixel(context, world):
    if world is None:
        return None
    return view3d_utils.location_3d_to_region_2d(context.region, context.region_data, Vector(world))


def label_baseline(center_y, target_y, height):
    # The text box extends from baseline -4 to baseline +16 pixels.
    above, below = center_y + 13., center_y - 29.
    positions = [above, below] if target_y is None or target_y < center_y else [below, above]
    if target_y is not None:
        positions.extend((target_y - 28., target_y + 15.))
    for y in positions:
        if 5 <= y <= height - 18 and (target_y is None or not y - 11 <= target_y <= y + 23):
            return y
    return max(5., min(positions[0], height - 18.))


def visible_label_focus(context, doc):
    """Current cloth hits and the row occupied by the visible point's name."""
    if not cloth_grab_ui.available(context):
        return (), ()
    st = cloth_grab_ui.sync_selection(context.scene)
    if inspecting(context.scene, st):
        pixel = sample_pixel(context, '3D', st.selected)
        return ([(st.selected.piece_id, pixel)] if pixel is not None else []), ()
    info = cloth_grab_ui.grab_info(context.scene) if cloth_grab_ui.owns_grab(context.scene) else None
    hits = [st.selected] if st.selected is not None else []
    if st.hover is not None and st.hover != st.selected and info is None:
        hits.append(st.hover)
    focus, reserved = [], []
    for hit in hits:
        world = cloth_grab_ui.visible_point(context, doc, hit.piece_id, hit.paper)
        pixel = _world_pixel(context, world)
        if pixel is None or spatial_toolbar.blocks(context.region, context.area, pixel, margin=2):
            continue
        focus.append((hit.piece_id, pixel))
        if hit is st.selected or st.selected is None:
            target = _world_pixel(context, info['target_world']) if info else None
            y = label_baseline(pixel.y, target.y if target is not None else None, context.region.height)
            reserved.append((0., y - 5., context.region.width, y + 17.))
    return focus, reserved


def _mark(context, role, doc, pid, xy, radius, *, selected, show_name, info, label):
    piece = doc['pieces'].get(pid)
    if piece is None or not workspace.is_visible(context, pid, role):
        return False
    if role == '2D':
        def project(q):
            return internal_ui._paper_pixel(context, piece, q)
    else:
        def project(q):
            # Test both material identity and depth on the currently displayed mesh.
            world = cloth_grab_ui.visible_point(context, doc, pid, q)
            pixel = _world_pixel(context, world)
            if pixel is None or spatial_toolbar.blocks(context.region, context.area, pixel, margin=2):
                return None
            return pixel
    center = project(xy)
    if center is None:
        return False
    color = _POINT if selected else _HOVER
    if role == '3D':
        # Each dot has its own visibility test. A connected screen-space
        # segment could bridge a narrow intervening fold or another piece.
        for i in range(14):
            a = tau*i/14
            sample = project((xy[0]+radius*cos(a), xy[1]+radius*sin(a)))
            if sample is not None:
                placement_view._screen_disk(sample, 1.8 if selected else 1.1, _RANGE if selected else _HOVER)
    else:
        edge = project((xy[0]+radius, xy[1]))
        if edge is not None:
            placement_view._screen_ring(center, dist(center, edge), _RANGE if selected else _HOVER,
                                        width=1.5 if selected else 1.)
    placement_view._screen_ring(center, 7. if selected else 5., color, width=2. if selected else 1.)
    if selected:
        placement_view._screen_disk(center, 3.8, color)
    if not show_name:
        return True
    description = ('已选 ' if selected else '') + f"{piece['name']} · R {radius:g} mm"
    target = None
    if info:
        actual = dist(info['origin_world'], info['actual_world']) * 1000.
        goal = dist(info['origin_world'], info['target_world']) * 1000.
        description += f' · 实际 {actual:.1f} / 目标 {goal:.1f} mm'
        if role == '3D':
            target = _world_pixel(context, info['target_world'])
            if target is not None:
                placement_view._screen_lines([(center, target)], _TARGET, 1.6)
                placement_view._screen_ring(target, 5., _TARGET)
        alignment = cloth_grab_ui.state(context.scene).alignment
        if alignment:
            description += ' · ' + alignment
    y = label_baseline(center[1], target[1] if target is not None else None, context.region.height)
    label(description, center[0]+11, y, color=color, background=True, limit=context.region.width)
    return True


def draw(context, role, label):
    scene = context.scene
    st = cloth_grab_ui.sync_selection(scene)
    if not cloth_grab_ui.available(context):
        if role == '3D' and st.armed and st.notice:
            label(st.notice, 12, 12, background=True, limit=placement_view.overlay_width(context, context.region, 12))
        return
    if inspecting(scene, st):
        return
    info = cloth_grab_ui.grab_info(scene) if cloth_grab_ui.owns_grab(scene) else None
    selected = st.selected
    pid = info['piece_id'] if info else selected.piece_id if selected else None
    xy = info['paper_mm'] if info else selected.paper if selected else None
    doc = api.view(scene)
    hover = st.hover
    if hover and not info and (hover.piece_id != pid or dist(hover.paper, xy) > .25):
        _mark(context, role, doc, hover.piece_id, hover.paper, st.radius,
              selected=False, show_name=pid is None, info=None, label=label)
    shown = False
    if pid is not None:
        radius = info['radius_mm'] if info else st.radius
        shown = _mark(context, role, doc, pid, xy, radius, selected=True, show_name=True, info=info, label=label)
    if role == '3D':
        if st.worn and (not worn_grab.ready(scene) or st.release_pending):
            hint = worn_grab.notice(scene) or '正在准备已穿布面 · Esc 取消'
        elif st.release_pending:
            hint = '正在计算松手后的布形 · Esc 取消'
        elif info:
            hint = 'X/Y/Z 锁轴 · Alt 暂停吸附 · Esc 取消'
        else:
            hint = st.notice or '单击选片 · 拖动拉布 · 空格暂停'
        if pid is not None and not shown and pid in doc['pieces']:
            hint += ' · 已选 ' + doc['pieces'][pid]['name'] + '（当前视角不可见）'
        label(hint, 12, 12, background=True, limit=placement_view.overlay_width(context, context.region, 12))
