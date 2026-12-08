"""Blender 5.3 commercial UI chrome, rounded GPU dock drawing, hover tooltips and layout helpers."""

from __future__ import annotations

from math import cos, pi, sin
import bpy
import blf
import gpu
from gpu_extras.batch import batch_for_shader


_FONT = 0
_SHADER = None

# Blender 5.3 dark studio palette (harmonized with native View3D theme)
DOCK_BG = (0.088, 0.098, 0.114, 0.90)
DOCK_BORDER = (0.27, 0.31, 0.38, 0.72)
DOCK_DIVIDER = (0.24, 0.28, 0.34, 0.58)
DOCK_GROUP_TEXT = (0.58, 0.66, 0.76, 0.92)

BTN_IDLE_BG = (0.132, 0.146, 0.168, 0.92)
BTN_IDLE_BORDER = (0.22, 0.25, 0.30, 0.45)
BTN_HOVER_BG = (0.205, 0.236, 0.282, 0.97)
BTN_HOVER_BORDER = (0.46, 0.58, 0.74, 0.88)

BTN_ACTIVE_BG = (0.195, 0.375, 0.615, 0.98)
BTN_ACTIVE_BORDER = (0.42, 0.68, 0.96, 0.95)
BTN_ACTIVE_ACCENT = (0.48, 0.80, 1.00, 1.00)

BTN_PRIMARY_BG = (0.140, 0.355, 0.435, 0.96)
BTN_PRIMARY_HOVER_BG = (0.175, 0.430, 0.525, 0.98)
BTN_PRIMARY_BORDER = (0.34, 0.76, 0.86, 0.82)
BTN_PRIMARY_ACCENT = (0.35, 0.86, 0.92, 1.00)

BTN_RUNNING_BG = (0.175, 0.420, 0.640, 0.98)
BTN_RUNNING_BORDER = (0.40, 0.86, 0.74, 0.95)
BTN_RUNNING_ACCENT = (0.35, 0.92, 0.68, 1.00)

BTN_WARN_BG = (0.44, 0.22, 0.16, 0.96)
BTN_WARN_BORDER = (0.94, 0.50, 0.35, 0.92)
BTN_WARN_ACCENT = (1.00, 0.62, 0.40, 1.00)

PILL_BG = (0.082, 0.094, 0.112, 0.90)
PILL_BORDER = (0.26, 0.31, 0.38, 0.70)

TOOLTIP_BG = (0.075, 0.086, 0.104, 0.96)
TOOLTIP_BORDER = (0.35, 0.52, 0.74, 0.92)
TOOLTIP_ACCENT = (0.42, 0.74, 1.00, 1.00)
TOOLTIP_TITLE = (0.95, 0.97, 1.00, 1.00)
TOOLTIP_BODY = (0.78, 0.84, 0.91, 0.98)

TEXT_PRIMARY = (0.93, 0.96, 0.99, 1.00)
TEXT_MUTED = (0.68, 0.75, 0.84, 0.96)


# Plain-Chinese functional tooltips for every 2D & 3D floating toolbar button
TOOLBAR_TOOLTIPS: dict[str, tuple[str, str]] = {
    # 2D Pattern Dock
    "SELECT": ("选片／排版", "单击选中裁片，拖动排版自动吸附对齐，双击快速修点，右键打开对称等常用操作。"),
    "DRAW": ("画轮廓", "在二维毫米网格上依次单击落点、拖出曲线手柄，回到起点闭合生成新裁片。"),
    "EDIT": ("修点／边", "拖动顶点、净边或贝塞尔手柄微调版型，选中点或边后可在侧边栏精确输入数值。"),
    "DETAILS": ("裁片与属性", "展开或收起右侧「服装打板工作台」属性面板（快捷键 N）。"),
    "FASTENER_ENTER": ("开合件", "放置或编辑纽扣、扣眼、等分扣列与开合位置，模拟时自动扣合约束。"),
    "DART": ("省道", "在裁片边缘或内部创建、调节和合并收省结构，自动参与三维试衣收合。"),
    "PLEAT": ("折线／褶裥", "绘制压褶、刀褶与内部折线，设定折角与刚度并在三维中自动折起。"),
    "ALLOWANCE": ("缝份", "为净样边缘添加或调整裁剪缝份宽度与转角形式，导出足尺纸样时自动带出。"),
    "MIRROR_CREATE": ("对称复制", "创建一张左右对称且轮廓实时联动的镜像裁片（快捷键 Ctrl+D）。"),
    "MIRROR_CREATE_SEWN": ("对称复制（含配缝）", "创建左右联动对称片，同时自动复制关联配缝关系（快捷键 Ctrl+D）。"),
    "MESH_TOOLS": ("裁片网格", "切换二维／三维网格线、伸长图，或一键保形切换 15 mm 粗网与 10 mm 细网。"),
    "GRAIN": ("布纹", "在二维裁片上拖动设定经纬布纹方向，并指定对应面料的物理弹性与垂坠参数。"),
    "SEAM": ("配缝", "依次点选两张裁片需要缝合的净边，建立三维试衣时的自动拉拢缝线。"),
    "SEAM_LIST": ("缝清单", "查看、启用／停用、反向或删除当前工程中的所有配缝关系。"),
    "NOTCH": ("剪口", "在净边放置对位剪口、配对剪口并做分段吃势控制。"),
    "INTERNAL_LINE": ("片内线", "在裁片内部绘制定位线、明线、省道参考线或分片切线。"),
    "PAPER_DXF": ("导出足尺纸样", "按 1∶1 真实毫米比例导出包含净样、裁线、剪口与 100 mm 校准尺的 DXF 纸样。"),
    "HANDOFF": ("完成当前编辑", "结束当前工具的编辑锁定，返回常规选片状态（快捷键 Esc）。"),
    "REDO": ("重做", "恢复刚刚撤销的草稿落点或纸样修改（快捷键 Ctrl+Y / Ctrl+Shift+Z）。"),
    # 3D Fitting & Spatial Dock
    "SIM_TOGGLE": ("实时 GPU 试衣", "启动、暂停或继续实时布料物理模拟（快捷键 空格），暂停后可直接拉布理顺。"),
    "SIM_RESET": ("还原摆位", "结束当前模拟并立即恢复到确认后的三维初始摆位与预弯状态（快捷键 Shift+空格）。"),
    "SIM_LIFT": ("抬高并模拟", "将整套裁片整体抬高至地面上方后立即开始布料模拟。"),
    "CLOTH_GRAB_ENTER": ("拉布理顺", "在实时模拟或暂停状态下直接用鼠标拖拽布面局部，整理领口、袖窿与衣摆。"),
    "CLOTH_GRAB_EXIT": ("退出拉布", "退出当前拉布交互模式，返回常规三维视角与选片操作。"),
    "CLOTH_GRAB_RELEASE": ("松手", "松开当前抓持的布面点，让布料按物理重力自然回落稳定。"),
    "CLOTH_GRAB_CANCEL": ("取消抓取", "撤销本次拉布位移，恢复到拖拽前的布面位置。"),
    "CLOTH_GRAB_SETTINGS": ("拉布范围与位移", "调整拉布影响半径（mm）或输入精确毫米位移量。"),
    "CLOTH_GRAB_FREEZE": ("冻结／解冻所选片", "暂时固定或恢复选中裁片的当前三维形态。"),
    "STRAIN_VIEW": ("伸长图", "在三维布面上用色阶直观显示各处相对二维纸样的拉伸比例（检查勒紧与余量）。"),
    "SIM_WIRE": ("三维三角线", "开关三维布面的三角网格线框叠加显示，方便检查网格密度。"),
    "UNIVERSAL_ARRANGE": ("一键智能摆位", "自动识别人台部位与缝合关系，把平片或未包裹袖管智能环抱贴合到人台曲面。"),
    "AUTO_FIT_STATIC": ("一键静立试穿", "使用当前人台与高精度 GPU 求解器计算成衣静态合体垂坠效果。"),
    "AUTO_FIT_ARRANGE": ("自动摆位并试穿", "先自动将裁片智能包裹到人台周围，再运行高精度静立试穿计算。"),
    "AUTO_FIT_CANCEL": ("取消试穿", "立即中止当前正在运行的后台试穿任务，保留已有摆位。"),
    "AUTO_FIT_INFO": ("查看试穿状态", "打开人台与试穿设置面板，查看上次试穿停止原因与详细参数。"),
    "CLEAR_STALE_PLACEMENT": ("清除失效摆位", "清除因改版已失效的旧联合摆位缓存，随后可重新智能摆位。"),
    "PRECISE_RETURN": ("返回制版场景", "离开当前只读审看场景，回到源制版场景继续改版、调缝或实时试衣。"),
    "PRECISE_STATIC": ("回看静立结果", "切换到已算好的高精度静态试穿结果场景检视成衣细节。"),
    "PRECISE_REVIEW": ("回看动作精算", "切换到已算好的动态动作试穿结果场景播放成衣动画。"),
    "PRECISE_FULL": ("查看完整动作", "切换到已完成的完整动作试穿动画场景进行回放。"),
    "SELECT_MOVE": ("三维摆片", "在三维视口直接移动（G）、旋转（R）和预弯（B）单张或多张裁片。"),
    "SELECT_ROTATE": ("旋转裁片", "绕轴旋转当前选中的三维裁片（快捷键 R）。"),
    "SELECT_BEND": ("预弯半径", "调节当前裁片的圆柱预弯弧度，使其更贴合胸腰或四肢曲率（快捷键 B）。"),
    "FLAT": ("暂看平片", "临时展开当前裁片的预弯状态便于核对尺寸（快捷键 F）。"),
    "SELECT_PICK": ("选择裁片", "在三维视口单击或 Shift+拖框选择单张或多张裁片（快捷键 Q）。"),
    "PIN": ("固定点", "在三维布面上扎针固定关键点，防止模拟时滑落或用于局部悬垂定型。"),
    "PIN_LIST": ("固定点清单", "查看、定位或逐个释放当前布面上的全部固定针。"),
    "PIN_RELEASE_ALL": ("释放全部固定点", "一次性移除布面上所有固定针，让服装完全自由垂坠。"),
    "SURFACE_PEN": ("三维画款式线", "直接在三维布面上绘制款式分割线，并实时同步映射回二维纸样。"),
    "AVATAR_SETTINGS": ("人台与精算", "设置碰撞人台、表面留距，并提交静立试穿或动态动作高精度 GPU 计算。"),
    "LAYER_TOGGLE": ("叠穿层次", "调节内外层服装（如衬衫与外套、领座与衣身）的叠穿层级顺序。"),
    "TRYON_SAVE": ("保存试衣状态", "把当前稳定后的三维布面与固定针保存进工程文件，下次打开可直接续接。"),
    "TRYON_RESTORE": ("恢复试衣状态", "恢复上次保存的穿着布面形态，无需从初始摆位重新落布。"),
    "SPATIAL_MENU": ("更多三维工具", "展开完整三维工具菜单：开合件、量人台围度、设计图对照、沿手臂摆袖、剪口、经纬标记与视图控制。"),
    "BODY_SECTION": ("围度／包覆", "在人台表面截取水平截面测量胸腰臀围，或检查成衣相对人台的松量包覆。"),
    "DESIGN_REF": ("设计图对照", "在三维视口叠加参考设计图，对齐机位核对廓形比例与结构线位置。"),
    "LIMB_START": ("沿手臂摆袖", "依次在人台腕、肘、上臂取三点，将袖片精准弯曲环抱到手腕与手臂周围。"),
    "NOTCH_DETAILS": ("剪口与分段", "打开剪口管理与分段吃势明细面板。"),
    "GRAIN_SHOW": ("经纬标记", "切换三维布面上的经纬纱向箭头叠加显示。"),
    "AVATAR_RESTART": ("从原摆位重算", "应用最新人台姿势或留距设置，从初始摆位重新开始模拟。"),
    "AVATAR_FOCUS": ("查看问题点", "将三维视口镜头立即对焦到布料与人台碰撞告警的具体位置。"),
    "GRAIN_RESTART": ("按面料重算", "应用刚刚修改的布纹方向或面料参数，从初始摆位重新模拟。"),
}


def tooltip_for(mode: str, fallback_title: str = "") -> tuple[str, str]:
    if mode in TOOLBAR_TOOLTIPS:
        return TOOLBAR_TOOLTIPS[mode]
    if mode.startswith("SEAM_"):
        return (fallback_title or "配缝辅助", "调整当前配缝工具的对齐方向、起止毫米范围或检查缝合状态。")
    if mode.startswith("DART_"):
        return (fallback_title or "省道操作", "在当前裁片上放置、编辑或确认省道参数。")
    if mode.startswith("PLEAT_"):
        return (fallback_title or "褶裥操作", "在当前裁片上绘制、调整折向或确认折线与褶裥。")
    if mode.startswith("SA_"):
        return (fallback_title or "缝份操作", "设置或确认当前裁片及所选净边的缝份宽度。")
    if mode.startswith("FASTENER_"):
        return (fallback_title or "开合件操作", "在裁片上放置、等分排布或精调纽扣与扣眼位置。")
    if mode.startswith("CUT_"):
        return (fallback_title or "分片切片", "沿片内线或款式线把当前裁片切分为多张独立裁片并自动续缝。")
    if mode.startswith("MIRROR_"):
        return (fallback_title or "镜像联动", "管理左右对称联动裁片的创建、切换或解除联动。")
    if mode.startswith("INTERNAL_LINE_"):
        return (fallback_title or "片内线操作", "在裁片内部绘制、定位或管理结构参考线与切线。")
    if mode.startswith("NOTCH_"):
        return (fallback_title or "剪口操作", "在净边放置、配对或查看对位剪口与吃势分段。")
    if mode.startswith("LAYER_"):
        return (fallback_title or "叠穿层次", "调整当前选中裁片相对其他裁片的内外叠穿层级。")
    if mode.startswith("ROUTE_"):
        return (fallback_title or "检查缝路", "高亮查看当前选片在三维空间中的缝合连接路径，排查扭曲或错缝。")
    if mode.startswith("SURFACE_PEN_"):
        return (fallback_title or "三维画款式线", "控制三维布面款式线的绘制、撤销、闭合或确认投影。")
    if mode.startswith("LIMB_"):
        return (fallback_title or "沿手臂摆袖", "拾取腕、肘、上臂参考点并实时更新袖片环抱预览。")
    if mode.startswith("BODY_SECTION"):
        return (fallback_title or "围度／包覆", "测量人台水平围度或当前成衣在指定高度的松量包覆。")
    if mode.startswith("DESIGN_REF"):
        return (fallback_title or "设计图对照", "导入、对齐并调节参考设计图的透明度与标注点。")
    return (fallback_title or mode, "点击切换或执行当前工具操作。")


def _shader():
    global _SHADER
    if _SHADER is None:
        _SHADER = gpu.shader.from_builtin("UNIFORM_COLOR")
    return _SHADER


def _rounded_outline(left: float, bottom: float, width: float, height: float, radius: float, segs: int = 5):
    r = max(0.0, min(radius, width * 0.5, height * 0.5))
    if r <= 0.5:
        return [
            (left, bottom),
            (left + width, bottom),
            (left + width, bottom + height),
            (left, bottom + height),
        ]
    pts = []
    corners = (
        (left + width - r, bottom + r, -0.5 * pi, 0.0),
        (left + width - r, bottom + height - r, 0.0, 0.5 * pi),
        (left + r, bottom + height - r, 0.5 * pi, pi),
        (left + r, bottom + r, pi, 1.5 * pi),
    )
    for cx, cy, a0, a1 in corners:
        for i in range(segs + 1):
            a = a0 + (a1 - a0) * (i / segs)
            pts.append((cx + r * cos(a), cy + r * sin(a)))
    return pts


def draw_rounded_rect(left: float, bottom: float, width: float, height: float, color, radius: float = 5.0):
    pts = _rounded_outline(left, bottom, width, height, radius)
    cx = left + width * 0.5
    cy = bottom + height * 0.5
    verts = [(cx, cy)] + pts
    n = len(pts)
    indices = [(0, i + 1, (i + 1) % n + 1) for i in range(n)]
    shader = _shader()
    batch = batch_for_shader(shader, "TRIS", {"pos": verts}, indices=indices)
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def draw_rounded_border(left: float, bottom: float, width: float, height: float, color,
                        radius: float = 5.0, line_width: float = 1.0):
    pts = _rounded_outline(left, bottom, width, height, radius)
    pts.append(pts[0])
    shader = _shader()
    batch = batch_for_shader(shader, "LINE_STRIP", {"pos": pts})
    prev_width = gpu.state.line_width_get()
    gpu.state.line_width_set(line_width)
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)
    gpu.state.line_width_set(prev_width)


def draw_line(x0: float, y0: float, x1: float, y1: float, color, line_width: float = 1.0):
    shader = _shader()
    batch = batch_for_shader(shader, "LINES", {"pos": ((x0, y0), (x1, y1))})
    prev_width = gpu.state.line_width_get()
    gpu.state.line_width_set(line_width)
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)
    gpu.state.line_width_set(prev_width)


def draw_disk(cx: float, cy: float, radius: float, color, segs: int = 16):
    verts = [(cx, cy)] + [(cx + radius * cos(2 * pi * i / segs), cy + radius * sin(2 * pi * i / segs)) for i in range(segs)]
    indices = [(0, i + 1, (i + 1) % segs + 1) for i in range(segs)]
    shader = _shader()
    batch = batch_for_shader(shader, "TRIS", {"pos": verts}, indices=indices)
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def draw_text(text: str, x: float, y: float, *, size: int = 13, color=TEXT_PRIMARY, max_width: float | None = None):
    if not text:
        return 0.0
    blf.size(_FONT, size)
    shown = text
    w = blf.dimensions(_FONT, shown)[0]
    if max_width is not None and w > max_width:
        while len(shown) > 1 and blf.dimensions(_FONT, shown + "…")[0] > max_width:
            shown = shown[:-1]
        shown += "…"
        w = blf.dimensions(_FONT, shown)[0]
    blf.position(_FONT, x, y, 0.0)
    blf.color(_FONT, *color)
    blf.draw(_FONT, shown)
    return w


def draw_pill_label(text: str, x: float, y: float, *, size: int = 12, color=TEXT_PRIMARY,
                    bg=PILL_BG, border=PILL_BORDER, limit: float | None = None, min_x: float = 8.0,
                    pad_x: float = 8.0, pad_y: float = 4.0, radius: float = 5.0):
    if not text:
        return
    blf.size(_FONT, size)
    shown = text
    width = blf.dimensions(_FONT, shown)[0]
    if limit is not None:
        avail = max(16.0, limit - min_x - 2.0 * pad_x - 4.0)
        if width > avail:
            while len(shown) > 1 and blf.dimensions(_FONT, shown + "…")[0] > avail:
                shown = shown[:-1]
            shown += "…"
            width = blf.dimensions(_FONT, shown)[0]
        x = max(min_x, min(x, limit - width - pad_x - 4.0))
    left = x - pad_x
    bottom = y - pad_y
    box_w = width + 2.0 * pad_x
    box_h = size + 2.0 * pad_y + 1.0
    draw_rounded_rect(left, bottom, box_w, box_h, bg, radius=radius)
    draw_rounded_border(left, bottom, box_w, box_h, border, radius=radius, line_width=1.0)
    blf.position(_FONT, x, y, 0.0)
    blf.color(_FONT, *color)
    blf.draw(_FONT, shown)


_NO_LINE_START = frozenset("。，、；：！？）》】」』”’.,;:!?)]}·")


def _tokenize_for_wrap(para: str) -> list[str]:
    """Keep short ASCII tokens (like '15', 'mm', 'DXF', 'GPU') intact while breaking CJK per char."""
    tokens: list[str] = []
    buf = ""
    for ch in para:
        if ch.isascii() and (ch.isalnum() or ch in "._-+/"):
            buf += ch
        else:
            if buf:
                tokens.append(buf)
                buf = ""
            tokens.append(ch)
    if buf:
        tokens.append(buf)
    return tokens


def _wrap_pixel_lines(text: str, max_px: float, size: int) -> list[str]:
    blf.size(_FONT, size)
    lines: list[str] = []
    for para in str(text).splitlines() or [""]:
        cur = ""
        for tok in _tokenize_for_wrap(para):
            if cur and tok not in _NO_LINE_START and blf.dimensions(_FONT, cur + tok)[0] > max_px:
                lines.append(cur.rstrip())
                cur = tok.lstrip()
            else:
                cur += tok
        if cur:
            lines.append(cur.rstrip())
    return lines


def draw_tooltip(anchor_x: float, anchor_y: float, title: str, body: str, region_w: float, region_h: float):
    """Draw a sleek floating tooltip card beside a hovered dock button."""
    title_size = 13
    body_size = 12
    pad_x = 12.0
    pad_y = 9.0
    max_text_w = min(280.0, max(160.0, region_w - anchor_x - 36.0))
    body_lines = _wrap_pixel_lines(body, max_text_w, body_size)
    blf.size(_FONT, title_size)
    title_w = blf.dimensions(_FONT, title)[0]
    blf.size(_FONT, body_size)
    body_w = max((blf.dimensions(_FONT, ln)[0] for ln in body_lines), default=0.0)
    card_w = max(title_w, body_w) + pad_x * 2.0 + 6.0
    line_step = 18.0
    card_h = pad_y * 2.0 + title_size + 7.0 + len(body_lines) * line_step
    left = min(max(12.0, anchor_x), max(12.0, region_w - card_w - 12.0))
    bottom = max(46.0, min(anchor_y - card_h * 0.5, region_h - card_h - 14.0))

    draw_rounded_rect(left, bottom, card_w, card_h, TOOLTIP_BG, radius=6.0)
    draw_rounded_border(left, bottom, card_w, card_h, TOOLTIP_BORDER, radius=6.0, line_width=1.0)
    # Left accent bar
    draw_rounded_rect(left + 2.0, bottom + 6.0, 3.0, card_h - 12.0, TOOLTIP_ACCENT, radius=1.5)

    tx = left + pad_x + 4.0
    ty = bottom + card_h - pad_y - title_size
    draw_text(title, tx, ty, size=title_size, color=TOOLTIP_TITLE)
    ty -= 8.0
    for ln in body_lines:
        ty -= line_step
        draw_text(ln, tx, ty + 4.0, size=body_size, color=TOOLTIP_BODY)


def draw_center_guide_card(region, title: str, subtitle: str, steps: tuple[str, ...],
                           *, dock_right: float = 136.0, right_limit: float | None = None,
                           accent=BTN_ACTIVE_ACCENT):
    """Render an unobtrusive, commercial-grade onboarding or review-mode card centered in an empty canvas."""
    usable_left = dock_right + 20.0
    usable_right = (right_limit if right_limit is not None else region.width) - 20.0
    usable_w = usable_right - usable_left
    if usable_w < 260.0 or region.height < 220.0:
        return
    card_w = min(460.0, usable_w - 24.0)
    pad_x = 20.0
    pad_y = 16.0
    inner_w = card_w - pad_x * 2.0

    title_size = 15
    sub_size = 12
    step_size = 12
    sub_lines = _wrap_pixel_lines(subtitle, inner_w, sub_size) if subtitle else []
    wrapped_steps: list[list[str]] = [_wrap_pixel_lines(s, inner_w - 14.0, step_size) for s in steps]
    step_line_count = sum(len(blk) for blk in wrapped_steps)

    card_h = (
        pad_y * 2.0
        + title_size + 10.0
        + len(sub_lines) * 18.0
        + (12.0 if steps else 0.0)
        + step_line_count * 20.0
        + max(0, len(steps) - 1) * 5.0
    )
    left = usable_left + (usable_w - card_w) * 0.5
    bottom = max(60.0, (region.height - card_h) * 0.52)

    draw_rounded_rect(left, bottom, card_w, card_h, (0.072, 0.084, 0.102, 0.86), radius=8.0)
    draw_rounded_border(left, bottom, card_w, card_h, (0.28, 0.35, 0.44, 0.78), radius=8.0, line_width=1.0)
    draw_rounded_rect(left + 14.0, bottom + card_h - 4.0, card_w - 28.0, 2.5, accent, radius=1.25)

    x = left + pad_x
    y = bottom + card_h - pad_y - title_size
    draw_text(title, x, y, size=title_size, color=TEXT_PRIMARY)
    y -= 8.0
    for ln in sub_lines:
        y -= 18.0
        draw_text(ln, x, y + 3.0, size=sub_size, color=TEXT_MUTED)
    if wrapped_steps:
        y -= 6.0
        draw_line(x, y, left + card_w - pad_x, y, DOCK_DIVIDER, line_width=1.0)
        y -= 6.0
        for idx, blk in enumerate(wrapped_steps):
            for li, ln in enumerate(blk):
                y -= 20.0
                if li == 0:
                    draw_disk(x + 4.0, y + 8.5, 3.0, accent)
                draw_text(ln, x + 14.0, y + 4.0, size=step_size, color=TEXT_PRIMARY if li == 0 else TEXT_MUTED)
            if idx < len(wrapped_steps) - 1:
                y -= 5.0


# ---- Native Blender UILayout helpers ----

def _visual_len(text: str) -> float:
    total = 0.0
    for ch in text:
        total += 1.85 if ord(ch) > 127 else 1.0
    return total


def wrap_cjk(text: str, max_units: float = 34.0) -> list[str]:
    """Wrap mixed Chinese/ASCII text with CJK punctuation禁则 and intact ASCII words."""
    lines: list[str] = []
    for para in str(text).splitlines() or [""]:
        cur = ""
        acc = 0.0
        for tok in _tokenize_for_wrap(para):
            w = _visual_len(tok)
            if cur and tok not in _NO_LINE_START and acc + w > max_units:
                lines.append(cur.rstrip())
                cur = tok.lstrip()
                acc = _visual_len(cur)
            else:
                cur += tok
                acc += w
        if cur:
            lines.append(cur.rstrip())
    return lines


def draw_wrapped_labels(layout, text: str, *, max_units: float = 32.0, icon: str = "NONE", alert: bool = False):
    col = layout.column(align=True)
    col.scale_y = 0.88
    if alert:
        col.alert = True
    eff_units = max(16.0, max_units - (3.5 if icon != "NONE" else 0.0))
    for i, line in enumerate(wrap_cjk(text, max_units=eff_units)):
        col.label(text=line, icon=icon if i == 0 else "NONE")


def draw_guide_box(layout, scene, text: str, *, title: str = "", icon: str = "INFO"):
    """Compact contextual hint box controlled by the sidebar's '引导' toggle."""
    ui = getattr(scene, "gpw_ui", None)
    if ui is not None and not getattr(ui, "show_guide", True):
        return
    box = layout.box()
    if title:
        row = box.row(align=True)
        row.label(text=title, icon=icon)
        draw_wrapped_labels(box, text, max_units=31.0)
    else:
        draw_wrapped_labels(box, text, max_units=31.0, icon=icon)


def draw_card_header(layout, title: str, icon: str = "NONE", badge: str = ""):
    row = layout.row(align=True)
    row.label(text=title, icon=icon)
    if badge:
        sub = row.row(align=True)
        sub.alignment = "RIGHT"
        sub.enabled = False
        sub.label(text=badge)


def reset_gpu():
    global _SHADER
    _SHADER = None
