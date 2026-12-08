"""Full-scale millimetre pattern exchange. No filesystem or Blender state access."""

import hashlib
import math
import re


# Numeric apparel layers follow the G02 exchange sample except for layer 1's
# explicit cut outline. Peripheral annotations are never pattern blocks.
LAYERS = {
    "0": 7, "1": 7, "4": 1, "7": 3, "8": 6, "13": 1, "14": 5,
    "GP_NOTCH_MARK": 1, "GP_GRAIN_HEAD": 3, "GP_LABEL": 7, "GP_CHECK": 2,
}
PATH_LAYERS = {
    "CUT": "1", "NET": "14", "NOTCH": "GP_NOTCH_MARK", "GRAIN": "7",
    "GRAIN_HEAD": "GP_GRAIN_HEAD", "INTERNAL": "8", "DART": "8",
    "PLEAT": "8", "OPENING": "8", "BUTTONHOLE": "8",
}
POINT_LAYERS = {"NOTCH": "4", "DRILL": "13", "BUTTONHOLE": "13"}
APPID = "GP_PATTERN"
MODEL, PAPER = "*Model_Space", "*Paper_Space"


def _xy(value):
    x, y = map(float, value)
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("纸样坐标必须是有限的毫米数值")
    return x, y


def _plain(value):
    return " ".join("".join(" " if ord(c) < 32 or ord(c) == 127 else c
                            for c in str(value)).split())


def _dxf_text(value):
    # DXF R2000 is a code-page format. Escapes preserve CJK and literal
    # backslashes/percent signs irrespective of the machine's ANSI locale.
    out = []
    for c in _plain(value):
        if 32 <= ord(c) < 127 and c not in "\\%":
            out.append(c)
        else:
            units = c.encode("utf-16-le")
            out.extend("\\U+%04X" % int.from_bytes(units[i:i + 2], "little")
                       for i in range(0, len(units), 2))
    return "".join(out)


def _block_name(identity, name):
    prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_")[:32] or "PIECE"
    suffix = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return "GP_" + prefix + "_" + suffix


class _Drawing:
    def __init__(self):
        self.lines = []
        self.next_handle = 0x20
        self.dictionary = self.handle()
        self.plot_styles = self.handle()
        self.normal_plot_style = self.handle()
        self.layouts_dictionary = self.handle()
        self.layout_ids = {name: self.handle() for name in (MODEL, PAPER)}
        self.viewport = self.handle()

    def handle(self):
        value = format(self.next_handle, "X")
        self.next_handle += 1
        return value

    def tags(self, *items):
        for value in items:
            if isinstance(value, float):
                value = format(value, ".15g")
            self.lines.append(str(value))

    def section(self, name):
        self.tags(0, "SECTION", 2, name)

    def record(self, kind, owner, subclass, *items, handle=None):
        self.tags(0, kind, 5, handle or self.handle(), 330, owner, 100, subclass, *items)

    def entity(self, kind, owner, layer, subclass, *items, role=None):
        handle = self.handle()
        self.record(kind, owner, "AcDbEntity", 8, layer, 100, subclass, *items, handle=handle)
        if role:
            self.tags(1001, APPID, 1000, role)
        return handle

    def line(self, owner, layer, start, end, role=None):
        self.entity("LINE", owner, layer, "AcDbLine",
                    10, start[0], 20, start[1], 30, 0,
                    11, end[0], 21, end[1], 31, 0, role=role)

    def point(self, owner, layer, xy, role):
        self.entity("POINT", owner, layer, "AcDbPoint",
                    10, xy[0], 20, xy[1], 30, 0, role=role)

    def text(self, owner, layer, xy, value, height=3.0):
        self.entity("TEXT", owner, layer, "AcDbText", 10, xy[0], 20, xy[1], 30, 0,
                    40, height, 1, _dxf_text(value), 7, "Standard", 100, "AcDbText")

    def polyline(self, owner, layer, coords, closed, role):
        handle = self.entity("POLYLINE", owner, layer, "AcDb2dPolyline",
                             66, 1, 10, 0, 20, 0, 30, 0, 70, int(closed), role=role)
        for x, y in coords:
            self.entity("VERTEX", handle, layer, "AcDbVertex", 100, "AcDb2dVertex",
                        10, x, 20, y, 30, 0, 70, 0)
        self.record("SEQEND", handle, "AcDbEntity", 8, layer)

    def table(self, name, entries):
        owner = self.handle()
        self.tags(0, "TABLE", 2, name, 5, owner, 330, "0", 100, "AcDbSymbolTable", 70, len(entries))
        for handle, subclass, data in entries:
            self.record(name, owner, "AcDbSymbolTableRecord", 100, subclass, *data, handle=handle)
        self.tags(0, "ENDTAB")

    def tables(self, blocks, width, height):
        self.section("TABLES")
        self.table("VPORT", [(self.viewport, "AcDbViewportTableRecord", (
            2, "*Active", 70, 0, 10, 0, 20, 0, 11, 1, 21, 1,
            12, width / 2, 22, height / 2 - 50, 13, 0, 23, 0, 14, 10, 24, 10,
            15, 10, 25, 10, 16, 0, 26, 0, 36, 1, 17, 0, 27, 0, 37, 0,
            40, max(height, width / 1.5) * 1.1, 41, 1.5, 42, 50, 43, 0, 44, 0,
            50, 0, 51, 0, 71, 0, 72, 1000, 73, 1, 74, 3, 75, 0, 76, 1, 77, 0, 78, 0))])
        self.table("LTYPE", [(None, "AcDbLinetypeTableRecord",
                    (2, name, 70, 0, 3, "", 72, 65, 73, 0, 40, 0))
                    for name in ("ByBlock", "ByLayer", "Continuous")])
        self.table("LAYER", [(None, "AcDbLayerTableRecord",
                    (2, name, 70, 0, 62, color, 6, "Continuous", 390, self.normal_plot_style))
                    for name, color in LAYERS.items()])
        standard_style = self.handle()
        self.table("STYLE", [(standard_style, "AcDbTextStyleTableRecord",
                   (2, "Standard", 70, 0, 40, 0, 41, 1, 50, 0, 71, 0, 42, 3, 3, "arial.ttf", 4, ""))])
        self.table("VIEW", [])
        self.table("UCS", [])
        self.table("APPID", [(None, "AcDbRegAppTableRecord", (2, name, 70, 0))
                             for name in ("ACAD", APPID)])
        owner = self.handle()
        standard_dim = self.handle()
        self.tags(0, "TABLE", 2, "DIMSTYLE", 5, owner, 330, "0", 100, "AcDbSymbolTable",
                  70, 1, 100, "AcDbDimStyleTable", 71, 1, 340, standard_dim,
                  0, "DIMSTYLE", 105, standard_dim, 330, owner, 100, "AcDbSymbolTableRecord",
                  100, "AcDbDimStyleTableRecord", 2, "Standard", 70, 0, 340, standard_style, 0, "ENDTAB")
        self.table("BLOCK_RECORD", [(handle, "AcDbBlockTableRecord", (2, name, 340, self.layout_ids.get(name, "0")))
                                    for name, handle in blocks.items()])
        self.tags(0, "ENDSEC")

    def objects(self, blocks):
        self.section("OBJECTS")
        self.record("DICTIONARY", "0", "AcDbDictionary", 281, 1,
                    3, "ACAD_PLOTSTYLENAME", 350, self.plot_styles,
                    3, "ACAD_LAYOUT", 350, self.layouts_dictionary, handle=self.dictionary)
        self.record("ACDBDICTIONARYWDFLT", self.dictionary, "AcDbDictionary", 281, 1,
                    3, "Normal", 350, self.normal_plot_style, 100, "AcDbDictionaryWithDefault",
                    340, self.normal_plot_style, handle=self.plot_styles)
        self.tags(0, "ACDBPLACEHOLDER", 5, self.normal_plot_style, 330, self.plot_styles)
        self.record("DICTIONARY", self.dictionary, "AcDbDictionary", 281, 1,
                    3, "Model", 350, self.layout_ids[MODEL],
                    3, "Layout1", 350, self.layout_ids[PAPER], handle=self.layouts_dictionary)
        for index, space in enumerate((MODEL, PAPER)):
            self.record("LAYOUT", self.layouts_dictionary, "AcDbPlotSettings",
                        1, "", 2, "none_device", 4, "", 6, "", 40, 0, 41, 0, 42, 0, 43, 0,
                        44, 210, 45, 297, 46, 0, 47, 0, 48, 0, 49, 0, 140, 0, 141, 0,
                        142, 1, 143, 1, 70, 0, 72, 1, 73, 0, 74, 0, 7, "", 75, 0, 147, 1,
                        148, 0, 149, 0, 100, "AcDbLayout", 1, "Layout1" if index else "Model",
                        70, 1, 71, index, 10, 0, 20, 0, 11, 210, 21, 297, 12, 0, 22, 0, 32, 0,
                        14, 0, 24, 0, 34, 0, 15, 0, 25, 0, 35, 0, 146, 0,
                        13, 0, 23, 0, 33, 0, 16, 1, 26, 0, 36, 0, 17, 0, 27, 1, 37, 0,
                        76, 0, 330, blocks[space], handle=self.layout_ids[space])
        self.tags(0, "ENDSEC")

    def block(self, name, owner):
        self.entity("BLOCK", owner, "0", "AcDbBlockBegin",
                    2, name, 70, 0, 10, 0, 20, 0, 30, 0, 3, name, 1, "")


def _point_seg_dist(pt, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    d2 = dx * dx + dy * dy
    if d2 <= 1e-12:
        return math.hypot(pt[0] - a[0], pt[1] - a[1])
    t = max(0.0, min(1.0, ((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dy) / d2))
    return math.hypot(pt[0] - (a[0] + t * dx), pt[1] - (a[1] + t * dy))


def _rdp_simplify(coords, tol_mm):
    if tol_mm <= 0.0 or len(coords) <= 3:
        return coords
    a, b = coords[0], coords[-1]
    best_i = -1
    best_d = -1.0
    for i in range(1, len(coords) - 1):
        d = _point_seg_dist(coords[i], a, b)
        if d > best_d:
            best_d = d
            best_i = i
    if best_d > tol_mm and best_i > 0:
        left = _rdp_simplify(coords[:best_i + 1], tol_mm)
        right = _rdp_simplify(coords[best_i:], tol_mm)
        return left[:-1] + right
    return [a, b]


def _simplify_path(coords, closed, tol_mm):
    if tol_mm <= 0.0 or len(coords) <= (4 if closed else 2):
        return coords
    if not closed:
        return _rdp_simplify(coords, tol_mm)
    # Preserve sharp corners (> 15 deg) so corners stay exact while straight/gentle spans decimate cleanly
    n = len(coords)
    anchors = []
    for i in range(n):
        p0, p1, p2 = coords[(i - 1) % n], coords[i], coords[(i + 1) % n]
        v1 = (p1[0] - p0[0], p1[1] - p0[1])
        v2 = (p2[0] - p1[0], p2[1] - p1[1])
        l1, l2 = math.hypot(*v1), math.hypot(*v2)
        if l1 > 1e-6 and l2 > 1e-6:
            c = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
            if math.degrees(math.acos(c)) > 15.0:
                anchors.append(i)
    if len(anchors) < 3:
        anchors = [0, n // 3, (2 * n) // 3]
    out = []
    for k in range(len(anchors)):
        i0, i1 = anchors[k], anchors[(k + 1) % len(anchors)]
        span = coords[i0:i1 + 1] if i1 > i0 else (coords[i0:] + coords[:i1 + 1])
        simp = _rdp_simplify(span, tol_mm)
        out.extend(simp[:-1])
    return out if len(out) >= 3 else coords


def _prepare(piece, *, simplify_tol_mm=0.08):
    identity = _plain(piece["id"])
    name = _plain(piece["name"])
    if not identity or not name:
        raise ValueError("每片纸样需要片名和 ID")
    paths = []
    marks = []
    labels = []
    extent = []
    loops = []
    for path in piece["paths"]:
        role = path["role"]
        if role not in PATH_LAYERS:
            raise ValueError(f"{name} 含未知 DXF 线型 {role}")
        coords = [_xy(pair) for pair in path["xy"]]
        closed = bool(path["closed"])
        if closed and len(coords) >= 2 and coords[-1] == coords[0]:
            coords.pop()
        if role not in ("GRAIN", "GRAIN_HEAD", "NOTCH") and simplify_tol_mm > 0.0:
            coords = _simplify_path(coords, closed, float(simplify_tol_mm))
        if len(set(coords)) < (3 if closed else 2):
            raise ValueError(f"{name} 的 {role} 缺少独立点")
        if role in ("NET", "CUT"):
            if not closed:
                raise ValueError(f"{name} 的 {role} 未闭合")
            loops.append(role)
        paths.append((role, coords, closed))
        extent.extend(coords)
    if sorted(loops) != ["CUT", "NET"]:
        raise ValueError(f"{name} 需要各一圈净边与裁边")
    for point in piece.get("points", ()):
        role = point["role"]
        if role not in POINT_LAYERS:
            raise ValueError(f"{name} 含未知 DXF 点型 {role}")
        xy = _xy(point["xy"])
        marks.append((role, xy))
        extent.append(xy)
    for label in piece.get("labels", ()):
        xy = _xy(label["xy"])
        labels.append((xy, _plain(label["text"])))
        extent.append(xy)
    xs, ys = zip(*extent)
    bounds = (min(xs), min(ys), max(xs), max(ys))
    layout_xy = tuple(piece.get("layout", (0.0, 0.0))[:2]) if piece.get("layout") else None
    return _block_name(identity, name), name, paths, marks, labels, bounds, layout_xy


def encode(pieces, *, simplify_tol_mm=0.08, size_label="M", world_2d_layout=False):
    """Encode one block per piece. Coordinates already include any mirroring."""
    rows = [_prepare(piece, simplify_tol_mm=simplify_tol_mm) for piece in pieces]
    if not rows:
        raise ValueError("请选择要导出的纸样")
    drawing = _Drawing()
    names = [row[0] for row in rows]
    if len({name.rsplit("_", 1)[1] for name in names}) != len(names):
        raise ValueError("纸样 ID 重复")
    blocks = {name: drawing.handle() for name in [MODEL, PAPER, *names]}
    drawing.section("HEADER")
    drawing.tags(9, "$ACADVER", 1, "AC1015", 9, "$DWGCODEPAGE", 3, "ANSI_1252",
                 9, "$INSUNITS", 70, 4, 9, "$MEASUREMENT", 70, 1,
                 9, "$LUNITS", 70, 2, 9, "$LUPREC", 70, 4,
                 9, "$HANDSEED", 5, "HANDLE_PLACEHOLDER", 0, "ENDSEC")
    drawing.section("CLASSES")
    for cls, typ in (("ACDBDICTIONARYWDFLT", "AcDbDictionaryWithDefault"), ("ACDBPLACEHOLDER", "AcDbPlaceHolder")):
        drawing.tags(0, "CLASS", 1, cls, 2, typ, 3, "ObjectDBX Classes", 90, 0, 280, 0, 281, 0)
    drawing.tags(0, "ENDSEC")
    width = sum(row[5][2] - row[5][0] + 30 for row in rows)
    height = max(row[5][3] - row[5][1] for row in rows) + 50
    drawing.tables(blocks, max(140, width), height)
    drawing.section("BLOCKS")
    for name in (MODEL, PAPER):
        drawing.block(name, blocks[name])
        drawing.entity("ENDBLK", blocks[name], "0", "AcDbBlockEnd")
    size_clean = _plain(size_label) or "M"
    for block, name, paths, marks, labels, bounds, _layout_xy in rows:
        owner = blocks[block]
        drawing.block(block, owner)
        for role, coords, closed in paths:
            layer = PATH_LAYERS[role]
            if role == "NOTCH":
                drawing.point(owner, "4", coords[0], "NOTCH")
            if role == "GRAIN":
                if len(coords) != 2 or closed:
                    raise ValueError(f"{name} 布纹轴需要两个端点")
                drawing.line(owner, layer, *coords, role=role)
            else:
                drawing.polyline(owner, layer, coords, closed, role)
        for role, xy in marks:
            drawing.point(owner, POINT_LAYERS[role], xy, role)
        for xy, label in labels:
            drawing.text(owner, "GP_LABEL", xy, label)
        x0, y0, x1, y1 = bounds
        drawing.text(owner, "1", (x0, y0 - 6), "PIECE NAME: " + name)
        drawing.text(owner, "1", (x0, y0 - 12), "SIZE: " + size_clean)
        drawing.text(owner, "1", (x0, y0 - 18), "QUANTITY: 1")
        drawing.entity("ENDBLK", owner, "0", "AcDbBlockEnd")
    drawing.tags(0, "ENDSEC")
    drawing.section("ENTITIES")
    model = blocks[MODEL]
    x = 0.0
    for block, name, _, _, labels, bounds, layout_xy in rows:
        x0, y0, x1, _ = bounds
        if world_2d_layout and layout_xy is not None:
            ix, iy = float(layout_xy[0]), float(layout_xy[1])
        else:
            ix, iy = x - x0, -y0
            right = max(x1, x0 + 3 * (12 + len(name)),
                        *(xy[0] + 3 * len(label) for xy, label in labels))
            x += right - x0 + 30
        drawing.entity("INSERT", model, "1", "AcDbBlockReference",
                       2, block, 10, ix, 20, iy, 30, 0)
    drawing.line(model, "GP_CHECK", (0, -30), (100, -30))
    for tick in (0, 100):
        drawing.line(model, "GP_CHECK", (tick, -33), (tick, -27))
    drawing.text(model, "GP_CHECK", (0, -40), "100 mm | 1:1 | UNITS: METRIC (mm)")
    drawing.text(model, "GP_CHECK", (0, -46), "1 CUT  /  14 NET  /  7 GRAIN  /  4 NOTCH  /  13 DRILL  /  8 INTERNAL")
    drawing.tags(0, "ENDSEC")
    drawing.objects(blocks)
    drawing.tags(0, "EOF")
    drawing.lines[drawing.lines.index("HANDLE_PLACEHOLDER")] = drawing.handle()
    return ("\r\n".join(drawing.lines) + "\r\n").encode("ascii")
