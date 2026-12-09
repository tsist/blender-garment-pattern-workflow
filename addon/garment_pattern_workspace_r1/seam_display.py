"""Render closed ordinary seams on the actual, shared native cloth boundary."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import bpy
import numpy as np

from . import piece_mesh, seam_solver


_ENDPOINT_EPS = 1.e-10
_MAX_GAP_M = .002
_MIN_AREA_M2 = 1.e-18


@dataclass(frozen=True)
class _Bank:
    vertices: tuple
    fractions: tuple
    edges: tuple
    direction: int


@dataclass(frozen=True)
class _Lane:
    name: str
    a: _Bank
    b: _Bank
    materials: tuple
    width_index: np.ndarray
    width_weights: np.ndarray
    paper: np.ndarray
    uv_name: str | None
    uv: np.ndarray | None


@dataclass(frozen=True)
class _Plan:
    vertices: int
    cloth_triangles: np.ndarray
    lanes: tuple
    skipped: int


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _edge(a, b):
    return (min(a, b), max(a, b))


def _boundary(triangles):
    incidences = defaultdict(list)
    for index, (a, b, c) in enumerate(triangles.tolist()):
        for first, second in ((a, b), (b, c), (c, a)):
            incidences[_edge(first, second)].append((first, second, index))
    return {edge: owners[0] for edge, owners in incidences.items() if len(owners) == 1}


def _bind(side, fraction, shores, offsets):
    first, second, weight = seam_solver.bind_path(side, fraction, shores[side.piece_id])
    offset = offsets[side.piece_id]
    return first + offset, second + offset, weight


def _native(bank):
    first, second, weight = bank
    if first == second or weight <= _ENDPOINT_EPS:
        return first
    if weight >= 1. - _ENDPOINT_EPS:
        return second
    return None


def _bank(side, shores, offsets, boundary):
    knots = sorted(set(side.knots(shores[side.piece_id])) | {0., 1.})
    vertices, fractions = [], []
    for fraction in knots:
        index = _native(_bind(side, fraction, shores, offsets))
        _require(index is not None, "缝岸起止或分段点不在完整净边顶点上。")
        if vertices and index == vertices[-1]:
            if fraction == 1.:
                fractions[-1] = 1.
            continue
        vertices.append(index)
        fractions.append(fraction)
    _require(len(vertices) >= 2 and fractions[0] == 0. and fractions[-1] == 1.,
             "缝岸没有完整的起止边。")
    _require(len(set(vertices[:-1])) == len(vertices) - 1 and
             (vertices[-1] not in vertices[:-1] or vertices[0] == vertices[-1]),
             "缝岸的原生边发生折返。")
    edges = tuple(_edge(a, b) for a, b in zip(vertices, vertices[1:]))
    _require(len(set(edges)) == len(edges) and all(edge in boundary for edge in edges),
             "缝岸跳过原生边或重复使用净边。")
    signs = {1 if boundary[edge][:2] == (a, b) else -1
             for edge, a, b in zip(edges, vertices, vertices[1:])}
    _require(len(signs) == 1, "缝岸原生面的绕向不连续。")
    return _Bank(tuple(vertices), tuple(fractions), edges, signs.pop())


def _face_appearance(cloth_look, faces, points):
    paper = np.empty((points, 3), dtype=np.float32)
    material = [None] * faces
    uv = [None] * faces
    seen = set()
    vertex_seen = set()
    for item in cloth_look:
        rows = item["indices"].tolist()
        indices, chart = item["paper_vertices"]
        vertex_rows = indices.tolist()
        _require(len(rows) == len(item["per_face"]) and
                 len(set(rows)) == len(rows) and not seen.intersection(rows) and
                 len(vertex_rows) == len(chart) and
                 len(set(vertex_rows)) == len(vertex_rows) and not vertex_seen.intersection(vertex_rows),
                 "精算布面的外观快照索引不连续。")
        paper[indices] = chart
        vertex_seen.update(vertex_rows)
        actual_uv = item["uv"]
        for local, (row, slot) in enumerate(zip(rows, item["per_face"], strict=True)):
            assigned = item["materials"][slot]
            material[row] = (assigned, None if assigned is not None else tuple(item["color"]))
            if actual_uv is not None:
                uv[row] = (actual_uv[0], actual_uv[1][local].copy())
        seen.update(rows)
    _require(len(seen) == faces and len(vertex_seen) == points and np.isfinite(paper).all(),
             "精算布面缺少完整材料快照。")
    return paper, material, uv


def _path_intervals(path):
    return tuple((path.piece_id, part.edge, min(part.start, part.end), max(part.start, part.end))
                 for part in path.segments)


def _overlaps_special(path, special):
    return any(min(end, interval_end) > max(start, interval_start) + _ENDPOINT_EPS
               for piece, edge, start, end in _path_intervals(path)
               for interval_start, interval_end in special.get((piece, edge), ()))


def _zipper_intervals(document):
    result = defaultdict(list)
    for zipper in document.get("zippers", {}).values():
        for side in ("a", "b"):
            path = seam_solver.side_path(document, zipper[side])
            for piece, edge, start, end in _path_intervals(path):
                result[piece, edge].append((start, end))
    return result


def _reference_samples(side, bank, fractions, shores, offsets, boundary, tri, paper, uv):
    chart = np.empty((len(fractions), 3), dtype=np.float32)
    values = np.zeros((len(fractions), 2), dtype=np.float32)
    layer = None
    for i, fraction in enumerate(fractions):
        a, b, weight = _bind(side, fraction, shores, offsets)
        chart[i] = (1. - weight) * paper[a] + weight * paper[b]
        if a == b:
            interval = int(np.searchsorted(bank.fractions, fraction, side="right")) - 1
            edge = bank.edges[max(0, min(interval, len(bank.edges) - 1))]
            _require(a in edge, "原生缝顶点与采样净边不一致。")
        else:
            edge = _edge(a, b)
            _require(edge in bank.edges, "纸样纹理采样未落在本缝净岸。")
        face = boundary[edge][2]
        current = uv[face]
        if current is None:
            continue
        name, corners = current
        _require(layer is None or layer == name, "一条真实缝岸跨越不同 UV 定义。")
        if layer is None:
            layer = name
        face_lookup = {vertex: loop for loop, vertex in enumerate(tri[face].tolist())}
        values[i] = (1. - weight) * corners[face_lookup[a]] + weight * corners[face_lookup[b]]
    return chart, layer, values if layer is not None else None


def _lane(name, path, shores, offsets, boundary, tri, materials, uv, paper):
    first, second = path["a"], path["b"]
    a = _bank(first, shores, offsets, boundary)
    b = _bank(second, shores, offsets, boundary)
    _require(a.direction != b.direction and not set(a.edges).intersection(b.edges) and
             (a.vertices[0] == a.vertices[-1]) == (b.vertices[0] == b.vertices[-1]),
             "缝合两岸的朝向或闭合方式不能形成共边面。")
    actual = {materials[boundary[edge][2]] for edge in a.edges + b.edges}
    _require(len(actual) == 1 and None not in actual, "缝岸两侧实际使用了不同面材。")
    stations = tuple(path.get("stations", ()))
    inverse = tuple((right, left) for left, right in stations)
    b_clock = tuple(seam_solver.mapped_fraction(inverse, f) for f in b.fractions)
    b = _Bank(b.vertices, b_clock, b.edges, b.direction)
    fractions = tuple(sorted(set(a.fractions + b.fractions) | {left for left, _ in stations}))
    samples = [(_bind(first, fraction, shores, offsets),
                _bind(second, seam_solver.mapped_fraction(stations, fraction), shores, offsets))
               for fraction in fractions]
    supports = np.asarray(samples, dtype=float)
    width_index = supports[:, :, :2].astype(np.int32)
    width_weights = np.stack((1. - supports[:, :, 2], supports[:, :, 2]), axis=-1)
    chart, uv_name, corners = _reference_samples(first, a, a.fractions + b.fractions, shores,
                                                 offsets, boundary, tri, paper, uv)
    return _Lane(name, a, b, actual.pop(), width_index, width_weights, chart, uv_name, corners)


def snapshot(document, export, geometry, cloth_look):
    """Capture ordinary authored sewing surfaces against the signed input mesh."""
    if not export.get("seam_paths"):
        return None
    shores, paths = export["seam_paths"]
    if not paths:
        return None
    if "zipper" in geometry.get("required_features", ()) and not document.get("zippers"):
        return None
    triangles = np.asarray(geometry["tri"], dtype=np.int32)
    vertex_count = len(geometry["x0_m"])
    piece_names = geometry["piece_names"].tolist()
    piece_id = geometry["piece_id"]
    _require(np.all(piece_id[triangles] == piece_id[triangles[:, :1]]),
             "精算布面有跨片三角形，不能安全绑定展示缝。")
    offsets = {item["id"]: item["offset"] for item in export["pieces"]}
    materials_description = json.loads(Path(export["material"]).read_text(encoding="utf8"))
    fabric = materials_description["piece_fabric"]
    densities = dict(zip(piece_names, geometry["piece_density_kg_m2"].tolist(), strict=True))
    compliance = dict(zip(piece_names, geometry["piece_compliance"].tolist(), strict=True))
    special = _zipper_intervals(document)
    layers = export.get("features", {}).get("layers", {})
    paper, materials, uv = _face_appearance(cloth_look, len(triangles), vertex_count)
    boundary = _boundary(triangles)
    seams = document.get("seams", {})
    third_ply_parents = {row["third_ply"].get("base") for row in seams.values()
                         if row.get("enabled") and row.get("third_ply")}
    usable = []
    for name, path in sorted(paths.items()):
        row = seams.get(name, {})
        if not row.get("enabled") or row.get("third_ply") or row.get("force_sampling") or name in third_ply_parents:
            continue
        a, b = (path[key].piece_id for key in ("a", "b"))
        if (not fabric.get(a) or fabric.get(a) != fabric.get(b) or densities[a] != densities[b] or
                compliance[a] != compliance[b] or layers.get(a, 0) != layers.get(b, 0) or
                any(_overlaps_special(path[key], special) for key in ("a", "b"))):
            continue
        try:
            usable.append(_lane(name, path, shores, offsets, boundary, triangles, materials, uv, paper))
        except ValueError:
            continue
    uses = Counter(edge for lane in usable for edge in lane.a.edges + lane.b.edges)
    lanes = tuple(lane for lane in usable if all(uses[edge] == 1 for edge in lane.a.edges + lane.b.edges))
    return _Plan(vertex_count, triangles.copy(), lanes, len(paths) - len(lanes)) if lanes else None


def _zipper(lane, positions):
    av, af, bv, bf = lane.a.vertices, lane.a.fractions, lane.b.vertices, lane.b.fractions
    faces = []
    i = j = 1
    while i < len(av) or j < len(bv):
        left, right = i - 1, len(av) + j - 1
        next_a = af[i] if i < len(av) else np.inf
        next_b = bf[j] if j < len(bv) else np.inf
        if abs(next_a - next_b) <= _ENDPOINT_EPS:
            down, up = i, len(av) + j
            if np.linalg.norm(positions[av[left]] - positions[bv[j]]) <= np.linalg.norm(
                    positions[bv[j - 1]] - positions[av[i]]):
                faces.extend(((left, right, up), (left, up, down)))
            else:
                faces.extend(((left, right, down), (right, up, down)))
            i += 1
            j += 1
        elif next_a < next_b:
            faces.append((left, right, i))
            i += 1
        else:
            faces.append((left, right, len(av) + j))
            j += 1
    triangles = np.asarray(faces, dtype=np.int32)
    return triangles[:, ::-1] if lane.a.direction < 0 else triangles


def _visible_lanes(plan, positions):
    patches = []
    for lane in plan.lanes:
        paired = np.einsum("sbi,sbik->sbk", lane.width_weights, positions[lane.width_index])
        if np.linalg.norm(paired[:, 0] - paired[:, 1], axis=1).max() > _MAX_GAP_M:
            continue
        lanes_vertices = np.asarray(lane.a.vertices + lane.b.vertices, dtype=np.int32)
        local = _zipper(lane, positions)
        faces = lanes_vertices[local]
        point = positions[faces]
        area = .5 * np.linalg.norm(np.cross(point[:, 1] - point[:, 0], point[:, 2] - point[:, 0]), axis=1)
        if np.any(area <= _MIN_AREA_M2):
            continue
        patches.append((lane, local, faces))
    _require(bool(patches), "静稳参考中没有可安全发布的闭合净边。")
    return patches


def _appearance(patches, owned):
    paper = np.concatenate([lane.paper[local] for lane, local, _ in patches])
    uv = np.concatenate([lane.uv[local] if lane.uv is not None else np.zeros((*local.shape, 2), np.float32)
                         for lane, local, _ in patches])
    uv_names = tuple(dict.fromkeys(lane.uv_name for lane, _, _ in patches if lane.uv_name is not None))
    materials, slots = {}, []
    for lane, _, faces in patches:
        key = lane.materials
        if key not in materials:
            material, color = key
            if material is None:
                material = bpy.data.materials.new("试穿缝边 · 对象色")
                owned.append(material)
                material.diffuse_color = color
                material.use_nodes = True
                shader = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
                shader.inputs["Base Color"].default_value = color
                shader.inputs["Alpha"].default_value = color[3]
            materials[key] = (len(materials), material)
        slots.extend([materials[key][0]] * len(faces))
    first_color = patches[0][0].materials[1] or (1., 1., 1., 1.)
    appearance = dict(name="试穿缝边", indices=np.arange(len(paper)), color=first_color,
                      materials=[item[1] for item in materials.values()], per_face=np.asarray(slots, dtype=np.int32),
                      smooth=np.ones(len(paper), dtype=bool), uv=(uv_names[0], uv) if uv_names else None)
    return appearance, paper, uv_names, uv


def _follow_cloth(surface, cloth, source_indices, start_frame, owned):
    ng_name = "试穿缝边 · 原生净边 · 动作" if "动作" in cloth.name else "试穿缝边 · 原生净边"
    group = bpy.data.node_groups.new(ng_name, "GeometryNodeTree")
    owned.append(group)
    for direction in ("INPUT", "OUTPUT"):
        group.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
    nodes, link = group.nodes, group.links.new
    geometry_in, geometry_out = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")
    source = nodes.new("GeometryNodeObjectInfo")
    source.transform_space = "RELATIVE"
    source.inputs["Object"].default_value = cloth
    key = surface.data.attributes.new("gpw_source_cloth_vertex", "INT", "POINT")
    key.data.foreach_set("value", source_indices)
    read = nodes.new("GeometryNodeInputNamedAttribute")
    read.data_type = "INT"
    read.inputs["Name"].default_value = key.name
    position = nodes.new("GeometryNodeInputPosition")
    sample = nodes.new("GeometryNodeSampleIndex")
    sample.data_type = "FLOAT_VECTOR"
    sample.domain = "POINT"
    link(source.outputs["Geometry"], sample.inputs["Geometry"])
    link(position.outputs["Position"], sample.inputs["Value"])
    link(read.outputs["Attribute"], sample.inputs["Index"])
    change = nodes.new("GeometryNodeSetPosition")
    link(geometry_in.outputs["Geometry"], change.inputs["Geometry"])
    link(sample.outputs["Value"], change.inputs["Position"])
    clock = nodes.new("GeometryNodeInputSceneTime")
    needs_assembly = nodes.new("FunctionNodeCompare")
    needs_assembly.data_type = "FLOAT"
    needs_assembly.operation = "LESS_THAN"
    needs_assembly.inputs["B"].default_value = float(start_frame)
    link(clock.outputs["Frame"], needs_assembly.inputs["A"])
    visible = nodes.new("GeometryNodeSwitch")
    visible.input_type = "GEOMETRY"
    link(needs_assembly.outputs["Result"], visible.inputs["Switch"])
    link(change.outputs["Geometry"], visible.inputs["False"])
    link(visible.outputs["Output"], geometry_out.inputs["Geometry"])
    surface.modifiers.new("跟随精算布面原生顶点", "NODES").node_group = group


def publish(plan, reference_positions, cloth, start_frame, make_surface, owned):
    """Build a static index zipper whose evaluated vertices come from the original cloth."""
    positions = np.asarray(reference_positions)
    _require(positions.shape == (plan.vertices, 3) and np.isfinite(positions).all() and
             np.isfinite(start_frame), "精算缝边的参考坐标或时钟无效。")
    _require(cloth.type == "MESH" and len(cloth.data.vertices) == plan.vertices and
             len(cloth.data.polygons) == len(plan.cloth_triangles) and
             all(poly.loop_total == 3 for poly in cloth.data.polygons),
             "精算布面的原生拓扑与缝边快照不匹配。")
    cloth_triangles = np.empty_like(plan.cloth_triangles)
    cloth.data.polygons.foreach_get("vertices", cloth_triangles.ravel())
    _require(np.array_equal(cloth_triangles, plan.cloth_triangles) and
             np.array_equal(np.asarray(cloth.matrix_world), np.eye(4)),
             "精算布面索引或世界变换与缝边快照不匹配。")
    patches = _visible_lanes(plan, positions)
    all_faces = np.concatenate([faces for _, _, faces in patches])
    uses = Counter(_edge(a, b) for face in all_faces.tolist()
                   for a, b in zip(face, face[1:] + face[:1]))
    _require(max(uses.values()) <= 2 and
             all(uses[edge] == 1 for lane, _, _ in patches for edge in lane.a.edges + lane.b.edges),
             "缝边拼面重合或丢失原生净边。")
    ids, index = np.unique(all_faces, return_inverse=True)
    indices = index.reshape(-1, 3).astype(np.int32)
    appearance, paper, uv_names, uv = _appearance(patches, owned)
    surface = make_surface("成衣 · 缝边展示", indices, positions[ids], [appearance], owned)
    # Each corner borrows the first bank's chart. Coordinates follow the shared
    # original vertex independently, including at joins between multiple lanes.
    attribute = surface.data.attributes.new(piece_mesh.REST_ATTRIBUTE, "FLOAT_VECTOR", "CORNER")
    attribute.data.foreach_set("vector", np.ascontiguousarray(paper.ravel(), dtype=np.float32))
    for name in uv_names[1:]:
        layer = surface.data.uv_layers.new(name=name, do_init=False)
        layer.uv.foreach_set("vector", np.ascontiguousarray(uv.ravel(), dtype=np.float32))
    _follow_cloth(surface, cloth, np.ascontiguousarray(ids, dtype=np.int32), start_frame, owned)
    return dict(status="published", object_name=surface.name, seams=len(patches), triangles=len(indices),
                vertex_count=len(ids), skipped=plan.skipped + len(plan.lanes) - len(patches))

