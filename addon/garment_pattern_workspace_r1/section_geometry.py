"""Horizontal sections of a triangulated world-space mesh, in millimetres."""

from collections import defaultdict
from math import fsum, hypot

import numpy as np


def _segment_distance(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = hypot(dx, dy)
    if length == 0:
        return hypot(point[0] - start[0], point[1] - start[1])
    ux, uy = dx / length, dy / length
    px, py = point[0] - start[0], point[1] - start[1]
    along = max(0.0, min(length, px * ux + py * uy))
    return hypot(px - along * ux, py - along * uy)


def _inside_triangle(point, a, b, c):
    # Using differences here preserves small features at large world offsets.
    turns = [
        (v[0] - u[0]) * (point[1] - u[1]) - (v[1] - u[1]) * (point[0] - u[0])
        for u, v in ((a, b), (b, c), (c, a))
    ]
    return min(turns) >= 0 and max(turns) > 0 or max(turns) <= 0 and min(turns) < 0


def convex_hull_2d(points_xy):
    """Counter-clockwise 2D convex hull (monotone chain) for ISO 8559-1 tape-measure circumference."""
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < 3:
        return pts
    pts = np.unique(np.round(pts[:, :2], 6), axis=0)
    if len(pts) < 3:
        return pts

    def _half(seq):
        h = []
        for p in seq:
            while len(h) >= 2:
                a, b = h[-2], h[-1]
                if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0.0:
                    break
                h.pop()
            h.append(p)
        return h

    lo = _half(pts)
    up = _half(pts[::-1])
    return np.asarray(lo[:-1] + up[:-1], dtype=np.float64)


def tape_perimeter_mm(points_xy):
    """Perimeter of the 2D convex hull of a cross-section (bridges chest/spine hollows like a real tailor's tape)."""
    hull = convex_hull_2d(points_xy)
    if len(hull) < 2:
        return 0.0
    closed = np.vstack([hull, hull[:1]])
    return float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())


def horizontal_loop(vertices_mm, triangles, pick_mm, *, include_source=False, ambiguity_mm=0., mode='surface'):
    """Return the unique nearest section, raising ValueError on a local ambiguity.

    The intersection graph uses source vertex and edge identities. Disconnected
    shells are never welded by coordinate proximity. The picked surface must
    be supplied by the caller. No clipping or projection to a body preset occurs.
    """
    vertices = np.asarray(vertices_mm, dtype=np.float64)
    faces = np.asarray(triangles)
    pick = np.asarray(pick_mm, dtype=np.float64)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or pick.shape != (3,) or not np.isfinite(vertices).all() or not np.isfinite(pick).all()):
        raise ValueError("人台顶点或命中点的世界毫米坐标无效")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer)
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("人台需要有有效顶点索引的三角网格")

    height = float(pick[2])
    dz = vertices[:, 2] - height
    # Account for the precision of each vertex individually so a far-away part
    # cannot collapse the thickness of a small part close to the origin.
    z_eps = 8 * np.spacing(np.maximum(np.abs(vertices[:, 2]), abs(height)))
    side = (dz > z_eps).astype(np.int8) - (dz < -z_eps).astype(np.int8)
    face_sides = side[faces]
    candidates = (face_sides.min(axis=1) <= 0) & (face_sides.max(axis=1) >= 0)
    xy = {}
    graph = defaultdict(set)
    invalid = {}
    coplanar_hits = set()
    on_plane_edges = defaultdict(list)

    def vertex(index):
        key = (index, index)
        xy[key] = vertices[index, :2]
        graph[key]
        return key

    def crossing(a, b):
        a, b = sorted((a, b))
        key = (a, b)
        if key not in xy:
            t = dz[a] / (dz[a] - dz[b])
            xy[key] = vertices[a, :2] + t * (vertices[b, :2] - vertices[a, :2])
        return key

    def link(a, b):
        if b in graph[a] or a == b:
            invalid.setdefault(a, "截面含重叠线段或退化三角形")
        graph[a].add(b)
        graph[b].add(a)

    for tri, signs in zip(faces[candidates].tolist(), face_sides[candidates].tolist()):
        on = [i for i, sign in enumerate(signs) if sign == 0]
        if len(on) == 3:
            keys = [vertex(v) for v in tri]
            for i, node in enumerate(keys):
                link(node, keys[(i + 1) % 3])
                invalid[node] = "水平面与人台面片共面，请调整量测高度"
            if _inside_triangle(pick, *(xy[node] for node in keys)):
                coplanar_hits.add(keys[0])
        elif len(on) == 2:
            a, b = sorted(tri[i] for i in on)
            on_plane_edges[a, b].append(signs[3 - sum(on)])
        elif len(on) == 1:
            i = on[0]
            node = vertex(tri[i])
            j, k = (i + 1) % 3, (i + 2) % 3
            if signs[j] != signs[k]:
                link(node, crossing(tri[j], tri[k]))
        else:
            nodes = [crossing(tri[i], tri[(i + 1) % 3]) for i in range(3)
                     if signs[i] != signs[(i + 1) % 3]]
            link(*nodes)

    for (a, b), signs in on_plane_edges.items():
        start, end = vertex(a), vertex(b)
        link(start, end)
        if sorted(signs) != [-1, 1]:
            invalid.setdefault(start, "截面与网格边相切、开放或分叉，请调整量测位置")

    # Classify the *nearest geometry* first. A picked open edge must report
    # itself, even if a different body part has a perfectly usable loop.
    unseen = set(graph)
    groups = []
    while unseen:
        seed = unseen.pop()
        stack = [seed]
        nodes = []
        distance = float("inf")
        while stack:
            node = stack.pop()
            nodes.append(node)
            if node in coplanar_hits:
                distance = 0.0
            elif not graph[node]:
                distance = min(distance, hypot(*(xy[node] - pick[:2])))
            for other in graph[node]:
                if node <= other:
                    distance = min(distance, _segment_distance(pick, xy[node], xy[other]))
                if other in unseen:
                    unseen.remove(other)
                    stack.append(other)
        groups.append((distance, nodes))

    if not groups:
        raise ValueError("该高度未与人台相交")
    groups.sort(key=lambda group: group[0])
    tie_eps = max(1e-9, 16 * float(np.spacing(max(abs(pick[0]), abs(pick[1])))))
    if len(groups) > 1 and groups[1][0] - groups[0][0] <= max(tie_eps, ambiguity_mm):
        raise ValueError("多个独立截面同样接近命中点，请另选清晰可见的位置")
    nodes = groups[0][1]
    for node in nodes:
        if node in invalid:
            raise ValueError(invalid[node])
    if len(nodes) < 3 or any(len(graph[node]) != 2 for node in nodes):
        raise ValueError("命中处截面开放、分叉或仅相切，无法得到唯一闭环")

    # Stable traversal irrespective of triangle order or winding.
    start = min(nodes, key=lambda node: (*xy[node], node))
    ordered = [start]
    previous, current = start, min(graph[start], key=lambda node: (*xy[node], node))
    while current != start:
        ordered.append(current)
        following = next(other for other in graph[current] if other != previous)
        previous, current = current, following
    points = [(float(xy[node][0]), float(xy[node][1]), height) for node in ordered]
    pairs = list(zip(points, points[1:] + points[:1]))
    length = fsum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in pairs)
    ox, oy = points[0][:2]
    area2 = fsum((a[0] - ox) * (b[1] - oy) - (a[1] - oy) * (b[0] - ox)
                 for a, b in pairs)
    if abs(area2) <= tie_eps * length:
        raise ValueError("截面退化，无法得到可靠周长")
    tape_len = tape_perimeter_mm(np.asarray(points, dtype=np.float64)[:, :2])
    eff_len = tape_len if str(mode).lower() == 'tape' else length
    result = {
        "points_mm": points,
        "length_mm": eff_len,
        "surface_length_mm": length,
        "tape_length_mm": tape_len,
        "mode": 'tape' if str(mode).lower() == 'tape' else 'surface',
    }
    if include_source:
        result['source_edge'] = ordered[0]
        result['other_edges'] = [group[1][0] for group in groups[1:]]
    return result
