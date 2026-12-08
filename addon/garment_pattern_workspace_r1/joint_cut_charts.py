"""Identify reversible pattern divisions for the existing joint placement recipe."""
from hashlib import sha256

import numpy as np


def layout(document, recipe_pieces):
    """Resolve each physical piece to a recipe role using committed cut records."""
    pieces = set(document["pieces"])
    roots = {}
    cuts = {}
    for operation, record in document.get("cuts", {}).items():
        source = record["source_piece"]
        if source not in recipe_pieces and source not in pieces:
            continue
        children = record["pieces"]
        retained = children[record["retained"]]
        other = next(pid for side, pid in children.items() if side != record["retained"])
        if retained != source or other not in pieces or source not in pieces:
            continue
        if other in roots or other in recipe_pieces:
            raise ValueError("切片谱系有冲突，请核对保留侧和新片标识。")
        roots[other] = source
        seam_id = record["new_seam"]
        seam = document["seams"].get(seam_id)
        if (not record["sew"] or not seam or not seam["valid"] or not seam["enabled"]
                or {seam[side]["piece"] for side in ("a", "b")} != {source, other}):
            raise ValueError("切片回缝已断开或发生重新分段，请先确认分片的装配关系。")
        prefix = "cut-" + sha256((operation + "\0" + record["line"]).encode("utf-8")).hexdigest()[:12] + "-cut-"
        cuts[seam_id] = prefix
    if pieces - roots.keys() != recipe_pieces:
        raise ValueError("当前摆位工单需要前片、后片、双袖和领条的材料分组。请确认新增裁片的装配关系。")
    for piece in roots:
        chain = {piece}
        root = roots[piece]
        while root in roots:
            if root in chain:
                raise ValueError("分片谱系存在循环。")
            chain.add(root)
            root = roots[root]
        roots[piece] = root
    return roots, cuts


def _curve_signature(segment):
    curve = segment.curve
    if curve.kind == "CUBIC":
        points = curve.control[::segment.direction]
    elif curve.kind == "ARC":
        points = (curve.point(segment.start), curve.point(segment.end), curve.center,
                  (curve.sweep * segment.direction, curve.radius))
    else:
        points = (curve.point(segment.start), curve.point(segment.end))
    return np.asarray(points)


def _shore_vertices(path, boundary, offset):
    vertices = []
    for segment in path.segments:
        for _, vertex in boundary[segment.edge][::segment.direction]:
            vertex += offset
            if not vertices or vertex != vertices[-1]:
                vertices.append(vertex)
    return np.asarray(vertices, dtype=np.int32)


def export_charts(data, roots, cuts, boundary, paths, offsets):
    """Describe exact cut banks in the existing physical vertex order."""
    if not cuts:
        return
    names = data["piece_names"].tolist()
    data["joint_piece_roles"] = np.asarray([roots.get(name, name) for name in names])
    pair_rows = []
    for seam_id, prefix in cuts.items():
        row = paths[seam_id]
        left, right = (row[side] for side in ("a", "b"))
        authored_edges = tuple(segment.edge for segment in left.segments)
        if (authored_edges != tuple(segment.edge for segment in right.segments)
                or not all(edge.startswith(prefix) for edge in authored_edges)):
            raise ValueError(f"切口配缝「{seam_id}」需要两岸完整对应的净边。")
        for a, b in zip(left.segments, right.segments, strict=True):
            if (not all(np.allclose(sorted((s.start, s.end)), (0., 1.), rtol=0, atol=1e-8)
                               for s in (a, b))
                    or a.direction == b.direction or a.curve.kind != b.curve.kind
                    or not np.allclose(_curve_signature(a), _curve_signature(b), rtol=0, atol=1e-4)):
                raise ValueError(f"切口配缝「{seam_id}」的两岸材料坐标或方向已变化，请重新确认装配。")
        idx = [_shore_vertices(path, boundary[path.piece_id], offsets[path.piece_id]) for path in (left, right)]
        if (len(idx[0]) != len(idx[1]) or len(idx[0]) < 2
                or not np.allclose(data["rest_xy_m"][idx[0]], data["rest_xy_m"][idx[1]], rtol=0, atol=1e-7)):
            raise ValueError(f"切口配缝「{seam_id}」的两岸网格采样不同，请同步子片粒距。")
        seam = data["seam_names"].tolist().index(seam_id)
        for stream in ("obs", "station"):
            rows = data[stream+"_seam"] == seam
            samples = [np.einsum("ij,ijk->ik", data[f"{stream}_{side}_w"][rows],
                                 data["rest_xy_m"][data[f"{stream}_{side}_idx"][rows]]) for side in ("a", "b")]
            if not np.allclose(*samples, rtol=0, atol=1e-7):
                raise ValueError(f"切口配缝「{seam_id}」的剪口或缝站改了对应关系，请重新确认装配。")
        pair_rows.append(np.column_stack(idx))
    data["joint_cut_seams"] = np.asarray(tuple(cuts))
    data["joint_cut_banks"] = np.concatenate(pair_rows)
    data["joint_cut_offsets"] = np.r_[0, np.cumsum([len(row) for row in pair_rows])]
