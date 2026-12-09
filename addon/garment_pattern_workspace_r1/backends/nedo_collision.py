"""Pure NVIDIA Warp BVH collision detection, moving-avatar BodyDAT truncation, and pair contact gradients.

Zero PyTorch / zero Triton dependencies. Adapts NeDO's Apache-2.0 separators & DAT to pure Warp.
"""
from __future__ import annotations

import numpy as np
if __package__:
    from . import compiler_paths as _compiler_paths
else:
    import compiler_paths as _compiler_paths

_compiler_paths.apply()
import warp as wp

wp.set_module_options({"enable_backward": False})

_SMALL_LEN_EPS = wp.constant(1.0e-9)
_SEPARATION_EPS = wp.constant(1.0e-6)
_FP32_EPS = wp.constant(1.1920929e-7)
_ULP_FACTOR = wp.constant(4.0)
_MARGIN_SCALE = wp.constant(1.0 / 0.94)


@wp.func
def separation_eps(scale: float) -> float:
    return wp.max(_SEPARATION_EPS, _ULP_FACTOR * _FP32_EPS * scale)


@wp.func
def triangle_closest_point(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3):
    ab = b - a
    ac = c - a
    normal = wp.cross(ab, ac)
    area_sq = wp.length_sq(normal)
    if area_sq > 0.0:
        v = wp.dot(wp.cross(p - a, ac), normal) / area_sq
        w = wp.dot(wp.cross(ab, p - a), normal) / area_sq
        u = 1.0 - v - w
        if wp.min(wp.vec3(u, v, w)) >= 0.0:
            return a + v * ab + w * ac, wp.vec3(u, v, w)

    vertices = wp.matrix_from_rows(a, b, c)
    closest = a
    bary = wp.vec3(1.0, 0.0, 0.0)
    best = wp.length_sq(p - a)
    for i in range(3):
        j = (i + 1) % 3
        edge = vertices[j] - vertices[i]
        length_sq = wp.length_sq(edge)
        if length_sq > 0.0:
            t = wp.clamp(wp.dot(p - vertices[i], edge) / length_sq, 0.0, 1.0)
            point = vertices[i] + t * edge
            distance = wp.length_sq(p - point)
            if distance < best:
                best = distance
                closest = point
                bary = wp.vec3(0.0)
                bary[i] = 1.0 - t
                bary[j] = t
    return closest, bary


@wp.func
def contact_potential(distance: float, radius: float, stiffness: float):
    penetration = wp.max(radius - distance, 0.0)
    load = stiffness * (penetration / wp.max(radius, 1.0e-6)) * penetration
    return load * penetration / 3.0, load


@wp.func
def friction_work(relative: wp.vec3, normal: wp.vec3, load: float, epsilon: float):
    tangent = relative - wp.dot(relative, normal) * normal
    distance = wp.length(tangent)
    ratio = wp.min(distance / epsilon, 1.0)
    value = load * (distance - epsilon / 3.0)
    derivative = load
    if distance < epsilon:
        value = load * distance * ratio * (1.0 - ratio / 3.0)
        derivative = load * ratio * (2.0 - ratio)
    gradient = wp.vec3(0.0)
    if distance > 0.0:
        gradient = derivative * (tangent / distance)
        gradient -= wp.dot(gradient, normal) * normal
    return value, gradient


@wp.func
def _certify_separator(raw_n: wp.vec3, pos_verts: wp.mat33, pos_n: int, neg_verts: wp.mat33, neg_n: int):
    length = wp.length(raw_n)
    if length <= _SMALL_LEN_EPS:
        return False, wp.vec3(0.0), neg_verts[0], float(0.0)
    n = raw_n / length
    origin = neg_verts[0]
    pos_min = wp.dot(n, pos_verts[0] - origin)
    for i in range(1, pos_n):
        proj = wp.dot(n, pos_verts[i] - origin)
        if proj < pos_min:
            pos_min = proj
    neg_support = neg_verts[0]
    neg_max = float(0.0)
    for i in range(1, neg_n):
        v = neg_verts[i]
        proj = wp.dot(n, v - origin)
        if proj > neg_max:
            neg_max = proj
            neg_support = v
    gap = pos_min - neg_max
    return gap > 0.0, n, neg_support, gap


@wp.func
def _certify_unoriented(axis: wp.vec3, pos_verts: wp.mat33, pos_n: int, neg_verts: wp.mat33, neg_n: int):
    valid, n, support, gap = _certify_separator(axis, pos_verts, pos_n, neg_verts, neg_n)
    if valid:
        return valid, n, support, gap
    return _certify_separator(-axis, pos_verts, pos_n, neg_verts, neg_n)


@wp.func
def _feature_cross(u: wp.vec3, v: wp.vec3):
    u2 = wp.length_sq(u)
    v2 = wp.length_sq(v)
    if u2 <= _SMALL_LEN_EPS * _SMALL_LEN_EPS or v2 <= _SMALL_LEN_EPS * _SMALL_LEN_EPS:
        return wp.vec3(0.0)
    c = wp.cross(u, v)
    c2 = wp.length_sq(c)
    if c2 <= 1.0e-8 * u2 * v2:
        return wp.vec3(0.0)
    return c / wp.sqrt(c2)


@wp.func
def _closest_on_segment(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    d = b - a
    d2 = wp.length_sq(d)
    if d2 <= _SMALL_LEN_EPS * _SMALL_LEN_EPS:
        return a
    if wp.length_sq(p - a) <= wp.length_sq(p - b):
        t = wp.clamp(wp.dot(p - a, d) / d2, 0.0, 1.0)
        return a + t * d
    t = wp.clamp(wp.dot(p - b, -d) / d2, 0.0, 1.0)
    return b - t * d


@wp.func
def vt_separator(v: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, eps: float):
    pv = wp.mat33(0.0)
    pv[0] = v
    tri = wp.mat33(0.0)
    tri[0] = a
    tri[1] = b
    tri[2] = c
    closest, _ = triangle_closest_point(a, b, c, v)
    axis0 = v - closest
    valid, best_n, best_support, best_gap = _certify_unoriented(axis0, pv, 1, tri, 3)
    if valid and best_gap >= 2.0 * eps:
        return best_n, best_support, best_gap
    if not valid:
        best_n, best_support, best_gap = wp.vec3(0.0), a, float(0.0)
    face_n = _feature_cross(b - a, c - a)
    for i in range(4):
        axis = face_n
        if i == 1:
            axis = wp.cross(face_n, b - a)
        elif i == 2:
            axis = wp.cross(face_n, c - a)
        elif i == 3:
            axis = wp.cross(face_n, c - b)
        valid, n, support, gap = _certify_unoriented(axis, pv, 1, tri, 3)
        if valid and gap > best_gap:
            best_n, best_support, best_gap = n, support, gap
    return best_n, best_support, best_gap


@wp.func
def ee_separator(a0: wp.vec3, a1: wp.vec3, b0: wp.vec3, b1: wp.vec3, eps: float):
    ea = wp.mat33(0.0)
    ea[0] = a0
    ea[1] = a1
    eb = wp.mat33(0.0)
    eb[0] = b0
    eb[1] = b1
    da, db = a1 - a0, b1 - b0
    st = wp.closest_point_edge_edge(a0, a1, b0, b1, _SMALL_LEN_EPS * _SMALL_LEN_EPS)
    axis0 = a0 + st[0] * da - b0 - st[1] * db
    best_valid, best_n, best_support, best_gap = _certify_unoriented(axis0, ea, 2, eb, 2)
    if best_valid and best_gap >= 2.0 * eps:
        return best_n, best_support, best_gap
    if not best_valid:
        best_gap = float(0.0)
    da2, db2 = wp.length_sq(da), wp.length_sq(db)
    cross_axis = _feature_cross(db, da)
    for i in range(1, 8):
        axis = cross_axis
        if i == 2:
            axis = a0 - _closest_on_segment(a0, b0, b1)
        elif i == 3:
            axis = a1 - _closest_on_segment(a1, b0, b1)
        elif i == 4:
            axis = _closest_on_segment(b0, a0, a1) - b0
        elif i == 5:
            axis = _closest_on_segment(b1, a0, a1) - b1
        elif i == 6:
            axis = wp.vec3(0.0)
            if da2 > _SMALL_LEN_EPS * _SMALL_LEN_EPS:
                axis = axis0 - wp.dot(axis0, da) / da2 * da
        elif i == 7:
            axis = wp.vec3(0.0)
            if db2 > _SMALL_LEN_EPS * _SMALL_LEN_EPS:
                axis = axis0 - wp.dot(axis0, db) / db2 * db
        valid, n, support, gap = _certify_unoriented(axis, ea, 2, eb, 2)
        if valid and gap > best_gap:
            best_n, best_support, best_gap = n, support, gap
    return best_n, best_support, best_gap


@wp.func
def division_plane(n: wp.vec3, neg_support: wp.vec3, gap: float, pos_approach: float, neg_approach: float, eps: float):
    ratio = float(0.5)
    if gap >= 2.0 * eps:
        total = pos_approach + neg_approach
        if total > 0.0:
            ratio = neg_approach / total
        lo = wp.max(0.05, eps / gap)
        ratio = wp.clamp(ratio, lo, 1.0 - lo)
    return neg_support + (ratio * gap) * n, ratio


@wp.func
def plane_truncation_t(v: wp.vec3, dv: wp.vec3, n: wp.vec3, d: wp.vec3, gamma: float, min_dist: float):
    s0 = wp.dot(n, v - d) - min_dist
    s1 = s0 + wp.dot(n, dv)
    if s0 < 0.0:
        if s1 >= s0:
            return 1.0
        return 0.0
    if s1 >= 0.0:
        return 1.0
    return wp.clamp(s0 / (s0 - s1) * gamma, 0.0, 1.0)


@wp.func
def _pair_eps(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> float:
    first = wp.max(wp.max(wp.abs(a)), wp.max(wp.abs(b)))
    second = wp.max(wp.max(wp.abs(c)), wp.max(wp.abs(d)))
    return separation_eps(wp.max(1.0, wp.max(first, second)))


@wp.func
def vt_division_plane(v: wp.vec3, dv: wp.vec3, t0: wp.vec3, dt0: wp.vec3, t1: wp.vec3, dt1: wp.vec3, t2: wp.vec3, dt2: wp.vec3):
    eps = _pair_eps(v, t0, t1, t2)
    n, support, gap = vt_separator(v, t0, t1, t2, eps)
    if gap <= 0.0:
        return False, wp.vec3(0.0), v, eps
    v_approach = wp.max(-wp.dot(n, dv), 0.0)
    t_approach = wp.max(wp.vec4(wp.dot(n, dt0), wp.dot(n, dt1), wp.dot(n, dt2), 0.0))
    plane, _ = division_plane(n, support, gap, v_approach, t_approach, eps)
    return True, n, plane, eps


@wp.func
def ee_division_plane(a0: wp.vec3, da0: wp.vec3, a1: wp.vec3, da1: wp.vec3, b0: wp.vec3, db0: wp.vec3, b1: wp.vec3, db1: wp.vec3):
    eps = _pair_eps(a0, a1, b0, b1)
    n, support, gap = ee_separator(a0, a1, b0, b1, eps)
    if gap <= 0.0:
        return False, wp.vec3(0.0), a0, eps
    a_approach = wp.max(wp.vec3(-wp.dot(n, da0), -wp.dot(n, da1), 0.0))
    b_approach = wp.max(wp.vec3(wp.dot(n, db0), wp.dot(n, db1), 0.0))
    plane, _ = division_plane(n, support, gap, a_approach, b_approach, eps)
    return True, n, plane, eps


@wp.func
def _expand_box(lo: wp.vec3, hi: wp.vec3, motion: float):
    scale = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
    extent = wp.max(hi - lo)
    pad = (motion + 24.0 * separation_eps(scale) + 0.01 * extent) * _MARGIN_SCALE + 1.0e-5 * scale
    p = wp.vec3(pad, pad, pad)
    return lo - p, hi + p


@wp.func
def _aabbs_separated(lo0: wp.vec3, hi0: wp.vec3, lo1: wp.vec3, hi1: wp.vec3) -> bool:
    return (
        hi0[0] < lo1[0] or hi1[0] < lo0[0]
        or hi0[1] < lo1[1] or hi1[1] < lo0[1]
        or hi0[2] < lo1[2] or hi1[2] < lo0[2]
    )


@wp.func
def _clip_vertex(vertex: int, pos: wp.vec3, delta: wp.vec3, normal: wp.vec3, plane: wp.vec3,
                 gamma: float, eps: float, fractions: wp.array[float]):
    t = plane_truncation_t(pos, delta, normal, plane, gamma, eps)
    if t < 1.0:
        wp.atomic_min(fractions, vertex, t)


@wp.func
def _csr_contains(row: int, target: int, ptr: wp.array[wp.int32], indices: wp.array[wp.int32]) -> bool:
    lo = ptr[row]
    hi = ptr[row + 1] - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        val = indices[mid]
        if val == target:
            return True
        if val < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return False


@wp.kernel
def query_body_planes_kernel(
    candidate: wp.array[wp.vec3],
    body_current: wp.array[wp.vec3],
    body_next: wp.array[wp.vec3],
    body_faces: wp.array2d[wp.int32],
    mesh_id: wp.uint64,
    max_dist: float,
    out_points: wp.array[wp.vec3],
    out_motion: wp.array[wp.vec3],
    out_normals: wp.array[wp.vec3],
):
    i = wp.tid()
    pt = candidate[i]
    res = wp.mesh_query_point_sign_parity(mesh_id, pt, max_dist)
    if not res.result:
        up = wp.vec3(0.0, 1.0, 0.0)
        out_points[i] = pt - 1.0e8 * up
        out_motion[i] = wp.vec3(0.0)
        out_normals[i] = up
        return
    f = res.face
    a, b, c = body_faces[f, 0], body_faces[f, 1], body_faces[f, 2]
    pa, pb, pc = body_next[a], body_next[b], body_next[c]
    u, v = res.u, res.v
    w = 1.0 - u - v
    closest = u * pa + v * pb + w * pc
    rel = pt - closest
    dist = wp.length(rel)
    if dist > 1.0e-7:
        normal = res.sign * (rel / dist)
    else:
        normal = wp.normalize(wp.cross(pb - pa, pc - pa))
    motion = (pa - body_current[a]) * u + (pb - body_current[b]) * v + (pc - body_current[c]) * w
    out_points[i] = closest
    out_motion[i] = motion
    out_normals[i] = normal


@wp.kernel
def build_face_edge_aabbs(
    pos: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    pad: float,
    face_lo: wp.array[wp.vec3],
    face_hi: wp.array[wp.vec3],
    edge_lo: wp.array[wp.vec3],
    edge_hi: wp.array[wp.vec3],
):
    idx = wp.tid()
    p = wp.vec3(pad, pad, pad)
    if idx < faces.shape[0]:
        a, b, c = pos[faces[idx, 0]], pos[faces[idx, 1]], pos[faces[idx, 2]]
        face_lo[idx] = wp.min(a, wp.min(b, c)) - p
        face_hi[idx] = wp.max(a, wp.max(b, c)) + p
    if idx < edges.shape[0]:
        e0, e1 = pos[edges[idx, 0]], pos[edges[idx, 1]]
        edge_lo[idx] = wp.min(e0, e1) - p
        edge_hi[idx] = wp.max(e0, e1) + p


@wp.kernel
def detect_vt_pairs_bvh(
    pos: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    face_bvh: wp.uint64,
    nv_cloth: int,
    nf_cloth: int,
    radius: float,
    vt_excl_ptr: wp.array[wp.int32],
    vt_excl_faces: wp.array[wp.int32],
    max_pairs: int,
    out_v: wp.array[wp.int32],
    out_f: wp.array[wp.int32],
    pair_counts: wp.array[wp.int32],
):
    v = wp.tid()
    pv = pos[v]
    r_vec = wp.vec3(radius, radius, radius)
    q = wp.bvh_query_aabb(face_bvh, pv - r_vec, pv + r_vec)
    f = int(0)
    r2 = radius * radius
    is_cloth_v = v < nv_cloth
    while wp.bvh_query_next(q, f):
        is_cloth_f = f < nf_cloth
        if (not is_cloth_v) and (not is_cloth_f):
            continue
        f0, f1, f2 = faces[f, 0], faces[f, 1], faces[f, 2]
        if is_cloth_v and is_cloth_f:
            if v == f0 or v == f1 or v == f2:
                continue
            if _csr_contains(v, f, vt_excl_ptr, vt_excl_faces):
                continue
        cl, _ = triangle_closest_point(pos[f0], pos[f1], pos[f2], pv)
        if wp.length_sq(pv - cl) <= r2:
            slot = wp.atomic_add(pair_counts, 0, 1)
            if slot < max_pairs:
                out_v[slot] = v
                out_f[slot] = f


@wp.kernel
def detect_ee_pairs_bvh(
    pos: wp.array[wp.vec3],
    edges: wp.array2d[wp.int32],
    edge_bvh: wp.uint64,
    ne_cloth: int,
    radius: float,
    edge_eps: float,
    ee_excl_ptr: wp.array[wp.int32],
    ee_excl_edges: wp.array[wp.int32],
    max_pairs: int,
    out_ea: wp.array[wp.int32],
    out_eb: wp.array[wp.int32],
    pair_counts: wp.array[wp.int32],
):
    ea = wp.tid()
    a0, a1 = edges[ea, 0], edges[ea, 1]
    pa0, pa1 = pos[a0], pos[a1]
    r_vec = wp.vec3(radius, radius, radius)
    lo = wp.min(pa0, pa1) - r_vec
    hi = wp.max(pa0, pa1) + r_vec
    q = wp.bvh_query_aabb(edge_bvh, lo, hi)
    eb = int(0)
    r2 = radius * radius
    while wp.bvh_query_next(q, eb):
        if eb < ne_cloth:
            if eb <= ea:
                continue
            b0, b1 = edges[eb, 0], edges[eb, 1]
            if a0 == b0 or a0 == b1 or a1 == b0 or a1 == b1:
                continue
            if _csr_contains(ea, eb, ee_excl_ptr, ee_excl_edges):
                continue
        else:
            b0, b1 = edges[eb, 0], edges[eb, 1]
        pb0, pb1 = pos[b0], pos[b1]
        st = wp.closest_point_edge_edge(pa0, pa1, pb0, pb1, edge_eps)
        sep = (pa0 + st[0] * (pa1 - pa0)) - (pb0 + st[1] * (pb1 - pb0))
        if wp.length_sq(sep) <= r2:
            slot = wp.atomic_add(pair_counts, 1, 1)
            if slot < max_pairs:
                out_ea[slot] = ea
                out_eb[slot] = eb


@wp.kernel
def dat_init_projection(
    proposed: wp.array[wp.vec3],
    origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    vert_bounds: wp.array2d[wp.vec3],
    fractions: wp.array[float],
    refresh: wp.array[wp.int32],
):
    i = wp.tid()
    p = origin[i]
    d = proposed[i] - p
    displacement[i] = d
    blo, bhi = _expand_box(p, p, wp.length(d))
    vert_bounds[i, 0] = blo
    vert_bounds[i, 1] = bhi
    fractions[i] = 1.0
    if i == 0:
        refresh[0] = 0
        if refresh.shape[0] > 1:
            refresh[1] = 0


@wp.kernel
def dat_build_prim_bounds(
    origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    face_bounds: wp.array2d[wp.vec3],
    edge_bounds: wp.array2d[wp.vec3],
):
    idx = wp.tid()
    if idx < faces.shape[0]:
        a, b, c = faces[idx, 0], faces[idx, 1], faces[idx, 2]
        pa, pb, pc = origin[a], origin[b], origin[c]
        lo = wp.min(pa, wp.min(pb, pc))
        hi = wp.max(pa, wp.max(pb, pc))
        motion = wp.sqrt(wp.max(wp.length_sq(displacement[a]),
                                wp.max(wp.length_sq(displacement[b]), wp.length_sq(displacement[c]))))
        blo, bhi = _expand_box(lo, hi, motion)
        face_bounds[idx, 0] = blo
        face_bounds[idx, 1] = bhi
    if idx < edges.shape[0]:
        ea, eb = edges[idx, 0], edges[idx, 1]
        epa, epb = origin[ea], origin[eb]
        lo = wp.min(epa, epb)
        hi = wp.max(epa, epb)
        motion = wp.sqrt(wp.max(wp.length_sq(displacement[ea]), wp.length_sq(displacement[eb])))
        blo, bhi = _expand_box(lo, hi, motion)
        edge_bounds[idx, 0] = blo
        edge_bounds[idx, 1] = bhi


@wp.kernel
def dat_vt_truncate(
    origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    vert_bounds: wp.array2d[wp.vec3],
    face_bounds: wp.array2d[wp.vec3],
    faces: wp.array2d[wp.int32],
    vertex_ids: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    pair_counts: wp.array[wp.int32],
    max_pairs: int,
    nv_cloth: int,
    nf_cloth: int,
    pinned_cloth: wp.array[wp.int32],
    gamma: float,
    cloth_only: int,
    fractions: wp.array[float],
):
    pair = wp.tid()
    count = wp.min(pair_counts[0], max_pairs)
    if pair >= count:
        return
    v = int(vertex_ids[pair])
    f = int(face_ids[pair])
    if _aabbs_separated(vert_bounds[v, 0], vert_bounds[v, 1], face_bounds[f, 0], face_bounds[f, 1]):
        return
    t0, t1, t2 = faces[f, 0], faces[f, 1], faces[f, 2]
    dv, dt0, dt1, dt2 = displacement[v], displacement[t0], displacement[t1], displacement[t2]
    if (wp.length_sq(dv) == 0.0 and wp.length_sq(dt0) == 0.0
            and wp.length_sq(dt1) == 0.0 and wp.length_sq(dt2) == 0.0):
        return
    pv, p0, p1, p2 = origin[v], origin[t0], origin[t1], origin[t2]
    # Mobile-mobile cloth pairs use Galilean-invariant relative closing speed with 0.20 floor.
    # Mobile-vs-frozen cloth pairs & cloth-vs-body pairs enforce strict non-penetration!
    if v < nv_cloth and f < nf_cloth:
        v_frz = pinned_cloth[v] != 0
        f_frz = (pinned_cloth[t0] != 0) or (pinned_cloth[t1] != 0) or (pinned_cloth[t2] != 0)
        if v_frz and f_frz:
            return
        eps = _pair_eps(pv, p0, p1, p2)
        normal, _, gap = vt_separator(pv, p0, p1, p2, eps)
        if (not v_frz and not f_frz) and gap <= 5.0e-5:
            return
        a_min = wp.dot(normal, dv)
        b_max = wp.max(wp.dot(normal, dt0), wp.max(wp.dot(normal, dt1), wp.dot(normal, dt2)))
        closing = b_max - a_min
        if closing <= 1.0e-12:
            return
        min_t = 0.0 if (v_frz or f_frz) else 0.20
        t = wp.clamp(gamma * wp.max(gap, 0.0) / closing, min_t, 1.0)
        if t < 1.0:
            if not v_frz:
                wp.atomic_min(fractions, v, t)
            if not f_frz:
                wp.atomic_min(fractions, t0, t)
                wp.atomic_min(fractions, t1, t)
                wp.atomic_min(fractions, t2, t)
        return
    if cloth_only != 0:
        return
    valid, normal, plane, eps = vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2)
    if valid:
        _clip_vertex(v, pv, dv, normal, plane, gamma, eps, fractions)
        _clip_vertex(t0, p0, dt0, -normal, plane, gamma, eps, fractions)
        _clip_vertex(t1, p1, dt1, -normal, plane, gamma, eps, fractions)
        _clip_vertex(t2, p2, dt2, -normal, plane, gamma, eps, fractions)


@wp.kernel
def dat_ee_truncate(
    origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    edge_bounds: wp.array2d[wp.vec3],
    edges: wp.array2d[wp.int32],
    edge_a: wp.array[wp.int32],
    edge_b: wp.array[wp.int32],
    pair_counts: wp.array[wp.int32],
    max_pairs: int,
    ne_cloth: int,
    pinned_cloth: wp.array[wp.int32],
    gamma: float,
    cloth_only: int,
    fractions: wp.array[float],
):
    pair = wp.tid()
    count = wp.min(pair_counts[1], max_pairs)
    if pair >= count:
        return
    ea = int(edge_a[pair])
    eb = int(edge_b[pair])
    if _aabbs_separated(edge_bounds[ea, 0], edge_bounds[ea, 1], edge_bounds[eb, 0], edge_bounds[eb, 1]):
        return
    a0, a1 = edges[ea, 0], edges[ea, 1]
    b0, b1 = edges[eb, 0], edges[eb, 1]
    da0, da1, db0, db1 = displacement[a0], displacement[a1], displacement[b0], displacement[b1]
    if (wp.length_sq(da0) == 0.0 and wp.length_sq(da1) == 0.0
            and wp.length_sq(db0) == 0.0 and wp.length_sq(db1) == 0.0):
        return
    pa0, pa1, pb0, pb1 = origin[a0], origin[a1], origin[b0], origin[b1]
    if ea < ne_cloth and eb < ne_cloth:
        a_frz = (pinned_cloth[a0] != 0) or (pinned_cloth[a1] != 0)
        b_frz = (pinned_cloth[b0] != 0) or (pinned_cloth[b1] != 0)
        if a_frz and b_frz:
            return
        eps = _pair_eps(pa0, pa1, pb0, pb1)
        normal, _, gap = ee_separator(pa0, pa1, pb0, pb1, eps)
        if (not a_frz and not b_frz) and gap <= 5.0e-5:
            return
        a_min = wp.min(wp.dot(normal, da0), wp.dot(normal, da1))
        b_max = wp.max(wp.dot(normal, db0), wp.dot(normal, db1))
        closing = b_max - a_min
        if closing <= 1.0e-12:
            return
        min_t = 0.0 if (a_frz or b_frz) else 0.20
        t = wp.clamp(gamma * wp.max(gap, 0.0) / closing, min_t, 1.0)
        if t < 1.0:
            if not a_frz:
                wp.atomic_min(fractions, a0, t)
                wp.atomic_min(fractions, a1, t)
            if not b_frz:
                wp.atomic_min(fractions, b0, t)
                wp.atomic_min(fractions, b1, t)
        return
    if cloth_only != 0:
        return
    valid, normal, plane, eps = ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1)
    if valid:
        _clip_vertex(a0, pa0, da0, normal, plane, gamma, eps, fractions)
        _clip_vertex(a1, pa1, da1, normal, plane, gamma, eps, fractions)
        _clip_vertex(b0, pb0, db0, -normal, plane, gamma, eps, fractions)
        _clip_vertex(b1, pb1, db1, -normal, plane, gamma, eps, fractions)


@wp.kernel
def dat_apply_truncation(
    reference: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    fractions: wp.array[float],
    radius: float,
    refresh_radius: float,
    moved_start: int,
    out_positions: wp.array[wp.vec3],
    refresh: wp.array[wp.int32],
):
    i = wp.tid()
    point = current[i]
    direction = displacement[i] * fractions[i]
    offset = point - reference[i]
    a = wp.dot(direction, direction)
    b = 2.0 * wp.dot(offset, direction)
    c = wp.dot(offset, offset) - radius * radius
    budget = float(1.0)
    if wp.length(offset + direction) > radius and a > 0.0:
        disc = wp.sqrt(wp.max(b * b - 4.0 * a * c, 0.0))
        if b >= 0.0:
            root = -2.0 * c / wp.max(b + disc, 1.0e-30)
        else:
            root = (-b + disc) / wp.max(2.0 * a, 1.0e-30)
        budget = wp.clamp(root, 0.0, 1.0)
    pos = point + direction * budget
    if not (wp.isfinite(pos[0]) and wp.isfinite(pos[1]) and wp.isfinite(pos[2])):
        pos = point
    out_positions[i] = pos
    if budget < 1.0 or wp.length(pos - reference[i]) >= refresh_radius:
        wp.atomic_max(refresh, 0, 1)
    if moved_start >= 0 and i >= moved_start and refresh.shape[0] > 1:
        if pos[0] != point[0] or pos[1] != point[1] or pos[2] != point[2]:
            wp.atomic_max(refresh, 1, 1)


@wp.kernel
def pair_contact_vt_gradient(
    current: wp.array[wp.vec3],
    previous: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    vertex_ids: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    pair_counts: wp.array[wp.int32],
    max_pairs: int,
    nv_cloth: int,
    nf_cloth: int,
    cloth_radius: float,
    cloth_k: float,
    cloth_friction: float,
    cross_radius: float,
    cross_k: float,
    body_friction: float,
    vertex_layer: wp.array[wp.int32],
    vertex_outward_sign: wp.array[float],
    layer_k: float,
    layer_gap: float,
    epsilon: float,
    grad_out: wp.array[wp.vec3],
):
    pair = wp.tid()
    count = wp.min(pair_counts[0], max_pairs)
    if pair >= count:
        return
    v = int(vertex_ids[pair])
    f = int(face_ids[pair])
    is_cloth_v = v < nv_cloth
    is_cloth_f = f < nf_cloth
    if is_cloth_v and (not is_cloth_f):
        return
    if is_cloth_v and is_cloth_f:
        radius, stiffness, mu = cloth_radius, cloth_k, cloth_friction
    else:
        radius, stiffness, mu = cross_radius, cross_k, body_friction
    if stiffness <= 0.0:
        return
    f0, f1, f2 = faces[f, 0], faces[f, 1], faces[f, 2]
    pv, pa, pb, pc = current[v], current[f0], current[f1], current[f2]
    cl, bary = triangle_closest_point(pa, pb, pc, pv)
    sep = pv - cl
    dist = wp.length(sep)
    weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
    ids = wp.vec4i(v, f0, f1, f2)

    # Directed cloth-cloth layer priority: keep higher-layer pieces cleanly outside lower-layer faces
    # even away from the body (e.g. hanging jacket sleeves/lining, multi-layer skirts/tunics).
    # Restrict to strict triangle-interior projections (no edge/vertex double-counting) & C1 quadratic barrier!
    if (is_cloth_v and is_cloth_f and layer_k > 0.0 and dist < 0.0045
            and bary[0] > 0.02 and bary[1] > 0.02 and bary[2] > 0.02):
        lv = vertex_layer[v]
        lf = vertex_layer[f0]
        if lv != lf:
            fn_raw = wp.cross(pb - pa, pc - pa)
            fn_len = wp.length(fn_raw)
            if fn_len > 1.0e-8:
                fn = (vertex_outward_sign[f0] / fn_len) * fn_raw
                desired = 1.0 if lv > lf else -1.0
                signed_h = wp.dot(sep, fn) * desired
                if signed_h < layer_gap and signed_h > -0.003:
                    pen = wp.min(layer_gap - signed_h, 0.004)
                    # Smooth quadratic-ramp force capped so sewn multi-layer collars/yokes never bunch!
                    mag = layer_k * pen * (pen / wp.max(layer_gap, 1.0e-4))
                    dir_f = (-mag * desired) * fn
                    if wp.isfinite(dir_f[0]) and wp.isfinite(dir_f[1]) and wp.isfinite(dir_f[2]):
                        for c_i in range(4):
                            wp.atomic_add(grad_out, ids[c_i], weights[c_i] * dir_f)

    if dist <= 1.0e-9 or dist >= radius:
        return
    normal = sep / dist
    _, load = contact_potential(dist, radius, stiffness)
    rel = wp.vec3(0.0)
    for c_i in range(4):
        rel += weights[c_i] * (current[ids[c_i]] - previous[ids[c_i]])
    _, slip_g = friction_work(rel, normal, mu * load, epsilon)
    force = slip_g - load * normal
    if not (wp.isfinite(force[0]) and wp.isfinite(force[1]) and wp.isfinite(force[2])):
        return
    for c_i in range(4):
        if ids[c_i] < nv_cloth:
            wp.atomic_add(grad_out, ids[c_i], weights[c_i] * force)


@wp.kernel
def pair_contact_ee_gradient(
    current: wp.array[wp.vec3],
    previous: wp.array[wp.vec3],
    edges: wp.array2d[wp.int32],
    edge_a: wp.array[wp.int32],
    edge_b: wp.array[wp.int32],
    pair_counts: wp.array[wp.int32],
    max_pairs: int,
    nv_cloth: int,
    ne_cloth: int,
    cloth_radius: float,
    cloth_k: float,
    cloth_friction: float,
    cross_radius: float,
    cross_k: float,
    body_friction: float,
    epsilon: float,
    edge_eps: float,
    grad_out: wp.array[wp.vec3],
):
    pair = wp.tid()
    count = wp.min(pair_counts[1], max_pairs)
    if pair >= count:
        return
    ea = int(edge_a[pair])
    eb = int(edge_b[pair])
    if eb < ne_cloth:
        radius, stiffness, mu = cloth_radius, cloth_k, cloth_friction
    else:
        radius, stiffness, mu = cross_radius, cross_k, body_friction
    if stiffness <= 0.0:
        return
    a0, a1 = edges[ea, 0], edges[ea, 1]
    b0, b1 = edges[eb, 0], edges[eb, 1]
    pa0, pa1, pb0, pb1 = current[a0], current[a1], current[b0], current[b1]
    st = wp.closest_point_edge_edge(pa0, pa1, pb0, pb1, edge_eps)
    s, t = st[0], st[1]
    sep = (pa0 + s * (pa1 - pa0)) - (pb0 + t * (pb1 - pb0))
    dist = wp.length(sep)
    if dist <= 1.0e-9 or dist >= radius:
        return
    normal = sep / dist
    _, load = contact_potential(dist, radius, stiffness)
    weights = wp.vec4(1.0 - s, s, t - 1.0, -t)
    ids = wp.vec4i(a0, a1, b0, b1)
    rel = wp.vec3(0.0)
    for c_i in range(4):
        rel += weights[c_i] * (current[ids[c_i]] - previous[ids[c_i]])
    _, slip_g = friction_work(rel, normal, mu * load, epsilon)
    force = slip_g - load * normal
    if not (wp.isfinite(force[0]) and wp.isfinite(force[1]) and wp.isfinite(force[2])):
        return
    for c_i in range(4):
        if ids[c_i] < nv_cloth:
            wp.atomic_add(grad_out, ids[c_i], weights[c_i] * force)


def build_mesh_edges_and_hinges(faces_np: np.ndarray):
    """Extract unique edges and consistently oriented dihedral hinges [opp_left, opp_right, u, v]."""
    faces_np = np.asarray(faces_np, dtype=np.int32)
    # Track directed edge orientation: for CCW triangle (a, b, c), edge (a->b) has c on its LEFT.
    directed: dict[tuple[int, int], tuple[int, int]] = {}
    undirected = set()
    for fi, (a, b, c) in enumerate(faces_np):
        a, b, c = int(a), int(b), int(c)
        for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            directed[(u, v)] = (fi, opp)
            undirected.add((u, v) if u < v else (v, u))
    edges = np.array(sorted(undirected), dtype=np.int32).reshape(-1, 2)
    hinges = []
    hinge_edge_map: dict[tuple[int, int], tuple[int, int]] = {}
    for u, v in edges:
        u, v = int(u), int(v)
        fwd = directed.get((u, v))
        rev = directed.get((v, u))
        if fwd is not None and rev is not None:
            idx = len(hinges)
            # opp_left = fwd[1] (left of u->v), opp_right = rev[1] (left of v->u, i.e., right of u->v)
            hinges.append((fwd[1], rev[1], u, v))
            hinge_edge_map[(u, v)] = (idx, 1)
            hinge_edge_map[(v, u)] = (idx, -1)
    hinges_arr = np.array(hinges, dtype=np.int32).reshape(-1, 4) if hinges else np.zeros((0, 4), dtype=np.int32)
    return edges, hinges_arr, hinge_edge_map


MAX_STITCH_GROUP = 64


def stitch_group_pairs(
    edges: list[tuple[int, int]] | np.ndarray,
    *,
    max_group: int = MAX_STITCH_GROUP,
) -> tuple[list[tuple[int, int]], dict]:
    """Find transitive stitch-group pairs (3+ vertices pulled to the same point across multiple seams).

    Uses Union-Find strictly over cross-seam / fastener stitch links (never interior mesh edges).
    Returns (extra_pairs, stats) where extra_pairs are sorted (i, j), i < j, not directly linked.
    """
    parent: dict[int, int] = {}

    def root(x: int) -> int:
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            nxt = parent[x]
            parent[x] = r
            x = nxt
        return r

    direct: set[tuple[int, int]] = set()
    for a_raw, b_raw in edges:
        a, b = int(a_raw), int(b_raw)
        if a == b:
            continue
        if a > b:
            a, b = b, a
        direct.add((a, b))
        if a not in parent:
            parent[a] = a
        if b not in parent:
            parent[b] = b
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[ra] = rb

    groups: dict[int, list[int]] = {}
    for x in parent:
        groups.setdefault(root(x), []).append(x)

    extra_pairs: list[tuple[int, int]] = []
    groups_3plus = 0
    largest = 0
    too_big = 0
    for g in groups.values():
        glen = len(g)
        if glen < 3:
            continue
        groups_3plus += 1
        if glen > largest:
            largest = glen
        if glen > max_group:
            too_big += 1
            continue
        g.sort()
        for i in range(glen):
            gi = g[i]
            for j in range(i + 1, glen):
                pair = (gi, g[j])
                if pair not in direct:
                    extra_pairs.append(pair)
    extra_pairs.sort()
    return extra_pairs, {
        "groups_3plus": groups_3plus,
        "pairs_added": len(extra_pairs),
        "largest": largest,
        "too_big": too_big,
    }


def _pairs_to_csr(rows: np.ndarray, cols: np.ndarray, n_rows: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Pack arbitrary integer (row, col) pairs into a deduplicated, row-sorted int32 CSR."""
    n_rows = int(n_rows)
    width = max(int(width), 1)
    if len(rows) == 0 or n_rows == 0:
        return np.zeros(n_rows + 1, dtype=np.int32), np.zeros(0, dtype=np.int32)
    r64 = np.asarray(rows, dtype=np.int64)
    c64 = np.asarray(cols, dtype=np.int64)
    keys = np.sort(r64 * width + c64)
    if len(keys) > 1:
        uniq = np.empty(len(keys), dtype=bool)
        uniq[0] = True
        uniq[1:] = keys[1:] != keys[:-1]
        keys = keys[uniq]
    out_rows = keys // width
    out_cols = (keys % width).astype(np.int32)
    ptr = np.zeros(n_rows + 1, dtype=np.int32)
    np.cumsum(np.bincount(out_rows, minlength=n_rows), out=ptr[1:])
    return ptr, out_cols


def _join_pairs(
    a_row: np.ndarray,
    a_val: np.ndarray,
    b_row: np.ndarray,
    b_val: np.ndarray,
    n_mid: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized relational join: for every (r, x) in A and (x, y) in B -> (r, y)."""
    if len(a_row) == 0 or len(b_row) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    order = np.argsort(b_row, kind="stable")
    b_row_s = b_row[order]
    b_val_s = b_val[order]
    cnt = np.bincount(b_row_s, minlength=n_mid)
    start = np.zeros(n_mid + 1, dtype=np.int64)
    np.cumsum(cnt, out=start[1:])
    rep = cnt[a_val]
    tot = int(rep.sum())
    if tot == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    own = np.repeat(a_row, rep)
    base = np.repeat(start[a_val], rep)
    offsets = np.cumsum(rep) - rep
    step = np.arange(tot, dtype=np.int64) - np.repeat(offsets, rep)
    return own, b_val_s[base + step]


def symmetrize_edge_csr(
    ee_ptr: np.ndarray,
    ee_idx: np.ndarray,
    num_edges: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Ensure edge-edge exclusion CSR is strictly symmetric (eb in row[ea] <=> ea in row[eb]).

    Returns (sym_ptr, sym_idx, added_entries).
    """
    ne = int(num_edges)
    if ne == 0 or len(ee_idx) == 0:
        return np.zeros(ne + 1, dtype=np.int32), np.zeros(0, dtype=np.int32), 0
    counts = np.diff(ee_ptr.astype(np.int64))
    rows = np.repeat(np.arange(ne, dtype=np.int64), counts)
    cols = ee_idx.astype(np.int64)
    keep = rows != cols
    rows, cols = rows[keep], cols[keep]
    before = len(rows)
    all_r = np.concatenate([rows, cols])
    all_c = np.concatenate([cols, rows])
    sym_ptr, sym_idx = _pairs_to_csr(all_r, all_c, ne, ne)
    added = int(len(sym_idx) - before)
    return sym_ptr, sym_idx, max(0, added)


def build_contact_exclusion_csr_with_stats(
    faces_np: np.ndarray,
    edges_np: np.ndarray,
    num_verts: int,
    station_a_idx: np.ndarray,
    station_a_w: np.ndarray,
    station_b_idx: np.ndarray,
    station_b_w: np.ndarray,
    extra_links: list[tuple[int, int]] | None = None,
    rings: int = 1,
    transitive_stitches: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Vectorized CSR exclusion builder with transitive stitch groups & symmetric EE filter.

    Returns (vt_ptr, vt_idx, ee_ptr, ee_idx, stats).
    """
    nv = int(num_verts)
    faces = np.asarray(faces_np, dtype=np.int64).reshape(-1, 3)
    edges = np.asarray(edges_np, dtype=np.int64).reshape(-1, 2)
    nf = len(faces)
    ne = len(edges)

    # 1. Collect cross-seam & construction stitch links.
    #    - direct_links: all weighted station vertex cross-pairs (used for 1-hop adjacency exclusion).
    #    - group_links: point-coincident dominant vertex pairs per station (plus construction extra_links),
    #      so interpolated 2-vertex seam stations NEVER chain along the length of a seam into one giant group,
    #      while 3-way / 4-way T/X seam junctions accurately form small 3-6 vertex transitive groups.
    direct_links: list[tuple[int, int]] = []
    group_links: list[tuple[int, int]] = []
    if len(station_a_idx) > 0:
        sa_i = np.asarray(station_a_idx, dtype=np.int64)
        sa_w = np.asarray(station_a_w, dtype=np.float64)
        sb_i = np.asarray(station_b_idx, dtype=np.int64)
        sb_w = np.asarray(station_b_w, dtype=np.float64)
        ka = sa_i.shape[1]
        kb = sb_i.shape[1]
        for ia in range(ka):
            ma = sa_w[:, ia] > 1e-6
            va = sa_i[:, ia]
            for ib in range(kb):
                m = ma & (sb_w[:, ib] > 1e-6)
                vb = sb_i[:, ib]
                diff = m & (va != vb)
                if np.any(diff):
                    for u, v in zip(va[diff].tolist(), vb[diff].tolist()):
                        direct_links.append((u, v))
        # Dominant vertex per station side for transitive Union-Find grouping (no along-seam chaining!)
        dom_a = sa_i[np.arange(len(sa_i)), np.argmax(sa_w, axis=1)]
        dom_b = sb_i[np.arange(len(sb_i)), np.argmax(sb_w, axis=1)]
        dom_diff = dom_a != dom_b
        if np.any(dom_diff):
            for u, v in zip(dom_a[dom_diff].tolist(), dom_b[dom_diff].tolist()):
                group_links.append((u, v))

    if extra_links:
        for va, vb in extra_links:
            ua, ub = int(va), int(vb)
            if 0 <= ua < nv and 0 <= ub < nv and ua != ub:
                direct_links.append((ua, ub))
                group_links.append((ua, ub))

    group_stats = {"groups_3plus": 0, "pairs_added": 0, "largest": 0, "too_big": 0}
    transitive_pairs: list[tuple[int, int]] = []
    if transitive_stitches and group_links:
        transitive_pairs, group_stats = stitch_group_pairs(group_links, max_group=MAX_STITCH_GROUP)

    # 2. Build vectorized 1-hop adjacency (mesh edges + direct stitch links + transitive stitch groups)
    adj_u_parts = []
    adj_v_parts = []
    if ne > 0:
        adj_u_parts.append(edges[:, 0])
        adj_v_parts.append(edges[:, 1])
    if direct_links:
        sl_arr = np.asarray(direct_links, dtype=np.int64).reshape(-1, 2)
        adj_u_parts.append(sl_arr[:, 0])
        adj_v_parts.append(sl_arr[:, 1])
    if transitive_pairs:
        tp_arr = np.asarray(transitive_pairs, dtype=np.int64).reshape(-1, 2)
        adj_u_parts.append(tp_arr[:, 0])
        adj_v_parts.append(tp_arr[:, 1])

    self_ids = np.arange(nv, dtype=np.int64)
    if adj_u_parts:
        eu = np.concatenate(adj_u_parts)
        ev = np.concatenate(adj_v_parts)
        adj_r = np.concatenate([eu, ev, self_ids])
        adj_c = np.concatenate([ev, eu, self_ids])
    else:
        adj_r = self_ids
        adj_c = self_ids

    # Deduplicate 1-ring adjacency
    adj_ptr, adj_col_i32 = _pairs_to_csr(adj_r, adj_c, nv, max(nv, 1))
    adj_row = np.repeat(self_ids, np.diff(adj_ptr.astype(np.int64)))
    adj_col = adj_col_i32.astype(np.int64)

    # Expand n-ring neighborhood (default rings=1)
    near_row = adj_row
    near_col = adj_col
    for _ in range(max(1, int(rings)) - 1):
        nr, nc = _join_pairs(near_row, near_col, adj_row, adj_col, nv)
        n_ptr, n_col_i32 = _pairs_to_csr(nr, nc, nv, max(nv, 1))
        near_row = np.repeat(self_ids, np.diff(n_ptr.astype(np.int64)))
        near_col = n_col_i32.astype(np.int64)

    # 3. Vectorized VT exclusion CSR: (v -> near u) join (u -> incident face f)
    if nf > 0 and nv > 0:
        fv = faces.ravel()
        ff = np.repeat(np.arange(nf, dtype=np.int64), 3)
        vt_r, vt_c = _join_pairs(near_row, near_col, fv, ff, nv)
        vt_ptr, vt_idx = _pairs_to_csr(vt_r, vt_c, nv, nf)
    else:
        vt_ptr = np.zeros(nv + 1, dtype=np.int32)
        vt_idx = np.zeros(0, dtype=np.int32)

    # 4. Vectorized EE exclusion CSR: (ei -> endpoints u,v) join (u -> near w) join (w -> incident edge ej)
    if ne > 0 and nv > 0:
        ev_v = edges.ravel()
        ev_e = np.repeat(np.arange(ne, dtype=np.int64), 2)
        e_near_e, e_near_w = _join_pairs(ev_e, ev_v, near_row, near_col, nv)
        # Deduplicate (edge, near_vertex) before joining with vertex->edge to keep peak memory small
        en_ptr, en_w_i32 = _pairs_to_csr(e_near_e, e_near_w, ne, nv)
        en_e = np.repeat(np.arange(ne, dtype=np.int64), np.diff(en_ptr.astype(np.int64)))
        en_w = en_w_i32.astype(np.int64)
        ee_r, ee_c = _join_pairs(en_e, en_w, ev_v, ev_e, nv)
        keep_ee = ee_r != ee_c
        ee_ptr_raw, ee_idx_raw = _pairs_to_csr(ee_r[keep_ee], ee_c[keep_ee], ne, ne)
        ee_ptr, ee_idx, sym_added = symmetrize_edge_csr(ee_ptr_raw, ee_idx_raw, ne)
    else:
        ee_ptr = np.zeros(ne + 1, dtype=np.int32)
        ee_idx = np.zeros(0, dtype=np.int32)
        sym_added = 0

    stats = {
        **group_stats,
        "vt_entries": int(len(vt_idx)),
        "ee_entries": int(len(ee_idx)),
        "ee_sym_added": int(sym_added),
    }
    return vt_ptr, vt_idx, ee_ptr, ee_idx, stats


def build_contact_exclusion_csr(
    faces_np: np.ndarray,
    edges_np: np.ndarray,
    num_verts: int,
    station_a_idx: np.ndarray,
    station_a_w: np.ndarray,
    station_b_idx: np.ndarray,
    station_b_w: np.ndarray,
    extra_links: list[tuple[int, int]] | None = None,
    rings: int = 1,
):
    """Build sorted CSR exclusion tables for cloth VT/EE self-contact around rings, seams, darts, pleats & zippers."""
    vt_ptr, vt_idx, ee_ptr, ee_idx, _ = build_contact_exclusion_csr_with_stats(
        faces_np,
        edges_np,
        num_verts,
        station_a_idx,
        station_a_w,
        station_b_idx,
        station_b_w,
        extra_links=extra_links,
        rings=rings,
        transitive_stitches=True,
    )
    return vt_ptr, vt_idx, ee_ptr, ee_idx
