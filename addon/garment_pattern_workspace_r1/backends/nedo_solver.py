"""Unified Pure-Warp NeDO + BodyDAT + Full-Construction Garment Solver for Blender r2.

Supports:
- 3 quality/speed presets: 'interactive', 'fine', 'motion'
- CUDA Graph captured 113K-param Tensor-Core pure-Warp neural optimizer
- Per-piece anisotropic warp/weft/shear membrane + signed rest-angle bending
- All 6 construction features via construction_json (darts, pleats, creases, fasteners, zippers, layer_order)
- Static & moving-avatar joint BodyDAT penetration-free truncation
- Area-weighted force-limited live 3D mouse grab brush & dynamic pin release
"""
from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from . import compiler_paths as _compiler_paths
    from .fabric_data import coefficients, hysteresis_parameters
    from .nedo_collision import (
        build_contact_exclusion_csr_with_stats,
        build_face_edge_aabbs,
        build_mesh_edges_and_hinges,
        contact_potential,
        dat_apply_truncation,
        dat_build_prim_bounds,
        dat_ee_truncate,
        dat_init_projection,
        dat_vt_truncate,
        detect_ee_pairs_bvh,
        detect_vt_pairs_bvh,
        friction_work,
        pair_contact_ee_gradient,
        pair_contact_vt_gradient,
        query_body_planes_kernel,
    )
    from .nedo_construction import (
        construction_links_gradient_kernel,
        parse_construction,
        seam_fold_gradient_kernel,
    )
    from .nedo_network import WarpLearnedOptimizer
    from .nedo_weights import DEFAULT_CHECKPOINT
    from .sew_first import GarmentHold, PieceSewing
else:
    import compiler_paths as _compiler_paths
    from fabric_data import coefficients, hysteresis_parameters
    from nedo_collision import (
        build_contact_exclusion_csr_with_stats,
        build_face_edge_aabbs,
        build_mesh_edges_and_hinges,
        contact_potential,
        dat_apply_truncation,
        dat_build_prim_bounds,
        dat_ee_truncate,
        dat_init_projection,
        dat_vt_truncate,
        detect_ee_pairs_bvh,
        detect_vt_pairs_bvh,
        friction_work,
        pair_contact_ee_gradient,
        pair_contact_vt_gradient,
        query_body_planes_kernel,
    )
    from nedo_construction import (
        construction_links_gradient_kernel,
        parse_construction,
        seam_fold_gradient_kernel,
    )
    from nedo_network import WarpLearnedOptimizer
    from nedo_weights import DEFAULT_CHECKPOINT
    from sew_first import GarmentHold, PieceSewing

_compiler_paths.apply()
import warp as wp

wp.set_module_options({"enable_backward": False})

_PI = wp.constant(3.141592653589793)
_TWO_PI = wp.constant(6.283185307179586)
_COMP_BAND = wp.constant(0.03)

PRESETS = {
    "interactive": dict(substeps=4, iterations=4, body_every_iter=False, query_radius=0.0075),
    "fine": dict(substeps=8, iterations=6, body_every_iter=False, query_radius=0.0065),
    "motion": dict(substeps=8, iterations=10, body_every_iter=True, query_radius=0.011),
}


def z_up_to_y_up(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32)
    out = np.empty_like(pts)
    out[..., 0] = pts[..., 0]
    out[..., 1] = pts[..., 2]
    out[..., 2] = -pts[..., 1]
    return np.ascontiguousarray(out)


def y_up_to_z_up(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32)
    out = np.empty_like(pts)
    out[..., 0] = pts[..., 0]
    out[..., 1] = -pts[..., 2]
    out[..., 2] = pts[..., 1]
    return np.ascontiguousarray(out)


def vec3_z_to_y(v) -> tuple[float, float, float]:
    return (float(v[0]), float(v[2]), float(-v[1]))


@wp.kernel
def _blend_body_radii_kernel(
    base_radii: wp.array[float],
    layered_radii: wp.array[float],
    layer_alpha: float,
    out_radii: wp.array[float],
):
    """Smoothly blend between coarse layered clearance radii and true physical zero-layer body radii."""
    i = wp.tid()
    b = base_radii[i]
    out_radii[i] = b + layer_alpha * (layered_radii[i] - b)


@wp.kernel
def _predict_step_kernel(
    pos: wp.array[wp.vec3],
    vel: wp.array[wp.vec3],
    prev_vel: wp.array[wp.vec3],
    pinned: wp.array[wp.int32],
    v_narrow: wp.array[wp.int32],
    v_grav_mask: wp.array[float],
    body_pts: wp.array[wp.vec3],
    body_mot: wp.array[wp.vec3],
    body_radii: wp.array[float],
    moving_body: int,
    vel_scale: float,
    dt: float,
    gravity_step: float,
    inertial_out: wp.array[wp.vec3],
    target_out: wp.array[wp.vec3],
):
    i = wp.tid()
    if pinned[i] != 0:
        p = pos[i]
        inertial_out[i] = p
        target_out[i] = p
        return
    p = pos[i]
    v = vel[i]
    inert = p + vel_scale * v
    if moving_body != 0 and body_pts.shape[0] > 0:
        bm = body_mot[i]
        bm_len = wp.length(bm)
        if bm_len > 0.0005:
            dist = wp.length(p - body_pts[i])
            rad = body_radii[i]
            band = 0.032 if v_narrow[i] != 0 else 0.024
            if dist < rad + band:
                # Full co-moving carry right next to the limb (prevents fast wrists from overtaking tight cuffs)
                if dist <= rad + 0.006:
                    w = 0.96 if v_narrow[i] != 0 else 0.90
                else:
                    prox = wp.clamp(1.0 - (dist - (rad + 0.006)) / wp.max(band - 0.006, 0.005), 0.0, 1.0)
                    w = (0.94 if v_narrow[i] != 0 else 0.84) * prox
                inert = p + (1.0 - w) * (vel_scale * v) + w * bm
    inertial_out[i] = inert
    g_step = gravity_step * v_grav_mask[i]
    dy = wp.clamp((prev_vel[i][1] - v[1]) * dt, 0.0, g_step)
    target_out[i] = wp.vec3(inert[0], inert[1] - dy, inert[2])


@wp.kernel
def _update_avatar_pins_kernel(
    pin_mode: wp.array[wp.int32],
    pin_bface: wp.array[wp.int32],
    pin_bbary: wp.array[wp.vec3],
    pin_boffset: wp.array[float],
    body_pos: wp.array[wp.vec3],
    body_faces: wp.array2d[wp.int32],
    pin_target_out: wp.array[wp.vec3],
):
    i = wp.tid()
    if pin_mode[i] != 2:
        return
    bf = pin_bface[i]
    if bf < 0:
        return
    b0 = body_pos[body_faces[bf, 0]]
    b1 = body_pos[body_faces[bf, 1]]
    b2 = body_pos[body_faces[bf, 2]]
    bw = pin_bbary[i]
    base = bw[0] * b0 + bw[1] * b1 + bw[2] * b2
    n_raw = wp.cross(b1 - b0, b2 - b0)
    n_len = wp.length(n_raw)
    if n_len > 1.0e-8:
        base = base + (pin_boffset[i] / n_len) * n_raw
    pin_target_out[i] = base


@wp.kernel
def _pressure_gradient_kernel(
    x: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    face_pressure: wp.array[float],
    face_sign: wp.array[float],
    grad_out: wp.array[wp.vec3],
):
    """Apply uniform internal/outward pressure (Pa) along each triangle's outward normal."""
    f = wp.tid()
    p = face_pressure[f]
    if wp.abs(p) <= 1.0e-6:
        return
    i, j, k = faces[f, 0], faces[f, 1], faces[f, 2]
    xa, xb, xc = x[i], x[j], x[k]
    area_vec = 0.5 * face_sign[f] * wp.cross(xb - xa, xc - xa)
    # Outward force per vertex = (p * area_vec) / 3; energy gradient = -force
    g = (-p / 3.0) * area_vec
    if wp.isfinite(g[0]) and wp.isfinite(g[1]) and wp.isfinite(g[2]):
        wp.atomic_add(grad_out, i, g)
        wp.atomic_add(grad_out, j, g)
        wp.atomic_add(grad_out, k, g)


@wp.kernel
def _select_prestep_dat_kernel(
    pos: wp.array[wp.vec3],
    init_target: wp.array[wp.vec3],
    dat_out: wp.array[wp.vec3],
    body_pts: wp.array[wp.vec3],
    body_mot: wp.array[wp.vec3],
    body_radii: wp.array[float],
    cand_out: wp.array[wp.vec3],
):
    """Preserve untruncated co-moving carry on fast-moving limbs (wrists/sleeves) while keeping
    cloth-only DAT anti-tunneling active on free-hanging multi-layer torso/skirt/pleat cloth."""
    i = wp.tid()
    if body_pts.shape[0] > 0:
        if wp.length(body_mot[i]) > 0.0012 and wp.length(pos[i] - body_pts[i]) < body_radii[i] + 0.036:
            cand_out[i] = init_target[i]
            return
    cand_out[i] = dat_out[i]


@wp.kernel
def _safe_body_pushout_kernel(
    cand: wp.array[wp.vec3],
    pinned: wp.array[wp.int32],
    body_pts: wp.array[wp.vec3],
    body_nrm: wp.array[wp.vec3],
    body_radii: wp.array[float],
    extra_pad_m: float,
    max_push_m: float,
    deep_band_m: float,
):
    """Conservatively project any non-pinned cloth vertex caught behind a body triangle back onto exterior surface."""
    i = wp.tid()
    if pinned[i] != 0 or body_pts.shape[0] == 0:
        return
    n = body_nrm[i]
    n_len = wp.length(n)
    if n_len < 1.0e-6:
        return
    p = cand[i]
    bp = body_pts[i]
    if wp.length(p - bp) > 0.036:
        return
    rad = body_radii[i] + extra_pad_m
    gap = wp.dot(p - bp, n)
    if gap < rad and gap > -deep_band_m:
        push_dist = wp.min(rad - gap, max_push_m)
        cand[i] = p + push_dist * n


@wp.kernel
def _clamp_seam_accum_kernel(
    x: wp.array[wp.vec3],
    mass: wp.array[float],
    pinned: wp.array[wp.int32],
    st_a_idx: wp.array2d[wp.int32],
    st_a_w: wp.array2d[float],
    st_b_idx: wp.array2d[wp.int32],
    st_b_w: wp.array2d[float],
    max_gap_m: float,
    corr_out: wp.array[wp.vec3],
    cnt_out: wp.array[float],
):
    """Jacobi mass-weighted PBD clamp preventing closed seam stations from tearing beyond max_gap_m."""
    row = wp.tid()
    if row >= st_a_idx.shape[0]:
        return
    a0, a1 = st_a_idx[row, 0], st_a_idx[row, 1]
    wa0, wa1 = st_a_w[row, 0], st_a_w[row, 1]
    b0, b1 = st_b_idx[row, 0], st_b_idx[row, 1]
    wb0, wb1 = st_b_w[row, 0], st_b_w[row, 1]
    pa = wa0 * x[a0] + wa1 * x[a1]
    pb = wb0 * x[b0] + wb1 * x[b1]
    diff = pa - pb
    gap = wp.length(diff)
    if gap <= max_gap_m or gap <= 1.0e-8:
        return
    ima0 = 0.0 if pinned[a0] != 0 else 1.0 / wp.max(mass[a0], 1.0e-6)
    ima1 = 0.0 if pinned[a1] != 0 else 1.0 / wp.max(mass[a1], 1.0e-6)
    imb0 = 0.0 if pinned[b0] != 0 else 1.0 / wp.max(mass[b0], 1.0e-6)
    imb1 = 0.0 if pinned[b1] != 0 else 1.0 / wp.max(mass[b1], 1.0e-6)
    denom = wa0 * wa0 * ima0 + wa1 * wa1 * ima1 + wb0 * wb0 * imb0 + wb1 * wb1 * imb1
    if denom <= 1.0e-12:
        return
    corr_len = wp.min((gap - max_gap_m) * 0.92, 0.016)
    dvec = (corr_len / (gap * denom)) * diff
    if wa0 > 1.0e-6 and ima0 > 0.0:
        wp.atomic_add(corr_out, a0, (-wa0 * ima0) * dvec)
        wp.atomic_add(cnt_out, a0, wa0)
    if wa1 > 1.0e-6 and ima1 > 0.0:
        wp.atomic_add(corr_out, a1, (-wa1 * ima1) * dvec)
        wp.atomic_add(cnt_out, a1, wa1)
    if wb0 > 1.0e-6 and imb0 > 0.0:
        wp.atomic_add(corr_out, b0, (wb0 * imb0) * dvec)
        wp.atomic_add(cnt_out, b0, wb0)
    if wb1 > 1.0e-6 and imb1 > 0.0:
        wp.atomic_add(corr_out, b1, (wb1 * imb1) * dvec)
        wp.atomic_add(cnt_out, b1, wb1)


@wp.kernel
def _clamp_seam_apply_kernel(
    cand: wp.array[wp.vec3],
    pinned: wp.array[wp.int32],
    corr: wp.array[wp.vec3],
    cnt: wp.array[float],
):
    i = wp.tid()
    c = cnt[i]
    if pinned[i] == 0 and c > 0.0:
        d = corr[i] / wp.max(c, 1.0)
        if wp.isfinite(d[0]) and wp.isfinite(d[1]) and wp.isfinite(d[2]):
            dlen = wp.length(d)
            if dlen > 0.0045:
                d = d * (0.0045 / dlen)
            cand[i] = cand[i] + d


@wp.kernel
def _lerp_body_kernel(
    b0: wp.array[wp.vec3],
    b1: wp.array[wp.vec3],
    alpha: float,
    out: wp.array[wp.vec3],
):
    i = wp.tid()
    out[i] = b0[i] + alpha * (b1[i] - b0[i])


@wp.kernel
def _vertex_gradient_kernel(
    x: wp.array[wp.vec3],
    inertial: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    mass: wp.array[float],
    pinned: wp.array[wp.int32],
    v_grav_mask: wp.array[float],
    dt: float,
    gravity: float,
    body_pts: wp.array[wp.vec3],
    body_mot: wp.array[wp.vec3],
    body_nrm: wp.array[wp.vec3],
    body_radii: wp.array[float],
    v_body_k: wp.array[float],
    friction: float,
    epsilon: float,
    ground_y: float,
    use_ground: int,
    moving_body: int,
    grad_out: wp.array[wp.vec3],
):
    i = wp.tid()
    if pinned[i] != 0:
        grad_out[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    inv_dt2 = 1.0 / (dt * dt)
    total = mass[i] * (x[i] - inertial[i]) * inv_dt2
    total = wp.vec3(total[0], total[1] + gravity * v_grav_mask[i] * mass[i], total[2])
    bk = v_body_k[i]
    if body_pts.shape[0] > 0 and bk > 0.0:
        n = body_nrm[i]
        rad = body_radii[i]
        gap = wp.dot(x[i] - body_pts[i], n)
        _, load = contact_potential(gap, rad, bk)
        if load > 0.0:
            total -= load * n
            rel = x[i] - current[i] - body_mot[i]
            _, slip_g = friction_work(rel, n, friction * load, epsilon)
            total += slip_g
    if use_ground != 0:
        g_gap = x[i][1] - ground_y
        _, g_load = contact_potential(g_gap, 0.004, bk)
        if g_load > 0.0:
            total = wp.vec3(total[0], total[1] - g_load, total[2])
    grad_out[i] = total


@wp.func
def _normal_deriv(normal: wp.vec3, length: float, gradient: wp.vec3) -> wp.vec3:
    return (gradient - normal * wp.dot(normal, gradient)) / length


@wp.func
def _wrap_pi(a: float) -> float:
    if a > _PI:
        a = a - _TWO_PI
    elif a < -_PI:
        a = a + _TWO_PI
    return a


@wp.func
def _comp_soften(length_val: float, comp_ratio: float) -> float:
    """Smooth C1 Baraff-Witkin compression softening below unit stretch (1.0)."""
    if length_val >= 1.0 or comp_ratio >= 0.999:
        return 1.0
    t = wp.clamp((length_val - (1.0 - _COMP_BAND)) / _COMP_BAND, 0.0, 1.0)
    s = t * t * (3.0 - 2.0 * t)
    return comp_ratio + (1.0 - comp_ratio) * s


@wp.kernel
def _elasticity_gradient_kernel(
    x: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    dm_inv: wp.array3d[float],
    area: wp.array[float],
    face_mem: wp.array[wp.vec3],
    face_comp_ratio: wp.array[float],
    hinges: wp.array2d[wp.int32],
    bend_weight: wp.array[float],
    rest_angle: wp.array[float],
    hinge_stuck: wp.array[float],
    hinge_yield: wp.array[float],
    hinge_hyst_w: wp.array[float],
    hinge_hyst_active: wp.array[float],
    hyst_global_scale: float,
    grad_out: wp.array[wp.vec3],
):
    idx = wp.tid()
    if idx < faces.shape[0]:
        i, j, k = faces[idx, 0], faces[idx, 1], faces[idx, 2]
        a = x[j] - x[i]
        b = x[k] - x[i]
        dm00 = dm_inv[idx, 0, 0]
        dm10 = dm_inv[idx, 1, 0]
        dm01 = dm_inv[idx, 0, 1]
        dm11 = dm_inv[idx, 1, 1]
        f0 = a * dm00 + b * dm10
        f1 = a * dm01 + b * dm11
        ar = area[idx]
        m = face_mem[idx]
        cr = face_comp_ratio[idx]
        l0 = wp.max(wp.length(f0), 1.0e-8)
        l1 = wp.max(wp.length(f1), 1.0e-8)
        kw = m[0] * _comp_soften(l0, cr)
        kf = m[1] * _comp_soften(l1, cr)
        ks = m[2]
        dot01 = wp.dot(f0, f1)
        p0 = ar * (kw * (l0 - 1.0) * (f0 / l0) + ks * dot01 * f1)
        p1 = ar * (kf * (l1 - 1.0) * (f1 / l1) + ks * dot01 * f0)
        g1 = p0 * dm00 + p1 * dm01
        g2 = p0 * dm10 + p1 * dm11
        wp.atomic_add(grad_out, i, -g1 - g2)
        wp.atomic_add(grad_out, j, g1)
        wp.atomic_add(grad_out, k, g2)

    if idx < hinges.shape[0]:
        h0, h1, h2, h3 = hinges[idx, 0], hinges[idx, 1], hinges[idx, 2], hinges[idx, 3]
        x0, x1, x2, x3 = x[h0], x[h1], x[h2], x[h3]
        va, vb, vc, vd = x2 - x0, x3 - x0, x3 - x1, x2 - x1
        first, second, edge = wp.cross(va, vb), wp.cross(vc, vd), x3 - x2
        al, bl, el = wp.length(first), wp.length(second), wp.length(edge)
        if al >= 1.0e-6 and bl >= 1.0e-6 and el >= 1.0e-6:
            n1, n2, tan = first / al, second / bl, edge / el
            cr_n = wp.cross(n1, n2)
            cos_a, sin_a = wp.dot(n1, n2), wp.dot(tan, cr_n)
            theta = wp.atan2(sin_a, cos_a)
            ang = theta - rest_angle[idx]
            moment = bend_weight[idx] * ang
            h_act = hinge_hyst_active[idx] * hyst_global_scale
            if h_act > 0.0:
                hw = hinge_hyst_w[idx]
                if hw > 0.0:
                    y_lim = hinge_yield[idx]
                    d_h = _wrap_pi(theta - hinge_stuck[idx])
                    moment += hw * h_act * wp.clamp(d_h, -y_lim, y_lim)
            scale = moment / wp.max(cos_a * cos_a + sin_a * sin_a, 1.0e-12)
            dc, ds = -sin_a * scale, cos_a * scale
            g1 = _normal_deriv(n1, al, dc * n2 + ds * wp.cross(n2, tan))
            g2 = _normal_deriv(n2, bl, dc * n1 + ds * wp.cross(tan, n1))
            ge = _normal_deriv(tan, el, ds * cr_n)
            ga, gb, gc, gd = wp.cross(vb, g1), wp.cross(g1, va), wp.cross(vd, g2), wp.cross(g2, vc)
            wp.atomic_add(grad_out, h0, -ga - gb)
            wp.atomic_add(grad_out, h1, -gc - gd)
            wp.atomic_add(grad_out, h2, ga + gd - ge)
            wp.atomic_add(grad_out, h3, gb + gc + ge)


@wp.kernel
def _update_bend_hysteresis_kernel(
    x: wp.array[wp.vec3],
    hinges: wp.array2d[wp.int32],
    hinge_yield: wp.array[float],
    hinge_hyst_active: wp.array[float],
    hinge_stuck: wp.array[float],
):
    """Post-substep 1D Coulomb dry-friction slip update for KES bending hysteresis."""
    idx = wp.tid()
    h0, h1, h2, h3 = hinges[idx, 0], hinges[idx, 1], hinges[idx, 2], hinges[idx, 3]
    x0, x1, x2, x3 = x[h0], x[h1], x[h2], x[h3]
    first = wp.cross(x2 - x0, x3 - x0)
    second = wp.cross(x3 - x1, x2 - x1)
    edge = x3 - x2
    al, bl, el = wp.length(first), wp.length(second), wp.length(edge)
    if al < 1.0e-6 or bl < 1.0e-6 or el < 1.0e-6:
        return
    n1, n2, tan = first / al, second / bl, edge / el
    theta = wp.atan2(wp.dot(tan, wp.cross(n1, n2)), wp.dot(n1, n2))
    if hinge_hyst_active[idx] <= 0.0:
        hinge_stuck[idx] = theta
        return
    y_lim = hinge_yield[idx]
    d = _wrap_pi(theta - hinge_stuck[idx])
    if d > y_lim:
        hinge_stuck[idx] = _wrap_pi(theta - y_lim)
    elif d < -y_lim:
        hinge_stuck[idx] = _wrap_pi(theta + y_lim)


@wp.kernel
def _stitch_and_pin_gradient_kernel(
    x: wp.array[wp.vec3],
    st_a_idx: wp.array2d[wp.int32],
    st_a_w: wp.array2d[float],
    st_b_idx: wp.array2d[wp.int32],
    st_b_w: wp.array2d[float],
    st_offsets: wp.array[wp.vec3],
    st_stage: wp.array[wp.int32],
    st_k_arr: wp.array[float],
    assembly_progress: float,
    offset_scale: float,
    stitch_ramp_scale: float,
    seam_cap_m: float,
    pin_idx: wp.array2d[wp.int32],
    pin_w: wp.array2d[float],
    pin_target: wp.array[wp.vec3],
    pin_k_arr: wp.array[float],
    grad_out: wp.array[wp.vec3],
):
    row = wp.tid()
    if row < st_a_idx.shape[0] and stitch_ramp_scale > 0.0:
        stg = st_stage[row]
        base_k = st_k_arr[row] * stitch_ramp_scale
        stage_k = base_k
        off_s = offset_scale
        if stg > 0:
            start_p = wp.min(0.22 * float(stg), 0.78)
            if assembly_progress < start_p:
                stage_k = 0.0
            else:
                local_p = wp.clamp((assembly_progress - start_p) / wp.max(1.0 - start_p, 0.15), 0.0, 1.0)
                smooth_p = local_p * local_p * (3.0 - 2.0 * local_p)
                off_s = 1.0 - smooth_p
                stage_k = base_k * (0.45 + 0.55 * smooth_p)
        if stage_k > 0.0:
            a0, a1 = st_a_idx[row, 0], st_a_idx[row, 1]
            wa0, wa1 = st_a_w[row, 0], st_a_w[row, 1]
            b0, b1 = st_b_idx[row, 0], st_b_idx[row, 1]
            wb0, wb1 = st_b_w[row, 0], st_b_w[row, 1]
            pa = wa0 * x[a0] + wa1 * x[a1]
            pb = wb0 * x[b0] + wb1 * x[b1]
            gap = (pa - pb) - off_s * st_offsets[row]
            if seam_cap_m > 0.0:
                glen = wp.length(gap)
                if glen > seam_cap_m and glen > 1.0e-8:
                    gap = gap * (seam_cap_m / glen)
            f = stage_k * gap
            if wa0 != 0.0:
                wp.atomic_add(grad_out, a0, wa0 * f)
            if wa1 != 0.0:
                wp.atomic_add(grad_out, a1, wa1 * f)
            if wb0 != 0.0:
                wp.atomic_add(grad_out, b0, -wb0 * f)
            if wb1 != 0.0:
                wp.atomic_add(grad_out, b1, -wb1 * f)

    if row < pin_idx.shape[0]:
        pk = pin_k_arr[row]
        if pk > 0.0:
            p0, p1, p2 = pin_idx[row, 0], pin_idx[row, 1], pin_idx[row, 2]
            w0, w1, w2 = pin_w[row, 0], pin_w[row, 1], pin_w[row, 2]
            pp = w0 * x[p0] + w1 * x[p1] + w2 * x[p2]
            f = pk * (pp - pin_target[row])
            if w0 != 0.0:
                wp.atomic_add(grad_out, p0, w0 * f)
            if w1 != 0.0:
                wp.atomic_add(grad_out, p1, w1 * f)
            if w2 != 0.0:
                wp.atomic_add(grad_out, p2, w2 * f)


@wp.kernel
def _area_grip_init_kernel(
    count: wp.array[wp.int32],
    nodes: wp.array[wp.int32],
    weights: wp.array[float],
    q: wp.array[wp.vec3],
    disp: wp.vec3,
    handle: wp.array[wp.vec3],
    goal: wp.array[wp.vec3],
):
    c = wp.vec3(0.0)
    for i in range(count[0]):
        c += weights[i] * q[nodes[i]]
    handle[0] = c
    goal[0] = c + disp


@wp.kernel
def _area_grip_move_kernel(handle: wp.array[wp.vec3], goal: wp.array[wp.vec3], dt: float):
    delta = goal[0] - handle[0]
    handle[0] += delta * wp.min(1.0, 0.95 * dt / wp.max(wp.length(delta), 1.0e-12))


@wp.kernel
def _area_grip_gradient_kernel(
    count: wp.array[wp.int32],
    nodes: wp.array[wp.int32],
    weights: wp.array[float],
    handle: wp.array[wp.vec3],
    radius: wp.array[float],
    stiffness: float,
    x: wp.array[wp.vec3],
    grad_out: wp.array[wp.vec3],
):
    n = count[0]
    if n <= 0:
        return
    center = wp.vec3(0.0)
    for i in range(n):
        center += weights[i] * x[nodes[i]]
    err = center - handle[0]
    dist = wp.length(err)
    r = radius[0]
    if dist > r and dist > 1.0e-9:
        force = (stiffness * r / dist) * err
    else:
        force = stiffness * err
    for i in range(n):
        wp.atomic_add(grad_out, nodes[i], weights[i] * force)


@wp.kernel
def _pack_proposal_kernel(
    cloth_curr: wp.array[wp.vec3],
    cloth_upd: wp.array[wp.vec3],
    pinned: wp.array[wp.int32],
    body_target: wp.array[wp.vec3],
    nv_cloth: int,
    out_joint: wp.array[wp.vec3],
):
    i = wp.tid()
    if i < nv_cloth:
        if pinned[i] != 0:
            out_joint[i] = cloth_curr[i]
        else:
            out_joint[i] = cloth_curr[i] + cloth_upd[i]
    else:
        out_joint[i] = body_target[i - nv_cloth]


@wp.kernel
def _pack_current_kernel(
    cloth: wp.array[wp.vec3],
    body: wp.array[wp.vec3],
    nv_cloth: int,
    out_joint: wp.array[wp.vec3],
):
    i = wp.tid()
    if i < nv_cloth:
        out_joint[i] = cloth[i]
    else:
        out_joint[i] = body[i - nv_cloth]


@wp.kernel
def _unpack_and_history_kernel(
    joint_next: wp.array[wp.vec3],
    cloth_prev_cand: wp.array[wp.vec3],
    raw_grad: wp.array[wp.vec3],
    nv_cloth: int,
    cloth_next_out: wp.array[wp.vec3],
    body_next_out: wp.array[wp.vec3],
    last_grad_out: wp.array[wp.vec3],
    last_upd_out: wp.array[wp.vec3],
):
    i = wp.tid()
    if i < nv_cloth:
        p_new = joint_next[i]
        cloth_next_out[i] = p_new
        last_grad_out[i] = raw_grad[i]
        last_upd_out[i] = p_new - cloth_prev_cand[i]
    else:
        body_next_out[i - nv_cloth] = joint_next[i]


@wp.kernel
def _finish_substep_kernel(
    cand: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    vel: wp.array[wp.vec3],
    prev_vel: wp.array[wp.vec3],
    pinned: wp.array[wp.int32],
    v_narrow: wp.array[wp.int32],
    body_pts: wp.array[wp.vec3],
    body_mot: wp.array[wp.vec3],
    body_nrm: wp.array[wp.vec3],
    body_radii: wp.array[float],
    moving_body: int,
    inv_dt: float,
    max_speed: float,
):
    i = wp.tid()
    if pinned[i] != 0:
        prev_vel[i] = wp.vec3(0.0, 0.0, 0.0)
        vel[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    p_new = cand[i]
    v_old = vel[i]
    prev_vel[i] = v_old
    v_new = (p_new - pos[i]) * inv_dt
    if moving_body != 0 and body_pts.shape[0] > 0:
        rad = body_radii[i]
        if wp.length(p_new - body_pts[i]) < rad + 0.018:
            n = body_nrm[i]
            n_len = wp.length(n)
            v_body = body_mot[i] * inv_dt
            v_rel = v_new - v_body
            if n_len > 1.0e-6:
                rel_vn = wp.dot(v_rel, n)
                v_tan = v_rel - rel_vn * n
                # Remove inward slam velocity and strongly damp outward bounce on narrow cuffs/collars/slits
                if rel_vn < 0.0:
                    rel_vn = 0.0
                else:
                    bounce_keep = 0.25 if v_narrow[i] != 0 else 0.45
                    rel_vn = wp.min(rel_vn * bounce_keep, 0.65)
                if v_narrow[i] != 0:
                    v_tan = v_tan * 0.72
                v_rel = v_tan + rel_vn * n
            r_spd = wp.length(v_rel)
            rel_cap = 2.2 if v_narrow[i] != 0 else 2.8
            if r_spd > rel_cap and r_spd > 1.0e-8:
                v_rel = v_rel * (rel_cap / r_spd)
            v_new = v_body + v_rel
    spd = wp.length(v_new)
    if spd > max_speed and spd > 1.0e-8:
        v_new = v_new * (max_speed / spd)
    vel[i] = v_new
    pos[i] = p_new


def _compute_piece_outward_signs(
    x0_y: np.ndarray,
    tris: np.ndarray,
    piece_id: np.ndarray,
    n_pieces: int,
    has_body: bool,
    body_y: np.ndarray,
) -> np.ndarray:
    """Determine +1/-1 outward normal orientation sign per piece so layer priority & pressure always push outward."""
    signs = np.ones(n_pieces, dtype=np.float32)
    if len(tris) == 0:
        return signs
    face_p = piece_id[tris[:, 0]]
    p0 = x0_y[tris[:, 0]]
    p1 = x0_y[tris[:, 1]]
    p2 = x0_y[tris[:, 2]]
    centers = (p0 + p1 + p2) / 3.0
    normals = np.cross(p1 - p0, p2 - p0)
    nlen = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(nlen, 1e-12)
    ref_pts = body_y if (has_body and len(body_y) > 0) else x0_y
    ref_center = ref_pts.mean(axis=0)
    for pid in range(n_pieces):
        mask = face_p == pid
        if not np.any(mask):
            continue
        c_p = centers[mask]
        n_p = normals[mask]
        step = max(1, len(c_p) // 64)
        c_s = c_p[::step]
        n_s = n_p[::step]
        if has_body and len(body_y) > 0:
            # Nearest body vertex per sample centroid (fast broadcast on <=64 samples)
            b_step = max(1, len(body_y) // 1024)
            b_sub = body_y[::b_step]
            d2 = np.sum((c_s[:, None, :] - b_sub[None, :, :]) ** 2, axis=2)
            nearest = b_sub[np.argmin(d2, axis=1)]
            out_dir = c_s - nearest
        else:
            out_dir = c_s - ref_center[None, :]
        dots = np.sum(n_s * out_dir, axis=1)
        if float(np.median(dots)) < 0.0:
            signs[pid] = -1.0
    return signs


def _bind_avatar_pins(
    pin_target_y: np.ndarray,
    pin_mode: np.ndarray,
    body_y: np.ndarray,
    body_tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bind AVATAR-mode pins (mode==2) to nearest body triangle + barycentric coords + normal offset."""
    n = len(pin_target_y)
    bface = np.full(n, -1, dtype=np.int32)
    bbary = np.zeros((n, 3), dtype=np.float32)
    boff = np.zeros(n, dtype=np.float32)
    if n == 0 or len(body_tris) == 0 or not np.any(pin_mode == 2):
        return bface, bbary, boff
    centroids = body_y[body_tris].mean(axis=1)
    for idx in np.flatnonzero(pin_mode == 2):
        pt = pin_target_y[idx]
        d2 = np.sum((centroids - pt[None, :]) ** 2, axis=1)
        cand = np.argsort(d2)[:16]
        best_d2 = 1e18
        best_f = int(cand[0])
        best_w = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        best_off = 0.0
        for f in cand:
            a, b, c = body_y[body_tris[f]].astype(np.float64)
            ab, ac, ap = b - a, c - a, pt.astype(np.float64) - a
            n_raw = np.cross(ab, ac)
            n_len = float(np.linalg.norm(n_raw))
            if n_len < 1e-10:
                continue
            n_unit = n_raw / n_len
            off = float(np.dot(ap, n_unit))
            proj = pt.astype(np.float64) - off * n_unit
            # Barycentric coordinates clamped to triangle
            v0, v1, v2 = ab, ac, proj - a
            d00 = float(np.dot(v0, v0))
            d01 = float(np.dot(v0, v1))
            d11 = float(np.dot(v1, v1))
            d20 = float(np.dot(v2, v0))
            d21 = float(np.dot(v2, v1))
            denom = d00 * d11 - d01 * d01
            if abs(denom) < 1e-16:
                continue
            v = (d11 * d20 - d01 * d21) / denom
            w = (d00 * d21 - d01 * d20) / denom
            u = 1.0 - v - w
            bw = np.clip(np.array([u, v, w], dtype=np.float64), 0.0, 1.0)
            bw /= max(float(bw.sum()), 1e-12)
            cl = bw[0] * a + bw[1] * b + bw[2] * c
            dist2 = float(np.sum((pt.astype(np.float64) - cl) ** 2))
            if dist2 < best_d2:
                best_d2 = dist2
                best_f = int(f)
                best_w = bw
                best_off = float(np.dot(pt.astype(np.float64) - cl, n_unit))
        bface[idx] = best_f
        bbary[idx] = best_w.astype(np.float32)
        boff[idx] = float(best_off)
    return bface, bbary, boff


class PureWarpNeDOSolver:
    """Production pure-Warp NeDO + BodyDAT + Full-Construction garment solver."""

    def __init__(
        self,
        data: dict,
        material: dict,
        *,
        fps: float = 24.0,
        preset: str = "fine",
        substeps: int | None = None,
        iterations: int | None = None,
        enable_dat: bool = True,
        stitch_k: float = 120.0,
        pin_k: float = 280.0,
        body_k: float = 2000.0,
        cloth_radius: float = 0.0015,
        cloth_k: float = 1000.0,
        damping_rate: float = 1.5,
        assembly_seconds: float = 0.6,
        automatic_pin_release: bool = True,
        ground: bool = False,
        sew_first: bool = True,
        sew_gap_mm: float = 3.5,
        sew_max_frames: int = 72,
        enable_bend_hysteresis: bool = True,
        enable_compression_softening: bool = True,
        checkpoint_path: str | Path | None = None,
        device: str = "cuda:0",
    ):
        wp.init()
        wp.set_device(device)
        self.device = device
        self.fps = float(fps)
        self.preset_name = preset if preset in PRESETS else "fine"
        cfg = PRESETS[self.preset_name]
        self.substeps = int(substeps if substeps is not None else cfg["substeps"])
        self.iterations = int(iterations if iterations is not None else cfg["iterations"])
        self.body_every_iter = bool(cfg["body_every_iter"])
        self.base_query_radius = float(cfg["query_radius"])
        self.query_radius = min(self.base_query_radius, 0.0065)
        self.dt = 1.0 / (self.fps * self.substeps)
        self.enable_dat = bool(enable_dat)
        self.sew_first_enabled = bool(sew_first)
        self.sew_gap_mm = float(sew_gap_mm)
        self.sew_max_frames = max(1, int(sew_max_frames))
        self.enable_bend_hysteresis = bool(enable_bend_hysteresis)
        self.enable_compression_softening = bool(enable_compression_softening)
        self.stitch_k_full = float(stitch_k)
        self.pin_k_full = float(pin_k)
        self.body_k = float(body_k)
        self.cloth_radius = float(cloth_radius)
        self.cloth_k = float(cloth_k)
        self.dat_gamma = 0.85
        self.dat_radius = 0.5 * self.dat_gamma * self.query_radius
        self.damping_rate = float(damping_rate)
        self.assembly_seconds = float(assembly_seconds)
        self.automatic_pin_release = bool(automatic_pin_release)
        self.use_ground = 1 if ground else 0
        self.friction = 0.4
        self.cloth_friction = 0.4
        self.friction_eps = 0.01
        self.edge_eps = 1.0e-5
        self.frame = 0
        self.last_compute_s = 0.0
        self.last_readback_s = 0.0

        # Convert coordinates Z-up -> Y-up for exact pretrained checkpoint alignment
        x0_y = z_up_to_y_up(data["x0_m"])
        has_body = "body_x_m" in data and len(data["body_x_m"]) > 0
        body_y = z_up_to_y_up(data["body_x_m"]) if has_body else np.zeros((0, 3), dtype=np.float32)
        body_tris = np.asarray(data["body_tri"], dtype=np.int32).copy() if has_body else np.zeros((0, 3), dtype=np.int32)
        tris = np.asarray(data["tri"], dtype=np.int32).copy()
        rest_xy = np.asarray(data["rest_xy_m"], dtype=np.float64)
        grain = np.asarray(data["grain_xy"], dtype=np.float64)
        piece_id = np.asarray(data["piece_id"], dtype=np.int32)

        # Grain-aligned 2D rest chart (col 0 = warp, col 1 = weft) + optional warp/weft shrinkage
        gnorm = np.linalg.norm(grain, axis=1, keepdims=True)
        grain = grain / np.maximum(gnorm, 1e-12)
        g_v = grain[piece_id]
        t_v = np.column_stack((-g_v[:, 1], g_v[:, 0]))
        warp_c = (rest_xy * g_v).sum(axis=1)
        weft_c = (rest_xy * t_v).sum(axis=1)
        n_pieces = len(data["piece_names"])
        self.piece_names = [str(x) for x in data["piece_names"].tolist()]
        self.piece_id_np = piece_id.copy()
        if "piece_shrink_xy" in data and len(data["piece_shrink_xy"]) == n_pieces:
            shrink = np.asarray(data["piece_shrink_xy"], dtype=np.float64)
            warp_c = warp_c * shrink[piece_id, 0]
            weft_c = weft_c * shrink[piece_id, 1]
        chart = np.column_stack((warp_c, weft_c))

        a, b, c = chart[tris].transpose(1, 0, 2)
        area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        flip = area2 < 0
        tris[flip] = tris[flip][:, [0, 2, 1]]
        a, b, c = chart[tris].transpose(1, 0, 2)
        area2 = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        face_area = (0.5 * area2).astype(np.float32)
        dm = np.stack([b - a, c - a], axis=-1)
        dm_inv = np.linalg.inv(dm).astype(np.float32)

        densities, membrane, bend = coefficients(data, material)
        piece_yield_rad, piece_hyst_ratio, piece_comp_ratio = hysteresis_parameters(data, material)
        face_pieces = piece_id[tris[:, 0]]
        nv = len(x0_y)
        self.nv = nv
        self.nf = len(tris)

        # Per-face bonding & strengthen modifiers (whole piece + localized non-split zones + strengthen)
        if "face_bond_mem_scale" in data and len(data["face_bond_mem_scale"]) == self.nf:
            f_bond_mem = np.asarray(data["face_bond_mem_scale"], dtype=np.float32)
        else:
            f_bond_mem = np.ones(self.nf, dtype=np.float32)
        if "face_bond_bend_scale" in data and len(data["face_bond_bend_scale"]) == self.nf:
            f_bond_bend = np.asarray(data["face_bond_bend_scale"], dtype=np.float32)
        else:
            f_bond_bend = np.ones(self.nf, dtype=np.float32)
        if "face_bond_mass_add" in data and len(data["face_bond_mass_add"]) == self.nf:
            f_bond_mass = np.asarray(data["face_bond_mass_add"], dtype=np.float32)
        else:
            f_bond_mass = np.zeros(self.nf, dtype=np.float32)

        # Per-piece outward orientation sign (immune to flipped winding; drives directed layering & pressure)
        piece_signs = _compute_piece_outward_signs(x0_y, tris, piece_id, n_pieces, has_body, body_y)
        vertex_outward_sign = piece_signs[piece_id].astype(np.float32)
        face_outward_sign = piece_signs[face_pieces].astype(np.float32)

        # Per-piece internal pressure (Pa)
        if "piece_pressure_pa" in data and len(data["piece_pressure_pa"]) == n_pieces:
            piece_pressure = np.asarray(data["piece_pressure_pa"], dtype=np.float32)
        else:
            piece_pressure = np.zeros(n_pieces, dtype=np.float32)
        face_pressure = piece_pressure[face_pieces].astype(np.float32)
        self.has_pressure = bool(np.any(np.abs(face_pressure) > 1e-6))

        # Per-piece frozen mask (Style3D Freeze: locks vertices as rigid immovable collision obstacles)
        if "piece_frozen" in data and len(data["piece_frozen"]) == n_pieces:
            piece_frozen = np.asarray(data["piece_frozen"], dtype=np.int32)
        else:
            piece_frozen = np.zeros(n_pieces, dtype=np.int32)
        self.n_pieces = n_pieces
        self.user_frozen_pieces_np = (piece_frozen != 0).astype(bool)
        pinned_hard = piece_frozen[piece_id].astype(np.int32)
        self.user_pinned_np = pinned_hard.copy()
        self.hold_mask_np = np.zeros(nv, dtype=np.int32)
        self.pinned_hard_np = pinned_hard.copy()

        # Area per vertex for AreaGrip brush weighting
        self.chart_np = rest_xy.copy()
        self.vert_area_np = np.zeros(nv, dtype=np.float64)
        for corner in range(3):
            np.add.at(self.vert_area_np, tris[:, corner], face_area.astype(np.float64) / 3.0)
        vmass = np.zeros(nv, dtype=np.float64)
        face_density = densities[face_pieces] + f_bond_mass.astype(np.float64)
        tri_m = face_area.astype(np.float64) * face_density / 3.0
        for corner in range(3):
            np.add.at(vmass, tris[:, corner], tri_m)
        vmass = np.maximum(vmass, 1e-6).astype(np.float32)

        # Edges & consistently oriented dihedral hinges
        cloth_edges, hinges, hinge_edge_map = build_mesh_edges_and_hinges(tris)
        self.ne = len(cloth_edges)
        self.nh = len(hinges)

        # Parse full construction features (darts, pleats, creases, fasteners, zippers, tacks, edge craft, seam folds, layers)
        base_body_rad = max(float(data.get("body_clearance_m", 0.002)), 0.0025)
        self.base_body_radius = base_body_rad
        cplan = parse_construction(
            data, hinge_edge_map, self.nh, base_body_radius=base_body_rad,
        )
        self.construction_summary = dict(cplan.summary)
        self.construction_summary["frozen_pieces"] = int(np.count_nonzero(piece_frozen))
        self.construction_summary["bonded_faces"] = int(np.count_nonzero(f_bond_bend > 1.05))
        self.construction_summary["pressure_pieces"] = int(np.count_nonzero(np.abs(piece_pressure) > 1e-6))
        self.n_links = len(cplan.link_idx)
        self.n_seam_folds = len(cplan.seam_fold_a)

        # Adaptive substep conditioning for fine lightweight & bonded/strengthened fabrics
        face_mem = (membrane[face_pieces] * f_bond_mem[:, None]).astype(np.float32)
        mem_peak = np.maximum(face_mem[:, 0], np.maximum(face_mem[:, 1], face_mem[:, 2]))
        max_auto_substeps = 12 if self.preset_name == "motion" else 8
        if substeps is None and nv > 0:
            base_inv_dt2 = (self.fps * self.substeps) ** 2
            base_face_inert = np.minimum.reduce([
                vmass[tris[:, 0]], vmass[tris[:, 1]], vmass[tris[:, 2]]
            ]) * base_inv_dt2
            p90_ratio = float(np.percentile(mem_peak / np.maximum(base_face_inert, 1e-8), 90))
            if p90_ratio > 520.0:
                scale = math.sqrt(p90_ratio / 480.0)
                self.substeps = min(max_auto_substeps, max(self.substeps, int(math.ceil(self.substeps * scale))))
                self.dt = 1.0 / (self.fps * self.substeps)

        inv_dt2 = 1.0 / (self.dt * self.dt)
        v_inert = vmass * inv_dt2  # (nv,) inertial Hessian diagonal m/dt^2
        face_inert = np.minimum.reduce([v_inert[tris[:, 0]], v_inert[tris[:, 1]], v_inert[tris[:, 2]]])
        # Stability-proportional capping: scales strictly with inertial diagonal m/dt^2
        mem_cap = np.maximum(face_inert * 1100.0, 2.0)
        mem_scale = np.minimum(1.0, mem_cap / np.maximum(mem_peak, 1e-8)).astype(np.float32)
        face_mem = (face_mem * mem_scale[:, None]).astype(np.float32)

        # Per-face C1 compression softening ratio (bonded/stiffened faces stay crisp >= 0.78)
        if self.enable_compression_softening and self.nf > 0:
            raw_comp = piece_comp_ratio[face_pieces].astype(np.float32)
            stiff_mask = f_bond_mem > 1.25
            face_comp_ratio = np.where(stiff_mask, np.maximum(raw_comp, 0.78), raw_comp).astype(np.float32)
        else:
            face_comp_ratio = np.ones(self.nf, dtype=np.float32)

        if self.nh > 0:
            h_len = np.linalg.norm(chart[hinges[:, 3]] - chart[hinges[:, 2]], axis=1).astype(np.float32)
            h_pieces = piece_id[hinges[:, 2]]
            self.hinge_pieces_np = h_pieces.astype(np.int32)
            # Map per-face bonding/strengthen bend scale onto hinges via vertex average
            v_bend_acc = np.zeros(nv, dtype=np.float32)
            v_bend_cnt = np.zeros(nv, dtype=np.float32)
            for corner in range(3):
                np.add.at(v_bend_acc, tris[:, corner], f_bond_bend)
                np.add.at(v_bend_cnt, tris[:, corner], 1.0)
            v_bond_bend = v_bend_acc / np.maximum(v_bend_cnt, 1.0)
            h_bond_scale = 0.5 * (v_bond_bend[hinges[:, 2]] + v_bond_bend[hinges[:, 3]])
            h_ke = (0.5 * (bend[h_pieces, 0] + bend[h_pieces, 1])).astype(np.float32)
            raw_bend_w = (h_ke * h_len * cplan.hinge_bend_scale * h_bond_scale).astype(np.float32)
            h_inert = np.minimum(v_inert[hinges[:, 0]], v_inert[hinges[:, 1]])
            is_creased = (np.abs(cplan.hinge_rest_angle) > 1e-3).astype(np.float32)
            is_stiffened = (h_bond_scale > 1.2).astype(np.float32)
            cap_mult = 0.85 + 1.35 * is_creased + 0.95 * is_stiffened
            bend_cap = (cap_mult * h_inert * (h_len * h_len)).astype(np.float32)
            bend_w = np.minimum(raw_bend_w, np.maximum(bend_cap, 1e-6)).astype(np.float32)
            rest_ang = cplan.hinge_rest_angle.astype(np.float32)
            # Strengthen current-drape invariant: hardened pieces lock bending around their CURRENT 3D draped
            # dihedral angles (never spring back flat!) unless an explicit crease/pleat rest angle is set.
            if "piece_strengthened" in data and len(data["piece_strengthened"]) == n_pieces:
                p_str = np.asarray(data["piece_strengthened"], dtype=np.int32)
                h_str_mask = (p_str[h_pieces] != 0) & (is_creased < 0.5)
                if np.any(h_str_mask):
                    hs = hinges[h_str_mask]
                    va = x0_y[hs[:, 2]] - x0_y[hs[:, 0]]
                    vb = x0_y[hs[:, 3]] - x0_y[hs[:, 0]]
                    vc = x0_y[hs[:, 3]] - x0_y[hs[:, 1]]
                    vd = x0_y[hs[:, 2]] - x0_y[hs[:, 1]]
                    n1 = np.cross(va, vb)
                    n2 = np.cross(vc, vd)
                    ed = x0_y[hs[:, 3]] - x0_y[hs[:, 2]]
                    l1 = np.linalg.norm(n1, axis=1, keepdims=True)
                    l2 = np.linalg.norm(n2, axis=1, keepdims=True)
                    le = np.linalg.norm(ed, axis=1, keepdims=True)
                    ok_h = (l1[:, 0] > 1e-6) & (l2[:, 0] > 1e-6) & (le[:, 0] > 1e-6)
                    if np.any(ok_h):
                        u1 = n1[ok_h] / l1[ok_h]
                        u2 = n2[ok_h] / l2[ok_h]
                        te = ed[ok_h] / le[ok_h]
                        sin_h = np.sum(te * np.cross(u1, u2), axis=1)
                        cos_h = np.sum(u1 * u2, axis=1)
                        cur_theta = np.arctan2(sin_h, cos_h).astype(np.float32)
                        idx_ok = np.flatnonzero(h_str_mask)[ok_h]
                        rest_ang[idx_ok] = cur_theta
            # KES bending hysteresis: bounded dry-friction torque capped safely within stability envelope
            if self.enable_bend_hysteresis:
                h_yield = piece_yield_rad[h_pieces].astype(np.float32)
                raw_hyst_w = (bend_w * piece_hyst_ratio[h_pieces]).astype(np.float32)
                # Suppress hysteresis on explicitly pressed/creased pleats so crisp rest angle dominates
                raw_hyst_w = np.where(is_creased > 0.5, raw_hyst_w * 0.25, raw_hyst_w)
                hyst_cap = (0.45 * h_inert * (h_len * h_len)).astype(np.float32)
                h_hyst_w = np.minimum(raw_hyst_w, np.maximum(hyst_cap, 1e-7)).astype(np.float32)
            else:
                h_yield = np.full(self.nh, 0.10, dtype=np.float32)
                h_hyst_w = np.zeros(self.nh, dtype=np.float32)
            h_stuck = rest_ang.copy()
            h_hyst_active = np.ones(self.nh, dtype=np.float32) if self.enable_bend_hysteresis else np.zeros(self.nh, dtype=np.float32)
        else:
            self.hinge_pieces_np = np.zeros(0, dtype=np.int32)
            bend_w = np.zeros(0, dtype=np.float32)
            rest_ang = np.zeros(0, dtype=np.float32)
            h_yield = np.zeros(0, dtype=np.float32)
            h_hyst_w = np.zeros(0, dtype=np.float32)
            h_stuck = np.zeros(0, dtype=np.float32)
            h_hyst_active = np.zeros(0, dtype=np.float32)

        med_inert = float(np.median(v_inert)) if nv else 1.0
        # Per-piece median inertia preserves full boundary/corner stiffness on uniform meshes while
        # scaling mixed-density (e.g. 5-7 mm collar/pleat <-> 10 mm body) seams, tacks & contacts to the finer piece!
        piece_med_inert = np.full(n_pieces, med_inert, dtype=np.float32)
        if nv > 0:
            for pi in range(n_pieces):
                pm = piece_id == pi
                if np.any(pm):
                    piece_med_inert[pi] = float(np.median(v_inert[pm]))
        contact_inert = float(min(med_inert, float(np.min(piece_med_inert)) * 1.35)) if n_pieces > 0 else med_inert
        self.stitch_k_full = float(min(max(self.stitch_k_full, 480.0), max(med_inert * 420.0, 24.0)))
        self.cloth_k = float(min(self.cloth_k, max(contact_inert * 420.0, 24.0)))
        self.body_k = float(min(self.body_k, max(contact_inert * 950.0, 60.0)))
        v_body_k_np = (
            np.minimum(max(self.body_k, 60.0), np.maximum(piece_med_inert[piece_id] * 950.0, 60.0)).astype(np.float32)
            if nv else np.zeros(0, dtype=np.float32)
        )
        self.has_layers = bool(cplan.summary.get("layers", 0) > 0 or np.any(cplan.piece_layers > 0))
        self.layer_k = float(min(180.0, max(contact_inert * 75.0, 10.0))) if self.has_layers else 0.0
        self.layer_gap = 0.0022
        self.layer_decay_substeps = 10
        self._layer_decay_counter = 0
        self.current_layer_alpha = 1.0 if self.has_layers else 0.0
        self._applied_layer_alpha = self.current_layer_alpha
        self._saw_fine_frame = False
        self._saw_moving_frame = False
        self._all_moving_frames_zero_layer = True
        if len(cplan.link_k):
            la_p = piece_id[cplan.link_idx[:, 0]]
            lb_p = piece_id[cplan.link_idx[:, 3]]
            link_inert = np.minimum(piece_med_inert[la_p], piece_med_inert[lb_p])
            cplan.link_k = np.minimum(cplan.link_k * 1.25, np.maximum(link_inert * 360.0, 20.0)).astype(np.float32)
        if len(cplan.seam_fold_w):
            cplan.seam_fold_w = np.minimum(cplan.seam_fold_w, max(contact_inert * 0.00025, 0.004)).astype(np.float32)

        # Sewing stations + per-station stage & per-station mixed-density piece-inertia stiffness (P0-5)
        st_a_idx = np.asarray(data["station_a_idx"], dtype=np.int32)
        st_a_w = np.asarray(data["station_a_w"], dtype=np.float32)
        st_b_idx = np.asarray(data["station_b_idx"], dtype=np.int32)
        st_b_w = np.asarray(data["station_b_w"], dtype=np.float32)
        st_stage = (
            np.asarray(data["station_stage"], dtype=np.int32)
            if "station_stage" in data and len(data["station_stage"]) == len(st_a_idx)
            else np.zeros(len(st_a_idx), dtype=np.int32)
        )
        if len(st_a_idx) > 0 and nv > 0:
            st_p_inert = np.minimum(
                piece_med_inert[piece_id[st_a_idx[:, 0]]],
                piece_med_inert[piece_id[st_b_idx[:, 0]]],
            )
            st_k_np = np.minimum(self.stitch_k_full, np.maximum(st_p_inert * 420.0, 24.0)).astype(np.float32)
        else:
            st_k_np = np.zeros(len(st_a_idx), dtype=np.float32)
        pa0 = (st_a_w[:, :, None] * x0_y[st_a_idx]).sum(axis=1) if len(st_a_idx) else np.zeros((0, 3), dtype=np.float32)
        pb0 = (st_b_w[:, :, None] * x0_y[st_b_idx]).sum(axis=1) if len(st_b_idx) else np.zeros((0, 3), dtype=np.float32)
        st_offsets = np.ascontiguousarray(pa0 - pb0, dtype=np.float32)
        self.n_st = len(st_a_idx)

        # Narrow-tube / open-boundary / seam-adjacent vertex mask (P0-3 cuffs, sleeve slits, armholes, collars)
        v_narrow_np = np.zeros(nv, dtype=np.int32)
        if nv > 0:
            for u, v in cloth_edges:
                ui, vi = int(u), int(v)
                if (ui, vi) not in hinge_edge_map and (vi, ui) not in hinge_edge_map:
                    v_narrow_np[ui] = 1
                    v_narrow_np[vi] = 1
            if len(st_a_idx) > 0:
                v_narrow_np[st_a_idx.ravel()] = 1
                v_narrow_np[st_b_idx.ravel()] = 1

        # Initial offsets for construction links (darts, pleat tacks, fasteners, zippers, tacks, edge craft)
        if self.n_links > 0:
            link_off = np.zeros((self.n_links, 3), dtype=np.float32)
            for c_i in range(6):
                link_off += cplan.link_w[:, c_i : c_i + 1] * x0_y[cplan.link_idx[:, c_i]]
        else:
            link_off = np.zeros((0, 3), dtype=np.float32)

        # Pins: 0=TEMP (auto-released), 1=PERMANENT (world locked), 2=AVATAR (follows moving body skin!)
        pin_idx = np.asarray(data["pin_idx"], dtype=np.int32) if "pin_idx" in data else np.zeros((0, 3), dtype=np.int32)
        pin_w = np.asarray(data["pin_w"], dtype=np.float32) if "pin_w" in data else np.zeros((0, 3), dtype=np.float32)
        pin_target = z_up_to_y_up(data["pin_target_m"]) if len(pin_idx) else np.zeros((0, 3), dtype=np.float32)
        self.pin_names = [str(x) for x in data["pin_names"].tolist()] if "pin_names" in data else []
        self.n_pins = len(pin_idx)
        self.pin_mode_np = (
            np.asarray(data["pin_mode"], dtype=np.int32)
            if "pin_mode" in data and len(data["pin_mode"]) == self.n_pins
            else np.zeros(self.n_pins, dtype=np.int32)
        )
        self.pin_k_np = np.full(self.n_pins, self.pin_k_full, dtype=np.float32)
        self._pins_auto_released = False
        self.has_avatar_pins = bool(has_body and np.any(self.pin_mode_np == 2))
        pin_bface, pin_bbary, pin_boff = _bind_avatar_pins(pin_target, self.pin_mode_np, body_y, body_tris)

        # Stitch + dart + pleat + zipper self-contact exclusion CSR (vectorized, transitive Union-Find, symmetric EE)
        vt_ptr, vt_idx, ee_ptr, ee_idx, excl_stats = build_contact_exclusion_csr_with_stats(
            tris, cloth_edges, nv, st_a_idx, st_a_w, st_b_idx, st_b_w,
            extra_links=cplan.extra_exclusion_links, rings=1, transitive_stitches=True,
        )
        self.exclusion_stats = dict(excl_stats)
        self.construction_summary["stitch_groups"] = dict(excl_stats)
        self.construction_summary["bend_hysteresis"] = bool(self.enable_bend_hysteresis)
        self.construction_summary["compression_softening"] = bool(self.enable_compression_softening)

        # sew_first (zero-gravity sewing) + GarmentHold (auto-freeze dressed pieces on single-piece refit)
        self.piece_sewing: PieceSewing | None = None
        self.garment_hold: GarmentHold | None = None
        self._sew_first_active = bool(self.sew_first_enabled and self.n_st > 0 and self.assembly_seconds > 0.0)
        self._sew_grace_frames = 2
        self._sew_grav_ramp_frames = 8
        self._sew_started_open = False
        self._piece_sewn_frame_np = np.full(n_pieces, -100, dtype=np.int64)
        self._v_grav_mask_np = np.ones(nv, dtype=np.float32)
        if self._sew_first_active:
            self.piece_sewing = PieceSewing(
                piece_id,
                n_pieces,
                station_a_idx=st_a_idx,
                station_a_w=st_a_w,
                station_b_idx=st_b_idx,
                station_b_w=st_b_w,
                station_stage=st_stage,
                gap_mm=self.sew_gap_mm,
                max_frames=self.sew_max_frames,
                stall_frames=16,
                stall_mm=0.5,
            )
            self.garment_hold = GarmentHold(nv, stall_frames=20, stall_mm=0.5)
            # Initial frame-0 classification (distinguishes already-dressed refit vs fresh from-scratch)
            self.piece_sewing.step(0, x0_y)
            floating0 = self.piece_sewing.floating()
            self._sew_started_open = bool(np.any(floating0))
            if self._sew_started_open:
                self._piece_sewn_frame_np = np.where(floating0, -1, -100).astype(np.int64)
                self._v_grav_mask_np = np.where(floating0[piece_id], 0.0, 1.0).astype(np.float32)
                if self.nh > 0:
                    h_hyst_active = np.where(
                        floating0[self.hinge_pieces_np], 0.0, h_hyst_active
                    ).astype(np.float32)
                hold_res = self.garment_hold.update(
                    0, floating0, self.user_frozen_pieces_np, piece_id, self.piece_sewing.last_widest_mm
                )
                if hold_res is not None:
                    _, on_mask, _ = hold_res
                    self.hold_mask_np = on_mask.astype(np.int32)
                    self.pinned_hard_np = np.bitwise_or(self.user_pinned_np, self.hold_mask_np).astype(np.int32)
                    pinned_hard = self.pinned_hard_np.copy()
            else:
                self._sew_first_active = False
        self.construction_summary["sew_first"] = (
            self.piece_sewing.summary() if self.piece_sewing is not None else {"mode": "disabled", "all_sewn": True}
        )

        # Joint (cloth + body) topology for BodyDAT
        body_edges = build_mesh_edges_and_hinges(body_tris)[0] if has_body else np.zeros((0, 2), dtype=np.int32)
        self.nbv = len(body_y)
        self.nbf = len(body_tris)
        self.nbe = len(body_edges)
        self.ntotal_v = nv + self.nbv
        joint_faces = np.vstack([tris, body_tris + nv]).astype(np.int32) if has_body else tris.copy()
        joint_edges = np.vstack([cloth_edges, body_edges + nv]).astype(np.int32) if has_body else cloth_edges.copy()
        self.ntotal_f = len(joint_faces)
        self.ntotal_e = len(joint_edges)
        self.ground_y = float(body_y[:, 1].min()) if has_body else 0.0

        # Upload static arrays
        self.faces_wp = wp.array(tris, dtype=wp.int32, device=device)
        self.dm_inv_wp = wp.array(dm_inv, dtype=float, device=device)
        self.area_wp = wp.array(face_area, dtype=float, device=device)
        self.mass_wp = wp.array(vmass, dtype=float, device=device)
        self.face_mem_wp = wp.array(face_mem, dtype=wp.vec3, device=device)
        self.face_comp_ratio_wp = wp.array(face_comp_ratio, dtype=float, device=device)
        self.hinges_wp = wp.array(hinges, dtype=wp.int32, device=device)
        self.bend_w_wp = wp.array(bend_w, dtype=float, device=device)
        self.rest_ang_wp = wp.array(rest_ang, dtype=float, device=device)
        self.hinge_stuck_wp = wp.array(h_stuck, dtype=float, device=device)
        self.hinge_yield_wp = wp.array(h_yield, dtype=float, device=device)
        self.hinge_hyst_w_wp = wp.array(h_hyst_w, dtype=float, device=device)
        self.hinge_hyst_active_wp = wp.array(h_hyst_active, dtype=float, device=device)
        self._hinge_hyst_active_np = h_hyst_active.copy()
        self.v_grav_mask_wp = wp.array(self._v_grav_mask_np, dtype=float, device=device)
        base_radii_np = np.full(nv, base_body_rad, dtype=np.float32)
        self.base_body_radii_wp = wp.array(base_radii_np, dtype=float, device=device)
        self.layered_body_radii_wp = wp.array(cplan.vertex_body_radius, dtype=float, device=device)
        self.body_radii_wp = wp.array(
            cplan.vertex_body_radius if self.has_layers else base_radii_np, dtype=float, device=device
        )
        self.v_body_k_wp = wp.array(v_body_k_np, dtype=float, device=device)
        self.v_narrow_wp = wp.array(v_narrow_np, dtype=wp.int32, device=device)
        self.vertex_layer_wp = wp.array(cplan.vertex_layer, dtype=wp.int32, device=device)
        self.vertex_outward_sign_wp = wp.array(vertex_outward_sign, dtype=float, device=device)
        self.face_outward_sign_wp = wp.array(face_outward_sign, dtype=float, device=device)
        self.face_pressure_wp = wp.array(face_pressure, dtype=float, device=device)
        self.pinned_wp = wp.array(pinned_hard, dtype=wp.int32, device=device)
        self.max_layered_body_radius = float(cplan.vertex_body_radius.max()) if nv else base_body_rad
        self.max_body_radius = self.max_layered_body_radius if self.has_layers else base_body_rad

        self.st_a_idx_wp = wp.array(st_a_idx, dtype=wp.int32, device=device)
        self.st_a_w_wp = wp.array(st_a_w, dtype=float, device=device)
        self.st_b_idx_wp = wp.array(st_b_idx, dtype=wp.int32, device=device)
        self.st_b_w_wp = wp.array(st_b_w, dtype=float, device=device)
        self.st_offsets_wp = wp.array(st_offsets, dtype=wp.vec3, device=device)
        self.st_stage_wp = wp.array(st_stage, dtype=wp.int32, device=device)
        self.st_k_wp = wp.array(st_k_np, dtype=float, device=device)
        self.seam_clamp_corr_wp = wp.zeros(nv, dtype=wp.vec3, device=device)
        self.seam_clamp_cnt_wp = wp.zeros(nv, dtype=float, device=device)

        self.link_idx_wp = wp.array(cplan.link_idx, dtype=wp.int32, device=device)
        self.link_w_wp = wp.array(cplan.link_w, dtype=float, device=device)
        self.link_rest_wp = wp.array(cplan.link_rest, dtype=float, device=device)
        self.link_k_wp = wp.array(cplan.link_k, dtype=float, device=device)
        self.link_ramp_wp = wp.array(cplan.link_ramp, dtype=wp.int32, device=device)
        self.link_tensile_wp = wp.array(cplan.link_tensile_only, dtype=wp.int32, device=device)
        self.link_off_wp = wp.array(link_off, dtype=wp.vec3, device=device)

        self.seam_fold_a_wp = wp.array(cplan.seam_fold_a, dtype=wp.int32, device=device)
        self.seam_fold_b_wp = wp.array(cplan.seam_fold_b, dtype=wp.int32, device=device)
        self.seam_fold_rest_wp = wp.array(cplan.seam_fold_rest, dtype=float, device=device)
        self.seam_fold_w_wp = wp.array(cplan.seam_fold_w, dtype=float, device=device)

        self.pin_idx_wp = wp.array(pin_idx, dtype=wp.int32, device=device)
        self.pin_w_wp = wp.array(pin_w, dtype=float, device=device)
        self.pin_target_wp = wp.array(pin_target, dtype=wp.vec3, device=device)
        self.pin_k_wp = wp.array(self.pin_k_np, dtype=float, device=device)
        self.pin_mode_wp = wp.array(self.pin_mode_np, dtype=wp.int32, device=device)
        self.pin_bface_wp = wp.array(pin_bface, dtype=wp.int32, device=device)
        self.pin_bbary_wp = wp.array(pin_bbary, dtype=wp.vec3, device=device)
        self.pin_boff_wp = wp.array(pin_boff, dtype=float, device=device)

        self.vt_excl_ptr_wp = wp.array(vt_ptr, dtype=wp.int32, device=device)
        self.vt_excl_faces_wp = wp.array(vt_idx, dtype=wp.int32, device=device)
        self.ee_excl_ptr_wp = wp.array(ee_ptr, dtype=wp.int32, device=device)
        self.ee_excl_edges_wp = wp.array(ee_idx, dtype=wp.int32, device=device)

        self.joint_faces_wp = wp.array(joint_faces, dtype=wp.int32, device=device)
        self.joint_edges_wp = wp.array(joint_edges, dtype=wp.int32, device=device)

        # Body mesh & moving-avatar buffers
        self.has_body = has_body
        self.body_pos_wp = wp.array(body_y, dtype=wp.vec3, device=device)
        self.body_prev_wp = wp.array(body_y, dtype=wp.vec3, device=device)
        self.body_target_wp = wp.array(body_y, dtype=wp.vec3, device=device)
        self.body_frame_start_wp = wp.array(body_y, dtype=wp.vec3, device=device)
        self.body_frame_end_wp = wp.array(body_y, dtype=wp.vec3, device=device)
        self.body_faces_wp = wp.array(body_tris, dtype=wp.int32, device=device)
        if has_body:
            body_idx_wp = wp.array(body_tris.ravel(), dtype=wp.int32, device=device)
            self.body_mesh = wp.Mesh(points=self.body_pos_wp, indices=body_idx_wp)
            self.body_target_mesh = wp.Mesh(points=self.body_target_wp, indices=body_idx_wp)
            self.body_pts_wp = wp.zeros(nv, dtype=wp.vec3, device=device)
            self.body_mot_wp = wp.zeros(nv, dtype=wp.vec3, device=device)
            self.body_nrm_wp = wp.zeros(nv, dtype=wp.vec3, device=device)
        else:
            self.body_mesh = None
            self.body_target_mesh = None
            self.body_pts_wp = wp.zeros(0, dtype=wp.vec3, device=device)
            self.body_mot_wp = wp.zeros(0, dtype=wp.vec3, device=device)
            self.body_nrm_wp = wp.zeros(0, dtype=wp.vec3, device=device)

        # Dynamic cloth state
        self.pos_wp = wp.array(x0_y, dtype=wp.vec3, device=device)
        self.vel_wp = wp.zeros(nv, dtype=wp.vec3, device=device)
        self.prev_vel_wp = wp.zeros(nv, dtype=wp.vec3, device=device)
        self.inertial_wp = wp.zeros(nv, dtype=wp.vec3, device=device)
        self.init_target_wp = wp.zeros(nv, dtype=wp.vec3, device=device)
        self.cand_wp = wp.array(x0_y, dtype=wp.vec3, device=device)
        self.cand_next_wp = wp.zeros(nv, dtype=wp.vec3, device=device)
        self.grad_wp = wp.zeros(nv, dtype=wp.vec3, device=device)
        self.upd_wp = wp.zeros(nv, dtype=wp.vec3, device=device)

        # Live 3D mouse grab (AreaGrip) buffers + Ctrl+Alt pull-through & Ctrl+Shift length-preserving untangle brush
        self.grip_active = False
        self.grip_pull_through = False
        self.grip_untangle = False
        self._cloth_edges_np = cloth_edges.copy()
        self._rest_edge_len_np = (
            np.linalg.norm(chart[cloth_edges[:, 1]] - chart[cloth_edges[:, 0]], axis=1).astype(np.float32)
            if len(cloth_edges) else np.zeros(0, dtype=np.float32)
        )
        self.grip_count_wp = wp.zeros(1, dtype=wp.int32, device=device)
        self.grip_nodes_wp = wp.zeros(nv, dtype=wp.int32, device=device)
        self.grip_weights_wp = wp.zeros(nv, dtype=float, device=device)
        self.grip_radius_wp = wp.zeros(1, dtype=float, device=device)
        self.grip_handle_wp = wp.zeros(1, dtype=wp.vec3, device=device)
        self.grip_goal_wp = wp.zeros(1, dtype=wp.vec3, device=device)
        self.grip_stiffness = 140.0

        # Joint & DAT buffers
        joint_init = np.vstack([x0_y, body_y]).astype(np.float32) if has_body else x0_y.copy()
        self.joint_curr_wp = wp.array(joint_init, dtype=wp.vec3, device=device)
        self.joint_prev_step_wp = wp.array(joint_init, dtype=wp.vec3, device=device)
        self.joint_ref_wp = wp.array(joint_init, dtype=wp.vec3, device=device)
        self.joint_prop_wp = wp.array(joint_init, dtype=wp.vec3, device=device)
        self.joint_out_wp = wp.array(joint_init, dtype=wp.vec3, device=device)

        self.dat_disp_wp = wp.zeros(self.ntotal_v, dtype=wp.vec3, device=device)
        self.dat_vbounds_wp = wp.zeros((self.ntotal_v, 2), dtype=wp.vec3, device=device)
        self.dat_fbounds_wp = wp.zeros((self.ntotal_f, 2), dtype=wp.vec3, device=device)
        self.dat_ebounds_wp = wp.zeros((self.ntotal_e, 2), dtype=wp.vec3, device=device)
        self.dat_frac_wp = wp.ones(self.ntotal_v, dtype=float, device=device)
        self.dat_refresh_wp = wp.zeros(2, dtype=wp.int32, device=device)

        # Pure-Warp BVH broadphase
        self.face_lo_wp = wp.zeros(self.ntotal_f, dtype=wp.vec3, device=device)
        self.face_hi_wp = wp.zeros(self.ntotal_f, dtype=wp.vec3, device=device)
        self.edge_lo_wp = wp.zeros(self.ntotal_e, dtype=wp.vec3, device=device)
        self.edge_hi_wp = wp.zeros(self.ntotal_e, dtype=wp.vec3, device=device)
        wp.launch(
            build_face_edge_aabbs,
            dim=max(self.ntotal_f, self.ntotal_e),
            inputs=[self.joint_curr_wp, self.joint_faces_wp, self.joint_edges_wp, 0.5 * self.query_radius,
                    self.face_lo_wp, self.face_hi_wp, self.edge_lo_wp, self.edge_hi_wp],
            device=device,
        )
        self.face_bvh = wp.Bvh(self.face_lo_wp, self.face_hi_wp)
        self.edge_bvh = wp.Bvh(self.edge_lo_wp, self.edge_hi_wp)

        self.max_vt_pairs = 500000
        self.max_ee_pairs = 700000
        self.vt_v_wp = wp.zeros(self.max_vt_pairs, dtype=wp.int32, device=device)
        self.vt_f_wp = wp.zeros(self.max_vt_pairs, dtype=wp.int32, device=device)
        self.ee_a_wp = wp.zeros(self.max_ee_pairs, dtype=wp.int32, device=device)
        self.ee_b_wp = wp.zeros(self.max_ee_pairs, dtype=wp.int32, device=device)
        self.pair_counts_wp = wp.zeros(2, dtype=wp.int32, device=device)
        self._has_pairs = False
        self._vt_n = 0
        self._ee_n = 0
        self.detection_count = 0
        self.overflow_warnings = 0

        # Neural optimizer + CUDA Graph capture (pinned_hard respects Style3D Freeze & GarmentHold dynamically!)
        self.optimizer = WarpLearnedOptimizer(
            cloth_edges, pinned_hard, checkpoint_path=checkpoint_path or DEFAULT_CHECKPOINT, device=device,
        )
        self.optimizer.capture_graph(self.grad_wp, self.upd_wp)

        # Safe initial start-state pushout: if arranged cloth starts inside a closed body mesh, gently push
        # penetrated non-frozen vertices back outside before BodyDAT locks them on the wrong side of the skin.
        self._initial_pushout_count = 0
        if has_body and self._sew_started_open and nv > 0:
            self._initial_body_pushout()
        self.construction_summary["initial_body_pushout"] = int(self._initial_pushout_count)

    def _initial_body_pushout(self):
        """Gently rescue non-frozen vertices arranged inside the avatar prior to step 1."""
        dev = self.device
        wp.launch(
            query_body_planes_kernel,
            dim=self.nv,
            inputs=[self.pos_wp, self.body_pos_wp, self.body_pos_wp, self.body_faces_wp,
                    self.body_mesh.id, 0.060, self.body_pts_wp, self.body_mot_wp, self.body_nrm_wp],
            device=dev,
        )
        pts = self.pos_wp.numpy()
        bpts = self.body_pts_wp.numpy()
        bnrm = self.body_nrm_wp.numpy()
        radii = self.body_radii_wp.numpy()
        free = self.pinned_hard_np == 0
        rel = pts - bpts
        nlen = np.linalg.norm(bnrm, axis=1)
        signed = np.sum(rel * bnrm, axis=1)
        near = np.linalg.norm(rel, axis=1) < 0.060
        pen = free & near & (nlen > 0.5) & (signed < radii + 0.0005) & (signed > -0.055)
        count = int(np.count_nonzero(pen))
        if count > 0:
            push = np.minimum((radii[pen] + 0.0012) - signed[pen], 0.058)
            pts[pen] = pts[pen] + push[:, None] * bnrm[pen]
            self.pos_wp.assign(pts)
            self.cand_wp.assign(pts)
            wp.launch(_pack_current_kernel, dim=self.ntotal_v, inputs=[self.pos_wp, self.body_pos_wp, self.nv, self.joint_curr_wp], device=dev)
            wp.copy(self.joint_prev_step_wp, self.joint_curr_wp)
            wp.copy(self.joint_ref_wp, self.joint_curr_wp)
            self._has_pairs = False
        self._initial_pushout_count = count

    def _sync_effective_pinned(self):
        eff = np.bitwise_or(self.user_pinned_np, self.hold_mask_np).astype(np.int32)
        if np.array_equal(eff, self.pinned_hard_np):
            return
        self.pinned_hard_np = eff
        self.pinned_wp.assign(eff)
        self.optimizer.set_pinned_mask(eff)
        self.optimizer.reset_history()

    @property
    def is_sewing_phase(self) -> bool:
        """True while sew_first still has floating pieces awaiting seam closure."""
        return bool(self._sew_first_active and self.piece_sewing is not None and not self.piece_sewing.all_sewn())

    def set_frozen_pieces(self, frozen_piece_names):
        """Dynamically freeze or unfreeze whole pattern pieces live during interactive GPU simulation."""
        frozen_set = set(frozen_piece_names or ())
        p_flags = np.asarray([1 if name in frozen_set else 0 for name in self.piece_names], dtype=np.int32)
        self.user_frozen_pieces_np = (p_flags != 0).astype(bool)
        mask = p_flags[self.piece_id_np].astype(np.int32)
        self.user_pinned_np = mask
        # Ensure GarmentHold never overlaps user-frozen pieces
        self.hold_mask_np = np.where(mask != 0, 0, self.hold_mask_np).astype(np.int32)
        self._sync_effective_pinned()
        self.construction_summary["frozen_pieces"] = int(np.count_nonzero(p_flags))

    def set_preset(self, preset: str):
        if preset not in PRESETS:
            return
        cfg = PRESETS[preset]
        self.preset_name = preset
        self.substeps = int(cfg["substeps"])
        self.iterations = int(cfg["iterations"])
        self.body_every_iter = bool(cfg["body_every_iter"])
        self.base_query_radius = float(cfg["query_radius"])
        self.query_radius = min(self.base_query_radius, 0.0065)
        self.dat_radius = 0.5 * self.dat_gamma * self.query_radius
        self.dt = 1.0 / (self.fps * self.substeps)
        self._layer_decay_counter = 0
        self._has_pairs = False

    def restore_state(self, q_z: np.ndarray, v_z: np.ndarray, frame: int):
        q_y = z_up_to_y_up(q_z)
        v_y = z_up_to_y_up(v_z)
        self.pos_wp.assign(q_y)
        self.cand_wp.assign(q_y)
        self.vel_wp.assign(v_y)
        self.prev_vel_wp.assign(v_y)
        self.optimizer.reset_history()
        self._has_pairs = False
        self.frame = int(frame)
        if self.nh > 0 and self.enable_bend_hysteresis:
            # Re-seat stuck angles to the restored drape shape so no stale memory pulls the cloth
            zeros = np.zeros(self.nh, dtype=np.float32)
            self.hinge_hyst_active_wp.assign(zeros)
            wp.launch(
                _update_bend_hysteresis_kernel,
                dim=self.nh,
                inputs=[self.pos_wp, self.hinges_wp, self.hinge_yield_wp, self.hinge_hyst_active_wp, self.hinge_stuck_wp],
                device=self.device,
            )
            self.hinge_hyst_active_wp.assign(self._hinge_hyst_active_np)

    def set_released_pins(self, released_names):
        if self.n_pins == 0:
            return
        rel = set(released_names)
        self.pin_k_np[:] = [0.0 if name in rel else self.pin_k_full for name in self.pin_names]
        self.pin_k_wp.assign(self.pin_k_np)

    def set_brush(self, brush: dict | None):
        if not brush:
            self.grip_active = False
            self.grip_pull_through = False
            self.grip_untangle = False
            self.grip_count_wp.zero_()
            return
        nodes = np.asarray(brush["nodes"], dtype=np.int32)
        radius = float(brush["radius_m"])
        self.grip_pull_through = bool(brush.get("pull_through", False))
        self.grip_untangle = bool(brush.get("untangle", False))
        if self.grip_untangle and len(nodes) > 0:
            self.apply_untangle_brush(nodes, radius)
        dist = np.linalg.norm(self.chart_np[nodes] - np.asarray(brush["paper_m"], dtype=np.float64), axis=1)
        with np.errstate(over="ignore"):
            norm = np.minimum(dist / max(radius, 1e-12), 1.0)
        weights = self.vert_area_np[nodes] * np.square(1.0 - norm ** 2)
        if weights.sum() <= 0.0:
            nodes = np.asarray(brush["support"], dtype=np.int32)
            weights = np.asarray(brush["bary"], dtype=np.float64)
        weights = (weights / max(weights.sum(), 1e-12)).astype(np.float32)
        n = len(nodes)
        self.grip_nodes_wp[:n].assign(nodes)
        self.grip_weights_wp[:n].assign(weights)
        self.grip_count_wp.fill_(n)
        self.grip_radius_wp.fill_(min(radius, 1.0e30))
        disp_y = wp.vec3(*vec3_z_to_y(brush["displacement"]))
        wp.launch(
            _area_grip_init_kernel, dim=1,
            inputs=[self.grip_count_wp, self.grip_nodes_wp, self.grip_weights_wp,
                    self.pos_wp, disp_y, self.grip_handle_wp, self.grip_goal_wp],
            device=self.device,
        )
        self.grip_active = True

    def apply_untangle_brush(self, nodes: np.ndarray, radius_m: float, *, iterations: int = 6):
        """Ctrl+Shift length-preserving smooth/untangle brush: relaxes tangled creases outward while preserving edge lengths."""
        node_arr = np.asarray(nodes, dtype=np.int32)
        if len(node_arr) < 3 or len(self._cloth_edges_np) == 0:
            return
        q_y = self.pos_wp.numpy().astype(np.float64)
        free = self.pinned_hard_np == 0
        mask = np.zeros(self.nv, dtype=bool)
        mask[node_arr] = True
        mask &= free
        if not np.any(mask):
            return
        em = mask[self._cloth_edges_np[:, 0]] | mask[self._cloth_edges_np[:, 1]]
        sub_e = self._cloth_edges_np[em]
        sub_l0 = self._rest_edge_len_np[em].astype(np.float64)
        if len(sub_e) == 0:
            return
        # Gently lift tangled vertices outward along body normal / radial direction, then project edge lengths back to L0
        center_y = self.body_pos_wp.numpy().mean(axis=0) if self.has_body else q_y.mean(axis=0)
        radial = q_y[mask] - center_y[None, :]
        radial[:, 1] *= 0.25
        rn = np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-6)
        q_y[mask] += (radial / rn) * 0.0018
        deg = np.bincount(sub_e.ravel(), minlength=self.nv).astype(np.float64)
        for _ in range(max(2, int(iterations))):
            # Tangential Laplacian smooth on affected free nodes
            acc = np.zeros_like(q_y)
            np.add.at(acc, sub_e[:, 0], q_y[sub_e[:, 1]])
            np.add.at(acc, sub_e[:, 1], q_y[sub_e[:, 0]])
            m_idx = np.flatnonzero(mask & (deg > 0))
            q_y[m_idx] = 0.72 * q_y[m_idx] + 0.28 * (acc[m_idx] / deg[m_idx, None])
            # Length-preserving Jacobi PBD edge constraint (prevents area/length distortion!)
            d = q_y[sub_e[:, 1]] - q_y[sub_e[:, 0]]
            dl = np.maximum(np.linalg.norm(d, axis=1), 1e-8)
            err = (dl - sub_l0) / dl
            corr = 0.45 * err[:, None] * d
            w0 = mask[sub_e[:, 0]].astype(np.float64)
            w1 = mask[sub_e[:, 1]].astype(np.float64)
            wsum = np.maximum(w0 + w1, 1.0)
            c_acc = np.zeros_like(q_y)
            c_cnt = np.zeros(self.nv, dtype=np.float64)
            np.add.at(c_acc, sub_e[:, 0], (w0 / wsum)[:, None] * corr)
            np.add.at(c_cnt, sub_e[:, 0], w0)
            np.add.at(c_acc, sub_e[:, 1], -(w1 / wsum)[:, None] * corr)
            np.add.at(c_cnt, sub_e[:, 1], w1)
            upd_m = mask & (c_cnt > 0)
            q_y[upd_m] += c_acc[upd_m] / c_cnt[upd_m, None]
        self.pos_wp.assign(q_y.astype(np.float32))
        self.cand_wp.assign(q_y.astype(np.float32))
        self.vel_wp.zero_()
        self._has_pairs = False

    def _detect_pairs(self):
        dev = self.device
        wp.copy(self.joint_ref_wp, self.joint_curr_wp)
        wp.launch(
            build_face_edge_aabbs,
            dim=max(self.ntotal_f, self.ntotal_e),
            inputs=[self.joint_ref_wp, self.joint_faces_wp, self.joint_edges_wp, 0.5 * self.query_radius,
                    self.face_lo_wp, self.face_hi_wp, self.edge_lo_wp, self.edge_hi_wp],
            device=dev,
        )
        self.face_bvh.refit()
        self.edge_bvh.refit()
        self.pair_counts_wp.zero_()
        wp.launch(
            detect_vt_pairs_bvh,
            dim=self.ntotal_v,
            inputs=[
                self.joint_ref_wp, self.joint_faces_wp, self.face_bvh.id,
                self.nv, self.nf, self.query_radius,
                self.vt_excl_ptr_wp, self.vt_excl_faces_wp,
                self.max_vt_pairs, self.vt_v_wp, self.vt_f_wp, self.pair_counts_wp,
            ],
            device=dev,
        )
        wp.launch(
            detect_ee_pairs_bvh,
            dim=self.ne,
            inputs=[
                self.joint_ref_wp, self.joint_edges_wp, self.edge_bvh.id,
                self.ne, self.query_radius, self.edge_eps,
                self.ee_excl_ptr_wp, self.ee_excl_edges_wp,
                self.max_ee_pairs, self.ee_a_wp, self.ee_b_wp, self.pair_counts_wp,
            ],
            device=dev,
        )
        counts = self.pair_counts_wp.numpy()
        if counts[0] > self.max_vt_pairs or counts[1] > self.max_ee_pairs:
            # Auto-grow pair buffers instead of ever silently dropping contact/DAT pairs!
            self.max_vt_pairs = max(self.max_vt_pairs, int(counts[0] * 1.5) + 65536)
            self.max_ee_pairs = max(self.max_ee_pairs, int(counts[1] * 1.5) + 65536)
            self.vt_v_wp = wp.zeros(self.max_vt_pairs, dtype=wp.int32, device=dev)
            self.vt_f_wp = wp.zeros(self.max_vt_pairs, dtype=wp.int32, device=dev)
            self.ee_a_wp = wp.zeros(self.max_ee_pairs, dtype=wp.int32, device=dev)
            self.ee_b_wp = wp.zeros(self.max_ee_pairs, dtype=wp.int32, device=dev)
            self.overflow_warnings += 1
            return self._detect_pairs()
        self._vt_n = int(counts[0])
        self._ee_n = int(counts[1])
        self._has_pairs = True
        self.detection_count += 1

    def _project_dat(self, track_body: bool, *, cloth_only: bool = False, radius_override: float | None = None) -> tuple[bool, bool]:
        dev = self.device
        c_only = 1 if cloth_only else 0
        eff_rad = float(radius_override) if radius_override is not None else self.dat_radius
        wp.launch(
            dat_init_projection,
            dim=self.ntotal_v,
            inputs=[self.joint_prop_wp, self.joint_curr_wp, self.dat_disp_wp, self.dat_vbounds_wp,
                    self.dat_frac_wp, self.dat_refresh_wp],
            device=dev,
        )
        if self._vt_n > 0 or self._ee_n > 0:
            wp.launch(
                dat_build_prim_bounds,
                dim=max(self.ntotal_f, self.ntotal_e),
                inputs=[self.joint_curr_wp, self.dat_disp_wp, self.joint_faces_wp, self.joint_edges_wp,
                        self.dat_fbounds_wp, self.dat_ebounds_wp],
                device=dev,
            )
            if self._vt_n > 0:
                wp.launch(
                    dat_vt_truncate,
                    dim=self._vt_n,
                    inputs=[self.joint_curr_wp, self.dat_disp_wp, self.dat_vbounds_wp, self.dat_fbounds_wp,
                            self.joint_faces_wp, self.vt_v_wp, self.vt_f_wp, self.pair_counts_wp,
                            self.max_vt_pairs, self.nv, self.nf, self.pinned_wp, self.dat_gamma, c_only, self.dat_frac_wp],
                    device=dev,
                )
            if self._ee_n > 0:
                wp.launch(
                    dat_ee_truncate,
                    dim=self._ee_n,
                    inputs=[self.joint_curr_wp, self.dat_disp_wp, self.dat_ebounds_wp, self.joint_edges_wp,
                            self.ee_a_wp, self.ee_b_wp, self.pair_counts_wp,
                            self.max_ee_pairs, self.ne, self.pinned_wp, self.dat_gamma, c_only, self.dat_frac_wp],
                    device=dev,
                )
        wp.launch(
            dat_apply_truncation,
            dim=self.ntotal_v,
            inputs=[self.joint_ref_wp, self.joint_curr_wp, self.dat_disp_wp, self.dat_frac_wp,
                    eff_rad, eff_rad * (1.0 - 1.0e-6),
                    self.nv if track_body else -1, self.joint_out_wp, self.dat_refresh_wp],
            device=dev,
        )
        flags = self.dat_refresh_wp.numpy()
        return bool(flags[0]), bool(flags[1])

    def _query_body(self, refit_mesh: bool, *, moving_body: bool = False):
        if not self.has_body:
            return
        mesh_obj = self.body_target_mesh if moving_body else self.body_mesh
        body_next = self.body_target_wp if moving_body else self.body_pos_wp
        if refit_mesh:
            mesh_obj.refit()
        body_max_dist = max(0.028 if moving_body else 0.016, 4.0 * self.max_body_radius)
        wp.launch(
            query_body_planes_kernel,
            dim=self.nv,
            inputs=[self.cand_wp, self.body_prev_wp, body_next, self.body_faces_wp,
                    mesh_obj.id, body_max_dist, self.body_pts_wp, self.body_mot_wp, self.body_nrm_wp],
            device=self.device,
        )

    def _step_substep(
        self, *,
        dt_sub: float,
        gravity: float,
        stitch_ramp_scale: float,
        assembly_progress: float,
        offset_scale: float,
        ramp_scale: float,
        layer_alpha: float,
        moving_body: bool,
        seam_cap_m: float = 0.0,
        hyst_global_scale: float = 1.0,
        sew_floating: bool = False,
    ):
        dev = self.device
        if self.has_layers and abs(layer_alpha - self._applied_layer_alpha) > 1.0e-6:
            wp.launch(
                _blend_body_radii_kernel,
                dim=self.nv,
                inputs=[self.base_body_radii_wp, self.layered_body_radii_wp, layer_alpha, self.body_radii_wp],
                device=dev,
            )
            self._applied_layer_alpha = layer_alpha
            self.max_body_radius = self.base_body_radius + layer_alpha * (self.max_layered_body_radius - self.base_body_radius)
        self.current_layer_alpha = layer_alpha
        eff_layer_k = self.layer_k * layer_alpha

        if moving_body:
            eff_damp = min(self.damping_rate, 1.6)
        elif sew_floating:
            eff_damp = max(self.damping_rate, 2.6)
        else:
            eff_damp = self.damping_rate
        vel_scale = dt_sub * float(np.exp(-eff_damp * dt_sub))
        grav_step = gravity * dt_sub * dt_sub
        eps = self.friction_eps * dt_sub

        if self.grip_active:
            wp.launch(_area_grip_move_kernel, dim=1, inputs=[self.grip_handle_wp, self.grip_goal_wp, dt_sub], device=dev)

        if self.has_avatar_pins and moving_body:
            wp.launch(
                _update_avatar_pins_kernel,
                dim=self.n_pins,
                inputs=[self.pin_mode_wp, self.pin_bface_wp, self.pin_bbary_wp, self.pin_boff_wp,
                        self.body_target_wp, self.body_faces_wp, self.pin_target_wp],
                device=dev,
            )

        # Save body position at start of substep and sample exact limb motion (body_target - body_pos)
        if self.has_body:
            wp.copy(self.body_prev_wp, self.body_pos_wp)
            if moving_body:
                self.body_mesh.refit()
                wp.launch(
                    query_body_planes_kernel,
                    dim=self.nv,
                    inputs=[self.pos_wp, self.body_pos_wp, self.body_target_wp, self.body_faces_wp,
                            self.body_mesh.id, 0.036, self.body_pts_wp, self.body_mot_wp, self.body_nrm_wp],
                    device=dev,
                )

        wp.launch(
            _predict_step_kernel,
            dim=self.nv,
            inputs=[self.pos_wp, self.vel_wp, self.prev_vel_wp, self.pinned_wp, self.v_narrow_wp,
                    self.v_grav_mask_wp,
                    self.body_pts_wp, self.body_mot_wp, self.body_radii_wp, 1 if moving_body else 0,
                    vel_scale, dt_sub, grav_step, self.inertial_wp, self.init_target_wp],
            device=dev,
        )

        if moving_body and self.has_body:
            # P0-3 Co-Moving DAT + Exact Kinematic Avatar Tracking (ZERO body lag, ZERO multi-layer tunneling!):
            # 1. Start at collision-free (pos_wp, body_prev_wp) and propose co-moving (init_target_wp, body_target_wp):
            #    cuffs move WITH fast wrists (zero wrist-trapping!), while cloth-cloth DAT blocks multi-layer tunneling!
            wp.launch(_pack_current_kernel, dim=self.ntotal_v, inputs=[self.pos_wp, self.body_prev_wp, self.nv, self.joint_curr_wp], device=dev)
            if not self._has_pairs:
                self._detect_pairs()
            if self.enable_dat and not (self.grip_active and self.grip_pull_through):
                wp.launch(_pack_current_kernel, dim=self.ntotal_v, inputs=[self.init_target_wp, self.body_prev_wp, self.nv, self.joint_prop_wp], device=dev)
                self._project_dat(track_body=False, cloth_only=True, radius_override=0.025)
                wp.launch(
                    _select_prestep_dat_kernel,
                    dim=self.nv,
                    inputs=[self.pos_wp, self.init_target_wp, self.joint_out_wp,
                            self.body_pts_wp, self.body_mot_wp, self.body_radii_wp, self.cand_wp],
                    device=dev,
                )
            else:
                wp.copy(self.cand_wp, self.init_target_wp)
            # 2. ALWAYS advance kinematic body strictly to body_target_wp (0.0 mm lag!) + gentle skin rescue
            wp.copy(self.body_pos_wp, self.body_target_wp)
            self._query_body(refit_mesh=True, moving_body=True)
            wp.launch(
                _safe_body_pushout_kernel,
                dim=self.nv,
                inputs=[self.cand_wp, self.pinned_wp, self.body_pts_wp, self.body_nrm_wp,
                        self.body_radii_wp, 0.0005, 0.010, 0.020],
                device=dev,
            )
            wp.launch(_pack_current_kernel, dim=self.ntotal_v, inputs=[self.cand_wp, self.body_pos_wp, self.nv, self.joint_curr_wp], device=dev)
            wp.copy(self.joint_prev_step_wp, self.joint_curr_wp)
            self._detect_pairs()
        else:
            wp.launch(_pack_current_kernel, dim=self.ntotal_v, inputs=[self.pos_wp, self.body_pos_wp, self.nv, self.joint_curr_wp], device=dev)
            wp.copy(self.joint_prev_step_wp, self.joint_curr_wp)
            if not self._has_pairs:
                self._detect_pairs()
            if self.enable_dat and not (self.grip_active and self.grip_pull_through):
                wp.launch(_pack_current_kernel, dim=self.ntotal_v, inputs=[self.init_target_wp, self.body_pos_wp, self.nv, self.joint_prop_wp], device=dev)
                needs_ref, _ = self._project_dat(track_body=False)
                wp.copy(self.cand_wp, self.joint_out_wp, count=self.nv)
                wp.copy(self.joint_curr_wp, self.joint_out_wp)
                if needs_ref:
                    self._detect_pairs()
            else:
                wp.copy(self.cand_wp, self.init_target_wp)

        # Initial body query for this substep (body_pos_wp == body_target_wp on moving frames, zero lag!)
        self._query_body(refit_mesh=False, moving_body=moving_body)
        body_dirty = False
        eff_body_k = self.body_k
        # Ctrl+Alt pull-through-layers mode: temporarily lowers cloth-cloth blocking so trapped layers pull out cleanly
        eff_cloth_k = (self.cloth_k * 0.05) if (self.grip_active and self.grip_pull_through) else self.cloth_k

        if moving_body:
            iters_now = self.iterations
        elif sew_floating:
            iters_now = max(self.iterations, 8)
        elif self.preset_name == "fine" and self.nv >= 12000:
            iters_now = max(self.iterations, 8)
        else:
            iters_now = min(self.iterations, 6)
        rebuilt_this_substep = 0
        for it in range(iters_now):
            if it > 0 and (body_dirty or (moving_body and self.body_every_iter)):
                self._query_body(refit_mesh=False, moving_body=moving_body)
                body_dirty = False

            # 1. Analytical physical gradients
            wp.launch(
                _vertex_gradient_kernel,
                dim=self.nv,
                inputs=[self.cand_wp, self.inertial_wp, self.pos_wp, self.mass_wp, self.pinned_wp,
                        self.v_grav_mask_wp, dt_sub, gravity,
                        self.body_pts_wp, self.body_mot_wp, self.body_nrm_wp,
                        self.body_radii_wp, self.v_body_k_wp, self.friction, eps,
                        self.ground_y, self.use_ground, 1 if moving_body else 0, self.grad_wp],
                device=dev,
            )
            wp.launch(
                _elasticity_gradient_kernel,
                dim=max(self.nf, self.nh),
                inputs=[self.cand_wp, self.faces_wp, self.dm_inv_wp, self.area_wp,
                        self.face_mem_wp, self.face_comp_ratio_wp,
                        self.hinges_wp, self.bend_w_wp, self.rest_ang_wp,
                        self.hinge_stuck_wp, self.hinge_yield_wp, self.hinge_hyst_w_wp,
                        self.hinge_hyst_active_wp, hyst_global_scale, self.grad_wp],
                device=dev,
            )
            if self.has_pressure:
                wp.launch(
                    _pressure_gradient_kernel,
                    dim=self.nf,
                    inputs=[self.cand_wp, self.faces_wp, self.face_pressure_wp, self.face_outward_sign_wp, self.grad_wp],
                    device=dev,
                )
            if max(self.n_st, self.n_pins) > 0:
                wp.launch(
                    _stitch_and_pin_gradient_kernel,
                    dim=max(self.n_st, self.n_pins),
                    inputs=[self.cand_wp, self.st_a_idx_wp, self.st_a_w_wp, self.st_b_idx_wp, self.st_b_w_wp,
                            self.st_offsets_wp, self.st_stage_wp, self.st_k_wp, assembly_progress, offset_scale,
                            stitch_ramp_scale, seam_cap_m,
                            self.pin_idx_wp, self.pin_w_wp, self.pin_target_wp, self.pin_k_wp, self.grad_wp],
                    device=dev,
                )
            if self.n_links > 0:
                wp.launch(
                    construction_links_gradient_kernel,
                    dim=self.n_links,
                    inputs=[self.cand_wp, self.link_idx_wp, self.link_w_wp, self.link_rest_wp,
                            self.link_k_wp, self.link_ramp_wp, self.link_tensile_wp, self.link_off_wp,
                            offset_scale, ramp_scale, self.grad_wp],
                    device=dev,
                )
            if self.n_seam_folds > 0:
                wp.launch(
                    seam_fold_gradient_kernel,
                    dim=self.n_seam_folds,
                    inputs=[self.cand_wp, self.seam_fold_a_wp, self.seam_fold_b_wp,
                            self.seam_fold_rest_wp, self.seam_fold_w_wp, ramp_scale, self.grad_wp],
                    device=dev,
                )
            if self.grip_active:
                wp.launch(
                    _area_grip_gradient_kernel,
                    dim=1,
                    inputs=[self.grip_count_wp, self.grip_nodes_wp, self.grip_weights_wp,
                            self.grip_handle_wp, self.grip_radius_wp, self.grip_stiffness,
                            self.cand_wp, self.grad_wp],
                    device=dev,
                )
            if self._vt_n > 0:
                wp.launch(
                    pair_contact_vt_gradient,
                    dim=self._vt_n,
                    inputs=[self.joint_curr_wp, self.joint_prev_step_wp, self.joint_faces_wp,
                            self.vt_v_wp, self.vt_f_wp, self.pair_counts_wp, self.max_vt_pairs,
                            self.nv, self.nf, self.cloth_radius, eff_cloth_k, self.cloth_friction,
                            self.base_body_radius, eff_body_k, self.friction,
                            self.vertex_layer_wp, self.vertex_outward_sign_wp, eff_layer_k, self.layer_gap,
                            eps, self.grad_wp],
                    device=dev,
                )
            if self._ee_n > 0:
                wp.launch(
                    pair_contact_ee_gradient,
                    dim=self._ee_n,
                    inputs=[self.joint_curr_wp, self.joint_prev_step_wp, self.joint_edges_wp,
                            self.ee_a_wp, self.ee_b_wp, self.pair_counts_wp, self.max_ee_pairs,
                            self.nv, self.ne, self.cloth_radius, eff_cloth_k, self.cloth_friction,
                            self.base_body_radius, eff_body_k, self.friction, eps, self.edge_eps, self.grad_wp],
                    device=dev,
                )

            # 2. Pure-Warp CUDA-Graph neural step (frozen vertices get exact 0 update!)
            self.optimizer.step_into(self.grad_wp, self.upd_wp)

            # 3. Apply proposal + BodyDAT truncation (body is already at exact target, so track_body=False -> zero body lag!)
            wp.launch(
                _pack_proposal_kernel,
                dim=self.ntotal_v,
                inputs=[self.cand_wp, self.upd_wp, self.pinned_wp, self.body_pos_wp, self.nv, self.joint_prop_wp],
                device=dev,
            )
            if self.enable_dat and not (self.grip_active and self.grip_pull_through):
                needs_ref, _ = self._project_dat(track_body=False)
                wp.launch(
                    _unpack_and_history_kernel,
                    dim=self.ntotal_v,
                    inputs=[self.joint_out_wp, self.cand_wp, self.optimizer.raw_grad, self.nv,
                            self.cand_next_wp, self.body_pos_wp,
                            self.optimizer.last_grad, self.optimizer.last_upd],
                    device=dev,
                )
                wp.copy(self.cand_wp, self.cand_next_wp)
                wp.copy(self.joint_curr_wp, self.joint_out_wp)
                if needs_ref and rebuilt_this_substep < (2 if moving_body else 1):
                    self._detect_pairs()
                    rebuilt_this_substep += 1
            else:
                wp.launch(
                    _unpack_and_history_kernel,
                    dim=self.ntotal_v,
                    inputs=[self.joint_prop_wp, self.cand_wp, self.optimizer.raw_grad, self.nv,
                            self.cand_next_wp, self.body_pos_wp,
                            self.optimizer.last_grad, self.optimizer.last_upd],
                    device=dev,
                )
                wp.copy(self.cand_wp, self.cand_next_wp)
                wp.copy(self.joint_curr_wp, self.joint_prop_wp)

        # P0-3: Post-iteration seam max-stretch clamp + skin-only body pushout.
        # In static fine with an avatar, alternate (2x seam clamp -> body pushout) twice so concave creases
        # (armpit V-notch) project cleanly onto {gap <= 2.2 mm} ∩ {outside skin} while always ending on pushout.
        do_clamp = self.n_st > 0 and assembly_progress >= 1.0 and self.preset_name in ("fine", "motion")
        do_push = self.has_body and (moving_body or sew_floating or (assembly_progress >= 1.0 and self.preset_name == "fine"))
        pad_m = 0.0004 if sew_floating else 0.0002
        step_m = 0.006 if sew_floating else (0.005 if moving_body else 0.003)
        pen_m = 0.020 if sew_floating else (0.014 if moving_body else 0.010)
        if do_clamp and do_push and not moving_body:
            max_gap_m = 0.0022
            for n_c in (2, 1, 1):
                wp.copy(self.cand_next_wp, self.cand_wp)
                for _ in range(n_c):
                    self.seam_clamp_corr_wp.zero_()
                    self.seam_clamp_cnt_wp.zero_()
                    wp.launch(
                        _clamp_seam_accum_kernel,
                        dim=self.n_st,
                        inputs=[self.cand_next_wp, self.mass_wp, self.pinned_wp,
                                self.st_a_idx_wp, self.st_a_w_wp, self.st_b_idx_wp, self.st_b_w_wp,
                                max_gap_m, self.seam_clamp_corr_wp, self.seam_clamp_cnt_wp],
                        device=dev,
                    )
                    wp.launch(
                        _clamp_seam_apply_kernel,
                        dim=self.nv,
                        inputs=[self.cand_next_wp, self.pinned_wp, self.seam_clamp_corr_wp, self.seam_clamp_cnt_wp],
                        device=dev,
                    )
                wp.copy(self.cand_wp, self.cand_next_wp)
                self._query_body(refit_mesh=False, moving_body=False)
                wp.launch(
                    _safe_body_pushout_kernel,
                    dim=self.nv,
                    inputs=[self.cand_wp, self.pinned_wp, self.body_pts_wp, self.body_nrm_wp,
                            self.body_radii_wp, pad_m, step_m, pen_m],
                    device=dev,
                )
        else:
            if do_clamp:
                max_gap_m = 0.0028 if moving_body else 0.0022
                n_passes = 2 if moving_body else 4
                wp.copy(self.cand_next_wp, self.cand_wp)
                for _ in range(n_passes):
                    self.seam_clamp_corr_wp.zero_()
                    self.seam_clamp_cnt_wp.zero_()
                    wp.launch(
                        _clamp_seam_accum_kernel,
                        dim=self.n_st,
                        inputs=[self.cand_next_wp, self.mass_wp, self.pinned_wp,
                                self.st_a_idx_wp, self.st_a_w_wp, self.st_b_idx_wp, self.st_b_w_wp,
                                max_gap_m, self.seam_clamp_corr_wp, self.seam_clamp_cnt_wp],
                        device=dev,
                    )
                    wp.launch(
                        _clamp_seam_apply_kernel,
                        dim=self.nv,
                        inputs=[self.cand_next_wp, self.pinned_wp, self.seam_clamp_corr_wp, self.seam_clamp_cnt_wp],
                        device=dev,
                    )
                if moving_body and self.enable_dat:
                    wp.launch(_pack_current_kernel, dim=self.ntotal_v, inputs=[self.cand_next_wp, self.body_pos_wp, self.nv, self.joint_prop_wp], device=dev)
                    self._project_dat(track_body=False)
                    wp.copy(self.cand_wp, self.joint_out_wp, count=self.nv)
                    wp.copy(self.joint_curr_wp, self.joint_out_wp)
                else:
                    wp.copy(self.cand_wp, self.cand_next_wp)
            if do_push:
                self._query_body(refit_mesh=False, moving_body=moving_body)
                wp.launch(
                    _safe_body_pushout_kernel,
                    dim=self.nv,
                    inputs=[self.cand_wp, self.pinned_wp, self.body_pts_wp, self.body_nrm_wp,
                            self.body_radii_wp, pad_m, step_m, pen_m],
                    device=dev,
                )

        max_spd = 3.2 if moving_body else (2.0 if sew_floating else 3.0)
        wp.launch(
            _finish_substep_kernel,
            dim=self.nv,
            inputs=[self.cand_wp, self.pos_wp, self.vel_wp, self.prev_vel_wp, self.pinned_wp,
                    self.v_narrow_wp, self.body_pts_wp, self.body_mot_wp, self.body_nrm_wp,
                    self.body_radii_wp, 1 if moving_body else 0, 1.0 / dt_sub, max_spd],
            device=dev,
        )

        # Post-substep KES bending hysteresis dry-friction slip update
        if self.nh > 0 and self.enable_bend_hysteresis:
            wp.launch(
                _update_bend_hysteresis_kernel,
                dim=self.nh,
                inputs=[self.pos_wp, self.hinges_wp, self.hinge_yield_wp, self.hinge_hyst_active_wp, self.hinge_stuck_wp],
                device=dev,
            )

    def _update_sew_first_masks(self, moving_body: bool) -> tuple[bool, float]:
        """Synchronize per-vertex gravity mask & per-hinge hysteresis mask from sew_first state.

        Returns (sew_floating, avg_gravity_progress).
        """
        if not self._sew_first_active or self.piece_sewing is None or moving_body:
            if not np.all(self._v_grav_mask_np == 1.0):
                self._v_grav_mask_np.fill(1.0)
                self.v_grav_mask_wp.assign(self._v_grav_mask_np)
            if self.nh > 0 and self.enable_bend_hysteresis and not np.all(self._hinge_hyst_active_np == 1.0):
                self._hinge_hyst_active_np.fill(1.0)
                self.hinge_hyst_active_wp.assign(self._hinge_hyst_active_np)
            if moving_body and np.any(self.hold_mask_np != 0):
                self.hold_mask_np.fill(0)
                self._sync_effective_pinned()
            return False, 1.0

        floating = self.piece_sewing.floating()
        sew_floating = bool(np.any(floating))
        piece_grav = np.zeros(self.n_pieces, dtype=np.float32)
        piece_hyst = np.zeros(self.n_pieces, dtype=np.float32)
        grace = self._sew_grace_frames
        ramp = max(1, self._sew_grav_ramp_frames)
        for pi in range(self.n_pieces):
            sf = int(self._piece_sewn_frame_np[pi])
            if sf < 0:
                piece_grav[pi] = 0.0
                piece_hyst[pi] = 0.0
            else:
                age = self.frame - sf
                if age <= grace:
                    piece_grav[pi] = 0.0
                    piece_hyst[pi] = 0.25
                elif age < grace + ramp:
                    u = float(age - grace) / float(ramp)
                    s = u * u * (3.0 - 2.0 * u)
                    piece_grav[pi] = float(s)
                    piece_hyst[pi] = float(0.25 + 0.75 * s)
                else:
                    piece_grav[pi] = 1.0
                    piece_hyst[pi] = 1.0

        new_v_grav = piece_grav[self.piece_id_np].astype(np.float32)
        if not np.allclose(new_v_grav, self._v_grav_mask_np, atol=1e-5):
            self._v_grav_mask_np = new_v_grav
            self.v_grav_mask_wp.assign(new_v_grav)

        if self.nh > 0 and self.enable_bend_hysteresis:
            new_h_act = piece_hyst[self.hinge_pieces_np].astype(np.float32)
            if not np.allclose(new_h_act, self._hinge_hyst_active_np, atol=1e-5):
                self._hinge_hyst_active_np = new_h_act
                self.hinge_hyst_active_wp.assign(new_h_act)

        return sew_floating, float(piece_grav.mean()) if self.n_pieces > 0 else 1.0

    def step_frame(self, body_next_z: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Advance one Blender frame (with sew_first, GarmentHold, KES hysteresis, & adaptive motion) -> (q_z, v_z)."""
        t0 = perf_counter()
        self.frame += 1
        t_sec = self.frame / self.fps
        moving_body = body_next_z is not None and self.has_body
        if moving_body:
            self._saw_moving_frame = True
        elif self.preset_name == "fine":
            self._saw_fine_frame = True

        sew_floating, avg_grav = self._update_sew_first_masks(moving_body)
        hyst_global_scale = 0.45 if moving_body else 1.0

        if self._sew_first_active and not moving_body:
            if sew_floating:
                grav = 9.81
                offset_scale = 0.0
                ramp_scale = min(1.0, 0.55 + 0.45 * min(self.frame / 4.0, 1.0))
                assembly_progress = min(1.0, 0.35 + 0.65 * min(self.frame / 12.0, 1.0))
                seam_cap_m = 0.032
            else:
                grav = 9.81
                offset_scale = 0.0
                ramp_scale = 1.0
                assembly_progress = 1.0
                # Gentle 35 mm safety cap has zero effect on closed seams (0-3 mm) while preventing any
                # obstacle-blocked seam from blowing up global g_rms normalization.
                seam_cap_m = 0.035
        elif self.assembly_seconds > 0.0 and t_sec <= self.assembly_seconds:
            frac = t_sec / self.assembly_seconds
            smooth = frac * frac * (3.0 - 2.0 * frac)
            grav_frac = max(0.0, (frac - 0.35) / 0.65)
            grav = 9.81 * (0.05 + 0.95 * (grav_frac * grav_frac * (3.0 - 2.0 * grav_frac)))
            offset_scale = 1.0 - smooth
            ramp_scale = 0.45 + 0.55 * smooth
            assembly_progress = frac
            seam_cap_m = 0.0
        else:
            grav = 9.81
            offset_scale = 0.0
            ramp_scale = 1.0
            assembly_progress = 1.0
            seam_cap_m = 0.0

        if self.automatic_pin_release and self.n_pins > 0 and not self._pins_auto_released:
            pins_ready = (not sew_floating) and (self.frame >= int(np.ceil(self.fps)) or moving_body)
            if pins_ready:
                # Only release TEMP pins (mode == 0); keep PERMANENT (1) and AVATAR (2) pins locked!
                temp_names = [name for name, m in zip(self.pin_names, self.pin_mode_np) if int(m) == 0]
                if temp_names:
                    self.set_released_pins(temp_names)
                self._pins_auto_released = True

        frame_substeps = self.substeps
        if moving_body:
            wp.copy(self.body_frame_start_wp, self.body_pos_wp)
            body_end_y = z_up_to_y_up(body_next_z)
            body_start_y = self.body_frame_start_wp.numpy()
            max_body_disp = float(np.max(np.linalg.norm(body_end_y - body_start_y, axis=1))) if len(body_end_y) else 0.0
            # P0-3: Tighten per-substep limb sweep cap to <= 9.0 mm (adapts up to 14 substeps for optimal neural conditioning)
            if max_body_disp > 0.009 * frame_substeps:
                frame_substeps = min(14, max(frame_substeps, int(math.ceil(max_body_disp / 0.009))))
            target_qr = min(0.012, max(0.0085, (max_body_disp / max(frame_substeps, 1)) * 1.25))
            self.body_frame_end_wp.assign(body_end_y)
        else:
            target_qr = min(self.base_query_radius, 0.0065)
        if abs(target_qr - self.query_radius) > 1.0e-4:
            self.query_radius = target_qr
            self.dat_radius = 0.5 * self.dat_gamma * self.query_radius
            self._has_pairs = False

        dt_sub = 1.0 / (self.fps * frame_substeps)
        for s in range(frame_substeps):
            if moving_body:
                alpha = float(s + 1) / float(frame_substeps)
                wp.launch(
                    _lerp_body_kernel,
                    dim=self.nbv,
                    inputs=[self.body_frame_start_wp, self.body_frame_end_wp, alpha, self.body_target_wp],
                    device=self.device,
                )

            # P0-1: Layer repulsion strictly limited to rough assembly; auto-decays linearly to 0 in fine & strictly 0 in motion!
            if not self.has_layers:
                layer_alpha = 0.0
            elif moving_body:
                layer_alpha = 0.0
                self._layer_decay_counter = self.layer_decay_substeps
            elif self.preset_name == "interactive":
                layer_alpha = 1.0
            elif sew_floating or (self.assembly_seconds > 0.0 and assembly_progress < 1.0):
                layer_alpha = 1.0
            else:
                decay_total = 6 if self.preset_name == "motion" else self.layer_decay_substeps
                self._layer_decay_counter = min(decay_total, self._layer_decay_counter + 1)
                layer_alpha = max(0.0, 1.0 - self._layer_decay_counter / float(max(decay_total, 1)))
            if moving_body and layer_alpha > 1.0e-6:
                self._all_moving_frames_zero_layer = False

            self._step_substep(
                dt_sub=dt_sub,
                gravity=grav,
                stitch_ramp_scale=ramp_scale,
                assembly_progress=assembly_progress,
                offset_scale=offset_scale,
                ramp_scale=ramp_scale,
                layer_alpha=layer_alpha,
                moving_body=moving_body,
                seam_cap_m=seam_cap_m,
                hyst_global_scale=hyst_global_scale,
                sew_floating=sew_floating,
            )

        self.construction_summary["final_layer_alpha"] = round(float(self.current_layer_alpha), 4)
        self.construction_summary["layer_repulsion_zeroed_in_fine"] = bool(
            self._saw_fine_frame and self.current_layer_alpha <= 1.0e-6
        )
        self.construction_summary["layer_repulsion_zeroed_in_motion"] = bool(
            self._saw_moving_frame and self._all_moving_frames_zero_layer
        )

        wp.synchronize_device(self.device)
        t_sim = perf_counter()
        q_y = self.pos_wp.numpy()
        v_y = self.vel_wp.numpy()

        # Advance sew_first & GarmentHold state after frame completion
        if self._sew_first_active and self.piece_sewing is not None and not moving_body:
            if not self.piece_sewing.all_sewn():
                newly_sewn = self.piece_sewing.step(self.frame, q_y)
                if len(newly_sewn) > 0:
                    self._piece_sewn_frame_np[newly_sewn] = self.frame
                if self.garment_hold is not None:
                    hold_res = self.garment_hold.update(
                        self.frame,
                        self.piece_sewing.floating(),
                        self.user_frozen_pieces_np,
                        self.piece_id_np,
                        self.piece_sewing.last_widest_mm,
                    )
                    if hold_res is not None:
                        _, on_mask, _ = hold_res
                        self.hold_mask_np = on_mask.astype(np.int32)
                        self._sync_effective_pinned()
            self.construction_summary["sew_first"] = self.piece_sewing.summary()
            if self.garment_hold is not None:
                self.construction_summary["garment_hold"] = self.garment_hold.summary()

        q_z = y_up_to_z_up(q_y)
        v_z = y_up_to_z_up(v_y)
        self.last_compute_s = t_sim - t0
        self.last_readback_s = perf_counter() - t_sim
        return q_z, v_z
