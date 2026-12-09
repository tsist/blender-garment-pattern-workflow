"""Universal avatar landmark detection, body-region arrangement slots, seam-guided trim placement, and wrapping (v3).

Replaces the legacy hardcoded 5-piece knit arrangement recipe with a general geometry-driven
system compatible with realistic female/male mannequins and stylized anime character avatars.
Coordinates are metres, Z up, front facing -Y, avatar left +X, avatar right -X.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import math
import re
import numpy as np


REGION_ITEMS = (
    ("AUTO", "自动识别部位", "根据裁片名称、缝合关系和现有位置自动推断包裹部位"),
    ("TORSO_FRONT", "前胸/前身", "贴合前躯干曲面包裹"),
    ("TORSO_BACK", "后背/后身", "贴合后躯干曲面包裹"),
    ("TORSO_FRONT_L", "左前身", "贴合左前躯干曲面包裹（门襟/前片）"),
    ("TORSO_FRONT_R", "右前身", "贴合右前躯干曲面包裹（门襟/前片）"),
    ("TORSO_BACK_L", "左后身", "贴合左后躯干曲面包裹"),
    ("TORSO_BACK_R", "右后身", "贴合右后躯干曲面包裹"),
    ("TORSO_WRAP", "环躯干整幅", "整片环绕躯干包裹"),
    ("YOKE", "过肩/育克", "贴合双肩与后颈下方弧面包裹"),
    ("COLLAR", "领口/领座/翻领", "环绕颈部柱面包裹"),
    ("ARM_L", "左袖管", "沿左臂倾斜骨骼轴做圆柱包覆"),
    ("ARM_R", "右袖管", "沿右臂倾斜骨骼轴做圆柱包覆"),
    ("CUFF_L", "左袖口/克夫", "环绕左手腕柱面包裹"),
    ("CUFF_R", "右袖口/克夫", "环绕右手腕柱面包裹"),
    ("LEG_L", "左裤筒整片", "沿左腿与骨盆曲面包裹"),
    ("LEG_R", "右裤筒整片", "沿右腿与骨盆曲面包裹"),
    ("LEG_FRONT_L", "左前裤片", "贴合左前骨盆与左腿前侧曲面包裹"),
    ("LEG_BACK_L", "左后裤片", "贴合左后骨盆与左腿后侧曲面包裹"),
    ("LEG_FRONT_R", "右前裤片", "贴合右前骨盆与右腿前侧曲面包裹"),
    ("LEG_BACK_R", "右后裤片", "贴合右后骨盆与右腿后侧曲面包裹"),
    ("WAISTBAND", "腰头/腰带", "环绕腰节柱面包裹"),
    ("SKIRT_FRONT", "前裙摆/下摆", "沿髋臀以下前侧外扩曲面包裹"),
    ("SKIRT_FRONT_L", "左前裙摆", "沿髋臀以下左前外扩曲面包裹"),
    ("SKIRT_FRONT_R", "右前裙摆", "沿髋臀以下右前外扩曲面包裹"),
    ("SKIRT_BACK", "后裙摆/下摆", "沿髋臀以下后侧外扩曲面包裹"),
    ("SKIRT_BACK_L", "左后裙摆", "沿髋臀以下左后外扩曲面包裹"),
    ("SKIRT_BACK_R", "右后裙摆", "沿髋臀以下右后外扩曲面包裹"),
    ("SKIRT_WRAP", "环身裙摆", "沿腰臀以下环身外扩包裹"),
    ("ATTACHED", "沿缝跟随母片", "自动对齐所缝接的主裁片边沿并按层序偏移"),
    ("KEEP", "保留当前摆位", "沿用该裁片现有的 3D 摆位坐标"),
)

_SUBORDINATE_KEYWORDS = (
    "hem", "facing", "zip", "tape", "slit", "bag", "pocket", "fly", "shield",
    "tab", "loop", "gusset", "head-band", "band-front", "band-back",
    "贴边", "挂面", "拉链", "袖衩", "袋布", "门襟挡", "扣袢", "裤耳", "插角", "褶头",
)


@dataclass
class LimbAxis:
    origin: np.ndarray
    end: np.ndarray
    axis: np.ndarray
    length: float
    frame_u: np.ndarray
    frame_v: np.ndarray
    s_samples: np.ndarray
    radii: np.ndarray
    centers: np.ndarray


@dataclass
class AvatarBodyMap:
    z_min: float
    z_max: float
    height: float
    center_xy: np.ndarray
    z_ankle: float
    z_knee: float
    z_crotch: float
    z_hip: float
    z_waist: float
    z_chest: float
    z_armpit: float
    z_shoulder: float
    z_neck_base: float
    z_neck_top: float
    torso_z: np.ndarray
    torso_centers: np.ndarray
    torso_radii: np.ndarray
    neck_z: np.ndarray
    neck_centers: np.ndarray
    neck_radii: np.ndarray
    arm_L: LimbAxis
    arm_R: LimbAxis
    leg_L: LimbAxis
    leg_R: LimbAxis
    angles: np.ndarray
    torso_rx: np.ndarray | None = None
    torso_ry: np.ndarray | None = None
    armpit_half_x: float = 0.16


def _slice_vertices_band(verts: np.ndarray, z_lo: float, z_hi: float) -> np.ndarray:
    return verts[(verts[:, 2] >= z_lo) & (verts[:, 2] <= z_hi)]


def _radial_profile_2d(pts_xy: np.ndarray, center_xy: np.ndarray, angles: np.ndarray, fallback_r: float = 0.08) -> np.ndarray:
    m = len(angles)
    if len(pts_xy) < 6:
        return np.full(m, fallback_r, dtype=np.float64)
    rel = pts_xy - center_xy[None, :]
    r = np.linalg.norm(rel, axis=1)
    th = np.arctan2(rel[:, 1], rel[:, 0])
    half_bin = (2.0 * np.pi / m) * 0.85
    out = np.zeros(m, dtype=np.float64)
    valid = np.zeros(m, dtype=bool)
    for i, a in enumerate(angles):
        diff = (th - a + np.pi) % (2.0 * np.pi) - np.pi
        sel = np.abs(diff) <= half_bin
        if np.any(sel):
            out[i] = float(np.percentile(r[sel], 98))
            valid[i] = True
    if not np.any(valid):
        return np.full(m, fallback_r, dtype=np.float64)
    if not np.all(valid):
        idx_v = np.flatnonzero(valid)
        idx_ext = np.concatenate([idx_v - m, idx_v, idx_v + m])
        val_ext = np.concatenate([out[idx_v], out[idx_v], out[idx_v]])
        out = np.interp(np.arange(m), idx_ext, val_ext)
    padded = np.concatenate([out[-2:], out, out[:2]])
    smooth = 0.1 * padded[:-4] + 0.2 * padded[1:-3] + 0.4 * padded[2:-2] + 0.2 * padded[3:-1] + 0.1 * padded[4:]
    return np.maximum(smooth, out)


def _isolate_torso_band(pts: np.ndarray, cx: float, max_x_half: float) -> np.ndarray:
    if len(pts) == 0:
        return pts
    sub = pts[np.abs(pts[:, 0] - cx) <= max_x_half]
    return sub if len(sub) >= 12 else pts


def _fit_limb_axis(
    verts: np.ndarray,
    origin: np.ndarray,
    end: np.ndarray,
    angles: np.ndarray,
    *,
    max_radius: float,
    anterior_hint: np.ndarray,
    n_samples: int = 16,
) -> LimbAxis:
    vec = end - origin
    length = float(np.linalg.norm(vec))
    axis = vec / max(length, 1e-6)
    u = anterior_hint - axis * float(np.dot(anterior_hint, axis))
    un = float(np.linalg.norm(u))
    if un < 1e-6:
        alt = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = alt - axis * float(np.dot(alt, axis))
        un = float(np.linalg.norm(u))
    u = u / un
    v = np.cross(axis, u)

    rel = verts - origin[None, :]
    s_coord = rel @ axis
    u_coord = rel @ u
    v_coord = rel @ v
    rad_dist = np.hypot(u_coord, v_coord)

    s_samples = np.linspace(0.0, length, n_samples)
    slab = max(length / (n_samples - 1) * 0.75, 0.015)
    centers = np.zeros((n_samples, 3), dtype=np.float64)
    radii = np.zeros((n_samples, len(angles)), dtype=np.float64)

    for k, s0 in enumerate(s_samples):
        local_cap = max_radius * (1.15 if k < 3 else 0.90)
        sel = (np.abs(s_coord - s0) <= slab) & (rad_dist <= local_cap)
        if np.count_nonzero(sel) >= 8:
            uv_pts = np.column_stack([u_coord[sel], v_coord[sel]])
            c2 = np.median(uv_pts, axis=0)
            d2 = np.linalg.norm(uv_pts - c2[None, :], axis=1)
            tight = uv_pts[d2 <= local_cap * 0.85]
            if len(tight) >= 8:
                uv_pts = tight
                c2 = np.mean(uv_pts, axis=0)
            centers[k] = origin + s0 * axis + c2[0] * u + c2[1] * v
            radii[k] = _radial_profile_2d(uv_pts, c2, angles, fallback_r=0.045)
        else:
            centers[k] = origin + s0 * axis
            radii[k] = radii[k - 1] if k > 0 else np.full(len(angles), 0.045, dtype=np.float64)

    if n_samples >= 5:
        c_sm = centers.copy()
        for k in range(1, n_samples - 1):
            c_sm[k] = 0.25 * centers[k - 1] + 0.5 * centers[k] + 0.25 * centers[k + 1]
        centers = c_sm

    return LimbAxis(
        origin=origin, end=end, axis=axis, length=length,
        frame_u=u, frame_v=v, s_samples=s_samples, radii=radii, centers=centers,
    )


def extract_armature_landmarks(avatar_obj) -> dict | None:
    """Extract world-space shoulder/elbow/wrist bone joints from an avatar's Blender Armature if present."""
    if avatar_obj is None:
        return None
    arm_obj = avatar_obj.find_armature()
    if arm_obj is None or arm_obj.pose is None:
        return None
    mw = arm_obj.matrix_world
    hints: dict[str, np.ndarray] = {}
    patterns = (
        ("shoulder_L", ("upper_arm.l", "upperarm_l", "arm_l", "mixamorig:leftarm", "l_upperarm", "leftarm")),
        ("shoulder_R", ("upper_arm.r", "upperarm_r", "arm_r", "mixamorig:rightarm", "r_upperarm", "rightarm")),
        ("forearm_L", ("forearm.l", "lowerarm_l", "mixamorig:leftforearm", "l_forearm", "leftforearm")),
        ("forearm_R", ("forearm.r", "lowerarm_r", "mixamorig:rightforearm", "r_forearm", "rightforearm")),
        ("hand_L", ("hand.l", "wrist.l", "mixamorig:lefthand", "l_hand", "lefthand")),
        ("hand_R", ("hand.r", "wrist.r", "mixamorig:righthand", "r_hand", "righthand")),
    )
    for pb in arm_obj.pose.bones:
        low = pb.name.lower().replace(" ", "")
        for key, toks in patterns:
            if key in hints:
                continue
            if any(low == t or low.endswith(t) or t in low for t in toks):
                pt = mw @ pb.head
                hints[key] = np.array([float(pt.x), float(pt.y), float(pt.z)], dtype=np.float64)
                if key.startswith("forearm_") and ("hand_" + key[-1]) not in hints:
                    tail = mw @ pb.tail
                    hints["hand_" + key[-1]] = np.array([float(tail.x), float(tail.y), float(tail.z)], dtype=np.float64)
    return hints if hints else None


def _slice_center_loop_xy(body_verts: np.ndarray, body_tris: np.ndarray, z: float, cx: float) -> np.ndarray | None:
    """Exact triangle-plane intersection returning the central closed torso/neck loop crossing x=cx (B-06).

    Below the armpits, horizontal cross-sections cleanly separate the torso loop from the left/right arm loops,
    so hanging A-pose/I-pose arms NEVER contaminate torso width or chest/armpit radii!
    """
    if body_tris is None or len(body_tris) == 0:
        return None
    v = body_verts
    t = body_tris
    # Build edges from triangles crossing z
    z0, z1, z2 = v[t[:, 0], 2] - z, v[t[:, 1], 2] - z, v[t[:, 2], 2] - z
    lo = np.minimum(z0, np.minimum(z1, z2))
    hi = np.maximum(z0, np.maximum(z1, z2))
    hit_t = t[(lo < 0.0) & (hi > 0.0)]
    if len(hit_t) < 6:
        return None
    e_all = np.vstack([hit_t[:, [0, 1]], hit_t[:, [1, 2]], hit_t[:, [2, 0]]])
    za = v[e_all[:, 0], 2] - z
    zb = v[e_all[:, 1], 2] - z
    cut = (za * zb) < 0.0
    if not np.any(cut):
        return None
    # Each cut triangle has 2 cut edges -> build segment endpoints (p0, p1) in 2D
    e_cut = e_all[cut]
    frac = za[cut] / (za[cut] - zb[cut])
    pts = v[e_cut[:, 0], :2] + frac[:, None] * (v[e_cut[:, 1], :2] - v[e_cut[:, 0], :2])
    # Quantize segment endpoints to cluster connected loops cleanly (0.5 mm tolerance)
    q = np.round(pts * 2000.0).astype(np.int64)
    # Re-pair segments per hit triangle
    n_ht = len(hit_t)
    tri_ids = np.tile(np.arange(n_ht, dtype=np.int64), 3)[cut]
    order = np.argsort(tri_ids, kind="stable")
    tri_ids = tri_ids[order]
    pts = pts[order]
    q = q[order]
    # Collect consecutive pairs with identical tri_id
    same = np.flatnonzero(tri_ids[:-1] == tri_ids[1:])
    if len(same) < 5:
        return None
    a_idx = same
    b_idx = same + 1
    # Map quantized endpoint tuples -> node id
    node_map: dict[tuple[int, int], int] = {}
    node_xy: list[np.ndarray] = []
    segs: list[tuple[int, int]] = []
    for ia, ib in zip(a_idx.tolist(), b_idx.tolist()):
        ka = (int(q[ia, 0]), int(q[ia, 1]))
        kb = (int(q[ib, 0]), int(q[ib, 1]))
        if ka not in node_map:
            node_map[ka] = len(node_xy)
            node_xy.append(pts[ia])
        if kb not in node_map:
            node_map[kb] = len(node_xy)
            node_xy.append(pts[ib])
        segs.append((node_map[ka], node_map[kb]))
    n_nodes = len(node_xy)
    parent = list(range(n_nodes))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, w in segs:
        ru, rw = _find(u), _find(w)
        if ru != rw:
            parent[ru] = rw
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n_nodes):
        groups[_find(i)].append(i)
    arr_xy = np.asarray(node_xy, dtype=np.float64)
    cands = []
    for idxs in groups.values():
        if len(idxs) < 6:
            continue
        p = arr_xy[idxs]
        if float(p[:, 0].min()) < cx < float(p[:, 0].max()):
            cands.append(p)
    if not cands:
        return None
    return max(cands, key=lambda p: float(np.ptp(p[:, 0])))


def analyze_avatar(
    body_verts_m: np.ndarray,
    n_angles: int = 36,
    *,
    bone_hints: dict | None = None,
    body_tris: np.ndarray | None = None,
) -> AvatarBodyMap:
    """Measure key anatomical landmarks and radial envelopes from ANY upright Z-up avatar mesh."""
    v = np.asarray(body_verts_m, dtype=np.float64)
    z_min = float(v[:, 2].min())
    z_max = float(v[:, 2].max())
    H = max(z_max - z_min, 0.5)
    angles = np.linspace(-np.pi, np.pi, n_angles, endpoint=False)

    mid_band = _slice_vertices_band(v, z_min + 0.55 * H, z_min + 0.75 * H)
    cx = float(np.median(mid_band[:, 0]))
    cy = float(np.median(mid_band[:, 1]))

    z_crotch = z_min + 0.45 * H
    if body_tris is not None and len(body_tris) > 0:
        # Exact section-loop crotch detection: highest z below 0.58*H with no center torso loop
        found_crotch = False
        for z_try in np.linspace(z_min + 0.35 * H, z_min + 0.56 * H, 42):
            if _slice_center_loop_xy(v, body_tris, float(z_try), cx) is not None:
                z_crotch = float(z_try)
                found_crotch = True
                break
        if not found_crotch:
            z_crotch = z_min + 0.45 * H
    else:
        for z_try in np.linspace(z_min + 0.35 * H, z_min + 0.56 * H, 42):
            band = _slice_vertices_band(v, z_try - 0.008 * H, z_try + 0.008 * H)
            if len(band) >= 10 and np.count_nonzero(np.abs(band[:, 0] - cx) < 0.025 * H) >= 3:
                z_crotch = float(z_try)
                break

    # Scan exact center torso/neck loops from crotch to top of neck (zero arm contamination!)
    loop_rows: list[tuple[float, np.ndarray]] = []
    if body_tris is not None and len(body_tris) > 0:
        for z_try in np.linspace(z_crotch + 0.01 * H, z_min + 0.92 * H, 80):
            lp = _slice_center_loop_xy(v, body_tris, float(z_try), cx)
            if lp is not None:
                loop_rows.append((float(z_try), lp))

    # Detect exact armpit height (where center loop width jumps > 22% as arms join torso) and neck base
    z_armpit = z_min + 0.74 * H
    z_neck_mid = z_min + 0.855 * H
    z_neck_base = z_min + 0.835 * H
    z_neck_top = z_min + 0.885 * H
    armpit_half_x = 0.095 * H
    if len(loop_rows) >= 12:
        lz = np.array([r[0] for r in loop_rows])
        lw = np.array([float(np.ptp(r[1][:, 0])) for r in loop_rows])
        # Waist = narrowest torso loop below 0.72*H
        waist_mask = (lz >= z_crotch + 0.10 * H) & (lz <= z_min + 0.70 * H)
        i_waist = int(np.argmin(np.where(waist_mask, lw, 1e9)))
        # Armpit jump = first sharp width jump above waist (> 1.22x or +22 mm)
        jump_idx = None
        for i in range(max(i_waist + 2, 2), len(lz)):
            if lz[i] > z_min + 0.83 * H:
                break
            if lw[i] > 1.22 * lw[i - 1] and (lw[i] - lw[i - 1]) > 0.016:
                jump_idx = i - 1
                break
        if jump_idx is not None:
            z_armpit = float(lz[jump_idx])
            armpit_half_x = 0.5 * float(lw[jump_idx])
        else:
            below_sh = (lz >= z_crotch + 0.22 * H) & (lz <= z_min + 0.76 * H)
            if np.any(below_sh):
                armpit_half_x = 0.5 * float(np.percentile(lw[below_sh], 85))
        # Neck = narrowest center loop above armpit (< 0.52 * torso width)
        neck_mask = (lz > z_armpit + 0.04 * H) & (lz < z_min + 0.91 * H)
        if np.any(neck_mask):
            i_neck_min = int(np.argmin(np.where(neck_mask, lw, 1e9)))
            z_neck_mid = float(lz[i_neck_min])
            neck_w_min = float(lw[i_neck_min])
            # Walk downward from neck mid to find neck base (where width exceeds 1.38 * neck_w_min)
            nb = z_neck_mid - 0.022 * H
            for j in range(i_neck_min, 0, -1):
                if lw[j] > neck_w_min * 1.42:
                    nb = float(lz[min(j + 1, i_neck_min)])
                    break
            z_neck_base = nb
            z_neck_top = z_neck_mid + 0.024 * H
    else:
        best_neck_w = 1e9
        for z_try in np.linspace(z_min + 0.78 * H, z_min + 0.90 * H, 36):
            band = _slice_vertices_band(v, z_try - 0.006 * H, z_try + 0.006 * H)
            sub = band[np.abs(band[:, 0] - cx) < 0.14 * H]
            if len(sub) < 8:
                continue
            w = float(np.percentile(sub[:, 0], 95) - np.percentile(sub[:, 0], 5))
            if w < best_neck_w:
                best_neck_w = w
                z_neck_mid = float(z_try)
        z_neck_base = z_neck_mid - 0.024 * H
        z_neck_top = z_neck_mid + 0.024 * H

    z_shoulder = z_neck_base - 0.018 * H

    waist_band = _slice_vertices_band(v, z_crotch + 0.14 * H, z_crotch + 0.22 * H)
    waist_core = waist_band[np.abs(waist_band[:, 0] - cx) < 0.15 * H]
    torso_half_x = float(np.percentile(np.abs(waist_core[:, 0] - cx), 96)) if len(waist_core) > 10 else 0.095 * H
    shoulder_half_x = min(max(armpit_half_x * 1.18, torso_half_x * 1.25, 0.095 * H), 0.140 * H)
    if len(loop_rows) < 12:
        armpit_half_x = min(shoulder_half_x * 1.02, 0.115 * H)

    z_hip = z_crotch + 0.055 * H
    z_waist = z_crotch + 0.175 * H
    z_chest = z_crotch + 0.275 * H
    if len(loop_rows) < 12:
        z_armpit = z_shoulder - 0.075 * H
    z_knee = z_min + 0.27 * H
    z_ankle = z_min + 0.055 * H

    # B-06: Detect arm_L / arm_R FIRST using clean armpit_half_x boundary!
    upper = v[v[:, 2] >= z_crotch - 0.10 * H]

    def _detect_arm(sign: float) -> LimbAxis:
        side_key = "L" if sign > 0 else "R"
        bh = bone_hints or {}
        if f"shoulder_{side_key}" in bh and f"hand_{side_key}" in bh:
            sh = np.asarray(bh[f"shoulder_{side_key}"], dtype=np.float64)
            wr = np.asarray(bh[f"hand_{side_key}"], dtype=np.float64)
            return _fit_limb_axis(
                v, sh, wr, angles,
                max_radius=0.072 * H,
                anterior_hint=np.array([0.0, -1.0, 0.0]),
                n_samples=16,
            )
        side_pts = upper[(upper[:, 0] - cx) * sign > max(armpit_half_x + 0.015, shoulder_half_x * 0.96)]
        if len(side_pts) < 12:
            sh = np.array([cx + sign * shoulder_half_x, cy, z_shoulder - 0.015 * H])
            wr = np.array([cx + sign * (shoulder_half_x + 0.22 * H), cy, z_waist - 0.08 * H])
        else:
            # Principal axis along the whole arm (shoulder -> wrist), anchored cleanly at deltoid/shoulder
            lat = (side_pts[:, 0] - cx) * sign
            tip = side_pts[int(np.argmax(lat))]
            prox = side_pts[(lat < np.percentile(lat, 22)) & (side_pts[:, 2] >= z_armpit - 0.01)]
            sh_y = float(np.median(prox[:, 1])) if len(prox) else cy
            sh_z = float(np.percentile(prox[:, 2], 78)) if len(prox) else (z_shoulder - 0.015 * H)
            sh = np.array([cx + sign * (armpit_half_x + 0.018), sh_y, min(sh_z, z_shoulder - 0.005 * H)])
            wr = sh + 0.87 * (tip - sh)
        return _fit_limb_axis(
            v, sh, wr, angles,
            max_radius=0.072 * H,
            anterior_hint=np.array([0.0, -1.0, 0.0]),
            n_samples=16,
        )

    arm_L = _detect_arm(1.0)
    arm_R = _detect_arm(-1.0)

    # Build arm exclusion mask so torso fallback scan NEVER grabs hanging upper arms (B-06)
    arm_mask = np.zeros(len(v), dtype=bool)
    for limb, sign in ((arm_L, 1.0), (arm_R, -1.0)):
        rel = v - limb.origin[None, :]
        s_c = rel @ limb.axis
        u_c = rel @ limb.frame_u
        v_c = rel @ limb.frame_v
        r_c = np.hypot(u_c, v_c)
        r_arm_cap = float(np.percentile(limb.radii, 92)) + 0.020
        lat_ok = (v[:, 0] - cx) * sign > armpit_half_x * 0.96
        s_ok = (s_c >= -0.01) & (s_c <= limb.length + 0.12)
        z_ok = v[:, 2] <= z_armpit + 0.025 * H
        arm_mask |= (lat_ok & s_ok & z_ok & (r_c <= max(r_arm_cap, 0.072 * H)))

    v_torso_only = v[~arm_mask]
    if len(v_torso_only) < 64:
        v_torso_only = v

    torso_z = np.linspace(z_crotch - 0.03 * H, z_neck_base + 0.01 * H, 28)
    torso_centers = np.zeros((len(torso_z), 2), dtype=np.float64)
    torso_radii = np.zeros((len(torso_z), n_angles), dtype=np.float64)
    torso_rx = np.zeros(len(torso_z), dtype=np.float64)
    torso_ry = np.zeros(len(torso_z), dtype=np.float64)
    for k, z0 in enumerate(torso_z):
        # Prefer exact central section loop below armpit (100% immune to hanging arms!)
        pts_2d = None
        if body_tris is not None and len(body_tris) > 0 and z0 <= z_armpit + 0.005:
            pts_2d = _slice_center_loop_xy(v, body_tris, float(z0), cx)
        if pts_2d is not None and len(pts_2d) >= 8:
            c_xy = np.array([cx, float(0.5 * (pts_2d[:, 1].min() + pts_2d[:, 1].max()))], dtype=np.float64)
            torso_centers[k] = c_xy
            torso_radii[k] = _radial_profile_2d(pts_2d, c_xy, angles, fallback_r=0.11 * H)
            torso_rx[k] = float(np.percentile(np.abs(pts_2d[:, 0] - c_xy[0]), 97))
            torso_ry[k] = float(np.percentile(np.abs(pts_2d[:, 1] - c_xy[1]), 97))
        else:
            band = _slice_vertices_band(v_torso_only, z0 - 0.012 * H, z0 + 0.012 * H)
            # Above armpit, cap smoothly at shoulder_half_x; below armpit cap at armpit_half_x
            cap_x = (armpit_half_x + 0.030) if z0 > z_armpit else (armpit_half_x * 1.06)
            core = _isolate_torso_band(band, cx, cap_x)
            c_xy = np.array([cx, float(np.median(core[:, 1])) if len(core) else cy], dtype=np.float64)
            torso_centers[k] = c_xy
            torso_radii[k] = _radial_profile_2d(core[:, :2], c_xy, angles, fallback_r=0.11 * H)
            if len(core) >= 8:
                torso_rx[k] = float(np.percentile(np.abs(core[:, 0] - c_xy[0]), 96))
                torso_ry[k] = float(np.percentile(np.abs(core[:, 1] - c_xy[1]), 96))
            else:
                torso_rx[k] = armpit_half_x
                torso_ry[k] = 0.08 * H
    for _ in range(2):
        if len(torso_z) >= 5:
            torso_rx[1:-1] = 0.25 * torso_rx[:-2] + 0.5 * torso_rx[1:-1] + 0.25 * torso_rx[2:]
            torso_ry[1:-1] = 0.25 * torso_ry[:-2] + 0.5 * torso_ry[1:-1] + 0.25 * torso_ry[2:]
            torso_centers[1:-1] = 0.25 * torso_centers[:-2] + 0.5 * torso_centers[1:-1] + 0.25 * torso_centers[2:]

    neck_z = np.linspace(z_neck_base, z_neck_top, 8)
    neck_centers = np.zeros((len(neck_z), 2), dtype=np.float64)
    neck_radii = np.zeros((len(neck_z), n_angles), dtype=np.float64)
    for k, z0 in enumerate(neck_z):
        lp = _slice_center_loop_xy(v, body_tris, float(z0), cx) if (body_tris is not None and len(body_tris) > 0) else None
        if lp is not None and len(lp) >= 6 and float(np.ptp(lp[:, 0])) < 0.16 * H:
            c_xy = np.array([cx, float(0.5 * (lp[:, 1].min() + lp[:, 1].max()))], dtype=np.float64)
            neck_centers[k] = c_xy
            neck_radii[k] = _radial_profile_2d(lp, c_xy, angles, fallback_r=0.036 * H)
        else:
            band = _slice_vertices_band(v_torso_only, z0 - 0.008 * H, z0 + 0.008 * H)
            core = band[np.abs(band[:, 0] - cx) < 0.075 * H]
            c_xy = np.array([cx, float(np.median(core[:, 1])) if len(core) else cy], dtype=np.float64)
            neck_centers[k] = c_xy
            neck_radii[k] = _radial_profile_2d(core[:, :2], c_xy, angles, fallback_r=0.036 * H)

    def _detect_leg(sign: float) -> LimbAxis:
        lower = v[(v[:, 2] >= z_ankle) & (v[:, 2] <= z_crotch + 0.02 * H) & ((v[:, 0] - cx) * sign > 0.005)]
        if len(lower) < 12:
            hip_pt = np.array([cx + sign * 0.055 * H, cy, z_crotch + 0.01 * H])
            ank_pt = np.array([cx + sign * 0.055 * H, cy, z_ankle])
        else:
            top_pts = lower[lower[:, 2] >= z_crotch - 0.04 * H]
            bot_pts = lower[lower[:, 2] <= z_ankle + 0.05 * H]
            hip_pt = np.array([float(np.median(top_pts[:, 0])), float(np.median(top_pts[:, 1])), z_crotch + 0.01 * H])
            ank_pt = np.array([float(np.median(bot_pts[:, 0])), float(np.median(bot_pts[:, 1])), z_ankle])
        return _fit_limb_axis(
            v, hip_pt, ank_pt, angles,
            max_radius=0.108 * H,
            anterior_hint=np.array([0.0, -1.0, 0.0]),
            n_samples=16,
        )

    return AvatarBodyMap(
        z_min=z_min, z_max=z_max, height=H, center_xy=np.array([cx, cy], dtype=np.float64),
        z_ankle=z_ankle, z_knee=z_knee, z_crotch=z_crotch, z_hip=z_hip,
        z_waist=z_waist, z_chest=z_chest, z_armpit=z_armpit, z_shoulder=z_shoulder,
        z_neck_base=z_neck_base, z_neck_top=z_neck_top,
        torso_z=torso_z, torso_centers=torso_centers, torso_radii=torso_radii,
        neck_z=neck_z, neck_centers=neck_centers, neck_radii=neck_radii,
        arm_L=arm_L, arm_R=arm_R,
        leg_L=_detect_leg(1.0), leg_R=_detect_leg(-1.0),
        angles=angles,
        torso_rx=torso_rx, torso_ry=torso_ry, armpit_half_x=armpit_half_x,
    )


def _sample_cylindrical_surface(
    z_grid: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    angles: np.ndarray,
    z_query: np.ndarray,
    theta_query: np.ndarray,
    offset_m: float,
) -> np.ndarray:
    zc = np.clip(z_query, z_grid[0], z_grid[-1])
    idx = np.clip(np.searchsorted(z_grid, zc, side="right") - 1, 0, len(z_grid) - 2)
    z0, z1 = z_grid[idx], z_grid[idx + 1]
    fz = (zc - z0) / np.maximum(z1 - z0, 1e-8)
    cx = centers[idx, 0] * (1.0 - fz) + centers[idx + 1, 0] * fz
    cy = centers[idx, 1] * (1.0 - fz) + centers[idx + 1, 1] * fz

    m = len(angles)
    th_wrapped = (theta_query + np.pi) % (2.0 * np.pi) - np.pi
    pos_f = (th_wrapped + np.pi) / (2.0 * np.pi) * m
    a0 = np.floor(pos_f).astype(np.int32) % m
    a1 = (a0 + 1) % m
    fa = pos_f - np.floor(pos_f)
    r0 = radii[idx, a0] * (1.0 - fa) + radii[idx, a1] * fa
    r1 = radii[idx + 1, a0] * (1.0 - fa) + radii[idx + 1, a1] * fa
    r = r0 * (1.0 - fz) + r1 * fz + offset_m
    return np.column_stack([cx + r * np.cos(th_wrapped), cy + r * np.sin(th_wrapped), z_query])


def _sample_limb_surface(
    limb: LimbAxis,
    angles: np.ndarray,
    s_query: np.ndarray,
    theta_query: np.ndarray,
    offset_m: float,
) -> np.ndarray:
    sc = np.clip(s_query, limb.s_samples[0], limb.s_samples[-1])
    idx = np.clip(np.searchsorted(limb.s_samples, sc, side="right") - 1, 0, len(limb.s_samples) - 2)
    s0, s1 = limb.s_samples[idx], limb.s_samples[idx + 1]
    fs = (sc - s0) / np.maximum(s1 - s0, 1e-8)
    ctr = limb.centers[idx] * (1.0 - fs[:, None]) + limb.centers[idx + 1] * fs[:, None]
    over_hi = np.maximum(s_query - limb.s_samples[-1], 0.0)
    over_lo = np.minimum(s_query - limb.s_samples[0], 0.0)
    ctr = ctr + (over_hi + over_lo)[:, None] * limb.axis[None, :]

    m = len(angles)
    th_wrapped = (theta_query + np.pi) % (2.0 * np.pi) - np.pi
    pos_f = (th_wrapped + np.pi) / (2.0 * np.pi) * m
    a0 = np.floor(pos_f).astype(np.int32) % m
    a1 = (a0 + 1) % m
    fa = pos_f - np.floor(pos_f)
    r0 = limb.radii[idx, a0] * (1.0 - fa) + limb.radii[idx, a1] * fa
    r1 = limb.radii[idx + 1, a0] * (1.0 - fa) + limb.radii[idx + 1, a1] * fa
    r = r0 * (1.0 - fs) + r1 * fs + offset_m
    rad_vec = (r * np.cos(th_wrapped))[:, None] * limb.frame_u[None, :] + (r * np.sin(th_wrapped))[:, None] * limb.frame_v[None, :]
    return ctr + rad_vec


def _detect_side(piece_id: str, piece_label: str, existing_x0_m: np.ndarray | None, avatar: AvatarBodyMap | None) -> tuple[bool, bool]:
    """Detect left (+X) vs right (-X): existing 3D placement X first (geometry never lies), then ID/label."""
    if existing_x0_m is not None and avatar is not None and len(existing_x0_m):
        mx = float(np.mean(existing_x0_m[:, 0])) - avatar.center_xy[0]
        if mx > 0.045:
            return True, False
        if mx < -0.045:
            return False, True
    pid_lo = piece_id.lower()
    id_l = bool(re.search(r"(\b|_|-)(l|left)(\b|_|-|$)", pid_lo))
    id_r = bool(re.search(r"(\b|_|-)(r|right)(\b|_|-|$)", pid_lo))
    if id_l != id_r:
        return id_l, id_r
    lbl = piece_label.lower()
    lbl_l = "左" in lbl or bool(re.search(r"(\b|_|-)(l|left)(\b|_|-|$)", lbl))
    lbl_r = "右" in lbl or bool(re.search(r"(\b|_|-)(r|right)(\b|_|-|$)", lbl))
    if lbl_l != lbl_r:
        return lbl_l, lbl_r
    return False, False


def infer_piece_slot(
    piece_id: str,
    piece_label: str = "",
    existing_x0_m: np.ndarray | None = None,
    avatar: AvatarBodyMap | None = None,
    layer_hint: int | None = None,
) -> dict:
    """Heuristically infer region & layer for any panel; never hardcodes a garment recipe."""
    tag = f"{piece_id} {piece_label}".lower()
    is_left, is_right = _detect_side(piece_id, piece_label, existing_x0_m, avatar)

    if layer_hint is not None:
        layer = int(layer_hint)
    elif any(k in tag for k in ("liner", "inner", "under", "tunic", "bag", "shield", "facing", "zip", "里", "内", "底领", "袋布", "挂面", "拉链")):
        layer = 0
    elif any(k in tag for k in ("tab", "loop", "扣袢", "裤耳")):
        layer = 2
    else:
        layer = 1

    if any(k in tag for k in _SUBORDINATE_KEYWORDS):
        region = "ATTACHED"
    elif any(k in tag for k in ("cuff", "克夫", "袖口")):
        region = "CUFF_L" if is_left else ("CUFF_R" if is_right else "CUFF_L")
    elif any(k in tag for k in ("sleeve", "袖")):
        region = "ARM_L" if is_left else ("ARM_R" if is_right else "ARM_L")
    elif any(k in tag for k in ("yoke", "过肩", "育克")) and not any(k in tag for k in ("skirt", "腰", "下摆", "long")):
        region = "YOKE"
    elif any(k in tag for k in ("collar", "stand", "neck", "领")) or (piece_id.lower() == "band"):
        region = "COLLAR"
    elif any(k in tag for k in ("waistband", "腰头", "腰带")):
        region = "WAISTBAND"
    elif any(k in tag for k in ("skirt", "long-center", "long-side", "long-bridge", "short-left", "裙", "长摆", "斜摆")):
        if "back" in tag or "后" in tag:
            region = "SKIRT_BACK_L" if is_left else ("SKIRT_BACK_R" if is_right else "SKIRT_BACK")
        else:
            region = "SKIRT_FRONT_L" if is_left else ("SKIRT_FRONT_R" if is_right else "SKIRT_FRONT")
    elif any(k in tag for k in ("pants", "trouser", "裤")):
        if "back" in tag or "后" in tag:
            region = "LEG_BACK_L" if is_left else ("LEG_BACK_R" if is_right else "LEG_BACK_L")
        else:
            region = "LEG_FRONT_L" if is_left else ("LEG_FRONT_R" if is_right else "LEG_FRONT_L")
    elif any(k in tag for k in ("back", "后")):
        if is_left:
            region = "TORSO_BACK_L"
        elif is_right:
            region = "TORSO_BACK_R"
        else:
            region = "TORSO_BACK"
    elif any(k in tag for k in ("front", "outer", "前")):
        if is_left:
            region = "TORSO_FRONT_L"
        elif is_right:
            region = "TORSO_FRONT_R"
        else:
            region = "TORSO_FRONT"
    else:
        if existing_x0_m is not None and avatar is not None:
            mz = float(np.mean(existing_x0_m[:, 2]))
            my = float(np.mean(existing_x0_m[:, 1])) - avatar.center_xy[1]
            if mz < avatar.z_crotch:
                region = ("LEG_BACK_L" if is_left else "LEG_BACK_R") if my > 0 else ("LEG_FRONT_L" if is_left else "LEG_FRONT_R")
            elif my > 0:
                region = "TORSO_BACK_L" if is_left else ("TORSO_BACK_R" if is_right else "TORSO_BACK")
            else:
                region = "TORSO_FRONT_L" if is_left else ("TORSO_FRONT_R" if is_right else "TORSO_FRONT")
        else:
            region = "TORSO_FRONT"

    return {
        "region": region,
        "layer": layer,
        "clearance_mm": 12.0,
        "layer_step_mm": 8.0,
        "wrap_scale": 1.0,
        "z_shift_mm": 0.0,
    }


def _panel_uv(rest_xy_m: np.ndarray, grain_xy: np.ndarray, *, strip_mode: bool = False):
    """Return local (u=circumferential/width, v=axial/height) in metres."""
    g = np.asarray(grain_xy, dtype=np.float64)
    gn = float(np.linalg.norm(g))
    g = g / gn if gn > 1e-12 else np.array([0.0, 1.0])
    u_axis = np.array([g[1], -g[0]], dtype=np.float64)
    u = rest_xy_m @ u_axis
    v = rest_xy_m @ g
    if strip_mode and float(np.ptp(v)) > float(np.ptp(u)) * 1.15:
        u, v = v, -u
    return u, v


def _wrap_panel_candidate(
    rest_xy_m: np.ndarray,
    grain_xy: np.ndarray,
    avatar: AvatarBodyMap,
    slot: dict,
    *,
    flip_u: bool = False,
    flip_v: bool = False,
    collar_center: float | None = None,
    has_self_seam: bool = False,
    existing_x0_m: np.ndarray | None = None,
) -> np.ndarray:
    region = str(slot.get("region", "TORSO_FRONT")).upper()
    layer = int(slot.get("_eff_layer", slot.get("layer", 1)))
    clearance = float(slot.get("clearance_mm", 12.0)) * 0.001
    layer_step = float(slot.get("layer_step_mm", 8.0)) * 0.001
    wrap_scale = float(slot.get("wrap_scale", 1.0))
    z_shift = float(slot.get("z_shift_mm", 0.0)) * 0.001
    offset_m = clearance + max(0, layer) * layer_step

    if region == "KEEP" and existing_x0_m is not None:
        return np.asarray(existing_x0_m, dtype=np.float64).copy()

    strip_mode = region in ("COLLAR", "CUFF_L", "CUFF_R", "WAISTBAND")
    u, v = _panel_uv(rest_xy_m, grain_xy, strip_mode=strip_mode)
    if flip_u:
        u = -u
    if flip_v:
        v = -v

    u_mid = 0.5 * (u.min() + u.max())
    u_rel = u - u_mid
    u_span = max(float(np.ptp(u)), 1e-4)
    v_min, v_max = float(v.min()), float(v.max())
    v_span = max(v_max - v_min, 1e-4)
    v_frac = (v - v_min) / v_span

    def _wrap_torso(theta_center: float, z_top: float, max_arc: float = 2.8, min_arc: float = 0.0, flare_bottom: float = 0.0):
        z_q = z_top - (v_max - v) + z_shift
        z_lo = float(np.clip(z_q.min(), avatar.torso_z[0], avatar.torso_z[-1]))
        z_hi = float(np.clip(z_q.max(), avatar.torso_z[0], avatar.torso_z[-1]))
        band_mask = (avatar.torso_z >= z_lo - 0.03) & (avatar.torso_z <= z_hi + 0.03)
        if not np.any(band_mask):
            band_mask = np.ones(len(avatar.torso_z), dtype=bool)
        # Smooth isometric elliptical cylinder envelope across the panel's vertical span:
        # avoids bumpy raw heightfield jumps (which crush/stretch triangles) while staying outside the body!
        if avatar.torso_rx is not None and avatar.torso_ry is not None:
            rx_env = float(np.percentile(avatar.torso_rx[band_mask], 95)) + offset_m
            ry_env = float(np.percentile(avatar.torso_ry[band_mask], 95)) + offset_m
            # B-06: clamp TORSO lateral semi-axis cleanly inside the armpit gap (below shoulder line)
            if region.startswith("TORSO_") and not region.endswith("WRAP"):
                rx_cap = avatar.armpit_half_x + offset_m + 0.012
                rx_env = min(rx_env, max(rx_cap, 0.135))
        else:
            r_max = float(np.percentile(avatar.torso_radii[band_mask], 95)) + offset_m
            rx_env = r_max
            ry_env = r_max * 0.80
        # Ramanujan approx ellipse perimeter -> exact effective radius so arc length == flat u!
        r_arc = max(0.5 * (rx_env + ry_env), 0.06)
        # For tube wraps with self-seam, ensure radius is wide enough that panel doesn't self-overlap (> 336 deg)
        is_tube_region = region in ("TORSO_WRAP", "SKIRT_WRAP", "WAISTBAND")
        if has_self_seam and is_tube_region:
            min_r_no_overlap = u_span / math.radians(334.0)
            if min_r_no_overlap > r_arc:
                scale_r = min_r_no_overlap / r_arc
                rx_env *= scale_r
                ry_env *= scale_r
                r_arc = min_r_no_overlap
        d_theta = (u_rel * wrap_scale) / max(r_arc, 0.05)
        span_rad = float(np.ptp(d_theta))
        # B-05: Only force 332 deg full-tube wrap on genuine tube regions with a real full-width self-seam!
        if has_self_seam and is_tube_region:
            # Never stretch circumferentially beyond 1.18x when closing a tube; let sew_first pull negative ease cleanly
            target = min(math.radians(332.0), span_rad * 1.18)
            if span_rad > math.radians(334.0):
                target = math.radians(334.0)
            d_theta = d_theta * (target / max(span_rad, 1e-4))
        else:
            # Cap arc cleanly without crushing (>0.85x) or over-stretching (<1.15x) flat pattern width
            if span_rad > max_arc:
                # Instead of compressing edges below 0.85x, gently expand ellipse radius so arc fits isometrically
                req_scale = span_rad / max(max_arc, 1e-4)
                if req_scale > 1.12:
                    grow = min(req_scale / 1.08, 1.35)
                    rx_env *= grow
                    ry_env *= grow
                    r_arc *= grow
                    d_theta = (u_rel * wrap_scale) / max(r_arc, 0.05)
                    span_rad = float(np.ptp(d_theta))
                if span_rad > max_arc:
                    d_theta = d_theta * (max_arc / max(span_rad, 1e-4))
            elif min_arc > 0.0 and span_rad < min_arc:
                # Gentle stretch cap (<= 1.12x) so narrow panels stay nearly isometric
                target = min(min_arc, span_rad * 1.12)
                d_theta = d_theta * (target / max(span_rad, 1e-4))
        theta = theta_center + d_theta
        # Smoothly varying Z-tapered elliptical torso shell:
        # follows bust/hip fullness while tapering cleanly in depth over the upper chest/shoulder slope
        # so front & back shoulder seams start close without crushing triangles!
        zc = np.clip(z_q, avatar.torso_z[0], avatar.torso_z[-1])
        cx_q = np.interp(zc, avatar.torso_z, avatar.torso_centers[:, 0])
        cy_q = np.interp(zc, avatar.torso_z, avatar.torso_centers[:, 1])
        if avatar.torso_rx is not None and avatar.torso_ry is not None:
            rx_z = np.interp(zc, avatar.torso_z, avatar.torso_rx) + offset_m
            ry_z = np.interp(zc, avatar.torso_z, avatar.torso_ry) + offset_m
            # Keep rx smooth (no sudden waist pinch) while allowing ry to taper naturally at the shoulders!
            rx_q = 0.55 * rx_env + 0.45 * np.minimum(rx_z, rx_env * 1.05)
            ry_q = 0.35 * ry_env + 0.65 * np.minimum(ry_z, ry_env * 1.05)
            # Gently slope top shoulder region (above z_armpit) inward in Y toward shoulder centerline
            sh_w = np.clip((z_q - (avatar.z_armpit + 0.02)) / max(avatar.z_shoulder - avatar.z_armpit, 0.05), 0.0, 1.0)
            ry_q = ry_q * (1.0 - 0.38 * sh_w)
            ry_q = np.maximum(ry_q, 0.052 + offset_m)
        else:
            rx_q = np.full_like(z_q, rx_env)
            ry_q = np.full_like(z_q, ry_env)
        # Conical flare for skirts (developable cone -> near-isometric!)
        extra_r = flare_bottom * (1.0 - v_frac) if flare_bottom > 0.0 else 0.0
        ct, st = np.cos(theta), np.sin(theta)
        ell_x = (rx_q + extra_r) * ct
        ell_y = (ry_q + extra_r) * st
        ell_r = np.hypot(ell_x, ell_y)
        # Check raw clearance gently; only nudge slightly above smooth ellipse if bust/hip pokes out
        raw_pts = _sample_cylindrical_surface(avatar.torso_z, avatar.torso_centers, avatar.torso_radii, avatar.angles, z_q, theta, offset_m)
        raw_r = np.hypot(raw_pts[:, 0] - cx_q, raw_pts[:, 1] - cy_q)
        final_r = np.maximum(ell_r, np.minimum(raw_r, ell_r * 1.12))
        if flare_bottom > 0.0:
            final_r = np.maximum(final_r, ell_r)
        return np.column_stack([cx_q + final_r * ct, cy_q + final_r * st, z_q])

    if region in ("ARM_L", "ARM_R", "CUFF_L", "CUFF_R"):
        is_left = region.endswith("_L")
        limb = avatar.arm_L if is_left else avatar.arm_R
        is_cuff = region.startswith("CUFF")
        if is_cuff:
            s_top = max(limb.length - v_span, limb.length * 0.80)
            s_q = s_top + (1.0 - v_frac) * v_span
        else:
            # Preserve exact axial 1:1 sleeve length along arm axis (no axial squashing!)
            s_q = 0.008 + (v_max - v)
        top_angle = float(math.atan2(limb.frame_v[2], limb.frame_u[2]))
        # Compute smooth linear-tapered frustum radius along the arm so sleeve wrap is developable & near-isometric!
        s_lo = float(np.clip(s_q.min(), limb.s_samples[0], limb.s_samples[-1]))
        s_hi = float(np.clip(s_q.max(), limb.s_samples[0], limb.s_samples[-1]))
        r_per_s = np.percentile(limb.radii, 92, axis=1) + offset_m
        r_prox = float(np.interp(s_lo + 0.12 * max(s_hi - s_lo, 0.05), limb.s_samples, r_per_s))
        r_dist = float(np.interp(s_hi, limb.s_samples, r_per_s))
        # Clamp taper gently so wrist never collapses and bicep stays outside upper arm
        r_prox = max(r_prox, 0.048 + offset_m)
        r_dist = max(min(r_dist, r_prox), 0.032 + offset_m)
        # Ensure widest sleeve width never overlaps itself (> 334 deg)
        min_r_prox = u_span / math.radians(334.0)
        if min_r_prox > r_prox:
            r_prox = min_r_prox
            r_dist = max(r_dist, min_r_prox * 0.72)
        t_s = np.clip((s_q - s_lo) / max(s_hi - s_lo, 1e-4), 0.0, 1.0)
        r_s = r_prox * (1.0 - t_s) + r_dist * t_s
        # Isometric arc-length mapping: d_theta = u_rel / r(s) -> L3/L0 ≈ 1.00 everywhere!
        # Clamp |d_theta| <= 167 deg so edges never cross on the underside of the arm.
        d_theta = np.clip((u_rel * wrap_scale) / np.maximum(r_s, 0.032), -math.radians(167.0), math.radians(167.0))
        theta = top_angle + d_theta
        # Follow the smooth elbow-bent limb centerline (limb.centers smoothed along s)
        # so bent A-pose elbows/forearms NEVER poke through the underside of the sleeve tube!
        c_sm = limb.centers.copy()
        for _ in range(3):
            if len(c_sm) >= 5:
                c_sm[1:-1] = 0.25 * c_sm[:-2] + 0.5 * c_sm[1:-1] + 0.25 * c_sm[2:]
        sc_clamped = np.clip(s_q, limb.s_samples[0], limb.s_samples[-1])
        ctr = np.column_stack([
            np.interp(sc_clamped, limb.s_samples, c_sm[:, d]) for d in range(3)
        ])
        over_hi = np.maximum(s_q - limb.s_samples[-1], 0.0)
        over_lo = np.minimum(s_q - limb.s_samples[0], 0.0)
        end_dir = c_sm[-1] - c_sm[max(0, len(c_sm) - 3)]
        end_dir /= max(float(np.linalg.norm(end_dir)), 1e-6)
        start_dir = c_sm[min(2, len(c_sm) - 1)] - c_sm[0]
        start_dir /= max(float(np.linalg.norm(start_dir)), 1e-6)
        ctr = ctr + over_hi[:, None] * end_dir[None, :] + over_lo[:, None] * start_dir[None, :]
        # Slightly expand radius around the elbow bend (+5 mm) so the open underarm seam always sits outside the arm
        r_s_safe = r_s + (0.005 if not is_cuff else 0.0)
        rad_vec = (r_s_safe * np.cos(theta))[:, None] * limb.frame_u[None, :] + (r_s_safe * np.sin(theta))[:, None] * limb.frame_v[None, :]
        pts = ctr + rad_vec
        if not is_cuff:
            # Gentle deltoid cap tilt (<= 14 mm, smooth C1) toward shoulder without stretching sleeve cap
            cap_w = np.clip((v_frac - 0.76) / 0.24, 0.0, 1.0) ** 1.6
            if np.any(cap_w > 0.0):
                sign = 1.0 if is_left else -1.0
                inward_dir = -start_dir * 0.35 + np.array([-sign * 0.75, 0.0, 0.45], dtype=np.float64)
                inward_dir /= max(float(np.linalg.norm(inward_dir)), 1e-6)
                crown_center = np.clip(1.0 - np.abs(d_theta) / math.radians(110.0), 0.0, 1.0)
                cup_pull = (0.014 * cap_w * (0.4 + 0.6 * crown_center))[:, None] * inward_dir[None, :]
                pts = pts + cup_pull
        return pts

    if region == "COLLAR":
        z_bot = avatar.z_neck_base + z_shift
        z_q = z_bot + (v - v_min)
        # Use narrowest true neck slice (never head/chin or shoulders!)
        slice_r = np.percentile(avatar.neck_radii, 90, axis=1)
        r_neck_body = float(np.min(slice_r)) if len(slice_r) else 0.054
        r_neck_body = float(np.clip(r_neck_body, 0.042, 0.068))
        r_neck = max(r_neck_body + offset_m, u_span / math.radians(342.0))
        d_theta = np.clip((u_rel * wrap_scale) / max(r_neck, 0.045), -math.radians(171.0), math.radians(171.0))
        tc = (0.5 * np.pi) if collar_center is None else collar_center
        theta = tc - d_theta
        zc = np.clip(z_q, avatar.neck_z[0], avatar.neck_z[-1])
        cx_q = np.interp(zc, avatar.neck_z, avatar.neck_centers[:, 0])
        cy_q = np.interp(zc, avatar.neck_z, avatar.neck_centers[:, 1])
        return np.column_stack([cx_q + r_neck * np.cos(theta), cy_q + r_neck * np.sin(theta), z_q])

    z_torso_top = max(avatar.z_shoulder + 0.018, avatar.z_neck_base - 0.004)
    if region == "YOKE":
        return _wrap_torso(0.5 * np.pi, avatar.z_neck_base - 0.002 + z_shift, max_arc=math.radians(170.0))
    if region == "TORSO_FRONT":
        return _wrap_torso(-0.5 * np.pi, z_torso_top, max_arc=math.radians(172.0), min_arc=math.radians(156.0))
    if region == "TORSO_BACK":
        return _wrap_torso(0.5 * np.pi, z_torso_top, max_arc=math.radians(172.0), min_arc=math.radians(156.0))
    if region == "TORSO_FRONT_L":
        return _wrap_torso(-0.26 * np.pi, z_torso_top, max_arc=math.radians(90.0), min_arc=math.radians(74.0))
    if region == "TORSO_FRONT_R":
        return _wrap_torso(-0.74 * np.pi, z_torso_top, max_arc=math.radians(90.0), min_arc=math.radians(74.0))
    if region == "TORSO_BACK_L":
        return _wrap_torso(0.26 * np.pi, z_torso_top, max_arc=math.radians(90.0), min_arc=math.radians(74.0))
    if region == "TORSO_BACK_R":
        return _wrap_torso(0.74 * np.pi, z_torso_top, max_arc=math.radians(90.0), min_arc=math.radians(74.0))
    if region == "TORSO_WRAP":
        return _wrap_torso(-0.5 * np.pi, z_torso_top, max_arc=math.radians(335.0))
    if region == "WAISTBAND":
        return _wrap_torso(-0.5 * np.pi, avatar.z_waist + 0.02 + z_shift, max_arc=math.radians(335.0))
    if region.startswith("SKIRT_"):
        skirt_centers = {
            "SKIRT_FRONT": (-0.5 * np.pi, math.radians(168.0)),
            "SKIRT_BACK": (0.5 * np.pi, math.radians(168.0)),
            "SKIRT_FRONT_L": (-0.25 * np.pi, math.radians(92.0)),
            "SKIRT_FRONT_R": (-0.75 * np.pi, math.radians(92.0)),
            "SKIRT_BACK_L": (0.25 * np.pi, math.radians(92.0)),
            "SKIRT_BACK_R": (0.75 * np.pi, math.radians(92.0)),
            "SKIRT_WRAP": (-0.5 * np.pi, math.radians(335.0)),
        }
        tc, ma = skirt_centers.get(region, (-0.5 * np.pi, math.radians(168.0)))
        if existing_x0_m is not None and region in ("SKIRT_FRONT", "SKIRT_BACK"):
            rel_xy = existing_x0_m[:, :2].mean(axis=0) - avatar.center_xy
            if float(np.linalg.norm(rel_xy)) > 0.03:
                tc = float(math.atan2(rel_xy[1], rel_xy[0]))
        return _wrap_torso(tc, avatar.z_waist + z_shift, max_arc=ma, flare_bottom=0.055)
    if region.startswith("LEG_"):
        is_left = region.endswith("_L")
        limb = avatar.leg_L if is_left else avatar.leg_R
        z_q = (avatar.z_waist + 0.01 + z_shift) - (v_max - v)
        s_q = limb.origin[2] - z_q
        r_med = float(np.percentile(limb.radii, 70)) + offset_m
        if region in ("LEG_L", "LEG_R"):
            d_theta = np.clip((u_rel * wrap_scale) / max(r_med, 0.06), -math.radians(168.0), math.radians(168.0))
            if has_self_seam:
                d_theta = d_theta * (math.radians(332.0) / max(float(np.ptp(d_theta)), 1e-4))
            theta_leg = d_theta
            pelvis_tc = 0.0 if is_left else np.pi
            pelvis_arc = math.radians(168.0)
        elif "FRONT" in region:
            d_theta = np.clip((u_rel * wrap_scale) / max(r_med, 0.06), -math.radians(84.0), math.radians(84.0))
            theta_leg = d_theta
            pelvis_tc = -0.25 * np.pi if is_left else -0.75 * np.pi
            pelvis_arc = math.radians(86.0)
        else:
            d_theta = np.clip((u_rel * wrap_scale) / max(r_med, 0.06), -math.radians(84.0), math.radians(84.0))
            theta_leg = np.pi + d_theta
            pelvis_tc = 0.25 * np.pi if is_left else 0.75 * np.pi
            pelvis_arc = math.radians(86.0)

        pts_leg = _sample_limb_surface(limb, avatar.angles, s_q, theta_leg, offset_m)
        # Smooth pelvis-to-leg transition above crotch so waist/hip rise NEVER cuts into pelvis!
        z_lo = avatar.z_crotch - 0.025
        z_hi = avatar.z_crotch + 0.045
        if np.any(z_q > z_lo):
            pts_pelvis = _wrap_torso(pelvis_tc, avatar.z_waist + 0.01 + z_shift, max_arc=pelvis_arc)
            t_blend = np.clip((z_q - z_lo) / max(z_hi - z_lo, 1e-4), 0.0, 1.0)
            w = 0.5 - 0.5 * np.cos(np.pi * t_blend)
            pts_leg = pts_leg * (1.0 - w[:, None]) + pts_pelvis * w[:, None]
        return pts_leg
    return _wrap_torso(-0.5 * np.pi, avatar.z_shoulder, max_arc=math.radians(170.0))


def _place_attached_panel(
    rest_xy_m: np.ndarray,
    sewn_local_pts_2d: np.ndarray,
    sewn_parent_pts_3d: np.ndarray,
    parent_centroid_3d: np.ndarray,
    avatar: AvatarBodyMap,
    radial_offset_m: float,
    fold_inward: bool = False,
    existing_x0_m: np.ndarray | None = None,
) -> np.ndarray:
    """Place a trim/facing/hem/zipper/pocket panel cleanly aligned with its sewn parent 3D boundary."""
    if len(sewn_local_pts_2d) < 2:
        c2 = rest_xy_m.mean(axis=0)
        c3 = sewn_parent_pts_3d.mean(axis=0)
        rel = rest_xy_m - c2[None, :]
        return c3[None, :] + np.column_stack([rel[:, 0], np.zeros(len(rel)), rel[:, 1]])

    p_mean = sewn_local_pts_2d.mean(axis=0)
    q_mean = sewn_parent_pts_3d.mean(axis=0)
    P2 = sewn_local_pts_2d - p_mean[None, :]
    Q = sewn_parent_pts_3d - q_mean[None, :]

    _, s_vals, vt_2 = np.linalg.svd(P2, full_matrices=False)
    is_collinear = len(s_vals) < 2 or s_vals[1] < 0.08 * max(s_vals[0], 1e-12)

    if not is_collinear:
        cov = P2.T @ P2 + 1e-10 * np.eye(2)
        M = np.linalg.solve(cov, P2.T @ Q)
        U_s, _, Vt_s = np.linalg.svd(M, full_matrices=False)
        R = U_s @ Vt_s
        pts = q_mean[None, :] + (rest_xy_m - p_mean[None, :]) @ R
    else:
        # Rank-1 straight sewn edge: preserve exact seam tangent t_2d -> t_3d,
        # and orient perpendicular axis tangent to the avatar surface!
        t2 = vt_2[0]  # unit 2D seam axis
        n2 = np.array([-t2[1], t2[0]], dtype=np.float64)
        proj_1d = P2 @ t2
        denom = float(np.dot(proj_1d, proj_1d)) + 1e-12
        t3_raw = (proj_1d[:, None] * Q).sum(axis=0) / denom
        t3_norm = float(np.linalg.norm(t3_raw))
        t3 = t3_raw / t3_norm if t3_norm > 1e-8 else np.array([0.0, 0.0, 1.0])

        r_xy = q_mean[:2] - avatar.center_xy
        rn = float(np.linalg.norm(r_xy))
        r_hat = np.array([r_xy[0] / rn, r_xy[1] / rn, 0.0]) if rn > 1e-4 else np.array([0.0, -1.0, 0.0])
        b3 = np.cross(r_hat, t3)
        bn = float(np.linalg.norm(b3))
        if bn < 1e-4:
            b3 = np.cross(np.array([0.0, 0.0, 1.0]), t3)
            bn = max(float(np.linalg.norm(b3)), 1e-8)
        b3 = b3 / bn

        all_rel = rest_xy_m - p_mean[None, :]
        c_t = all_rel @ t2
        c_n = all_rel @ n2
        cand_pos = q_mean[None, :] + c_t[:, None] * t3[None, :] + c_n[:, None] * b3[None, :]
        cand_neg = q_mean[None, :] + c_t[:, None] * t3[None, :] - c_n[:, None] * b3[None, :]

        if fold_inward:
            d_pos = float(np.linalg.norm(cand_pos.mean(axis=0) - parent_centroid_3d))
            d_neg = float(np.linalg.norm(cand_neg.mean(axis=0) - parent_centroid_3d))
            pts = cand_pos if d_pos <= d_neg else cand_neg
        elif existing_x0_m is not None and len(existing_x0_m) == len(rest_xy_m):
            d_pos = float(np.mean(np.linalg.norm(cand_pos - existing_x0_m, axis=1)))
            d_neg = float(np.mean(np.linalg.norm(cand_neg - existing_x0_m, axis=1)))
            pts = cand_pos if d_pos <= d_neg else cand_neg
        else:
            d_pos = float(np.linalg.norm(cand_pos.mean(axis=0) - parent_centroid_3d))
            d_neg = float(np.linalg.norm(cand_neg.mean(axis=0) - parent_centroid_3d))
            pts = cand_pos if d_pos >= d_neg else cand_neg

    if abs(radial_offset_m) > 1e-6:
        dir_xy = pts[:, :2] - avatar.center_xy[None, :]
        dn = np.maximum(np.linalg.norm(dir_xy, axis=1, keepdims=True), 1e-4)
        pts[:, :2] += (dir_xy / dn) * radial_offset_m
    return pts


def _push_outside_avatar(
    x_cloth: np.ndarray,
    cloth_tri: np.ndarray,
    body_x: np.ndarray,
    body_tri: np.ndarray,
    min_clearance_m: float = 0.008,
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Push wrapped vertices outside min_clearance_m without ever tearing triangles across limbs/armpits."""
    try:
        from mathutils.bvhtree import BVHTree
        from mathutils import Vector
    except ImportError:
        return x_cloth
    from . import avatar_surface

    surf = avatar_surface.Surface(body_x, body_tri, clearance_mm=max(min_clearance_m * 1000.0, 4.0))
    body_centroids = surf.faces.mean(axis=1)
    out = x_cloth.copy() - surf.origin[None, :]

    def _outward_nrm(fi: int, loc_v: np.ndarray) -> np.ndarray:
        nrm = np.asarray(surf.normals[fi], dtype=np.float64)
        nl = float(np.linalg.norm(nrm))
        if nl > 1e-12:
            nrm = nrm / nl
        if surf._inside(loc_v + nrm * 0.002) and not surf._inside(loc_v - nrm * 0.002):
            nrm = -nrm
        return nrm

    # Build vertex-to-connected-component map on cloth triangles so we know piece membership
    n_v = len(out)
    parent = list(range(n_v))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for t in cloth_tri:
        ra, rb, rc = _find(int(t[0])), _find(int(t[1])), _find(int(t[2]))
        if ra != rb:
            parent[rb] = ra
        if ra != rc:
            parent[rc] = ra
    comp_verts = defaultdict(list)
    for vi in range(n_v):
        comp_verts[_find(vi)].append(vi)

    # Pass 1: Smooth Laplacian-diffused vertex clearance field (NEVER snaps adjacent armpit vertices to opposite faces!)
    disp = np.zeros_like(out)
    need_mask = np.zeros(n_v, dtype=bool)
    for i in range(n_v):
        if active_mask is not None and not active_mask[i]:
            continue
        pt = out[i]
        inside = surf._inside(pt)
        loc, _, fi, dist = surf._bvh.find_nearest(pt)
        if loc is None:
            continue
        if inside or dist < min_clearance_m:
            loc_v = np.asarray(loc, dtype=np.float64)
            nrm = _outward_nrm(int(fi), loc_v)
            target = loc_v + nrm * min_clearance_m
            delta = target - pt
            dlen = float(np.linalg.norm(delta))
            cap = 0.028 if inside else 0.016
            if dlen > cap:
                delta = delta * (cap / dlen)
            disp[i] = delta
            need_mask[i] = True

    if np.any(need_mask) and len(cloth_tri) > 0:
        edges = np.unique(
            np.sort(np.vstack([cloth_tri[:, [0, 1]], cloth_tri[:, [1, 2]], cloth_tri[:, [2, 0]]]), axis=1),
            axis=0,
        )
        deg = np.bincount(edges.ravel(), minlength=n_v).astype(np.float64)[:, None]
        # Diffuse displacement field over cloth edges so adjacent vertices move coherently (no sliver tearing!)
        for _ in range(12):
            acc = np.zeros_like(disp)
            np.add.at(acc, edges[:, 0], disp[edges[:, 1]])
            np.add.at(acc, edges[:, 1], disp[edges[:, 0]])
            avg = acc / np.maximum(deg, 1.0)
            disp = 0.45 * disp + 0.55 * avg
            if active_mask is not None:
                disp[~active_mask] = 0.0
        out = out + disp

    # Pass 2: bounded coherent per-component escape for any remaining triangle overlap (never shoves panels 64 mm away!)
    for _it in range(6):
        b_cloth = BVHTree.FromPolygons(out.tolist(), cloth_tri.tolist(), all_triangles=True)
        hits = surf._bvh.overlap(b_cloth)
        if not hits:
            break
        comp_push = defaultdict(lambda: np.zeros(3, dtype=np.float64))
        comp_cnt = defaultdict(int)
        for f_body, f_cloth in hits:
            root = _find(int(cloth_tri[f_cloth, 0]))
            nrm = _outward_nrm(int(f_body), body_centroids[int(f_body)])
            comp_push[root] += nrm
            comp_cnt[root] += 1
        moved = False
        for root, vec in comp_push.items():
            v_ids = comp_verts[root]
            if active_mask is not None and not np.any(active_mask[v_ids]):
                continue
            vlen = float(np.linalg.norm(vec))
            if vlen > 1e-6:
                direction = vec / vlen
            else:
                # Pinch between opposite faces (e.g. armpit): shift smoothly away from body center & down along arm
                c_pos = out[v_ids].mean(axis=0)
                rad = np.array([c_pos[0], c_pos[1], -0.4], dtype=np.float64)
                direction = rad / max(float(np.linalg.norm(rad)), 1e-6)
            out[v_ids] += direction[None, :] * 0.004
            moved = True
        if not moved:
            break

    return out + surf.origin[None, :]


def arrange_garment_data(
    data: dict,
    slot_overrides: dict[str, dict] | None = None,
    piece_labels: dict[str, str] | None = None,
    *,
    default_clearance_mm: float = 12.0,
    default_layer_step_mm: float = 8.0,
    mode: str = "full",
    bone_hints: dict | None = None,
) -> tuple[dict, dict]:
    """Arrange pieces of ANY garment geometry dict onto its avatar.

    mode:
      - "full": wrap all pieces cleanly from pattern 2D space onto body regions + seam-aligned trims.
      - "smart": keep already well-wrapped pieces whose seams are short, and only wrap flat/open panels
        (such as flat sleeves staged above arms or detached collars) + their attached trims.
    """
    body_x = np.asarray(data["body_x_m"], dtype=np.float64)
    body_tri = np.asarray(data["body_tri"], dtype=np.int32)
    cloth_tri = np.asarray(data["tri"], dtype=np.int32)
    if len(body_x) == 0:
        raise ValueError("缺少人台网格，无法执行通用人体曲面包裹摆位。")
    avatar = analyze_avatar(body_x, bone_hints=bone_hints, body_tris=body_tri)

    piece_names = [str(p) for p in data["piece_names"].tolist()]
    piece_id = np.asarray(data["piece_id"], dtype=np.int32)
    rest_xy = np.asarray(data["rest_xy_m"], dtype=np.float64)
    grain_xy = np.asarray(data["grain_xy"], dtype=np.float64)
    x0_orig = np.asarray(data["x0_m"], dtype=np.float64)
    x0_new = x0_orig.copy()

    layer_levels: dict[str, int] = {}
    raw_c = data.get("construction_json")
    if raw_c is not None:
        text = raw_c.item() if hasattr(raw_c, "item") else str(raw_c)
        if text:
            layer_levels = json.loads(text).get("levels") or {}

    slot_overrides = slot_overrides or {}
    piece_labels = piece_labels or {}
    assigned: dict[str, dict] = {}
    piece_indices = {idx: np.flatnonzero(piece_id == idx) for idx in range(len(piece_names))}

    # Build inter-piece & self-seam graph first (B-05: distinguish genuine tube self-seams from bodice/skirt edge darts!)
    a_idx, a_w = data["station_a_idx"], data["station_a_w"]
    b_idx, b_w = data["station_b_idx"], data["station_b_w"]
    piece_seams: dict[int, list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(list)
    self_seam_pieces: set[int] = set()
    self_seam_gap_mm: dict[int, float] = defaultdict(float)
    piece_init_gap_mm: dict[int, float] = defaultdict(float)

    # Precompute 2D circumferential width (u_span) per piece so edge darts never trigger 332 deg tube wrap (B-05)
    piece_u_span: dict[int, float] = {}
    for pidx in range(len(piece_names)):
        sel = piece_indices[pidx]
        if len(sel):
            u_p, _ = _panel_uv(rest_xy[sel], grain_xy[pidx], strip_mode=False)
            piece_u_span[pidx] = max(float(np.ptp(u_p)), 1e-4)
        else:
            piece_u_span[pidx] = 1e-4

    if len(a_idx):
        pa_pid = piece_id[a_idx[:, 0]]
        pb_pid = piece_id[b_idx[:, 0]]
        pa0 = (a_w[:, :, None] * x0_orig[a_idx]).sum(axis=1)
        pb0 = (b_w[:, :, None] * x0_orig[b_idx]).sum(axis=1)
        g0 = np.linalg.norm(pa0 - pb0, axis=1) * 1000.0
        pa2 = (a_w[:, :, None] * rest_xy[a_idx]).sum(axis=1)
        pb2 = (b_w[:, :, None] * rest_xy[b_idx]).sum(axis=1)
        g2d = np.linalg.norm(pa2 - pb2, axis=1)
        for p1, p2 in set(zip(pa_pid.tolist(), pb_pid.tolist())):
            m = (pa_pid == p1) & (pb_pid == p2)
            if not np.any(m):
                continue
            med_g = float(np.median(g0[m]))
            piece_init_gap_mm[p1] = max(piece_init_gap_mm[p1], med_g)
            piece_init_gap_mm[p2] = max(piece_init_gap_mm[p2], med_g)
            if p1 == p2:
                # B-05: A genuine tube self-seam spans opposite sides of the 2D panel (>= 45% width).
                # Edge darts on bodices/skirts have small 2D separation and must NOT trigger 332 deg wrapping!
                med_2d_sep = float(np.median(g2d[m]))
                if med_2d_sep >= 0.45 * piece_u_span.get(p1, 1.0):
                    self_seam_pieces.add(p1)
                    self_seam_gap_mm[p1] = max(self_seam_gap_mm[p1], med_g)
                continue
            piece_seams[p1].append((p2, a_idx[m], a_w[m], b_idx[m], b_w[m]))
            piece_seams[p2].append((p1, b_idx[m], b_w[m], a_idx[m], a_w[m]))

    # Check if garment is completely flat/unplaced OR has distorted legacy placement
    all_gaps = list(piece_init_gap_mm.values())
    mostly_flat = (
        (len(all_gaps) > 0 and float(np.median(all_gaps)) > 160.0)
        or (len(all_gaps) > 0 and float(np.max(all_gaps)) > 240.0)
    )
    # Detect pieces whose existing 3D mesh is severely distorted relative to 2D rest mesh
    piece_distorted: set[int] = set()
    if len(cloth_tri) > 0:
        f_pid = piece_id[cloth_tri[:, 0]]
        for pidx in range(len(piece_names)):
            fm = f_pid == pidx
            if not np.any(fm):
                continue
            ft = cloth_tri[fm]
            e_p = np.vstack([ft[:, [0, 1]], ft[:, [1, 2]], ft[:, [2, 0]]])
            l0_p = np.linalg.norm(rest_xy[e_p[:, 1]] - rest_xy[e_p[:, 0]], axis=1)
            l3_p = np.linalg.norm(x0_orig[e_p[:, 1]] - x0_orig[e_p[:, 0]], axis=1)
            rat_p = l3_p / np.maximum(l0_p, 1e-8)
            if float(np.percentile(rat_p, 99)) > 1.65 or float(np.min(rat_p)) < 0.30:
                piece_distorted.add(pidx)
    wrapped_arms: set[str] = set()
    raw_slots: dict[int, dict] = {}
    for idx, pname in enumerate(piece_names):
        sel = piece_indices[idx]
        if not len(sel):
            continue
        auto_slot = infer_piece_slot(
            pname, piece_labels.get(pname, ""),
            existing_x0_m=x0_orig[sel], avatar=avatar, layer_hint=layer_levels.get(pname),
        )
        auto_slot["clearance_mm"] = default_clearance_mm
        auto_slot["layer_step_mm"] = default_layer_step_mm
        raw_slots[idx] = auto_slot
        if auto_slot["region"] in ("ARM_L", "ARM_R") and self_seam_gap_mm.get(idx, 0.0) > 45.0:
            wrapped_arms.add("L" if auto_slot["region"].endswith("_L") else "R")

    wrapped_primary_ids: set[int] = set()
    for idx, pname in enumerate(piece_names):
        if idx not in raw_slots:
            continue
        auto_slot = raw_slots[idx]
        if mode == "smart" and not mostly_flat and pname not in slot_overrides:
            reg = auto_slot["region"]
            needs_tube_wrap = (idx in self_seam_pieces and self_seam_gap_mm.get(idx, 0.0) > 45.0)
            cuff_follows_arm = (
                (reg == "CUFF_L" and "L" in wrapped_arms)
                or (reg == "CUFF_R" and "R" in wrapped_arms)
            )
            if needs_tube_wrap or cuff_follows_arm or (idx in piece_distorted):
                wrapped_primary_ids.add(idx)
            elif reg != "ATTACHED":
                auto_slot["region"] = "KEEP"
        override = slot_overrides.get(pname) or {}
        if override.get("region") and override["region"] != "AUTO":
            auto_slot["region"] = override["region"]
            if auto_slot["region"] not in ("KEEP", "ATTACHED"):
                wrapped_primary_ids.add(idx)
        for k in ("layer", "clearance_mm", "layer_step_mm", "wrap_scale", "z_shift_mm"):
            if k in override and override[k] is not None:
                auto_slot[k] = override[k]
        assigned[pname] = auto_slot

    # In smart mode, ATTACHED trims follow their sewn parent ONLY if that parent was re-wrapped; otherwise KEEP!
    if mode == "smart" and not mostly_flat:
        for idx, pname in enumerate(piece_names):
            if pname not in assigned or pname in slot_overrides:
                continue
            if assigned[pname]["region"] == "ATTACHED":
                sewn_to_wrapped = any(other_pid in wrapped_primary_ids for other_pid, *_ in piece_seams[idx])
                if not sewn_to_wrapped:
                    assigned[pname]["region"] = "KEEP"

    # Normalize layer offsets so single-layer garments sit at base clearance (not clearance + 1*layer_step)
    min_layer = min((int(s.get("layer", 1)) for s in assigned.values()), default=0)
    for s in assigned.values():
        s["_eff_layer"] = max(0, int(s.get("layer", 1)) - min_layer)

    # Pass 1: Place primary panels
    placed_primary: set[int] = set()
    primary_ids = [idx for idx, pn in enumerate(piece_names) if pn in assigned and assigned[pn]["region"] != "ATTACHED"]

    def _prio(idx):
        reg = assigned[piece_names[idx]]["region"]
        if reg == "KEEP":
            return -1
        if reg.startswith("TORSO") or reg.startswith("LEG"):
            return 0
        if reg in ("YOKE", "COLLAR", "WAISTBAND") or reg.startswith("SKIRT"):
            return 1
        if reg.startswith("ARM"):
            return 2
        return 3

    primary_ids.sort(key=_prio)

    for idx in primary_ids:
        pname = piece_names[idx]
        sel = piece_indices[idx]
        slot = assigned[pname]
        if slot["region"] == "KEEP":
            x0_new[sel] = x0_orig[sel]
            placed_primary.add(idx)
            continue

        best_pts = None
        best_cost = 1e18
        flips_v = (False, True) if slot["region"] in ("COLLAR", "CUFF_L", "CUFF_R", "WAISTBAND", "ARM_L", "ARM_R") else (False,)
        collar_centers = (0.5 * np.pi, -0.5 * np.pi) if slot["region"] == "COLLAR" else (None,)
        has_ss = idx in self_seam_pieces

        for cc in collar_centers:
            for fu in (False, True):
                for fv in flips_v:
                    cand = _wrap_panel_candidate(
                        rest_xy[sel], grain_xy[idx], avatar, slot,
                        flip_u=fu, flip_v=fv, collar_center=cc,
                        has_self_seam=has_ss, existing_x0_m=x0_orig[sel],
                    )
                    cost = 0.0
                    seam_cnt = 0
                    x_tmp = x0_new.copy()
                    x_tmp[sel] = cand
                    for other_pid, my_i, my_w, ot_i, ot_w in piece_seams[idx]:
                        if other_pid not in placed_primary:
                            continue
                        pm = (my_w[:, :, None] * x_tmp[my_i]).sum(axis=1)
                        po = (ot_w[:, :, None] * x_tmp[ot_i]).sum(axis=1)
                        cost += float(np.mean(np.linalg.norm(pm - po, axis=1)))
                        seam_cnt += 1
                    orig_dist = float(np.mean(np.linalg.norm(cand - x0_orig[sel], axis=1)))
                    total_cost = (cost / max(seam_cnt, 1)) * 5.0 + orig_dist * 0.4
                    if total_cost < best_cost:
                        best_cost = total_cost
                        best_pts = cand

        x0_new[sel] = best_pts
        placed_primary.add(idx)

    # Pass 2: Place ATTACHED subordinate trim panels aligned to already-placed parent panels
    remaining = [idx for idx, pn in enumerate(piece_names) if pn in assigned and assigned[pn]["region"] == "ATTACHED"]
    for _pass in range(4):
        if not remaining:
            break
        still_left = []
        progressed = False
        for idx in remaining:
            pname = piece_names[idx]
            sel = piece_indices[idx]
            slot = assigned[pname]
            local_2d_list = []
            parent_3d_list = []
            parent_layers = []
            parent_centroids = []
            for other_pid, my_i, my_w, ot_i, ot_w in piece_seams[idx]:
                if other_pid not in placed_primary:
                    continue
                p2 = (my_w[:, :, None] * rest_xy[my_i]).sum(axis=1)
                q3 = (ot_w[:, :, None] * x0_new[ot_i]).sum(axis=1)
                local_2d_list.append(p2)
                parent_3d_list.append(q3)
                parent_layers.append(assigned[piece_names[other_pid]]["layer"])
                parent_centroids.append(x0_new[piece_indices[other_pid]].mean(axis=0))
            if not local_2d_list:
                still_left.append(idx)
                continue
            pts2 = np.vstack(local_2d_list)
            pts3 = np.vstack(parent_3d_list)
            parent_layer = int(round(float(np.mean(parent_layers))))
            parent_ctr = np.mean(parent_centroids, axis=0)
            layer_delta_m = (slot["layer"] - parent_layer) * (slot["layer_step_mm"] * 0.001)
            fold_in = slot["layer"] < parent_layer
            x0_new[sel] = _place_attached_panel(
                rest_xy[sel], pts2, pts3, parent_ctr, avatar,
                layer_delta_m, fold_inward=fold_in, existing_x0_m=x0_orig[sel],
            )
            placed_primary.add(idx)
            progressed = True
        remaining = still_left
        if not progressed:
            break

    for idx in remaining:
        sel = piece_indices[idx]
        x0_new[sel] = x0_orig[sel]

    # Pass 2.5: Deltoid armscye seam-guided refinement on re-wrapped sleeves (cuts armhole gap to <30 mm!)
    for idx, pname in enumerate(piece_names):
        slot = assigned.get(pname)
        if not slot or slot["region"] not in ("ARM_L", "ARM_R"):
            continue
        sel = piece_indices[idx]
        if not len(sel):
            continue
        anchors_2d = []
        deltas_3d = []
        for other_pid, my_i, my_w, ot_i, ot_w in piece_seams[idx]:
            other_reg = assigned.get(piece_names[other_pid], {}).get("region", "")
            if not other_reg.startswith(("TORSO", "YOKE")):
                continue
            p2 = (my_w[:, :, None] * rest_xy[my_i]).sum(axis=1)
            q_me = (my_w[:, :, None] * x0_new[my_i]).sum(axis=1)
            q_ot = (ot_w[:, :, None] * x0_new[ot_i]).sum(axis=1)
            anchors_2d.append(p2)
            deltas_3d.append((q_ot - q_me) * 0.72)
        if anchors_2d:
            a2 = np.vstack(anchors_2d)
            d3 = np.vstack(deltas_3d)
            r2_sel = rest_xy[sel]
            diff = r2_sel[:, None, :] - a2[None, :, :]
            dist2 = np.sum(diff * diff, axis=2)
            sigma2 = 0.110 ** 2
            w_mat = np.exp(-dist2 / (2.0 * sigma2))
            w_sum = np.maximum(w_mat.sum(axis=1, keepdims=True), 1e-8)
            max_w = w_mat.max(axis=1, keepdims=True)
            shift = (w_mat @ d3) / w_sum * max_w
            # Cap deltoid shift smoothly <= 26 mm so sleeve cap triangles stay well-conditioned
            slen = np.linalg.norm(shift, axis=1, keepdims=True)
            shift = np.where(slen > 0.026, shift * (0.026 / np.maximum(slen, 1e-8)), shift)
            x0_new[sel] = x0_new[sel] + shift

    # Pass 3: Multi-pass vertex + triangle overlap safety push-out (inflate only re-wrapped pieces!)
    active_mask = np.zeros(len(x0_new), dtype=bool)
    for idx, pname in enumerate(piece_names):
        if pname in assigned and assigned[pname]["region"] != "KEEP":
            active_mask[piece_indices[idx]] = True
    x0_new = _push_outside_avatar(
        x0_new, cloth_tri, body_x, body_tri, min_clearance_m=0.010, active_mask=active_mask,
    )

    out = dict(data)
    out["x0_m"] = x0_new.astype(np.float64)
    if "pin_idx" in data and len(data["pin_idx"]):
        out["pin_target_m"] = np.einsum("ij,ijk->ik", data["pin_w"], x0_new[data["pin_idx"]])

    if len(a_idx):
        pa_old = (a_w[:, :, None] * x0_orig[a_idx]).sum(axis=1)
        pb_old = (b_w[:, :, None] * x0_orig[b_idx]).sum(axis=1)
        g_old = np.linalg.norm(pa_old - pb_old, axis=1) * 1000.0
        pa_new = (a_w[:, :, None] * x0_new[a_idx]).sum(axis=1)
        pb_new = (b_w[:, :, None] * x0_new[b_idx]).sum(axis=1)
        g_new = np.linalg.norm(pa_new - pb_new, axis=1) * 1000.0
        gap_summary = {
            "before_med_mm": round(float(np.median(g_old)), 2),
            "before_max_mm": round(float(np.max(g_old)), 2),
            "after_med_mm": round(float(np.median(g_new)), 2),
            "after_max_mm": round(float(np.max(g_new)), 2),
        }
    else:
        gap_summary = {}

    report = {
        "method": "universal_body_region_wrap_v3",
        "mode": mode,
        "avatar_height_m": round(avatar.height, 3),
        "piece_count": len(piece_names),
        "assigned_slots": assigned,
        "seam_chord_summary": gap_summary,
    }
    return out, report


def _kabsch_rigid(src: np.ndarray, dst: np.ndarray, *, fallback_normal: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compute rigid transform (R, t) mapping src @ R.T + t -> dst, preserving roll for collinear 1-edge seams."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    cs = src.mean(axis=0)
    cd = dst.mean(axis=0)
    P = src - cs[None, :]
    Q = dst - cd[None, :]
    _, s_p, vt_p = np.linalg.svd(P, full_matrices=False)
    collinear = len(s_p) < 2 or s_p[1] < 0.06 * max(s_p[0], 1e-12)
    if collinear:
        # Align primary seam tangent, keep piece plane normal closest to existing normal
        t_src = vt_p[0]
        proj = P @ t_src
        denom = float(np.dot(proj, proj)) + 1e-12
        t_dst = (proj[:, None] * Q).sum(axis=0) / denom
        tn = float(np.linalg.norm(t_dst))
        if tn < 1e-8:
            return np.eye(3, dtype=np.float64), cd - cs
        t_dst = t_dst / tn
        n_ref = np.asarray(fallback_normal, dtype=np.float64) if fallback_normal is not None else np.array([0.0, -1.0, 0.0])
        n_s = n_ref - float(np.dot(n_ref, t_src)) * t_src
        if float(np.linalg.norm(n_s)) < 1e-6:
            alt = np.array([0.0, 0.0, 1.0]) if abs(t_src[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            n_s = alt - float(np.dot(alt, t_src)) * t_src
        n_s /= max(float(np.linalg.norm(n_s)), 1e-8)
        b_s = np.cross(t_src, n_s)
        n_d = n_s - float(np.dot(n_s, t_dst)) * t_dst
        if float(np.linalg.norm(n_d)) < 1e-6:
            alt = np.array([0.0, 0.0, 1.0]) if abs(t_dst[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            n_d = alt - float(np.dot(alt, t_dst)) * t_dst
        n_d /= max(float(np.linalg.norm(n_d)), 1e-8)
        b_d = np.cross(t_dst, n_d)
        F_src = np.column_stack([t_src, n_s, b_s])
        F_dst = np.column_stack([t_dst, n_d, b_d])
        R = F_dst @ F_src.T
        return R, cd - (cs @ R.T)
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if float(np.linalg.det(R)) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    return R, cd - (cs @ R.T)


def snap_piece_to_seam_data(
    data: dict,
    piece_name: str,
    *,
    target_pieces: list[str] | set[str] | None = None,
    max_stretch_ratio: float = 1.50,
    clearance_mm: float = 6.0,
) -> tuple[dict, dict]:
    """Non-physics Part-to-Seam: Kabsch rigid fit + 1/d^2 pattern-space flexible bend + collision-safe settle.

    If target seams are too far apart and flexible bending would exceed `max_stretch_ratio` (p99 edge stretch),
    automatically preserves piece shape via rigid fit and reports residual gap honestly.
    """
    piece_names = [str(p) for p in data["piece_names"].tolist()]
    if piece_name not in piece_names:
        raise ValueError(f"找不到裁片 {piece_name!r}。")
    pidx = piece_names.index(piece_name)
    piece_id = np.asarray(data["piece_id"], dtype=np.int32)
    sel = np.flatnonzero(piece_id == pidx)
    if not len(sel):
        raise ValueError(f"裁片 {piece_name!r} 没有有效网格顶点。")

    x0 = np.asarray(data["x0_m"], dtype=np.float64).copy()
    rest_xy = np.asarray(data["rest_xy_m"], dtype=np.float64)
    tris = np.asarray(data["tri"], dtype=np.int32)
    a_idx, a_w = data["station_a_idx"], data["station_a_w"]
    b_idx, b_w = data["station_b_idx"], data["station_b_w"]

    target_set = set(target_pieces) if target_pieces is not None else None
    src_3d_list, dst_3d_list, src_2d_list = [], [], []
    partners: set[str] = set()
    if len(a_idx):
        pa_pid = piece_id[a_idx[:, 0]]
        pb_pid = piece_id[b_idx[:, 0]]
        for my_i, my_w, ot_i, ot_w, my_p, ot_p in (
            (a_idx, a_w, b_idx, b_w, pa_pid, pb_pid),
            (b_idx, b_w, a_idx, a_w, pb_pid, pa_pid),
        ):
            m = (my_p == pidx) & (ot_p != pidx)
            if not np.any(m):
                continue
            if target_set is not None:
                ok_t = np.array([piece_names[int(op)] in target_set for op in ot_p[m]], dtype=bool)
                rows = np.flatnonzero(m)[ok_t]
            else:
                rows = np.flatnonzero(m)
            if not len(rows):
                continue
            for op in np.unique(ot_p[rows]):
                partners.add(piece_names[int(op)])
            src_3d_list.append((my_w[rows, :, None] * x0[my_i[rows]]).sum(axis=1))
            dst_3d_list.append((ot_w[rows, :, None] * x0[ot_i[rows]]).sum(axis=1))
            src_2d_list.append((my_w[rows, :, None] * rest_xy[my_i[rows]]).sum(axis=1))

    if not src_3d_list:
        raise ValueError(f"裁片「{piece_name}」在当前目标范围内没有已启用的跨片缝边。")

    src_3d = np.vstack(src_3d_list)
    dst_3d = np.vstack(dst_3d_list)
    src_2d = np.vstack(src_2d_list)
    before_gap_mm = float(np.median(np.linalg.norm(src_3d - dst_3d, axis=1)) * 1000.0)

    # Estimate current piece plane normal for collinear roll preservation
    X_me = x0[sel].copy()
    _, _, vt_me = np.linalg.svd(X_me - X_me.mean(axis=0), full_matrices=False)
    piece_nrm = vt_me[-1] if len(vt_me) == 3 else np.array([0.0, -1.0, 0.0])

    # 1. Kabsch rigid alignment
    R, t_vec = _kabsch_rigid(src_3d, dst_3d, fallback_normal=piece_nrm)
    X_rigid = X_me @ R.T + t_vec[None, :]
    src_rigid = src_3d @ R.T + t_vec[None, :]
    rem = dst_3d - src_rigid

    # 2. Inverse-square (1/d^2) flexible bend in 2D pattern space
    flat_me = rest_xy[sel]
    # Subsample anchors slightly if > 320 stations so matrix stays instantaneous
    step = max(1, len(src_2d) // 320)
    a2 = src_2d[::step]
    rem_s = rem[::step]
    dd = np.linalg.norm(flat_me[:, None, :] - a2[None, :, :], axis=2) + 1e-4
    w_inv = 1.0 / (dd * dd)
    X_bent = X_rigid + (w_inv @ rem_s) / np.maximum(w_inv.sum(axis=1, keepdims=True), 1e-12)

    # 3. Stretch guard: measure p99 edge length ratio vs flat rest mesh
    p_tris = tris[piece_id[tris[:, 0]] == pidx]
    local_map = {int(v): k for k, v in enumerate(sel.tolist())}
    lt = np.vectorize(local_map.get)(p_tris) if len(p_tris) else np.zeros((0, 3), dtype=np.int32)
    stretch_p99 = 1.0
    mode_used = "bent_to_seam"
    X_chosen = X_bent
    if len(lt):
        eloc = np.unique(np.sort(np.vstack([lt[:, [0, 1]], lt[:, [1, 2]], lt[:, [2, 0]]]), axis=1), axis=0)
        l0 = np.linalg.norm(flat_me[eloc[:, 1]] - flat_me[eloc[:, 0]], axis=1)
        l_bent = np.linalg.norm(X_bent[eloc[:, 1]] - X_bent[eloc[:, 0]], axis=1)
        rat = l_bent / np.maximum(l0, 1e-8)
        stretch_p99 = float(np.percentile(rat, 99))
        if stretch_p99 > float(max_stretch_ratio) or float(np.min(rat)) < 0.25:
            X_chosen = X_rigid
            l_rig = np.linalg.norm(X_rigid[eloc[:, 1]] - X_rigid[eloc[:, 0]], axis=1)
            stretch_p99 = float(np.percentile(l_rig / np.maximum(l0, 1e-8), 99))
            mode_used = "rigid_kept_shape"

    x0[sel] = X_chosen
    # 4. Collision-safe body settle strictly on this piece
    body_x = np.asarray(data.get("body_x_m", np.zeros((0, 3))), dtype=np.float64)
    body_tri = np.asarray(data.get("body_tri", np.zeros((0, 3))), dtype=np.int32)
    if len(body_x) and len(body_tri) and clearance_mm > 0.0:
        active = np.zeros(len(x0), dtype=bool)
        active[sel] = True
        x0 = _push_outside_avatar(x0, tris, body_x, body_tri, min_clearance_m=float(clearance_mm) * 0.001, active_mask=active)

    # Re-measure seam gap after snap
    after_gaps = []
    for my_i, my_w, ot_i, ot_w, my_p, ot_p in (
        (a_idx, a_w, b_idx, b_w, piece_id[a_idx[:, 0]], piece_id[b_idx[:, 0]]),
        (b_idx, b_w, a_idx, a_w, piece_id[b_idx[:, 0]], piece_id[a_idx[:, 0]]),
    ):
        m = (my_p == pidx) & (ot_p != pidx)
        if target_set is not None and np.any(m):
            rows = np.flatnonzero(m)[np.array([piece_names[int(op)] in target_set for op in ot_p[m]], dtype=bool)]
        else:
            rows = np.flatnonzero(m)
        if len(rows):
            pa = (my_w[rows, :, None] * x0[my_i[rows]]).sum(axis=1)
            pb = (ot_w[rows, :, None] * x0[ot_i[rows]]).sum(axis=1)
            after_gaps.append(np.linalg.norm(pa - pb, axis=1) * 1000.0)
    after_all = np.concatenate(after_gaps) if after_gaps else np.zeros(1)
    out = dict(data)
    out["x0_m"] = x0.astype(np.float64)
    if "pin_idx" in data and len(data["pin_idx"]):
        out["pin_target_m"] = np.einsum("ij,ijk->ik", data["pin_w"], x0[data["pin_idx"]])
    report = {
        "piece": piece_name,
        "partners": sorted(partners),
        "mode": mode_used,
        "stretch_p99": round(stretch_p99, 3),
        "before_med_gap_mm": round(before_gap_mm, 2),
        "after_med_gap_mm": round(float(np.median(after_all)), 2),
        "after_max_gap_mm": round(float(np.max(after_all)), 2),
    }
    return out, report


def push_piece_outside_data(
    data: dict,
    piece_names_to_move: list[str],
    *,
    clearance_mm: float = 8.0,
    target_pieces: list[str] | set[str] | None = None,
    rounds: int = 5,
) -> tuple[dict, dict]:
    """Non-physics Move Outside: push selected piece(s) outward along neighboring cloth front normals by clearance_mm."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    all_names = [str(p) for p in data["piece_names"].tolist()]
    move_ids = []
    for pn in piece_names_to_move:
        if pn not in all_names:
            raise ValueError(f"找不到裁片 {pn!r}。")
        move_ids.append(all_names.index(pn))
    if not move_ids:
        raise ValueError("请至少选择一片要外移的裁片。")
    move_set = set(move_ids)

    piece_id = np.asarray(data["piece_id"], dtype=np.int32)
    tris = np.asarray(data["tri"], dtype=np.int32)
    x0 = np.asarray(data["x0_m"], dtype=np.float64).copy()
    body_x = np.asarray(data.get("body_x_m", np.zeros((0, 3))), dtype=np.float64)
    body_ctr = body_x.mean(axis=0) if len(body_x) else x0.mean(axis=0)

    target_set = (
        {all_names.index(n) for n in target_pieces if n in all_names} - move_set
        if target_pieces is not None
        else set(range(len(all_names))) - move_set
    )

    # Build BVH over target cloth triangles (orienting triangle normals outward relative to avatar center)
    f_pid = piece_id[tris[:, 0]] if len(tris) else np.zeros(0, dtype=np.int32)
    t_mask = np.isin(f_pid, list(target_set)) if len(tris) and target_set else np.zeros(len(tris), dtype=bool)
    target_tris = tris[t_mask]
    gap_m = max(float(clearance_mm), 1.0) * 0.001
    reach_m = max(gap_m * 3.5, 0.028)

    moved_verts = 0
    max_shift_mm = 0.0
    used_fallback = False

    if len(target_tris) > 0:
        # Precompute outward-oriented face normals on target cloth
        tp0, tp1, tp2 = x0[target_tris[:, 0]], x0[target_tris[:, 1]], x0[target_tris[:, 2]]
        tc = (tp0 + tp1 + tp2) / 3.0
        fn = np.cross(tp1 - tp0, tp2 - tp0)
        fn_len = np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        fn = fn / fn_len
        # Orient per target piece so normals consistently point away from body center
        t_f_pid = f_pid[t_mask]
        for tp in np.unique(t_f_pid):
            pm = t_f_pid == tp
            out_dir = tc[pm] - body_ctr[None, :]
            out_dir[:, 2] *= 0.25
            if float(np.median(np.sum(fn[pm] * out_dir, axis=1))) < 0.0:
                fn[pm] = -fn[pm]
        bvh = BVHTree.FromPolygons(x0.tolist(), target_tris.tolist(), all_triangles=True)

        for pidx in move_ids:
            sel = np.flatnonzero(piece_id == pidx)
            if not len(sel):
                continue
            p_tris = tris[f_pid == pidx]
            local_map = {int(v): k for k, v in enumerate(sel.tolist())}
            lt = np.vectorize(local_map.get)(p_tris) if len(p_tris) else np.zeros((0, 3), dtype=np.int32)
            eloc = (
                np.unique(np.sort(np.vstack([lt[:, [0, 1]], lt[:, [1, 2]], lt[:, [2, 0]]]), axis=1), axis=0)
                if len(lt)
                else np.zeros((0, 2), dtype=np.int32)
            )
            deg = np.bincount(eloc.ravel(), minlength=len(sel)).astype(np.float64)[:, None] if len(eloc) else np.ones((len(sel), 1))
            Y = x0[sel].copy()
            D = np.zeros_like(Y)
            for _ in range(max(1, int(rounds))):
                P = Y + D
                need = np.zeros(len(sel), dtype=np.float64)
                nrm = np.zeros_like(Y)
                for k, pt in enumerate(P):
                    loc, _, fi, dist = bvh.find_nearest(Vector(pt))
                    if loc is None or dist > reach_m:
                        continue
                    nf = fn[int(fi)]
                    signed = float(np.dot(pt - np.asarray(loc, dtype=np.float64), nf))
                    if signed < gap_m:
                        need[k] = gap_m - signed + 5e-4
                        nrm[k] = nf
                on = need > 0.0
                if not np.any(on):
                    break
                D0 = D.copy()
                # Smooth bend_out field over piece edges so it keeps its shape smoothly
                for _it in range(24):
                    if len(eloc):
                        acc = np.zeros_like(D)
                        np.add.at(acc, eloc[:, 0], D[eloc[:, 1]])
                        np.add.at(acc, eloc[:, 1], D[eloc[:, 0]])
                        D = 0.5 * D + 0.5 * acc / np.maximum(deg, 1.0)
                    short = need[on] - np.einsum("ij,ij->i", D[on] - D0[on], nrm[on])
                    D[on] += np.maximum(short, 0.0)[:, None] * nrm[on]
            shifts = np.linalg.norm(D, axis=1)
            if float(shifts.max()) < 1e-6:
                # No nearby overlapping cloth found: perform clean radial outward nudge
                used_fallback = True
                radial = Y - body_ctr[None, :]
                radial[:, 2] *= 0.25
                rn = np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-6)
                D = (radial / rn) * gap_m
                shifts = np.linalg.norm(D, axis=1)
            x0[sel] = Y + D
            moved_verts += int(np.count_nonzero(shifts > 1e-5))
            max_shift_mm = max(max_shift_mm, float(shifts.max()) * 1000.0)
    else:
        used_fallback = True
        for pidx in move_ids:
            sel = np.flatnonzero(piece_id == pidx)
            if not len(sel):
                continue
            Y = x0[sel]
            radial = Y - body_ctr[None, :]
            radial[:, 2] *= 0.25
            rn = np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-6)
            x0[sel] = Y + (radial / rn) * gap_m
            moved_verts += len(sel)
            max_shift_mm = max(max_shift_mm, float(clearance_mm))

    out = dict(data)
    out["x0_m"] = x0.astype(np.float64)
    if "pin_idx" in data and len(data["pin_idx"]):
        out["pin_target_m"] = np.einsum("ij,ijk->ik", data["pin_w"], x0[data["pin_idx"]])
    report = {
        "pieces": list(piece_names_to_move),
        "clearance_mm": round(float(clearance_mm), 2),
        "moved_vertices": moved_verts,
        "max_shift_mm": round(max_shift_mm, 2),
        "fallback_radial": used_fallback,
    }
    return out, report
