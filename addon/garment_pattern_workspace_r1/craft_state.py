"""Persistent professional garment craft states: Freeze, Deactivate, Strengthen, Bonding (piece & localized zones),
Pressure, Warp/Weft Shrinkage, Edge Elastic/Taping, and Cloth-to-Cloth Tacks.

All coordinates are in paper millimetres; pressures in Pa; percentages around 100.0.
"""
from __future__ import annotations

from copy import deepcopy
import math
from uuid import uuid4

import numpy as np

from . import geometry, internal_lines, pins


BOND_PRESETS = {
    'NONE': dict(label='无粘合衬', mem_scale=1.0, bend_scale=1.0, mass_add_g_m2=0.0),
    'LIGHT': dict(label='轻薄衬（雪纺/轻垂门襟）', mem_scale=1.6, bend_scale=2.5, mass_add_g_m2=28.0),
    'MEDIUM': dict(label='中厚衬（衬衫门襟/腰头）', mem_scale=2.6, bend_scale=5.0, mass_add_g_m2=55.0),
    'COLLAR_CUFF': dict(label='领座/克夫定型衬', mem_scale=3.5, bend_scale=7.5, mass_add_g_m2=75.0),
    'HEAVY': dict(label='硬挺胸衬/驳头衬', mem_scale=4.2, bend_scale=9.5, mass_add_g_m2=95.0),
}

STRENGTHEN_MEM_SCALE = 2.4
STRENGTHEN_BEND_SCALE = 8.0

_DEFAULT_PIECE_STATE = {
    'frozen': False,
    'deactivated': False,
    'strengthened': False,
    'bond_preset': 'NONE',
    'pressure_pa': 0.0,
    'shrink_warp_pct': 100.0,
    'shrink_weft_pct': 100.0,
    'dressing_stage': 0,
    'particle_spacing_mm': None,
    'render_thickness_mm': None,
}

_STATE_FIELDS = frozenset(_DEFAULT_PIECE_STATE)


def default_piece_state() -> dict:
    return dict(_DEFAULT_PIECE_STATE)


def piece_state(document: dict, piece_id: str) -> dict:
    raw = (document.get('piece_states') or {}).get(piece_id) or {}
    out = dict(_DEFAULT_PIECE_STATE)
    for k in _STATE_FIELDS:
        if k in raw:
            out[k] = raw[k]
    return out


def _is_default_state(state: dict) -> bool:
    return all(state.get(k, _DEFAULT_PIECE_STATE[k]) == _DEFAULT_PIECE_STATE[k] for k in _STATE_FIELDS)


def _finite_number(value, label: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label}须为有限数字。')
    val = float(value)
    if not lo <= val <= hi:
        raise ValueError(f'{label}须落在 {lo:g} 至 {hi:g} 范围内。')
    return val


def normalize_piece_state(supplied: dict, prior: dict | None = None) -> dict:
    if not isinstance(supplied, dict):
        raise ValueError('裁片状态须为字典记录。')
    unknown = set(supplied) - _STATE_FIELDS
    if unknown:
        raise ValueError(f'裁片状态含未知字段：{sorted(unknown)}。')
    merged = dict(_DEFAULT_PIECE_STATE)
    if prior:
        merged.update({k: prior[k] for k in _STATE_FIELDS if k in prior})
    for k, v in supplied.items():
        if k in ('frozen', 'deactivated', 'strengthened'):
            if not isinstance(v, bool):
                raise ValueError(f'{k} 须为布尔值。')
            merged[k] = v
        elif k == 'bond_preset':
            if v not in BOND_PRESETS:
                raise ValueError(f'未知粘合衬预设：{v!r}。')
            merged[k] = v
        elif k == 'pressure_pa':
            merged[k] = _finite_number(v, '内部充气压 (Pa)', -150.0, 150.0)
        elif k == 'shrink_warp_pct':
            merged[k] = _finite_number(v, '经向缩率 (%)', 70.0, 130.0)
        elif k == 'shrink_weft_pct':
            merged[k] = _finite_number(v, '纬向缩率 (%)', 70.0, 130.0)
        elif k == 'dressing_stage':
            if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 5:
                raise ValueError('装衣阶段号须为 0 至 5 的整数（0 表示自动分组）。')
            merged[k] = int(v)
        elif k == 'particle_spacing_mm':
            if v is None or v == 0:
                merged[k] = None
            else:
                merged[k] = round(_finite_number(v, '裁片独立粒子间距 (mm)', 3.5, 25.0), 2)
        elif k == 'render_thickness_mm':
            if v is None:
                merged[k] = None
            else:
                merged[k] = round(_finite_number(v, '非破坏性渲染厚度 (mm)', 0.0, 6.0), 3)
    return merged


def prepare_piece_states(document: dict, originals: dict, updates: dict) -> dict:
    if not isinstance(updates, dict):
        raise ValueError('piece_state_updates 须为按裁片 ID 映射的字典。')
    pieces = document['pieces']
    result = {pid: dict(st) for pid, st in (originals or {}).items() if pid in pieces}
    for pid, patch in updates.items():
        if pid not in pieces:
            raise ValueError(f'找不到裁片 {pid}，无法更新工艺状态。')
        if patch is None:
            result.pop(pid, None)
            continue
        merged = normalize_piece_state(patch, result.get(pid))
        if _is_default_state(merged):
            result.pop(pid, None)
        else:
            result[pid] = merged
    return result


def evaluate_piece_states(document: dict, records: dict | None) -> dict:
    pieces = document['pieces']
    out = {}
    for pid, rec in (records or {}).items():
        if pid in pieces:
            norm = normalize_piece_state(rec)
            if not _is_default_state(norm):
                out[pid] = norm
    return out


# ---------------------------------------------------------------------------
# Localized Bonding Zones (免切分局部贴衬区)
# ---------------------------------------------------------------------------

def _edge_index(piece: dict, edge_id: str) -> int:
    for idx, edge in enumerate(piece.get('edges', ())):
        if edge.get('id') == edge_id:
            return idx
    raise ValueError(f'裁片「{piece["name"]}」找不到净边 {edge_id}。')


def _validate_bonding_zone(document: dict, record: dict) -> dict:
    if not isinstance(record, dict):
        raise ValueError('局部贴衬区须为记录。')
    zid = record.get('id')
    if not isinstance(zid, str) or not zid.strip():
        raise ValueError('局部贴衬区须有非空稳定 ID。')
    pid = record.get('piece')
    piece = document['pieces'].get(pid)
    if piece is None:
        raise ValueError(f'局部贴衬区引用的裁片 {pid} 不存在。')
    kind = record.get('kind', 'EDGE_STRIP')
    if kind not in ('EDGE_STRIP', 'INTERNAL_STRIP', 'POLYGON'):
        raise ValueError(f'未知局部贴衬区类型：{kind!r}。')
    preset = record.get('preset', 'MEDIUM')
    if preset not in BOND_PRESETS or preset == 'NONE':
        raise ValueError(f'局部贴衬区须指定有效粘合衬预设（非 NONE），收到 {preset!r}。')
    enabled = record.get('enabled', True)
    if not isinstance(enabled, bool):
        raise ValueError('局部贴衬区启用状态须为布尔值。')
    name = str(record.get('name') or f'局部贴衬 {zid[:6]}').strip()
    out = dict(id=zid, name=name, piece=pid, kind=kind, preset=preset, enabled=enabled)
    if kind == 'EDGE_STRIP':
        edge_id = record.get('edge_id')
        _edge_index(piece, edge_id)
        width_mm = _finite_number(record.get('width_mm', 25.0), '衬条宽度 (mm)', 2.0, 250.0)
        s0 = _finite_number(record.get('start_fraction', 0.0), '起止比例起点', 0.0, 1.0)
        s1 = _finite_number(record.get('end_fraction', 1.0), '起止比例终点', 0.0, 1.0)
        if s1 <= s0 + 1e-4:
            raise ValueError('衬条终点比例须大于起点比例。')
        out.update(edge_id=edge_id, width_mm=width_mm, start_fraction=s0, end_fraction=s1)
    elif kind == 'INTERNAL_STRIP':
        line_id = record.get('line_id')
        line = (document.get('internal_lines') or {}).get(line_id)
        if line is None or line.get('piece') != pid:
            raise ValueError(f'裁片「{piece["name"]}」找不到片内线 {line_id}。')
        width_mm = _finite_number(record.get('width_mm', 20.0), '片内线衬带宽度 (mm)', 2.0, 250.0)
        out.update(line_id=line_id, width_mm=width_mm)
    else:  # POLYGON
        pts = record.get('points_mm')
        if not isinstance(pts, (list, tuple)) or len(pts) < 3:
            raise ValueError('多边形贴衬区至少需要三个二维毫米顶点。')
        clean_pts = [[_finite_number(p[0], 'X 坐标', -5000.0, 5000.0),
                      _finite_number(p[1], 'Y 坐标', -5000.0, 5000.0)] for p in pts]
        out['points_mm'] = clean_pts
    return out


def evaluate_bonding_zones(document: dict, records: dict | None) -> dict:
    out = {}
    for key, rec in (records or {}).items():
        try:
            clean = _validate_bonding_zone(document, dict(rec, id=key))
        except ValueError as exc:
            out[key] = dict(rec, id=key, valid=False, reason=str(exc))
        else:
            out[key] = dict(clean, valid=True, reason='')
    return out


def prepare_bonding_zones(document: dict, originals: dict | None, actions) -> tuple[dict, dict]:
    records = {k: deepcopy(v) for k, v in (originals or {}).items() if v.get('piece') in document['pieces']}
    for act in actions or ():
        op = act.get('op')
        if op == 'upsert':
            rec = deepcopy(act['record'])
            zid = rec.get('id') or uuid4().hex[:10]
            rec['id'] = zid
            clean = _validate_bonding_zone(document, rec)
            records[zid] = clean
        elif op == 'remove':
            zid = act.get('id')
            if zid not in records:
                raise ValueError(f'找不到局部贴衬区 {zid}。')
            del records[zid]
        elif op == 'set_enabled':
            zid = act.get('id')
            if zid not in records:
                raise ValueError(f'找不到局部贴衬区 {zid}。')
            records[zid]['enabled'] = bool(act['enabled'])
        else:
            raise ValueError(f'未知局部贴衬操作 {op!r}。')
    return records, evaluate_bonding_zones(document, records)


def _sample_edge_polyline_mm(piece: dict, edge_id: str, s0: float = 0.0, s1: float = 1.0, n: int = 33) -> np.ndarray:
    idx = _edge_index(piece, edge_id)
    curve = geometry._curve(piece, idx)
    ts = np.linspace(float(s0), float(s1), max(4, int(n)))
    return np.asarray([curve.point(float(t)) for t in ts], dtype=np.float64)


def _sample_internal_line_polyline_mm(document: dict, line_id: str, n: int = 33) -> np.ndarray:
    line = (document.get('internal_lines') or {}).get(line_id)
    if not line:
        return np.zeros((0, 2), dtype=np.float64)
    pts = []
    segs = line.get('segments') or ()
    line_pts = line.get('points') or ()
    if segs and line_pts:
        for seg_idx, seg in enumerate(segs):
            a_i = seg_idx
            b_i = seg_idx + 1 if seg_idx + 1 < len(line_pts) else 0
            pa = (float(line_pts[a_i]['x']), float(line_pts[a_i]['y']))
            pb = (float(line_pts[b_i]['x']), float(line_pts[b_i]['y']))
            kind = seg.get('kind', 'LINE')
            steps = max(4, n // max(len(segs), 1))
            if kind == 'CUBIC' and 'c1' in seg and 'c2' in seg:
                c1 = (float(seg['c1'][0]), float(seg['c1'][1]))
                c2 = (float(seg['c2'][0]), float(seg['c2'][1]))
                for t in np.linspace(0.0, 1.0, steps):
                    mt = 1.0 - t
                    x = mt**3 * pa[0] + 3*mt**2*t * c1[0] + 3*mt*t**2 * c2[0] + t**3 * pb[0]
                    y = mt**3 * pa[1] + 3*mt**2*t * c1[1] + 3*mt*t**2 * c2[1] + t**3 * pb[1]
                    pts.append((x, y))
            else:
                for t in np.linspace(0.0, 1.0, steps):
                    pts.append((pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])))
    elif line_pts:
        pts = [(float(p['x']), float(p['y'])) for p in line_pts]
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def _point_to_polyline_dist_sq(points_xy: np.ndarray, poly_xy: np.ndarray) -> np.ndarray:
    """Vectorized squared distance from (M, 2) points to a polyline (K, 2)."""
    if len(poly_xy) < 2:
        if len(poly_xy) == 1:
            d = points_xy - poly_xy[0]
            return np.sum(d * d, axis=1)
        return np.full(len(points_xy), 1e18, dtype=np.float64)
    best = np.full(len(points_xy), 1e18, dtype=np.float64)
    for k in range(len(poly_xy) - 1):
        a = poly_xy[k]
        b = poly_xy[k + 1]
        ab = b - a
        ab2 = float(ab[0] * ab[0] + ab[1] * ab[1])
        ap = points_xy - a
        if ab2 <= 1e-12:
            d2 = np.sum(ap * ap, axis=1)
        else:
            t = np.clip((ap[:, 0] * ab[0] + ap[:, 1] * ab[1]) / ab2, 0.0, 1.0)
            proj = a + t[:, None] * ab[None, :]
            diff = points_xy - proj
            d2 = np.sum(diff * diff, axis=1)
        np.minimum(best, d2, out=best)
    return best


def _points_in_polygon(points_xy: np.ndarray, poly_xy: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon check."""
    x = points_xy[:, 0]
    y = points_xy[:, 1]
    inside = np.zeros(len(points_xy), dtype=bool)
    n = len(poly_xy)
    j = n - 1
    for i in range(n):
        xi, yi = poly_xy[i, 0], poly_xy[i, 1]
        xj, yj = poly_xy[j, 0], poly_xy[j, 1]
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-18) + xi)
        inside ^= cond
        j = i
    return inside


def compute_piece_face_modifiers(
    document: dict,
    piece_id: str,
    chart_mm: np.ndarray,
    tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-face (mem_scale, bend_scale, mass_add_kg_m2) combining piece bond + strengthen + localized zones."""
    nf = len(tris)
    if nf == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z
    st = piece_state(document, piece_id)
    base_bond = BOND_PRESETS.get(st['bond_preset'], BOND_PRESETS['NONE'])
    mem = np.full(nf, float(base_bond['mem_scale']), dtype=np.float32)
    bend = np.full(nf, float(base_bond['bend_scale']), dtype=np.float32)
    mass_add = np.full(nf, float(base_bond['mass_add_g_m2']) * 0.001, dtype=np.float32)

    zones = [
        z for z in (document.get('bonding_zones') or {}).values()
        if z.get('piece') == piece_id and z.get('enabled', True) and z.get('valid', True)
    ]
    if zones:
        piece = document['pieces'][piece_id]
        chart_arr = np.asarray(chart_mm, dtype=np.float64)[:, :2]
        tris_arr = np.asarray(tris, dtype=np.int32)
        c_xy = chart_arr[tris_arr].mean(axis=1)  # (nf, 2) centroids in paper mm
        for z in zones:
            preset = BOND_PRESETS.get(z.get('preset', 'MEDIUM'), BOND_PRESETS['MEDIUM'])
            kind = z.get('kind', 'EDGE_STRIP')
            mask = np.zeros(nf, dtype=bool)
            if kind == 'EDGE_STRIP':
                poly = _sample_edge_polyline_mm(
                    piece, z['edge_id'], z.get('start_fraction', 0.0), z.get('end_fraction', 1.0),
                )
                w = float(z.get('width_mm', 25.0))
                mask = _point_to_polyline_dist_sq(c_xy, poly) <= (w * w)
            elif kind == 'INTERNAL_STRIP':
                poly = _sample_internal_line_polyline_mm(document, z['line_id'])
                half_w = 0.5 * float(z.get('width_mm', 20.0))
                mask = _point_to_polyline_dist_sq(c_xy, poly) <= (half_w * half_w)
            elif kind == 'POLYGON':
                poly = np.asarray(z.get('points_mm') or (), dtype=np.float64)
                if len(poly) >= 3:
                    mask = _points_in_polygon(c_xy, poly)
            if np.any(mask):
                mem[mask] = np.maximum(mem[mask], float(preset['mem_scale']))
                bend[mask] = np.maximum(bend[mask], float(preset['bend_scale']))
                mass_add[mask] = np.maximum(mass_add[mask], float(preset['mass_add_g_m2']) * 0.001)

    if st['strengthened']:
        mem *= float(STRENGTHEN_MEM_SCALE)
        bend *= float(STRENGTHEN_BEND_SCALE)
    return mem, bend, mass_add


def zone_preview_overlay_mm(document: dict, zone: dict) -> list[tuple[float, float]]:
    """Return a closed 2D outline polygon (in paper mm) for viewport/canvas highlighting of a bonding zone."""
    pid = zone.get('piece')
    piece = document['pieces'].get(pid)
    if piece is None or not zone.get('valid', True):
        return []
    kind = zone.get('kind', 'EDGE_STRIP')
    if kind == 'POLYGON':
        return [(float(p[0]), float(p[1])) for p in (zone.get('points_mm') or ())]
    if kind == 'EDGE_STRIP':
        poly = _sample_edge_polyline_mm(
            piece, zone['edge_id'], zone.get('start_fraction', 0.0), zone.get('end_fraction', 1.0), n=25,
        )
        w = float(zone.get('width_mm', 25.0))
        if len(poly) < 2:
            return []
        # Compute inward normals by testing midpoint shift against piece interior
        tang = np.gradient(poly, axis=0)
        tlen = np.linalg.norm(tang, axis=1, keepdims=True)
        tang = tang / np.maximum(tlen, 1e-9)
        n_left = np.column_stack((-tang[:, 1], tang[:, 0]))
        mid = poly[len(poly) // 2]
        test_l = (float(mid[0] + n_left[len(poly) // 2, 0] * 1.0), float(mid[1] + n_left[len(poly) // 2, 1] * 1.0))
        sign = 1.0 if pins._contains(piece, test_l) else -1.0
        inner = poly + (sign * w) * n_left
        ring = np.vstack([poly, inner[::-1]])
        return [(float(p[0]), float(p[1])) for p in ring]
    if kind == 'INTERNAL_STRIP':
        poly = _sample_internal_line_polyline_mm(document, zone['line_id'], n=25)
        hw = 0.5 * float(zone.get('width_mm', 20.0))
        if len(poly) < 2:
            return []
        tang = np.gradient(poly, axis=0)
        tlen = np.linalg.norm(tang, axis=1, keepdims=True)
        tang = tang / np.maximum(tlen, 1e-9)
        n_left = np.column_stack((-tang[:, 1], tang[:, 0]))
        ring = np.vstack([poly + hw * n_left, (poly - hw * n_left)[::-1]])
        return [(float(p[0]), float(p[1])) for p in ring]
    return []


# ---------------------------------------------------------------------------
# Edge & Internal-Line Craft (橡筋收缩 / 抽褶 / 止口牵条)
# ---------------------------------------------------------------------------

def _validate_edge_craft(document: dict, record: dict) -> dict:
    if not isinstance(record, dict):
        raise ValueError('边线工艺须为记录。')
    cid = record.get('id')
    if not isinstance(cid, str) or not cid.strip():
        raise ValueError('边线工艺须有非空稳定 ID。')
    pid = record.get('piece')
    piece = document['pieces'].get(pid)
    if piece is None:
        raise ValueError(f'边线工艺引用的裁片 {pid} 不存在。')
    tkind = record.get('target_kind', 'EDGE')
    if tkind not in ('EDGE', 'INTERNAL_LINE'):
        raise ValueError(f'未知边线工艺目标类型：{tkind!r}。')
    enabled = record.get('enabled', True)
    if not isinstance(enabled, bool):
        raise ValueError('边线工艺启用状态须为布尔值。')
    ratio = _finite_number(record.get('elastic_ratio', 1.0), '橡筋/收缩比率', 0.35, 1.25)
    stiffness = _finite_number(record.get('elastic_stiffness', 120.0), '橡筋刚度', 5.0, 1000.0)
    taping = bool(record.get('taping', False))
    edge_thickness_mm = _finite_number(record.get('edge_thickness_mm', 0.0), '边线回折加厚 (mm)', 0.0, 5.0)
    edge_thickness_width_mm = _finite_number(record.get('edge_thickness_width_mm', 14.0), '边线回折带宽 (mm)', 3.0, 60.0)
    s0 = _finite_number(record.get('start_fraction', 0.0), '起点比例', 0.0, 1.0)
    s1 = _finite_number(record.get('end_fraction', 1.0), '终点比例', 0.0, 1.0)
    if s1 <= s0 + 1e-4:
        raise ValueError('终点比例须大于起点比例。')
    name = str(record.get('name') or f'边线工艺 {cid[:6]}').strip()
    out = dict(
        id=cid, name=name, piece=pid, target_kind=tkind, enabled=enabled,
        start_fraction=s0, end_fraction=s1,
        elastic_ratio=ratio, elastic_stiffness=stiffness, taping=taping,
        edge_thickness_mm=edge_thickness_mm, edge_thickness_width_mm=edge_thickness_width_mm,
    )
    if tkind == 'EDGE':
        edge_id = record.get('edge_id')
        _edge_index(piece, edge_id)
        out['edge_id'] = edge_id
    else:
        line_id = record.get('line_id')
        line = (document.get('internal_lines') or {}).get(line_id)
        if line is None or line.get('piece') != pid:
            raise ValueError(f'裁片「{piece["name"]}」找不到片内线 {line_id}。')
        out['line_id'] = line_id
    return out


def evaluate_edge_craft(document: dict, records: dict | None) -> dict:
    out = {}
    for key, rec in (records or {}).items():
        try:
            clean = _validate_edge_craft(document, dict(rec, id=key))
        except ValueError as exc:
            out[key] = dict(rec, id=key, valid=False, reason=str(exc))
        else:
            out[key] = dict(clean, valid=True, reason='')
    return out


def prepare_edge_craft(document: dict, originals: dict | None, actions) -> tuple[dict, dict]:
    records = {k: deepcopy(v) for k, v in (originals or {}).items() if v.get('piece') in document['pieces']}
    for act in actions or ():
        op = act.get('op')
        if op == 'upsert':
            rec = deepcopy(act['record'])
            cid = rec.get('id') or uuid4().hex[:10]
            rec['id'] = cid
            records[cid] = _validate_edge_craft(document, rec)
        elif op == 'remove':
            cid = act.get('id')
            if cid not in records:
                raise ValueError(f'找不到边线工艺 {cid}。')
            del records[cid]
        elif op == 'set_enabled':
            cid = act.get('id')
            if cid not in records:
                raise ValueError(f'找不到边线工艺 {cid}。')
            records[cid]['enabled'] = bool(act['enabled'])
        else:
            raise ValueError(f'未知边线工艺操作 {op!r}。')
    return records, evaluate_edge_craft(document, records)


def bind_edge_craft_segments(
    document: dict,
    record: dict,
    chart_mm: np.ndarray,
    tris: np.ndarray,
    offset: int,
) -> list[dict]:
    """Bind an edge or internal-line elastic/taping record to a chain of cloth barycentric segments."""
    pid = record['piece']
    piece = document['pieces'][pid]
    if record['target_kind'] == 'EDGE':
        poly = _sample_edge_polyline_mm(
            piece, record['edge_id'], record.get('start_fraction', 0.0), record.get('end_fraction', 1.0), n=25,
        )
    else:
        full_poly = _sample_internal_line_polyline_mm(document, record['line_id'], n=25)
        if len(full_poly) < 2:
            return []
        i0 = int(round(record.get('start_fraction', 0.0) * (len(full_poly) - 1)))
        i1 = max(i0 + 1, int(round(record.get('end_fraction', 1.0) * (len(full_poly) - 1))))
        poly = full_poly[i0:i1 + 1]
    anchors = []
    for pt in poly:
        hit = pins.bind_triangle((float(pt[0]), float(pt[1])), chart_mm, tris, boundary_tolerance_mm=2.5)
        if hit is not None:
            nodes, weights = hit
            anchors.append((pt, [int(offset + i) for i in nodes], [float(w) for w in weights]))
    ratio = float(record.get('elastic_ratio', 1.0))
    taping = bool(record.get('taping', False))
    if not taping and abs(ratio - 1.0) <= 1e-4:
        return []
    stiff = float(record.get('elastic_stiffness', 120.0))
    if taping:
        stiff = max(stiff, 360.0)
    segments = []
    for k in range(len(anchors) - 1):
        p0, n0, w0 = anchors[k]
        p1, n1, w1 = anchors[k + 1]
        base_len_m = float(np.linalg.norm(p1 - p0)) * 0.001
        if base_len_m <= 1e-5:
            continue
        target_m = base_len_m * ratio
        segments.append(dict(
            a=dict(nodes=n0, weights=w0),
            b=dict(nodes=n1, weights=w1),
            rest_m=target_m,
            stiffness=stiff,
            tensile_only=1 if (taping and ratio >= 0.999) else 0,
        ))
    return segments


# ---------------------------------------------------------------------------
# Cloth-to-Cloth Tacks (布对布暗针 / 假缝定针)
# ---------------------------------------------------------------------------

def _validate_tack(document: dict, record: dict) -> dict:
    if not isinstance(record, dict):
        raise ValueError('布对布暗针须为记录。')
    tid = record.get('id')
    if not isinstance(tid, str) or not tid.strip():
        raise ValueError('布对布暗针须有非空稳定 ID。')
    enabled = record.get('enabled', True)
    if not isinstance(enabled, bool):
        raise ValueError('暗针启用状态须为布尔值。')
    rest_mm = _finite_number(record.get('rest_mm', 1.5), '暗针间距 (mm)', 0.0, 50.0)
    stiffness = _finite_number(record.get('stiffness', 220.0), '暗针刚度', 10.0, 1500.0)
    sides = {}
    for side in ('a', 'b'):
        s = record.get(side)
        if not isinstance(s, dict):
            raise ValueError(f'暗针缺少 {side} 侧锚点。')
        pid = s.get('piece')
        xy = pins._xy(s.get('xy'))
        reason = pins._invalid_reason(document, pid, xy, outside=f'暗针 {side} 侧落点不在裁片净样内。')
        if reason:
            raise ValueError(reason)
        sides[side] = dict(piece=pid, xy=xy)
    name = str(record.get('name') or f'暗针 {tid[:6]}').strip()
    return dict(id=tid, name=name, a=sides['a'], b=sides['b'], rest_mm=rest_mm, stiffness=stiffness, enabled=enabled)


def evaluate_tacks(document: dict, records: dict | None) -> dict:
    out = {}
    for key, rec in (records or {}).items():
        try:
            clean = _validate_tack(document, dict(rec, id=key))
        except ValueError as exc:
            out[key] = dict(rec, id=key, valid=False, reason=str(exc))
        else:
            out[key] = dict(clean, valid=True, reason='')
    return out


def prepare_tacks(document: dict, originals: dict | None, actions) -> tuple[dict, dict]:
    records = {k: deepcopy(v) for k, v in (originals or {}).items()
               if v.get('a', {}).get('piece') in document['pieces']
               and v.get('b', {}).get('piece') in document['pieces']}
    for act in actions or ():
        op = act.get('op')
        if op == 'upsert':
            rec = deepcopy(act['record'])
            tid = rec.get('id') or uuid4().hex[:10]
            rec['id'] = tid
            records[tid] = _validate_tack(document, rec)
        elif op == 'remove':
            tid = act.get('id')
            if tid not in records:
                raise ValueError(f'找不到暗针 {tid}。')
            del records[tid]
        elif op == 'set_enabled':
            tid = act.get('id')
            if tid not in records:
                raise ValueError(f'找不到暗针 {tid}。')
            records[tid]['enabled'] = bool(act['enabled'])
        else:
            raise ValueError(f'未知暗针操作 {op!r}。')
    return records, evaluate_tacks(document, records)


def bind_tacks(document: dict, charts: dict, initial: dict, offsets: dict) -> dict:
    """Bind all enabled valid cloth-to-cloth tacks into global vertex barycentric constraints."""
    result = {}
    for key, rec in (document.get('tacks') or {}).items():
        if not rec.get('enabled', True) or not rec.get('valid', True):
            continue
        pa, pb = rec['a']['piece'], rec['b']['piece']
        if pa not in offsets or pb not in offsets:
            continue
        ha = pins.bind_triangle(rec['a']['xy'], charts[pa], initial[pa][1], boundary_tolerance_mm=2.0)
        hb = pins.bind_triangle(rec['b']['xy'], charts[pb], initial[pb][1], boundary_tolerance_mm=2.0)
        if ha is None or hb is None:
            continue
        result[key] = dict(
            a=dict(piece=pa, nodes=[int(offsets[pa] + i) for i in ha[0]], weights=[float(w) for w in ha[1]]),
            b=dict(piece=pb, nodes=[int(offsets[pb] + i) for i in hb[0]], weights=[float(w) for w in hb[1]]),
            rest_m=float(rec.get('rest_mm', 1.5)) * 0.001,
            stiffness=float(rec.get('stiffness', 220.0)),
        )
    return result
