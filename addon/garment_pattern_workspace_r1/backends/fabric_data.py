"""Material arrays and capability validation on the shared paper mesh for Pure-Warp NeDO."""
from __future__ import annotations

import math
from numbers import Real
import numpy as np


COMPLIANCES = ('warp_extension', 'weft_extension', 'shear', 'warp_bend', 'weft_bend')
CARD_FIELD = 'ppf_material_cards_v1'
_LEGACY_COEFFICIENTS = {'areal_density_kg_m2', 'stretch_mu', 'shear_lambda', 'bend', 'bend_warp', 'bend_weft'} - {'areal_density_kg_m2'}

NEDO_SUPPORTED_FEATURES = frozenset({
    'per_piece_material', 'dart', 'pleat', 'crease', 'fastener', 'zipper',
    'layer_order', 'freeze', 'tack', 'edge_craft', 'seam_fold', 'seam_taping',
})


def fabric_coefficients(fabric_id, density, values):
    """Backward-compatible validator for legacy explicit stiffness cards stored on shared fabrics."""
    if not isinstance(values, dict) or set(values) != _LEGACY_COEFFICIENTS:
        raise ValueError('面料系数记录须包含拉伸、剪切与三项弯曲系数。')
    for k, v in values.items():
        if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or float(v) < 0.0:
            raise ValueError(f'{fabric_id} 的面料系数 {k} 须为有限非负数。')
    if isinstance(density, bool) or not isinstance(density, Real) or not math.isfinite(density) or float(density) <= 0.0:
        raise ValueError(f'{fabric_id} 的面密度须为有限正数。')
    return {key: float(value) for key, value in sorted(values.items())}


def area_weighted_density(data):
    """Global density for cloth with per-panel densities, weighted by flat paper area."""
    density = np.asarray(data["piece_density_kg_m2"])
    compliance = data.get("piece_compliance")
    if np.all(density == density[0]) and (compliance is None or np.all(compliance == compliance[0])):
        return density[0]
    tri = data["tri"]
    points = data["rest_xy_m"][tri]
    a, b = (points[:, 1:] - points[:, :1]).transpose(1, 0, 2)
    area2 = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    if not np.isfinite(area2).all() or area2.sum() <= 0.:
        raise ValueError("裁片净样面积无效，无法核算整衣面密度。")
    return np.average(density[data["piece_id"][tri[:, 0]]], weights=area2)


def piece_properties(data):
    density = data.get('piece_density_kg_m2')
    compliance = data.get('piece_compliance')
    if density is None and compliance is None:
        return None
    n = len(data['piece_names'])
    density = np.asarray(density, dtype=float)
    compliance = np.asarray(compliance, dtype=float)
    if (density.shape != (n,) or compliance.shape != (n, 5) or n == 0
            or not np.isfinite(density).all() or not np.isfinite(compliance).all()
            or np.any(density <= 0.) or np.any(compliance <= 0.)):
        raise ValueError('每张裁片都需要正的面密度和五项有限正柔量。')
    return density, compliance


def check_capabilities(data, engine="nedo", *, construction_features=()):
    required = np.asarray(data.get('required_features', []))
    if required.ndim != 1 or (len(required) and required.dtype.kind != 'U'):
        raise ValueError('工艺清单需要一维文本数组。')
    required = set(required.tolist())
    properties = piece_properties(data)
    if properties is not None and any(np.any(a != a[0]) for a in properties):
        required.add('per_piece_material')
    if 'per_piece_material' in required and properties is None:
        raise ValueError('多面料场景缺少各片的面密度或柔量。')
    allowed = set(NEDO_SUPPORTED_FEATURES) | set(construction_features)
    unsupported = required - allowed
    if unsupported:
        raise ValueError(f'当前 {engine} 求解器尚未支持这些工艺：' + '、'.join(sorted(unsupported)))
    return None


def coefficients(data, material):
    properties = piece_properties(data)
    if properties is None:
        density = np.array([float(data['density_kg_m2'])])
        compliance = np.array([[material['relative_compliance'][k] for k in COMPLIANCES]])
    else:
        density, compliance = properties
    base = material['model_baselines']
    factors = np.array([base['extension'], base['extension'], base['shear'], base['bend'], base['bend']])
    if not all(np.isfinite(a).all() and (a > 0.).all() for a in (factors, density, compliance)):
        raise ValueError('面料的面密度、柔量和刚度基准须为有限正数。')
    stiffness = factors / compliance
    diagonal = 2. * base['bend'] / (compliance[:, 3] + compliance[:, 4])
    return density, stiffness[:, :3], np.column_stack((stiffness[:, 3:], diagonal))
