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


def hysteresis_parameters(data, material):
    """Derive per-piece KES-inspired bending hysteresis & membrane compression-softening parameters.

    Returns (yield_angle_rad, hyst_ratio, comp_ratio), each float32 shape (n_pieces,).
    - yield_angle_rad: slip curvature threshold theta_y (rad); crisp wovens & heavier fabrics hold sharper creases
      (~0.09-0.15 rad), slick linings/sheers slip easily (~0.04-0.06 rad), knits sit in the middle (~0.07-0.10 rad).
    - hyst_ratio: bounded dry-friction bending ratio relative to elastic bend weight (capped <= 0.55 for NeDO stability).
    - comp_ratio: smooth C1 compression stiffness floor (< 1.0 softens in-plane buckling so natural wrinkles form).
    """
    properties = piece_properties(data)
    n_pieces = len(data.get("piece_names", ())) or 1
    if properties is None:
        density = np.full(n_pieces, float(data["density_kg_m2"]), dtype=np.float64)
        c_row = np.array([material["relative_compliance"][k] for k in COMPLIANCES], dtype=np.float64)
        compliance = np.tile(c_row[None, :], (n_pieces, 1))
    else:
        density, compliance = properties

    # Normalize areal weight [0.06 .. 0.42 kg/m^2] -> [0 .. 1]
    w_norm = np.clip((density - 0.06) / 0.36, 0.0, 1.0)
    # Knit indicator: high weft stretch compliance (> 1.8)
    weft_c = compliance[:, 1]
    bend_c = 0.5 * (compliance[:, 3] + compliance[:, 4])
    is_knit = np.clip((weft_c - 1.4) / 1.4, 0.0, 1.0)
    is_drapy = np.clip((bend_c - 1.6) / 1.4, 0.0, 1.0)

    # Yield angle (rad): 0.045 (sheer/satin) .. 0.145 (heavy denim/canvas), knits ~0.075-0.10
    yield_rad = 0.065 + 0.080 * w_norm - 0.025 * is_drapy - 0.015 * is_knit
    yield_rad = np.clip(yield_rad, 0.040, 0.160)

    # Dry-friction bending ratio (bounded strictly for explicit/learned optimizer stability)
    hyst_ratio = 0.30 + 0.22 * w_norm - 0.08 * is_drapy
    hyst_ratio = np.clip(hyst_ratio, 0.18, 0.52)

    # Compression softening ratio: soft knits/drapy ~0.24, poplin/twill ~0.32, heavy canvas/denim ~0.46
    comp_ratio = 0.28 + 0.18 * w_norm - 0.06 * is_knit - 0.04 * is_drapy
    comp_ratio = np.clip(comp_ratio, 0.20, 0.55)

    # Optional explicit overrides from material.json
    overrides = material.get("kes_hysteresis") if isinstance(material, dict) else None
    if isinstance(overrides, dict):
        if "yield_angle_rad" in overrides:
            yield_rad[:] = float(overrides["yield_angle_rad"])
        if "hyst_ratio" in overrides:
            hyst_ratio[:] = float(overrides["hyst_ratio"])
        if "comp_ratio" in overrides:
            comp_ratio[:] = float(overrides["comp_ratio"])

    return (
        yield_rad.astype(np.float32),
        hyst_ratio.astype(np.float32),
        comp_ratio.astype(np.float32),
    )
