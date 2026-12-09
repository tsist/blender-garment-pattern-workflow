"""Repeatable virtual fabric tests using the same material constraints as the garment preview."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from . import grain, piece_mesh, seam_physics, seam_solver


_LENGTH_MM = 90.
_WIDTH_MM = 25.
_CLAMP_MM = 45.
_HEIGHT_M = .14
_PULL_N = .03
_GRAVITY = 9.81
_FPS = 24
_SUBSTEPS = 4
_REFINED_SUBSTEPS = 8
_LOAD_RAMP = 12
_MINIMUM_FRAMES = 36
_MAXIMUM_FRAMES = 300
_STABLE_FRAMES = 12
_STABLE_SPEED_MM_S = .15
_TRIALS = (('warp', 'extension'), ('weft', 'extension'), ('warp', 'drop'), ('weft', 'drop'))


class _Unsettled(ValueError):
    pass


@dataclass(frozen=True)
class _Coupon:
    group: seam_solver.Group
    chart: tuple
    fixed: tuple
    tips: tuple
    spacing_along_mm: float
    spacing_across_mm: float


def _coupon(spacing_mm):
    spacing = piece_mesh._spacing(spacing_mm)
    half_steps = math.ceil(_CLAMP_MM / spacing)
    length_steps = 2 * half_steps
    width_steps = math.ceil(_WIDTH_MM / spacing)
    along, across = _CLAMP_MM / half_steps, _WIDTH_MM / width_steps
    columns = length_steps + 1
    chart = tuple((i * along, j * across) for j in range(width_steps + 1) for i in range(columns))
    positions = tuple((x * .001, y * .001, _HEIGHT_M) for x, y in chart)
    triangles = []
    for j in range(width_steps):
        for i in range(length_steps):
            origin = j * columns + i
            a, b, c, d = origin, origin + 1, origin + columns, origin + columns + 1
            pair = ((a, b, c), (b, d, c)) if (i + j) % 2 else ((a, b, d), (a, d, c))
            triangles.extend(pair)
    fixed = tuple(index for index in range(len(chart)) if index % columns <= half_steps)
    tips = tuple(index for index in range(len(chart)) if index % columns == length_steps)
    group = seam_solver.Group((('coupon', 0, len(chart)),), positions, tuple(triangles), ())
    return _Coupon(group, chart, fixed, tips, along, across)


def _snapshot(fabric):
    values = dict(fabric)
    values.update((key, grain._factor(values.get(key), key)) for key in grain.PARAMETERS)
    values['shear_ease'] = grain._factor(values.get('shear_ease', 1.), 'shear_ease')
    return values


def _shear_frame(coupon, fabric):
    """Prescribe rhombus motion with inextensible frame sides and measure horizontal reaction."""
    material = {'coupon': (coupon.chart, (1., 0.), fabric)}
    solver = seam_physics.Solver(coupon.group, materials=material)
    sheet, = solver.materials
    weights = sheet.physical_weights(solver.material_reference_area)
    rest = np.asarray(coupon.group.points)
    width = _WIDTH_MM * .001
    offset = width * math.sin(math.radians(5.))

    def energy(horizontal):
        # Moving the top bar along its circular guide changes the yarn angle;
        # both material axes keep their original length and the surface stays flat.
        sine = horizontal / width
        positions = rest.copy()
        positions[:, 0] += rest[:, 1] * sine
        positions[:, 1] *= math.sqrt(1. - sine * sine)
        errors = sheet._targets(positions, sheet._project(positions))
        return .5 * float(weights @ np.einsum('ij,ij->i', errors, errors))

    delta = width * 1e-5
    reaction = (energy(offset + delta) - energy(offset - delta)) / (2 * delta)
    return dict(angle_deg=5., frame_length_mm=_LENGTH_MM, frame_width_mm=_WIDTH_MM,
                edge_offset_mm=offset * 1000., horizontal_force_n=reaction)


def _frame_limit(fabric, substeps):
    # Very flexible fabrics can take longer to settle into the vertical tail.
    # Extend only the refined pass, retaining the original convergence test.
    flexible = max(fabric['warp_bend'], fabric['weft_bend']) > 10.
    return 2 * _MAXIMUM_FRAMES if flexible and substeps == _REFINED_SUBSTEPS else _MAXIMUM_FRAMES


def _run(coupon, fabric, axis, kind, substeps=_SUBSTEPS):
    materials = {'coupon': (coupon.chart, axis, fabric)}
    solver = seam_physics.Solver(coupon.group, materials=materials, fixed_vertices=coupon.fixed)
    rest = np.asarray(coupon.group.points)
    fixed = np.asarray(coupon.fixed)
    tips = np.asarray(coupon.tips)
    masses = np.asarray(solver.mass)
    tip_weights = masses[tips] / masses[tips].sum()
    pull = np.zeros_like(rest)
    if kind == 'extension':
        assigned_force = _PULL_N * tip_weights
        pull[tips, 0] = assigned_force / masses[tips]
    gravity = 0. if kind == 'extension' else _GRAVITY
    reported_force = float(np.dot(pull[:, 0], masses))
    reference_tip = tip_weights @ rest[tips]
    prior = rest
    stable = deque(maxlen=_STABLE_FRAMES)
    maximum_clamp_drift = 0.
    for frame in range(1, _frame_limit(fabric, substeps) + 1):
        ramp = min(1., frame / _LOAD_RAMP)
        loaded = pull * (ramp * ramp * (3. - 2. * ramp))
        positions = np.asarray(solver.advance(_FPS, substeps, gravity=gravity, acceleration=loaded))
        if not np.isfinite(positions).all():
            raise ValueError('面料试片出现不可用的位置，请检查物性值。')
        speed = float(np.linalg.norm(positions - prior, axis=1).max() * _FPS * 1000)
        drift = float(np.linalg.norm(positions[fixed] - rest[fixed], axis=1).max() * 1000)
        maximum_clamp_drift = max(maximum_clamp_drift, drift)
        tip = tip_weights @ positions[tips]
        response = tip[0] - reference_tip[0] if kind == 'extension' else reference_tip[2] - tip[2]
        if frame >= _MINIMUM_FRAMES and speed <= _STABLE_SPEED_MM_S:
            stable.append((float(response * 1000), speed))
        else:
            stable.clear()
        if len(stable) == _STABLE_FRAMES:
            displacements, speeds = zip(*stable)
            yield frame, {
                'response_mm': float(np.mean(displacements)),
                'tail_range_mm': max(displacements) - min(displacements),
                'tail_maximum_speed_mm_s': max(speeds),
                'clamp_maximum_drift_mm': maximum_clamp_drift,
                'frames': frame,
                'gravity_m_s2': gravity,
                'tip_force_n': reported_force,
                'mass_g': float(masses.sum() * 1000),
                'test_material_warp_xy': list(axis),
            }
            return
        prior = positions
        yield frame, None
    raise _Unsettled('面料试片在量测时段内仍有移动，请调整物性后重试。')


def _protocol_steps(fabric, spacing_mm, rotation_deg=0.):
    values = _snapshot(fabric)
    coupon = _coupon(spacing_mm)
    directions = ((1., 0.), (0., 1.)) if rotation_deg == 0. else ((0., 1.), (-1., 0.))
    progress = 0.
    for substeps, limit in ((_SUBSTEPS, .92), (_REFINED_SUBSTEPS, .999)):
        measured, begin = {}, progress
        try:
            for index, (direction, kind) in enumerate(_TRIALS):
                axis = directions[0 if direction == 'warp' else 1]
                key = f'{direction}_{kind}'
                for frame, result in _run(coupon, values, axis, kind, substeps):
                    if result is not None:
                        measured[key] = result
                    portion = frame / _frame_limit(values, substeps) if result is None else 1.
                    progress = begin + (limit - begin) * (index + portion) / len(_TRIALS)
                    yield {'progress': progress, 'trial': key, 'substeps': substeps}
        except ValueError as error:
            label = ('经向' if direction == 'warp' else '纬向') + ('拉伸' if kind == 'extension' else '悬挑')
            if not isinstance(error, _Unsettled) or substeps == _REFINED_SUBSTEPS:
                raise ValueError(f'{label}试片：{error}') from error
            # A refined run starts all four coupons afresh so their readouts
            # still use identical numerical settings and external loading.
            continue
        break
    report = {f'{key}_mm': value['response_mm'] for key, value in measured.items()}
    report['shear_frame'] = _shear_frame(coupon, values)
    report.update(
        length_mm=_LENGTH_MM, width_mm=_WIDTH_MM, clamp_length_mm=_CLAMP_MM,
        free_length_mm=_LENGTH_MM - _CLAMP_MM, requested_spacing_mm=float(spacing_mm),
        spacing_along_mm=coupon.spacing_along_mm, spacing_across_mm=coupon.spacing_across_mm,
        vertex_count=len(coupon.chart), clamp_vertex_count=len(coupon.fixed), tip_vertex_count=len(coupon.tips),
        axial_tip_force_n=_PULL_N, cantilever_gravity_m_s2=_GRAVITY,
        model_areal_density_kg_m2=measured['warp_extension']['mass_g'] * 1000 / (_LENGTH_MM * _WIDTH_MM),
        axial_load_ramp_frames=_LOAD_RAMP,
        fps=_FPS, substeps=substeps, stable_frames=_STABLE_FRAMES,
        retried_from_substeps=_SUBSTEPS if substeps != _SUBSTEPS else None,
        stable_speed_mm_s=_STABLE_SPEED_MM_S, material_axis_rotation_deg=rotation_deg, trials=measured,
    )
    yield {'progress': 1., 'result': report}


def _measure_nedo(fabric, spacing_mm=piece_mesh.DEFAULT_SPACING_MM):
    """Run standardized cantilever drape & axial stretch test on the exact Pure-Warp NeDO GPU solver."""
    import json, os, subprocess, tempfile
    from pathlib import Path
    from . import gpu_playback, grain_physics

    py, extra_pp = gpu_playback.runtime_spec()
    if py is None:
        return None
    values = _snapshot(fabric)
    coupon = _coupon(spacing_mm)
    backends_dir = Path(__file__).resolve().parent / 'backends'
    script = (
        "import json, sys, numpy as np\n"
        f"sys.path.insert(0, {str(backends_dir)!r})\n"
        "from nedo_solver import PureWarpNeDOSolver\n"
        "cfg = json.loads(sys.argv[1])\n"
        "chart_mm = np.asarray(cfg['chart'], dtype=np.float64)\n"
        "tris = np.asarray(cfg['tris'], dtype=np.int32)\n"
        "fixed = set(int(i) for i in cfg['fixed'])\n"
        "tips = np.asarray(cfg['tips'], dtype=np.int32)\n"
        "nv = len(chart_mm)\n"
        "rest_m = chart_mm * 0.001\n"
        "x0 = np.column_stack([rest_m[:, 0], rest_m[:, 1], np.full(nv, 0.5)])\n"
        "clamp_idx = sorted(fixed)\n"
        "pin_idx = np.asarray([[i, 0, 0] for i in clamp_idx], dtype=np.int32)\n"
        "pin_w = np.asarray([[1.0, 0.0, 0.0] for _ in clamp_idx], dtype=np.float32)\n"
        "pin_mode = np.ones(len(clamp_idx), dtype=np.int32)\n"
        "mat = {'model_baselines': cfg['baselines']}\n"
        "out = {}\n"
        "for axis_name, gdir in (('warp', [1.0, 0.0]), ('weft', [0.0, 1.0])):\n"
        "    data = dict(\n"
        "        x0_m=x0, rest_xy_m=rest_m, tri=tris,\n"
        "        piece_id=np.zeros(nv, dtype=np.int32), piece_names=np.asarray(['swatch']),\n"
        "        grain_xy=np.asarray([gdir], dtype=np.float64),\n"
        "        piece_density_kg_m2=np.asarray([cfg['density']], dtype=np.float64),\n"
        "        piece_compliance=np.asarray([cfg['compliance']], dtype=np.float64),\n"
        "        density_kg_m2=np.asarray(cfg['density'], dtype=np.float64),\n"
        "        station_seam=np.zeros(0, dtype=np.int32), seam_names=np.asarray([], dtype=str),\n"
        "        station_a_idx=np.zeros((0, 2), dtype=np.int32), station_a_w=np.zeros((0, 2)),\n"
        "        station_b_idx=np.zeros((0, 2), dtype=np.int32), station_b_w=np.zeros((0, 2)),\n"
        "        pin_names=np.asarray([f'p{i}' for i in clamp_idx]), pin_mode=pin_mode,\n"
        "        pin_idx=pin_idx, pin_w=pin_w, pin_target_m=x0[clamp_idx],\n"
        "        body_x_m=np.zeros((0, 3)), body_tri=np.zeros((0, 3), dtype=np.int32),\n"
        "    )\n"
        "    s = PureWarpNeDOSolver(data, mat, preset='fine', assembly_seconds=0.0, automatic_pin_release=False)\n"
        "    for _ in range(28):\n"
        "        q, _ = s.step_frame()\n"
        "    drop_mm = float((0.5 - q[tips, 2].mean()) * 1000.0)\n"
        "    out[axis_name + '_drop_mm'] = round(max(0.0, drop_mm), 3)\n"
        "    # Vertical hanging stretch under gravity + pull approximation\n"
        "    x_hang = np.column_stack([rest_m[:, 1], np.zeros(nv), 1.0 - rest_m[:, 0]])\n"
        "    data['x0_m'] = x_hang; data['pin_target_m'] = x_hang[clamp_idx]\n"
        "    s2 = PureWarpNeDOSolver(data, mat, preset='fine', assembly_seconds=0.0, automatic_pin_release=False)\n"
        "    for _ in range(20):\n"
        "        q2, _ = s2.step_frame()\n"
        "    ext_mm = float((x_hang[tips, 2].mean() - q2[tips, 2].mean()) * 1000.0)\n"
        "    out[axis_name + '_extension_mm'] = round(max(0.0, ext_mm), 3)\n"
        "print('NEDO_SWATCH ' + json.dumps(out))\n"
    )
    payload = dict(
        chart=[list(p) for p in coupon.chart],
        tris=[list(t) for t in coupon.group.triangles],
        fixed=sorted(coupon.fixed),
        tips=list(coupon.tips),
        density=float(values.get('areal_density_g_m2', 200.0)) * 0.001,
        compliance=[float(values.get(k, 1.0)) for k in ('warp_stretch', 'weft_stretch', 'shear_ease', 'warp_bend', 'weft_bend')],
        baselines=dict(extension=grain_physics._EXTENSION, shear=grain_physics._SHEAR, bend=grain_physics._BENDING),
    )
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONNOUSERSITE='1')
    for k in ('PYTHONHOME', 'PYTHONPATH'):
        env.pop(k, None)
    if extra_pp:
        env['PYTHONPATH'] = extra_pp
    try:
        res = subprocess.run(
            [str(py), '-B', '-c', script, json.dumps(payload)],
            capture_output=True, text=True, encoding='utf-8', errors='replace',
            timeout=60, env=env,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        if res.returncode != 0:
            return None
        for line in reversed(res.stdout.splitlines()):
            if line.startswith('NEDO_SWATCH '):
                measured = json.loads(line[len('NEDO_SWATCH '):])
                measured['shear_frame'] = _shear_frame(coupon, values)
                measured.update(
                    engine='nedo_pure_warp',
                    length_mm=_LENGTH_MM, width_mm=_WIDTH_MM, clamp_length_mm=_CLAMP_MM,
                    free_length_mm=_LENGTH_MM - _CLAMP_MM, requested_spacing_mm=float(spacing_mm),
                    model_areal_density_kg_m2=payload['density'], fps=_FPS,
                )
                return measured
    except Exception:
        return None
    return None


def measure_steps(fabric, *, spacing_mm=piece_mesh.DEFAULT_SPACING_MM):
    """Advance one simulation frame at a time; uses unified NeDO GPU swatch when available."""
    nedo_res = _measure_nedo(dict(fabric), spacing_mm=spacing_mm)
    if nedo_res is not None:
        yield {'progress': 1., 'result': nedo_res}
        return
    yield from _protocol_steps(dict(fabric), spacing_mm)


def measure(fabric, *, spacing_mm=piece_mesh.DEFAULT_SPACING_MM):
    """Return settled extension and cantilever drop in millimetres (NeDO GPU unified)."""
    for step in measure_steps(fabric, spacing_mm=spacing_mm):
        if 'result' in step:
            return step['result']
