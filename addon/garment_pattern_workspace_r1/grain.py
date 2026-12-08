"""Paper-local grain arrows and shared directional fabric recipes."""
from copy import deepcopy
import math

from . import api
from .backends.fabric_data import fabric_coefficients


PARAMETERS = ('warp_stretch', 'weft_stretch', 'warp_bend', 'weft_bend')
READINGS = ('warp_extension_mm', 'weft_extension_mm', 'warp_drop_mm', 'weft_drop_mm')


def blank():
    return {'origin': None, 'direction': None, 'fabric': None}


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label}不能为空')
    return value


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('布纹与面料数值须为有限数字')
    return float(value)


def _factor(value, key='warp_stretch'):
    value = _number(value)
    if key == 'shear_ease':
        if not .1 <= value <= 10.:
            raise ValueError('剪切柔量范围为 0.1 至 10，1 为原面料基准。')
        return value
    if value < .1 or (key.endswith('_stretch') and value > 10.):
        raise ValueError('拉伸柔量范围为 0.1 至 10，弯曲柔量至少为 0.1')
    return value


def _properties(fabric):
    values = tuple(float(fabric[key]) for key in PARAMETERS)
    if 'areal_density_g_m2' in fabric:
        values += (float(fabric['areal_density_g_m2']),)
    # Keep legacy fingerprints byte-for-byte when placement is the rest shape.
    if fabric.get('rest_shape', 'PLACEMENT') == 'PAPER':
        values += ('PAPER',)
    shear = fabric.get('shear_ease', 1.)
    if shear != 1.:
        values += ('shear_ease', float(shear))
    return values


def fabric_signature(fabric):
    return api._signature(_properties(fabric))


def material_key(doc, pid):
    grain = doc['grains'].get(pid)
    if not grain or not grain['fabric']:
        return None
    fabric = doc['fabrics'][grain['fabric']]
    direction = grain['direction']
    if direction:
        # Reversing the arrow by a half turn keeps the same pair of elastic axes.
        x, y = direction
        direction = (round(x*x-y*y, 12), round(2*x*y, 12))
    return (direction, *_properties(fabric))


def _recipe(action, old):
    name = _text(action.get('name', old['name'] if old else action['id']), '面料名称')
    values = {key: _factor(action.get(key, old[key] if old else 1.), key) for key in PARAMETERS}
    if 'shear_ease' in action:
        values['shear_ease'] = _factor(action['shear_ease'], 'shear_ease')
    if 'areal_density_g_m2' in action:
        density = _number(action['areal_density_g_m2'])
        if density <= 0:
            raise ValueError('面密度必须大于零')
        values['areal_density_g_m2'] = density
    if 'rest_shape' in action or old is None:
        mode = action.get('rest_shape', 'PAPER')
        if mode not in ('PAPER', 'PLACEMENT'):
            raise ValueError('布料自然形须选择纸样或按原摆位')
        values['rest_shape'] = mode
    return dict(old or {}, id=action['id'], name=name, **values)


def _direction(action):
    x, y = action['origin']
    theta = math.radians(_number(action['angle_deg']) % 360.)
    return dict(origin=[_number(x), _number(y)], direction=[round(math.cos(theta), 15), round(math.sin(theta), 15)])


def prepare(document, raw, actions):
    """Copy-on-write records; validate every action before the scene is changed."""
    arrows = dict(raw['grains'])
    fabrics = dict(raw['fabrics'])
    for action in actions:
        op = action['op']
        if op in ('direction','assign','clear_direction'):
            pid = action['piece']
            if pid not in document['pieces']:
                raise ValueError(f'未找到裁片 {pid!r}')
            record = arrows.get(pid) or blank()
            if op == 'assign':
                key = action['fabric']
                if key is not None and key not in fabrics:
                    raise ValueError(f'找不到面料 {key!r}')
                record = dict(record, fabric=key)
            elif op == 'direction':
                record = dict(record, **_direction(action))
            else:
                record = dict(record, origin=None, direction=None)
            if record == blank():
                arrows.pop(pid, None)
            else:
                arrows[pid] = record
            continue
        key = _text(action['id'], '面料 ID')
        old = fabrics.get(key)
        if op == 'fabric':
            fabrics[key] = _recipe(action, old)
        elif op == 'ppf_material':
            if old is None or 'coefficients' not in action:
                raise ValueError('请指定已有面料和 PPF 系数，传空值可移除原生卡。')
            result = dict(old)
            values = action['coefficients']
            if values is None:
                result.pop('ppf_coefficients', None)
            else:
                density = float(old.get('areal_density_g_m2', 1000.)) / 1000.
                result['ppf_coefficients'] = fabric_coefficients(key, density, values)
            fabrics[key] = result
        elif op == 'copy':
            source = fabrics.get(action['source'])
            if source is None or old is not None:
                raise ValueError('复制面料需要已存在的来源及新的面料 ID')
            fabrics[key] = dict(deepcopy(source), id=key, name=_text(action['name'], '面料名称'))
        elif op == 'measure':
            if old is None or action['signature'] != fabric_signature(old):
                raise ValueError('面料参数已改变，请重新测量当前面料')
            result = deepcopy(action['result'])
            for field in READINGS:
                _number(result[field])
            if 'shear_frame' in result:
                frame = result['shear_frame']
                if not isinstance(frame, dict) or any(_number(frame.get(key)) <= 0 for key in
                        ('horizontal_force_n', 'angle_deg', 'edge_offset_mm', 'frame_length_mm', 'frame_width_mm')):
                    raise ValueError('请重新测量剪切试框的角度、尺寸和拉力。')
            # Validate any protocol / convergence metadata before persistence.
            api._dump(result)
            fabrics[key] = dict(old, measurement={'signature':action['signature'], 'result':result})
        else:
            raise ValueError(f'未知布纹操作 {op!r}')
    return arrows, fabrics


def _commit(scene, action, actor):
    return api.commit(scene, {'grain_actions':[action]}, actor=actor)


def set_direction(scene, piece_id, origin, angle_deg, *, actor='agent'):
    """Set degrees counterclockwise from local paper +X; origin is paper millimetres."""
    return _commit(scene, dict(op='direction', piece=piece_id, origin=origin, angle_deg=angle_deg), actor)


_OMITTED = object()


def put_fabric(scene, fabric_id, name, *, warp_stretch=_OMITTED, weft_stretch=_OMITTED,
               warp_bend=_OMITTED, weft_bend=_OMITTED, areal_density_g_m2=None,
               rest_shape=_OMITTED, shear_ease=_OMITTED, actor='agent'):
    """Create a recipe or update only the supplied physical properties."""
    action = dict(op='fabric', id=fabric_id, name=name)
    settings = dict(warp_stretch=warp_stretch, weft_stretch=weft_stretch,
                    warp_bend=warp_bend, weft_bend=weft_bend, rest_shape=rest_shape, shear_ease=shear_ease)
    action.update((key, value) for key, value in settings.items() if value is not _OMITTED)
    if areal_density_g_m2 is not None:
        action['areal_density_g_m2'] = areal_density_g_m2
    return _commit(scene, action, actor)


def copy_fabric(scene, source_id, new_id, name, *, actor='agent'):
    return _commit(scene, dict(op='copy', source=source_id, id=new_id, name=name), actor)


def assign(scene, piece_id, fabric_id, *, actor='agent'):
    return _commit(scene, dict(op='assign', piece=piece_id, fabric=fabric_id), actor)


def set_ppf_material(scene, fabric_id, coefficients, *, actor='agent'):
    """Store the GPU coefficients on the assigned fabric. None removes the native card."""
    return _commit(scene, dict(op='ppf_material', id=fabric_id, coefficients=coefficients), actor)


def store_measurement(scene, fabric_id, signature, result, *, actor='agent'):
    return _commit(scene, dict(op='measure', id=fabric_id, signature=signature, result=result), actor)
