"""Persistent material points on a paper piece. World positions are in metres."""

import math
from uuid import uuid4

from . import api, geometry, mesh_geometry, piece_mesh, placement


_idle_cache = {}
PIN_MODES = ('TEMP', 'PERMANENT', 'AVATAR')
PIN_MODE_LABELS = {
    'TEMP': '装配临时针（稳态后自动释放）',
    'PERMANENT': '永久世界定针（保持固定）',
    'AVATAR': '随人台定针（跟随皮肤运动）',
}


def _xy(value):
    if isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError('针位须为两个毫米坐标')
    x, y = value
    if any(isinstance(v, bool) or not math.isfinite(v) for v in (x, y)):
        raise ValueError('针位须为有限的毫米坐标')
    return [float(x), float(y)]


def _contains(piece, xy):
    """Even/odd crossing of monotone spans of the actual lines, arcs and cubics."""
    x, y = xy
    tol = 1e-6
    inside = False
    for index in range(len(piece['edges'])):
        curve = geometry._curve(piece, index)
        cuts = sorted({0., 1., *(t for t in curve.extrema() if 0 < t < 1)})
        for start, end in zip(cuts, cuts[1:]):
            a, b = curve.point(start), curve.point(end)
            if math.dist(a, xy) <= tol or math.dist(b, xy) <= tol:
                return True
            if abs(a[1] - b[1]) <= tol:
                if abs(y - a[1]) <= tol and min(a[0], b[0])-tol <= x <= max(a[0], b[0])+tol:
                    return True
                if a[1] == b[1]:
                    continue
            if (a[1] > y) == (b[1] > y):
                continue
            if curve.kind == 'LINE':
                cross = a[0] + (b[0]-a[0]) * ((y-a[1])/(b[1]-a[1]))
            else:
                lo, hi = start, end
                for _ in range(45):
                    mid = (lo + hi) / 2
                    if (curve.point(mid)[1] < y) == (b[1] > a[1]):
                        lo = mid
                    else:
                        hi = mid
                cross = curve.point((lo + hi) / 2)[0]
            if abs(cross - x) <= tol:
                return True
            if cross > x:
                inside = not inside
    return inside


def evaluate(document, records):
    result = {}
    for key, record in records.items():
        reason = _invalid_reason(document, record['piece'], record['xy'])
        mode = record.get('mode', 'TEMP')
        if mode not in PIN_MODES:
            mode = 'TEMP'
        result[key] = dict(record, mode=mode, valid=not reason, reason=reason)
    return result


def _invalid_reason(document, pid, xy, *, outside='落点已在净样外，请重放或删除'):
    piece = document['pieces'].get(pid)
    if piece is None or not _contains(piece, xy):
        return outside
    if piece.get('worked_holes'):
        from . import worked_holes
        key = worked_holes.opening_at(piece, xy)
        if key:
            name = document['fasteners'][key]['name']
            return f'落点在扣眼「{name}」的开口内，请移到布面。'
    return ''


def prepare(document, originals, actions):
    records = dict(originals)
    for action in actions:
        key = action['id']
        if not isinstance(key, str) or not key.strip():
            raise ValueError('固定点须有非空稳定 ID')
        if action['op'] == 'remove':
            if key not in records:
                raise ValueError('找不到要删除的固定点')
            del records[key]
        elif action['op'] == 'put':
            pid = action['piece']
            coord = _xy(action['xy'])
            reason = _invalid_reason(document, pid, coord, outside='落针处须在所选裁片净样内或边界上')
            if reason:
                raise ValueError(reason)
            old = records.get(key)
            if old:
                name = old['name']
            else:
                used = {p['name'] for p in records.values()}
                i = 1
                while f'针 {i}' in used:
                    i += 1
                name = f'针 {i}'
            mode = action.get('mode', old.get('mode', 'TEMP') if old else 'TEMP')
            if mode not in PIN_MODES:
                raise ValueError(f'未知定针模式：{mode!r}，须为 TEMP、PERMANENT 或 AVATAR。')
            rec = dict(id=key, name=name, piece=pid, xy=coord)
            if mode != 'TEMP':
                rec['mode'] = mode
            records[key] = rec
        elif action['op'] == 'set_mode':
            if key not in records:
                raise ValueError('找不到要修改模式的固定点')
            mode = action.get('mode', 'TEMP')
            if mode not in PIN_MODES:
                raise ValueError(f'未知定针模式：{mode!r}。')
            rec = dict(records[key])
            if mode == 'TEMP':
                rec.pop('mode', None)
            else:
                rec['mode'] = mode
            records[key] = rec
        else:
            raise ValueError('未知固定点操作')
    return records, evaluate(document, records)


def put(scene, piece_id, xy, *, pin_id=None, mode='TEMP', actor='agent'):
    """Place or re-place one persistent point; its stable ID survives remeshing."""
    key = uuid4().hex if pin_id is None else pin_id
    api.commit(scene, {'pin_actions': [dict(op='put', id=key, piece=piece_id, xy=xy, mode=mode)]}, actor=actor)
    result = api.view(scene)['pins'][key]
    return dict(result, xy=list(result['xy']))


def set_mode(scene, pin_id, mode, *, actor='agent'):
    """Switch a pin between TEMP (auto-release), PERMANENT (world-locked), and AVATAR (skin-following)."""
    api.commit(scene, {'pin_actions': [dict(op='set_mode', id=pin_id, mode=mode)]}, actor=actor)
    return dict(api.view(scene)['pins'][pin_id])


def remove(scene, pin_id, *, actor='agent'):
    return api.commit(scene, {'pin_actions': [dict(op='remove', id=pin_id)]}, actor=actor)


def bind_triangle(xy, chart, faces, *, boundary_tolerance_mm=0.):
    """Find a material triangle and weights. Optional tolerance covers curved outline chords."""
    x, y = xy
    nearest = None
    best = boundary_tolerance_mm**2
    for face in faces:
        i, j, k = (int(v) for v in face)
        ax, ay = chart[i][:2]
        bx, by = chart[j][:2]
        cx, cy = chart[k][:2]
        abx, aby, acx, acy = bx-ax, by-ay, cx-ax, cy-ay
        det = abx*acy - aby*acx
        if abs(det) < 1e-14:
            continue
        if not (min(ax,bx,cx)-boundary_tolerance_mm-1e-7 <= x <= max(ax,bx,cx)+boundary_tolerance_mm+1e-7
                and min(ay,by,cy)-boundary_tolerance_mm-1e-7 <= y <= max(ay,by,cy)+boundary_tolerance_mm+1e-7):
            continue
        u = ((x-ax)*acy - (y-ay)*acx) / det
        v = (abx*(y-ay) - aby*(x-ax)) / det
        weights = (1.-u-v, u, v)
        if min(weights) >= -1e-8:
            weights = tuple(max(0., float(w)) for w in weights)
            total = sum(weights)
            return (i,j,k), tuple(w/total for w in weights)
        if boundary_tolerance_mm > 0:
            corners = ((ax,ay), (bx,by), (cx,cy))
            for n in range(3):
                m = (n+1) % 3
                px, py = corners[n]
                dx, dy = corners[m][0]-px, corners[m][1]-py
                t = max(0., min(1., ((x-px)*dx+(y-py)*dy)/(dx*dx+dy*dy)))
                distance_sq = (x-px-t*dx)**2 + (y-py-t*dy)**2
                if distance_sq <= best:
                    best = distance_sq
                    weights = [0., 0., 0.]
                    weights[n], weights[m] = 1.-t, t
                    nearest = (i,j,k), tuple(weights)
    return nearest


def idle_position(scene, record):
    if not record['valid']:
        return None
    pid = record['piece']
    doc = api.view(scene)
    spatial = doc['placements'][pid]
    obj = piece_mesh.object_for(scene, pid)
    if obj is not None:
        mesh = obj.data
        key = (scene.as_pointer(), pid)
        token = (id(doc), mesh.as_pointer(), mesh.get(piece_mesh.MESH_TOKEN),
                 piece_mesh._records(scene)[pid]['fingerprint'])
        entry = _idle_cache.get(key)
        if entry is None or token != entry[0]:
            entry = (token, {})
            if piece_mesh.status(scene, pid)['state'] == 'ready':
                raw = piece_mesh._rest(mesh)
                triangles = piece_mesh._triangles(mesh)
                entry = (token, {}, tuple(zip(raw[::3], raw[1::3])),
                         tuple(zip(triangles[::3], triangles[1::3], triangles[2::3])))
            _idle_cache[key] = entry
        if len(entry) == 4:
            coord = tuple(record['xy'])
            positions = entry[1]
            if coord not in positions:
                hit = bind_triangle(coord, entry[2], entry[3], boundary_tolerance_mm=mesh_geometry._BOUNDARY_ERROR)
                if hit:
                    indices, weights = hit
                    positions[coord] = tuple(sum(mesh.vertices[i].co[d]*w for i,w in zip(indices, weights))
                                             for d in range(3))
            if coord in positions:
                return positions[coord]
    if spatial.get('wrap') or any(row['arrange'] for row in doc['pieces'][pid].get('pleats', {}).values()):
        from . import internal_surface
        point = internal_surface.point(scene, doc, pid, record['xy'])
        return tuple(point) if point is not None else None
    return tuple(v * .001 for v in placement.map_point(spatial, record['xy']))
