"""Cut a material chart on a directed chord and insert parallel, measured pleat bands."""
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import math

from . import cut_geometry, dart_geometry, geometry as g, internal_lines, pins, seams


EPS = 1e-6


def _line(a, b):
    return g._Curve(tuple(a), tuple(b), {'kind': 'LINE'})


def _anchor(piece, anchor):
    index = seams._edge_index(piece, anchor['edge_id'])
    curve = g._curve(piece, index)
    t = g._parameter_at_distance(curve, seams._number(anchor['along_mm'], '褶线沿边距离'))
    return index, t, curve.point(t)


def _parallel_chord(piece, origin, axis):
    projections = [g._dot(g._sub(curve.point(t), origin), axis)
                   for i in range(len(piece['edges'])) for curve in (g._curve(piece, i),)
                   for t in (0., 1., *dart_geometry._projection_extrema(curve, axis))]
    ray = _line(g._add(origin, g._scale(axis, min(projections)-1.)),
                g._add(origin, g._scale(axis, max(projections)+1.)))
    crossings = []
    for i, edge in enumerate(piece['edges']):
        curve = g._curve(piece, i)
        hits, overlaps = cut_geometry.contacts(ray, curve)
        if overlaps:
            raise ValueError(f'褶线与净边 {edge["id"]} 重合。')
        for u, t in hits:
            point = curve.point(t)
            if not any(math.dist(point, old[3]) < EPS for old in crossings):
                crossings.append((u, i, t, point))
    if len(crossings) != 2:
        raise ValueError('平移后的褶线须唯一贯通净样；请检查褶距、中央面宽及凹口。')
    return [row[1:] for row in sorted(crossings)]


def _check_chord(piece, a, b):
    if math.dist(a, b) < EPS or not pins._contains(piece, g._mix(a, b, .5)):
        raise ValueError('褶线须在净样内贯通两处不同的净边位置。')
    ray = _line(a, b)
    for i, edge in enumerate(piece['edges']):
        hits, overlaps = cut_geometry.contacts(ray, g._curve(piece, i))
        if overlaps or any(min(math.dist(ray.point(t), end) for end in (a, b)) > EPS for t, _ in hits):
            raise ValueError(f'褶线穿过或重合净边 {edge["id"]}。')
    for identity, guide in piece.get('pleat_guides', {}).items():
        for unit in guide['units']:
            for line in unit['lines']:
                if g._segments_contact(a, b, *line):
                    raise ValueError(f'开线碰到已有褶裥 {identity}。')
    for identity, dart in dart_geometry.resolve_all(piece).items():
        if any(g._segments_contact(a, b, dart['tip'], dart[k]) for k in ('mouth_a', 'center', 'mouth_b')):
            raise ValueError(f'褶线碰到省道 {identity}。')


def _boundary_ref(piece, xy):
    distance, i, t = min((distance, i, t) for i in range(len(piece['edges']))
                         for distance, t, _ in (cut_geometry.nearest(g._curve(piece, i), xy),))
    if distance > EPS:
        raise ValueError('褶线端点没有落在展开净边上。')
    curve = g._curve(piece, i)
    if math.dist(xy, curve.a) <= EPS:
        t = 0.
    elif math.dist(xy, curve.b) <= EPS:
        t = 1.
    return [piece['edges'][i]['id'], t]


@dataclass
class MaterialMap:
    pleat_id: str
    start: tuple
    end: tuple
    delta: tuple
    before: dict
    after: dict
    moving: dict
    edge_map: dict

    def turn(self, xy):
        return list(g._add(xy, self.delta))

    def moving_at(self, xy, label):
        if g._distance_to_segment(xy, self.start, self.end) < EPS:
            raise ValueError(f'{label} 压在褶裥 {self.pleat_id} 开线上，请指定保留岸。')
        return pins._contains(self.moving, xy)

    def material_point(self, xy, label):
        return self.turn(xy) if self.moving_at(xy, label) else list(xy)

    def material_anchor(self, edge_id, along_mm, label, bank=None):
        old = g._curve(self.before, seams._edge_index(self.before, edge_id))
        xy = old.point(g._parameter_at_distance(old, along_mm))
        at_cut = any(math.dist(xy, point) < EPS for point in (self.start, self.end))
        if at_cut and bank not in ('fixed', 'moving'):
            raise ValueError(f'{label} 落在褶裥 {self.pleat_id} 的切口，请指定固定岸或移动岸。')
        rows = [r for r in self.edge_map[edge_id]
                if r['source_start_mm']-EPS <= along_mm <= r['source_end_mm']+EPS
                and (not at_cut or r['moving'] == (bank == 'moving'))]
        if not rows and at_cut:
            # At an original corner, the selected copy may be on the other incident edge.
            for eid, source in self.edge_map.items():
                curve = g._curve(self.before, seams._edge_index(self.before, eid))
                for r in source:
                    if r['moving'] != (bank == 'moving'):
                        continue
                    for key in ('start', 'end'):
                        mm = r['source_'+key+'_mm']
                        if math.dist(curve.point(g._parameter_at_distance(curve, mm)), xy) < EPS:
                            return r['edge'], r['destination_'+key+'_mm']
        if len(rows) != 1:
            raise ValueError(f'{label} 无法唯一映射到展开后的净边。')
        r = rows[0]
        return r['edge'], min(r['destination_end_mm'], max(0., along_mm-r['source_start_mm']))


def _move_darts(material):
    before, after = material.before, material.after
    for identity, dart in dart_geometry.resolve_all(before).items():
        source = deepcopy(before['darts'][identity])
        for key, (i, t) in dart['boundary_refs'].items():
            curve = g._curve(before, i)
            eid, mm = material.material_anchor(before['edges'][i]['id'], curve.length(end=t), identity)
            source['anchor_'+key] = {'edge_id': eid, 'along_mm': mm}
        center = source['anchor_center']
        source.update(center, tip_mm=material.material_point(dart['tip'], identity))
        source['boundary_source'] = list(seams._edge_identity(after, seams._edge_index(after, center['edge_id'])))
        after['darts'][identity] = source


def _insert(piece, rec, endpoints, delta, suffix):
    (ia, ta, a), (ib, tb, b) = endpoints
    _check_chord(piece, a, b)
    n = len(piece['edges'])
    qa, qb = (ia+ta) % n, (ib+tb) % n
    arc_moves = (internal_lines._winding(piece) > 0.) == (rec['add_side'] == 'RIGHT')
    first_moving = qa if arc_moves else qb
    prefix = 'pleat-' + sha256((rec['id']+'|'+suffix).encode()).hexdigest()[:14]
    rows = []
    for i, edge in enumerate(piece['edges']):
        curve = g._curve(piece, i)
        cuts = sorted({0., 1., *(t for ei, t, _ in endpoints if ei == i and 0. < t < 1.)})
        for part, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
            if curve.length(lo, hi) < EPS:
                continue
            moving = (((i+(lo+hi)/2.-qa) % n < (qb-qa) % n) == arc_moves)
            shape = curve.trim(edge, lo, hi)
            if part:
                shape['id'] = f'{prefix}-{edge["id"]}-{part}'
            rows.append(dict(q=i+lo, start=curve.point(lo), end=curve.point(hi), source=edge['id'],
                             shape=shape, low=curve.length(end=lo), high=curve.length(end=hi),
                             point=deepcopy(piece['points'][i]) if lo == 0. else {}, moving=moving))
    moving = sorted((r for r in rows if r['moving']), key=lambda r: round((r['q']-first_moving) % n, 10))
    region = {'edges': [r['shape'] for r in moving]+[{'kind':'LINE'}],
              'points': [dict(x=x, y=y) for x, y in [r['start'] for r in moving]+[moving[-1]['end']]]}
    result = dict(piece, points=[], edges=[], anchors=deepcopy(piece.get('anchors', [])),
                  pleat_guides=deepcopy(piece.get('pleat_guides', {})))
    if piece.get('darts'):
        result['darts'] = {}
    material = MaterialMap(rec['id'], a, b, delta, piece, result, region, {e['id']: [] for e in piece['edges']})
    for index, row in enumerate(rows):
        prior = rows[index-1]
        point, xy = row['point'], row['start']
        shape = deepcopy(row['shape'])
        if prior['moving'] != row['moving']:
            role = 'start' if math.dist(xy, a) < EPS else 'end'
            fixed_id = point.get('id', f'{prefix}-{role}-fixed')
            moving_id = f'{prefix}-{role}-moving'
            other_xy = material.turn(xy) if prior['moving'] else xy
            other = {'id': moving_id} if prior['moving'] else dict(point, id=fixed_id)
            result['points'].append(dict(other, x=other_xy[0], y=other_xy[1]))
            result['edges'].append(dict(id=f'{prefix}-{role}-bridge', kind='LINE'))
            point = {'id': moving_id} if row['moving'] else dict(point, id=fixed_id)
        if row['moving']:
            xy = material.turn(xy)
            for k in ('c1','c2','center'):
                if k in shape:
                    shape[k] = material.turn(shape[k])
        result['points'].append(dict(point, x=xy[0], y=xy[1]))
        result['edges'].append(shape)
        material.edge_map[row['source']].append(dict(piece=piece['id'], edge=shape['id'], moving=row['moving'],
            source_start_mm=row['low'], source_end_mm=row['high'], destination_start_mm=0.,
            destination_end_mm=row['high']-row['low']))
    for anchor in result['anchors']:
        anchor['edge'], anchor['distance'] = material.material_anchor(anchor['edge'], anchor['distance'], anchor['id'])
    g.validate(result)
    _move_darts(material)
    for identity, guide in result['pleat_guides'].items():
        for unit in guide['units']:
            for line in unit['lines']:
                line[:] = [material.material_point(point, identity) for point in line]
            unit['refs'] = [[_boundary_ref(result, p) for p in line] for line in unit['lines']]
    return material


def _run(piece, record, maps):
    rec = dict(record)
    kind, identity = rec['kind'], rec['id']
    if kind not in ('CREASE', 'KNIFE', 'BOX_IN', 'BOX_OUT') or rec.get('add_side','LEFT') not in ('LEFT','RIGHT'):
        raise ValueError('褶型或加量侧无效。')
    rec.setdefault('add_side', 'LEFT')
    if identity in piece.get('pleat_guides', {}):
        raise ValueError(f'重复的褶裥身份 {identity}。')
    first = [_anchor(piece, rec[key]) for key in ('start', 'end')]
    a, b = (ref[2] for ref in first)
    axis, _ = internal_lines._unit(a, b)
    normal = g._scale(g._left(axis), 1. if rec['add_side'] == 'LEFT' else -1.)
    box = kind.startswith('BOX_')
    depth = seams._number(rec.get('depth_mm', 0.), '折入深度')
    width = seams._number(rec.get('face_width_mm', 2.*depth), '中央面宽')
    pitch = seams._number(rec.get('pitch_mm', 0.), '褶距')
    count = rec.get('count', 1)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError('褶数须为正整数。')
    if kind != 'CREASE' and depth <= 0. or box and width <= 0.:
        raise ValueError('插褶深度和箱褶中央面宽须大于零。')
    if count > 1 and pitch <= (width if box else 0.):
        raise ValueError('重复褶距须为正，且相邻箱褶的中央面须分开。')
    result = dict(piece, pleats={**piece.get('pleats', {}), identity: rec}, pleat_guides=dict(piece.get('pleat_guides', {})))
    result['pleat_guides'][identity] = {'kind': kind, 'units': []}
    retained=rec.get('use_cut_allowance',False)
    if retained and (kind!='KNIFE' or (count>1 and pitch<=2.*depth)):
        raise ValueError('原布刀褶的相邻褶间距须大于两倍折深。')
    added = 0. if kind == 'CREASE' or retained else (4. if box else 2.)*depth
    def at(offset):
        return _parallel_chord(result, g._add(a, g._scale(normal, offset)), axis)
    for j in range(count):
        origin = j*(pitch+added)
        endpoints = at(origin) if j else first
        if kind == 'CREASE':
            _check_chord(result, endpoints[0][2], endpoints[1][2])
            offsets, hinges, center = [0.], [0], 0
            lines = [[list(ref[2]) for ref in endpoints]]
        elif retained:
            offsets, hinges, center = [0.,depth,2.*depth], [0,1], None
            lines=[]
            for offset in offsets:
                refs=endpoints if offset==0. else at(origin+offset)
                _check_chord(result,refs[0][2],refs[1][2])
                lines.append([list(ref[2]) for ref in refs])
        else:
            material = _insert(result, rec, endpoints, g._scale(normal, 2.*depth), f'{j}-a')
            maps.append(material)
            result = material.after
            start_line = [ref[2] for ref in endpoints]
            lines = [[list(g._add(p, g._scale(normal, d))) for p in start_line] for d in (0.,depth,2.*depth)]
            offsets, hinges, center = [0.,depth,2.*depth], [0,1], None
            if box:
                middle = at(origin+2.*depth+width*.5)
                second = at(origin+2.*depth+width)
                _check_chord(result, middle[0][2], middle[1][2])
                material = _insert(result, rec, second, g._scale(normal, 2.*depth), f'{j}-b')
                maps.append(material)
                result = material.after
                lines.append([list(ref[2]) for ref in middle])
                lines.extend([[list(g._add(ref[2], g._scale(normal, d))) for ref in second]
                              for d in (0.,depth,2.*depth)])
                offsets += [2.*depth+width*.5,2.*depth+width,3.*depth+width,4.*depth+width]
                hinges, center = [1,2,4,5], 3
        refs = [[_boundary_ref(result, xy) for xy in line] for line in lines]
        # Do not mutate earlier map snapshots when registering the completed unit.
        guides = deepcopy(result['pleat_guides'])
        guides[identity]['units'].append(dict(lines=lines, refs=refs, offsets_mm=offsets, hinges=hinges, center_row=center))
        result = dict(result, pleat_guides=guides)
    return result


def apply(piece, records, *, return_maps=False):
    maps = []
    for rec in records.values() if isinstance(records, dict) else records:
        try:
            piece = _run(piece, rec, maps)
        except ValueError as error:
            raise ValueError(f'褶裥 {rec.get("id","?")}：{error}') from error
    return (piece, maps) if return_maps else piece
