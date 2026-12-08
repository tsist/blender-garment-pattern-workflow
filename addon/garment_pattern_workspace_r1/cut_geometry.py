"""Plan an exact split of an editable net outline by an open style line."""

import ast
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import math

from . import expressions, geometry, internal_lines, model, pins


_HIT = 2e-6
_TOL = 2e-8


def _bounded(value):
    return min(1., max(0., value))


def _polynomial(values, x):
    total = 0.
    for value in reversed(values):
        total = total * x + value
    return total


def _unit_roots(coefficients):
    values = list(coefficients)
    scale = max(map(abs, values))
    eps = max(1e-13 * scale, 1e-15)
    while len(values) > 1 and abs(values[-1]) <= eps:
        values.pop()
    if len(values) == 1:
        return []
    if len(values) == 2:
        root = -values[0] / values[1]
        return [root] if 0. <= root <= 1. else []
    limits = sorted({0., 1., *_unit_roots([i * c for i, c in enumerate(values)][1:])})
    heights = [_polynomial(values, t) for t in limits]
    roots = [t for t, height in zip(limits, heights) if abs(height) <= eps]
    for lo, hi, a, b in zip(limits, limits[1:], heights, heights[1:]):
        if (a < 0. < b) or (b < 0. < a):
            for _ in range(46):
                mid = (lo + hi) * .5
                if (_polynomial(values, mid) < 0.) == (a < 0.):
                    lo = mid
                else:
                    hi = mid
            roots.append((lo + hi) * .5)
    return roots


def nearest(curve, xy):
    """Return (distance, native parameter, point) against the actual curve."""
    if curve.kind == 'LINE':
        delta = geometry._sub(curve.b, curve.a)
        length2 = geometry._dot(delta, delta)
        t = _bounded(geometry._dot(geometry._sub(xy, curve.a), delta) / length2) if length2 else 0.
        at = curve.point(t)
        return math.dist(xy, at), t, at
    if curve.kind == 'ARC':
        dx, dy = geometry._sub(xy, curve.center)
        candidates = geometry._angle_parameters(curve.angle, curve.sweep, math.atan2(dy, dx), math.tau)
    else:
        first, second, third, last = curve.control
        p = (geometry._sub(first, xy), geometry._scale(geometry._sub(second, first), 3.),
             geometry._scale(geometry._sub(geometry._add(first, third), geometry._scale(second, 2.)), 3.),
             geometry._add(geometry._sub(last, first), geometry._scale(geometry._sub(second, third), 3.)))
        coefficients = [0.] * 6
        for i, a in enumerate(p):
            for j in range(1, 4):
                coefficients[i+j-1] += j * geometry._dot(a, p[j])
        candidates = _unit_roots(coefficients)
    return min((math.dist(xy, point), t, point) for t in (0., *candidates, 1.) for point in (curve.point(t),))


def _line_contacts(line, other):
    axis, length = internal_lines._unit(line.a, line.b)
    roots = internal_lines._projection_roots(other, line.a, axis)

    def station(point):
        return geometry._dot(geometry._sub(point, line.a), axis) / length

    if roots is not None:
        hits = []
        for t in roots:
            u = station(other.point(t))
            if -_HIT <= u * length <= length + _HIT:
                hits.append((_bounded(u), t))
        return hits, []
    limits = {0., 1., *other.extrema()}
    for end in (line.a, line.b):
        limits.update(internal_lines._projection_roots(other, end, geometry._left(axis)) or ())
    cuts = sorted(limits)
    hits = [(_bounded(u), t) for t in cuts if -_HIT <= (u := station(other.point(t))) * length <= length + _HIT]
    overlaps = []
    for lo, hi in zip(cuts, cuts[1:]):
        a, b = (station(other.point(t)) for t in (lo, hi))
        if 0. < station(other.point((lo+hi)*.5)) < 1. and abs(a-b)*length > _HIT:
            overlaps.append((_bounded(a), _bounded(b), lo, hi))
    return hits, overlaps


def _coincident_arcs(first, second):
    cuts = sorted({0., 1., *(nearest(first, p)[1] for p in (second.a, second.b))})
    overlaps = []
    for lo, hi in zip(cuts, cuts[1:]):
        if nearest(second, first.point((lo+hi)*.5))[0] <= _HIT and first.length(lo,hi) > _HIT:
            overlaps.append((lo, hi, nearest(second, first.point(lo))[1], nearest(second, first.point(hi))[1]))
    hits = [(t, u) for t in cuts for d, u, _ in (nearest(second, first.point(t)),) if d <= _HIT]
    return hits, overlaps


def contacts(first, second):
    """Return point parameters and coincident intervals. No display tessellation is involved."""
    if first.kind == 'LINE':
        return _line_contacts(first, second)
    if second.kind == 'LINE':
        hits, overlaps = _line_contacts(second, first)
        return [(t, u) for u, t in hits], [(c, d, a, b) for a, b, c, d in overlaps]
    if (first.kind == second.kind == 'ARC' and math.dist(first.center, second.center) <= _HIT
            and abs(first.radius-second.radius) <= _HIT):
        return _coincident_arcs(first, second)
    first_parts, second_parts = (internal_lines._curve_parts(curve) for curve in (first, second))
    overlaps, samples = [], []
    budget = [120000]
    for part_a in first_parts:
        for part_b in second_parts:
            if not geometry._boxes_meet(part_a[2], part_b[2], _HIT):
                continue
            same = None
            if first.kind == second.kind == 'CUBIC':
                same = internal_lines._overlapping_cubics(first, second, *part_a[:2], *part_b[:2], part_a[2], part_b[2])
            if same:
                a, b = same
                overlaps.append((a, b, nearest(second, first.point(a))[1], nearest(second, first.point(b))[1]))
                samples.extend((a, b))
            else:
                samples.extend(internal_lines._curved_contacts(first, second, [part_a], [part_b], budget))
    hits = []
    for t in sorted({0., 1., *samples}):
        gap, u, _ = nearest(second, first.point(t))
        if gap > _HIT:
            continue
        t, u = _refine(first, second, t, u)
        point = first.point(t)
        gap = math.dist(point, second.point(u))
        if gap <= _HIT and all(math.dist(point, first.point(previous)) > _HIT * 3 for previous, _ in hits):
            hits.append((t, u))
    return hits, overlaps


def _refine(first, second, t, u):
    for _ in range(8):
        delta = geometry._sub(second.point(u), first.point(t))
        if math.hypot(*delta) <= _TOL:
            break
        va, vb = first.velocity(t), second.velocity(u)
        cross = geometry._cross(va, vb)
        if abs(cross) <= 1e-12:
            break
        t = _bounded(t + geometry._cross(delta, vb) / cross)
        u = _bounded(u + geometry._cross(delta, va) / cross)
    return t, u


def _cubic_self_contact(curve):
    if curve.kind != 'CUBIC':
        return None
    a, b, c, d = curve.control
    first = geometry._scale(geometry._sub(b,a),3.)
    second = geometry._scale(geometry._sub(geometry._add(a,c),geometry._scale(b,2.)),3.)
    third = geometry._add(geometry._sub(d,a),geometry._scale(geometry._sub(b,c),3.))
    cross = geometry._cross(third,second)
    if abs(cross) <= 1e-12:
        for lo, hi, _ in internal_lines._curve_parts(curve):
            for other_lo, other_hi, _ in internal_lines._curve_parts(curve):
                if hi > other_lo:
                    continue
                box = geometry._bounds((curve.point(lo),curve.point(hi)))
                other_box = geometry._bounds((curve.point(other_lo),curve.point(other_hi)))
                hit = internal_lines._overlapping_cubics(curve,curve,lo,hi,other_lo,other_hi,box,other_box)
                if hit is not None:
                    return curve.point(sum(hit)*.5)
        return None
    total = -geometry._cross(third,first) / cross
    complement = -geometry._dot(geometry._add(first,geometry._scale(second,total)),third) / geometry._dot(third,third)
    pair = sorted(geometry._quadratic_roots(1.,-total,total**2-complement))
    if (len(pair) == 2 and 0. <= pair[0] < pair[1] <= 1.
            and math.dist(curve.point(pair[0]),curve.point(pair[1])) <= _HIT):
        return curve.point(pair[0])
    return None


def issue(key, kind, message, xy=None, options=(), **details):
    return dict(key=key, kind=kind, message=message, xy=list(xy) if xy is not None else None,
                options=list(options), **details)


def _candidates(piece, at):
    return sorted((dict(edge=edge['id'], edge_index=i, xy=list(xy), t=t, distance_mm=gap,
                         source_mm=curve.length(end=t))
                   for i, edge in enumerate(piece['edges']) for curve in (geometry._curve(piece,i),)
                   for gap, t, xy in (nearest(curve, at),)), key=lambda candidate: (candidate['distance_mm'], candidate['edge_index']))


def _end(piece, curve_line, which, choices, issues):
    start = which == 'start'
    old = geometry._xy(curve_line['points'][0 if start else -1])
    key = 'endpoint:' + which
    options = _candidates(piece, old)
    selected = choices.get(key)
    candidate = next((item for item in options if item['edge'] == selected), None) if selected is not None else options[0]
    if candidate is None or (selected is None and candidate['distance_mm'] > _HIT):
        nearest_edge = options[0]
        label = '起点' if start else '终点'
        menu = [dict(value=item['edge'], label=f"{item['edge']} · {item['distance_mm']:.3f} mm",
                     **{name:item[name] for name in ('edge','xy','distance_mm')}) for item in options[:5]]
        issues.append(issue(key, 'endpoint_gap', f"切线{label}距净边 {nearest_edge['distance_mm']:.3f} mm，请预览贴边。",
                            old, menu, distance_mm=nearest_edge['distance_mm'], candidate=nearest_edge))
        return None, options
    i, t = candidate['edge_index'], candidate['t']
    outline = piece['edges']
    curve = geometry._curve(piece, i)
    vertex = None
    equivalents = []
    if min(math.dist(candidate['xy'], curve.a), math.dist(candidate['xy'], curve.b)) <= _HIT:
        if math.dist(candidate['xy'], curve.b) < math.dist(candidate['xy'], curve.a):
            i = (i + 1) % len(outline)
        vertex = piece['points'][i]['id']
        t = 0.
        candidate = dict(candidate, edge=outline[i]['id'], edge_index=i, t=t, source_mm=0.,
                         xy=list(geometry._xy(piece['points'][i])))
        incoming = (i - 1) % len(outline)
        equivalents.append(dict(edge=outline[incoming]['id'], source_mm=geometry.edge_length(piece,incoming)))
    equivalents.append(dict(edge=candidate['edge'], source_mm=candidate['source_mm']))
    return dict(candidate, piece=piece['id'], vertex=vertex, sides=['A','B'], equivalents=equivalents), options


def _set_end(cut, end, first):
    point = cut['points'][0 if first else -1]
    delta = geometry._sub(end['xy'], geometry._xy(point))
    point['x'], point['y'] = end['xy']
    edge = cut['edges'][0 if first else -1]
    if edge['kind'] == 'CUBIC':
        key = 'c1' if first else 'c2'
        edge[key] = list(geometry._add(edge[key], delta))
    elif edge['kind'] == 'ARC' and delta != (0.,0.):
        start, stop = (0, 1) if first else (-2, -1)
        edge.update(geometry.arc_from_endpoints(geometry._xy(cut['points'][start]),
                                              geometry._xy(cut['points'][stop]), edge['sweep']))


def _validate_cut(piece, cut, ends):
    curves = [geometry._curve(cut, i) for i in range(len(cut['edges']))]
    boundary = [geometry._curve(piece, i) for i in range(len(piece['edges']))]
    last = len(curves)-1
    for i, curve in enumerate(curves):
        if math.dist(curve.a, curve.b) <= _HIT:
            return issue('cut:zero', 'geometry', '切线有重合相邻点，请修线。', curve.a)
        if (self_contact := _cubic_self_contact(curve)) is not None:
            return issue('cut:self', 'geometry', '切线的一段曲线自交，请修线。', self_contact)
        bounds = geometry._bounds(curve.point(t) for t in (0., *curve.extrema(), 1.))
        for j, other in enumerate(boundary):
            if not geometry._boxes_meet(bounds, geometry._bounds(other.point(t) for t in (0., *other.extrema(), 1.)), _HIT):
                continue
            hits, overlap = contacts(curve, other)
            if overlap:
                lo, hi, _, _ = overlap[0]
                return issue('cut:overlap', 'geometry', '切线与净边有一段重合，请修线。', curve.point((lo+hi)*.5))
            for t, _ in hits:
                xy = curve.point(t)
                if (i == 0 and math.dist(xy, ends[0]['xy']) <= _HIT * 5
                        or i == last and math.dist(xy, ends[1]['xy']) <= _HIT * 5):
                    continue
                return issue('cut:touch', 'geometry', '切线中途碰到净边，请修线。', xy)
        for j in range(i):
            previous = curves[j]
            hits, overlap = contacts(previous, curve)
            if overlap:
                lo, hi, _, _ = overlap[0]
                return issue('cut:self', 'geometry', '切线有重合段或自交，请修线。', previous.point((lo+hi)*.5))
            for t, u in hits:
                xy = previous.point(t)
                if j == i-1 and math.dist(xy, curve.a) <= _HIT * 5 and math.dist(curve.point(u), curve.a) <= _HIT * 5:
                    continue
                return issue('cut:self', 'geometry', '切线有自交，请修线。', xy)
        if not pins._contains(piece, curve.point(.5)):
            return issue('cut:outside', 'geometry', '切线经过净样外，请修线。', curve.point(.5))
    return None


@dataclass(frozen=True)
class _Section:
    point: dict
    edge: dict
    source: tuple | None = None


def _point(identity, at):
    return dict(id=identity, x=at[0], y=at[1])


def _outline_parts(piece, ends, prefix):
    sections, markers = [], []
    for i, original in enumerate(piece['edges']):
        curve = geometry._curve(piece, i)
        breaks = {0.: None, 1.: None}
        for k, end in enumerate(ends):
            if end['edge_index'] == i:
                breaks[end['t']] = k
        cuts = sorted(breaks)
        for a, b in zip(cuts,cuts[1:]):
            end_index = breaks[a]
            if end_index is not None:
                markers.append((end_index,len(sections)))
            if a == 0.:
                point = deepcopy(piece['points'][i])
            else:
                point = _point(f'{prefix}-end-{end_index+1}', curve.point(a))
            edge = curve.trim(original, a, b)
            if a:
                edge['id'] = f'{prefix}-outer-{i+1}-{end_index+1}'
            sections.append(_Section(point, edge, (original['id'],a,b,curve.length(end=a),curve.length(end=b))))
    return sections, tuple(index for _, index in sorted(markers))


def _walk(sections, start, end):
    return sections[start:end] if start < end else sections[start:] + sections[:end]


def _cut_parts(cut, points, prefix, split_one):
    path = []
    for i, edge in enumerate(cut['edges']):
        curve = geometry._curve(cut,i)
        source = points[i]
        parameters = (0., .5, 1.) if split_one else (0.,1.)
        for fragment, (a,b) in enumerate(zip(parameters, parameters[1:])):
            point = source if not a else _point(f'{prefix}-mid',curve.point(a))
            trimmed = curve.trim(edge,a,b)
            trimmed['id'] = f'{prefix}-cut-{i+1}-{fragment+1}'
            path.append(_Section(deepcopy(point),trimmed))
    forward = path
    reverse = []
    for section, point in reversed(list(zip(path, [p.point for p in path[1:]] + [points[-1]]))):
        edge = dict(section.edge)
        if edge['kind'] == 'CUBIC':
            edge['c1'], edge['c2'] = edge['c2'], edge['c1']
        elif edge['kind'] == 'ARC':
            edge['sweep'] = -edge['sweep']
        reverse.append(_Section(deepcopy(point),edge))
    return forward, reverse


def _construct(original, ends, cut, prefix):
    outer, (start, stop) = _outline_parts(original, ends, prefix)
    early, late = _walk(outer, start, stop), _walk(outer, stop, start)
    points = [outer[start].point, *[_point(f'{prefix}-knot-{i}', geometry._xy(pt))
                                    for i, pt in enumerate(cut['points'][1:-1],1)], outer[stop].point]
    forwards, backwards = _cut_parts(cut, points, prefix, len(cut['edges']) == 1 and min(len(early),len(late)) == 1)
    forward, backward = (late+forwards, forwards, False), (early+backwards, backwards, True)
    return {'A':forward,'B':backward} if internal_lines._winding(original) > 0. else {'A':backward,'B':forward}


def _evaluated_children(rings, original, child_ids, names):
    new, edge_map, chains = {}, {}, {}
    for side, (ring, cut_parts, reverse) in rings.items():
        child_id = child_ids[side]
        child = new[side] = dict(id=child_id, name=names[side], layout=list(original['layout']), anchors=[], operations=[],
                                 points=[deepcopy(section.point) for section in ring], edges=[deepcopy(section.edge) for section in ring])
        cut_ids = [section.edge['id'] for section in cut_parts]
        chains[side] = dict(piece=child_id, edge=cut_ids[0], chain=cut_ids, reverse=reverse)
        for section in ring:
            if section.source is None:
                continue
            identity, a, b, start, end = section.source
            edge_id = section.edge['id']
            edge_map.setdefault(identity, []).append(dict(piece=child_id, side=side, edge=edge_id, t0=a,t1=b,
                source_start_mm=start, source_end_mm=end, destination_start_mm=0., destination_end_mm=end-start, reverse=False))
            for anchor in original.get('anchors', ()):
                if anchor['edge'] == identity and start-_HIT <= anchor['distance'] <= end+_HIT:
                    child['anchors'].append(dict(anchor, edge=edge_id, distance=min(end-start,max(0.,anchor['distance']-start))))
        by_anchor = {anchor['id']:anchor for anchor in child['anchors']}
        child['anchors'] = list(by_anchor.values())
        for i, point in enumerate(child['points']):
            # Attachment to the newly cut edges must not replay the former corner's tangent rule.
            if ring[i].source is None or ring[i-1].source is None:
                point.pop('mode',None)
    return new, edge_map, chains


def locate(plan, xy):
    shapes = plan.get('evaluated_pieces') or plan.get('pieces', {})
    sides = [side for side, piece in shapes.items() if pins._contains(piece, xy)]
    return 'CUT' if len(sides) == 2 else sides[0] if sides else None


def plan(document, line_id, *, operation_id, raw_piece=None, keep=None, new_id=None, names=None,
         endpoints=None, formulas=None):
    """Derive child contours, directed cut shores and editable source records without committing."""
    names, endpoints, formulas = names or {}, endpoints or {}, formulas or {}
    line = document['internal_lines'].get(line_id)
    result = dict(valid=False, line=line_id, piece=line['piece'] if line else None, keep=keep, pieces={},
                  evaluated_pieces={}, edge_map={}, cut_chains={}, ends=[], end_candidates=[], issues=[], cut=None)
    issues = result['issues']
    if line is None or line['closed'] or not line['edges']:
        issues.append(issue('cut:open', 'geometry', '请选择一条连续开放的片内线。'))
        return result
    piece = document['pieces'].get(line['piece'])
    if piece is None:
        issues.append(issue('cut:piece', 'geometry', '切线来源裁片已失效。'))
        return result
    prefix = 'cut-' + sha256((str(operation_id)+'\0'+line_id).encode('utf8')).hexdigest()[:12]
    result['prefix'] = prefix
    ends = []
    for which in ('start','end'):
        selected, candidates = _end(piece,line,which,endpoints,issues)
        ends.append(selected)
        result['end_candidates'].append(candidates)
    result['ends'] = ends
    cut = result['cut'] = dict(points=deepcopy(line['points']), edges=deepcopy(line['edges']))
    try:
        for i,end in enumerate(ends):
            if end is not None:
                _set_end(cut,end,i==0)
        if any(end is None for end in ends):
            return result
        if math.dist(ends[0]['xy'], ends[1]['xy']) <= _HIT * 5:
            issues.append(issue('cut:ends', 'geometry', '切线起点与终点须在两个不同的净边位置。', ends[0]['xy']))
            return result
        problem = _validate_cut(piece,cut,ends)
        if problem:
            issues.append(problem)
            return result
        rings = _construct(piece, ends, cut, prefix)
        provisional_ids = {side: f'{prefix}-{side.lower()}' for side in ('A','B')}
        provisional_names = {side: piece['name']+' · '+side for side in ('A','B')}
        trial, _, _ = _evaluated_children(rings,piece,provisional_ids,provisional_names)
        if keep not in (None,'A','B'):
            raise ValueError('保留原裁片的一侧须为 A 或 B。')
        if keep is None:
            anchor = document.get('placements',{}).get(piece['id'],{}).get('anchor_xy')
            contains = locate({'pieces':trial},anchor) if anchor is not None else None
            keep = contains if contains in ('A','B') else 'A'
        new_id = new_id or prefix
        if new_id in document['pieces']:
            raise ValueError('新裁片 ID 已存在，请选其他编号。')
        child_ids = {side: piece['id'] if side==keep else new_id for side in ('A','B')}
        child_names = {side: (names.get(side) or (piece['name'] if side==keep else provisional_names[side])).strip()
                       for side in ('A','B')}
        if not all(child_names.values()):
            raise ValueError('裁片名称不能为空。')
        children, edge_map, chains = _evaluated_children(rings,piece,child_ids,child_names)
        for child in children.values():
            geometry.validate(child)
            internal_lines._winding(child)
        sources = _authoring(children, piece, raw_piece or piece, document.get('params',{}), edge_map, formulas, issues)
    except ValueError as error:
        issues.append(issue('cut:geometry', 'geometry', str(error), geometry._xy(cut['points'][0])))
        return result
    for fragments in edge_map.values():
        fragments.sort(key=lambda fragment:fragment['source_start_mm'])
    result.update(valid=not issues, keep=keep, pieces=sources, evaluated_pieces=children, edge_map=edge_map, cut_chains=chains)
    return result


def _authoring(children, original, raw, params, edge_map, choices, issues):
    sources = deepcopy(children)
    evaluated_points = {point['id']:point for point in original['points']}
    source_edges = {edge['id']:deepcopy(edge) for edge in raw['edges']}
    for act in raw.get('operations', ()):
        if act['op'] == 'set_edge' and act.get('edge') in source_edges:
            source_edges[act['edge']].update(act.get('values',{}))
    for side, child in sources.items():
        expected = children[side]
        for point in child['points']:
            point.pop('formula',None)
            offset = point.get('offset',(0.,0.))
            point['x'],point['y'] = geometry._sub(geometry._xy(point),offset)
        for i, edge in enumerate(child['edges']):
            for field, j in (('c1',i),('c2',(i+1)%len(child['points']))):
                if field in edge:
                    edge[field] = list(geometry._sub(edge[field],child['points'][j].get('offset',(0.,0.))))
        resolved = model.resolve_piece(child,params)
        if not _equivalent(resolved,expected):
            raise ValueError(f'{child["name"]} 的手修偏移不能等价迁移。')
        fragments = {part['edge']:(old,part['t0']==0. and part['t1']==1.)
                     for old,parts in edge_map.items() for part in parts if part['side']==side}
        intact = {old for old,whole in fragments.values() if whole}
        point_ids = {point['id'] for point in child['points']}
        for i, point in enumerate(child['points']):
            prior = evaluated_points.get(point['id'],{})
            for axis, formula in prior.get('formula',{}).items():
                _formula(child,expected,side,('point',i,axis),formula,True,point_ids,intact,params,choices,issues)
        for i, edge in enumerate(child['edges']):
            if edge['id'] not in fragments:
                continue
            old_id, whole = fragments[edge['id']]
            prior = source_edges.get(old_id,{})
            for field in ('sweep','center','c1','c2'):
                if field not in edge or field not in prior:
                    continue
                values = (prior[field],) if field=='sweep' else prior[field]
                for j, value in enumerate(values):
                    if isinstance(value,str):
                        slot = field if field=='sweep' else (field,j)
                        _formula(child,expected,side,('edge',i,slot),value,whole,point_ids,intact,params,choices,issues)
        _construction_issues(raw,expected,side,fragments,params,choices,issues)
    return sources


def _equivalent(candidate, expected):
    for i in range(len(expected['edges'])):
        a,b = geometry._curve(candidate,i),geometry._curve(expected,i)
        if a.kind != b.kind or any(math.dist(a.point(t),b.point(t)) > 1e-5 for t in (0.,.25,.5,.75,1.)):
            return False
    return True


def _local_references(formula, points, edges):
    for node in ast.walk(expressions._tree(formula.strip())):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
            name = node.func.id
            keys = points if name in {'px','py'} else edges if name in {'edge_length','along_x','along_y'} else None
            if keys is not None and (not node.args or not isinstance(node.args[0],ast.Constant)
                                     or node.args[0].value not in keys):
                return False
    return True


def _formula(child, expected, side, slot, formula, whole, points, edges, params, choices, issues):
    category,i,field = slot
    fields = child['points'] if category=='point' else child['edges']
    row = fields[i]
    field_name = field if isinstance(field,str) else f'{field[0]}.{field[1]+1}'
    key = f"formula:{side}:{category}:{row['id']}:{field_name}"
    if isinstance(field,tuple):
        target, index = row[field[0]], field[1]
    elif category=='point':
        target,index = row.setdefault('formula',{}),field
    else:
        target,index = row,field
    baseline = target[index] if category=='edge' else row[field]

    def apply(expression):
        target[index] = expression
        try:
            fits = _equivalent(model.resolve_piece(child,params),expected)
        except ValueError:
            fits = False
        if not fits:
            if category=='point':
                target.pop(index,None)
            else:
                target[index] = baseline
        return fits

    selected = choices.get(key)
    if selected == 'freeze':
        return
    if isinstance(selected,dict):
        selected = selected.get('parameter') or selected.get('param')
    if isinstance(selected,str) and selected in params:
        delta = baseline - params[selected]
        if apply(selected if abs(delta)<=1e-9 else f'{selected} + ({delta!r})'):
            return
    if selected is None and whole and _local_references(formula,points,edges) and apply(formula):
        return
    option = [dict(value='freeze',label=f'固定为切前数值 {baseline:.6g}')]
    option.extend(dict(value=name,label=f'接共用尺寸 {name}') for name in sorted(params))
    xy = geometry._xy(expected['points'][i])
    issues.append(issue(key,'formula',f'{side} 片 {row["id"]} 的 {field_name} 公式「{formula}」须明确重接或固定。',
                        xy,option,formula=formula,side=side,field=field_name,value_before=baseline))


def _construction_issues(raw, child, side, fragments, params, choices, issues):
    points = {point['id']:point for point in child['points']}
    edge_points = {old:geometry._xy(child['points'][i]) for i,edge in enumerate(child['edges'])
                   if (old := fragments.get(edge['id'],(None,False))[0]) is not None}
    fields = {'move_point':('dx','dy'),'move_edge':('dx','dy'),'translate_layout':('dx','dy'),
              'split_edge':('distance',),'fillet':('radius',)}
    for i, act in enumerate(raw.get('operations',())):
        values = [(k,act[k]) for k in fields.get(act['op'],()) if isinstance(act.get(k),str)]
        if not values:
            continue
        point = act.get('point') or act.get('vertex')
        edge = act.get('edge')
        if point and point not in points or edge and edge not in edge_points:
            continue
        xy = geometry._xy(points[point]) if point in points else edge_points.get(edge,geometry._xy(child['points'][0]))
        for key, value in values:
            identity = f'formula:{side}:construction:{act.get("id",i+1)}:{key}'
            if choices.get(identity) != 'freeze':
                issues.append(issue(identity,'formula',f'{side} 片构造 {act["op"]} 的公式「{value}」需要确认固定为切前形状。',xy,
                                    [dict(value='freeze',label='固定为切前形状')],formula=value,side=side,field=key))
