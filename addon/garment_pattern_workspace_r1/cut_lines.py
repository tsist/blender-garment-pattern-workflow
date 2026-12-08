"""Transfer existing internal lines to exact child charts after a style cut."""

from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
import math

from . import cut_geometry, geometry, internal_lines, seams


@dataclass(frozen=True)
class _Part:
    first: dict
    last: dict
    edge: dict
    sides: tuple
    overlap: tuple | None = None


def _unique_parameters(curve, candidates):
    parameters = [0.]
    for value in sorted(t for t in candidates if 0. < t < 1.):
        if (math.dist(curve.point(value),curve.point(parameters[-1])) > cut_geometry._HIT
                and math.dist(curve.point(value),curve.b) > cut_geometry._HIT):
            parameters.append(value)
    return [*parameters,1.]


def _overlap_options():
    return [dict(value='A',label='仅保留在 A 片'),dict(value='B',label='仅保留在 B 片'),
            dict(value='BOTH',label='两侧都保留')]


def _parts(line, plan, cuts, choices, issues):
    parts = []
    identity = line['id']
    for i, edge in enumerate(line['edges']):
        curve = geometry._curve(line,i)
        points, ranges = [], []
        bounds = geometry._bounds(curve.point(t) for t in (0.,*curve.extrema(),1.))
        for cut, box in cuts:
            if not geometry._boxes_meet(bounds,box,cut_geometry._HIT):
                continue
            hits, shared = cut_geometry.contacts(curve,cut)
            points.extend(t for t,_ in hits)
            for a,b,_,_ in shared:
                points.extend((a,b))
                ranges.append(tuple(sorted((a,b))))
        limits = _unique_parameters(curve,points)
        regions = []
        for lo, hi in zip(limits, limits[1:]):
            probe = (lo+hi)*.5
            side = 'CUT' if any(a < probe < b for a,b in ranges) else cut_geometry.locate(plan,curve.point(probe))
            if regions and regions[-1][2] == side:
                regions[-1] = (regions[-1][0],hi,side)
            else:
                regions.append((lo,hi,side))
        marks = [deepcopy(line['points'][i]),
                 *(dict(id=f"{plan['prefix']}-line-p{i+1}-{j}",x=xy[0],y=xy[1])
                   for j,(t,_,_) in enumerate(regions[1:],1) for xy in (curve.point(t),)),
                 deepcopy(line['points'][(i+1)%len(line['points'])])]
        for j,(lo,hi,side) in enumerate(regions):
            xy = curve.point((lo+hi)*.5)
            overlap = None
            if side == 'CUT':
                overlap = (f'line:{identity}:overlap:{edge["id"]}:{j+1}',xy,edge['id'])
                sides = ()
            elif side not in ('A','B'):
                issues.append(cut_geometry.issue(f'line:{identity}:outside:{edge["id"]}:{j+1}', 'line_geometry',
                                                 f'「{line["name"]}」有区段无法定位到子片，请先修线。',xy,line=identity))
                sides = ()
            else:
                sides = (side,)
            trimmed = curve.trim(edge,lo,hi)
            if j:
                trimmed['id'] = f"{plan['prefix']}-line-e{i+1}-{j}"
            parts.append(_Part(marks[j],marks[j+1],trimmed,sides,overlap))
    return _assign_overlaps(line,parts,choices,issues)


def _assign_overlaps(line, parts, choices, issues):
    regions = []
    for i,part in enumerate(parts):
        if part.overlap is not None:
            if regions and regions[-1][-1] == i-1:
                regions[-1].append(i)
            else:
                regions.append([i])
    if line['closed'] and len(regions)>1 and regions[0][0]==0 and regions[-1][-1]==len(parts)-1:
        regions[0].extend(regions.pop())
    for indices in regions:
        key,xy,edge = parts[indices[0]].overlap
        side = choices.get(key)
        side = side.upper() if isinstance(side,str) else None
        if side not in ('A','B','BOTH'):
            issues.append(cut_geometry.issue(key,'line_overlap',f'「{line["name"]}」有一段和切线重合，请指定归片。',
                                             xy,_overlap_options(),line=line['id'],edge=edge))
            side = 'A'
        sides = ('A','B') if side=='BOTH' else (side,)
        for index in indices:
            parts[index] = replace(parts[index],sides=sides)
    return parts


def _runs(parts, side, closed):
    runs, current = [], []
    for part in parts:
        if side in part.sides:
            current.append(part)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    if closed and len(runs)>1 and side in parts[0].sides and side in parts[-1].sides:
        runs = [runs[-1]+runs[0],*runs[1:-1]]
    return runs


def _source_station(document, bind):
    spans,_ = seams._resolve(document,bind['side'])
    remaining = bind['distance_mm']
    for i,(identity,_curve,start,end) in enumerate(spans):
        span = abs(end-start)
        if remaining <= span or i+1==len(spans):
            return identity,start+math.copysign(min(remaining,span),end-start)
        remaining -= span
    return None


def _retained_binding(document, next_document, bind, child, plan):
    spans,_ = seams._resolve(document,bind['side'])
    reverse = bind['side']['reverse']
    native = reversed(spans) if reverse else spans
    mapped = []
    for edge,_,start,end in native:
        lo,hi = min(start,end), max(start,end)
        fragment = next((part for part in plan['edge_map'].get(edge,()) if part['piece']==child['id']
                         and part['source_start_mm']-cut_geometry._HIT <= lo
                         and hi <= part['source_end_mm']+cut_geometry._HIT), None)
        if fragment is None:
            return None
        offset = fragment['source_start_mm']
        length = fragment['source_end_mm']-offset
        mapped.append((fragment['edge'],max(0.,lo-offset),min(length,hi-offset),length))
    path = [item[0] for item in mapped]
    start = mapped[0][1]
    end = math.fsum(item[3] for item in mapped[:-1])+mapped[-1][2]
    old = bind['side']
    side = dict(piece=child['id'],edge=path[0],reverse=reverse,
                start_mm=start if start>cut_geometry._HIT or old.get('start_mm') is not None else None,
                end_mm=end if mapped[-1][3]-mapped[-1][2]>cut_geometry._HIT or old.get('end_mm') is not None else None)
    if len(path)>1 or 'chain' in old:
        side['chain'] = path
    side = seams._bind(next_document,side)
    return dict(bind,side=side)


def _bind_to_fragment(document, next_document, point, child, plan):
    bind = point['bind']
    try:
        preserved = _retained_binding(document,next_document,bind,child,plan)
        if preserved is not None and math.dist(internal_lines.bound_point(next_document,preserved),geometry._xy(point)) <= 1e-5:
            return preserved
    except ValueError:
        # Retaining the whole interval may fail across a cut. Recover the individual station below.
        pass
    edge, station = _source_station(document,bind)
    for fragment in plan['edge_map'].get(edge,()):
        start,end = fragment['source_start_mm'],fragment['source_end_mm']
        if fragment['piece']!=child['id'] or not start-cut_geometry._HIT <= station <= end+cut_geometry._HIT:
            continue
        portion = min(end-start,max(0.,station-start))
        reverse = bind['side']['reverse']
        side = seams._bind(next_document,dict(piece=child['id'],edge=fragment['edge'],reverse=reverse))
        target = dict(side=side,distance_mm=end-start-portion if reverse else portion,inset_mm=bind['inset_mm'])
        if math.dist(internal_lines.bound_point(next_document,target),geometry._xy(point)) <= 1e-5:
            return target
    return None


def _record(line, run, closed, side, number, identity, split, document, next_document, plan, choices, issues):
    child = plan['evaluated_pieces'][side]
    points = [deepcopy(part.first) for part in run]
    if not closed:
        points.append(deepcopy(run[-1].last))
    edges = [deepcopy(part.edge) for part in run]
    for point in points:
        if 'bind' not in point:
            continue
        try:
            binding = _bind_to_fragment(document,next_document,point,child,plan)
        except ValueError:
            binding = None
        if binding is not None:
            point['bind'] = binding
            continue
        del point['bind']
        key = f'line:{line["id"]}:bind:{point["id"]}:{side}'
        if choices.get(key) != 'freeze' and all(problem['key'] != key for problem in issues):
            issues.append(cut_geometry.issue(key,'line_bind',f'「{line["name"]}」的净边锚不能等价迁入 {side} 片，请确认固定该点。',
                geometry._xy(point),[dict(value='freeze',label='固定在切前材料坐标')],line=line['id'],side=side))
    name = f'{line["name"]} · {side}{number}' if split else line['name']
    raw = dict(id=identity,name=name,piece=child['id'],closed=closed,points=points,edges=edges)
    return internal_lines._record(next_document,raw,{})


def migrate(document, source_lines, plan, choices=None):
    """Return detached line records, a source-to-child index and unresolved choices."""
    choices = choices or {}
    records = deepcopy(source_lines)
    issues, mapping = [], {}
    if not plan.get('evaluated_pieces'):
        return dict(records=records,issues=issues,map=mapping)
    records.pop(plan['line'],None)
    next_document = dict(document,pieces=dict(document['pieces']))
    next_document['pieces'].pop(plan['piece'],None)
    next_document['pieces'].update({piece['id']:piece for piece in plan['evaluated_pieces'].values()})
    cut = plan['cut']
    curves = [geometry._curve(cut,i) for i in range(len(cut['edges']))]
    cuts = [(curve,geometry._bounds(curve.point(t) for t in (0.,*curve.extrema(),1.))) for curve in curves]
    for identity, line in document['internal_lines'].items():
        if identity == plan['line'] or line['piece'] != plan['piece']:
            continue
        if not line['valid']:
            issues.append(cut_geometry.issue(f'line:{identity}:invalid','line_geometry',
                f'「{line["name"]}」当前无效，先修复后再切片。',line.get('issue_xy'),line=identity))
            continue
        try:
            parts = _parts(line,plan,cuts,choices,issues)
            per_side = {side:_runs(parts,side,line['closed']) for side in ('A','B')}
            keep = plan['keep'] if per_side[plan['keep']] else 'B' if plan['keep']=='A' else 'A'
            split = sum(map(len,per_side.values()))>1
            new = {}
            for side,runs in per_side.items():
                for i,run in enumerate(runs,1):
                    name_hash = sha256(identity.encode('utf8')).hexdigest()[:8]
                    new_id = identity if side==keep and i==1 else f"{plan['prefix']}-line-{name_hash}-{side.lower()}{i}"
                    if new_id != identity and new_id in records:
                        raise ValueError('片内线派生 ID 已存在。')
                    closed = bool(line['closed'] and len(parts)==len(run))
                    new[new_id] = _record(line,run,closed,side,i,new_id,split,document,next_document,plan,choices,issues)
            for new_id, evaluated in internal_lines.evaluate(next_document,new).items():
                if not evaluated['valid']:
                    issues.append(cut_geometry.issue(f'line:{identity}:{new_id}:invalid','line_geometry',
                        f'「{new[new_id]["name"]}」迁移后无效：{evaluated["message"]}',evaluated.get('issue_xy'),line=identity))
            if not new:
                raise ValueError('没有可迁移的区段。')
        except ValueError as error:
            issues.append(cut_geometry.issue(f'line:{identity}:geometry','line_geometry',f'「{line["name"]}」不能迁移：{error}',
                                             line.get('issue_xy'),line=identity))
            continue
        records.pop(identity,None)
        records.update(new)
        mapping[identity] = [dict(id=record['id'],piece=record['piece'],name=record['name']) for record in new.values()]
    return dict(records=records,issues=issues,map=mapping)
