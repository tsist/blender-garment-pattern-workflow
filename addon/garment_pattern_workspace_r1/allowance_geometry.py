"""Millimetre cutting contours derived from directed, stable net-pattern edges."""
from bisect import bisect_left
import math

from . import geometry as g
from .geometry import _add, _cross, _dot, _left, _mix, _scale, _sub


EPS = 1e-7
FLATNESS_MM = .004
MITER_LIMIT = 8.


class AllowanceError(ValueError):
    def __init__(self, message, *, edges=(), points=(), xy=None, mark_id=None, gap_mm=None):
        super().__init__(message)
        self.edge_ids, self.point_ids = tuple(edges), tuple(points)
        self.xy = list(xy) if xy is not None else None
        self.mark_id, self.gap_mm = mark_id, gap_mm


def _unit(v):
    return _scale(v, 1. / math.hypot(*v))


def _width_number(value, label, eid):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise AllowanceError(f'净边 {eid} 的{label}须为有限非负毫米数。', edges=(eid,))
    return float(value)


def _orientation(curves):
    origin = curves[0].a
    area2 = sum(g._integrate(lambda t: _cross(_sub(c.point(t), origin), c.velocity(t)), 0., 1.)
                for c in curves)
    if abs(area2) < EPS:
        raise AllowanceError('净样有向面积为零，无法确定缝份外侧。')
    return 1 if area2 > 0 else -1


class _Edge:
    def __init__(self, eid, curve, widths, winding, sources):
        self.id, self.curve, self.winding = eid, curve, winding
        self.sources = {tuple(s) for s in sources}
        self.length = curve.length()
        if self.length <= EPS:
            raise AllowanceError(f'净边 {eid} 长度为零。', edges=(eid,))
        self.w0 = _width_number(widths.get('start_mm', 0.), '起宽', eid)
        self.w1 = _width_number(widths.get('end_mm', self.w0), '终宽', eid)
        if not widths.get('enabled', True):
            self.w0 = self.w1 = 0.
        self.station_params = [0.,1.]
        self.stations = [0.,self.length]
        self.cache = {}
        self.samples = self.flatten()
        self.begin, self.end = self.samples[0], self.samples[-1]

    def width(self, station):
        return self.w0 + (self.w1 - self.w0) * station / self.length

    def station(self, t):
        if self.curve.kind != 'CUBIC':
            return t*self.length
        i = bisect_left(self.station_params,t)
        if self.station_params[i] == t:
            return self.stations[i]
        # Flattening asks for neighboring stations repeatedly. Integrate only
        # the small remaining interval, keeping true cubic arc-length widths.
        if t-self.station_params[i-1] < self.station_params[i]-t:
            s = self.stations[i-1] + self.curve.length(self.station_params[i-1],t)
        else:
            s = self.stations[i] - self.curve.length(t,self.station_params[i])
        self.station_params.insert(i,t)
        self.stations.insert(i,s)
        return s

    def at(self, t):
        if t in self.cache:
            return self.cache[t]
        c = self.curve
        velocity = c.velocity(t)
        speed = math.hypot(*velocity)
        if speed < EPS:
            if self.w0 or self.w1:
                raise AllowanceError(f'净边 {self.id} 在参数 {t:.6g} 处切线为零，不能定外法向。',
                                     edges=(self.id,), xy=c.point(t))
            velocity = _sub(c.point(min(1., t + 1e-4)), c.point(max(0., t - 1e-4)))
            if math.hypot(*velocity) < EPS * 1e-4:
                raise AllowanceError(f'净边 {self.id} 无法定位方向。', edges=(self.id,), xy=c.point(t))
        tangent = _unit(velocity)
        normal = _scale(_left(tangent), -self.winding)
        w = self.w0 if self.w0 == self.w1 else self.width(self.station(t))
        curvature = _cross(velocity, c.acceleration(t)) / speed ** 3 if speed > EPS else 0.
        factor = 1. + self.winding * curvature * w
        if factor <= EPS:
            raise AllowanceError(f'净边 {self.id} 在参数 {t:.6g} 处缝份耗尽内弯半径，请减小边宽。',
                                 edges=(self.id,), xy=c.point(t))
        cut_tangent = _add(_scale(tangent, factor), _scale(normal, (self.w1 - self.w0) / self.length))
        result = _add(c.point(t), _scale(normal, w)), _unit(cut_tangent), normal
        self.cache[t] = result
        return result

    def flatten(self):
        start, finish = self.at(0.)[0], self.at(1.)[0]
        if self.curve.kind == 'LINE':
            return [(0., start), (1., finish)]
        samples = [(0., start)]

        def split(lo, hi, a, b, depth):
            params = [lo + f*(hi-lo) for f in (.25, .5, .75)]
            points = [self.at(t)[0] for t in params]
            if max(g._distance_to_segment(p, a, b) for p in points) <= FLATNESS_MM:
                samples.append((hi, b))
                return
            if depth >= 14:
                raise AllowanceError(f'净边 {self.id} 裁线无法在误差内采样。', edges=(self.id,), xy=points[1])
            split(lo, params[1], a, points[1], depth+1)
            split(params[1], hi, points[1], b, depth+1)

        # Bracket cubic stationary points as well as the middle of an S-curve.
        knots = sorted({0., .5, 1., *self.curve.extrema()})
        for lo, hi in zip(knots, knots[1:]):
            if hi - lo > 1e-13:
                split(lo, hi, self.at(lo)[0], self.at(hi)[0], 0)
        return samples

    def support(self, previous, reach):
        t = float(previous)
        q, tangent, _ = self.at(t)
        signed = reach if previous else -reach
        extra = t + signed/self.length, _add(q, _scale(tangent, signed))
        return [*self.samples, extra] if previous else [extra, *self.samples]

    def path(self):
        a, b = self.begin, self.end
        if min(1.,b[0]) - max(0.,a[0]) <= EPS / max(1., self.length):
            raise AllowanceError(f'净边 {self.id} 的裁线被相邻两角完全截去。', edges=(self.id,), xy=a[1])
        if self.curve.kind == 'LINE':
            return [a[1], b[1]]
        return [a[1], *(p for t,p in self.samples if a[0]+1e-12 < t < b[0]-1e-12), b[1]]


def _line_cross(a, v, b, w):
    divisor = _cross(v, w)
    if abs(divisor) <= 1e-12 * math.hypot(*v) * math.hypot(*w):
        return None
    return _cross(_sub(b,a), w)/divisor, _cross(_sub(b,a), v)/divisor


def _poly_hits(path, other):
    hits = []
    segments = [(u, r, v, s, g._bounds((r,s))) for (u,r),(v,s) in zip(other,other[1:])]
    for (a,p),(b,q) in zip(path,path[1:]):
        box = g._bounds((p,q))
        for u,r,v,s,bounds in segments:
            if not g._boxes_meet(box, bounds, EPS):
                continue
            uv = _line_cross(p, _sub(q,p), r, _sub(s,r))
            if uv and all(-1e-9 <= f <= 1.+1e-9 for f in uv):
                f, h = (min(1., max(0., x)) for x in uv)
                hits.append((a+(b-a)*f, u+(v-u)*h, _mix(p,q,f)))
    return hits


def _line_hits(path, origin, direction):
    hits = []
    for (a,p),(b,q) in zip(path,path[1:]):
        uv = _line_cross(p, _sub(q,p), origin, direction)
        if uv and -1e-9 <= uv[0] <= 1.+1e-9:
            f = min(1.,max(0.,uv[0]))
            hits.append((a+(b-a)*f,_mix(p,q,f)))
    return hits


def _mirror(p, origin, axis):
    v = _sub(p,origin)
    return _add(origin,_sub(_scale(axis, 2.*_dot(v,axis)),v))


def _distinct(points):
    out = []
    for p in points:
        if not out or math.dist(p, out[-1]) > EPS:
            out.append(p)
    return out


def _corner(prev, nxt, pid, mode, reach):
    origin = nxt.curve.a
    a, v, na = prev.at(1.)
    b, w, nb = nxt.at(0.)
    detail = {'mode': mode}

    def fail(message):
        raise AllowanceError(f'共角 {pid}（净边 {prev.id}、{nxt.id}）：{message}',
                             edges=(prev.id,nxt.id), points=(pid,), xy=origin)

    if mode not in ('MITER','BEVEL','FOLD_PREV','FOLD_NEXT'):
        fail(f'未知角法 {mode}。')
    if mode.startswith('FOLD'):
        folding_previous = mode == 'FOLD_PREV'
        hem, side = (prev,nxt) if folding_previous else (nxt,prev)
        if hem.curve.kind != 'LINE':
            fail('回折需要一条直净边作折轴。')
        hem_width = hem.w1 if folding_previous else hem.w0
        if hem_width <= EPS:
            fail('作折轴的净边在此端须有正缝份。')
        axis = _unit(_sub(hem.curve.b, hem.curve.a))
        side_path = side.support(not folding_previous, reach)
        pivots = _line_hits(side_path, origin, axis)
        if not pivots:
            fail('侧边裁线未能与折轴相交。')
        side_end = 0. if folding_previous else 1.
        pivot_t, pivot = min(pivots, key=lambda x:abs(x[0]-side_end))
        mirrored = [(t,_mirror(p, origin, axis)) for t,p in side_path]
        hits = _poly_hits(hem.support(folding_previous,reach), mirrored)
        # Folded fabric must align with the side *inside* the garment, after the pivot.
        hits = [x for x in hits if (x[1]-pivot_t)*(1 if folding_previous else -1) > 1e-10]
        if not hits:
            fail('翻回后的下摆与侧边有效区间没有交点。')
        hem_t, side_t, cut = min(hits,key=lambda x:abs(x[1]-pivot_t))
        lo, hi = sorted((pivot_t,side_t))
        middle = [p for t,p in mirrored if lo+1e-12<t<hi-1e-12]
        path = [cut,*reversed(middle),pivot] if folding_previous else [pivot,*reversed(middle),cut]
        if folding_previous:
            prev.end, nxt.begin = (hem_t,cut),(pivot_t,pivot)
        else:
            prev.end, nxt.begin = (pivot_t,pivot),(hem_t,cut)
        detail.update(fold_axis=[list(hem.curve.a),list(hem.curve.b)],
                      folded=[list(_mirror(p,origin,axis)) for p in path])
        return _distinct(path), detail

    if math.dist(a,b) <= EPS:
        return [a], detail
    if _dot(na,nb) > 1.-1e-12 and abs(_cross(na,nb)) < 1e-8:
        return [a,b], detail
    uv = _line_cross(a,v,b,w)
    theoretical = _add(a,_scale(v,uv[0])) if uv else None
    width = max(prev.w1,nxt.w0)
    if theoretical:
        detail['miter_mm'] = math.dist(origin,theoretical)
    p_path, n_path = prev.support(True,reach), nxt.support(False,reach)
    if mode == 'BEVEL':
        bisector = _add(na,nb)
        if math.hypot(*bisector) < EPS:
            fail('外角平分线无唯一方向。')
        outward = _unit(bisector)
        plane = _add(origin, _scale(outward,width))
        # A bevel removes material outside its plane. With one zero-width bank
        # the original intersection can already be entirely inside that plane.
        convex = prev.winding * _cross(na,nb) > 0.
        if convex and (theoretical is None or _dot(_sub(theoretical,plane),outward) > EPS):
            first = _line_hits(p_path,plane,_left(outward))
            second = _line_hits(n_path,plane,_left(outward))
            if not first or not second:
                fail('截角线没有同时落在两条裁边的有效支撑线上。')
            prev.end = min(first,key=lambda x:abs(x[0]-1.))
            nxt.begin = min(second,key=lambda x:abs(x[0]))
            return _distinct([prev.end[1],nxt.begin[1]]), detail
        if convex:
            detail['within_bevel_plane'] = True
        else:
            detail['concave_intersection'] = True
    if mode=='MITER' and theoretical and detail['miter_mm'] > MITER_LIMIT * width and uv[0] > 0 and uv[1] < 0:
        fail(f'尖角斜接伸出 {detail["miter_mm"]:.3f} mm，请选择截角。')
    hits = _poly_hits(p_path,n_path)
    if not hits:
        fail('两条裁线在有效区间内无法相交，请调整宽度或角法。')
    ta,tb,cut = min(hits,key=lambda x:abs(x[0]-1.)*prev.length+abs(x[1])*nxt.length)
    prev.end, nxt.begin = (ta,cut),(tb,cut)
    return [cut], detail


def _slit_openings(edges):
    """Compare opposing straight banks at a common *physical* axial station."""
    openings = []
    for i, first in enumerate(edges):
        if first.curve.kind != 'LINE':
            continue
        a = first.curve.a
        axis = _unit(_sub(first.curve.b,a))
        normal = first.at(0.)[2]
        for j in range(i+2, len(edges)):
            second = edges[j]
            if (i == 0 and j == len(edges)-1) or second.curve.kind != 'LINE':
                continue
            if _dot(normal,second.at(0.)[2]) > -1.+1e-12 or abs(_cross(normal,second.at(0.)[2])) > 1e-9:
                continue
            delta = _sub(second.curve.a, a)
            separation = _dot(delta,normal)
            if separation <= EPS:
                continue
            second_start = _dot(delta,axis)
            lo, hi = max(0.,second_start-second.length), min(first.length,second_start)
            if hi-lo <= EPS:
                continue
            def opening(s):
                return separation-first.width(s)-second.width(second_start-s)
            station = min((lo,hi),key=opening)
            gap = opening(station)
            ids = [first.id,second.id]
            if gap <= EPS:
                xy = _add(a,_add(_scale(axis,station),_scale(normal,first.width(station))))
                raise AllowanceError(f'袖衩或凹口的净边 {first.id} 与 {second.id} 裁后有向间距 '
                                     f'{gap:.4g} mm，须保留正开口。', edges=ids, xy=xy, gap_mm=gap)
            openings.append(dict(edge_ids=ids, gap_mm=gap))
    return openings


def _outline(paths):
    """Check adjacent overlaps and all nonadjacent contacts in the assembled loop."""
    spans = []
    for path, edge_ids, point_ids in paths:
        for a,b in zip(path,path[1:]):
            if math.dist(a,b) > EPS:
                spans.append((a,b,g._bounds((a,b)),edge_ids,point_ids))
    if len(spans) < 3:
        raise AllowanceError('裁剪轮廓不足三条非零线段。')
    active = []
    for i in sorted(range(len(spans)), key=lambda k:spans[k][2][0]):
        a,b,box,edges,points = spans[i]
        active = [j for j in active if spans[j][2][2]+g._CONTACT >= box[0]]
        for j in active:
            c,d,other,other_edges,other_points = spans[j]
            if not g._boxes_meet(box,other,g._CONTACT):
                continue
            hit = g._segments_contact(a,b,c,d)
            if hit is None:
                continue
            if (i-j)%len(spans) in (1,len(spans)-1) and not hit[1]:
                continue
            ids = tuple(dict.fromkeys((*edges,*other_edges)))
            pids = tuple(dict.fromkeys((*points,*other_points)))
            raise AllowanceError(f'净边 {"、".join(ids)} 对应的裁线相碰、反穿或重叠，请调小缝份。',
                                 edges=ids, points=pids, xy=hit[0])
        active.append(i)
    for i,span in enumerate(spans):
        if math.dist(span[1],spans[(i+1)%len(spans)][0]) > EPS:
            raise AllowanceError('裁剪轮廓没有首尾相接。',edges=span[3],points=span[4],xy=span[1])
    return [list(span[0]) for span in spans]


def _split_links(edges, points):
    """Only an exact shared parent with continuous net and cut is transparent."""
    links = {}
    for i,after in enumerate(edges):
        before = edges[i-1]
        parents = before.sources & after.sources
        if parents:
            a, va, na = before.at(1.)
            b, vb, nb = after.at(0.)
            if (before.end[0]<1.-1e-10 or after.begin[0]>1e-10 or math.dist(a,b)>EPS
                    or math.dist(va,vb)>1e-7 or math.dist(na,nb)>1e-7
                    or math.dist(a,before.end[1])>EPS or math.dist(b,after.begin[1])>EPS):
                parents.clear()
        links[before.id,1] = after, parents, points[i]['id']
        links[after.id,0] = before, parents, points[i]['id']
    return links


def _notch(mark, edges, links):
    mid, eid = mark['id'], mark.get('edge')
    edge = edges.get(eid)
    def fail(message, *, edge_ids=None, point_ids=(), xy=None):
        raise AllowanceError(f'刀口 {mid}（净边 {eid}）：{message}', edges=edge_ids or ((eid,) if eid else ()),
                             points=point_ids, mark_id=mid, xy=mark.get('xy') if xy is None else xy)
    if not edge or mark.get('valid',True) is False:
        fail('原净边站无效，请重新定位。')
    row = dict(id=mid,edge=eid,strokes=[],stations_mm=[],stroke_edges=[],stroke_edge_mm=[])
    if max(edge.w0,edge.w1) == 0:
        row['net_only'] = True
        return row
    station = mark.get('edge_mm')
    depth, spacing = mark.get('depth_mm',3.), mark.get('double_spacing_mm',0.)
    if not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
               for v in (station,depth,spacing)) or depth<=0 or spacing<0:
        fail('弧长站、刀深或双刀间距无效。')
    if station < -EPS or station > edge.length+EPS:
        fail(f'原净边中心站 {station:.4g} mm 过端。')

    def locate(s):
        current, parents = edge, edge.sources
        for _ in range(len(edges)+1):
            if EPS < s < current.length-EPS:
                break
            end = int(s >= current.length-EPS)
            neighbor, joint_parents, pid = links[current.id,end]
            if not parents.intersection(joint_parents):
                fail(f'{s:.4g} mm 站到达共角 {pid}，无法唯一归岸。', edge_ids=(current.id,neighbor.id),
                     point_ids=(pid,), xy=current.curve.point(end))
            boundary = current.length if end else 0.
            if abs(s-boundary)<=EPS:
                s = boundary
                break
            parents = parents.intersection(joint_parents)
            s = s-current.length if end else s+neighbor.length
            current = neighbor
        else:
            fail('刀口跨越父边范围。')
        t = g._parameter_at_distance(current.curve,s)
        if t < current.begin[0]-1e-10 or t > current.end[0]+1e-10:
            fail(f'{s:.4g} mm 站在净边 {current.id} 共角截去的部分，无法落到原岸。')
        if ((abs(t-current.begin[0])<=1e-10 and t>1e-10)
                or (abs(t-current.end[0])<=1e-10 and t<1.-1e-10)):
            fail(f'{s:.4g} mm 站位于净边 {current.id} 的截角端点，无法唯一归岸。')
        return current, s, t

    if spacing:
        locate(station)
    stations = (station-spacing*.5,station+spacing*.5) if spacing else (station,)
    for s in stations:
        child, local, t = locate(s)
        width = child.width(local)
        if depth > width + EPS:
            fail(f'{s:.4g} mm 站刀深 {depth:.4g} mm 超过缝份 {width:.4g} mm。')
        cut, _, outward = child.at(t)
        row['strokes'].append([list(cut),list(_sub(cut,_scale(outward,depth)))])
        row['stations_mm'].append(s)
        row['stroke_edges'].append(child.id)
        row['stroke_edge_mm'].append(local)
    return row


def evaluate(piece, record, marks=()):
    """Generate an implicitly closed cut loop. Net pattern and records remain untouched."""
    points, source = piece['points'],piece['edges']
    if len(points)<3 or len(points)!=len(source):
        raise AllowanceError('净样至少需要三条有向净边和对应端点。')
    widths, modes = record.get('edges',{}),record.get('corners',{})
    stale_edges = widths.keys()-{s['id'] for s in source}
    stale_points = modes.keys()-{p['id'] for p in points}
    if stale_edges or stale_points:
        raise AllowanceError(f'缝份引用的净边或共角已改变：{"、".join(sorted(stale_edges|stale_points))}。',
                             edges=sorted(stale_edges), points=sorted(stale_points))
    curves = [g._curve(piece,i) for i in range(len(source))]
    winding = _orientation(curves)
    edges = [_Edge(s['id'],c,widths.get(s['id'],{}),winding,s.get('split_sources',())) for s,c in zip(source,curves)]
    openings = _slit_openings(edges)
    # Long enough to contain any permitted miter, including tangential extensions.
    reach = sum(e.length for e in edges)+ (2.*MITER_LIMIT+2.)*max(max(e.w0,e.w1) for e in edges)
    corners, details = {}, {}
    for i,p in enumerate(points):
        pid = p['id']
        path, detail = _corner(edges[i-1],edges[i],pid,modes.get(pid,'MITER'),reach)
        corners[pid], details[pid] = [list(q) for q in path], detail
    paths, edge_paths, edge_details = [],{},{}
    for i,e in enumerate(edges):
        eid = e.id
        path = e.path()
        paths.append((path,(eid,),()))
        edge_paths[eid] = [list(p) for p in path]
        lo,hi = max(0.,e.begin[0]),min(1.,e.end[0])
        edge_details[eid] = dict(retained_t=[lo,hi], retained_mm=[e.station(lo),e.station(hi)])
        nxt = (i+1)%len(edges)
        pid = points[nxt]['id']
        paths.append((corners[pid],(eid,edges[nxt].id),(pid,)))
    outline = _outline(paths)
    by_id = {e.id:e for e in edges}
    links = _split_links(edges,points) if marks else {}
    return dict(valid=True, outline=outline, edges=edge_paths, corners=corners, corner_details=details,
                edge_details=edge_details, openings=openings, notches=[_notch(m,by_id,links) for m in marks])
