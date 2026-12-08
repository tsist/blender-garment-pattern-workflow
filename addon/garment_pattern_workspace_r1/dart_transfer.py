"""Slash-and-pivot rotation of an editable boundary in paper millimetres."""
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import math

from . import cut_geometry, geometry as g, internal_lines, pins, seams


def _line(a, b):
    return g._Curve(tuple(a), tuple(b), {'kind': 'LINE'})


def _clear_slash(piece, pivot, end):
    if math.dist(pivot, end) < 1e-5 or not pins._contains(piece, pivot):
        raise ValueError('转省枢轴须在净样内部，与省口分开。')
    slash = _line(pivot, end)
    for index, edge in enumerate(piece['edges']):
        hits, overlaps = cut_geometry.contacts(slash, g._curve(piece, index))
        if overlaps or any(t < 1.-1e-7 for t, _ in hits):
            raise ValueError(f'枢轴到省口的开线碰到净边 {edge["id"]}，请重新选取枢轴或省口。')


@dataclass
class Sector:
    pivot: tuple
    angle: float
    moving: dict
    wedge: dict
    target: tuple
    edge_map: dict
    cap_id: str

    def turn(self, xy):
        x, y = g._sub(xy, self.pivot)
        c, s = math.cos(self.angle), math.sin(self.angle)
        return [self.pivot[0]+c*x-s*y, self.pivot[1]+s*x+c*y]

    def moving_at(self, xy, label):
        if math.dist(self.pivot, xy) <= 1e-7:
            return False
        if cut_geometry.nearest(_line(self.pivot, self.target), xy)[0] < 1e-6:
            raise ValueError(f'{label} 压在新省开线上。请先移到要保留的一侧。')
        if pins._contains(self.wedge, xy):
            raise ValueError(f'{label} 在待收合的旧省底内。请先重放到一侧，再转省。')
        return pins._contains(self.moving, xy)

    def material_point(self, xy, label):
        return self.turn(xy) if self.moving_at(xy, label) else list(xy)

    def material_anchor(self, edge, distance, label):
        rows = [row for row in self.edge_map[edge] if row['source_start_mm']-1e-7 <= distance <= row['source_end_mm']+1e-7]
        if len(rows) != 1:
            raise ValueError(f'{label} 在旧省底内或压在新省口，请先重新定位。')
        row = rows[0]
        return row['edge'], max(0., min(row['destination_end_mm'], distance-row['source_start_mm']))


def _region(rows, pivot):
    # Boundary walk, ending with the two straight slash rays through the pivot.
    if not rows:
        raise ValueError('省道的转动区域没有外轮廓。')
    points = [r['start'] for r in rows] + [rows[-1]['end'], pivot]
    return {'points': [dict(x=x,y=y) for x,y in points],
            'edges': [r['shape'] for r in rows]+[{'kind':'LINE'}, {'kind':'LINE'}]}


def transfer(piece, rec, request):
    from . import dart_geometry
    old = dart_geometry.resolve(piece, rec)
    pivot = tuple(request.get('pivot_mm') or old['tip'])
    if len(pivot)!=2:
        raise ValueError('请指定纸面上的转省枢轴。')
    pivot = tuple(seams._number(v,'枢轴毫米') for v in pivot)
    a, b = old['mouth_a'], old['mouth_b']
    fixed = request.get('stationary_side','A')
    if fixed not in ('A','B'):
        raise ValueError('请选择保持不动的 A 岸或 B 岸。')
    ra, rb = math.dist(pivot,a), math.dist(pivot,b)
    if abs(ra-rb) > .001:
        raise ValueError(f'两省口到枢轴相差 {abs(ra-rb):.3f} mm，不能完整合口。请沿省口中垂线取胸高点。')
    new_i = seams._edge_index(piece,request['target_edge_id'])
    nc = g._curve(piece,new_i)
    (ia,ta),(ib,tb) = (old['boundary_refs'][k] for k in ('a','b'))
    mm = seams._number(request['target_along_mm'],'新省口沿边距离')
    if not 0 <= mm <= nc.length():
        raise ValueError('新省口超出所选净边。')
    tn = g._parameter_at_distance(nc,mm)
    n=len(piece['edges'])
    qa,qb,qn = (ia+ta)%n,(ib+tb)%n,(new_i+tn)%n
    arc=(qb-qa)%n
    if (qn-qa)%n <= arc+1e-8 or not 0 <= (sum(old['boundary_refs']['center'])-qa)%n <= arc+1e-8:
        raise ValueError('请确认旧省中心在两省口之间，且新省口落在这段外缘之外。')
    if min((qn-qb)%n,(qa-qn)%n)<1e-8:
        raise ValueError('新旧省口须分开。')
    target=nc.point(tn)
    for location in (a,b,target):
        _clear_slash(piece,pivot,location)
    v,w=g._sub(a,pivot),g._sub(b,pivot)
    sweep=math.atan2(g._cross(w,v),g._dot(w,v))
    if abs(sweep)<1e-7 or abs(sweep)>math.pi-1e-5:
        raise ValueError('无法从这两个省口确定可转移的省量。')
    if fixed=='B':
        sweep=-sweep
    prefix='dart-'+sha256(str((rec['id'],rec['edge_id'],request['target_edge_id'],request.get('generation',0))).encode()).hexdigest()[:12]
    rows=[]
    for index,edge in enumerate(piece['edges']):
        curve=g._curve(piece,index)
        cuts=sorted({0.,1., *(t for i,t in ((ia,ta),(ib,tb),(new_i,tn)) if i==index)})
        seg=0
        for lo,hi in zip(cuts,cuts[1:]):
            if curve.length(lo,hi)<1e-7:
                continue
            q=index+(lo+hi)/2.
            section='wedge' if (q-qa)%n<arc else 'b' if (q-qb)%n<(qn-qb)%n else 'a'
            shape=curve.trim(edge,lo,hi)
            if section!='wedge':
                if seg:
                    shape['id']=f'{prefix}-{index}-{seg}'
                seg+=1
            point=deepcopy(piece['points'][index]) if lo==0 else {'id':f'{prefix}-p{index}-{len(rows)}'}
            rows.append(dict(index=index,source=edge['id'],point=point,start=curve.point(lo),end=curve.point(hi),
                             shape=shape,low=curve.length(0.,lo),high=curve.length(0.,hi),q=index+lo,section=section))
    def ordered(label, start):
        return sorted((r for r in rows if r['section']==label),key=lambda r:round((r['q']-start)%n,11))
    bs, aa, wedge=ordered('b',qb),ordered('a',qn),ordered('wedge',qa)
    moving=bs if fixed=='A' else aa
    cap=prefix+'-mouth'
    sector=Sector(pivot,sweep,_region(moving,pivot),_region(wedge,pivot),target,{e['id']:[] for e in piece['edges']},cap)
    # Keep outward boundary order B -> target -> A. The old two lips meet at
    # one vertex. The two copies of the new slash endpoint bound the new cap.
    points,edges=[],[]
    for chain, turns in ((bs,fixed=='A'),(aa,fixed=='B')):
        for row in chain:
            point,shape=row['point'],deepcopy(row['shape'])
            xy=sector.turn(row['start']) if turns else row['start']
            point.update(x=xy[0],y=xy[1])
            if turns:
                for key in ('center','c1','c2'):
                    if key in shape:
                        shape[key]=sector.turn(shape[key])
            points.append(point)
            edges.append(shape)
            sector.edge_map[row['source']].append(dict(piece=piece['id'],edge=shape['id'],
                source_start_mm=row['low'],source_end_mm=row['high'],destination_start_mm=0.,
                destination_end_mm=row['high']-row['low']))
        if chain is bs:
            left=sector.turn(target) if turns else target
            points.append(dict(id=prefix+'-lip',x=left[0],y=left[1]))
            edges.append(dict(kind='LINE',id=cap))
    result=dict(piece,points=points,edges=edges,anchors=deepcopy(piece.get('anchors',[])),darts=dict(piece.get('darts',{})))
    for anchor in result['anchors']:
        anchor['edge'],anchor['distance']=sector.material_anchor(anchor['edge'],anchor['distance'],anchor['id'])
    for identity, original in piece.get('darts',{}).items():
        if identity==rec['id']:
            continue
        other=deepcopy(original)
        refs=dart_geometry.resolve(piece,original)
        positions=[sector.moving_at(refs[key],original['name']) for key in ('mouth_a','mouth_b','center','tip')]
        if len(set(positions))!=1:
            raise ValueError(f'另一条省道「{original["name"]}」横跨转动区，请先调整它的位置。')
        other['edge_id'],other['along_mm']=sector.material_anchor(other['edge_id'],other['along_mm'],other['name'])
        other['boundary_source']=list(seams._edge_identity(result,seams._edge_index(result,other['edge_id'])))
        for key in ('anchor_a','anchor_b','anchor_center'):
            if key in other:
                anchor=other[key]
                anchor['edge_id'],anchor['along_mm']=sector.material_anchor(anchor['edge_id'],anchor['along_mm'],other['name'])
        if 'tip_mm' in other and positions[0]:
            other['tip_mm']=sector.turn(other['tip_mm'])
        result['darts'][identity]=other
    g.validate(result)
    idx=seams._edge_index(result,cap)
    lip=g._curve(result,idx)
    width=lip.length()
    center=lip.point(.5)
    axis=g._scale(g._sub(lip.b,lip.a),1./width)
    inward=g._scale(g._left(axis),internal_lines._winding(result))
    center_to_bp=g._sub(pivot,center)
    setback=seams._number(request.get('tip_setback_mm',math.dist(pivot,old['tip'])),'缝止点退量')
    span=math.hypot(*center_to_bp)
    if not 0 <= setback < span-1e-6:
        raise ValueError('缝止点退量须小于新省中心到枢轴的距离。')
    reach=g._scale(center_to_bp,1.-setback/span)
    new=dict(id=rec['id'],name=rec['name'],edge_id=cap,along_mm=width/2,width_mm=width,
             depth_mm=g._dot(reach,inward),tip_offset_mm=g._dot(reach,axis),
             fold_side=rec['fold_side'],enabled=rec['enabled'])
    new['boundary_source']=list(seams._edge_identity(result,idx))
    result['darts'][new['id']]=new
    # Derived by replay from current dimensions. Attachment records refer to
    # these named paper-space rotations even after a save or a later transfer.
    result['dart_frames']={**piece.get('dart_frames',{}), cap:[list(pivot),sweep]}
    dart_geometry.resolve(result,new)
    return result,sector
