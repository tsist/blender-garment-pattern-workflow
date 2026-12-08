"""Rebind authored material coordinates when the size or location of a pleat changes."""
from copy import deepcopy
import math

from . import cut_geometry, dart_dependencies, geometry as g, internal_lines, notches, pins, seams


def _inverse_edges(step):
    result = {}
    for source, rows in step.edge_map.items():
        for row in rows:
            reverse = dict(piece=row['piece'], edge=source,
                           source_start_mm=row['destination_start_mm'], source_end_mm=row['destination_end_mm'],
                           destination_start_mm=row['source_start_mm'], destination_end_mm=row['source_end_mm'])
            result.setdefault(row['edge'], []).append(reverse)
    return result


class _Step:
    def __init__(self, step, index, inverse):
        self.base = step
        self.inverse = inverse
        self.before, self.after = (step.after,step.before) if inverse else (step.before,step.after)
        self.edge_map = _inverse_edges(step) if inverse else step.edge_map
        self.cap_id = f'pleat:{step.pleat_id}:{index}'
        start,end = step.start,step.end
        self.cuts = [g._Curve(start,end,{'kind':'LINE'})]
        if inverse:
            self.cuts.append(g._Curve(g._add(start,step.delta),g._add(end,step.delta),{'kind':'LINE'}))

    def material_anchor(self, edge, mm, label):
        if not self.inverse:
            return self.base.material_anchor(edge,mm,label)
        for item in self.edge_map.get(edge, ()):
            if item['source_start_mm']-1e-6<=mm<=item['source_end_mm']+1e-6:
                return item['edge'],item['destination_start_mm']+mm-item['source_start_mm']
        raise ValueError(f'{label} 位于褶裥新增的净边上。请先解绑或移至原材料，再修改这道褶。')

    def offset(self, xy, label):
        if self.inverse:
            flat = g._sub(xy,self.base.delta)
            if pins._contains(self.base.moving,flat):
                return g._scale(self.base.delta,-1.)
            if pins._contains(self.after,xy) and not pins._contains(self.base.moving,xy):
                return (0.,0.)
            raise ValueError(f'{label} 位于褶裥新增布带中。请先移到保留岸，再调整或移除该褶。')
        return self.base.delta if self.base.moving_at(xy,label) else (0.,0.)

    def point(self, xy, label):
        return list(g._add(xy,self.offset(xy,label)))


def _line(before, after, source, step):
    row = before['internal_lines'][source['id']]
    label = '片内线「'+source['name']+'」'
    if not row['valid']:
        raise ValueError(label+'已有失效材料点，请先修复。')
    for i,edge in enumerate(source['edges']):
        curve = g._curve(row,i)
        for cut in step.cuts:
            hits,overlap = cut_geometry.contacts(curve,cut)
            if overlap or any(1e-7<t<1.-1e-7 for t,_ in hits):
                raise ValueError(label+'穿过插褶开线，请在交处断开并重定位，或改选加量位置。')
        if edge['kind']=='CUBIC':
            offset=step.offset(curve.point(.5),label)
            for k in ('c1','c2'):
                edge[k]=list(g._add(row['edges'][i][k],offset))
    for p,old in zip(source['points'],row['points']):
        p['x'],p['y']=step.point(g._xy(old),label)
        bind=p.get('bind')
        if bind:
            bind['side'],bind['distance_mm']=dart_dependencies._mark(before,bind['side'],bind['distance_mm'],step,label,after)


def _move(working, before, after, pid, step):
    from . import allowances
    allowances.migrate_material(working, step.before, step.after, step.edge_map)
    affected=dart_dependencies._sewing(before,working,after,pid,step)
    for part in working.get('fasteners', {}).values():
        if part['piece'] == pid:
            part['xy'] = step.point(part['xy'], part['name'])
            affected.append(part['name'])
    for pin in working['pins'].values():
        if pin['piece']==pid:
            pin['xy']=step.point(pin['xy'],pin['name'])
            affected.append(pin['name'])
    for row in working['internal_lines'].values():
        if row['piece']==pid:
            _line(before,after,row,step)
            affected.append(row['name'])
    grain=working['grains'].get(pid)
    if grain and grain.get('origin'):
        grain['origin']=step.point(grain['origin'],'经向标记')
    state=working.get('placements',{}).get(pid,{}).get('state')
    if state:
        anchor=state['anchor']
        if anchor['kind']=='LOCAL' and pins._contains(step.before,anchor['xy']):
            anchor['xy']=step.point(anchor['xy'],'摆位基点')
        if anchor['kind']=='EDGE':
            curve=g._curve(step.before,seams._edge_index(step.before,anchor['edge']))
            edge,mm=step.material_anchor(anchor['edge'],curve.length(end=anchor['t']),'摆位基点')
            anchor.update(edge=edge,t=g.edge_parameter_at_distance(step.after,seams._edge_index(step.after,edge),mm))
    return affected


def _at_stage(document,working,pid,piece):
    result=dict(document,pieces={**document['pieces'],pid:piece})
    result['seams']=seams.evaluate(result,working['seams'])
    notches.evaluate(result,working)
    result['internal_lines']=internal_lines.evaluate(result,working['internal_lines'])
    return result


def _same(a,b):
    return (a.pleat_id==b.pleat_id and a.start==b.start and a.end==b.end and a.delta==b.delta
            and a.edge_map==b.edge_map and a.moving['points']==b.moving['points'])


def migrate(working, document, pid, old, new):
    """Remove changed old transforms in reverse order, then apply the edited material map."""
    common=0
    for a,b in zip(old,new):
        if not _same(a,b):
            break
        common+=1
    steps=[_Step(old[i],i,True) for i in reversed(range(common,len(old)))]
    steps.extend(_Step(new[i],i,False) for i in range(common,len(new)))
    if not steps:
        return []
    if working.get('fasteners'):
        working['fasteners'] = deepcopy(working['fasteners'])
    for key in ('seams','notches','notch_pairs','notch_plans','pins','internal_lines','grains','placements'):
        working[key]=deepcopy(working.get(key,{}))
    affected=[]
    for step in steps:
        before=_at_stage(document,working,pid,step.before)
        after=dict(before,pieces={**before['pieces'],pid:step.after})
        try:
            affected.extend(_move(working,before,after,pid,step))
        except ValueError as exc:
            reason=str(exc).replace('转省影响旧缝','插褶影响旧缝')
            raise ValueError(f'褶裥 {step.base.pleat_id}：{reason}') from exc
    return list(dict.fromkeys(affected))


def check_valid(document, prior):
    for table in ('internal_lines','pins','seams','notches','notch_plans','fasteners','fastener_pairs'):
        for k,row in document[table].items():
            if not row.get('valid',True) and prior[table].get(k,{}).get('valid',True):
                raise ValueError(f'褶裥影响「{row.get("name",k)}」。'+(row.get('message') or row.get('reason') or '请重新定位。'))
    for pid,piece in document['pieces'].items():
        for k,rec in piece.get('pleats',{}).items():
            identity=rec.get('internal_line_id')
            if identity is None:
                continue
            line=document['internal_lines'].get(identity)
            expected=piece['pleat_guides'][k]['units'][0]['lines'][0]
            if not line or not line['valid'] or len(line['edges'])!=1 or line['edges'][0]['kind']!='LINE' or any(
                    math.dist(g._xy(p),q)>1e-4 for p,q in zip(line['points'],expected)):
                raise ValueError(f'内部线 {identity} 是折线 {k} 的来源。请先移除该折线，再移动、换向或删除来源线。')
