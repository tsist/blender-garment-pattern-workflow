"""One-time piece arrangement and signed material hinges for creases and pleats."""
from dataclasses import dataclass
import json

import numpy as np


def _active_folds(kind, unit):
    if kind == 'CREASE':
        return ((0, 1.),)
    if kind == 'KNIFE':
        return ((0, 1.), (1, -1.))
    sign = 1. if kind == 'BOX_IN' else -1.
    return tuple(zip(unit['hinges'], (sign, -sign, -sign, sign)))


def _turn(record, t, sign):
    start, end = record['angle_deg'], record['end_angle_deg']
    angle = np.deg2rad(start + (end-start)*t - 180.)
    # Even fully pressed cloth has thickness. Two opposing folds offset the
    # receiving bank by about 2 mm, without detaching the hinge from its plies.
    depth = float(record.get('depth_mm', 0.))
    clearance = np.arcsin(min(.5, 2./max(2., depth))) if record['kind'] != 'CREASE' else np.deg2rad(2.)
    return sign * (-1. if record['reverse'] else 1.) * np.clip(angle, -np.pi+clearance, np.pi-clearance)


def arranged_world(piece, paper_xy_mm, world_xyz_m, station_map):
    """Rotate only the moving bank at each hinge, using the current placed material axis."""
    points = np.asarray(world_xyz_m, dtype=float).copy()
    xy = np.asarray(paper_xy_mm, dtype=float)
    for key, record in piece.get('pleats', {}).items():
        if not record['arrange']:
            continue
        bank = 1. if record['add_side']=='LEFT' else -1.
        for unit in station_map[key]['units']:
            for col, sign in _active_folds(record['kind'],unit):
                row = unit['rows'][col]
                start, end = row[0], row[-1]
                axis2 = xy[end]-xy[start]
                offset = xy-xy[start]
                mask = bank*(axis2[0]*offset[:,1]-axis2[1]*offset[:,0]) > 1e-7
                if not mask.any():
                    continue
                t = np.clip(offset[mask] @ axis2 / (axis2 @ axis2),0.,1.)
                magnitude = _turn(record,t,sign)
                # The dihedral is the signed rotation of the right face from
                # the left face. Moving the left bank reverses the applied turn.
                angle = (-bank*magnitude)[:,None]
                origin = points[start]
                axis = points[end]-origin
                axis /= np.linalg.norm(axis)
                line=points[row]
                if np.max(np.linalg.norm(np.cross(line-origin,axis),axis=1))>1e-7:
                    # Existing spatial bends may curve an otherwise straight
                    # material line. Rotate each strip about its local tangent.
                    ts=np.asarray(unit['t'])
                    j=np.clip(np.searchsorted(ts,t,side='right')-1,0,len(ts)-2)
                    span=line[j+1]-line[j]
                    origin=line[j]+((t-ts[j])/(ts[j+1]-ts[j]))[:,None]*span
                    axis=_unit(span)
                radial = points[mask]-origin
                along = np.sum(radial*axis,axis=1,keepdims=True)*axis
                cross = radial-along
                points[mask] = origin+along+np.cos(angle)*cross+np.sin(angle)*np.cross(axis,cross)
    return points


@dataclass(frozen=True)
class Pleat:
    piece: str
    name: str
    lines: tuple
    sewn: tuple
    samples: tuple = ()
    plies: tuple = ()

    def bind(self, chart, faces):
        from .pins import bind_triangle
        sewn = []
        for track in self.samples:
            bindings = [bind_triangle(point,chart,faces,boundary_tolerance_mm=.02) for point in track]
            if any(b is None for b in bindings):
                raise ValueError(f'褶裥「{self.name}」的压缝超出底层材料，请缩短缝段或移动褶位。')
            for left,right in zip(bindings,bindings[1:]):
                nodes = (*left[0],*right[0])
                weights = (*left[1],*(-w for w in right[1]))
                sewn.append((nodes,weights))
        return Pleat(self.piece,self.name,self.lines,tuple(sewn),plies=self.plies)

    def shifted(self, offset):
        lines = tuple((u+offset,v+offset,turn,strength) for u,v,turn,strength in self.lines)
        sewn = tuple((tuple(i+offset for i in indices),weights) for indices,weights in self.sewn)
        plies=tuple(tuple(tuple(v+offset for v in layer) for layer in group) for group in self.plies)
        return Pleat(self.piece,self.name,lines,sewn,plies=plies)


def collect(document, sources, charts):
    result = []
    for pid,piece in document['pieces'].items():
        records = piece.get('pleats', {})
        if not records:
            continue
        mapping = json.loads(sources[pid].data.get('gpw_pleat_stations','{}'))
        xy = np.asarray(charts[pid])
        for key,record in records.items():
            flat=(record['angle_deg']==180. and record['end_angle_deg']==180.)
            sewn=record['kind']!='CREASE' and (record['stitch_start_mm'] or record['stitch_end_mm'])
            if record['strength']==0. and not sewn and (flat or not record['arrange']):
                continue
            if key not in mapping:
                raise ValueError(f'褶裥「{record["name"]}」缺少网格站点，请重新生成网格。')
            lines, samples, plies = [], [], []
            for unit in mapping[key]['units']:
                rows, t = unit['rows'], np.asarray(unit['t'])
                for col, sign in _active_folds(record['kind'],unit):
                    turns = _turn(record,(t[:-1]+t[1:])*.5,sign)
                    lines.extend((a,b,float(turn),float(record['strength']))
                                 for a,b,turn in zip(rows[col],rows[col][1:],turns))
                # A thread crosses three actual material plies inside each end.
                if record['kind']=='CREASE':
                    continue
                origin=xy[rows[0][0]]
                axis=xy[rows[0][-1]]-origin
                normal=np.array((-axis[1],axis[0]))/np.linalg.norm(axis)
                if record['add_side']=='RIGHT':
                    normal=-normal
                across=(xy-origin)@normal
                depth=record['depth_mm']
                width=record.get('face_width_mm',2.*depth)
                zones=[(-depth,0.,depth,2.*depth)] if record['kind']=='KNIFE' else [
                    (0.,depth,2.*depth,2.*depth+min(width,depth)),
                    (2.*depth+width-min(width,depth),2.*depth+width,3.*depth+width,4.*depth+width)]
                for bounds in zones:
                    plies.append(tuple(tuple(np.flatnonzero((across>=lo-1e-6)&(across<=hi+1e-6)))
                                       for lo,hi in zip(bounds,bounds[1:])))
                length = np.linalg.norm(xy[rows[0][-1]]-xy[rows[0][0]])
                for i, station in enumerate(t):
                    start, end = record['stitch_start_mm'], record['stitch_end_mm']
                    if not ((start>0 and station*length <= start+1e-5) or
                            (end>0 and (1.-station)*length <= end+1e-5)):
                        continue
                    points=xy[[row[i] for row in rows]]
                    if record['kind']=='KNIFE':
                        first,middle,last=points
                        samples.append((first-.5*(middle-first), .5*(first+middle), .5*(middle+last)))
                    else:
                        depth=record['depth_mm']
                        width=record.get('face_width_mm',2.*depth)
                        fraction=min(.5,.25*width/depth)
                        left=(points[1]-points[0])*fraction
                        right=(points[6]-points[5])*fraction
                        samples.append((points[0]+left,points[2]-left,points[2]+left))
                        samples.append((points[4]-right,points[4]+right,points[6]-right))
            result.append(Pleat(pid,record['name'],tuple(lines),(),tuple(samples),tuple(plies)))
    return tuple(result)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


def signed_angles(x, indices):
    """Angle and exact four-particle angular Jacobian, ordered edge/left/right."""
    a,b,left,right=x[indices].transpose(1,0,2)
    edge=b-a
    length=np.maximum(np.linalg.norm(edge,axis=1),1e-10)
    axis=edge/length[:,None]
    left-=a
    right-=a
    l,r=np.cross(axis,left),np.cross(right,axis)
    hl=np.maximum(np.linalg.norm(l,axis=1),1e-9)
    hr=np.maximum(np.linalg.norm(r,axis=1),1e-9)
    nl,nr=l/hl[:,None],r/hr[:,None]
    angle=np.arctan2(np.sum(axis*np.cross(nl,nr),axis=1),np.sum(nl*nr,axis=1))
    gl,gr=-nl/hl[:,None],-nr/hr[:,None]
    sl=(np.sum(left*axis,axis=1)/length)[:,None]
    sr=(np.sum(right*axis,axis=1)/length)[:,None]
    gb=-(sl*gl+sr*gr)
    ga=-gb-gl-gr
    return angle,np.stack((ga,gb,gl,gr),axis=1)


class Hinges:
    def __init__(self, pleats, triangles, x, inverse):
        self.inverse=inverse
        incident={}
        for face in triangles:
            for i,j,k in ((face[0],face[1],face[2]),(face[1],face[2],face[0]),(face[2],face[0],face[1])):
                incident[i,j]=k
        indices,targets,strengths=[],[],[]
        for pleat in pleats:
            for a,b,turn,strength in pleat.lines:
                if (a,b) not in incident or (b,a) not in incident:
                    raise ValueError(f'褶裥「{pleat.name}」的折线段缺少两侧材料面。')
                if strength>0:
                    indices.append((a,b,incident[a,b],incident[b,a]))
                    targets.append(turn)
                    strengths.append(strength)
        self.indices=np.asarray(indices,dtype=int).reshape(-1,4)
        self.target=np.asarray(targets)
        self.strength=np.asarray(strengths)
        self.start=signed_angles(x,self.indices)[0]
        self.time=0.
        stitches=[row for p in pleats for row in p.sewn]
        self.sewn=np.asarray([nodes for nodes,_ in stitches],dtype=int).reshape(-1,6)
        self.weights=np.asarray([weights for _,weights in stitches]).reshape(-1,6)
        self.sew_start=np.linalg.norm(self.separation(x),axis=1)
        self.sewn_blocks=[]
        for start in range(0,len(stitches),32):
            rows=slice(start,min(start+32,len(stitches)))
            nodes,columns=np.unique(self.sewn[rows],return_inverse=True)
            count=len(self.sewn[rows])
            jac=np.zeros((count,len(nodes)))
            np.add.at(jac,(np.arange(count)[:,None],columns.reshape(count,6)),self.weights[rows])
            response=inverse[nodes,None]*jac.T
            self.sewn_blocks.append((rows,nodes,jac,response,jac@response))
        self.blocks=[]
        for start in range(0,len(indices),48):
            rows=slice(start,min(start+48,len(indices)))
            nodes=self.indices[rows]
            incident={}
            for i,row in enumerate(nodes):
                for k,node in enumerate(row):
                    incident.setdefault(node,[]).append((i,k))
            pairs=[(i,j,k,l,vertex) for vertex,entries in incident.items()
                   for i,k in entries for j,l in entries]
            self.blocks.append((rows,nodes,np.asarray(pairs).T))

    def prepare(self,dt):
        self.time+=dt
        weight=min(self.time/.7,1.)
        weight=weight*weight*(3.-2.*weight)
        self.turn=self.start+weight*(self.target-self.start)
        # A thread joining the banks cannot outrun the changing chord of
        # the folding plies. Keep the drawing speed limit for broad pleats.
        open_chord=self.sew_start*np.cos(weight*np.pi*.5)
        self.sew_target=np.maximum(.0008,np.maximum(open_chord,self.sew_start-.10*self.time))
        self.lam=np.zeros(len(self.turn))
        self.dt=dt

    def separation(self,x):
        return np.einsum('ij,ijk->ik',self.weights,x[self.sewn])

    def solve(self,x):
        for rows,nodes,(i,j,k,l,vertex) in self.blocks:
            angle,grad=signed_angles(x,nodes)
            error=(angle-self.turn[rows]+np.pi)%(2*np.pi)-np.pi
            size=len(nodes)
            overlap=self.inverse[vertex]*np.einsum('ij,ij->i',grad[i,k],grad[j,l])
            gram=np.bincount(i*size+j,overlap,minlength=size*size).reshape(size,size)
            compliance=np.maximum(gram.diagonal(),1e-8)*.002/np.maximum(self.strength[rows],1e-8)*(.01/self.dt)**2
            gram.flat[::size+1]+=compliance
            impulse=np.linalg.solve(gram,-np.clip(error,-.2,.2)-compliance*self.lam[rows])*.82
            self.lam[rows]+=impulse
            np.add.at(x,nodes,(self.inverse[nodes]*impulse[:,None])[:,:,None]*grad)
        for rows,nodes,jac,response,mass in self.sewn_blocks:
            span=jac@x[nodes]
            length=np.linalg.norm(span,axis=1)
            stretch=np.maximum(0.,length-self.sew_target[rows])
            direction=_unit(span)
            gram=mass*(direction@direction.T)
            gram.flat[::len(length)+1]+=.015*np.maximum(mass.diagonal(),1e-12)
            tension=np.maximum(0.,np.linalg.solve(gram,stretch))
            x[nodes]-=.75*response@(direction*tension[:,None])
