"""Sew an intact dart along its two legs and press the retained fold towards the back."""

from dataclasses import dataclass
import json

import numpy as np
from mathutils.bvhtree import BVHTree


@dataclass(frozen=True)
class Dart:
    piece: str
    name: str
    rows: tuple
    interior: tuple
    receiving_a: bool
    banks: tuple

    def shifted(self, offset):
        return Dart(self.piece, self.name, tuple(tuple(i + offset for i in row) for row in self.rows),
                    tuple((tuple(i+offset for i in nodes),weights,lift) for nodes,weights,lift in self.interior),
                    self.receiving_a,tuple((tuple(i+offset for i in nodes),weights,station)
                                           for nodes,weights,station in self.banks))


def _ply_interior(xy, leg, crease, side):
    origin = xy[leg[0]]
    basis = np.column_stack((xy[leg[-1]]-origin,xy[crease[-1]]-origin))
    coordinates = (xy-origin) @ np.linalg.inv(basis).T
    result = []
    for node,(s,t) in enumerate(coordinates):
        along = s+t
        if min(s,t) <= 1e-5 or along > 1.000001:
            continue
        u = t/along
        position = min(1.,along)*(len(leg)-1)
        i = min(int(position),len(leg)-2)
        f = position-i
        nodes = (node, leg[i],leg[i+1],crease[i],crease[i+1])
        weights = (1.,-(1-u)*(1-f),-(1-u)*f,-u*(1-f),-u*f)
        result.append((nodes,weights,side*min(1.,along*3)*np.sin(np.pi*u)))
    return result


def _pressed_bank(xy, leg, crease, adjacent):
    """Material samples in the narrow strip immediately outside one sewing leg."""
    origin, end = xy[leg[0]], xy[leg[-1]]
    axis = end-origin
    length = np.linalg.norm(axis)
    along = (xy-origin) @ axis/(length*length)
    normal = np.array((-axis[1],axis[0]))/length
    normal *= np.sign((end-xy[crease[-1]]) @ normal)
    away = (xy-origin) @ normal
    radius = np.linalg.norm(end-xy[crease[-1]])
    rows = []
    bank=set(np.flatnonzero((along>0.) & (along<=1.+radius/length) & (away>.0001)
                           & (away<radius*(.5+np.minimum(1.,along)))))
    for a,b in zip(leg,leg[1:]):
        bank.update(v for v in adjacent[tuple(sorted((a,b)))] if away[v]>.0001)
    for v in sorted(bank):
        z = np.clip(along[v],0.,1.)*(len(leg)-1)
        j = min(int(z),len(leg)-2)
        f=z-j
        rows.append(((int(v),leg[j],leg[j+1]),(1.,f-1.,-f),j))
    return rows


def collect(document, sources, initial, charts):
    darts = []
    for pid, piece in document['pieces'].items():
        records = [r for r in piece.get('darts', {}).values() if r.get('enabled')]
        if not records:
            continue
        sites = json.loads(sources[pid].data.get('gpw_dart_stations', '{}'))
        xy = np.asarray(charts[pid])
        faces = initial[pid][1]
        adjacent = {}
        for face in faces:
            for i, j, k in ((face[0],face[1],face[2]), (face[1],face[2],face[0]), (face[2],face[0],face[1])):
                adjacent.setdefault(tuple(sorted((i,j))), []).append(k)
        for rec in records:
            site = sites.get(rec['id'])
            if not site:
                raise ValueError(f'省道「{rec["name"]}」缺少省腿网格，请重新生成裁片。')
            leg_a, leg_b, crease = (site[key] for key in ('a','b','center'))
            if len(leg_a) < 2 or len(leg_a) != len(leg_b) or len(leg_a) != len(crease):
                raise ValueError('省腿与省底的网格站点不对应。')
            leg = leg_a if rec['fold_side'] == 'A' else leg_b
            rows = []
            for i in range(1, len(leg)):
                u, v, c = leg[i-1], leg[i], crease[i]
                others = adjacent.get(tuple(sorted((u,v))), ())
                if len(others) != 2:
                    raise ValueError('省腿必须是两侧有布的内边，请修复省底。')
                d = xy[v] - xy[u]
                def cross_to(k):
                    q = xy[k]-xy[u]
                    return d[0]*q[1]-d[1]*q[0]
                outer = next((k for k in others if cross_to(c)*cross_to(k)<0), None)
                if outer is None:
                    raise ValueError('省底与衣身外侧的网格无法区分。')
                # Order the supporting face so its positive normal is the chart's front.
                f0,f1 = (leg[0],leg[-1]) if cross_to(outer)>0 else (leg[-1],leg[0])
                across = xy[leg[-1]]-xy[crease[-1]]
                anchor = xy[v]+across*max(1.75,12./max(np.linalg.norm(across),.001))
                # Estimate the panel orientation over several textile elements instead of
                # using a single tiny triangle immediately next to a pressed seam.
                selected = np.flatnonzero(((xy-xy[v]) @ across)>0.)
                if len(selected):
                    outer = int(selected[np.argmin(np.linalg.norm(xy[selected]-anchor,axis=1))])
                rows.append((leg_a[i], leg_b[i], c, f0, f1, outer))
            interior = (_ply_interior(xy,leg_a,crease,1. if leg is leg_a else -1.)+
                        _ply_interior(xy,leg_b,crease,1. if leg is leg_b else -1.))
            banks = _pressed_bank(xy,leg_a,crease,adjacent)+_pressed_bank(xy,leg_b,crease,adjacent)
            darts.append(Dart(pid, rec['name'], tuple(rows),tuple(interior),leg is leg_a,tuple(banks)))
    return tuple(darts)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _material_response(sheet, jac, dt):
    """Apply the sheet's implicit inverse to nodal loads, with exactly the live pin constraints."""
    response=np.zeros_like(jac.T)
    if len(sheet.free):
        free=sheet._displacement(jac[:,sheet.free].T.copy(),1./(dt*dt))
        if sheet.anchors is not None:
            _,basis,_,correction=sheet.anchors
            free-=correction @ (basis @ free)
        response[sheet.free]=free
    return response


def _press_response(inverse, jac, sheet):
    """Apply local press impulses only on their support, with zero motion at pinned points."""
    weights = inverse.copy()
    if sheet is not None:
        weights[sheet.locked] = 0.
    response = weights[:, None] * jac.T
    if sheet is not None and sheet.anchors is not None:
        basis = sheet.anchors[0]
        weighted = weights[:, None] * basis.T
        response -= weighted @ np.linalg.pinv(basis @ weighted, hermitian=True) @ (basis @ response)
    return response


def _apply_press(projector,x,residual):
    delta=projector.response@residual
    if projector.sheet is None:
        # When the fold lies on the table its crease cannot move down. Feed the
        # ground reaction into the same press solve so the receiving layer can lift.
        z=x[projector.nodes,2]
        floor=projector.floor
        limit=(floor if np.isscalar(floor) else floor[projector.nodes])-z
        jac=projector.jac
        for _ in range(2):
            active=delta[:,2]<limit-1e-9
            if not np.any(active):
                break
            inverse=projector.inverse[projector.nodes]*(~active)
            response=inverse[:,None]*jac.T
            obstacle=np.where(active,limit,0.)
            rhs=residual[:,2]-jac@obstacle
            system=jac@response+np.diag(projector.compliance)
            delta[:,2]=response@np.linalg.solve(system,rhs)+obstacle
    x[projector.nodes]+=delta


class SeamBlock:
    """Propagate regular stitch tension through every material in a group that is being pressed."""
    def __init__(self,pairs,materials,inverse):
        self.a,self.b=np.asarray(pairs,dtype=int).T
        self.materials=materials
        self.inverse=inverse
        self.cache=None

    def prepare(self,dt):
        key=(dt,tuple(id(s.anchor_cache[0]) for s in self.materials))
        if self.cache==key:
            return
        jac=np.zeros((len(self.a),len(self.inverse)))
        rows=np.arange(len(self.a))
        jac[rows,self.a],jac[rows,self.b]=1.,-1.
        response=self.inverse[:,None]*jac.T
        for sheet in self.materials:
            local=jac[:,sheet.segment]
            if np.any(local):
                response[sheet.segment]=_material_response(sheet,local,dt)
        gram=jac@response
        gram+=np.diag(np.maximum(np.diag(gram),1e-12)*.015)
        self.response=np.linalg.solve(gram,response.T).T
        self.cache=key

    def solve(self,x,target):
        delta=x[self.a]-x[self.b]
        excess=np.maximum(np.linalg.norm(delta,axis=1)-target,0.)
        x-=self.response@(_unit(delta)*excess[:,None])

class FoldContact:
    """Resolve face/edge crossings that a nearest-vertex contact test can miss in a thin fold."""
    def __init__(self, triangles, inverse):
        self.triangles = triangles
        self.faces = np.asarray(triangles)
        self.neighbors = [set(face) for face in triangles]
        self.inverse = inverse

    def crossings(self, x):
        tree = BVHTree.FromPolygons(x.tolist(),self.triangles,all_triangles=True)
        return [(a,b) for a,b in tree.overlap(tree) if a<b
                and self.neighbors[a].isdisjoint(self.neighbors[b])]

    def solve(self,x,old):
        for _ in range(5):
            hits = self.crossings(x)
            if not hits:
                return
            for a,b in hits:
                i,j=self.faces[[a,b]]
                l,r=old[i],old[j]
                e,f=np.roll(l,-1,axis=0)-l,np.roll(r,-1,axis=0)-r
                axes=np.row_stack((np.cross(e[0],e[1]),np.cross(f[0],f[1]),
                                   np.cross(e[:,None],f[None,:]).reshape(-1,3)))
                axes=_unit(axes[np.linalg.norm(axes,axis=1)>1e-12])
                if not len(axes):
                    continue
                axes=np.concatenate((axes,-axes))
                # Keep the separating side from the last substep. A vertex resting on an
                # oblique crossing edge can be farther than either contact search radius.
                prior=(r@axes.T).min(axis=0)-(l@axes.T).max(axis=0)
                axis=axes[int(np.argmax(prior))]
                left,right=x[i]@axis,x[j]@axis
                gap=right.min()-left.max()
                if gap>=.00012:
                    continue
                wl=np.clip((left-left.max())/.0001+1.,0.,1.)
                wr=np.clip((right.min()-right)/.0001+1.,0.,1.)
                wl/=wl.sum()
                wr/=wr.sum()
                scale=(.00012-gap)/(np.dot(wl*wl,self.inverse[i])+np.dot(wr*wr,self.inverse[j])+1e-12)
                x[i]-=(self.inverse[i]*wl)[:,None]*scale*axis
                x[j]+=(self.inverse[j]*wr)[:,None]*scale*axis
        # If several colliding edges compete in one substep, shorten the trial
        # displacement to the last non-intersecting fraction before exposing it.
        if self.crossings(x):
            step=x-old
            lo,hi=0.,1.
            for _ in range(9):
                mid=(lo+hi)*.5
                if self.crossings(old+mid*step):
                    hi=mid
                else:
                    lo=mid
            x[:]=old+lo*step


class PanelFoldContacts:
    """A fold may limit its own panel, without rolling back the entire sewn garment."""

    def __init__(self, group, inverse):
        self.inverse = inverse
        faces = np.asarray(group.triangles)
        self.parts = []
        for _, start, count in group.pieces:
            part = slice(start, start + count)
            local = faces[(faces[:, 0] >= start) & (faces[:, 0] < part.stop)] - start
            self.parts.append((part, FoldContact(tuple(map(tuple, local.tolist())), inverse[part])))

    def solve(self, x, old):
        for part, guard in self.parts:
            guard.inverse = self.inverse[part]
            guard.solve(x[part], old[part])


class Fold:
    """Compliant local pressing constraint with a moving frame on the receiving panel."""
    def __init__(self, dart, rest, inverse, sheet):
        self.a,self.b,self.c,self.p,self.q,self.outer = np.asarray(dart.rows, dtype=np.int32).T
        self.half = np.linalg.norm(rest[self.a]-rest[self.b], axis=1)[:,None] * .5
        self.sheet = sheet
        self.inverse = inverse
        self.cache = None
        self.direction = 1. if dart.receiving_a else -1.
        self.interior = dart.interior
        self.banks = dart.banks
        self.tip = int(self.p[0] if self.p[0] not in (self.a[-1],self.b[-1]) else self.q[0])
        outside,front = self.axes(rest)
        tangent = np.cross(outside,front)
        self.rest_basis = np.stack((outside,front,tangent),axis=1)
        self.rest_mouth = np.einsum('nij,nj->ni',self.rest_basis,rest[self.a]-rest[self.b])
        self.rest_crease = np.einsum('nij,nj->ni',self.rest_basis,rest[self.c]-.5*(rest[self.a]+rest[self.b]))
        self.bank_station = np.asarray([j for _,_,j in self.banks],dtype=int)
        offsets = np.asarray([np.asarray(w) @ rest[list(ns)] for ns,w,j in self.banks]).reshape(-1,3)
        self.rest_bank = np.einsum('nij,nj->ni',self.rest_basis[self.bank_station],offsets)
        mid=.5*(rest[self.a]+rest[self.b])
        self.axial=np.diff(np.vstack((rest[self.tip],mid)),axis=0)

    def prepare(self, dt):
        sheet = self.sheet
        key = (dt, id(sheet.anchor_cache[0]) if sheet is not None else None)
        if self.cache == key:
            return
        n = len(self.a)
        controls = [index for nodes,_,_ in self.interior for index in nodes]
        controls.extend(index for nodes,_,_ in self.banks for index in nodes)
        self.nodes = (np.unique(np.r_[self.tip,self.a,self.b,self.c,np.asarray(controls,dtype=int)]) if sheet is None
                      else np.arange(sheet.segment.start,sheet.segment.stop))
        a,b,c = np.searchsorted(self.nodes,[self.a,self.b,self.c])
        bank_start = 2*n+len(self.interior)
        axial_start=bank_start+len(self.banks)
        jac = np.zeros((axial_start+n,len(self.nodes)))
        rows = np.arange(n)
        jac[rows,a], jac[rows,b] = 1., -1.
        jac[rows+n,c], jac[rows+n,a], jac[rows+n,b] = 1., -.5, -.5
        for i,(nodes,weights,_) in enumerate(self.interior):
            np.add.at(jac[2*n+i],np.searchsorted(self.nodes,nodes),weights)
        for i,(nodes,weights,_) in enumerate(self.banks):
            np.add.at(jac[bank_start+i],np.searchsorted(self.nodes,nodes),weights)
        jac[axial_start+rows,a]=.5
        jac[axial_start+rows,b]=.5
        jac[axial_start,np.searchsorted(self.nodes,self.tip)]-=1.
        jac[axial_start+rows[1:],a[:-1]]-=.5
        jac[axial_start+rows[1:],b[:-1]]-=.5
        self.jac=jac
        self.ply_lift = np.asarray([lift for _,_,lift in self.interior])[:,None]
        # Only the sewing legs, crease and nearby plies receive press impulses.
        # The surrounding material transfers them during its own strain solve.
        response = _press_response(self.inverse[self.nodes], jac, sheet)
        schur = jac @ response
        # Compliance is relative to the free material response, including its real anchors.
        compliance = np.maximum(np.diag(schur),1e-15)*np.r_[np.repeat((.015,.12),n),np.full(len(self.interior),.10),
                                                               np.full(len(self.banks),.20),np.full(n,.15)]
        self.compliance=compliance
        self.metric = np.linalg.inv(schur+np.diag(compliance))
        self.response = response @ self.metric
        self.cache = key

    def axes(self, x):
        edge = _unit(x[self.q]-x[self.p])
        outside = x[self.outer]-x[self.a if self.direction==1. else self.b]
        outside = _unit(outside-edge*np.sum(outside*edge, axis=1, keepdims=True))
        return outside, _unit(np.cross(edge, outside))

    def prepare_fold(self, draw, thickness):
        outside,front=self.rest_basis[:,0],self.rest_basis[:,1]
        # The available folded depth follows the stitch draw. Bow behind the cloth first,
        # then rotate towards the selected receiving panel, leaving room for its thickness.
        phase = draw/max(.040,4.*float(self.half.max()))
        close = min(1.,phase)
        press = min(1.,max(0.,phase-1.))
        arc = close*np.pi/2
        depth = self.half*np.sin(arc)
        tilt = press*np.arccos(min(1.,thickness*1.4/float(self.half.max())))
        along,lift = depth*np.sin(tilt),depth*np.cos(tilt)
        basis=self.rest_basis
        crease = np.einsum('ni,nij->nj',self.rest_crease,basis)*np.cos(arc)+outside*along-front*lift
        clearance = .00065*self.half/float(self.half.max())
        separation = outside*np.cos(tilt)+front*np.sin(tilt)
        sew = np.einsum('ni,nij->nj',self.rest_mouth,basis)*np.cos(arc)+self.direction*separation*clearance*close
        ply = self.ply_lift*separation.mean(axis=0)*(.00035*close)
        bank = np.einsum('ni,nij->nj',self.rest_bank,basis[self.bank_station])
        self.template=np.concatenate((sew,crease,ply,bank,self.axial))
        self.fit=self.template.T @ self.metric

    def residual(self, observed, limit=.004):
        # Co-rotating local/global projection. All plies and both banks participate
        # in the rotation fit, so the pressing constraint cannot apply an external torque.
        u,_,vt=np.linalg.svd(self.fit@observed)
        if np.linalg.det(u@vt)<0:
            u[:,-1]*=-1.
        residual=self.template@(u@vt)-observed
        length = np.linalg.norm(residual,axis=1,keepdims=True)
        if self.sheet is None:
            residual *= np.minimum(1., .0036/np.maximum(length,1e-12))
        else:
            # Scale the entire co-rotating load together. Clipping ply rows
            # independently introduces an unbalanced moment about the seam.
            residual *= min(1., limit/max(length.max(),1e-12))
        return residual

    def solve(self, x):
        _apply_press(self,x,self.residual(self.jac@x[self.nodes]))


class FoldSet:
    """Apply all darts in one sheet simultaneously rather than undoing a neighbouring press."""
    def __init__(self,folds):
        self.folds=folds
        self.sheet=folds[0].sheet
        self.inverse=folds[0].inverse
        self.cache=None

    def prepare(self,dt):
        key=tuple(f.cache for f in self.folds)
        if key==self.cache:
            return
        self.nodes=np.unique(np.concatenate([f.nodes for f in self.folds]))
        count=sum(len(f.jac) for f in self.folds)
        jac=np.zeros((count,len(self.nodes)))
        self.rows=[]
        start=0
        for fold in self.folds:
            rows=slice(start,start+len(fold.jac))
            jac[rows,np.searchsorted(self.nodes,fold.nodes)]=fold.jac
            self.rows.append(rows)
            start=rows.stop
        response = _press_response(self.inverse[self.nodes], jac, self.sheet)
        self.compliance=np.concatenate([f.compliance for f in self.folds])
        gram=jac@response+np.diag(self.compliance)
        self.jac=jac
        self.response=np.linalg.solve(gram,response.T).T
        self.cache=key

    def solve(self,x):
        current=self.jac@x[self.nodes]
        # Shared plies and the connecting seam must be able to equilibrate as
        # simultaneous presses advance. Limit each coupled press to 1.2 mm.
        delta=np.concatenate([f.residual(current[rows], .0012) for f,rows in zip(self.folds,self.rows)])
        _apply_press(self,x,delta)

