"""Short-range material contacts between independently integrated panels."""
from dataclasses import dataclass
from itertools import combinations
from types import SimpleNamespace

import numpy as np

from .cloth_crossing import ClothCrossing, _constrain
from .contact_accel import unique_contact_rows
from .avatar_surface import ContactError
from .seam_assembly import AssemblyError
from .seam_solver import Group

_SKIN = .0012
_EPS = 1e-9


@dataclass(frozen=True)
class Panel:
    pid: str
    obj: object
    start: int
    count: int
    faces: object

    @property
    def segment(self):
        return slice(self.start, self.start + self.count)


def _normal(tri):
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    return n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-20)


def _vf_rows(old, x, ids, direction, skin, capture):
    if not len(ids):
        return ()
    ids = unique_contact_rows(ids,len(old))
    v,a,b,c=x[ids].transpose(1,0,2)
    u=b-a;w=c-a;d=v-a
    n=np.cross(u,w);den=np.einsum('ij,ij->i',n,n)
    active=den>1e-24
    h=np.einsum('ij,ij->i',np.cross(d,w),n)/np.maximum(den,1e-24)
    k=np.einsum('ij,ij->i',np.cross(u,d),n)/np.maximum(den,1e-24)
    active &= (h>=-1e-7)&(k>=-1e-7)&(h+k<=1.+1e-7)
    if not np.any(active):
        return ()
    fit=np.flatnonzero(active)
    ids=ids[fit]
    n=n[fit]/np.sqrt(den[fit])[:,None]
    coeff=np.column_stack((np.ones(len(fit)),h[fit]+k[fit]-1.,-h[fit],-k[fit]))
    old_n=_normal(old[ids[:,1:]])
    prior=np.einsum('ij,ij->i',np.einsum('ij,ijk->ik',coeff,old[ids]),old_n)
    gap=np.einsum('ij,ij->i',np.einsum('ij,ijk->ik',coeff,x[ids]),n)
    side=np.sign(prior) if direction is None else direction(ids,old_n)
    valid=(side!=0)&(abs(prior)<=capture)&(gap*side<skin-1e-9)
    rows=np.flatnonzero(valid)
    if not len(rows):
        return ()
    # Pick the nearest finite support for each material vertex. A highly folded
    # panel can offer another, farther, oppositely oriented face at the same point.
    order=rows[np.lexsort((abs(prior[rows]),ids[rows,0]))]
    _,first=np.unique(ids[order,0],return_index=True)
    rows=order[first]
    return ids[rows],coeff[rows],n[rows]*side[rows,None]


def _project_rows(x,ids,coeff,n,weights,pins,skin,cap):
    gap=np.einsum('ij,ij->i',np.einsum('ij,ijk->ik',coeff,x[ids]),n)
    rhs=np.clip(skin-gap,0.,cap)
    mass=weights[ids]
    denom=np.sum(mass*coeff*coeff,axis=1)
    active=(rhs>1e-10)&(denom>1e-14)
    if not np.any(active):
        return
    ids,coeff,n,rhs,denom,mass=(v[active] for v in (ids,coeff,n,rhs,denom,mass))
    pinned=np.zeros(len(x),dtype=bool)
    for cluster in getattr(pins,'clusters',()):
        pinned[cluster.indices]=True
    subset=pinned[ids].any(axis=1)
    for j in np.flatnonzero(subset):
        val=float((coeff[j]@x[ids[j]])@n[j])
        _constrain(x,ids[j],coeff[j],n[j],min(skin,val+cap),weights,pins)
    if np.all(subset):
        return
    ids,coeff,n,rhs,denom,mass=(v[~subset] for v in (ids,coeff,n,rhs,denom,mass))
    incident=np.bincount(ids[(mass>0)&(np.abs(coeff)>1e-7)],minlength=len(x))
    degree=np.maximum(1,np.where((mass>0)&(np.abs(coeff)>1e-7),incident[ids],0).max(axis=1))
    impulse=n*(rhs/denom/degree)[:,None]
    np.add.at(x,ids.ravel(),(mass[:,:,None]*coeff[:,:,None]*impulse[:,None,:]).reshape(-1,3))


class Pair:
    def __init__(self,a,b,initial):
        self.a,self.b=a,b
        faces=np.concatenate((a.faces,b.faces+a.count))
        group=Group(((a.pid,0,a.count),(b.pid,a.count,b.count)),(),tuple(map(tuple,faces.tolist())),())
        self.cross=ClothCrossing(group)
        self.faces=faces
        # One material triangle pair can be rejected without suppressing contact
        # over the rest of either garment or seam group.
        self.capture=max(.006,min(.025,1.5*np.mean(np.linalg.norm(initial[faces[:,1]]-initial[faces[:,0]],axis=1))))

    def ambiguities(self,old,faces):
        hits=self.cross._pierced_faces(old,faces)
        mask=np.zeros(len(old),dtype=bool)
        if len(hits):
            mask[hits.ravel()]=True
        return mask

    def limit_new(self,old,x,pins):
        """Preserve clean finite support without locking all panels in an inherited tangle."""
        final=self.cross.intersection_keys(x)
        if not final:
            return False
        test=self.cross.bounded_intersections(old,x)
        existing=test(old)
        unresolved=np.zeros(len(x),dtype=bool)
        if existing:
            unresolved[np.unique(list(existing))]=True
        def new(keys):
            return [k for k in keys-existing if not (np.any(unresolved[list(k[:3])]) and np.any(unresolved[list(k[3:])]))]
        added=new(final)
        if not added:
            return False
        desired=x.copy();limited=np.empty(0,dtype=np.intp)
        while added:
            nodes=np.union1d(limited,np.unique(added))
            for cluster in pins.clusters:
                if np.intersect1d(nodes,cluster.indices).size:nodes=np.union1d(nodes,cluster.indices)
            if len(nodes)==len(limited):
                raise ValueError('跨片接触区无法取回先前可信位形。')
            limited=nodes;delta=desired[nodes]-old[nodes]
            for t in (.5,.25,.125,0.):
                x[nodes]=old[nodes]+t*delta
                added=new(test(x))
                if not added:return True

    def directions(self,ids,old_n,body,sign,old):
        if body is None:
            return np.full(len(ids),sign)
        centers=old[ids[:,1:]].mean(axis=1)
        # Reuse the body envelope orientation over nearby material triangles.
        out=np.empty(len(ids))
        for i,center in enumerate(centers):
            local=center-body.origin
            point,normal,face,_=body._bvh.find_nearest(local)
            direction=local-np.asarray(point)
            if np.linalg.norm(direction)<1e-8:direction=np.asarray(normal)
            out[i]=sign*(1. if direction@old_n[i]>=0. else -1.)
        return out

    def proposal(self,old,x,weights,pins,ranks,body,dt):
        a,b=self.a,self.b
        sign=(ranks.get(a.pid,0)>ranks.get(b.pid,0))-(ranks.get(a.pid,0)<ranks.get(b.pid,0))
        margin=self.capture if sign else _SKIN
        lo=np.minimum(old,x)-margin*.51;hi=np.maximum(old,x)+margin*.51
        pairs=self.cross._pairs(lo,hi)
        if not len(pairs):
            return False
        forward=self.faces[pairs[:,0]]; backward=self.faces[pairs[:,1]]
        ambiguous=self.ambiguities(old,self.faces[pairs])
        if not sign and np.any(ambiguous):
            # Old intersections possess no trustworthy sidedness. Let that exact
            # patch untangle while protecting adjacent clean material.
            good=~(ambiguous[forward].any(axis=1)&ambiguous[backward].any(axis=1))
            forward,backward=forward[good],backward[good]
        if not len(forward):
            return False
        vf=[]
        for first,support,side in ((forward,backward,sign),(backward,forward,-sign)):
            ids=np.column_stack((first.ravel(),np.repeat(support,3,axis=0)))
            orient=(lambda i,n,s=side:self.directions(i,n,body,s,old)) if sign else None
            batch=_vf_rows(old,x,ids,orient,_SKIN,self.capture)
            if batch:vf.append(batch)
        before=x.copy()
        if vf:
            ids,coeff,n=(np.concatenate(batch) for batch in zip(*vf))
            # Correct only the existing local discrepancy. Ordered preparation
            # moves at finite speed even when the two surfaces start reversed.
            cap=(.24*dt if sign else max(.003,.65*dt))
            for _ in range(2):
                _project_rows(x,ids,coeff,n,weights,pins,_SKIN,cap*.5)
        # Preserve actual swept edge/edge and oblique vertex impacts outside the
        # projected support, including complete crossings between two samples.
        events,_=self.cross._contacts(old,x)
        if events:
            ids,coef,n,times=(np.concatenate(q) for q in zip(*events))
            left=ids<a.count
            ambiguous_event=(ambiguous[ids]&left).any(axis=1)&(ambiguous[ids]&~left).any(axis=1)
            if sign:
                # An ordered patch is allowed to leave an inherited reversed
                # contact. A neutral CCD impulse would pull it back inside.
                normals=_normal(old[self.faces])
                vertex_n=np.zeros_like(old)
                for corner in range(3):np.add.at(vertex_n,self.faces[:,corner],normals)
                outward=vertex_n[ids].mean(axis=1)
                direction=np.sum(coef*left,axis=1)*sign
                wrong=direction*np.einsum('ij,ij->i',n,outward)<0.
                ambiguous_event|=wrong
            keep=~ambiguous_event
            ids,coef,n,times=ids[keep],coef[keep],n[keep],times[keep]
            for i in np.argsort(times,kind='stable'):
                _constrain(x,ids[i],coef[i],n[i],1e-6,weights,pins)
        return bool(np.any(x!=before))


class Contacts:
    def __init__(self,run):
        self.panels=[Panel(pid,obj,start,count,np.asarray(run.surfaces[pid][1],dtype=np.int32))
                     for obj,g in run.groups for pid,start,count in g.pieces]
        self.pairs={}
        self.last={}

    def candidates(self,run,old,future,reach):
        boxes={}
        for p in self.panels:
            if p.obj not in old:continue
            a,b=old[p.obj][p.segment],future[p.obj][p.segment]
            boxes[p.pid]=(np.minimum(a.min(axis=0),b.min(axis=0)),np.maximum(a.max(axis=0),b.max(axis=0)))
        ranks=run.layer_levels if run.layer_enabled else {}
        for a,b in combinations(self.panels,2):
            if a.pid not in boxes or b.pid not in boxes:continue
            ordered=ranks.get(a.pid,0)!=ranks.get(b.pid,0)
            if a.obj==b.obj and not ordered:continue
            if a.pid in run.frozen and b.pid in run.frozen:
                continue
            lo,hi=boxes[a.pid]; lo2,hi2=boxes[b.pid]
            margin=(.025 if ordered else _SKIN)+reach
            if np.all(hi+margin>=lo2) and np.all(hi2+margin>=lo):
                yield a,b

    def pair(self,a,b,old):
        k=a.pid,b.pid
        pair=self.pairs.get(k)
        if pair is None:
            pair=self.pairs[k]=Pair(a,b,np.vstack((old[a.obj][a.segment],old[b.obj][b.segment])))
        return pair

    def apply(self,run,old,future,dt,*,limit=False,involving=None,witnesses=None):
        ranks=run.layer_levels if run.layer_enabled else {}
        body=run.avatar.surface if run.avatar else None
        active=set()
        for a,b in self.candidates(run,old,future,0.):
            if involving is not None and a.obj not in involving and b.obj not in involving:
                continue
            pair=self.pair(a,b,old)
            initial=np.vstack((old[a.obj][a.segment],old[b.obj][b.segment]))
            points=np.vstack((future[a.obj][a.segment],future[b.obj][b.segment]))
            initial_proposal=points.copy()
            weights=[];clusters=[]
            for p,offset in ((a,0),(b,a.count)):
                solver=run.solvers[p.obj]
                inv=getattr(solver,'contact_inverse',None)
                weights.append(inv[p.segment] if inv is not None else np.ones(p.count))
                for cl in getattr(getattr(solver,'pins',None),'clusters',()):
                    if p.start<=cl.indices[0]<p.start+p.count:
                        clusters.append(SimpleNamespace(indices=cl.indices+offset-p.start,basis=cl.basis,scale=cl.scale))
            pins=SimpleNamespace(clusters=clusters)
            change=(pair.limit_new(initial,points,pins) if limit else
                    pair.proposal(initial,points,np.concatenate(weights),pins,ranks,body,dt))
            if change:
                if witnesses is not None:
                    witnesses.update((a.obj,b.obj))
                changed=points-initial_proposal
                for p,offset in ((a,0),(b,a.count)):
                    if np.any(changed[offset:offset+p.count]):
                        active.add(p.obj)
                        future[p.obj][p.segment]+=changed[offset:offset+p.count]
        return active

    def components(self,run,fps,native_future):
        old={obj:s.x for obj,s in run.solvers.items()}
        future={obj:native_future[obj] if obj in native_future else s.x+s.velocity/fps
                for obj,s in run.solvers.items()}
        pairs=tuple(self.candidates(run,old,future,.035))
        components=[]
        for a,b in pairs:
            joined={a.obj,b.obj}
            for prior in tuple(components):
                if joined & prior:
                    joined.update(prior)
                    components.remove(prior)
            components.append(joined)
        coupled=set().union(*components) if components else set()
        ordered = [([obj for obj in run.solvers if obj in comp], True) for comp in components]
        ordered.extend(([obj],False) for obj in run.solvers if obj not in coupled)
        return ordered

    def advance_component(self,run,groups,coupled,fps,steps,native_future,promote):
        if not coupled:
            obj, = groups
            if obj not in native_future:
                run.solvers[obj].advance(fps,steps[obj],reconcile_contacts=steps[obj]==16)
            return set()
        starts={o:run.solvers[o].checkpoint() for o in groups}
        total=max(steps[o] for o in groups)
        dt=1./(fps*total)
        for attempt in range(len(groups)+1):
            for obj in groups:
                if obj not in native_future:
                    run.solvers[obj].restore(starts[obj])
            changed=set()
            needed=set()
            for tick in range(total):
                prev={};trial={};proposed={}
                for obj in groups:
                    s=run.solvers[obj]
                    if obj in native_future:
                        travel=native_future[obj]-s.x
                        prev[obj]=s.x+(tick/total)*travel
                        trial[obj]=s.x+((tick+1)/total)*travel
                    else:
                        prev[obj]=s.x
                        s.advance(fps*total,1,reconcile_contacts=total==16,coupled_contact=True)
                        trial[obj]=s.x
                    proposed[obj]=trial[obj].copy()
                affected=self.apply(run,prev,trial,dt)
                needed=affected & native_future.keys()
                if needed:break
                for obj in affected:
                    run.solvers[obj].protect_external_step(prev[obj],proposed[obj],dt)
                limit_pass = 0
                while True:
                    prior={o:trial[o].copy() for o in groups}
                    limited=self.apply(run,prev,trial,dt,limit=True)
                    needed=limited & native_future.keys()
                    if needed or not limited:break
                    for obj in limited:
                        s=run.solvers[obj]
                        if limit_pass >= 4:
                            nodes = np.flatnonzero(np.any(trial[obj] != prior[obj], axis=1))
                            for cluster in getattr(s.pins, 'clusters', ()):
                                if np.intersect1d(nodes, cluster.indices).size:
                                    nodes = np.union1d(nodes, cluster.indices)
                            trial[obj][nodes] = prev[obj][nodes]
                        s.verify_joint_contacts(trial[obj],prev[obj],s.pins,0.)
                        s.velocity+=(trial[obj]-prior[obj])/dt
                        if s.pins and s.pins.rows:s.pins.project_velocity(s.velocity)
                        s.velocity[s.fixed]=0.
                    affected.update(limited)
                    limit_pass += 1
                    if limit_pass > 5 + sum(len(trial[o]) for o in groups):
                        raise ValueError('交叠材料区无法同时通过层间与人体校验。')
                if needed:break
                changed.update(affected)
            if needed:
                # Replay the frame from the last published native mesh and
                # its measured velocity, not from interpolated probe points.
                for obj in needed:
                    promote(obj)
                    starts[obj]=run.solvers[obj].checkpoint()
                    native_future.pop(obj)
                continue
            independent = {}
            for obj in groups:
                if obj not in native_future and obj not in changed and steps[obj]!=total:
                    s=run.solvers[obj]
                    independent[obj] = s.checkpoint()
                    s.restore(starts[obj])
                    try:
                        s.advance(fps,steps[obj],reconcile_contacts=steps[obj]==16)
                    except (ContactError,AssemblyError):
                        s.restore(independent.pop(obj))
            while independent:
                old = {obj:starts[obj][0] for obj in groups}
                proposed = {obj:(native_future[obj] if obj in native_future else run.solvers[obj].x).copy()
                            for obj in groups}
                witnesses = set()
                self.apply(run,old,proposed,1./fps,involving=independent,witnesses=witnesses)
                self.apply(run,old,proposed,1./fps,limit=True,involving=independent,witnesses=witnesses)
                conflicting = independent.keys() & witnesses
                if not conflicting:
                    break
                for obj in conflicting:
                    run.solvers[obj].restore(independent.pop(obj))
            return changed
