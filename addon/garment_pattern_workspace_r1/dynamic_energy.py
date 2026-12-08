"""Incremental sparse material/seam solve with unilateral contact duals and a collision-aware energy line search."""
import numpy as np
from . import numeric as sparse

from .numeric import splu
from garment_pattern_workspace_r1.avatar_surface import ContactError

class Energy:
    def __init__(self,sol):
        self.sol=sol;self.x0=sol.x.copy();self.n=len(sol.x);self.ref=sol.material_reference_area
        for s in sol.materials:
            s.bind_anchors(None,1/96)
            assert len(s.free)==s.count
        self.mass=np.concatenate([s.mass for s in sol.materials])*self.ref
        self.dt=1/24
        self.J=self._seam_matrix()
        self.W=[];self.targets=[]
        for b,t in zip(sol.native_sewing,sol.thread_lengths):
            b.prepare(1/96,None)
            self.W.extend(1./(.015*(1/96)**2*b.scale[:,0]**2))
            self.targets.extend(t)
        self.W=np.array(self.W)*self.ref
        self.targets=np.array(self.targets)
        self.lambda_s=np.zeros((len(self.W),3))
        self.weights=[]
        for s in sol.materials:
            self.weights.append(s.physical_weights(self.ref))
        mats=[]
        for s in sol.materials:
            r,c,v=s._stiffness_entries()
            mats.append(sparse.coo_matrix((v*self.ref,(r,c)),shape=(s.count,s.count)))
        A=sparse.block_diag(mats,format='csr')+sparse.diags(self.mass/self.dt**2)+sparse.normal(self.J,self.W)
        self.A=A
        self.lu=splu(A.tocsc());self.approx_inv=1/A.diagonal()
        self.cross=sol._effective_crossing()
        self.contacts={}
    def _seam_matrix(self):
        rows=[];cols=[];v=[];n=0
        for block in self.sol.native_sewing:
            i,j=np.nonzero(block.jac)
            rows.extend(i+n);cols.extend(block.nodes[j]);v.extend(block.jac[i,j]);n+=len(block.rest)
        return sparse.csr_matrix((v,(rows,cols)),shape=(n,self.n))
    def evaluate(self,x,gradient=False):
        strain=0.;force=np.zeros_like(x)
        for s,w in zip(self.sol.materials,self.weights):
            local=x[s.segment]
            errors=s._targets(local,s._project(local))
            strain+=.5*float(w@np.einsum('ij,ij->i',errors,errors))
            if gradient:force[s.segment]=self.ref*s._transpose(errors)
        j=self.J@x
        excess=np.maximum(np.linalg.norm(j,axis=1)-self.targets,0.)
        seam=.5*float(self.W@(excess**2))
        gravity=float(9.81*(self.mass@(x[:,2]-self.x0[:,2])))
        energy=dict(material=strain,seam=seam,gravity_relative=gravity,total=strain+seam+gravity,
                    worst_native_gap_mm=1000*float(np.linalg.norm(j,axis=1).max(initial=0.)))
        if gradient:
            # Augmented Lagrangian drives the fully closed banks to the same material location.
            force[:,2]-=9.81*self.mass
            force-=self.J.T@(self.W[:,None]*j+self.lambda_s)
        return energy,force
    def skin_rows(self,x):
        if getattr(self,"motion_interval",None) is not None:return self.motion_interval.vertex_rows(x)
        if self.sol.avatar is None:return sparse.empty_rows(3*self.n), np.empty(0)
        surface=self.sol.avatar.surface;ids=[];ns=[];limits=[]
        for i,p in enumerate(x):
            site,poly_n,_,dist=surface._bvh.find_nearest(p-surface.origin,.015)
            if site is None:continue
            delta=p-(np.asarray(site)+surface.origin)
            normal=delta/max(np.linalg.norm(delta),1e-16) if dist>1e-8 else np.asarray(poly_n)
            # Never demand a discontinuous change from an already accepted sub-clearance configuration.
            ids.append(i);ns.append(normal);limits.append(min(0.,surface.clearance-dist))
        ids=np.asarray(ids,dtype=int);ns=np.asarray(ns)
        G=sparse.csr_matrix((ns.ravel(),(np.repeat(np.arange(len(ids)),3),(ids[:,None]*3+np.arange(3)).ravel())),shape=(len(ids),3*self.n))
        return G,np.array(limits)
    def event_rows(self,x,q):
        ev,_=self.cross._contacts(x,q)
        result={}
        for features in ev:
            ids,coeff,normals,times=features[:4]
            for nodes,weights,n,t in zip(ids,coeff,normals,times):
                gap=float((weights@x[nodes])@n)
                projected=float((weights@q[nodes])@n)
                if projected>=min(gap,1e-6)-1e-10:continue
                j=np.argsort(nodes);nodes=nodes[j];weights=weights[j]
                # Orientation is kept; reverse support ordering describes the same inequality.
                indices=(nodes[:,None]*3+np.arange(3)).ravel();value=(weights[:,None]*n).ravel()
                key=(tuple(nodes.tolist()),tuple(np.round(value,4)))
                result[key]=(indices,value,float(min(1e-6,gap)),float(t))
        return result
    def dual_solve(self,rhs,G,h):
        return sparse.contact_solve(self,rhs,G,h)
    def safe(self,x,q,baseline):
        try:
            if getattr(self,"motion_interval",None) is not None:self.motion_interval.verify(q,x)
            elif self.sol.avatar is not None:self.sol.avatar.verify(q,x)
        except ContactError as exc:return False,f'avatar {exc.piece_id} @ {exc.world}: '+str(exc)
        added=self.cross.intersection_keys(q)-baseline
        if added:
            pair=min(added)
            who=[str(self.sol.avatar.owners[int(pair[i])]) for i in (0,3)]
            return False,f'cloth endpoint {who}: {tuple(map(int,pair))}'
        if self.event_rows(x,q):return False,'cloth sweep'
        return True,'ok'
    def step(self,x):
        return self._step_at(x, self._linearize(x))

    def _linearize(self, x):
        before, force = self.evaluate(x, gradient=True)
        G, h = self.skin_rows(x)
        return before, force, G, h, self.cross.intersection_keys(x)

    def _step_at(self, x, linearization, proposals=None):
        before, force, G, h, baseline = linearization
        events = dict(self.contacts)
        log=dict(original=before,skin_rows=len(h),baseline_contact_pairs=len(baseline),cuts=[],lines=[])
        for sweep in range(4):
            if events:
                ids=[];vals=[];rs=[];lim=[]
                for j,(ind,v,bound,_) in enumerate(events.values()):
                    ids.extend(ind);vals.extend(v);rs.extend([j]*len(ind));lim.append(bound-float(x.ravel()[ind]@v))
                C=sparse.csr_matrix((vals,(rs,ids)),shape=(len(lim),3*self.n))
                B=sparse.vstack([G,C],format='csr');bounds=np.r_[h,lim]
            else:B,bounds=G,h
            if proposals is None:
                delta,diag=self.dual_solve(force,B,bounds)
            else:
                # Both witness policies start from the same pose, load and tangent.
                # Only the added rows can change. Include row order, coefficients
                # and bounds so an updated witness always gets a fresh solve.
                key = (C.shape, C.r.tobytes(), C.c.tobytes(), C.v.tobytes(),
                       bounds[len(h):].tobytes()) if events else ()
                if key in proposals:
                    delta, original, self.last_audit = proposals[key]
                    diag = dict(original, reused_proposal=True, seconds=0.)
                else:
                    delta,diag=self.dual_solve(force,B,bounds)
                    proposals[key] = delta, diag, self.last_audit
            added=self.event_rows(x,x+delta)
            fresh={key:a for key,a in added.items() if key not in events}
            log['cuts'].append(dict(new=len(fresh),existing=len(events),**diag))
            if not fresh or sweep==3:break
            events.update(fresh)
        self.contacts={}
        for i in range(19):
            alpha=2.**(-i);q=x+alpha*delta;energy,_=self.evaluate(q)
            driven = getattr(self,'motion_interval',None) is not None and self.motion_interval.driven
            if not driven and energy['total']>=before['total']-1e-12:
                log['lines'].append([alpha,'energy']);continue
            good,why=self.safe(x,q,baseline)
            log['lines'].append([alpha,why])
            if good:
                j=self.J@q
                self.lambda_s+=alpha*self.W[:,None]*j
                # Keep witnesses only while there is contact and the next move would load them.
                self.contacts={key:a for key,a in events.items() if abs(float(q.ravel()[a[0]]@a[1])-a[2])<1e-5}
                log.update(alpha=alpha,after=energy,full_step_mm=float(1000*np.linalg.norm(delta,axis=1).max()),
                           step_mm=float(1000*np.linalg.norm(q-x,axis=1).max()))
                return q,log
        log.update(after=before,alpha=0.,full_step_mm=float(1000*np.linalg.norm(delta,axis=1).max()),step_mm=0.)
        return x,log
