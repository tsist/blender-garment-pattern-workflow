"""Unilateral compression limiting in the original two-dimensional material chart."""
import numpy as np
from . import numeric as sparse
from .hinge_tangent import HingeTangentDynamic

class AreaLimited(HingeTangentDynamic):
    def __init__(self,sol):
        super().__init__(sol)
        self.faces=np.concatenate([s.triangles+s.segment.start for s in sol.materials])
        self.rest_area = np.concatenate([sheet.rest_double_area for sheet in sol.materials])
        # Existing chart distortion is inherited without moving a material point.
        self.start_ratio=self.area_ratio(sol.x)
        self.threshold=.35
        self.floor=np.minimum(self.threshold,self.start_ratio*.995)
        self.cols=(self.faces[:,:,None]*3+np.arange(3)).reshape(-1,9)
        self.rs=np.broadcast_to(np.arange(len(self.faces))[:,None],self.cols.shape)
        self.shared_ends=[]
        first=0
        for block in sol.native_sewing:
            self.shared_ends.extend(first+i for i in block.shared_ends)
            first+=len(block.rest)
    def area_ratio(self,x):
        a,b,c=x[self.faces].transpose(1,0,2)
        return np.linalg.norm(np.cross(b-a,c-a),axis=1)/self.rest_area
    def geometric_data(self,x):
        a,b,c=x[self.faces].transpose(1,0,2)
        normal=np.cross(b-a,c-a);size=np.linalg.norm(normal,axis=1)
        normal/=np.maximum(size[:,None],1e-20)
        gb=np.cross(c-a,normal);gc=np.cross(normal,b-a)
        jac=np.stack((-gb-gc,gb,gc),axis=1)/self.rest_area[:,None,None]
        return size/self.rest_area,jac
    def skin_rows(self,x):
        G,h=super().skin_rows(x)
        ratio,jac=self.geometric_data(x)
        # For a pre-compressed triangle, only unloading is allowed near its transfer shape.
        # Give the finite anticompression constraint a small inward solve reserve;
        # the independent swept lower bound and the actual floor are unchanged.
        target=np.minimum(self.threshold+.01,self.floor*1.01)
        norm=np.maximum(np.linalg.norm(jac.reshape(-1,9),axis=1),1e-15)
        J=sparse.csr_matrix(((jac/norm[:,None,None]).ravel(),(self.rs.ravel(),self.cols.ravel())),shape=(len(jac),3*self.n))
        G=sparse.vstack((G,J),format='csr')
        h=np.r_[h,(target-ratio)/norm]
        if not self.shared_ends or not np.array_equal(self.sol.x,self.x0):
            return G,h
        # On transfer, a folded shared endpoint must continue drawing its
        # original thread while the same QP resolves cloth and chart contact.
        touching=np.zeros(self.n,dtype=bool)
        touching[self.faces[ratio<=target+1e-6].ravel()]=True
        gap=self.J@x
        lengths=np.linalg.norm(gap,axis=1)
        rows=[];cols=[];values=[];bounds=[]
        for i in self.shared_ends:
            start,end=self.J.pointer[i:i+2]
            nodes=self.J.c[start:end];weights=self.J.v[start:end]
            if lengths[i]<=self.targets[i] or not np.any(touching[nodes[np.abs(weights)>1e-6]]):
                continue
            dofs=(3*nodes[:,None]+np.arange(3)).ravel()
            rows.extend([len(bounds)]*len(dofs))
            cols.extend(dofs)
            values.extend((-weights[:,None]*gap[i]/lengths[i]).ravel())
            bounds.append(min(lengths[i]-self.targets[i],.182*self.dt))
        if not bounds:return G,h
        constraint=sparse.csr_matrix((values,(rows,cols)),shape=(len(bounds),3*self.n))
        return sparse.vstack((G,constraint),format='csr'),np.r_[h,bounds]
    def minimum_area(self,x,q,collect=False):
        a,b,c=x[self.faces].transpose(1,0,2);u=b-a;v=c-a
        a,b,c=(q-x)[self.faces].transpose(1,0,2);du=b-a;dv=c-a
        ax=np.cross(u,v)/self.rest_area[:,None]
        bx=(np.cross(du,v)+np.cross(u,dv))/self.rest_area[:,None]
        cx=np.cross(du,dv)/self.rest_area[:,None]
        n=ax/np.maximum(np.linalg.norm(ax,axis=1)[:,None],1e-20)
        projb=np.einsum('ij,ij->i',bx,n);projc=np.einsum('ij,ij->i',cx,n)
        tv=np.clip(-projb/np.where(np.abs(projc)>1e-20,2*projc,1),0,1)
        lower=np.linalg.norm(ax,axis=1)+np.minimum.reduce((np.zeros(len(ax)),projb+projc,projb*tv+projc*tv*tv))
        suspect=np.flatnonzero(lower<self.floor-1e-9)
        issues=[]
        for i in suspect:
            A,B,C=ax[i],bx[i],cx[i]
            roots=np.roots([2*C@C,3*B@C,B@B+2*A@C,A@B])
            t=np.r_[0.,1.,roots.real[(abs(roots.imag)<1e-9)&(roots.real>0)&(roots.real<1)]]
            area=np.linalg.norm(A+t[:,None]*B+t[:,None]**2*C,axis=1)
            j=np.argmin(area)
            if area[j]<self.floor[i]-1e-8:
                issues.append((i,float(t[j]),float(area[j])))
                if not collect:return issues[0]
        return issues if collect else None
    def safe(self,x,q,baseline):
        issue=self.minimum_area(x,q)
        if issue is not None:
            i,t,a=issue
            return False,f'material area {i} {a:.8g} < {self.floor[i]:.8g} at {t:.6f}'
        return super().safe(x,q,baseline)
    def event_rows(self,x,q):
        events=super().event_rows(x,q)
        for i,t,_ in self.minimum_area(x,q,collect=True):
            if not getattr(self,'incoming_area_witness',False):
                if t<=1e-8:continue
                at=x+t*(q-x);ratio,jac=self.geometric_data(at)
                g=jac[i].ravel();indices=self.cols[i]
                bound=float(q.ravel()[indices]@g+(self.floor[i]-ratio[i]+.0001)/t)
                events[('area',int(i),tuple(np.round(g,3)))]=(indices,g,bound,t)
                continue
            face=self.faces[i]
            rest=x[face]
            motion=q[face]-rest
            # Use the approaching branch. At an interior minimum, the area
            # gradient is perpendicular to the incoming displacement, and its
            # plane can exclude even the safe, unmoved parent configuration.
            lo,hi=0.,t
            required=self.floor[i]*self.rest_area[i]
            for _ in range(24):
                mid=.5*(lo+hi)
                a,b,c=rest+mid*motion
                if np.linalg.norm(np.cross(b-a,c-a))<required:hi=mid
                else:lo=mid
            a,b,c=rest+lo*motion
            normal=np.cross(b-a,c-a)
            normal/=np.linalg.norm(normal)
            gb=np.cross(c-a,normal)
            gc=np.cross(normal,b-a)
            g=np.concatenate((-gb-gc,gb,gc))
            magnitude=np.linalg.norm(g)
            g/=magnitude
            indices=self.cols[i]
            # Keep the original 0.0001 area-ratio solve reserve, expressed in
            # meters along this unit row. The previous pose must stay feasible.
            reserve=.0001*self.rest_area[i]/magnitude
            bound=float(rest.ravel()@g+min(0.,lo*(motion.ravel()@g)+reserve))
            events[('area',int(i),tuple(np.round(g,6)))]=(indices,g,bound,lo)
        return events

    def step(self,x):
        contacts=self.contacts.copy()
        reactions=self.lambda_s.copy()
        linearization = self._linearize(x)
        proposals = {}
        q,step=self._step_at(x, linearization, proposals)
        if step['alpha']==1. or not step['lines'][0][1].startswith('material area'):
            return q,step
        previous_contacts=self.contacts
        previous_reactions=self.lambda_s.copy()
        self.contacts=contacts
        self.lambda_s[:]=reactions
        self.incoming_area_witness=True
        try:
            alternative,attempt=self._step_at(x, linearization, proposals)
        finally:
            self.incoming_area_witness=False
        if attempt['alpha']==1.:
            attempt['recovered_area']=step['lines'][0][1]
            return alternative,attempt
        self.contacts=previous_contacts
        self.lambda_s[:]=previous_reactions
        return q,step
