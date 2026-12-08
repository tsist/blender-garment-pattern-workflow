import numpy as np
from . import numeric as sparse
from .numeric import splu
from .dynamic_conservative import ConservativeEnergy

class Dynamic(ConservativeEnergy):
    def __init__(self,sol):
        super().__init__(sol)
        self.K=self.A-sparse.diags(self.mass/self.dt**2)
        self.prediction=None
        self.systems={}
        self.handle=None
        self.accepted_trace=[]
    def prepare(self,x,v,dt):
        self.dt=dt
        self.prediction=x+dt*np.exp(-7.*dt)*v
        signature=(tuple(self.handle.support),tuple(self.handle.bary)) if self.handle is not None else None
        if getattr(self,'cached_grab_signature',None)!=signature:
            self.systems={key:value for key,value in self.systems.items() if key[1] is None}
            self.cached_grab_signature=signature
        key=(dt,signature)
        if key not in self.systems:
            a=self.K+sparse.diags(self.mass/dt**2)
            lu=splu(a.tocsc())
            if self.handle:
                g=np.zeros(self.n);g[self.handle.support]=self.handle.bary
                stiffness=9./float(g@lu.solve(g))
                row=sparse.csr_matrix(g.reshape(1,-1))
                a=a+stiffness*sparse.normal(row,np.ones(1))
                lu=splu(a.tocsc())
            else:stiffness=0.
            self.systems[key]=(a,lu,1./a.diagonal(),stiffness)
        self.A,self.lu,self.approx_inv,self.handle_stiffness=self.systems[key]
    def evaluate(self,x,gradient=False):
        data,force=super().evaluate(x,gradient)
        if self.handle is not None and self.prediction is not None:
            err=self.handle.position(x)-self.handle.target
            data['handle']=.5*self.handle_stiffness*float(err@err)
            data['total']+=data['handle']
            if gradient:
                force[self.handle.support]-=self.handle_stiffness*np.asarray(self.handle.bary)[:,None]*err
        if self.prediction is not None:
            dx=x-self.prediction
            data['inertia']=float(.5*self.mass@np.einsum('ij,ij->i',dx,dx)/self.dt**2)
            data['potential']=data['total']
            data['total']+=data['inertia']
            if gradient:force-=self.mass[:,None]*dx/self.dt**2
        return data,force
    def advance(self,x,v,dt,log,brush=None,depth=0):
        drive=v.copy()
        if brush and self.handle is None:brush.pull(x,drive,dt)
        self.prepare(x,drive,dt)
        oldcuts=self.contacts.copy()
        q,step=self.step(x)
        log.append(dict(dt=dt,depth=depth,**step))
        if step['alpha']==1.:
            self.accepted_trace.append(q.copy())
            return q,(q-x)/dt
        self.contacts=oldcuts
        if depth>=5:
            raise ValueError('完整时间增量最多细分32次后仍被拒绝')
        mid,halfv=self.advance(x,v,dt/2,log,brush,depth+1)
        return self.advance(mid,halfv,dt/2,log,brush,depth+1)

