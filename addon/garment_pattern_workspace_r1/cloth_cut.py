"""Protect the actual colliding material-face pair using its incoming finite separating axis."""
import numpy as np
from .body_cut import SweptBodyDynamic

class SweptMaterialDynamic(SweptBodyDynamic):
    def event_rows(self,x,q):
        events=super().event_rows(x,q)
        bad=self.cross.intersection_keys(q)-self.cross.intersection_keys(x)
        for pair in bad:
            a,b=np.asarray(pair).reshape(2,3)
            pa,pb=x[a],x[b]
            ea=np.roll(pa,-1,axis=0)-pa;eb=np.roll(pb,-1,axis=0)-pb
            na=np.cross(ea[0],ea[1]);nb=np.cross(eb[0],eb[1])
            axes=np.vstack((na,nb,np.cross(ea[:,None,:],eb[None,:,:]).reshape(-1,3),np.cross(ea,na),np.cross(eb,nb)))
            norm=np.linalg.norm(axes,axis=1);axes=axes[norm>1e-14]/norm[norm>1e-14,None]
            axes=np.vstack((axes,-axes))
            gap=(pa@axes.T).min(axis=0)-(pb@axes.T).max(axis=0)
            k=int(np.argmax(gap));n=axes[k]
            if gap[k]<-1e-6:continue
            bound=min(float(gap[k]),.00005)
            added=0
            for i in a:
                for j in b:
                    if (q[i]-q[j])@n>=bound-1e-10:continue
                    nodes=np.array([i,j]);ind=(nodes[:,None]*3+np.arange(3)).ravel()
                    vals=np.r_[n,-n];key=('cloth-sat',int(i),int(j),tuple(np.round(n,5)))
                    events[key]=(ind,vals,bound,1.)
                    added+=1
            if not hasattr(self,'material_witnesses'):self.material_witnesses=[]
            self.material_witnesses.append(dict(owners=[str(self.sol.avatar.owners[a[0]]),str(self.sol.avatar.owners[b[0]])],
                                                faces=[a.tolist(),b.tolist()],normal=n.tolist(),incoming_gap_mm=float(gap[k])*1000,
                                                imposed_gap_mm=bound*1000,added_rows=added))
        return events
