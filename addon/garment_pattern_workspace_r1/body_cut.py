"""Feed the earliest verified moving face/skin or vertex/skin witness back into the same QP."""
import numpy as np
from garment_pattern_workspace_r1.avatar_surface import ContactError,_barycentric
from .dynamic_implicit_core import Dynamic

class SweptBodyDynamic(Dynamic):
    def event_rows(self,x,q):
        events=super().event_rows(x,q)
        if getattr(self,'motion_interval',None) is not None:
            events.update(self.motion_interval.cuts(x,q))
            return events
        avatar=self.sol.avatar;skin=avatar.surface
        try:avatar.verify(q,x)
        except ContactError:pass
        else:return events
        low,high=0.,1.;error=None
        for _ in range(9):
            mid=(low+high)*.5
            try:avatar.verify(x+mid*(q-x),x)
            except ContactError as exc:high=mid;error=exc
            else:low=mid
        # At first impact the two endpoint descriptions of a moving triangle agree to bracket tolerance.
        detect=x+high*(q-x);before=x-skin.origin;after=detect-skin.origin
        hit=skin._face_hit(after,avatar.faces,before,avatar.neighbors)
        if hit is not None:
            fid,point=hit;nodes=avatar.faces[fid]
            w,det=_barycentric(after[nodes],point)
            w=np.clip(w,0.,1.);w/=max(w.sum(),1e-16)
        else:
            try:avatar.verify(detect,x)
            except ContactError as exc:error=exc
            if error is None:return events
            nearest=np.linalg.norm(detect-np.asarray(error.world),axis=1)
            for i in np.argsort(nearest)[:24]:
                v=after[i]-before[i];length=np.linalg.norm(v)
                if length<1e-9:continue
                witness=skin._cross(before[i],v,length)
                if witness is not None:
                    point,_=witness;nodes=np.array([i]);w=np.ones(1);break
            else:return events
        site,n,_,_=skin._bvh.find_nearest(point)
        if site is None:return events
        site=np.array(site)+skin.origin;n=np.array(n);p0=w@x[nodes];p1=w@q[nodes]
        if (p0-site)@n<0:n=-n
        if (p1-p0)@n>=-1e-10:return events
        gap=float((p0-site)@n)
        bound=float(site@n+min(max(gap,0.),.00005))
        ids=(nodes[:,None]*3+np.arange(3)).ravel();vals=(w[:,None]*n).ravel()
        key=('body',tuple(nodes.tolist()),tuple(np.round(vals,5)))
        events[key]=(ids,vals,bound,high)
        if not hasattr(self,'witnesses'):self.witnesses=[]
        self.witnesses.append(dict(owner=str(avatar.owners[nodes[0]]),nodes=nodes.tolist(),bary=w.tolist(),
                                   site=site.tolist(),normal=n.tolist(),time_fraction=high,
                                   start_gap_mm=gap*1000,predicted_gap_mm=float((p1-site)@n)*1000))
        return events
