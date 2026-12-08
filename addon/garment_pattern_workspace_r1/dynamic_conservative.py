"""Exact differential of the declared strain, hinge, gap and gravity merit."""
import numpy as np
from .dynamic_proximity import ProximityEnergy

def dot(a,b):
    return np.einsum('ij,ij->i',a,b)

def unit(v):
    length=np.maximum(np.linalg.norm(v,axis=1),1e-12)
    return v/length[:,None],length

def pull_unit(v,g):
    n,length=unit(v)
    return (g-n*dot(n,g)[:,None])/length[:,None]

class ConservativeEnergy(ProximityEnergy):
    def evaluate(self,x,gradient=False):
        energy,_=super().evaluate(x,False)
        if not gradient:return energy,None
        force=np.zeros_like(x)
        for s,weights in zip(self.sol.materials,self.weights):
            pts=x[s.segment]
            count=s.triangle_count
            u,v,bend=s._components(s._project(pts))
            uh,ul=unit(u);vh,vl=unit(v)
            axis,area=unit(np.cross(u,v))
            angle=np.arctan2(area,dot(u,v))
            half=(angle-s.rest_shear)/2
            ws=weights[2*count:3*count]
            shear=(1-np.cos(half))*2*ws
            theta=.5*np.sin(half)*ws*(ul**2+vl**2)
            du=(weights[:count]*(ul-s.rest_length[0]))[:,None]*uh+shear[:,None]*u+(theta/ul)[:,None]*np.cross(uh,axis)
            dv=(weights[count:2*count]*(vl-s.rest_length[1]))[:,None]*vh+shear[:,None]*v+(theta/vl)[:,None]*np.cross(axis,vh)
            gradient_local=force[s.segment]
            for i in range(3):
                np.add.at(gradient_local,s.triangles[:,i],-s.coefficients[:count,i,None]*du-s.coefficients[count:2*count,i,None]*dv)
            a,b,c,d=pts[s.hinges].transpose(1,0,2)
            edge=b-a;left=c-a;right=d-a
            l=np.cross(edge,left);r=np.cross(right,edge)
            lh,_=unit(l);rh,_=unit(r)
            n,norm=unit(lh+rh)
            fallback=norm<=1e-8
            n[fallback]=lh[fallback]
            g=weights[4*count:]*(dot(bend,n)-s.rest_bend)
            gradn=g[:,None]*bend
            gl=pull_unit(lh+rh,gradn);gr=gl.copy()
            gl[fallback]=gradn[fallback];gr[fallback]=0.
            gl=pull_unit(l,gl);gr=pull_unit(r,gr)
            gb=np.cross(left,gl)+np.cross(gr,right)
            gc=np.cross(gl,edge);gd=np.cross(edge,gr)
            for i,component in enumerate((-gb-gc-gd,gb,gc,gd)):
                np.add.at(gradient_local,s.hinges[:,i],-component-(g*s.coefficients[4*count:,i])[:,None]*n)
        j=self.J@x;direction,length=unit(j)
        force-=self.J.T@((self.W*np.maximum(0.,length-self.targets))[:,None]*direction)
        force[:,2]-=9.81*self.mass
        return energy,force

    def check_gradient(self,x):
        rng=np.random.default_rng(783)
        _,force=self.evaluate(x,True)
        result=[]
        for _ in range(4):
            v=rng.normal(size=x.shape);v/=np.linalg.norm(v,axis=1).max()
            exact=float(-np.sum(force*v));eps=1e-7
            diff=(self.evaluate(x+eps*v)[0]['total']-self.evaluate(x-eps*v)[0]['total'])/(2*eps)
            result.append([exact,diff,abs(exact-diff)/max(1.,abs(diff))])
        assert max(r[-1] for r in result)<.0001,result
        return result
