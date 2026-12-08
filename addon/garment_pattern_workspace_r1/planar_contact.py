"""Finite in-plane vertex/edge contact for triangles whose 3D volume polynomial vanishes."""
import numpy as np

EPS = 1e-10

class ImpactBatch(tuple):
    def __new__(cls, ids, weights, normals, times, patches):
        batch = super().__new__(cls,(ids,weights,normals,times))
        batch.patches = patches
        return batch

def translate_contact(x,ids,coeff,n,skin,mobility,patch):
    """Projected translation mode of a face in rigid translational flight."""
    masses=mobility[patch]
    mobile=np.all(masses>0.,axis=1)
    if np.any((masses>0.).any(axis=1)!=mobile):
        return None
    inverse=np.zeros(2)
    inverse[mobile]=1./(1./masses[mobile]).sum(axis=1)
    gap=float((coeff @ x[ids]) @ n)
    if gap>=skin or not np.any(mobile):
        return False
    delta=(skin-gap)*n/inverse.sum()
    x[patch[0]]+=inverse[0]*delta
    x[patch[1]]-=inverse[1]*delta
    return True

def dot(a,b):
    return np.einsum('...j,...j->...',a,b)

def normal(a):
    n=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
    length=np.linalg.norm(n,axis=1)
    return n/np.maximum(length,1e-30)[:,None],length

def overlaps(a,b):
    hit=np.zeros(len(a),bool)
    n,area=normal(a)
    candidates=np.flatnonzero((area>1e-18)&(np.abs(dot(b-a[:,:1],n[:,None])).max(axis=1)<EPS))
    if not len(candidates):
        return hit
    a,b,n=a[candidates],b[candidates],n[candidates]
    b=b-a[:,:1]
    a=a-a[:,:1]
    axes=np.cross(np.concatenate((np.roll(a,-1,axis=1)-a,np.roll(b,-1,axis=1)-b),axis=1),n[:,None])
    axes/=np.maximum(np.linalg.norm(axes,axis=2,keepdims=True),1e-30)
    av,bv=(np.einsum('nvc,nac->nva',p,axes) for p in (a,b))
    width=np.minimum(av.max(axis=1),bv.max(axis=1))-np.maximum(av.min(axis=1),bv.min(axis=1))
    hit[candidates]=np.all(width>EPS,axis=1)
    return hit

def events(old,new,faces):
    if not len(faces):
        return []
    previous,current=old[faces],new[faces]
    a,b=previous.transpose(1,0,2,3)
    n,area=normal(a)
    # Fast path for a translating common plane. For a rotating support plane,
    # four coplanar samples test each cubic signed-volume polynomial.
    new_plane=dot(current-current[:,:1,:1],n[:,None,None])
    old_flat=(area>1e-18)&(np.abs(dot(b-a[:,:1],n[:,None])).max(axis=1)<EPS)
    parallel=np.abs(new_plane).max(axis=(1,2))<EPS
    rotating=np.flatnonzero(old_flat & ~parallel)
    for t in (1.,1./3.,2./3.):
        if not len(rotating):
            break
        test=previous[rotating]+t*(current[rotating]-previous[rotating])
        ta,tb=test.transpose(1,0,2,3)
        nt,ar=normal(ta)
        credible=(ar>1e-18)&(dot(nt,n[rotating])>0.)
        rotating=rotating[credible & (np.abs(dot(tb-ta[:,:1],nt[:,None])).max(axis=1)<EPS)]
    valid=old_flat & parallel
    valid[rotating]=True
    rows=np.flatnonzero(valid)
    if not len(rows):
        return []
    f=faces[rows]
    # Initial positive-area overlap has no signed incoming in-plane order.
    # The static monitor retains these pairs for diagnostics and recovery.
    f=f[~overlaps(old[f[:,0]],old[f[:,1]])]
    if not len(f):
        return []
    delta=new-old
    result=[]
    for shore,other in ((f[:,0],f[:,1]),(f[:,1],f[:,0])):
        n,_=normal(old[shore])
        for edge in range(3):
            i,j,k=(shore[:,(edge+v)%3] for v in range(3))
            e=old[j]-old[i]; de=delta[j]-delta[i]
            for corner in range(3):
                v=other[:,corner]
                r=old[v]-old[i]; dr=delta[v]-delta[i]
                c=dot(np.cross(e,r),n)
                b=dot(np.cross(e,dr)+np.cross(de,r),n)
                a=dot(np.cross(de,dr),n)
                disc=b*b-4*a*c
                valid=disc>=0.
                # Positive derivative root enters the material halfplane.
                deriv=np.sqrt(np.maximum(disc,0.))
                q=-.5*(b+np.copysign(deriv,b))
                with np.errstate(invalid='ignore',divide='ignore'):
                    t=np.where(b>=0,c/q,q/a)
                    t=np.where(np.abs(a)<=1e-16,-c/b,t)
                keep=np.flatnonzero(valid&(deriv>1e-14)&(t>=-1e-8)&(t<=1.+1e-8))
                if not len(keep):
                    continue
                t=np.clip(t[keep],0.,1.)
                side=e[keep]+t[:,None]*de[keep]
                arm=r[keep]+t[:,None]*dr[keep]
                length2=dot(side,side)
                along=dot(arm,side)/np.maximum(length2,1e-30)
                incoming=old[shore[keep]]+t[:,None,None]*delta[shore[keep]]
                impact_normal,_=normal(incoming)
                outward=np.cross(side,impact_normal)/np.sqrt(np.maximum(length2,1e-30))[:,None]
                other_at=old[other[keep]]+t[:,None,None]*delta[other[keep]]
                vertex_at=old[v[keep]]+t[:,None]*delta[v[keep]]
                first=(dot(other_at-vertex_at[:,None],outward[:,None]).min(axis=1)>=-EPS)
                ok=(length2>1e-20)&(along>=-1e-8)&(along<=1.+1e-8)&first
                if np.any(ok):
                    h=keep[ok]; s=np.clip(along[ok],0.,1.)
                    ids=np.column_stack((v[h],i[h],j[h],k[h]))
                    weights=np.column_stack((np.ones(len(h)),s-1.,-s,np.zeros(len(h))))
                    patches=np.stack((other[h],shore[h]),axis=1)
                    prior=old[patches]; trial=new[patches]
                    side_old=np.roll(prior,-1,axis=2)-prior
                    side_new=np.roll(trial,-1,axis=2)-trial
                    l0,l1=dot(side_old,side_old),dot(side_new,side_new)
                    rigid=np.all(np.abs(l0-l1)<=1e-12*np.maximum(l0,1e-20),axis=(1,2))
                    patches[~rigid]=-1
                    result.append(ImpactBatch(ids,weights,outward[ok],t[ok],patches))
    return result
