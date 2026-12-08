"""Maintain finite, near-contact material features on both sides and solve a unilateral ADMM QP."""
import numpy as np
from . import numeric as sparse
from .numeric import splu
from garment_pattern_workspace_r1.face_contact import _pairs, _features
from garment_pattern_workspace_r1.avatar_surface import _barycentric
from .dynamic_energy import Energy

class ProximityEnergy(Energy):
    def skin_rows(self,x):
        G,h=super().skin_rows(x)
        matrices=[G];limits=[h]
        def add(nodes,weights,normals,margin):
            if not len(nodes):return
            cols=(nodes[:,:,None]*3+np.arange(3)).reshape(len(nodes),-1)
            vals=(weights[:,:,None]*normals[:,None,:]).reshape(cols.shape)
            rows=np.broadcast_to(np.arange(len(nodes))[:,None],cols.shape)
            matrices.append(sparse.csr_matrix((vals.ravel(),(rows.ravel(),cols.ravel())),shape=(len(cols),3*self.n)))
            limits.append(-margin)
        gap=.002
        if self.sol.avatar is not None and getattr(self,'motion_interval',None) is None:
            avatar=self.sol.avatar;surface=avatar.surface
            cloth=(x-surface.origin)[avatar.faces]
            row,col=_pairs(surface,cloth,cloth,gap)
            if len(row):
                d,w,n=_features(cloth[row],cloth[row],surface.faces[col],gap,row)
                good=d>0.
                add(avatar.faces[row[good]],w[good],n[good],np.maximum(gap-d[good]-surface.clearance,0.))
        crosses=self.cross
        pairs=crosses._pairs(x-gap,x+gap)
        if len(pairs):
            for i,j in ((0,1),(1,0)):
                left,right=(crosses.faces[pairs[:,k]] for k in (i,j))
                a,b=x[left],x[right]
                d,w,n=_features(a,a,b,gap,np.arange(len(pairs)))
                ids=np.flatnonzero(d>0.)
                if not len(ids):continue
                dist=gap-d[ids];site=np.einsum('ij,ijk->ik',w[ids],a[ids])-dist[:,None]*n[ids]
                v,det=_barycentric(b[ids],site)
                valid=(det>1e-30)&(v.min(axis=1)>-1e-5)&(np.linalg.norm(np.einsum('ij,ijk->ik',v,b[ids])-site,axis=1)<1e-6)
                ids=ids[valid];v=v[valid]
                add(np.column_stack([left[ids],right[ids]]),np.column_stack([w[ids],-v]),n[ids],np.maximum(gap-d[ids]-.0002,0.))
        self.counts=[len(v) for v in limits]
        return sparse.vstack(matrices,format='csr'),np.concatenate(limits)

    def dual_solve(self,rhs,G,h):
        return sparse.contact_solve(self,rhs,G,h)
