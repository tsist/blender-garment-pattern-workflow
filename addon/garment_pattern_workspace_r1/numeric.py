"""Sparse operations used by the continuous material and unilateral contact step."""
import hashlib
import time
import numpy as np
from .kernel import Sparse as Entries, BlockCholesky, assemble
from .grain_physics import _band_order
from . import sparse_native


class Matrix(Entries):
    def __matmul__(self,x):
        if x.ndim==1:return self.dot(x)
        return np.stack([self.dot(col) for col in x.T],axis=1)
    @property
    def T(self):return Matrix(self.c,self.r,self.v,self.shape[::-1])
    def __add__(self,b):
        if self.shape!=b.shape:raise ValueError('稀疏矩阵维数不合')
        return Matrix(np.r_[self.r,b.r],np.r_[self.c,b.c],np.r_[self.v,b.v],self.shape)
    def __sub__(self,b):return self+b*(-1)
    def __mul__(self,factor):return Matrix(self.r,self.c,self.v*factor,self.shape)
    __rmul__=__mul__
    def diagonal(self):
        ok=self.r==self.c
        return np.bincount(self.r[ok],self.v[ok],minlength=self.shape[0])
    def tocsc(self):return self


def csr_matrix(data,shape=None):
    if isinstance(data,tuple):
        v,(r,c)=data
        return Matrix(r,c,v,shape)
    r,c=np.nonzero(data)
    return Matrix(r,c,data[r,c],data.shape)
coo_matrix=csr_matrix
def diags(v):
    i=np.arange(len(v))
    return Matrix(i,i,v,(len(v),len(v)))
def block_diag(mats,format=None):
    off=0;r=[];c=[];v=[]
    for m in mats:
        r.append(m.r+off);c.append(m.c+off);v.append(m.v);off+=m.shape[0]
    if not r:return Matrix([],[],[],(off,off))
    return Matrix(np.concatenate(r),np.concatenate(c),np.concatenate(v),(off,off))
def vstack(mats,format=None):
    r=[];c=[];v=[];off=0
    for m in mats:
        r.append(m.r+off);c.append(m.c);v.append(m.v);off+=m.shape[0]
    return Matrix(np.concatenate(r),np.concatenate(c),np.concatenate(v),(off,mats[0].shape[1]))
def normal(mat,weights):
    sizes=np.diff(mat.pointer)
    rr=[];cc=[];vv=[]
    for count in np.unique(sizes):
        if not count:continue
        ids=np.flatnonzero(sizes==count)
        ix=mat.pointer[ids,None]+np.arange(count)
        c=mat.c[ix]
        a,b=np.broadcast_arrays(c[:,:,None],c[:,None,:])
        rr.append(a.ravel());cc.append(b.ravel())
        vv.append((mat.v[ix][:,:,None]*mat.v[ix][:,None,:]*weights[ids,None,None]).ravel())
    if not rr:return Matrix([],[],[],(mat.shape[1],mat.shape[1]))
    return Matrix(np.concatenate(rr),np.concatenate(cc),np.concatenate(vv),(mat.shape[1],mat.shape[1]))
def splu(mat):
    return BlockCholesky(mat,_band_order(mat.shape[0],mat.r,mat.c))
def empty_rows(n):return Matrix([],[],[],(0,n))


def contact_solve(model,force,G,h):
    n=model.n;start=time.perf_counter()
    if not len(h):
        result=np.stack([model.lu.solve(v) for v in force.T],axis=1)
        model.last_audit=dict(force=force.copy(),reaction=np.zeros_like(force),delta=result.copy(),bound=h.copy())
        return result,dict(iterations=1,raw_violation=0.,infeasible_zero_rows=0,violation_mm=0.,active=0,rows=0,proximity_counts=getattr(model,'counts',[]),
            seconds=time.perf_counter()-start,force_norm=float(np.linalg.norm(force)))
    squared = G.v**2
    diag=np.bincount(G.r,squared*np.repeat(model.approx_inv,3)[G.c],minlength=len(h))
    scale=1/np.sqrt(np.maximum(diag,1e-20))
    B=Matrix(G.r,G.c,scale[G.r]*G.v,G.shape)
    rho=3.;limit=scale*h
    H=assemble(model.A,B,rho)
    extra=getattr(model,'bend_tangent',None)
    if extra is not None:H=Matrix(np.r_[H.r,extra.r],np.r_[H.c,extra.c],np.r_[H.v,extra.v],H.shape)
    budget=300_000_000
    native=sparse_native.prepare(H,B,n,budget)
    if native is None:
        keys=np.unique((H.r//3)*n+H.c//3)
        order=(_band_order(n,keys//n,keys%n)[:,None]*3+np.arange(3)).ravel()
        factor=BlockCholesky(H,order,budget=budget)
        operator, constraints=H,B
    else:
        factor,operator,constraints=native
    u=np.zeros_like(h);z=np.zeros_like(h);v=np.zeros(3*n)
    l2=0.
    for k in range(400):
        last=v
        load=force.ravel()+rho*constraints.transpose(z-u)
        v=factor.solve(load)
        err=np.linalg.norm(operator.dot(v)-load)/max(np.linalg.norm(load),1e-30)
        if not np.isfinite(err) or err>1e-8:raise ArithmeticError('求解三轴真实线性残差超限')
        l2=max(l2,float(err))
        pred=constraints.dot(v);z=np.maximum(limit,pred+u);u+=pred-z
        if k%10==0 and np.max(np.abs(v-last))<1e-8 and np.max(h-G.dot(v))<1e-8:break
    model.last_audit=dict(force=force.copy(),reaction=G.transpose(-rho*scale*u).reshape((-1,3)),
        delta=v.reshape((-1,3)).copy(),bound=h.copy())
    # Area-ratio gradients and contact normals have different units. Report
    # distance in the participating coordinates to the linearized plane.
    deficit = np.maximum(h - G.dot(v), 0.)
    normals = np.sqrt(np.bincount(G.r, squared, minlength=len(h)))
    impossible = int(np.count_nonzero((normals == 0) & (deficit > 0)))
    distance = np.divide(deficit, normals, out=np.zeros_like(deficit), where=normals > 0)
    return v.reshape(-1,3),dict(iterations=k+1,raw_violation=float(np.max(deficit)),
        infeasible_zero_rows=impossible,violation_mm=None if impossible else 1000.*float(np.max(distance)),
        active=int(np.count_nonzero(u<0)),rows=len(h),proximity_counts=model.counts,seconds=time.perf_counter()-start,
        force_norm=float(np.linalg.norm(force)),contact_signature=hashlib.sha256(G.v.tobytes()).hexdigest(),
        material_signature=hashlib.sha256(model.A.v.tobytes()).hexdigest(),worst_linear_residual=l2)
