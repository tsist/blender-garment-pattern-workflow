"""SciPy-free sparse assembly and block Cholesky for a captured real contact QP."""
from pathlib import Path
import json
import time
import numpy as np
from .grain_physics import _band_order


class Sparse:
    def __init__(self, rows, cols, values, shape):
        self.shape=tuple(map(int,shape))
        r,c=np.asarray(rows,dtype=np.int64),np.asarray(cols,dtype=np.int64)
        v=np.asarray(values,dtype=np.float64)
        if r.shape!=c.shape or c.shape!=v.shape or not np.isfinite(v).all():
            raise ValueError('稀疏矩阵条目无效')
        if r.size and (r.min()<0 or r.max()>=self.shape[0] or c.min()<0 or c.max()>=self.shape[1]):
            raise ValueError('稀疏矩阵索引超范围')
        ids,inverse=np.unique(r*self.shape[1]+c,return_inverse=True)
        values=np.bincount(inverse,weights=v)
        used=values!=0
        self.r,self.c,self.v=ids[used]//self.shape[1],ids[used]%self.shape[1],values[used]
        self.pointer=np.r_[0,np.cumsum(np.bincount(self.r,minlength=self.shape[0]))]
    @classmethod
    def read(cls, data, key):
        return cls(*(data[key+'_'+suffix] for suffix in ('r','c','v','shape')))
    def dot(self, x):
        return np.bincount(self.r,weights=self.v*x[self.c],minlength=self.shape[0])
    def transpose(self, y):
        return np.bincount(self.c,weights=self.v*y[self.r],minlength=self.shape[1])


def assemble(A,B,rho):
    axis=np.arange(3)
    rows=[(3*A.r[:,None]+axis).ravel()]
    cols=[(3*A.c[:,None]+axis).ravel()]
    values=[np.repeat(A.v,3)]
    sizes=np.diff(B.pointer)
    for count in np.unique(sizes):
        if not count: continue
        indices=B.pointer[np.flatnonzero(sizes==count),None]+np.arange(count)
        nodes=B.c[indices]
        v=B.v[indices]
        left,right=np.broadcast_arrays(nodes[:,:,None],nodes[:,None,:])
        rows.append(left.ravel())
        cols.append(right.ravel())
        values.append((rho*v[:,:,None]*v[:,None,:]).ravel())
    return Sparse(np.concatenate(rows),np.concatenate(cols),np.concatenate(values),(3*A.shape[0],3*A.shape[0]))


class BlockCholesky:
    """Exact elimination on the occupied block graph; fill is identified before allocating."""
    def __init__(self,H,order,block_size=32,budget=180_000_000):
        self.order=np.asarray(order,dtype=np.int64)
        self.size=s=block_size
        n=len(order)
        self.nblocks=count=(n+s-1)//s
        permutation=np.empty(n,dtype=np.int64)
        permutation[self.order]=np.arange(n)
        r,c=permutation[H.r],permutation[H.c]
        rb,cb=r//s,c//s
        keep=rb>=cb
        rb,cb,r,c,v=rb[keep],cb[keep],r[keep],c[keep],H.v[keep]
        pairs=np.unique(rb*count+cb)
        forward=[set() for _ in range(count)]
        for row,col in zip(pairs//count,pairs%count):
            if row!=col:forward[col].add(int(row))
        later=[]
        for i in range(count):
            active=sorted(forward[i])
            for j,k in enumerate(active):
                forward[k].update(active[j+1:])
            later.append(np.asarray(active,dtype=int))
        fill=sum(1+len(vals) for vals in later)
        # Factor, two packed directional solve views, and temporary updates coexist.
        self.estimated_bytes=fill*s*s*8*4
        if self.estimated_bytes>budget:
            raise MemoryError('分块填充超过本次授权的工作内存')
        keys=np.asarray(sorted([i*count+i for i in range(count)]+
                     [j*count+i for i,neighbors in enumerate(later) for j in neighbors]))
        blocks=np.zeros((fill,s,s))
        blocks[np.searchsorted(keys,rb*count+cb),r%s,c%s]=v
        diag_ids=np.searchsorted(keys,np.arange(count)*(count+1))
        if n%s:
            tail=np.arange(n%s,s)
            blocks[diag_ids[-1],tail,tail]=1.
        inverse=np.empty((count,s,s))
        identity=np.eye(s)
        for i,neighbors in enumerate(later):
            inverse[i]=np.linalg.solve(np.linalg.cholesky(blocks[diag_ids[i]]),identity)
            ids=np.searchsorted(keys,neighbors*count+i)
            factors=blocks[ids]@inverse[i].T
            blocks[ids]=factors
            for k,j in enumerate(neighbors):
                targets=np.searchsorted(keys,neighbors[k:]*count+j)
                blocks[targets]-=factors[k:]@factors[k].T
        self.inverse=inverse
        self.forward=[]
        self.reverse=[]
        for i in range(count):
            ids=np.flatnonzero((keys//count==i)&(keys%count<i))
            self.forward.append((keys[ids]%count,blocks[ids].transpose(1,0,2).reshape(s,-1)))
            ids=np.searchsorted(keys,later[i]*count+i)
            self.reverse.append((later[i],blocks[ids].transpose(2,0,1).reshape(s,-1)))
        self.factor_blocks=fill
    def solve(self,rhs):
        x=np.zeros((self.nblocks,self.size))
        flat=x.ravel()
        flat[:len(rhs)]=rhs[self.order]
        for i,(ids,blocks) in enumerate(self.forward):
            x[i]=self.inverse[i]@(x[i]-blocks@x[ids].ravel())
        for i in range(self.nblocks-1,-1,-1):
            ids,blocks=self.reverse[i]
            x[i]=self.inverse[i].T@(x[i]-blocks@x[ids].ravel())
        y=np.empty(len(rhs))
        y[self.order]=flat[:len(rhs)]
        return y


