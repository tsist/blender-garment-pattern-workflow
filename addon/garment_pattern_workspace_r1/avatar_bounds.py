"""Optional ordered traversal of the immutable avatar tree on the Windows host."""
import ctypes
from pathlib import Path
import sys
import numpy as np

def _load():
    if sys.platform!='win32' or ctypes.sizeof(ctypes.c_void_p)!=8:
        return None
    try:
        library=ctypes.CDLL(str(Path(__file__).with_name('avatar_bounds_x64.dll')))
        fn=library.gpw_avatar_leaves
        i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        n=ctypes.c_int
        fn.argtypes=[n,i,n,d,d,d,d,n,d,d,d,i,ctypes.c_double,n,i]
        fn.restype=n
        return fn
    except (AttributeError,OSError):
        return None
_leaves=_load()

class _SkinGrid:
    def __init__(self,surface,margin):
        self.margin=margin
        self.step=max(margin*2,float(np.ptp(np.vstack((surface.minimum,surface.maximum)),axis=0).max())/180.)
        self.origin=surface.minimum-margin-self.step
        shape=np.ceil((surface.maximum+margin-self.origin)/self.step).astype(np.int64)+1
        if np.prod(shape)>3000000:raise MemoryError()
        self.shape=shape.astype(np.int32)
        lo=np.floor((surface.lower-margin-self.origin)/self.step).astype(np.int64)
        hi=np.floor((surface.upper+margin-self.origin)/self.step).astype(np.int64)
        sizes=hi-lo+1
        counts=np.prod(sizes,axis=1)
        if counts.sum()>1500000:raise MemoryError()
        face=np.repeat(np.arange(len(lo)),counts)
        local=np.arange(len(face))-np.repeat(np.cumsum(counts)-counts,counts)
        sx,sy,sz=lo[face].T
        y,z=sizes[face,1:].T
        keys=((sx+local//(y*z))*shape[1]+sy+local//z%y)*shape[2]+sz+local%z
        self.ids=np.ascontiguousarray(face[np.argsort(keys)],dtype=np.int32)
        self.ptr=np.r_[0,np.cumsum(np.bincount(keys,minlength=int(np.prod(shape))))].astype(np.int32)
        tri=surface.faces
        normal=surface.normals
        edges=np.roll(tri,-1,axis=1)-tri
        outside=np.cross(edges,normal[:,None])
        outside/=np.maximum(np.linalg.norm(outside,axis=2,keepdims=True),1e-25)
        edge=np.concatenate((outside,(outside*tri).sum(axis=2,keepdims=True)),axis=2)
        self.info=np.ascontiguousarray(np.column_stack((surface.lower,surface.upper,normal,
                      (normal*tri[:,0]).sum(axis=1),edge.reshape(-1,12))))
        self.guard=128*np.finfo(np.float32).eps*(1.+np.abs(tri).max())

def possible_skin(surface,points,radii):
    if _leaves is None or len(points)<24:return None
    if not hasattr(surface,'_skin_filter'):
        try:surface._skin_filter=_SkinGrid(surface,max(.004,2*surface.clearance))
        except (MemoryError,OverflowError):surface._skin_filter=None
    grid=surface._skin_filter
    if grid is None:return None
    fn=_possible
    if fn is None:return None
    radii=np.ascontiguousarray(np.broadcast_to(radii,(len(points),)),dtype=float)
    result=np.empty(len(points),dtype=np.uint8)
    fn(len(points),np.ascontiguousarray(points,dtype=float),radii,grid.margin,grid.guard,
        grid.origin,grid.step,grid.shape,grid.ptr,grid.ids,grid.info,result)
    return result.view(np.bool_)

def _load_possible():
    if _leaves is None:return None
    try:
        fn=ctypes.CDLL(str(Path(__file__).with_name('avatar_bounds_x64.dll'))).gpw_possible_skin
        d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        byte=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
        fn.argtypes=[ctypes.c_int,d,d,ctypes.c_double,ctypes.c_double,d,ctypes.c_double,i,i,i,d,byte]
        fn.restype=None
        return fn
    except (AttributeError,OSError):return None
_possible=_load_possible()

def _load_sweep():
    if _leaves is None:return None
    try:
        fn=ctypes.CDLL(str(Path(__file__).with_name('avatar_bounds_x64.dll'))).gpw_possible_triangles
        d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        byte=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
        fn.argtypes=[ctypes.c_int,i,i,d,d,d,ctypes.c_double,byte]
        fn.restype=None
        return fn
    except (AttributeError,OSError):return None
_sweep=_load_sweep()

def possible_triangles(current,before,fixed,rows,cols,epsilon):
    if _sweep is None or len(rows)<8:return rows,cols
    indices=np.ascontiguousarray(rows,dtype=np.int32)
    others=np.ascontiguousarray(cols,dtype=np.int32)
    result=np.empty(len(rows),dtype=np.uint8)
    _sweep(len(rows),indices,others,np.ascontiguousarray(current),np.ascontiguousarray(before),
           np.ascontiguousarray(fixed),epsilon,result)
    keep=result.view(np.bool_)
    return rows[keep],cols[keep]

def leaf_levels(bounds,cloth,old,lower,upper,ids,epsilon):
    if _leaves is None or len(ids)<16:
        return None
    if len(cloth)>np.iinfo(np.int32).max or len(bounds.children)>np.iinfo(np.int32).max:
        return None
    if not hasattr(bounds,'_native_static'):
        bounds._native_static=(np.ascontiguousarray(bounds.lower),np.ascontiguousarray(bounds.upper),
            np.ascontiguousarray(bounds.slabs),np.ascontiguousarray(bounds.children,dtype=np.int32))
    ids=np.ascontiguousarray(ids,dtype=np.int32)
    arrays=[np.ascontiguousarray(a,dtype=float) for a in (cloth,old,lower,upper)]
    capacity=max(128,len(ids)*4)
    while capacity<=1048576:
        result=np.empty((capacity,3),dtype=np.int32)
        count=_leaves(len(ids),ids,len(cloth),*arrays,len(bounds.children),*bounds._native_static,epsilon,capacity,result)
        if count==-2:
            capacity*=2
            continue
        if count<0:return None
        if count==0:return ()
        result=result[:count]
        breaks=np.r_[0,np.flatnonzero(np.diff(result[:,0]))+1,count]
        return [(result[a:b,1],result[a:b,2]) for a,b in zip(breaks,breaks[1:])]
    return None

