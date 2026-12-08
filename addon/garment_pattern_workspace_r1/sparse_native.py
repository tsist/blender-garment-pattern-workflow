"""Optional Windows x64 sparse LDLᵀ for the existing SPD contact system."""
import ctypes
import heapq
from pathlib import Path
import sys
import numpy as np

def _load():
    if sys.platform != 'win32' or ctypes.sizeof(ctypes.c_void_p) != 8:
        return None
    try:
        lib = ctypes.CDLL(str(Path(__file__).with_name('contact_ldlt_x64.dll')))
        i = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS')
        d = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS')
        n = ctypes.c_int
        lib.gpw_symbolic.argtypes = [n,i,i,i,i,i]
        lib.gpw_factor.argtypes = [n,i,i,d,i,i,i,d,d,d,i,i,i]
        lib.gpw_solve.argtypes = [n,i,i,d,d,d]
        lib.gpw_product.argtypes = [n,i,i,d,d,d,n]
        lib.gpw_symbolic.restype = lib.gpw_solve.restype = lib.gpw_product.restype = None
        if hasattr(lib, 'gpw_panel_widths') and hasattr(lib, 'gpw_panel_solve'):
            lib.gpw_panel_widths.argtypes = [n,i,i,i]
            lib.gpw_panel_solve.argtypes = [n,i,i,d,d,i,d]
            lib.gpw_panel_widths.restype = lib.gpw_panel_solve.restype = None
        lib.gpw_factor.restype = n
    except (OSError, AttributeError):
        return None
    return lib

_lib = _load()

_min_degree = getattr(_lib, 'gpw_min_degree', None)
if _min_degree is not None:
    _indices = np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags='C_CONTIGUOUS')
    _order = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS')
    _min_degree.argtypes = [ctypes.c_int, ctypes.c_int, _indices, _indices, _order]
    _min_degree.restype = ctypes.c_int

def _vertex_order(matrix, vertices):
    # Keep each material vertex's three coordinates together. Removing the
    # least-connected vertex limits fill in the numerical factor.
    if _min_degree is not None and 64 <= vertices <= 8192 and len(matrix.r) <= np.iinfo(np.int32).max:
        order = np.empty(vertices, dtype=np.int32)
        if _min_degree(vertices, len(matrix.r), matrix.r, matrix.c, order):
            return (order[:,None]*3+np.arange(3)).ravel()
    neighbours = [set() for _ in range(vertices)]
    r, c = matrix.r // 3, matrix.c // 3
    upper = r < c
    for edge in np.unique(r[upper]*vertices+c[upper]):
        a,b = divmod(int(edge), vertices)
        neighbours[a].add(b)
        neighbours[b].add(a)
    queue = [(len(adj),index) for index,adj in enumerate(neighbours)]
    heapq.heapify(queue)
    order = []
    while queue:
        degree,index = heapq.heappop(queue)
        adj = neighbours[index]
        if adj is None or len(adj) != degree:
            continue
        order.append(index)
        for other in adj:
            links = neighbours[other]
            links.update(adj)
            links.discard(other)
            links.remove(index)
            heapq.heappush(queue,(len(links),other))
        neighbours[index] = None
    return (np.asarray(order)[:,None]*3+np.arange(3)).ravel()

class _Factor:
    def __init__(self, matrix, vertices, budget):
        n = self.n = matrix.shape[0]
        self.order = _vertex_order(matrix,vertices)
        position = np.empty(n,dtype=np.int32)
        position[self.order] = np.arange(n,dtype=np.int32)
        r,c = position[matrix.r],position[matrix.c]
        keep = r<=c
        keys = c[keep].astype(np.int64)*n+r[keep]
        sort = np.argsort(keys)
        row = np.ascontiguousarray(r[keep][sort])
        val = np.ascontiguousarray(matrix.v[keep][sort])
        ptr = np.r_[0,np.cumsum(np.bincount(c[keep],minlength=n))].astype(np.int32)
        parent = np.empty(n,dtype=np.int32)
        count = np.empty_like(parent)
        flag = np.empty_like(parent)
        _lib.gpw_symbolic(n,ptr,row,parent,count,flag)
        offsets = np.r_[0,np.cumsum(count,dtype=np.int64)]
        size = int(offsets[-1])
        if size*12+n*48+len(row)*12 > budget or size > np.iinfo(np.int32).max:
            raise MemoryError('稀疏接触分解超出工作内存预算')
        self.ptr = offsets.astype(np.int32)
        self.row = np.empty(size,dtype=np.int32)
        self.val = np.empty(size)
        self.diag = np.empty(n)
        result = _lib.gpw_factor(n,ptr,row,val,parent,self.ptr,self.row,self.val,self.diag,
                                 np.zeros(n),flag,count,np.empty_like(parent))
        if result:
            raise ArithmeticError('材料接触矩阵分解失败，主元或填充无效')

        self.widths = None
        if hasattr(_lib, 'gpw_panel_solve') and hasattr(_lib, 'gpw_panel_widths'):
            self.widths = np.zeros(n, dtype=np.int32)
            _lib.gpw_panel_widths(n, self.ptr, self.row, self.widths)

    def solve(self,rhs):
        x = np.ascontiguousarray(rhs[self.order],dtype=np.float64)
        if self.widths is None:
            _lib.gpw_solve(self.n,self.ptr,self.row,self.val,self.diag,x)
        else:
            _lib.gpw_panel_solve(self.n,self.ptr,self.row,self.val,self.diag,self.widths,x)
        out = np.empty_like(x)
        out[self.order] = x
        return out

class _Product:
    def __init__(self, matrix):
        self.shape = matrix.shape
        self.ptr = np.ascontiguousarray(matrix.pointer,dtype=np.int32)
        self.col = np.ascontiguousarray(matrix.c,dtype=np.int32)
        self.v = np.ascontiguousarray(matrix.v,dtype=np.float64)

    def dot(self,x):
        out = np.empty(self.shape[0])
        _lib.gpw_product(self.shape[0],self.ptr,self.col,self.v,np.ascontiguousarray(x,dtype=np.float64),out,0)
        return out

    def transpose(self,x):
        out = np.zeros(self.shape[1])
        _lib.gpw_product(self.shape[0],self.ptr,self.col,self.v,np.ascontiguousarray(x,dtype=np.float64),out,1)
        return out

def prepare(matrix,rows,vertices,budget):
    if (_lib is None or matrix.shape != (3*vertices,3*vertices) or
        max(matrix.shape+rows.shape+(len(matrix.v),len(rows.v))) >= np.iinfo(np.int32).max):
        return None
    return _Factor(matrix,vertices,budget), _Product(matrix), _Product(rows)

