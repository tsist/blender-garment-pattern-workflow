"""Positive-area layer swaps on piecewise-linear cloth playback, in world metres."""
from itertools import combinations

import numpy as np

from .planar_contact import overlaps


_ROUND = 128. * np.finfo(float).eps


def _volumes(left, right):
    """Power coefficients for the three oriented volumes of B against moving face A."""
    a, b = left.transpose(1, 0, 2, 3)
    da, db = (right-left).transpose(1, 0, 2, 3)
    u, v = a[:, 1]-a[:, 0], a[:, 2]-a[:, 0]
    du, dv = da[:, 1]-da[:, 0], da[:, 2]-da[:, 0]
    w, dw = b-a[:, :1], db-da[:, :1]
    n0 = np.cross(u, v)
    n1 = np.cross(du, v) + np.cross(u, dv)
    n2 = np.cross(du, dv)
    def dot(n, r):
        return np.einsum("ij,ikj->ik", n, r)
    c0, c3 = dot(n0,w), dot(n2,dw)
    c1, c2 = dot(n1,w)+dot(n0,dw), dot(n2,w)+dot(n1,dw)
    powers = np.stack((c0,c1,c2,c3), axis=2)
    hull = np.stack((c0,c0+c1/3,c0+(2*c1+c2)/3,c0+c1+c2+c3),axis=2)
    # Bound roundoff in determinants with cancellation relative to local edge sizes.
    u_bound = np.abs(u).max(1)+np.abs(du).max(1)
    v_bound = np.abs(v).max(1)+np.abs(dv).max(1)
    w_bound = np.abs(w).max((1,2))+np.abs(dw).max((1,2))
    tolerance = _ROUND*u_bound*v_bound*w_bound
    possible = np.all((hull.min(2)<=tolerance[:,None]) & (hull.max(2)>=-tolerance[:,None]),axis=1)
    return powers, tolerance, possible


def _roots(coeff, tol):
    """Roots in the closed unit interval, including endpoint and stationary contacts."""
    scale = float(np.max(np.abs(coeff)))
    if scale <= tol:
        return []
    poly = np.trim_zeros(np.where(np.abs(coeff)>tol, coeff/scale, 0.), "b")
    degree = len(poly)-1
    if degree == 0:
        return []
    if degree == 1:
        roots = [-poly[0]/poly[1]]
    else:
        roots = [r.real for r in np.polynomial.polynomial.polyroots(poly)
                 if abs(r.imag) <= 1.e-12]
        # An even root can acquire a small imaginary part, especially near tangency.
        derivative = np.arange(1, len(poly))*poly[1:]
        for r in np.polynomial.polynomial.polyroots(derivative):
            if abs(r.imag)<=1.e-12 and abs(np.polynomial.polynomial.polyval(r.real,poly))<=tol/scale:
                roots.append(r.real)
    for t in (0.,1.):
        if abs(np.polynomial.polynomial.polyval(t,poly))<=tol/scale:
            roots=[r for r in roots if abs(r-t)>4*_ROUND]
            roots.append(t)
    return sorted(set(float(np.clip(r,0.,1.)) for r in roots if -_ROUND<=r<=1.+_ROUND))


def _positive(patch):
    a,b=patch
    # Both triangles need material area. A collapsed triangle has no layer order.
    if min(np.linalg.norm(np.cross(p[1]-p[0],p[2]-p[0])) for p in patch)<=1.e-18:
        return False
    return bool(overlaps(a[None],b[None])[0])


def _weights(patch):
    """Interior material witnesses on B in its clipped overlap with A."""
    if not _positive(patch):
        return ()
    a,b=patch
    normal=np.cross(a[1]-a[0],a[2]-a[0])
    keep=np.arange(3)!=np.argmax(abs(normal))
    a,b=(p[:,keep] for p in (a,b))
    def area(u,v):
        return u[0]*v[...,1]-u[1]*v[...,0]
    sign=np.sign(area(a[1]-a[0],a[2]-a[0]))
    polygon=list(np.eye(3))
    for i in range(3):
        origin=a[i]
        direction=a[(i+1)%3]-origin
        distances=sign*area(direction,np.asarray(polygon)@b-origin)
        clipped=[]
        for j,point in enumerate(polygon):
            previous=polygon[j-1]
            d,e=distances[j-1],distances[j]
            if (d<0.) != (e<0.):
                clipped.append(previous+(point-previous)*(d/(d-e)))
            if e>=0.:
                clipped.append(point)
        polygon=clipped
        if not polygon:
            return ()
    center=np.mean(polygon,axis=0)
    return [center, *((center+point)*.5 for point in polygon)]


def _sides(powers, weights, t, tol):
    # For a point in the overlap, the first nonzero derivative determines
    # the oriented side immediately preceding and following the coplanar root.
    for bary in weights:
        _,c,b,a=bary@powers
        for degree,value in enumerate((c+t*(2*b+3*t*a),b+3*t*a,a),1):
            if abs(value)>tol:
                right=1 if value>0 else -1
                return (-right if degree%2 else right),right
    return 0,0


def _continuous_overlap(left,right):
    """A pending side may traverse a coplanar span only while material areas overlap."""
    if not _positive(right):
        return False
    if np.array_equal(left,right):
        return True
    points=left.reshape(6,3)
    delta=right.reshape(6,3)-points
    # A projected edge/vertex side can change only at a projected collinearity.
    # Taking all three projections also covers rotating support planes and loss of area.
    cuts={0.,1.}
    for i,j,k in combinations(range(6),3):
        u,v=points[j]-points[i],points[k]-points[i]
        du,dv=delta[j]-delta[i],delta[k]-delta[i]
        coeff=np.stack((np.cross(u,v),np.cross(du,v)+np.cross(u,dv),np.cross(du,dv)))
        scale=(np.abs(u).max()+np.abs(du).max())*(np.abs(v).max()+np.abs(dv).max())
        for coordinate in coeff.T:
            cuts.update(_roots(coordinate,_ROUND*scale))
    t=np.array(sorted(cuts))
    checks=np.r_[t,(t[1:]+t[:-1])*.5]
    return all(_positive(left+f*(right-left)) for f in checks)


class PlanarPlayback:
    """Track a pair's incoming layer only across continuous positive-area contact.

    A first or last contact without an observed reversal is allowed. Edge contacts,
    a separating in-plane gap, or loss of face area cancel the previous order.
    Strict transverse piercing is handled by the caller's separate continuous test.
    """
    def __init__(self, triangles):
        self.triangles=np.asarray(triangles)
        self.pending={}

    def check(self, before, after, pairs):
        """Return (interval fraction, original triangle vertex rows) for an observed swap."""
        pairs=np.sort(np.asarray(pairs,dtype=np.intp).reshape(-1,2),axis=1)
        following={}
        if len(pairs):
            faces=self.triangles[pairs]
            left=np.asarray(before,dtype=float)[faces]
            right=np.asarray(after,dtype=float)[faces]
            powers,tol,possible=_volumes(left,right)
            strength=np.max(np.abs(powers),axis=2)
            # Entirely coplanar paths with no incoming order cannot create a swap.
            flat=np.max(strength,axis=1)<=tol
            if self.pending and flat.any():
                for row in np.flatnonzero(flat):
                    key=tuple(pairs[row])
                    side=self.pending.get(key)
                    if side and _continuous_overlap(left[row],right[row]):
                        following[key]=side
            for row in np.flatnonzero(possible & ~flat):
                key=tuple(pairs[row])
                curve=powers[row]
                for t in _roots(curve[np.argmax(strength[row])],tol[row]):
                    values=((curve[:,3]*t+curve[:,2])*t+curve[:,1])*t+curve[:,0]
                    if np.max(abs(values))>4*tol[row]:
                        continue
                    patch=left[row]+t*(right[row]-left[row])
                    weights=_weights(patch)
                    if not len(weights):
                        continue
                    prior,subsequent=_sides(curve,weights,t,tol[row])
                    if t==0.:
                        prior=self.pending.get(key,0)
                    if t==1.:
                        if prior:
                            following[key]=prior
                    elif prior and subsequent and prior!=subsequent:
                        return t,faces[row]
        self.pending=following
        return None
