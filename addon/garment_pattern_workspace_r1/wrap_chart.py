"""A material chart drawn around measured elliptical sections, in millimetres."""
from functools import lru_cache
import json

import numpy as np

from . import geometry


def _unit(rows):
    lengths = np.linalg.norm(rows, axis=-1, keepdims=True)
    if np.any(lengths < 1.e-8):
        raise ValueError("截面方向重合或反向，请重新取样。")
    return rows / lengths


def _array(values, shape):
    data = np.asarray(values, dtype=float)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError("摆片截面需要完整、有限的毫米坐标和方向。")
    return data


class Chart:
    def __init__(self, data):
        if not isinstance(data, dict) or set(data) - {"origin_xy","along_xy","sections","roll_deg","edge_drop_mm",
                                                       "fitted_surface_signature","fitted_clearance_mm"}:
            raise ValueError("分段摆片参数无效。")
        self.origin = _array(data["origin_xy"], (2,))
        self.along = _unit(_array(data["along_xy"], (2,)))
        self.across = np.array([self.along[1], -self.along[0]])
        self.roll = np.deg2rad(float(data.get("roll_deg", 0.)))
        self.drop = float(data.get("edge_drop_mm", 0.))
        rows = data["sections"]
        if not np.isfinite([self.roll,self.drop]).all() or self.drop < 0. or len(rows) < 2:
            raise ValueError("请沿肢体依次提供至少两个截面和有效的卷绕方位。")
        n = len(rows)
        self.knots = _array([row["material_y_mm"] for row in rows], (n,))
        spans = np.diff(self.knots)
        if np.any(spans < .001):
            raise ValueError("各截面的纸样位置须沿袖长依次增加。")
        self.centers = _array([row["center_mm"] for row in rows], (n,3))
        normals = _unit(_array([r["normal"] for r in rows], (n,3)))
        outward = _unit(_array([r["outer"] for r in rows], (n,3)))
        outward = _unit(outward - normals * np.sum(normals*outward,axis=1)[:,None])
        radii = _array([r["radii_mm"] for r in rows], (n,2))
        if np.any(radii < .001):
            raise ValueError("截面半径应为正数。")
        steps = np.diff(self.centers,axis=0)
        if (np.any(np.sum(normals[:-1]*normals[1:],axis=1) <= 0) or
            np.any(np.sum(outward[:-1]*outward[1:],axis=1) <= 0) or
            np.any(np.sum(steps*(normals[:-1]+normals[1:]),axis=1) <= 0)):
            raise ValueError("截面中心或方向折返，请沿同一肢体从远端向近端取样。")
        self.fields = np.column_stack((self.centers,normals,outward,radii))
        self.tangents = np.gradient(self.fields, self.knots, axis=0)
        self.grid = np.linspace(-np.pi, np.pi, 513)
        self.cos_steps = np.diff(np.cos(self.grid+self.roll))
        self.sin_steps = np.diff(np.sin(self.grid+self.roll))

    def section(self, ys):
        bounded = np.clip(ys,self.knots[0],self.knots[-1])
        i = (np.searchsorted(self.knots,bounded)-1).clip(0,len(self.knots)-2)
        h = (self.knots[i+1]-self.knots[i])[:,None]
        t = (bounded-self.knots[i])[:,None]/h
        data = ((2*t**3-3*t*t+1)*self.fields[i]+(t**3-2*t*t+t)*h*self.tangents[i]
                +(-2*t**3+3*t*t)*self.fields[i+1]+(t**3-t*t)*h*self.tangents[i+1])
        center = data[:,:3].copy()
        for end,side in ((0,ys<self.knots[0]),(-1,ys>self.knots[-1])):
            center[side] += (ys[side]-self.knots[end])[:,None] * self.tangents[end,:3]
        normal = _unit(data[:,3:6])
        first = data[:,6:9]
        first = _unit(first-normal*np.sum(first*normal,axis=1)[:,None])
        radii = data[:,9:11]
        if np.any(radii<=0.):
            raise ValueError("截面之间的半径退化，请增大袖片净空后再试。")
        return center,normal,first,np.cross(normal,first),radii

    def sample(self, xy, *, check_open=False):
        uv = np.asarray(xy,dtype=float).reshape(-1,2)-self.origin
        if not len(uv):
            return np.empty((0,3))
        across, along = uv@self.across, uv@self.along
        ys, idx = np.unique(along,return_inverse=True)
        center,n,u,v,radii = self.section(ys)
        order = np.argsort(idx,kind="stable")
        ends = np.r_[0,np.cumsum(np.bincount(idx))]
        theta = np.empty(len(uv))
        for begin in range(0,len(ys),128):
            batch = radii[begin:begin+128]
            lengths = np.hypot(batch[:,:1]*self.cos_steps, batch[:,1:]*self.sin_steps)
            arcs = np.column_stack((np.zeros(len(batch)),np.cumsum(lengths,axis=1)))
            arcs -= arcs[:,256:257].copy()
            for row,arc in enumerate(arcs,begin):
                ids = order[ends[row]:ends[row+1]]
                requested = across[ids]
                if check_open and (np.min(requested)<arc[0]-.001 or np.max(requested)>arc[-1]+.001):
                    raise ValueError(f"距袖口 {ys[row]:.1f} mm 的纸样绕过一整圈，请增大净空或改变纸样方向。")
                # Named pivots can lie outside the paper. Extend the periodic chart
                # there without moving the actual cut or clamping the spatial pivot.
                period = arc[-1]-arc[0]
                in_turn = (requested-arc[0]) % period + arc[0]
                theta[ids] = np.interp(in_turn, arc, self.grid) + self.roll
        r = radii[idx]
        xyz = center[idx]+(r[:,0]*np.cos(theta))[:,None]*u[idx]+(r[:,1]*np.sin(theta))[:,None]*v[idx]
        if self.drop:
            t = np.clip((along-self.knots[-2])/(self.knots[-1]-self.knots[-2]),0.,1.)
            xyz -= n[idx]*(self.drop*t*t*(3-2*t)*(1-np.cos(theta-self.roll))*.5)[:,None]
        return xyz


@lru_cache(maxsize=64)
def compiled(key):
    try:
        return Chart(json.loads(key))
    except (TypeError,KeyError,IndexError,OverflowError) as error:
        raise ValueError("裁片截面记录不完整，请重新预览摆位。") from error


def profile_key(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",",":"))


def check_outline(piece, chart):
    points = []
    for i in range(len(piece["edges"])):
        outline = geometry.sample_edge(piece,i,tolerance=.05)
        for a,b in zip(outline,outline[1:]):
            count = max(1,int(np.ceil(np.linalg.norm(np.subtract(b,a))/5.)))
            points.extend(np.linspace(a,b,count,endpoint=False))
    chart.sample(points,check_open=True)


def world(evaluation, xy):
    chart = compiled(evaluation["wrap_key"])
    local = chart.sample(xy)-np.asarray(evaluation["wrap_pivot"])
    return local@np.asarray(evaluation["rotation_columns"])+evaluation["position"]


def normals(evaluation, xy):
    xy = np.asarray(xy,dtype=float).reshape(-1,2)
    dx,dy = np.array([.005,0.]),np.array([0.,.005])
    a,b,c,d = np.split(world(evaluation,np.concatenate((xy+dx,xy-dx,xy+dy,xy-dy))),4)
    return _unit(np.cross(a-b,c-d))


def mirrored(profile):
    """Reflect the stored coordinate frame and reverse its paper transverse axis."""
    from copy import deepcopy
    result = deepcopy(profile)
    for key in ("origin_xy","along_xy"):
        result[key] = [-profile[key][0],profile[key][1]]
    for section in result["sections"]:
        for key in ("center_mm","normal","outer"):
            vec = section[key]
            section[key] = [-vec[0],vec[1],vec[2]]
    result["roll_deg"] = -profile.get("roll_deg",0.)
    result.pop("fitted_surface_signature",None)
    result.pop("fitted_clearance_mm",None)
    return result
