"""Construct open tubular arrangements from measured M13 sections in an upright avatar."""
from functools import lru_cache

import numpy as np

if __package__:
    from .section_geometry import horizontal_loop
else:  # Independently callable worker in a headless Blender process.
    from section_geometry import horizontal_loop


def _hull(points):
    """Counter-clockwise convex envelope of an ordered M13 cut."""
    points = sorted(set(map(tuple, points)))
    def half(rows):
        result = []
        for p in rows:
            while len(result) >= 2:
                a, b = result[-2:]
                if (b[0]-a[0])*(p[1]-b[1]) - (b[1]-a[1])*(p[0]-b[0]) > 0:
                    break
                result.pop()
            result.append(p)
        return result[:-1]
    return np.asarray(half(points) + half(points[::-1]))


def _cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


class Sections:
    """Reusable section families for torso, left/right arms or legs, with metric layer offsets."""
    def __init__(self, data, offset):
        self.v = 1000 * np.asarray(data["body_x_m"])
        self.f = np.asarray(data["body_tri"])
        self.low, self.high = self.v.min(0), self.v.max(0)
        self.h = self.high[2]-self.low[2]
        self.mid = (self.low + self.high) / 2
        self.offset = offset * 1000
    @lru_cache(maxsize=1024)
    def raw(self, region, sign, z):
        if region=="torso":
            pick = (self.mid[0], self.mid[1]-.045*self.h, z)
        elif region in ("arm","leg"):
            pick = (self.mid[0]+sign*self.h, self.mid[1], z)
        else:
            raise ValueError("截面组必须为 torso、arm 或 leg。")
        return np.asarray(horizontal_loop(self.v,self.f,pick)["points_mm"])[:,:2]

    @lru_cache(maxsize=1024)
    def outline(self, region, sign, z, layer):
        distance=self.offset+layer
        rings=[]
        for dz in (-.85*distance,0.,.85*distance):
            cut=self.raw(region,sign,z+dz)
            rings.append(self._offset(cut,np.sqrt(distance**2-dz**2)))
        h=_hull(np.concatenate(rings))
        return h,(h.min(0)+h.max(0))/2

    @staticmethod
    def _offset(cut, distance):
        h = _hull(cut)
        # Intersect adjacent outward-offset support lines. This encloses the
        # circular offset at sharp vertices and keeps the circumference ordered.
        edge = np.roll(h,-1,axis=0)-h
        unit = edge / np.linalg.norm(edge,axis=1)[:,None]
        normal = np.column_stack([unit[:,1],-unit[:,0]])
        prev = np.roll(normal,1,axis=0)
        return h + distance*(normal+prev)/(1.+(normal*prev).sum(1))[:,None]

    def xy(self, region, side, z, angle, layer=0.):
        # Two true sections bracket each sample. No per-vertex body searches or angle tuning.
        step = self.h*.006
        z0 = np.floor((z-self.low[2])/step)*step+self.low[2]
        result = np.empty((len(z),2))
        for lower in np.unique(z0):
            use = z0==lower
            direction=np.column_stack([np.cos(angle[use]),np.sin(angle[use])])
            endpoints=[]
            for level in (lower,lower+step):
                ring,center = self.outline(region,side,level,layer)
                seg = np.roll(ring,-1,axis=0)-ring
                origin=ring-center
                den=_cross(direction[:,None],seg)
                safe=np.where(abs(den)>1e-12,den,np.inf)
                t=_cross(origin,seg)[None,:]/safe
                u=_cross(origin[None,:],direction[:,None])/safe
                radius=np.where((t>0)&(u>=-1e-8)&(u<=1+1e-8),t,-np.inf).max(1)
                endpoints.append(center+radius[:,None]*direction)
            frac=((z[use]-lower)/step)[:,None]
            result[use]=endpoints[0]*(1-frac)+endpoints[1]*frac
        return result


def _bounds(uv, tri, yvals):
    edges,count=np.unique(np.sort(tri[:,[(0,1),(1,2),(2,0)]].reshape(-1,2),axis=1),axis=0,return_counts=True)
    a,b=uv[edges[count==1]].transpose(1,0,2)
    levels, idx=np.unique(yvals,return_inverse=True)
    lo,hi=[],[]
    for yy in levels:
        y=np.clip(yy,uv[:,1].min()+1e-9,uv[:,1].max()-1e-9)
        use=(a[:,1]>y)!=(b[:,1]>y)
        x=a[use,0]+(b[use,0]-a[use,0])*(y-a[use,1])/(b[use,1]-a[use,1])
        if len(x)<2:
            raise ValueError("纸样横截线无法建立左右缝岸。")
        lo.append(x.min()); hi.append(x.max())
    return np.asarray(lo)[idx],np.asarray(hi)[idx]


def _paper(data, name):
    index=list(data["piece_names"]).index(name)
    ids=np.flatnonzero(data["piece_id"]==index)
    tri=data["tri"][data["piece_id"][data["tri"][:,0]]==index]
    return ids,1000*data["rest_xy_m"][ids],np.searchsorted(ids,tri)


def _isolated_upper(sections, spec, start):
    side=spec["side"]
    step=sections.h*.0075
    # Start from the cuff's measured world height. Follow connected horizontal
    # cuts proximally until the offset arm no longer fits beside the offset trunk.
    last=None
    for z in np.arange(start,start+spec["paper_length_mm"],step):
        try:
            arm=sections.raw("arm",side,z+step)
            core=sections.raw("torso",0,z+step)
        except ValueError:
            break
        if np.min(side*arm[:,0])-np.max(side*core[:,0]) <= 2.7*sections.offset:
            break
        last=z
    if last is None or last<=start+2*step:
        raise ValueError("袖口以上未找到连续的独立臂环。")
    return last


def _candidate(data, specs, *, clearance_m=.011):
    """Wrap explicitly mapped paper pieces. Piece names and bank IDs are caller data.

    Each descriptor identifies a paper piece, its signed transverse axis, a region
    (torso/arm/leg), and the ordered distal rim. For a leg or trunk supply the
    proximal station height; arms can follow the independent limb branch.
    All heights in descriptors are world metres. Layers add a metric offset.
    """
    if not .008<=clearance_m<=.015:
        raise ValueError("开口筒外偏须为 8–15 mm。")
    out=dict(data)
    x=np.asarray(data["x0_m"]).copy()
    sections=Sections(data,clearance_m)
    records=[]
    for spec in specs:
        name=spec["piece"]
        ids,uv,tri=_paper(data,name)
        along=np.asarray(spec["paper_along"],dtype=float)
        if along.shape!=(2,) or not np.isfinite(along).all() or np.linalg.norm(along)==0:
            raise ValueError("经向必须是有限且非零的纸样二维方向。")
        along=along/np.linalg.norm(along)
        if spec["paper_handedness"] not in (-1,1):
            raise ValueError("横向方向只可取 −1 或 1。")
        across=spec["paper_handedness"]*np.array([along[1],-along[0]])
        chart=uv@np.column_stack((across,along))
        y=chart[:,1]
        cap=float(spec["full_width_until_m"])*1000
        lo,hi=_bounds(chart,tri,np.minimum(y,cap))
        u=np.clip((2*chart[:,0]-hi-lo)/np.maximum(hi-lo,1e-8),-1,1)
        region=spec["region"]
        side=spec["side"]
        if region not in ("arm","leg","torso") or (region!="torso" and side not in (-1,1)):
            raise ValueError("须指定躯干或有明确左右侧的肢体。")
        rim=np.asarray(spec["distal_idx"])
        if not len(rim) or not np.isin(rim,ids).all():
            raise ValueError("远端开口须取自当前裁片。")
        start=float(x[rim,2].mean())*1000
        end=spec.get("end_z_m")
        if end is None:
            if region!="arm":
                raise ValueError("躯干或腿筒需要近端截面高度。")
            end=_isolated_upper(sections,{**spec,"paper_length_mm":np.ptp(y)},start)
        else:
            end=1000*float(end)
        if end<=start:
            raise ValueError("截面须从远端沿 +Z 顺序排列。")
        z=start+(end-start)*(y-y.min())/np.ptp(y)
        opener=float(spec.get("opening_rad",.15))
        if not 0<opener<2*np.pi:
            raise ValueError("开口角应介于 0 和 2π。")
        phase=float(spec.get("outer_angle_rad",0. if side>=0 else np.pi))
        orientation=1 if side>=0 else -1
        theta=phase+orientation*u*(np.pi-opener/2)
        layer=float(spec.get("layer_m",0.))
        if not np.isfinite(layer) or layer<0:
            raise ValueError("外层距离必须是有限且非负的米数。")
        xy=sections.xy(region,side,z,theta,1000*layer)
        x[ids]=np.column_stack((xy,z))*.001
        records.append(dict(piece=name,region=region,start_z_m=start*.001,end_z_m=end*.001,
                            paper_length_m=np.ptp(y)*.001,opening_rad=opener,
                            proximal_limit="last distinct section" if spec.get("end_z_m") is None else "specified section"))
    if not np.isfinite(x).all():
        raise ValueError("截面图册未覆盖完整纸样。")
    out["x0_m"]=x
    out["pin_target_m"]=np.einsum("ij,ijk->ik",data["pin_w"],x[data["pin_idx"]])
    return out,dict(clearance_m=clearance_m,pieces=records,
                    method="M13 upright independent rings; preserved unassigned panels; original triangle/segment validation required")


def _encloses_boundary(points, ring):
    # The small virtual edge only closes the proposed sleeve slit for this test.
    a,b=points,np.roll(points,-1,axis=0)
    c,d=ring,np.roll(ring,-1,axis=0)
    u,v=a[:,None],b[:,None]
    w,t=c[None,:],d[None,:]
    collide=(_cross(v-u,w-u)*_cross(v-u,t-u)<=0)&(_cross(t-w,u-w)*_cross(t-w,v-w)<=0)
    collide&=(np.maximum(u,v)>=np.minimum(w,t)-1e-9).all(-1)
    collide&=(np.maximum(w,t)>=np.minimum(u,v)-1e-9).all(-1)
    if collide.any():
        return False
    mask=(u[:,:,1]>w[:,:,1])!=(v[:,:,1]>w[:,:,1])
    dy=v[:,:,1]-u[:,:,1]
    crossing_x=u[:,:,0]+(w[:,:,1]-u[:,:,1])*(v[:,:,0]-u[:,:,0])/np.where(dy!=0,dy,1.)
    return bool(np.all(((mask & (crossing_x>w[:,:,0])).sum(0)%2)==1))


def _closure_chords(plan, points):
    labels, chords = [], []
    fasteners = {key: (link,) for key, link in plan.get("fasteners", {}).items()}
    for kind, groups in (("fastener", fasteners), ("zipper", plan.get("zippers", {}))):
        for key, links in groups.items():
            for station, (closed, _, anchors) in enumerate(links):
                if closed:
                    labels.append(dict(kind=kind, id=key, station=station))
                    chords.append([weights @ points[indices] for _, indices, weights in anchors])
    return labels, np.asarray(chords, dtype=float).reshape((-1, 2, 3))


def _validate(data,specs,*,construction=None):
    try:
        from mathutils.bvhtree import BVHTree
        if __package__:
            from .avatar_surface import closed_mesh_contains
        else:
            from avatar_surface import closed_mesh_contains
    except ImportError:
        return dict(verified=False,reasons=["需要 Blender 的网格 BVH 完成初摆可行性校验。"])
    x=data["x0_m"]
    f=data["tri"]
    body, body_tri = data["body_x_m"], data["body_tri"]
    skin=BVHTree.FromPolygons(body.tolist(),body_tri.tolist(),all_triangles=True)
    cloth=BVHTree.FromPolygons(x.tolist(),f.tolist(),all_triangles=True)
    body_pairs=len(cloth.overlap(skin))
    self_pairs=sum(1 for i,j in cloth.overlap(cloth) if i<j and not np.isin(f[i],f[j]).any())
    banks=[]
    for side in ("a","b"):
        banks.append(np.einsum("ij,ijk->ik",data[f"station_{side}_w"],x[data[f"station_{side}_idx"]]))
    regular = len(banks[0])
    closure_labels, closure_banks = _closure_chords(construction or {}, x)
    if closure_labels:
        banks = [np.concatenate((bank, closure_banks[:, side])) for side, bank in enumerate(banks)]
    crossing=[]
    for i,(a,b) in enumerate(zip(*banks)):
        delta=b-a
        distance=np.linalg.norm(delta)
        if distance>1e-9 and skin.ray_cast(a,delta/distance,distance)[0] is not None:
            crossing.append(i)
    # A finite chord entirely within a closed shell has no surface hit.
    # Check points for this case only, retaining two-sided contact on open meshes.
    unchecked = np.ones(len(banks[0]), dtype=bool)
    unchecked[crossing] = False
    midpoints = (banks[0][unchecked] + banks[1][unchecked]) * .5
    names = np.asarray(data["piece_names"])
    representatives = x[[np.flatnonzero(data["piece_id"] == i)[0] for i in range(len(names))]]
    inside = closed_mesh_contains(body, body_tri, skin, np.concatenate((representatives, midpoints)))
    inner_pieces = [str(name) for name in names[inside[:len(names)]]]
    buried = np.flatnonzero(unchecked)[inside[len(names):]].tolist()
    closure_hits = [closure_labels[row-regular] | {"contact": contact}
                    for rows, contact in ((crossing, "surface"), (buried, "interior"))
                    for row in rows if row >= regular]
    crossing = [row for row in crossing if row < regular]
    buried = [row for row in buried if row < regular]
    chords = sorted(crossing + buried)
    failed_rims=[]
    for spec in specs:
        if spec["region"] not in ("arm","leg") or spec.get("opening_rad",.15)>=np.pi:
            continue
        rim=x[spec["distal_idx"]]*1000
        if np.ptp(rim[:,2])>.01:
            failed_rims.append(spec["piece"])
            continue
        loop=horizontal_loop(data["body_x_m"]*1000,data["body_tri"],rim.mean(0))
        if not _encloses_boundary(rim[:,:2],np.asarray(loop["points_mm"])[:,:2]):
            failed_rims.append(spec["piece"])
    reasons=[]
    if body_pairs: reasons.append(f"布面与人台存在 {body_pairs} 对相交三角。")
    if self_pairs: reasons.append(f"布面存在 {self_pairs} 对无共同顶点的相交三角。")
    if crossing: reasons.append(f"{len(crossing)} 条加权缝站连线穿过人台表面。")
    if buried: reasons.append(f"{len(buried)} 条加权缝站连线位于闭合人台内部。")
    if closure_hits:
        first = closure_hits[0]
        reasons.append(f"{len(closure_hits)} 个闭合连接站与人台冲突，首处为「{first['id']}」第 {first['station']+1} 站。")
    if inner_pieces: reasons.append("裁片在人台内部："+"、".join(inner_pieces))
    if failed_rims: reasons.append("远端开口未完整包住人体截面："+"、".join(failed_rims))
    return dict(verified=True,cloth_body_pairs=body_pairs,cloth_cloth_pairs=self_pairs,
                seam_chords=len(chords),offending_station_rows=chords,
                crossing_station_rows=crossing,interior_station_rows=buried,
                closure_chords=len(closure_hits),offending_closure_stations=closure_hits,
                interior_pieces=inner_pieces,failed_rims=failed_rims,reasons=reasons)


def preview_arrangement(data,specs,*,clearance_m=.011):
    """Build a detached preview; candidates never modify the active placement."""
    specs=list(specs)
    if not specs:
        raise ValueError("请先指定需要摆位的裁片。")
    candidate,report=_candidate(data,specs,clearance_m=clearance_m)
    checks=_validate(candidate,specs)
    report.update(checks=checks,eligible=checks["verified"] and not checks["reasons"],
                  applied=False,status="preview")
    return candidate,report


def arrange(data,specs,*,clearance_m=.011):
    """Return the original input on any failed feasibility check, with the reason."""
    try:
        candidate,report=preview_arrangement(data,specs,clearance_m=clearance_m)
    except (ValueError,KeyError,IndexError,FloatingPointError) as exc:
        return data,dict(eligible=False,applied=False,status="retained",checks={"verified":False,"reasons":[str(exc)]})
    if not report["eligible"]:
        report["status"]="retained"
        return data,report
    report.update(applied=True,status="applied")
    return candidate,report


