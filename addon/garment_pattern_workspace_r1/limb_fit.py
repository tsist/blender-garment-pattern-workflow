"""Fit an open sleeve arrangement to three evaluated avatar surface picks, in mm."""
import math
from types import SimpleNamespace

import numpy as np
from mathutils.bvhtree import BVHTree

from . import body_section, cloth_crossing, geometry, mesh_geometry, piece_mesh, section_geometry, wrap_chart


_DIRECTIONS = {"UP": (0., 1.), "DOWN": (0., -1.), "RIGHT": (1., 0.), "LEFT": (-1., 0.)}


def _unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1.e-8:
        raise ValueError("袖管方向不明确，请在同一手臂上分开选取腕、肘和上臂。")
    return vector / length


def _basis(normal):
    axis = np.eye(3)[np.argmin(abs(normal))]
    u = _unit(axis - normal * (normal @ axis))
    return np.column_stack((u, np.cross(normal, u), normal))


def _slice(mesh, pick, normal, *, on_surface):
    basis = _basis(normal)
    local = (mesh.vertices - pick) @ basis
    z = local[:, 2][mesh.triangles]
    faces = mesh.triangles[(z.min(1) <= 1.e-8) & (z.max(1) >= -1.e-8)]
    if not len(faces):
        raise ValueError("此处未切到人台，请重新选取手臂表面。")
    result = section_geometry.horizontal_loop(local, faces, (0., 0., 0.), ambiguity_mm=.001)
    ring = np.asarray(result["points_mm"])[:, :2]
    if on_surface:
        _, distance = body_section._nearest(result, (0., 0., 0.))
        if distance > .1:
            raise ValueError("拾取点未命中当前人台表面，请重选腕、肘、上臂。")
    # Area centroid is independent of ring traversal, vertex density and world axes.
    nxt = np.roll(ring, -1, axis=0)
    cross = ring[:, 0]*nxt[:, 1] - ring[:, 1]*nxt[:, 0]
    center = ((ring+nxt)*cross[:, None]).sum(0) / (3.*cross.sum())
    return pick + basis[:, :2] @ center, pick + ring @ basis[:, :2].T


def _connected(mesh, first, second, axis):
    # In the coordinate system of this arm segment reuse the girth tool's
    # mesh-topology proof. A connection through the torso above the slab is excluded.
    basis = _basis(axis)
    vertices = (mesh.vertices-first) @ basis
    triangles = mesh.triangles
    z = vertices[:, 2][triangles]
    local = body_section._Mesh((), vertices, triangles, "", z.min(1), z.max(1), 1.e-8)
    endpoint = (second-first) @ basis
    a = local.section((0., 0., 0.), include_source=True, ambiguity_mm=.001)
    b = local.section(endpoint, include_source=True, ambiguity_mm=.001)
    body_section._check_continuation(local, 0., endpoint[2], a, b)


def _limits(outline, height):
    a = outline
    b = np.roll(a, -1, axis=0)
    sel = (a[:, 1] > height) != (b[:, 1] > height)
    a, b = a[sel], b[sel]
    if not len(a):
        raise ValueError("这张净样在腕口到袖山之间没有连续横截线。")
    x = a[:, 0] + (height-a[:, 1])*(b[:, 0]-a[:, 0])/(b[:, 1]-a[:, 1])
    return float(x.min()), float(x.max())


def _outline(piece, along):
    points = np.concatenate([np.asarray(geometry.sample_edge(piece, i, tolerance=.08))[:-1]
                             for i in range(len(piece["edges"]))])
    across = np.array([along[1], -along[0]])
    chart = points @ np.column_stack((across, along))
    low, high = np.min(chart[:, 1]), np.max(chart[:, 1])
    length = float(high-low)
    if length < 1 or not np.isfinite(chart).all():
        raise ValueError("请选取有有效纵向长度的袖片净样。")
    chart[:, 1] -= low
    left, right = _limits(chart, length*1.e-6)
    crown_width = _limits(chart, length*(1.-1.e-6))
    if right-left < .05*np.ptp(chart[:, 0]) and crown_width[1]-crown_width[0] > 2.*(right-left):
        raise ValueError("所选方向的腕端近似尖点，请检查袖口到袖山的纸样方向。")
    center = .5*(left+right)
    chart[:, 0] -= center
    return across*center+along*low, chart, length


def _axes(centers):
    lower = _unit(centers[1]-centers[0])
    upper = _unit(centers[2]-centers[1])
    if lower@upper < -.78:
        raise ValueError("三个拾取点形成近乎折返的路径，请按同一手臂的腕、肘、上臂顺序重新拾取。")
    return np.asarray((lower, _unit(lower+upper), upper))


def _transport(outer, previous, normal):
    # Shortest rotation of the transverse frame along a changing normal.
    axis = np.cross(previous, normal)
    rotated = outer + np.cross(axis, outer) + np.cross(axis, np.cross(axis, outer))/(1.+previous@normal)
    return _unit(rotated-normal*(rotated@normal))


def _ellipse(ring, center, normal, outer, clearance):
    tangent = np.cross(normal, outer)
    xy = (ring-center) @ np.column_stack((outer, tangent))
    axes = np.max(abs(xy), axis=0)
    if axes.min() < .1:
        raise ValueError("手臂截面退化，请选择截线闭合的部位。")
    # A homothetic expansion by 1+clearance/min_axis contains the Euclidean
    # clearance offset of the entire enclosing ellipse, including its diagonal.
    axes *= np.linalg.norm(xy/axes, axis=1).max()
    return axes*(1.+clearance/axes.min())


def _inside(tree, point, normal):
    # The arm can be mirrored or have reversed winding. Ray parity uses
    # geometry only. A crossing-free, connected paper component needs one test.
    direction = _unit(normal)
    origin = np.asarray(point)
    for crossings in range(64):
        hit = tree.ray_cast(origin, direction)[0]
        if hit is None:
            return crossings % 2 != 0
        origin = np.asarray(hit) + direction*.001
    return True


def _mesh_clearance(world, faces, skin, clearance):
    triangles = world[faces]
    a = triangles[:,1] - triangles[:,0]
    b = triangles[:,2] - triangles[:,0]
    area = np.linalg.norm(np.cross(a,b),axis=1)
    if not np.isfinite(world).all() or np.any(area <= np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)*1.e-8):
        raise ValueError("袖面折后有退化三角，请调整褶角或粒距。")
    if skin is not None:
        cloth = BVHTree.FromPolygons(world.tolist(),faces.tolist(),all_triangles=True)
        if cloth.overlap(skin):
            raise ValueError("实际袖面与人台相交，请调整留距、卷绕方位或折叠初摆。")
    # Use the solver's material adjacency and positive-area coplanar predicate:
    # Blender's polygon BVH alone can omit fully coplanar overlapping faces.
    # Its shared-edge/shared-vertex exception preserves intentional hinges.
    group = SimpleNamespace(triangles=faces,pieces=(("sleeve",0,len(world)),))
    crossing = cloth_crossing.ClothCrossing(group,(("sleeve","sleeve"),))
    if len(crossing._intersections(world*.001)):
        raise ValueError("实际袖面上不相邻的三角发生自交，请调整褶角或卷绕方位。")
    if skin is None:
        return 0.
    if _inside(skin,world[0],np.array([.571,.243,.784])):
        raise ValueError("实际袖面落在人台内部，请重新试摆。")
    if not clearance:
        return 0.
    probes = np.vstack((world, world[faces].mean(axis=1)))
    gaps = (skin.find_nearest(point,clearance)[3] for point in probes)
    return max(0.,clearance-min((g for g in gaps if g is not None),default=clearance))


def _native_arrays(vertices_m, triangles):
    world = 1000.*np.asarray(vertices_m,dtype=float).reshape(-1,3)
    faces = np.asarray(triangles,dtype=int).reshape(-1,3)
    if not len(faces) or not len(world) or faces.min()<0 or faces.max()>=len(world):
        raise ValueError("摆袖校验缺少有效的原生三角网格。")
    return world,faces


def validate_self_native(vertices_m, triangles):
    """Reject invalid or self-crossing sleeve geometry at any placement."""
    world,faces = _native_arrays(vertices_m,triangles)
    _mesh_clearance(world,faces,None,0.)


def validate_native(scene, reference, vertices_m, triangles, *, clearance_mm=0.):
    """Check both the actual sleeve and the clearance against its fitted skin."""
    world,faces = _native_arrays(vertices_m,triangles)
    mesh = body_section._geometry(scene,reference,fresh=True)
    skin = BVHTree.FromPolygons(mesh.vertices.tolist(),mesh.triangles.tolist(),all_triangles=True)
    gap = _mesh_clearance(world,faces,skin,float(clearance_mm))
    if gap > .0001:
        raise ValueError(f"实际袖面距人台的净空不足 {gap:.3f} mm，请调整留距或姿态。")


def _fit_clearance(scene, piece, mesh, profile, upper, elbow, clearance):
    # Near the shoulder the arm/chest section ceases to be an isolated loop.
    # Guide the sleeve cap by opening the proximal ellipses; each trial retains
    # the complete transverse paper arc and undergoes a real triangle test.
    status = piece_mesh.status(scene, piece.get("id",""))
    spacing = status["requested_spacing_mm"] or status["spacing_mm"]
    surface = mesh_geometry.build(piece,spacing)
    xy = np.asarray(surface["xy"],dtype=np.float32)
    faces = np.asarray(surface["faces"],dtype=int)
    rest = np.column_stack((xy,np.zeros(len(xy),dtype=np.float32))).ravel()
    indices = faces.ravel()
    skin = BVHTree.FromPolygons(mesh.vertices.tolist(),mesh.triangles.tolist(),all_triangles=True)
    rows = profile["sections"]
    heights = np.asarray([r["material_y_mm"] for r in rows])
    radii = np.asarray([r["radii_mm"] for r in rows])
    # Mesh faces span chords rather than surface arcs. Reserve the sagitta
    # of a two-spacing chord at the local ellipse's smallest curvature radius.
    curvature = radii.min(axis=1)**2/radii.max(axis=1)
    chord_half = np.minimum(spacing,.8*curvature)
    sag = curvature - np.sqrt(curvature**2-chord_half**2)
    radii *= (1.+sag/radii.min(axis=1))[:,None]
    start = .5*(elbow + upper)
    end = .5*(upper + heights[-1])
    weight = np.clip((heights-start)/(end-start),0.,1.)
    folded = any(rec.get("arrange",True) for rec in piece.get("pleats",{}).values())
    correction_limit = clearance*.5 if folded else min(spacing*.1,clearance*.25)
    reason = "袖面净空不足。"
    for flare in (0.,.25,.5,.75,1.):
        axes = radii*(1.+flare*weight[:,None])
        for _ in range(3):
            for row,pair in zip(rows,axes):
                row["radii_mm"] = pair.tolist()
            # Use the exact native coordinate path, including float32 material
            # coordinates, material winding and post-placement pleat rotations.
            key = wrap_chart.profile_key(profile)
            try:
                wrap_chart.compiled(key).sample(xy,check_open=True)
                spatial = dict(wrap=profile,wrap_key=key,wrap_pivot=np.zeros(3),position=np.zeros(3),
                               rotation_columns=np.eye(3),bend=None)
                coords = piece_mesh._world_coordinates(spatial,rest,indices,piece,surface.get("pleat_stations"))
                world = np.asarray(coords,dtype=float).reshape(-1,3)*1000.
                gap = _mesh_clearance(world,faces,skin,clearance)
            except ValueError as exc:
                reason = str(exc)
                break
            if gap == 0.:
                return profile
            reason = f"实际袖面距人台的净空不足 {gap:.3f} mm。"
            if gap > correction_limit:
                break
            # At a bent elbow the nearest skin point may lie on a neighbouring
            # oblique section. Use its measured gap to correct small deficits.
            axes = axes*(1.+(1.5*gap+.05)/axes.min(axis=1))[:,None]
    raise ValueError(reason)


def fit(scene, reference, piece, picks_mm, *, paper_direction="UP", clearance_mm=8.,
        opening_mm=8., roll_deg=0.):
    """Build a serializable profile from three transient wrist/elbow/upper-arm picks."""
    if paper_direction not in _DIRECTIONS:
        raise ValueError("纸样方向请选择上、下、左或右。")
    try:
        picks = np.asarray(picks_mm, dtype=float)
        clearance, opening, roll = map(float,(clearance_mm,opening_mm,roll_deg))
    except (TypeError, ValueError) as exc:
        raise ValueError("请输入有效的三处人体表面点、净空、开口和转角。") from exc
    if picks.shape!=(3,3) or not np.isfinite(picks).all():
        raise ValueError("请按顺序选取腕、肘、上臂三个有效的人体表面点。")
    if not np.isfinite((clearance,opening,roll)).all() or min(clearance,opening)<0:
        raise ValueError("净空和开口须为非负有限毫米数，转角须为有限角度。")
    along = np.array(_DIRECTIONS[paper_direction])
    origin, chart, length = _outline(piece, along)
    mesh = body_section._geometry(scene, reference, fresh=True)
    centers = picks.copy()
    for _ in range(4):
        normals = _axes(centers)
        observations = [_slice(mesh,p,n,on_surface=True) for p,n in zip(picks,normals)]
        updated = np.asarray([item[0] for item in observations])
        shift = np.max(np.linalg.norm(updated-centers,axis=1))
        centers = updated
        if shift < .1:
            break
    for i in range(2):
        _connected(mesh,picks[i],picks[i+1],_unit(centers[i+1]-centers[i]))
    # An upper-arm cross section merged into the chest does not describe a sleeve.
    breadth = np.ptp(chart[:,0])
    sizes = [np.linalg.norm(ring-center,axis=1).max() for center,ring in observations]
    if max(sizes) > breadth*.56 or sizes[0] > sizes[2]*1.3:
        raise ValueError("拾取的截面不像同一袖片的腕到上臂，可能已与胸侧相连。")
    picked_d = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(centers,axis=0),axis=1))]
    if min(np.diff(picked_d)) < max(1.,length*.02) or picked_d[-1] >= length:
        raise ValueError("腕肘或肘上臂间距不适合该袖片净长，请核对纸样方向、袖口和上臂站。")
    # Recover additional real contours between picks, where a forearm muscle
    # can be wider than either end. Use interpolated picked skin, not world axes,
    # to select that side's loop even when two separate limbs share the plane.
    rings=[]
    for i in range(2):
        steps=max(1,min(20,math.ceil((picked_d[i+1]-picked_d[i])/20.)))
        for s in range(steps):
            t=s/steps
            if not s:
                rings.append((centers[i],normals[i],observations[i][1]))
                continue
            normal=_unit((1.-t)*normals[i]+t*normals[i+1])
            guess=(1.-t)*picks[i]+t*picks[i+1]
            center,contour=_slice(mesh,guess,normal,on_surface=False)
            estimated=(1.-t)*centers[i]+t*centers[i+1]
            if np.linalg.norm(center-estimated)>max(sizes[i:i+2]) or np.max(np.linalg.norm(contour-center,axis=1))>breadth*.56:
                raise ValueError("中途截面跳入其他肢体或躯干，请在清晰可分的手臂表面重新拾取。")
            rings.append((center,normal,contour))
    rings.append((centers[-1],normals[-1],observations[-1][1]))
    stations=np.r_[0.,np.cumsum([np.linalg.norm(b[0]-a[0]) for a,b in zip(rings,rings[1:])])]
    if stations[-1]>=length:
        raise ValueError("实际手臂中心线长于袖片，请降低上臂站或改用长度合适的袖片。")
    # Use the avatar's transverse side at the proximal station; transport the
    # same outward direction to the wrist so a bent elbow cannot flip the slit.
    radial=centers[-1]-mesh.vertices.mean(axis=0)
    outside=_unit(radial-normals[-1]*(radial@normals[-1]))
    outers=[outside]
    for i in range(len(rings)-2,-1,-1):
        outers.append(_transport(outers[-1],rings[i+1][1],rings[i][1]))
    outers.reverse()
    radii=[_ellipse(r,c,n,u,clearance) for (c,n,r),u in zip(rings,outers)]
    n=rings[-1][1]
    upper=float(stations[-1])
    for height in np.linspace(upper,length,6)[1:]:
        rings.append((centers[-1]+(height-upper)*n,n,None))
        outers.append(outers[-1])
        radii.append(radii[-1].copy())
    stations=np.r_[stations,np.linspace(upper,length,6)[1:]]
    sections=[]
    for i,(key,(center,normal,_),outer,axes) in enumerate(zip(stations,rings,outers,radii)):
        lo=stations[max(0,i-1)];hi=stations[min(len(stations)-1,i+1)]
        boundary=chart[(chart[:,1]>=lo)&(chart[:,1]<=hi),0]
        limits=[_limits(chart,np.clip(y,1.e-6*length,(1.-1.e-6)*length)) for y in (lo,hi)]
        extreme=max(np.max(np.abs(limits)),max(abs(boundary),default=0.))
        # The open ellipse is parameterized by physical arc length around the
        # common distal origin. It must accommodate asymmetric net widths too.
        a,b=axes
        h=((a-b)/(a+b))**2
        perimeter=math.pi*(a+b)*(1.+3.*h/(10.+math.sqrt(4.-3.*h)))
        axes=axes*max(1.,(2.*extreme+opening+.2)/perimeter)
        sections.append(dict(material_y_mm=float(key),center_mm=center.tolist(),normal=normal.tolist(),
                             outer=outer.tolist(),radii_mm=axes.tolist()))
    profile=dict(origin_xy=origin.tolist(),along_xy=along.tolist(),sections=sections,roll_deg=roll)
    verified = _fit_clearance(scene,piece,mesh,profile,upper,picked_d[1],clearance)
    verified["fitted_surface_signature"] = mesh.signature
    verified["fitted_clearance_mm"] = clearance
    return verified
