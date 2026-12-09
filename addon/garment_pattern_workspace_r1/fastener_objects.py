"""Renderable buttons and worked buttonholes attached to material triangles.

Fasteners share their templates. A worked eye has its own deformable thread mesh.
Dimensions in the library meshes are relative to the specified button diameter
or buttonhole length. The local front of a hardware template is +Z.
"""
from dataclasses import dataclass, field
from math import cos, pi, radians, sin, tau

import bpy
from bpy.app.handlers import persistent
from bpy.props import CollectionProperty, PointerProperty, StringProperty
from mathutils import Matrix, Vector
from mathutils.geometry import delaunay_2d_cdt

from . import api, embroidery_surface, internal_surface, live_cloth, piece_mesh, worked_holes


MARK = 'gpw_fastener_geometry_v1'
ID = 'gpw_fastener_id'
ROLE = 'gpw_fastener_role'
_cache = {}


class _Geometry:
    def __init__(self):
        self.xyz = []
        self.faces = []
        self.materials = []

    def point(self, xyz):
        self.xyz.append(tuple(xyz))
        return len(self.xyz)-1

    def face(self, indices, material=0):
        self.faces.append(tuple(indices))
        self.materials.append(material)

    def bridge(self, first, second, material=0, reverse=False):
        for i, index in enumerate(first):
            j = (i+1) % len(first)
            face = (index, first[j], second[j], second[i])
            self.face(face[::-1] if reverse else face, material)

    def tube(self, points, radius, material, *, closed=False, sides=8):
        points = [Vector(p) for p in points]
        rings = []
        for i, center in enumerate(points):
            prev = points[(i-1) % len(points)] if closed or i else center
            after = points[(i+1) % len(points)] if closed or i+1 < len(points) else center
            tangent = (after-prev).normalized()
            basis = Vector((0,0,1)) if abs(tangent.z)<.85 else Vector((0,1,0))
            u = tangent.cross(basis).normalized()
            v = tangent.cross(u)
            rings.append([self.point(center+radius*(u*cos(tau*j/sides)+v*sin(tau*j/sides)))
                          for j in range(sides)])
        for i in range(len(rings)-1):
            self.bridge(rings[i],rings[i+1],material)
        if closed:
            self.bridge(rings[-1],rings[0],material)
        else:
            self.face(reversed(rings[0]),material)
            self.face(rings[-1],material)


def _ring(x,y,r,n):
    return [(x+r*cos(i*tau/n),y+r*sin(i*tau/n)) for i in range(n)]


def _button(g):
    holes = [(x,y) for x in (-.127,.127) for y in (-.127,.127)]
    loops = [_ring(0,0,.471,64)] + [_ring(x,y,.084,20) for x,y in holes]
    uv, borders, indices = [], [], []
    for points in loops:
        ids = list(range(len(uv),len(uv)+len(points)))
        indices.append(ids)
        uv.extend(Vector(p) for p in points)
        borders.extend((a,ids[(i+1)%len(ids)]) for i,a in enumerate(ids))
    # Constrained triangles preserve the five exact borders. The inner faces
    # are removed before bridging the upper and lower hole rims.
    points, _, tris, *_ = delaunay_2d_cdt(uv,borders,[],0,1e-7)
    lookup = {(round(p.x,6),round(p.y,6)):i for i,p in enumerate(points)}
    rims = [[lookup[round(p[0],6),round(p[1],6)] for p in ring] for ring in loops]
    top = [g.point((p.x,p.y,.11)) for p in points]
    bottom = [g.point((p.x,p.y,.014)) for p in points]
    for tri in tris:
        centroid = sum((points[i] for i in tri), Vector((0,0)))/len(tri)
        if any((centroid.x-x)**2+(centroid.y-y)**2 < .083**2 for x,y in holes):
            continue
        g.face([top[i] for i in tri])
        g.face([bottom[i] for i in reversed(tri)])
    def layer(x,y,r,n,z):
        return [g.point((a,b,z)) for a,b in _ring(x,y,r,n)]
    outer = rims[0]
    lower, upper = layer(0,0,.5,64,.035), layer(0,0,.5,64,.089)
    for a,b in (([bottom[i] for i in outer],lower),(lower,upper),(upper,[top[i] for i in outer])):
        g.bridge(a,b)
    for (x,y),rim in zip(holes,rims[1:]):
        low,high = layer(x,y,.071,20,.026),layer(x,y,.071,20,.094)
        for a,b in (([bottom[i] for i in rim],low),(low,high),(high,[top[i] for i in rim])):
            g.bridge(a,b,reverse=True)
    for y in (-.127,.127):
        g.tube([(-.127,y,.018),(-.127,y,.102),(-.107,y,.132),(-.065,y,.141),
                (.065,y,.141),(.107,y,.132),(.127,y,.102),(.127,y,.018)],.015,1)


def _buttonhole(g, *, opened=False):
    r = .047
    half = .5 - worked_holes.TIP_RADIUS if opened else .434
    path = []
    for x,begin in ((half,-pi/2),(-half,pi/2)):
        path.extend((x+r*cos(begin+pi*i/14),r*sin(begin+pi*i/14),.010) for i in range(15))
    g.tube(path,.014,1,closed=True)
    for sign in (-1,1):
        for i in range(39):
            x = -half+2*half*i/38
            g.tube([(x-.005,sign*(r-.017),.003),(x,sign*r,.025),
                    (x+.005,sign*(r+.017),.003)],.0075,0,sides=6)
    for x,begin in ((half,-pi/2),(-half,pi/2)):
        for i in range(1,10):
            a=begin+pi*i/10
            g.tube([(x+rad*cos(a),rad*sin(a),z) for rad,z in
                    ((r-.016,.003),(r,.025),(r+.016,.003))],.007,0,sides=6)


def _stem(g):
    # Unit-length, slender doubled thread from cloth to the disc underside.
    for side in (-1,1):
        g.tube([(side*.024,0.,0.),(side*.013,.009,.4),(side*.03,0.,1.)],.014,1)


def _material(key):
    mat = next((m for m in bpy.data.materials if m.get(MARK)==key),None)
    if mat is not None:
        return mat
    configs = {'shell':('纽扣 · 深青树脂',(.025,.17,.19,1),.27),
               'thread':('纽扣 · 象牙缝线',(.82,.64,.38,1),.68),
               'silk':('扣眼 · 青色绣线',(.075,.32,.35,1),.48),
               'cord':('扣眼 · 深色芯线',(.032,.11,.12,1),.68)}
    name,color,rough=configs[key]
    mat=bpy.data.materials.new(name)
    mat[MARK]=key
    mat.diffuse_color=color
    mat.use_nodes=True
    shader=mat.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value=color
    shader.inputs['Roughness'].default_value=rough
    return mat


def _mesh(role):
    found=next((m for m in bpy.data.meshes if m.get(MARK)==role),None)
    if found is not None:
        return found
    build,title={'BUTTON':(_button,'四孔树脂纽扣'),'HOLE':(_buttonhole,'锁眼绣线'),
                 'WORKED_TEMPLATE':(_buttonhole,'实槽绣线原型'),
                 'STEM':(_stem,'纽扣缝脚')}[role]
    g=_Geometry()
    if role == 'WORKED_TEMPLATE':
        build(g, opened=True)
    else:
        build(g)
    mesh=bpy.data.meshes.new(title)
    mesh.from_pydata(g.xyz,[],g.faces)
    eye = role in ('HOLE', 'WORKED_TEMPLATE')
    mesh.materials.append(_material('silk' if eye else 'shell'))
    mesh.materials.append(_material('cord' if eye else 'thread'))
    mesh.polygons.foreach_set('material_index',g.materials)
    # Keep the broad milled faces planar; smooth their narrow rolled rims independently.
    smooth=[not (role=='BUTTON' and material==0 and
                 max(g.xyz[i][2] for i in face)-min(g.xyz[i][2] for i in face)<1e-8)
            for face,material in zip(g.faces,g.materials)]
    mesh.polygons.foreach_set('use_smooth',smooth)
    from . import thickness
    thickness.ensure_box_uv(mesh)
    mesh.update()
    mesh[MARK]=role
    return mesh


class GPW_HardwareTemplate(bpy.types.PropertyGroup):
    ident: StringProperty()
    source: PointerProperty(type=bpy.types.Object)
    snapshot: PointerProperty(type=bpy.types.Mesh)


def template(scene, ident):
    return next((p for p in getattr(scene,'gpw_hardware_templates',()) if p.ident==ident),None)


def _snapshot(scene,source):
    for item in scene.gpw_hardware_templates:
        if item.source==source and item.snapshot is not None:
            return item.snapshot
    deps=bpy.context.evaluated_depsgraph_get()
    evaluated=source.evaluated_get(deps)
    mesh=bpy.data.meshes.new_from_object(evaluated,preserve_all_data_layers=True,depsgraph=deps)
    try:
        coords=[v.co.copy() for v in mesh.vertices]
        if not coords or not len(mesh.polygons):
            raise ValueError('五金模板需要可渲染的网格面。')
        low=Vector(tuple(min(p[i] for p in coords) for i in range(3)))
        high=Vector(tuple(max(p[i] for p in coords) for i in range(3)))
        diameter=max(high.x-low.x,high.y-low.y)
        if diameter<=1e-9:
            raise ValueError('模板的局部 XY 扣面需要有效宽度。')
        center=Vector(((low.x+high.x)/2,(low.y+high.y)/2,low.z))
        mesh.transform(Matrix.Scale(1/diameter,4) @ Matrix.Translation(-center))
        mesh.name='纽扣模板 · '+source.name
        mesh[MARK]='CUSTOM'
        mesh.update()
        return mesh
    except Exception:
        bpy.data.meshes.remove(mesh)
        raise


def set_template(scene, ident, source):
    part=api.view(scene).get('fasteners',{}).get(ident)
    if not part or part['kind']!='BUTTON':
        raise ValueError('请先选择需要更换五金的纽扣。')
    if source is not None and (source.type!='MESH' or source.get(ID)):
        raise ValueError('请选择单独的网格模板。')
    mesh=_snapshot(scene,source) if source is not None else None
    items=scene.gpw_hardware_templates
    current=template(scene,ident)
    if mesh is None:
        if current:
            items.remove(next(i for i,p in enumerate(items) if p.ident==ident))
    else:
        current=current or items.add()
        current.ident,current.source,current.snapshot=ident,source,mesh
    sync(scene)


@dataclass
class _State:
    collection: object = None
    objects: dict = field(default_factory=dict)
    charts: dict = field(default_factory=dict)
    bindings: dict = field(default_factory=dict)
    embroidery: dict = field(default_factory=dict)


def _collection(scene):
    stack = list(scene.collection.children)
    while stack:
        col = stack.pop(0)
        if col.get(MARK) == 'COLLECTION':
            return col
        stack.extend(col.children)
    return None


def _static_surface(scene,doc,pid):
    obj=piece_mesh.object_for(scene,pid)
    if obj is not None and obj.data.attributes.get(piece_mesh.REST_ATTRIBUTE):
        rest=piece_mesh._rest(obj.data)
        chart=tuple(zip(rest[::3],rest[1::3]))
        faces=piece_mesh._triangles(obj.data)
        tri=tuple(zip(faces[::3],faces[1::3],faces[2::3]))
        if tri:
            return ([obj.matrix_world @ v.co for v in obj.data.vertices],
                    internal_surface._Chart(chart,tri),doc['pieces'][pid])
    return internal_surface._surface(scene,doc,pid)


def _surface(scene,doc,pid,run,cache):
    if run is None:
        saved=cache.charts.get(pid)
        if saved is None or saved[0]!='static':
            saved=cache.charts[pid]=('static',_static_surface(scene,doc,pid))
        return saved[1]
    current=run.surfaces.get(pid)
    if current is None:
        return None
    points,faces=current
    paper=run.material_charts.get(pid)
    if paper is None or not len(paper) or not len(faces):
        return None
    saved=cache.charts.get(pid)
    if saved is None or saved[0]!='live' or saved[1] is not paper or saved[2] is not faces:
        saved=cache.charts[pid]=('live',paper,faces,internal_surface._Chart(paper,faces))
    return points,saved[3],doc['pieces'][pid]


def _frame(record,surface,cache):
    if surface is None or not record['valid']:
        return None
    if record.get('worked'):
        from .worked_holes import shores
        frames = [_frame(dict(record,id=(record['id'],i),xy=xy,worked=False),surface,cache)
                  for i,xy in enumerate(shores(record))]
        if any(m is None for m in frames):
            return None
        rotation=frames[0].to_quaternion().slerp(frames[1].to_quaternion(),.5)
        result=rotation.to_matrix().to_4x4()
        result.translation=(frames[0].translation+frames[1].translation)*.5
        return result
    points,chart,piece=surface
    ident=record['id']
    xy=tuple(record['xy'])
    bound=cache.bindings.get(ident)
    if bound is None or bound[0] is not chart or bound[1]!=xy:
        binding=chart.point(xy,piece)
        if not binding:
            return None
        indices,weights=binding
        a,b,c=[chart.paper[i] for i in indices]
        ux,uy=b[0]-a[0],b[1]-a[1]
        vx,vy=c[0]-a[0],c[1]-a[1]
        det=ux*vy-uy*vx
        if abs(det)<1e-12:
            return None
        bound=cache.bindings[ident]=(chart,xy,indices,weights,(vy/det,-uy/det,-vx/det,ux/det))
    _,_,indices,weights,(u,v,s,t)=bound
    a,b,c=(Vector(points[i]) for i in indices)
    pos=a*weights[0]+b*weights[1]+c*weights[2]
    one,two=b-a,c-a
    dx,dy=one*u+two*v,one*s+two*t
    z=dx.cross(dy)
    angle=radians(record['angle_deg'])
    x=dx*cos(angle)+dy*sin(angle)
    if z.length_squared<1e-20 or x.length_squared<1e-20:
        return None
    x.normalize()
    z.normalize()
    y=z.cross(x).normalized()
    mat=Matrix((x,y,z)).transposed().to_4x4()
    mat.translation=pos
    return mat


def _cleanup_data():
    for mesh in list(bpy.data.meshes):
        if mesh.get(MARK) and mesh.users==0:
            bpy.data.meshes.remove(mesh)
    for mat in list(bpy.data.materials):
        if mat.get(MARK) and mat.users==0:
            bpy.data.materials.remove(mat)


def _instances_present(scene, cache):
    """Users can unlink the managed collection or delete individual instances."""
    try:
        collection = cache.collection
        if collection is None or scene.collection.children.get(collection.name) != collection:
            return False
        return all(collection.objects.get(ob.name) == ob for ob in cache.objects.values())
    except ReferenceError:
        # Blender invalidates the Python RNA wrapper on an actual deletion.
        return False


def _unlinked_instance(previous, key):
    # Removing a collection can leave its objects as zero-collection datablocks.
    # Relinking preserves instance identity and avoids manufacturing duplicates.
    ob = previous.get(key)
    try:
        if ob is not None and not ob.users_collection and (ob.get(ID), ob.get(ROLE)) == key:
            return ob
    except ReferenceError:
        pass
    return None


def sync(scene,document=None,*,pose_only=False):
    """Reconcile committed fasteners or move the instances after a published cloth step."""
    doc=api.view(scene) if document is None else document
    parts=doc.get('fasteners',{})
    uid=scene.session_uid
    cache=_cache.get(uid)
    if not parts and cache is None and _collection(scene) is None:
        return
    if cache is None:
        cache=_cache[uid]=_State()
        pose_only=False
    elif pose_only and not _instances_present(scene, cache):
        pose_only=False
    if not pose_only:
        previous=cache.objects
        cache.collection=_collection(scene)
        if parts and cache.collection is None:
            cache.collection=bpy.data.collections.new('服装 · 开合件')
            cache.collection[MARK]='COLLECTION'
            scene.collection.children.link(cache.collection)
        cache.objects={}
        cache.bindings.clear()
        cache.charts.clear()
        cache.embroidery.clear()
        for ob in list(cache.collection.objects) if cache.collection else ():
            key=(ob.get(ID),ob.get(ROLE))
            if None in key:
                continue
            if key[0] not in parts or (key[1]=='STEM' and parts[key[0]]['kind']!='BUTTON'):
                bpy.data.objects.remove(ob,do_unlink=True)
            else:
                cache.objects[key]=ob
        styles_collection=getattr(scene,'gpw_hardware_templates',())
        for i in reversed(range(len(styles_collection))):
            if styles_collection[i].ident not in parts:
                styles_collection.remove(i)
        styles={p.ident:p.snapshot for p in styles_collection if p.snapshot is not None}
        for ident,rec in parts.items():
            roles=(rec['kind'],'STEM') if rec['kind']=='BUTTON' else ('HOLE',)
            for role in roles:
                key=ident,role
                ob=cache.objects.get(key)
                if ob is None:
                    ob=_unlinked_instance(previous,key)
                mesh=styles.get(ident) if role=='BUTTON' else None
                if role=='HOLE' and rec.get('worked'):
                    current = ob.data if ob is not None else None
                    if current is not None and current.get(MARK)=='WORKED_INSTANCE' and current.attributes.get(embroidery_surface.REST):
                        mesh = current.copy() if current.users > 1 else current
                    else:
                        mesh = embroidery_surface.editable_eye_mesh(_mesh('WORKED_TEMPLATE'))
                        mesh[MARK]='WORKED_INSTANCE'
                if mesh is None:
                    mesh=_mesh(role)
                name=rec['name']+(' · 缝脚' if role=='STEM' else '')
                if key not in cache.objects:
                    if ob is None:
                        ob=bpy.data.objects.new(name,mesh)
                        ob[ID],ob[ROLE]=key
                    cache.collection.objects.link(ob)
                    cache.objects[key]=ob
                if ob.data!=mesh:
                    ob.data=mesh
                if ob.name!=name and not ob.name.startswith(name+'.'):
                    ob.name=name
        if not parts:
            if cache.collection and not len(cache.collection.objects) and not len(cache.collection.children):
                bpy.data.collections.remove(cache.collection)
            _cache.pop(uid,None)
            _cleanup_data()
            return
        _cleanup_data()
    run=live_cloth._session(scene)
    surfaces={}
    for ident,rec in parts.items():
        pid=rec['piece']
        if pid not in surfaces:
            surfaces[pid]=_surface(scene,doc,pid,run,cache) if pid in doc['pieces'] else None
        frame=_frame(rec,surfaces[pid],cache)
        diameter=rec['size_mm']*.001
        foot=rec['stem_mm']*.001
        for role in (('BUTTON','STEM') if rec['kind']=='BUTTON' else ('HOLE',)):
            ob=cache.objects.get((ident,role))
            if ob is None:
                continue
            hidden=frame is None or (role=='STEM' and foot<=0)
            has_published = bool(scene.get('gpw_precise_static_review') or scene.get('gpw_precise_motion_review'))
            hide_render_flag = hidden or has_published
            if ob.hide_render!=hide_render_flag:
                ob.hide_render=hide_render_flag
            if ob.hide_viewport!=hidden:
                ob.hide_viewport=hidden
            if hidden:
                continue
            lift=foot if role=='BUTTON' else .00004 if role=='HOLE' else 0.
            height=foot if role=='STEM' else diameter
            mat=frame @ Matrix.Translation((0,0,lift)) @ Matrix.Diagonal((diameter,diameter,height,1.))
            ob.matrix_world=mat
            if role=='HOLE' and rec.get('worked'):
                points, chart, _ = surfaces[pid]
                bind = cache.embroidery.get(ident)
                params = (tuple(rec['xy']), rec['angle_deg'], rec['size_mm'])
                if bind is None or bind.chart is not chart or bind.mesh != ob.data or bind.parameters != params:
                    bind = cache.embroidery[ident] = embroidery_surface.Binding(ob.data, chart, rec)
                bind.write(points, mat)


@persistent
def _restore(*_):
    _cache.clear()
    for scene in bpy.data.scenes:
        if scene.get(api.DOCUMENT_KEY) or _collection(scene):
            sync(scene)


@persistent
def _save(*_):
    for scene in bpy.data.scenes:
        if scene.session_uid in _cache or _collection(scene):
            sync(scene)


def _after_register():
    if not hasattr(bpy.data, 'scenes'):
        return .05
    _restore()
    return None


def _zipper_metal_material():
    from . import fabric_materials
    name = '服装 · 金属拉链材质'
    mat = bpy.data.materials.get(name)
    if mat is None or int(mat.get('gpw_zipper_shader_v', 0)) < 2:
        # B-03 calibrated satin antique-brass: balanced luminance & specular across Cycles and EEVEE Next.
        mat = fabric_materials.make_hardware_material(
            name, color_hex='#7A633E', roughness=0.43, metallic=0.28, specular=0.42, coat=0.06,
        )
        mat[MARK] = 'ZIPPER_MAT'
        mat['gpw_zipper_shader_v'] = 2
    return mat


def build_zipper_geometry(
    pts_a,
    pts_b,
    normals,
    *,
    closed=True,
    slider_ratio=None,
    open_from_end=True,
    tooth_mm=3.5,
    surface_lift_m=0.0005,
):
    """Build world-space (vertices, faces) for metallic zipper teeth, bottom stop & slidable puller slider.

    Supports live partial opening (`slider_ratio` in [0.0, 1.0]):
      - Engaged stations draw interlocked centerline teeth (2 paired half-teeth per station)
      - Open stations draw separated left/right teeth rails riding flush on edges A and B
      - Constant vertex count per frame guarantees smooth shape-key playback across motion clips!
    """
    import numpy as np
    pa = np.asarray(pts_a, dtype=np.float64)
    pb = np.asarray(pts_b, dtype=np.float64)
    nrms = np.asarray(normals, dtype=np.float64)
    n = min(len(pa), len(pb), len(nrms))
    if n < 2:
        return [], []
    if slider_ratio is None:
        sr = 1.0 if closed else 0.0
    else:
        sr = max(0.0, min(1.0, float(slider_ratio)))
        if not closed:
            sr = 0.0
    verts = []
    faces = []

    def _add_box(center, ux, uy, uz, sx, sy, sz):
        base = len(verts)
        for dx in (-0.5 * sx, 0.5 * sx):
            for dy in (-0.5 * sy, 0.5 * sy):
                for dz in (-0.5 * sz, 0.5 * sz):
                    p = center + dx * ux + dy * uy + dz * uz
                    verts.append((float(p[0]), float(p[1]), float(p[2])))
        for q in (
            (0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
            (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3),
        ):
            faces.append(tuple(base + idx for idx in q))

    def _frame_at(arr_p, idx):
        nxt = min(n - 1, idx + 1)
        prv = max(0, idx - 1)
        tan = arr_p[nxt] - arr_p[prv]
        tlen = float(np.linalg.norm(tan))
        uy = tan / tlen if tlen > 1e-8 else np.array([0.0, 0.0, 1.0])
        uz = nrms[idx]
        ulen = float(np.linalg.norm(uz))
        uz = uz / ulen if ulen > 1e-8 else np.array([0.0, -1.0, 0.0])
        ux = np.cross(uy, uz)
        xlen = float(np.linalg.norm(ux))
        if xlen < 1e-8:
            ux = np.array([1.0, 0.0, 0.0])
        else:
            ux = ux / xlen
        uz = np.cross(ux, uy)
        return ux, uy, uz

    t_w = tooth_mm * 0.001
    t_h = tooth_mm * 0.00055
    t_d = tooth_mm * 0.00065
    lift = float(surface_lift_m) + t_d * 0.60

    slider_idx = int(round(sr * (n - 1))) if open_from_end else int(round((1.0 - sr) * (n - 1)))
    slider_idx = max(0, min(n - 1, slider_idx))
    stop_idx = 0 if open_from_end else (n - 1)

    for i in range(n):
        frac = i / max(n - 1, 1)
        engaged = (sr > 1e-4) and ((frac <= sr + 1e-6) if open_from_end else (frac >= (1.0 - sr) - 1e-6))
        if engaged:
            ux, uy, uz = _frame_at(0.5 * (pa + pb), i)
            mid = 0.5 * (pa[i] + pb[i]) + uz * lift
            # Always emit 2 interlocked half-teeth so vertex count matches open stations 1:1
            _add_box(mid - (t_w * 0.24) * ux - (t_h * 0.28) * uy, ux, uy, uz, t_w * 0.52, t_h * 0.85, t_d)
            _add_box(mid + (t_w * 0.24) * ux + (t_h * 0.28) * uy, ux, uy, uz, t_w * 0.52, t_h * 0.85, t_d)
        else:
            ux_a, uy_a, uz_a = _frame_at(pa, i)
            ux_b, uy_b, uz_b = _frame_at(pb, i)
            _add_box(pa[i] + uz_a * lift, ux_a, uy_a, uz_a, t_w * 0.52, t_h * 0.85, t_d)
            _add_box(pb[i] + uz_b * lift, ux_b, uy_b, uz_b, t_w * 0.52, t_h * 0.85, t_d)

    # Bottom stop box at fixed end
    ux_s, uy_s, uz_s = _frame_at(0.5 * (pa + pb), stop_idx)
    stop_pt = (0.5 * (pa[stop_idx] + pb[stop_idx])) if sr > 1e-4 else pa[stop_idx]
    _add_box(stop_pt + uz_s * (lift + t_d * 0.35), ux_s, uy_s, uz_s, t_w * 1.65, t_w * 1.45, t_d * 1.35)

    # Metallic slider body + angled hanging pull-tab at `slider_idx`!
    ux_p, uy_p, uz_p = _frame_at(0.5 * (pa + pb), slider_idx)
    sl_pt = (0.5 * (pa[slider_idx] + pb[slider_idx])) if sr > 1e-4 else pa[slider_idx]
    _add_box(sl_pt + uz_p * (lift + t_d * 0.95), ux_p, uy_p, uz_p, t_w * 2.15, t_w * 2.85, t_d * 2.25)
    tab_dir = (-uy_p * 0.92 + uz_p * 0.39)
    tab_dir /= max(float(np.linalg.norm(tab_dir)), 1e-8)
    tab_n = np.cross(ux_p, tab_dir)
    _add_box(sl_pt + uz_p * (lift + t_d * 2.15) - uy_p * (t_w * 2.45), ux_p, tab_dir, tab_n, t_w * 1.38, t_w * 3.85, t_d * 0.88)
    return verts, faces


def register():
    bpy.utils.register_class(GPW_HardwareTemplate)
    bpy.types.Scene.gpw_hardware_templates=CollectionProperty(type=GPW_HardwareTemplate)
    for handlers in (bpy.app.handlers.load_post,bpy.app.handlers.undo_post,bpy.app.handlers.redo_post):
        handlers.append(_restore)
    bpy.app.handlers.save_pre.append(_save)
    if hasattr(bpy.data, 'scenes'):
        _restore()
    elif not bpy.app.timers.is_registered(_after_register):
        bpy.app.timers.register(_after_register, first_interval=0.)


def unregister():
    if bpy.app.timers.is_registered(_after_register):
        bpy.app.timers.unregister(_after_register)
    for handlers in (bpy.app.handlers.load_post,bpy.app.handlers.undo_post,bpy.app.handlers.redo_post):
        if _restore in handlers:
            handlers.remove(_restore)
    if _save in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.remove(_save)
    _cache.clear()
    del bpy.types.Scene.gpw_hardware_templates
    bpy.utils.unregister_class(GPW_HardwareTemplate)

