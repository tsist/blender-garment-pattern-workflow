"""Paper edge picking and material-space overlays for folds and pleats."""
from dataclasses import dataclass, replace
from math import dist, hypot
import bpy
import numpy as np

from . import live_cloth

from . import (canvas, dart_ui, geometry, gestures, internal_line_snap, internal_lines, internal_surface,
               internal_ui, pins, placement, placement_view, seam_ui, snapping, surface_pen_core, workspace)

FOLD = (.38, .89, 1., 1.)
RIDGE = (1., .68, .22, 1.)
CENTER = (.94, .89, .99, 1.)
NEW = (.46, 1., .62, 1.)
WARN = (1., .44, .31, 1.)
RIM = (.025, .04, .06, .95)


@dataclass(frozen=True)
class EdgePick:
    hit: seam_ui.Hit
    xy: tuple
    caption: str
    guides: tuple = ()

    def anchor(self):
        return dict(edge_id=self.hit.edge, along_mm=self.hit.mm)


def pick_edge(context, doc, pixel, pid='', origin=None, alt=False, reference=None):
    allowed = {(pid, edge['id']) for edge in doc['pieces'][pid]['edges']} if pid else None
    hit = seam_ui._pick(context, '2D', pixel, allowed=allowed)
    if not hit or workspace.is_locked(context, hit.piece, '2D'):
        return None
    piece = doc['pieces'][hit.piece]
    i = next(i for i, edge in enumerate(piece['edges']) if edge['id'] == hit.edge)
    curve = geometry._curve(piece, i)
    def candidate(mm, caption, guides=()):
        parameter = geometry.edge_parameter_at_distance(piece, i, mm)
        return EdgePick(replace(hit, mm=mm), tuple(curve.point(parameter)), caption, guides)

    if not alt:
        for mm, name in ((0., '起点'), (hit.length, '终点'), (.5*hit.length, '中点')):
            fixed = candidate(mm, name)
            at = internal_ui._paper_pixel(context, piece, fixed.xy)
            if at and dist(pixel, at) <= 7.:
                return fixed
        knots = [gestures.Knot(origin)] if origin is not None else []
        aim = internal_line_snap.aim(context, pixel, hit.piece, knots=knots, reference=reference)
        matches = []
        for guide in aim.alignment.guides if aim and aim.alignment else ():
            roots = internal_lines._projection_roots(curve, guide.origin.point, snapping._AXES[guide.axis])
            if roots is None:
                continue
            for t in roots:
                at = internal_ui._paper_pixel(context, piece, curve.point(t))
                if at and dist(at, pixel) <= 9.:
                    matches.append((dist(at, pixel), t, guide))
        if matches:
            _, t, guide = min(matches, key=lambda item: item[0])
            return candidate(geometry.edge_distance_at_parameter(piece, i, t),
                             canvas._DIRECTION_LABELS[guide.axis] + '对齐', (guide,))
    return candidate(hit.mm, '沿净边')


def side_at(context, piece, start, end, pixel):
    paper = canvas._paper(context.region, context.region_data, pixel)
    if paper is None:
        return None
    xy = snapping.subtract(paper, piece['layout'])
    if not pins._contains(piece, xy):
        return None
    dx, dy = snapping.subtract(end, start)
    offset = (dx*(xy[1]-start[1]) - dy*(xy[0]-start[0])) / max(1e-8,hypot(dx,dy))
    radius = canvas._pick_radius(context.region, context.region_data, pixel, paper)
    return ('LEFT' if offset > 0 else 'RIGHT') if abs(offset) > radius*.5 else None


def paths(context, doc, pid, line, role, *, trial=False):
    if role == '2D':
        piece = doc['pieces'][pid]
        return [[internal_ui._paper_pixel(context, piece, pt) for pt in line]]
    if trial:
        from . import pleat_ui
        d = pleat_ui.state(context.scene)
        candidate = d.preview.get('piece')
        pose = d.preview.get('placement',doc['placements'][pid])
        if candidate and any(r['arrange'] for r in candidate.get('pleats',{}).values()):
            _,shapes,_ = canvas._cached(context)
            surface = placement_view._surface(context.scene,pid,shapes[pid],dict(pose,piece=candidate,_pleat_trial=True),False)
            polylines = surface.chart.path(tuple(map(tuple,line)))
            return [[internal_ui._world_pixel(context,internal_surface._world(surface.world,bound))[0]
                     for bound in chain] for chain in polylines]
        return [[internal_ui._world_pixel(context,tuple(v*.001 for v in placement.map_point(pose,xy)))[0]
                 for xy in line]]
    world = internal_surface.paths(context.scene, doc, {'piece':pid, 'paths':[line]})
    return [[internal_ui._world_pixel(context, xyz)[0] for xyz in chain] for chain in world]


def _clip_depth(poly):
    """Clip homogeneous coordinates and view-space depth before perspective division."""
    for sign in (1., -1.):
        result = []
        for a,b in zip(poly, poly[1:]+poly[:1]):
            da,db = a[3]+sign*a[2], b[3]+sign*b[2]
            if da >= 0.:
                result.append(a)
            if (da < 0.) != (db < 0.):
                result.append(a+(b-a)*(da/(da-db)))
        poly = result
    return poly


class _FrontLayer:
    """Clip each material segment against projected cloth triangles at their actual depths."""
    def __init__(self, view, size, meshes, *, clip_to_region=False):
        self.matrix = np.asarray(view.perspective_matrix,dtype=float)
        self.eye_z = np.asarray(view.view_matrix,dtype=float)[2]
        self.perspective = view.is_perspective
        self.scale = np.asarray(size,dtype=float)*.5
        self.paths = {}
        batches = []
        for points,faces in meshes:
            if not len(faces):
                continue
            projected = self._transform(points)
            face_indices = np.asarray(faces)
            if clip_to_region:
                # Only triangles wholly past one viewport edge can be discarded. Leave room for picking and stroke caps.
                xy = projected[:,:2]
                limit = projected[:,3,None]*(1.+16./self.scale)
                out = ((xy[:,0]<-limit[:,0]).astype(np.uint8) |
                       ((xy[:,0]>limit[:,0]).astype(np.uint8)<<1) |
                       ((xy[:,1]<-limit[:,1]).astype(np.uint8)<<2) |
                       ((xy[:,1]>limit[:,1]).astype(np.uint8)<<3))
                reject = out[face_indices[:,0]] & out[face_indices[:,1]] & out[face_indices[:,2]]
                face_indices = face_indices[reject==0]
            triangles = projected[face_indices]
            w,z = triangles[:,:,3],triangles[:,:,2]
            within = (w+z >= 0.) & (w-z >= 0.)
            batches.append(triangles[within.all(axis=1)])
            crossing = ~within.all(axis=1) & ((w+z)>=0.).any(axis=1) & ((w-z)>=0.).any(axis=1)
            for triangle in triangles[crossing]:
                poly = _clip_depth(list(triangle))
                if len(poly)>2:
                    batches.append(np.asarray([[poly[0],poly[i],poly[i+1]] for i in range(1,len(poly)-1)]))
        tri = self._project(np.concatenate(batches)) if batches else np.empty((0,3,3))
        a,b,c = tri.transpose(1,0,2)
        ab,ac = b-a,c-a
        determinant = ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0]
        keep = abs(determinant)>1e-10
        ab,ac,det = ab[keep],ac[keep],determinant[keep]
        self.anchor = a[keep]
        self.u = np.stack((ac[:,1],-ac[:,0]),axis=1)/det[:,None]
        self.v = np.stack((-ab[:,1],ab[:,0]),axis=1)/det[:,None]
        self.depth = np.stack((ab[:,2],ac[:,2]),axis=1)
        self.lo = tri[keep,:,:2].min(axis=1)
        self.hi = tri[keep,:,:2].max(axis=1)
        self.cell_count = np.maximum(1,np.minimum(48,np.ceil(self.scale*2./64.).astype(int)))
        self.cell_size = self.scale*2./self.cell_count
        self.cell_bounds = None
        if len(self.anchor)>=400:
            lo,hi = self._cell(self.lo),self._cell(self.hi)
            sizes = hi-lo+1
            counts = sizes[:,0]*sizes[:,1]
            owners = np.repeat(np.arange(len(counts)),counts)
            local = np.arange(len(owners))-np.repeat(np.cumsum(counts)-counts,counts)
            cell = lo[owners,0]+local%sizes[owners,0]+self.cell_count[0]*(lo[owners,1]+local//sizes[owners,0])
            ordered = np.argsort(cell,kind='stable')
            self.cell_owners = owners[ordered]
            self.cell_bounds = np.searchsorted(cell[ordered],np.arange(int(np.prod(self.cell_count))+1))

    def _cell(self, xy):
        return np.clip(np.floor(xy/self.cell_size),0,self.cell_count-1).astype(int)

    def _candidates(self, a, b):
        low,high = np.minimum(a,b)-1e-7,np.maximum(a,b)+1e-7
        if self.cell_bounds is None:
            return np.flatnonzero(np.all((self.hi>=low) & (self.lo<=high),axis=1))
        (x0,y0),(x1,y1) = self._cell(np.stack((low,high)))
        blocks=[]
        for y in range(y0,y1+1):
            base=y*self.cell_count[0]
            blocks.append(self.cell_owners[self.cell_bounds[base+x0]:self.cell_bounds[base+x1+1]])
        ids=blocks[0] if x0==x1 and y0==y1 else np.unique(np.concatenate(blocks))
        return ids[np.all((self.hi[ids]>=low) & (self.lo[ids]<=high),axis=1)]

    def _transform(self, points):
        xyz = np.asarray(points,dtype=float)
        clip = xyz @ self.matrix[:,:3].T + self.matrix[:,3]
        return np.column_stack((clip,xyz @ self.eye_z[:3]+self.eye_z[3]))

    def _project(self, points):
        w = points[...,3]
        depth = 1./w if self.perspective else points[...,4]
        return np.concatenate(((points[...,:2]/w[...,None]+1.)*self.scale,depth[...,None]),axis=-1)

    def _intervals(self, a, b):
        use = self._candidates(a[:2],b[:2])
        if not len(use):
            return [(0.,1.)]
        origin,u,v,z = self.anchor[use],self.u[use],self.v[use],self.depth[use]
        bias = 2e-7*(max(a[2],b[2])**2 if self.perspective else 1.)
        def halfplanes(p):
            delta = p[:2]-origin[:,:2]
            s = np.einsum('ij,ij->i',delta,u)
            t = np.einsum('ij,ij->i',delta,v)
            return np.stack((s+1e-9,t+1e-9,1.-s-t+1e-9,origin[:,2]+s*z[:,0]+t*z[:,1]-p[2]-bias),axis=1)
        first,last = halfplanes(a),halfplanes(b)
        delta = last-first
        crossing = np.divide(-first,delta,out=np.zeros_like(first),where=delta!=0.)
        low = np.maximum(0.,np.max(np.where(delta>0.,crossing,-np.inf),axis=1))
        high = np.minimum(1.,np.min(np.where(delta<0.,crossing,np.inf),axis=1))
        hidden = (high>low) & ~np.any((first<0.) & (last<0.),axis=1)
        cursor = 0.
        visible = []
        for lo,hi in sorted(zip(low[hidden],high[hidden])):
            if lo>cursor+1e-8:
                visible.append((cursor,lo))
            cursor = max(cursor,hi)
            if cursor>=1.:
                break
        if cursor<1.-1e-8:
            visible.append((cursor,1.))
        return visible

    def segments(self, world_chain, reference=None):
        clip = self._transform(world_chain)
        chains = []
        for start,end in zip(clip,clip[1:]):
            near,far = 0.,1.
            for sign in (1.,-1.):
                da,db=start[3]+sign*start[2],end[3]+sign*end[2]
                if max(da,db)<0.:
                    far=-1.
                    break
                if min(da,db)<0.:
                    t=da/(da-db)
                    if da<0.: near=max(near,t)
                    else: far=min(far,t)
            if far<=near:
                continue
            a,b=self._project(np.asarray([start+(end-start)*t for t in (near,far)]))
            if np.max(abs(a[:2]-b[:2]))<1e-6:
                continue
            spans = self._intervals(a,b)
            if reference is not None and spans:
                exposed = reference._intervals(a,b)
                spans = [(max(i,k),min(j,l)) for i,j in spans for k,l in exposed if min(j,l)>max(i,k)]
            for lo,hi in spans:
                p,q = (tuple(a[:2]+(b[:2]-a[:2])*t) for t in (lo,hi))
                if chains and dist(chains[-1][-1],p)<1e-5:
                    chains[-1].append(q)
                else:
                    chains.append([p,q])
        return [chain for chain in chains if sum(dist(p,q) for p,q in zip(chain,chain[1:]))>=.5]


_layer_cache = {}
_ref_geometry = {}
_ref_views = {}


def _reference_changed(scene,depsgraph):
    if not hasattr(bpy.types.Scene,'gpw_pleat'):
        _ref_geometry.clear()
        _ref_views.clear()
        bpy.app.handlers.depsgraph_update_post.remove(_reference_changed)
        return
    changed={item.id.original.as_pointer() for item in depsgraph.updates
             if isinstance(item.id.original,bpy.types.Mesh) or item.is_updated_geometry}
    for key,(mesh_id,*_) in tuple(_ref_geometry.items()):
        if key in changed or mesh_id in changed:
            del _ref_geometry[key]


def _reference_layer(context,view,size,view_stamp):
    scene=context.scene
    name=surface_pen_core._reference_name(scene,None)
    if name is None:
        return None
    if _reference_changed not in bpy.app.handlers.depsgraph_update_post:
        _ref_geometry.clear()
        _ref_views.clear()
        bpy.app.handlers.depsgraph_update_post.append(_reference_changed)
    obj=surface_pen_core._evaluated_reference(scene,context,name)
    key=obj.original.as_pointer()
    mesh=obj.data
    entry=_ref_geometry.get(key)
    if entry is None or entry[1]!=mesh.as_pointer():
        mesh.calc_loop_triangles()
        xyz=np.empty(3*len(mesh.vertices),dtype='f')
        faces=np.empty(3*len(mesh.loop_triangles),dtype='i')
        mesh.vertices.foreach_get('co',xyz)
        mesh.loop_triangles.foreach_get('vertices',faces)
        entry=(obj.original.data.as_pointer(),mesh.as_pointer(),xyz.reshape(-1,3),faces.reshape(-1,3))
        if len(_ref_geometry)>=4 and key not in _ref_geometry:
            _ref_geometry.pop(next(iter(_ref_geometry)))
        _ref_geometry[key]=entry
    camera=(scene.session_uid,context.region.as_pointer())
    transform=tuple(tuple(r) for r in obj.matrix_world)
    cached=_ref_views.get(camera)
    stamp=(key,view_stamp,transform)
    if cached is None or cached[0]!=stamp or cached[1] is not entry:
        matrix=np.asarray(transform)
        xyz=entry[2]@matrix[:3,:3].T+matrix[:3,3]
        if len(_ref_views)>=4 and camera not in _ref_views:
            _ref_views.pop(next(iter(_ref_views)))
        cached=_ref_views[camera]=(stamp,entry,_FrontLayer(view,size,[(xyz,entry[3])],clip_to_region=True))
    return cached[2]


def _layer(context, doc, pid, trial):
    scene,view=context.scene,context.region_data
    ids=surface_pen_core._visible(doc,None,context)
    mode=live_cloth.state(scene)
    wrap_surface = None
    if mode==live_cloth.IDLE:
        displays=surface_pen_core._surfaces(scene,doc,ids,'PLACED',context)
        meshes={k:(s.world,s.triangles) for k,s in displays}
        if scene.gpw_ui.tool == "PLACE":
            from . import placement_ui
            current = placement_ui._trial(context)
            if current and current.mode == "PICK_LIMB" and current.piece == pid and current.valid:
                wrap_surface = next((surface for key, surface in displays if key == pid), None)
    else:
        meshes={k:pair for k,pair in live_cloth.surfaces(scene).items() if k in ids}
    candidate=None
    if trial:
        from . import pleat_ui
        preview=pleat_ui.state(scene).preview
        candidate=preview.get('piece')
        if candidate:
            _,shapes,_=canvas._cached(context)
            pose=preview.get('placement',doc['placements'][pid])
            s=placement_view._surface(scene,pid,shapes[pid],dict(pose,piece=candidate,_pleat_trial=True),False)
            meshes[pid]=s.world,s.triangles
    key=(scene.session_uid,context.region.as_pointer(),trial)
    size=(context.region.width,context.region.height)
    view_stamp=(tuple(float(x) for row in view.perspective_matrix for x in row),
                tuple(float(x) for row in view.view_matrix for x in row),size)
    reference=_reference_layer(context,view,size,view_stamp)
    stamp=(view_stamp,doc['revision'],mode,tuple((k,id(v),id(f)) for k,(v,f) in meshes.items()),reference)
    cached=_layer_cache.get(key)
    if cached is None or cached[0]!=stamp:
        sources=list(meshes.values())
        if len(_layer_cache)>=8 and key not in _layer_cache:
            _layer_cache.pop(next(iter(_layer_cache)))
        cached=_layer_cache[key]=(stamp,_FrontLayer(view,size,sources),meshes)
    return cached[1],candidate,reference,wrap_surface


def _visible_paths(context, doc, pid, line, role, layer_data):
    if role=='2D':
        return paths(context,doc,pid,line,role)
    layer,candidate,reference,wrap_surface=layer_data
    key=(pid,tuple(map(tuple,line)))
    if key not in layer.paths:
        if wrap_surface is not None and hasattr(wrap_surface, "chart"):
            # Bind the fold and its end marks to the same visible trial triangles used for occlusion.
            curves = [[internal_surface._world(wrap_surface.world, bound) for bound in chain]
                      for chain in wrap_surface.chart.path(key[1])]
        elif candidate is None:
            curves=internal_surface.paths(context.scene,doc,{'piece':pid,'paths':[line]})
        else:
            from . import pleat_ui
            pose=pleat_ui.state(context.scene).preview.get('placement',doc['placements'][pid])
            _,shapes,_=canvas._cached(context)
            surface=placement_view._surface(context.scene,pid,shapes[pid],dict(pose,piece=candidate,_pleat_trial=True),False)
            if hasattr(surface,'chart'):
                curves=[[internal_surface._world(surface.world,b) for b in chain] for chain in surface.chart.path(key[1])]
            else:
                curves=[[tuple(v*.001 for v in placement.map_point(pose,xy)) for xy in line]]
        layer.paths[key]=[segment for curve in curves for segment in layer.segments(curve,reference)]
    return layer.paths[key]


def pick_fold(context, doc, pixel, role):
    candidates = []
    hit = None
    layer_data = None
    for pid, piece in doc['pieces'].items():
        guides = piece.get('pleat_guides', {})
        if not guides or not workspace.is_visible(context,pid,role) or workspace.is_locked(context,pid,role):
            continue
        if role == '3D':
            if hit is None:
                hit = surface_pen_core.pick_view(context, doc, pixel)
            if hit.status not in ('HIT','MISS') or hit.status=='HIT' and hit.piece_id!=pid:
                continue
            layer_data = _layer(context,doc,pid,False)
        for ident, group in guides.items():
            for unit in group['units']:
                for line in unit['lines']:
                    for chain in _visible_paths(context,doc,pid,line,role,layer_data):
                        for a,b in zip(chain,chain[1:]):
                            if a is None or b is None:
                                continue
                            near,_ = snapping.nearest_on_segment(pixel,a,b)
                            gap = dist(near,pixel)
                            if gap <= 8.:
                                if role == '3D':
                                    # Only select a line on the first material patch under the pointer.
                                    if hit.status=='MISS':
                                        # A projected silhouette edge can fall just outside the BVH by one pixel.
                                        if gap>1.5:
                                            continue
                                    elif gap>.5:
                                        material_gap=min(dist(hit.paper,snapping.nearest_on_segment(hit.paper,p,q)[0])
                                                         for p,q in zip(line,line[1:]))
                                        if material_gap>1. and material_gap>_material_radius(context,doc,pid,hit,pixel):
                                            continue
                                candidates.append((gap,pid,ident))
    return min(candidates)[1:] if candidates else ()


def _material_radius(context, doc, pid, hit, pixel):
    nearby = (surface_pen_core.pick_view(context, doc, (pixel[0]+x,pixel[1]+y), locked_piece=pid)
              for x,y in ((8,0),(-8,0),(0,8),(0,-8)))
    return max((min(4.,dist(hit.paper,h.paper)) for h in nearby if h.status=='HIT'),default=0.)


def ring(at, color, radius):
    if at is not None:
        placement_view._screen_ring(at,radius,RIM,3.6)
        placement_view._screen_ring(at,radius,color,2.)


def draw_group(context, doc, pid, group, role, active=False, trial=False):
    layer_data = _layer(context,doc,pid,trial) if role=='3D' else None
    for unit in group.get('units', ()):
        hinges = unit['hinges']
        for index, line in enumerate(unit['lines']):
            color = (FOLD if hinges.index(index)%2==0 else RIDGE) if index in hinges else CENTER
            for chain in _visible_paths(context,doc,pid,line,role,layer_data):
                if not chain:
                    continue
                if index in hinges:
                    dart_ui._stroke(chain, RIM, 5. if active else 3.)
                    dart_ui._stroke(chain, NEW if active else color, 3. if active else 1.6)
                else:
                    dashed = dart_ui._dashed(chain)
                    if dashed:
                        placement_view._screen_lines(dashed,NEW if active else color,2. if active else 1.2)
                ring(chain[0], color, 4. if active else 2.6)
                ring(chain[-1], color, 4. if active else 2.6)


def outline(context, doc, pid, piece, role):
    for i in range(len(piece['edges'])):
        for chain in paths(context,doc,pid,geometry.sample_edge(piece,i),role,trial=True):
            dart_ui._stroke(chain,NEW,1.8)


def markers(context,doc,state,role,label):
    if role != '2D':
        if state.piece in doc['pieces'] and state.phase in {'END','SIDE'}:
            samples = [*state.points, *([state.hover.xy] if state.hover else [])]
            chain = [internal_ui._projector(context,doc,{'piece':state.piece},role)(xy)[0] for xy in samples]
            for at in chain:
                ring(at,RIDGE,5.)
            dart_ui._stroke(chain,FOLD,1.8)
        return
    pid = state.piece
    hover = state.hover
    if hover is not None:
        pid = hover.hit.piece
    piece = doc['pieces'].get(pid)
    if not piece:
        return
    point = lambda xy: internal_ui._paper_pixel(context,piece,xy)
    marks = list(state.points) if state.phase in {'END','SIDE'} else []
    if hover is not None:
        marks.append(hover.xy)
        i = next(i for i,e in enumerate(piece['edges']) if e['id']==hover.hit.edge)
        dart_ui._stroke([point(p) for p in geometry.sample_edge(piece,i)], NEW, 2.8)
        at = point(hover.xy)
        if at:
            label(f'{hover.caption} · {hover.hit.mm:.2f} mm',at[0]+9,at[1]+8,background=True,limit=context.region.width)
        for guide in hover.guides:
            origin = point(guide.origin.point)
            if origin and at:
                placement_view._screen_lines(dart_ui._dashed([origin,at]),FOLD,1.4)
                ring(origin,FOLD,4.)
    chain = [point(p) for p in marks]
    if len(chain)>=2:
        dart_ui._stroke(chain,FOLD,2.)
    for at in chain:
        ring(at,RIDGE,5.)
    if state.phase == 'SIDE' and len(chain)==2 and all(chain):
        a,b = chain
        dx,dy = snapping.subtract(b,a)
        length = max(1.,hypot(dx,dy))
        center = ((a[0]+b[0])*.5,(a[1]+b[1])*.5)
        for sign,key in ((1,'LEFT'),(-1,'RIGHT')):
            ax,ay = -sign*dy/length,sign*dx/length
            at = (center[0]+ax*48,center[1]+ay*48)
            color = NEW if key==state.side else CENTER
            dart_ui._stroke([center,at],color,2.)
            wings = [(at[0]-ax*8+ay*k,at[1]-ay*8-ax*k) for k in (-4.,4.)]
            placement_view._screen_lines([(at,w) for w in wings],color,2.)
            if state.side==key:
                label('向此侧加布',at[0]+8,at[1]+8,background=True,limit=context.region.width)
