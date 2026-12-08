"""Local static-body / moving-cloth contact on finite material features."""
import numpy as np

from .avatar_surface import _EPS, _SIDES, _barycentric, _dot, _normal, _piercing_segments, _swept_crossing


class MaterialNeighbors:
    """Sub-resolution connected material stations share contact displacement only."""
    def __init__(self, members, size, slender):
        self.members = members
        self.representative = np.arange(size)
        for ids in members:
            self.representative[ids] = ids[0]
        self.slender=np.asarray(list(slender),dtype=int).reshape(-1,2)
        self.lengths=np.array(list(slender.values()),dtype=float)

    @classmethod
    def build(cls, group, faces, charts, clearance):
        if not charts:
            return None
        clusters = []
        slender = {}
        # A contact cannot resolve a sewing station a few microns away from
        # a corner. Test actual chart length and local conditioning together.
        limit_mm = max(4*_EPS*1000.,min(.25,clearance*100.))
        for pid,offset,count in group.pieces:
            if pid not in charts:
                continue
            chart = np.asarray(charts[pid],dtype=float)
            if chart.shape != (count,2):
                raise ValueError('材料坐标和人体接触顶点数不一致。')
            subset = faces[(faces[:,0]>=offset)&(faces[:,0]<offset+count)] - offset
            triangles = chart[subset]
            lengths = np.linalg.norm(np.roll(triangles,-1,axis=1)-triangles,axis=2)
            thin = (lengths < limit_mm) & (lengths < .01*lengths.max(axis=1)[:,None])
            narrow = ~thin & (lengths < clearance*1000.) & (lengths*16. < lengths.max(axis=1)[:,None])
            for row,col in zip(*np.nonzero(narrow)):
                edge=tuple(sorted((int(subset[row,col]+offset),int(subset[row,(col+1)%3]+offset))))
                slender[edge]=lengths[row,col]*.001
            links = {}
            for row,col in zip(*np.nonzero(thin)):
                a,b = int(subset[row,col]+offset),int(subset[row,(col+1)%3]+offset)
                links.setdefault(a,set()).add(b)
                links.setdefault(b,set()).add(a)
            while links:
                seed = next(iter(links))
                seen, pending = {seed}, [seed]
                while pending:
                    other = links.pop(pending.pop(),set()) - seen
                    pending.extend(other)
                    seen.update(other)
                clusters.append(np.asarray(sorted(seen),dtype=int))
        return cls(clusters,len(group.points),slender) if clusters or slender else None

    def contact_inverse(self,mass):
        inv = np.ones(len(self.representative)) if mass is None else np.asarray(mass,dtype=float).copy()
        for ids in self.members:
            w = inv[ids]
            inv[ids] = 0. if np.any(w<=0.) else 1./np.sum(1./w)
        return inv

    def expand(self,slots):
        return np.flatnonzero(np.isin(self.representative,slots))

    def coherent(self,start,current,mass,touched,normals):
        for ids in self.members:
            change = current[ids]-start[ids]
            if np.abs(change-change[:1]).max() <= 1e-12:
                continue
            inv = np.ones(len(ids)) if mass is None else np.asarray(mass)[ids]
            if np.any(inv<=0.):
                current[ids] = start[ids]
                touched[ids]=False
                normals[ids]=0.
                continue
            delta = np.average(change,axis=0,weights=1./inv)
            current[ids]=start[ids]+delta
            size=np.linalg.norm(delta)
            if size>1e-12:
                normals[ids]=delta/size
                touched[ids]=True
        if not len(self.slender):
            return
        # Distinct, skinny sewing edges retain relative freedom. Limit only
        # extension introduced by contact that exceeds the incoming material
        # length by a quarter rest edge. A stationary or rigid motion is free.
        a,b=self.slender.T
        initial=start[b]-start[a]
        limit=np.maximum(np.linalg.norm(initial,axis=1),self.lengths)+.25*self.lengths
        inv=self.contact_inverse(mass)
        for _ in range(3):
            edge=current[b]-current[a]
            bad=np.flatnonzero(np.linalg.norm(edge,axis=1)>limit+_EPS*.125)
            if not len(bad):
                break
            for j in bad:
                left,right=a[j],b[j]
                i,k=self.representative[[left,right]]
                total=inv[i]+inv[k]
                if i==k or total<=0.:
                    continue
                differential=(current[right]-current[left])-initial[j]
                magnitude=np.linalg.norm(differential)
                if magnitude<=.25*self.lengths[j]:
                    continue
                excess=differential*(1.-.25*self.lengths[j]/magnitude)
                direction=normals[left] if touched[left] else normals[right]
                for rep,weight in ((i,inv[i]/total),(k,-inv[k]/total)):
                    if weight==0.:
                        continue
                    affected=self.expand([rep])
                    current[affected]+=weight*excess
                    normals[affected]=direction
                    touched[affected]=True


def _pairs(surface, cloth, previous, gap, *, exact=False):
    lower = np.minimum(cloth.min(axis=1), previous.min(axis=1))
    upper = np.maximum(cloth.max(axis=1), previous.max(axis=1))
    candidates = np.flatnonzero(((lower <= surface.maximum + gap) &
                                 (upper >= surface.minimum - gap)).all(axis=1))
    if len(candidates) and len(candidates) <= 512:
        # The Cartesian bounds of a curved person include large empty regions.
        # A native nearest query rejects a swept triangle's enclosing sphere
        # without walking the Python hierarchy for cloth hanging in that space.
        centers = (lower[candidates] + upper[candidates]) * .5
        radii = np.linalg.norm(upper[candidates] - centers, axis=1) + gap + _EPS
        candidates = candidates[[surface._bvh.find_nearest(center, radius)[0] is not None
                                 for center, radius in zip(centers, radii)]]
    if not len(candidates):
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    rows, columns = [], []
    bounds = surface._face_bounds
    for indices, nodes in bounds.leaf_pairs(cloth, previous, lower, upper, candidates, gap):
        for start in range(0, len(nodes), 512):
            select = slice(start, start+512)
            body = bounds.leaf_indices[nodes[select]]
            r = indices[select]
            keep = (body >= 0) & ((lower[r, None, :] <= surface.upper[body] + gap) &
                                  (upper[r, None, :] >= surface.lower[body] - gap)).all(axis=2)
            face, offset = np.nonzero(keep)
            if len(face):
                rows.append(r[face])
                columns.append(body[face, offset])
    if not rows:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    row, col = np.concatenate(rows), np.concatenate(columns)
    if exact:
        return row, col
    if len(row):
        axes = surface.normals[col]
        offset = _dot(surface.faces[col, 0], axes)
        now = np.einsum('nki,ni->nk', cloth[row], axes) - offset[:, None]
        old = np.einsum('nki,ni->nk', previous[row], axes) - offset[:, None]
        # If the whole cloth triangle already satisfies the current supporting
        # plane and approached from the same side, every finite feature is safe.
        low, high = now.min(axis=1), now.max(axis=1)
        past_low, past_high = old.min(axis=1), old.max(axis=1)
        clear = ((low >= gap - 2.125 * _EPS) & (past_low >= 0.) |
                 (high <= -gap + 2.125 * _EPS) & (past_high <= 0.))
        keep = ~clear & (np.minimum(low, past_low) <= gap) & (np.maximum(high, past_high) >= -gap)
        row, col = row[keep], col[keep]
    if len(row):
        axes = _normal(cloth)[row]
        anchor = cloth[row,0]
        body_height = np.einsum('nki,ni->nk', surface.faces[col]-anchor[:,None], axes)
        low, high = body_height.min(axis=1), body_height.max(axis=1)
        old = np.einsum('nki,ni->nk', previous[row]-anchor[:,None], axes)
        # The current cloth plane is stationary for this separating-axis test.
        # The three old heights bound the full linear sweep along that axis.
        clear = ((low >= gap - 2.125*_EPS) & (old.max(axis=1) <= low) |
                 (high <= -gap + 2.125*_EPS) & (old.min(axis=1) >= high))
        row, col = row[~clear], col[~clear]
    return row, col


def _features(cloth, previous, body, gap, face_ids):
    """Deepest finite vertex/face or edge/edge witness for each triangle pair."""
    count = len(cloth)
    depth = np.zeros(count)
    weights = np.zeros((count, 3))
    normal = np.zeros_like(weights)

    def take(d, w, n, valid, indices=None):
        prior = depth if indices is None else depth[indices]
        replace = valid & (d > prior + _EPS * .125)
        rows = replace if indices is None else indices[replace]
        depth[rows], weights[rows], normal[rows] = d[replace], w[replace], n[replace]

    face_normal = _normal(cloth)
    prior_normal = _normal(previous)
    minimum = np.full(count, np.inf)
    maximum = np.full(count, -np.inf)
    same_side = np.ones(count, dtype=bool)
    for point in body.transpose(1, 0, 2):
        bary, det = _barycentric(cloth, point)
        distance = _dot(cloth[:, 0] - point, face_normal)
        old_height = _dot(previous[:, 0] - point, prior_normal)
        minimum = np.minimum(minimum,distance)
        maximum = np.maximum(maximum,distance)
        same_side &= distance*old_height >= 0.
        sign = np.sign(old_height)
        sign = np.where(abs(old_height) > _EPS, sign, np.where(distance < 0., -1., 1.))
        valid = (bary.min(axis=1) >= 0.) & (det > 1e-30)
        take(gap - sign * distance, bary, face_normal * sign[:, None], valid)

    # On the same side of a supporting plane the normal interval provides a
    # rigorous lower bound on Euclidean feature distance. If the deepest
    # interior body-vertex contact already attains that bound for this cloth
    # face, none of these edge pairs can improve the selected condition.
    best = np.zeros(int(np.max(face_ids))+1)
    np.maximum.at(best,face_ids,depth)
    bound = np.maximum(minimum, -maximum)
    active = np.flatnonzero(~same_side | (bound < 0.) | (gap-bound > best[face_ids]+_EPS*.125))
    if not len(active):
        return depth, weights, normal
    cloth, previous, body = cloth[active], previous[active], body[active]
    face_normal = face_normal[active]
    sweep_radius = np.maximum(gap, np.sqrt(_dot(cloth-previous, cloth-previous).max(axis=1)))
    def near_edge_planes(triangle, other, triangle_normal):
        result = []
        for left, right in _SIDES:
            axis = np.cross(triangle[:, right]-triangle[:, left], triangle_normal)
            height = np.einsum('nki,ni->nk', other, axis) - _dot(triangle[:, left], axis)[:, None]
            reach = sweep_radius * np.sqrt(_dot(axis,axis))
            result.append((height.min(axis=1) <= reach) & (height.max(axis=1) >= -reach))
        return result
    near_cloth = near_edge_planes(cloth,body,face_normal)
    near_body = near_edge_planes(body,cloth,_normal(body))
    for i, (left, right) in enumerate(_SIDES):
        for j, (start, end) in enumerate(_SIDES):
            rows = np.flatnonzero(near_cloth[i] & near_body[j])
            if not len(rows):
                continue
            a, b = cloth[rows,left], body[rows,start]
            u, v = cloth[rows,right] - a, body[rows,end] - b
            uu = _dot(u, u)
            w = a - b
            uv, vv, uw, vw = _dot(u, v), _dot(v, v), _dot(u, w), _dot(v, w)
            det = uu * vv - uv * uv
            s = np.clip((uv * vw - vv * uw) / np.maximum(det, 1e-32), 0., 1.)
            t = np.clip((uv * s + vw) / np.maximum(vv, 1e-30), 0., 1.)
            s = np.clip((uv * t - uw) / np.maximum(uu, 1e-30), 0., 1.)
            bary = np.zeros((len(rows), 3))
            bary[:, left], bary[:, right] = 1. - s, s
            site = b + t[:, None] * v
            rel = a + s[:, None] * u - site
            distance = np.linalg.norm(rel, axis=1)
            old_rel = previous[rows,left] * (1. - s[:, None]) + previous[rows,right] * s[:, None] - site
            axis = np.cross(u, v)
            axis /= np.maximum(np.linalg.norm(axis, axis=1)[:, None], 1e-30)
            axis *= np.where(_dot(old_rel, axis) < 0., -1., 1.)[:, None]
            interior = (t > 1e-7) & (t < 1. - 1e-7) & (det > 1e-12 * uu * vv)
            direction = np.where((distance > _EPS)[:, None], rel / np.maximum(distance[:, None], 1e-30), axis)
            direction = np.where(interior[:, None], axis, direction)
            signed = np.where(interior, _dot(rel, axis), distance)
            valid = (s > 1e-7) & (s < 1. - 1e-7) & (uu > 1e-20) & (vv > 1e-20)
            # Interior segments at either side of their supporting lines must
            # have met inside the substep before imposing a sided constraint.
            swept = (distance <= gap) | (np.linalg.norm(old_rel - rel, axis=1) >= distance)
            take(gap - signed, bary, direction, valid & swept, active[rows])
    return depth, weights, normal


def _apply(faces, face_ids, depth, bary, directions, current, mass, touched, normals, clusters=None, sewing=None):
    # Select the strongest condition on each face. Adjacent face corrections
    # accumulate as a Jacobi average, preventing duplicate contacts at body seams.
    positive = np.flatnonzero(depth > _EPS * .25)
    if not len(positive):
        return False
    order = positive[np.lexsort((-depth[positive], face_ids[positive]))]
    chosen = order[np.r_[True, np.diff(face_ids[order]) != 0]]
    indices = faces[face_ids[chosen]]
    w = bary[chosen]
    if clusters:
        indices = clusters.representative[indices]
        inv = clusters.contact_inverse(mass)[indices]
        common = indices[:,:,None]==indices[:,None,:]
        combined = np.einsum('nkj,nj->nk',common,w)
    else:
        inv = np.ones_like(w) if mass is None else mass[indices]
        combined = w
    denom = np.sum(w*combined*inv, axis=1)
    valid = denom > 1e-20
    if not valid.any():
        return False
    indices, combined, inv, chosen = indices[valid], combined[valid], inv[valid], chosen[valid]
    factors = combined * inv / denom[valid, None]
    delta = directions[chosen, None, :] * (depth[chosen, None] * factors)[:, :, None]
    moved = (factors > 1e-8)
    if clusters:
        moved[:,1] &= indices[:,1]!=indices[:,0]
        moved[:,2] &= (indices[:,2]!=indices[:,0])&(indices[:,2]!=indices[:,1])
    ids = indices[moved]
    slots, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    shift = np.zeros((len(slots), 3))
    np.add.at(shift, inverse, delta[moved])
    shift /= counts[:, None]
    if clusters:
        expanded = clusters.expand(slots)
        shift = shift[np.searchsorted(slots,clusters.representative[expanded])]
        slots = expanded
    if sewing is not None:
        slots, shift = sewing.distribute(slots, shift)
    current[slots] += shift
    lengths = np.linalg.norm(shift, axis=1)
    active = lengths > 1e-12
    touched[slots[active]] = True
    normals[slots[active]] = shift[active] / lengths[active, None]
    return True


def _sweep(faces, rows, columns, previous, current, surface, gap, mass, touched, normals,clusters=None, sewing=None):
    # Endpoint closest features can both miss when a face passes a finite rim
    # completely within one substep. Use the exact cubic/quadratic guard event.
    old, cloth, body = previous[rows], current[faces[rows]], surface.faces[columns]
    axis = surface.normals[columns]
    begin = np.einsum('nki,ni->nk', old - body[:, :1], axis)
    end = np.einsum('nki,ni->nk', cloth - body[:, :1], axis)
    candidates = np.flatnonzero((np.minimum(begin.min(axis=1), end.min(axis=1)) < -_EPS) &
                                (np.maximum(begin.max(axis=1), end.max(axis=1)) > _EPS) &
                                (np.abs(cloth-old).max(axis=(1,2)) > _EPS))
    found, weights, directions, depths = [], [], [], []
    while len(candidates):
        event = _swept_crossing(old[candidates], cloth[candidates], body[candidates], witness=True)
        if event is None:
            break
        index, site, bary, axis, t = event
        pair = candidates[index]
        travel = bary @ (cloth[pair] - old[pair])
        if axis @ travel > 0.:
            axis = -axis
        remaining = float(axis @ (bary @ cloth[pair] - site))
        found.append(rows[pair])
        weights.append(bary)
        directions.append(axis)
        depths.append(max(0., gap - remaining))
        candidates = candidates[rows[candidates] != rows[pair]]
    if not found:
        return False
    return _apply(faces, np.asarray(found), np.asarray(depths), np.asarray(weights),
                  np.asarray(directions), current, mass, touched, normals,clusters, sewing)


def _resolve(surface, faces, current, before, gap, mass, touched, normals,clusters=None, sewing=None):
    previous = before[faces]
    cloth = current[faces]
    rows, columns = _pairs(surface, cloth, previous, gap + 2 * _EPS)
    if not len(rows):
        return
    vertex_projected = current.copy()
    initial = current[faces[rows]]
    depth, weights, directions = _features(initial, previous[rows], surface.faces[columns], gap, rows)
    for iteration in range(3):
        if iteration:
            updated = current[faces[rows]]
            move = updated - initial
            changed = np.abs(move).max(axis=(1,2)) > max(gap*.1, 2*_EPS)
            depth -= np.einsum('nki,nk,ni->n',move,weights,directions)
            if changed.any():
                depth[changed], weights[changed], directions[changed] = _features(
                    updated[changed], previous[rows[changed]], surface.faces[columns[changed]], gap, rows[changed])
            initial = updated
        if not _apply(faces, rows, depth, weights, directions, current, mass, touched, normals,clusters, sewing):
            break
    for _ in range(4):
        if not _sweep(faces, rows, columns, previous, current, surface, gap, mass, touched, normals,clusters, sewing):
            break
    # A neighbouring face correction can pull a previously safe vertex through
    # a different skin facet. Retain the original approach side at its first
    # swept hit; this local cap does not consume another vertex's tangential move.
    moved = np.flatnonzero(np.max(np.abs(vertex_projected-current), axis=1) > _EPS*.25)
    for index in moved:
        delta = current[index] - before[index]
        length = np.linalg.norm(delta)
        if length <= _EPS:
            continue
        hit = surface._cross(before[index], delta, length)
        if hit is not None:
            site, normal = hit
            current[index] = site + gap*normal
            touched[index], normals[index] = True, normal
    if clusters:
        clusters.coherent(vertex_projected,current,mass,touched,normals)


def _clearance_witnesses(surface, selected, chart, gap):
    """Detect the nearest of the same ten material stations on each selected face."""
    mask = ((chart.min(axis=1) <= surface.maximum + gap) &
            (chart.max(axis=1) >= surface.minimum - gap)).all(axis=1)
    selected,chart=selected[mask],chart[mask]
    if not len(selected):
        return []
    centers = chart.mean(axis=1)
    radii = np.linalg.norm(chart-centers[:,None],axis=2).max(axis=1) + gap + _EPS
    near = surface.near_skin(centers,radii)
    possible = np.flatnonzero(near)
    near[possible] = [surface._bvh.find_nearest(centers[i],radii[i])[0] is not None for i in possible]
    selected,chart=selected[near],chart[near]
    if not len(selected):
        return []
    # One face station and three stations on each actual material edge.
    stations = np.array([[1/3,1/3,1/3], [.75,.25,0.],[.5,.5,0.],[.25,.75,0.],
                         [0.,.75,.25],[0.,.5,.5],[0.,.25,.75],
                         [.25,0.,.75],[.5,0.,.5],[.75,0.,.25]])
    xyz = np.einsum('sk,fkj->fsj', stations,chart)
    witnesses = []
    near_stations = surface.near_skin(xyz.reshape(-1,3),gap).reshape(xyz.shape[:2])
    rows,slots=np.nonzero(near_stations)
    from .avatar_bounds import possible_skin
    possible=possible_skin(surface,xyz[rows,slots],gap)
    if possible is not None:
        rows,slots=rows[possible],slots[possible]
    for index, station in zip(rows,slots):
        point = xyz[index,station]
        site, _, _, distance = surface._bvh.find_nearest(point, gap - _EPS*.25)
        if site is None or distance <= _EPS:
            continue
        face=selected[index]
        same_face = bool(witnesses) and witnesses[-1][0] == face
        if same_face and witnesses[-1][1] <= distance:
            continue
        row = (face,distance,stations[station],(point-np.asarray(site))/distance)
        if same_face:
            witnesses[-1] = row
        else:
            witnesses.append(row)
    return witnesses


def _sample_clearance(contact, current, before, gap, mass, touched):
    """Reuse only exact geometric queries; apply the current response and friction."""
    f,surface=contact.faces,contact.surface
    selected=np.flatnonzero(~touched[f].any(axis=1))
    if not len(selected):
        return None
    chart=current[f[selected]]
    cache=getattr(contact,'_clearance_witness_cache',None)
    if cache is None or cache[0] is not surface or cache[1]!=gap:
        cache=(surface,gap,np.full((len(f),3,3),np.nan),np.full(len(f),np.inf),
               np.empty((len(f),3)),np.empty((len(f),3)))
        contact._clearance_witness_cache=cache
    _,_,positions,distances,bary,norm=cache
    changed=(chart!=positions[selected]).any(axis=(1,2))
    if changed.any():
        ids=selected[changed]
        points=chart[changed]
        hits=_clearance_witnesses(surface,ids,points,gap)
        positions[ids]=points
        distances[ids]=np.inf
        for index,distance,weights,direction in hits:
            distances[index]=distance
            bary[index]=weights
            norm[index]=direction
    indices=selected[np.isfinite(distances[selected])]
    if not len(indices):
        return None
    depth=gap-distances[indices]
    weights,directions=bary[indices],norm[indices]
    moved = np.zeros(len(current),dtype=bool)
    temporary_normals = np.zeros_like(current)
    stationary = np.abs(current[f[indices]]-before[f[indices]]).max(axis=(1,2)) <= _EPS
    if stationary.any():
        _resolve(surface,f[indices[stationary]],current,before,gap,mass,moved,temporary_normals,contact.material_neighbors, getattr(contact, "sewing", None))
    moving = ~stationary
    if moving.any():
        _apply(f,indices[moving],depth[moving],weights[moving],directions[moving],
               current,mass,moved,temporary_normals,contact.material_neighbors, getattr(contact, "sewing", None))
    return np.flatnonzero(moved)


def _limit_face(contact, fid, current, before, gap, mass, touched, normals):
    """Conservative advancement for a finite face whose projected path still crosses."""
    surface, face = contact.surface, contact.faces[fid]
    adjacency = contact.neighbors[fid]
    nearby = np.unique(np.r_[face, adjacency[adjacency >= 0]])
    if contact.material_neighbors:
        clusters=contact.material_neighbors
        nearby=clusters.expand(np.unique(clusters.representative[nearby]))
    old, motion = before[nearby], current[nearby] - before[nearby]
    ids = np.searchsorted(nearby, face)[None]
    opposite = np.where(adjacency >= 0, np.searchsorted(nearby,adjacency), -1)[None]
    original = old[ids]
    row, body = _pairs(surface,(old+motion)[ids],original,_EPS,exact=True)
    if not len(row):
        return False
    low, high = 0., 1.
    for _ in range(12):
        mid = (low + high) * .5
        guess = old + mid*motion
        cloth = guess[ids]
        neighbours = np.vstack((guess,np.full((1,3),np.nan)))[opposite]
        lower = np.minimum(cloth.min(axis=1),original.min(axis=1))
        upper = np.maximum(cloth.max(axis=1),original.max(axis=1))
        if surface._pair_hit(cloth, original, neighbours, lower, upper, row, body, True) is None:
            low = mid
        else:
            high = mid
    # Keep a clearance-sized space along the rejected approach. Scaling each
    # vertex's own path retains in-plane material placement and fixed handles.
    speed = float(np.linalg.norm(motion,axis=1).max())
    fraction = max(0., low - min(.1, gap / max(speed, gap)))
    movable = np.ones(len(nearby),dtype=bool) if mass is None else mass[nearby] > 0.
    changed = movable & (np.linalg.norm(motion,axis=1) > _EPS*.25)
    if not changed.any():
        return False
    vertices = nearby[changed]
    current[vertices] = old[changed] + fraction*motion[changed]
    # These conservative displacements can have a tangential component. Use a
    # skin contact normal for friction, never the direction of removed motion.
    for v in vertices:
        site, axis, _, _ = surface._bvh.find_nearest(current[v])
        n = np.asarray(axis)
        normals[v] = -n if (before[v]-site) @ n < 0. else n
    touched[vertices] = True
    return True


def _active_faces(contact,current,before,first):
    """Batch the finite static and swept predicates across actual overlapping AABBs."""
    surface, faces = contact.surface, contact.faces
    cloth, old = current[faces], before[faces]
    rows, columns = _pairs(surface,cloth,old,_EPS,exact=True)
    from .avatar_bounds import possible_triangles
    rows,columns=possible_triangles(cloth,old,surface.faces,rows,columns,_EPS)
    if not len(rows):
        return np.asarray([first],dtype=int)
    x, prev, body = cloth[rows],old[rows],surface.faces[columns]
    normals = surface.normals[columns]
    end = np.einsum('nki,ni->nk',x-body[:,:1],normals)
    start = np.einsum('nki,ni->nk',prev-body[:,:1],normals)
    meets = ((np.minimum(end.min(axis=1),start.min(axis=1)) < -_EPS) &
             (np.maximum(end.max(axis=1),start.max(axis=1)) > _EPS))
    chosen = np.flatnonzero(meets | (np.abs(end).min(axis=1) <= _EPS))
    active = np.zeros(len(faces),dtype=bool)
    active[first] = True
    if len(chosen):
        found = np.zeros(len(chosen),dtype=bool)
        _piercing_segments(x[chosen],end[chosen],body[chosen],collect=found)
        side = np.einsum('nki,ni->nk',body[chosen]-x[chosen,:1],_normal(x[chosen]))
        _piercing_segments(body[chosen],side,x[chosen],collect=found)
        active[rows[chosen[found]]] = True
    chosen = np.flatnonzero(~active[rows] & meets & (np.abs(x-prev).max(axis=(1,2)) > _EPS))
    if len(chosen):
        found = np.zeros(len(chosen),dtype=bool)
        _swept_crossing(prev[chosen],x[chosen],body[chosen],collect=found)
        active[rows[chosen[found]]] = True
    return np.flatnonzero(active)


def project(contact, current, before, gap, inverse_mass, touched, normals):
    if not len(contact.faces):
        return None
    mass = None if inverse_mass is None else np.asarray(inverse_mass,dtype=float)
    surface, faces = contact.surface, contact.faces
    before_faces=current.copy() if contact.material_neighbors else None
    written = _sample_clearance(contact,current,before,gap,mass,touched)
    resolved = set()
    for _ in range(8):
        if contact.material_neighbors:
            contact.material_neighbors.coherent(before_faces,current,mass,touched,normals)
        hit = surface._face_hit(current, faces, before, contact.neighbors)
        if hit is None:
            break
        active = _active_faces(contact,current,before,int(hit[0]))
        fresh = [fid for fid in active if fid not in resolved]
        pending = [fid for fid in active if fid in resolved]
        if fresh:
            vertices = np.unique(faces[fresh])
            around = np.unique(np.concatenate([contact.incident[v] for v in vertices]))
            resolved.update(map(int,around))
            _resolve(surface,faces[around],current,before,gap,mass,touched,normals,contact.material_neighbors, getattr(contact, "sewing", None))
        for fid in pending:
            _limit_face(contact,fid,current,before,gap,mass,touched,normals)
    return written
