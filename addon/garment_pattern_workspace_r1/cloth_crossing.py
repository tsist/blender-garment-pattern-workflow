"""Local continuous vertex/face and edge/edge constraints between material pieces.

The caller supplies an accepted, ordered old state and the proposed new positions,
both in world metres. Coincident initial layers require an explicit initial order.
"""

from itertools import combinations

import numpy as np

if __package__:
    from . import broad_phase, contact_accel, planar_contact
else:
    broad_phase = None
    contact_accel = None  # A standalone geometry probe uses the NumPy reference.


def _accelerated():
    return contact_accel is not None and contact_accel.library is not None


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


class _Tree:
    """Fixed Morton-ordered topology with refitted swept triangle boxes."""

    def __init__(self, ids, centroids, depth):
        local = centroids[ids]
        xyz = ((local-local.min(axis=0)) / np.maximum(np.ptp(local, axis=0), 1e-12)*1023).astype(np.int64)
        order = np.zeros(len(ids), dtype=np.int64)
        for bit in range(10):
            for axis in range(3):
                order |= ((xyz[:, axis] >> bit) & 1) << (3*bit + axis)
        ids = ids[np.argsort(order, kind="stable")]
        self.ids = np.full(1 << depth, -1, dtype=np.int32)
        self.ids[:len(ids)] = ids

    def bounds(self, low, high):
        ids = self.ids
        lower, upper = low[ids].copy(), high[ids].copy()
        lower[ids < 0], upper[ids < 0] = np.inf, -np.inf
        levels = [(lower, upper)]
        while len(lower) > 1:
            lower = np.minimum(lower[::2], lower[1::2])
            upper = np.maximum(upper[::2], upper[1::2])
            levels.append((lower, upper))
        return levels[::-1]


def _overlap(a, b):
    i = j = np.array([0], dtype=np.int32)
    for level, ((al, ah), (bl, bh)) in enumerate(zip(a, b)):
        active = np.all((al[i] <= bh[j]) & (bl[j] <= ah[i]), axis=1)
        i, j = i[active], j[active]
        if not len(i) or level == len(a)-1:
            break
        i0, j0 = 2*i, 2*j
        i = np.concatenate((i0, i0, i0+1, i0+1))
        j = np.concatenate((j0, j0+1, j0, j0+1))
    return i, j


def _crossings(terms):
    """Sign-changing cubic roots, split at stationary points (including double sweeps)."""
    d, c, b, a = terms.T
    discriminant = b*b - 3*a*c
    cubic = (abs(a) > 1e-12) & (discriminant > 0)
    radical = np.sqrt(np.maximum(0., discriminant))
    q = -b - np.copysign(radical, b)
    s1 = np.divide(q, 3*a, out=np.ones_like(a), where=cubic)
    s2 = np.divide(c, q, out=np.ones_like(a), where=cubic & (q != 0))
    quadratic = (abs(a) <= 1e-12) & (abs(b) > 1e-12)
    s1[quadratic] = -c[quadratic]/(2*b[quadratic])
    cuts = np.column_stack((np.zeros_like(a), np.clip(np.minimum(s1,s2),0,1),
                            np.clip(np.maximum(s1,s2),0,1), np.ones_like(a)))
    def value(t, idx):
        return ((a[idx]*t + b[idx])*t + c[idx])*t + d[idx]
    for start, end in zip(cuts.T[:-1], cuts.T[1:]):
        low_value, high_value = value(start, slice(None)), value(end, slice(None))
        rows = np.flatnonzero((end-start > 1e-12) & (np.signbit(low_value) != np.signbit(high_value)))
        if not len(rows):
            continue
        lo, hi = start[rows].copy(), end[rows].copy()
        sign = np.signbit(low_value[rows])
        for _ in range(29):
            mid = (lo+hi)*.5
            lower = np.signbit(value(mid, rows)) == sign
            lo = np.where(lower,mid,lo)
            hi = np.where(lower,hi,mid)
        yield rows, (lo+hi)*.5


def _events(old, delta, ids, edge):
    """Return material coordinates, oriented contact normals and first impact times."""
    if not len(ids):
        return []
    # For VF, ids are (v, a, b, c). For EE, ids are (a, b, c, d).
    if _accelerated():
        return contact_accel.events(old, delta, ids, edge)
    ids = np.unique(ids, axis=0)
    p, q, r, s = old[ids].transpose(1,0,2)
    dp, dq, dr, ds = delta[ids].transpose(1,0,2)
    if edge:
        u, v, w = q-p, s-r, p-r
        du, dv, dw = dq-dp, ds-dr, dp-dr
    else:
        u, v, w = r-q, s-q, p-q
        du, dv, dw = dr-dq, ds-dq, dp-dq
    n0 = np.cross(u,v)
    n1 = np.cross(du,v) + np.cross(u,dv)
    n2 = np.cross(du,dv)
    a,b,c,d = _dot(n2,dw), _dot(n2,w)+_dot(n1,dw), _dot(n1,w)+_dot(n0,dw), _dot(n0,w)
    # The cubic lies in the convex hull of its four Bernstein coefficients.
    hull = np.column_stack((d, d+c/3, d+(2*c+b)/3, d+c+b+a))
    active = np.flatnonzero((hull.min(axis=1)<0.) & (hull.max(axis=1)>0.))
    if not len(active):
        return []
    poly = np.column_stack((d[active], c[active], b[active], a[active]))
    poly /= np.max(abs(poly), axis=1)[:,None]
    found = []
    for batch, times in _crossings(poly):
        row = active[batch]
        t = times[:,None]
        e, f, off = u[row]+t*du[row], v[row]+t*dv[row], w[row]+t*dw[row]
        normal = np.cross(e,f)
        norm2 = _dot(normal,normal)
        inv = np.divide(1.,norm2,out=np.zeros_like(norm2),where=norm2>1e-28)
        h = _dot(np.cross(off,f), normal)*inv
        k = _dot(np.cross(e,off), normal)*inv
        if edge:
            first, second = -h, k
            weights = np.column_stack((1-first,first,second-1,-second))
            inside = (first>=-1e-8)&(first<=1+1e-8)&(second>=-1e-8)&(second<=1+1e-8)
        else:
            weights = np.column_stack((np.ones(len(h)),h+k-1,-h,-k))
            inside = (h>=-1e-8)&(k>=-1e-8)&(h+k<=1+1e-8)
        normal *= np.sqrt(inv)[:,None]
        nodes = ids[row]
        speed = _dot(np.einsum("ij,ijk->ik",weights,delta[nodes]),normal)
        ok = inside & (norm2>1e-28) & (abs(speed)>1e-12) & (times>1e-9)
        if np.any(ok):
            normal *= -np.sign(speed)[:,None]
            found.append((nodes[ok],weights[ok],normal[ok],times[ok]))
    return found


def _pierced(a, b):
    """Strict open edge through strict face interior, excluding shared boundaries."""
    origin, v, w = b.transpose(1,0,2)
    ab, ac = v-origin, w-origin
    result = np.zeros(len(a), dtype=bool)
    for i in range(3):
        p = a[:,i] - origin
        edge = a[:,(i+1)%3] - a[:,i]
        h = np.cross(edge,ac)
        det = _dot(ab,h)
        inv = np.divide(1.,det,out=np.zeros_like(det),where=abs(det)>1e-18)
        q = np.cross(p,ab)
        u, v, t = _dot(p,h)*inv, _dot(edge,q)*inv, _dot(ac,q)*inv
        result |= (u>1e-8)&(v>1e-8)&(u+v<1-1e-8)&(t>1e-8)&(t<1-1e-8)
    return result


def _feature_events(old, delta, faces):
    a, b = faces.transpose(1, 0, 2)
    vf = np.concatenate([np.column_stack((u[:, k], v)) for u, v in ((a, b), (b, a)) for k in range(3)])
    aa, bb = (np.stack([np.sort(f[:, [i, (i + 1) % 3]], axis=1) for i in range(3)]) for f in (a, b))
    ee = np.concatenate([np.column_stack((i, j)) for i in aa for j in bb])
    return _events(old, delta, vf, False) + _events(old, delta, ee, True)


def _strict_piercing(points, faces):
    # The native mask also checks coordinates rounded to float32. Playback
    # interpolates from keys that are already rounded, so verify the exact span.
    possible = (np.flatnonzero(contact_accel.pierced(points, faces)) if _accelerated()
                else np.arange(len(faces)))
    hits = np.zeros(len(faces), dtype=bool)
    if len(possible):
        a, b = points[faces[possible]].transpose(1, 0, 2, 3)
        hits[possible] = _pierced(a, b) | _pierced(b, a)
    return hits


def _axes(triangles):
    a, b = triangles
    ea, eb = np.roll(a,-1,axis=0)-a, np.roll(b,-1,axis=0)-b
    na, nb = np.cross(ea[0],ea[1]), np.cross(eb[0],eb[1])
    # In-plane separating axes carry the material ordering of coplanar pieces
    # initially joined along an edge. Their common normal has no sidedness.
    axes = np.concatenate(([na,nb],np.cross(ea[:,None],eb).reshape(-1,3),
                           np.cross(ea,na),np.cross(eb,nb)))
    length = np.linalg.norm(axes,axis=1)
    return np.divide(axes,length[:,None],out=np.zeros_like(axes),where=length[:,None]>1e-22)


def _separating_normal(old, current):
    if _accelerated():
        return contact_accel.normal(old, current)
    previous, now = _axes(old), _axes(current)
    # Centre first: gap subtraction remains accurate in translated scenes.
    prev = (old-old[0,0]) @ previous.T
    cur = (current-current[0,0]) @ now.T
    ap,bp = prev
    ac,bc = cur
    ordered = np.stack((ap.min(axis=0)-bp.max(axis=0),bp.min(axis=0)-ap.max(axis=0)))
    gap = np.stack((ac.min(axis=0)-bc.max(axis=0),bc.min(axis=0)-ac.max(axis=0)))
    span = np.ptp(prev.reshape(6,-1),axis=0)
    # Exclude common-plane ambiguity and degenerate axes that rotated through
    # zero length. A zero gap is valid when material occupies opposite sides.
    credible = (ordered>=-1e-13) & (span>1e-11) & (np.sum(previous*now,axis=1)>.1)
    gap[~credible] = -np.inf
    side,index = np.unravel_index(int(gap.argmax()),gap.shape)
    if not np.isfinite(gap[side,index]):
        return None
    return now[index] if side == 0 else -now[index]


def _constrain(x, ids, g, n, skin, inverse_mass, pins):
    gap = float((g @ x[ids]) @ n)
    if gap >= skin:
        return False
    w = inverse_mass[ids]*g
    extra = {}
    for cluster in getattr(pins,"clusters",()):
        shared,li,ci = np.intersect1d(ids,cluster.indices,return_indices=True)
        if not len(shared):
            continue
        free = np.zeros(len(cluster.indices))
        free[ci] = w[li]
        scale = cluster.scale[:,0]
        weighted = np.divide(free,scale,out=np.zeros_like(free),where=scale>0)
        free -= scale*(cluster.basis.T @ (cluster.basis @ weighted))
        w[li] = free[ci]
        free[ci] = 0
        extra.update((int(k),v) for k,v in zip(cluster.indices,free) if v)
    mass = float(g @ w)
    if mass <= 1e-14:
        return False
    impulse = n*((skin-gap)/mass)
    x[ids] += w[:,None]*impulse
    for key,weight in extra.items():
        x[key] += weight*impulse
    return True


class ClothCrossing:
    """Resolve ordered panel pairs and explicit same-panel nonadjacent contacts."""

    def __init__(self, group, piece_pairs=None):
        self.faces = np.asarray(group.triangles, dtype=np.int32)
        self.pieces = {pid:np.flatnonzero((self.faces[:,0]>=offset)&(self.faces[:,0]<offset+count))
                       for pid,offset,count in group.pieces}
        self.pieces = {pid:ids for pid,ids in self.pieces.items() if len(ids)}
        self.pairs = tuple(combinations(self.pieces, 2) if piece_pairs is None else piece_pairs)
        self.trees = None
        self.pleat_layers = {}
        for pleat_id,pleat in enumerate(getattr(group,'pleats',())):
            for strip,layers in enumerate(pleat.plies):
                for layer,vertices in enumerate(layers):
                    selected = self.faces[np.isin(self.faces,vertices).all(axis=1)]
                    for face in selected:
                        self.pleat_layers.setdefault(tuple(face),set()).add((pleat_id,strip,layer))

    def _planar_overlaps(self, points, faces):
        a,b=points[faces].transpose(1,0,2,3)
        overlaps=planar_contact.overlaps(a,b)
        if self.pleat_layers:
            for i in np.flatnonzero(overlaps):
                left,right=(self.pleat_layers.get(tuple(face),()) for face in faces[i])
                if any(a[:2]==b[:2] and a[2]!=b[2] for a in left for b in right):
                    overlaps[i]=False
        return overlaps

    def _pairs(self, old, x):
        if not self.pairs:
            return np.empty((0,2),dtype=np.int32)
        if self.trees is None:
            centres = old[self.faces].mean(axis=1)
            depth = (max(map(len,self.pieces.values()))-1).bit_length()
            self.trees = {k:_Tree(ids,centres,depth) for k,ids in self.pieces.items()}
        if broad_phase is not None:
            pairs = broad_phase.candidates(self, old, x)
            if pairs is not None:
                return pairs
        low = np.minimum(old,x)[self.faces].min(axis=1)
        high = np.maximum(old,x)[self.faces].max(axis=1)
        boxes = {pid:tree.bounds(low,high) for pid,tree in self.trees.items()}
        candidates = []
        for first,second in self.pairs:
            i,j = _overlap(boxes[first],boxes[second])
            if first == second and len(i):
                ordered = i < j
                fi = self.trees[first].ids[i[ordered]]
                fj = self.trees[first].ids[j[ordered]]
                # Adjacent triangles already share material. Treating their shared
                # node as a collision would stop ordinary folding in a flat sheet.
                disjoint = ~(self.faces[fi, :, None] == self.faces[fj, None, :]).any(axis=(1, 2))
                if disjoint.any():
                    candidates.append(np.column_stack((fi[disjoint], fj[disjoint])))
                continue
            if len(i):
                candidates.append(np.column_stack((self.trees[first].ids[i],self.trees[second].ids[j])))
        return np.concatenate(candidates) if candidates else np.empty((0,2),dtype=np.int32)

    def _contacts(self, old, x, pairs=None):
        if pairs is None:
            pairs = self._pairs(old,x)
        if len(pairs):
            # An already pierced pair has no incoming side. Its later coplanar
            # root is not a first impact. Neighbouring intact pairs still collide.
            faces = self.faces[pairs]
            possible = (np.flatnonzero(contact_accel.pierced(old, faces)) if _accelerated()
                        else np.arange(len(pairs)))
            if len(possible):
                a,b = old[faces[possible]].transpose(1,0,2,3)
                crossed = _pierced(a,b) | _pierced(b,a)
                pairs = np.delete(pairs, possible[crossed], axis=0)
        if not len(pairs):
            return [],0
        delta = x-old
        faces = self.faces[pairs]
        extra = planar_contact.events(old,x,faces) if __package__ else []
        return _feature_events(old, delta, faces) + extra, len(pairs)

    def _pierced_faces(self, x, faces):
        if not len(faces):
            return faces
        hits = contact_accel.pierced(x, faces) if _accelerated() else np.zeros(len(faces),dtype=bool)
        for points in (x, x.astype(np.float32).astype(np.float64)):
            a,b = points[faces].transpose(1,0,2,3)
            if not _accelerated():
                hits |= _pierced(a,b) | _pierced(b,a)
            if __package__:
                hits |= self._planar_overlaps(points,faces)
        return faces[hits]

    def _intersections(self, x):
        rounded = x.astype(np.float32).astype(np.float64)
        return self._pierced_faces(x, self.faces[self._pairs(x, rounded)])

    def _playback_piercing(self, before, after, faces):
        """Inspect open spans between swept feature events using the published positions."""
        if not len(faces):
            return None
        if before is after:
            hits = np.flatnonzero(_strict_piercing(before, faces))
            return (0., faces[hits[0]]) if len(hits) else None
        delta = after - before
        for fraction, points in ((.5, before + .5 * delta), (1., after)):
            hits = np.flatnonzero(_strict_piercing(points, faces))
            if len(hits):
                return fraction, faces[hits[0]]
        events = _feature_events(before, delta, faces)
        if events:
            # A touch event can separate again. Only use it to bound spans for penetration.
            cuts = np.unique(np.concatenate(([0., 1.], *(event[3] for event in events))))
            for fraction in (cuts[:-1] + cuts[1:]) * .5:
                hits = np.flatnonzero(_strict_piercing(before + fraction * delta, faces))
                if len(hits):
                    return float(fraction), faces[hits[0]]
        return None

    def playback_intersection(self, before, after, *, corners, planar):
        """Find penetration or a layer swap on one published linear span."""
        pairs = self._pairs(before, after)
        hit = self._playback_piercing(before, after, self.faces[pairs])
        if hit is not None:
            return hit
        corner_pairs = corners.candidate_pairs(before, after)
        hit = corners.probe(before, after, corner_pairs)
        if hit is not None or before is after:
            return hit
        return planar.check(before, after, np.concatenate((pairs, corner_pairs)))

    def bounded_intersections(self, old, proposed):
        """Query material face keys inside a fixed swept box, including export rounding."""
        lo = np.minimum(old, proposed)
        hi = np.maximum(old, proposed)
        lo = np.minimum(lo, lo.astype(np.float32))
        hi = np.maximum(hi, hi.astype(np.float32))
        faces = self.faces[self._pairs(np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf))]
        def query(positions):
            return {tuple(pair.ravel()) for pair in self._pierced_faces(positions, faces)}
        return query

    def _residual(self, old, x, inverse_mass, pins, skin):
        applied = 0
        unit = np.array([1.,-1.])
        intersections = self._intersections(x)
        for indices in intersections:
            normal = _separating_normal(old[indices],x[indices])
            if normal is None:
                continue
            # Two independently rounded witness points must remain separated
            # when published. The projected sum of one coordinate ulp on each
            # endpoint bounds the relative float32 quantization error.
            spacing = abs(np.spacing(x[indices].astype(np.float32))).reshape(-1,3)
            margin = max(skin,float(2*spacing.max(axis=0) @ abs(normal)))
            a,b = indices
            # Project only violated extrema. Other panel nodes do not move.
            for _ in range(6):
                left,right = a[np.argmin(x[a] @ normal)], b[np.argmax(x[b] @ normal)]
                if not _constrain(x,np.array([left,right]),unit,normal,margin,inverse_mass,pins):
                    break
                applied += 1
        return applied, bool(len(intersections))

    def intersection_keys(self, positions):
        """Stable material face pairs pierced at solver or exported mesh precision."""
        return {tuple(faces.ravel()) for faces in self._intersections(positions)}

    def _limit_islands(self, old, x, pins, proposal):
        changed = 0
        # Recheck neighbors: limiting one impact can expose the neighboring
        # triangle sharing a vertex. Exit immediately when the island is clear.
        for _ in range(16):
            pairs = self._intersections(x)
            if not len(pairs):
                break
            movable = False
            for faces in pairs:
                prior, now = old[faces], x[faces]
                # Swept backtracking only needs a separating axis at the start.
                # A finite rotation can reverse both faces' final candidate axes.
                unordered = _separating_normal(prior,prior) is None
                if not (_pierced(now[:1],now[1:])|_pierced(now[1:],now[:1]))[0]:
                    rounded = now.astype(np.float32).astype(np.float64)
                    if not (_pierced(rounded[:1],rounded[1:])|_pierced(rounded[1:],rounded[:1]))[0]:
                        continue
                island = np.unique(faces)
                for cluster in getattr(pins,"clusters",()):
                    if np.intersect1d(island,cluster.indices).size:
                        island = np.union1d(island,cluster.indices)
                if unordered:
                    # A flat seam allowance may overlap itself in-plane without
                    # a side ordering. Keep the material/floor proposal's normal
                    # displacement when CCD on an adjacent face broke that plane.
                    target = proposal[faces]
                    normal = np.cross(target[0,1]-target[0,0],target[0,2]-target[0,0])
                    length = np.linalg.norm(normal)
                    if length < 1e-15:
                        continue
                    normal /= length
                    if max(np.ptp((p-p[0,0]) @ normal) for p in (prior,target))>1e-10:
                        continue
                    drift = (x[island]-proposal[island]) @ normal
                    if not np.any(drift):
                        continue
                    x[island] -= drift[:,None]*normal
                    changed += 1
                    movable = True
                    continue
                delta = x[island]-old[island]
                if not np.any(delta):
                    continue
                # Find the first swept feature at which the last correction
                # disturbed this pair. A strictly contacting start uses t=0.
                a,b = faces
                vf = np.array([[v,*t] for group,t in ((a,b),(b,a)) for v in group])
                ee = np.array([[a[i],a[(i+1)%3],b[j],b[(j+1)%3]] for i in range(3) for j in range(3)])
                motion = x-old
                events = _events(old,motion,vf,False)+_events(old,motion,ee,True)
                time = min((float(e[3].min()) for e in events),default=0.)
                alpha = max(0.,time*.95-1e-5)
                x[island] = old[island]+alpha*delta
                changed += 1
                movable = True
            if not movable:
                break
        return changed

    def project(self, old, x, inverse_mass, pins=None, *, iterations=5, skin=2e-8):
        """Modify x in place. Return diagnostics. 'skin' is a numerical margin in metres.

        Never partially undo a full-frame transform. Only impact nodes and their
        connected barycentric pin supports take part in the impulse. Caller must
        verify the resulting cloth and avatar surfaces after any later projection.
        """
        proposal = x.copy()
        total = 0
        candidates = 0
        first = None
        residual = applied = 0
        intersections = False
        for _ in range(iterations):
            events,count = self._contacts(old,x)
            candidates += count
            applied = 0
            if events:
                nodes,coefs,normals,times = (np.concatenate(parts) for parts in zip(*events))
                patches = (np.concatenate([e.patches if hasattr(e,'patches') else
                                           np.full((len(e[0]),2,3),-1) for e in events])
                           if not pins and any(hasattr(e,'patches') for e in events) else None)
                translated = set()
                first = float(times.min()) if first is None else min(first,float(times.min()))
                for j in np.argsort(times,kind="stable"):
                    if translated and not translated.isdisjoint(nodes[j]):
                        continue
                    if patches is not None and patches[j,0,0]>=0:
                        moved=planar_contact.translate_contact(x,nodes[j],coefs[j],normals[j],skin,
                                                               inverse_mass,patches[j])
                        if moved is not None:
                            applied+=moved
                            if moved:
                                translated.update(patches[j].ravel())
                            continue
                    applied += _constrain(x,nodes[j],coefs[j],normals[j],skin,inverse_mass,pins)
            # Even with no positive-time impact, touching initial edges can open
            # into an interior crossing. Check the actual export precision too.
            extra, intersections = self._residual(old,x,inverse_mass,pins,skin)
            residual += extra
            applied += extra
            total += applied
            if not applied:
                break
        limited = self._limit_islands(old,x,pins,proposal) if intersections else 0
        if intersections and __package__:
            remaining=self._intersections(x)
            if len(remaining) and np.any(self._planar_overlaps(old,remaining) &
                                         self._planar_overlaps(x,remaining)):
                raise ValueError('裁片起始共面并有面积重叠，缺少可判定的接触来向。请分开重叠面或指定褶层。')
        return dict(applied=total,first_time=first,candidate_visits=candidates,residual_impulses=residual,
                    limited_contacts=limited)
