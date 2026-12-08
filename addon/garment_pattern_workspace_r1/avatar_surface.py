"""World-space contact against one static, triangulated Blender mesh."""

from functools import lru_cache
import math

from mathutils.bvhtree import BVHTree
import numpy as np


_EPS = 1e-6  # Metres. Blender's BVH uses single-precision coordinates.
_BARY_EPS = 1e-6
_SIDES = ((0, 1), (1, 2), (2, 0))
_RAYS = tuple(np.asarray(ray) / np.linalg.norm(ray) for ray in
              ((1., .431, .713), (.239, 1., -.581), (-.647, .351, 1.)))


class ContactError(ValueError):
    def __init__(self, message, piece_id, world):
        super().__init__(message)
        self.piece_id = piece_id
        self.world = tuple(float(value) for value in world)


def _dot(left, right):
    return np.einsum('...i,...i->...', left, right)


def _normal(triangles):
    normal = np.cross(triangles[..., 1, :] - triangles[..., 0, :],
                      triangles[..., 2, :] - triangles[..., 0, :])
    length = np.linalg.norm(normal, axis=-1)
    return normal / np.maximum(length[..., None], 1e-30)


def _tree(vertices, triangles):
    return BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)


def _edges(faces, vertex_count):
    edges = np.sort(faces[:, _SIDES], axis=2).reshape((-1, 2))
    keys = edges[:, 0] * np.int64(vertex_count) + edges[:, 1]
    order = np.argsort(keys)
    cuts = np.flatnonzero(np.diff(keys[order])) + 1
    boundaries = np.r_[0, cuts, len(order)]
    paired = boundaries[:-1][np.diff(boundaries) == 2]
    return keys, order, order[paired], order[paired + 1]


def _closed_components(keys, order, left, right):
    links = np.full((len(order), 2), -1, dtype=np.int32)
    joined = keys[order[1:]] == keys[order[:-1]]
    links[order[:-1][joined], 0] = order[1:][joined] // 3
    links[order[1:][joined], 1] = order[:-1][joined] // 3
    closed = np.zeros(len(order), dtype=bool)
    closed[left], closed[right] = True, True
    complete = closed.reshape((-1, 3)).all(axis=1)
    if not complete.any():
        return
    neighbors = links.reshape((-1, 6)).tolist()
    unseen = set(range(len(complete)))
    while unseen:
        start = unseen.pop()
        todo = [start]
        component = [start]
        while todo:
            for index in neighbors[todo.pop()]:
                if index in unseen:
                    unseen.remove(index)
                    todo.append(index)
                    component.append(index)
        if complete[component].all():
            yield np.asarray(component)


def _inside_tree(tree, point, direction, limit):
    crossings = 0
    while limit > _EPS:
        hit, _, _, distance = tree.ray_cast(point, direction, limit)
        if hit is None:
            break
        # Count both windings and advance past edges shared by two triangles.
        if distance > _EPS:
            crossings += 1
        point = np.asarray(hit) + direction * (_EPS * 2)
        limit -= max(distance, 0.) + _EPS * 2
    return crossings % 2


def _barycentric(triangle, points):
    a, b, c = np.moveaxis(triangle, -2, 0)
    ab, ac, ap = b - a, c - a, points - a
    bb, cc, bc = _dot(ab, ab), _dot(ac, ac), _dot(ab, ac)
    pb, pc = _dot(ap, ab), _dot(ap, ac)
    det = bb * cc - bc * bc
    u = (cc * pb - bc * pc) / np.maximum(det, 1e-30)
    v = (bb * pc - bc * pb) / np.maximum(det, 1e-30)
    return np.stack((1. - u - v, u, v), axis=-1), det


def _contains(triangle, points, tolerance=_BARY_EPS):
    weights, determinant = _barycentric(triangle, points)
    return (determinant > 1e-30) & (weights.min(axis=-1) >= -tolerance)


def _coplanar_edge(begin, end, body, shared):
    weights, determinant = _barycentric(body, np.stack((begin, end)))
    if np.any(determinant <= 1e-30):
        return None
    lo, hi = 0., 1.
    for a, b in weights.T:
        if a < -_BARY_EPS and b < -_BARY_EPS:
            return None
        if min(a, b) < -_BARY_EPS:
            root = (-_BARY_EPS - a) / (b - a)
            if a < b:
                lo = max(lo, root)
            else:
                hi = min(hi, root)
    if (hi - lo) * np.linalg.norm(end - begin) <= 2 * _EPS:
        return None
    middle = (lo + hi) * .5
    weight = weights[0] + middle * (weights[1] - weights[0])
    # A line on an open outer edge is a graze. A diagonal shared by
    # coplanar body triangles is interior to the body sheet.
    if np.any((weight[[2, 0, 1]] <= _BARY_EPS) & ~shared):
        return None
    return begin + middle * (end - begin)


def _opposites(faces, vertex_count):
    if not len(faces):
        return np.empty_like(faces)
    _, _, left, right = _edges(faces, vertex_count)
    result = np.full(faces.size, -1, dtype=np.int64)
    result[left] = faces[right // 3, (right + 2) % 3]
    result[right] = faces[left // 3, (left + 2) % 3]
    return result.reshape((-1, 3))


def _piercing_segments(triangles, distances, other, *, collect=None):
    for left, right in _SIDES:
        start, end = distances[:, left], distances[:, right]
        crosses = (np.minimum(start, end) < -_EPS) & (np.maximum(start, end) > _EPS)
        indices = np.flatnonzero(crosses)
        if not len(indices):
            continue
        a, b = triangles[indices, left], triangles[indices, right]
        ratio = start[indices] / (start[indices] - end[indices])
        hits = a + (b - a) * ratio[:, None]
        valid = np.flatnonzero(_contains(other[indices], hits))
        if len(valid):
            if collect is not None:
                collect[indices[valid]] = True
                continue
            return indices[valid[0]], hits[valid[0]]
    return None


def _intersections(cloth, body, normals):
    if not len(cloth):
        return None
    sides = _dot(cloth - body[:, :1], normals[:, None])
    hit = _piercing_segments(cloth, sides, body)
    if hit is not None:
        return hit
    sides = _dot(body - cloth[:, :1], _normal(cloth)[:, None])
    return _piercing_segments(body, sides, cloth)


def _crossing_roots(coefficients):
    """Return primitive IDs and interior crossing times in the reference order."""
    scale = np.max(np.abs(coefficients), axis=1)
    tolerance = scale * 1e-9
    degree = coefficients.shape[1] - 1
    a, b, c = coefficients[:, :3].T
    if degree == 2:
        bounds = np.column_stack((a, a + b / 2., a + b + c))
    else:
        d = coefficients[:, 3]
        bounds = np.column_stack((a, a + b / 3., a + 2. * b / 3. + c / 3., a + b + c + d))
    crossing = (bounds.min(axis=1) < -tolerance) & (bounds.max(axis=1) > tolerance)
    indices = np.flatnonzero(crossing)
    if not indices.size:
        return indices, scale[:0]
    values = coefficients[indices]
    thresholds = tolerance[indices]
    degrees = np.ones(len(indices), dtype=np.int8)
    for power in range(2, degree + 1):
        degrees[np.abs(values[:, power]) >= thresholds] = power

    primitive_ids, crossing_times = [], []
    for power in range(1, degree + 1):
        rows = np.flatnonzero(degrees == power)
        if not rows.size:
            continue
        polynomial = values[rows, :power + 1]
        if power == 1:
            roots = (-polynomial[:, 0] / polynomial[:, 1])[:, None]
        else:
            # Match the companion matrix used by the host's numpy.polynomial.polyroots.
            companion = np.zeros((len(rows), power, power))
            diagonal = np.arange(power - 1)
            companion[:, diagonal + 1, diagonal] = 1.
            companion[:, :, -1] = -polynomial[:, :-1] / polynomial[:, power, None]
            roots = np.linalg.eigvals(companion)
        interior = (np.abs(roots.imag) < 1e-8) & (roots.real > 1e-7) & (roots.real < 1. - 1e-7)
        row, column = np.nonzero(interior)
        times = roots.real[row, column]
        derivative = np.zeros(len(times))
        for exponent in range(power, 0, -1):
            derivative = derivative * times + exponent * polynomial[row, exponent]
        valid = np.abs(derivative) > thresholds[rows[row]]
        primitive_ids.append(indices[rows[row[valid]]])
        crossing_times.append(times[valid])

    ids, times = np.concatenate(primitive_ids), np.concatenate(crossing_times)
    order = np.lexsort((times, ids))
    return ids[order], times[order]


def _swept_crossing(old, cloth, body, *, witness=False, collect=None):
    if not len(old):
        return None
    if len(old) < 4:
        return _swept_candidates(old, cloth, body, witness=witness, collect=collect)
    # Every moving cloth vertex stays between its two endpoint projections.
    # A fixed skin triangle entirely beyond that slab cannot meet it mid-step.
    anchor = old[:, 0]
    normal = np.cross(old[:, 1] - anchor, old[:, 2] - anchor)
    before = np.einsum('nvi,ni->nv', old - anchor[:, None], normal)
    after = np.einsum('nvi,ni->nv', cloth - anchor[:, None], normal)
    fixed = np.einsum('nvi,ni->nv', body - anchor[:, None], normal)
    tolerance = _EPS * np.linalg.norm(normal, axis=1)
    low = np.minimum(before.min(axis=1), after.min(axis=1)) - tolerance
    high = np.maximum(before.max(axis=1), after.max(axis=1)) + tolerance
    keep = np.flatnonzero(~((fixed.min(axis=1) > high) | (fixed.max(axis=1) < low)))
    if not len(keep):
        return None
    if len(keep) == len(old):
        return _swept_candidates(old, cloth, body, witness=witness, collect=collect)
    flags = collect[keep] if collect is not None else None
    hit = _swept_candidates(old[keep], cloth[keep], body[keep], witness=witness, collect=flags)
    if collect is not None:
        collect[keep] = flags
    if hit is not None:
        return (keep[hit[0]], *hit[1:])
    return None


def _swept_candidates(old, cloth, body, *, witness=False, collect=None):
    # Bound the nine simultaneous edge pairs even for a full garment mesh.
    # The reference ranks the primitive before the pair. Keep the first
    # block on rank ties so splitting cannot change the reported witness.
    block_size = 2048
    if len(old) <= block_size:
        event = _swept_block(old, cloth, body, witness, collect)
        return None if event is None else event[1:]
    best = None
    for start in range(0, len(old), block_size):
        block = slice(start, start + block_size)
        flags = None if collect is None else collect[block]
        event = _swept_block(old[block], cloth[block], body[block], witness, flags)
        if event is not None and (best is None or event[0] < best[0]):
            rank, row, *detail = event
            best = (rank, start + row, *detail)
            if rank == 0:
                break
    return None if best is None else best[1:]


def _swept_block(old, cloth, body, witness, collect):
    # The BVH separately checks moving cloth vertices against static skin faces.
    delta = cloth - old
    a, b, c = old.transpose(1, 0, 2)
    da, db, dc = delta.transpose(1, 0, 2)
    ab, ac, dab, dac = b - a, c - a, db - da, dc - da
    n0 = np.cross(ab, ac)
    n1 = np.cross(dab, ac) + np.cross(ab, dac)
    n2 = np.cross(dab, dac)
    # Primitive-major rows preserve the reference winner: first primitive,
    # then pair index, then the first qualifying crossing time.
    count = len(old)
    vertices = body.transpose(1, 0, 2)
    offset = vertices - a
    coeff = np.stack((_dot(n0, offset), _dot(n1, offset) - _dot(n0, da),
                      _dot(n2, offset) - _dot(n1, da),
                      np.broadcast_to(-_dot(n2, da), (3, count))), axis=-1)
    rows, times = _crossing_roots(coeff.reshape(-1, 4))
    if rows.size:
        vertex, ids = np.divmod(rows, count)
        sites = body[ids, vertex]
        faces = old[ids] + times[:, None, None] * delta[ids]
        weights, determinant = _barycentric(faces, sites)
        hits = np.flatnonzero((determinant > 1e-30) & (weights.min(axis=1) >= _BARY_EPS))
        if hits.size:
            if collect is None:
                k = hits[0]
                if witness:
                    return vertex[k], ids[k], sites[k], weights[k], _normal(faces[k]), times[k]
                return vertex[k], ids[k], sites[k]
            collect[ids[hits]] = True

    starts = old.transpose(1, 0, 2)[:, None]
    edges = (old[:, (1, 2, 0)] - old).transpose(1, 0, 2)[:, None]
    motion = delta.transpose(1, 0, 2)[:, None]
    stretch = (delta[:, (1, 2, 0)] - delta).transpose(1, 0, 2)[:, None]
    fixed_starts = vertices[None]
    fixed_edges = (body[:, (1, 2, 0)] - body).transpose(1, 0, 2)[None]
    n0, n1 = np.cross(edges, fixed_edges), np.cross(stretch, fixed_edges)
    offset = fixed_starts - starts
    coeff = np.stack((_dot(n0, offset), _dot(n1, offset) - _dot(n0, motion),
                      -_dot(n1, motion)), axis=-1)
    rows, times = _crossing_roots(coeff.reshape(-1, 3))
    if rows.size:
        primitive, ids = np.divmod(rows, count)
        moving_side, fixed_side = np.divmod(primitive, 3)
        origin = starts[moving_side, 0, ids] + times[:, None] * motion[moving_side, 0, ids]
        edge = edges[moving_side, 0, ids] + times[:, None] * stretch[moving_side, 0, ids]
        fixed = fixed_edges[0, fixed_side, ids]
        off = fixed_starts[0, fixed_side, ids] - origin
        normal = np.cross(edge, fixed)
        divisor = _dot(normal, normal)
        safe_divisor = np.maximum(1e-24, divisor)
        u = _dot(np.cross(off, fixed), normal) / safe_divisor
        v = _dot(np.cross(off, edge), normal) / safe_divisor
        hits = np.flatnonzero((divisor > 1e-24) & (u > _BARY_EPS) & (u < 1. - _BARY_EPS)
                              & (v > _BARY_EPS) & (v < 1. - _BARY_EPS))
        if hits.size:
            if collect is None:
                k = hits[0]
                point = origin[k] + u[k] * edge[k]
                if witness:
                    bary = np.zeros(3)
                    left, right = _SIDES[moving_side[k]]
                    bary[left], bary[right] = 1. - u[k], u[k]
                    return 3 + primitive[k], ids[k], point, bary, normal[k] / np.sqrt(divisor[k]), times[k]
                return 3 + primitive[k], ids[k], point
            collect[ids[hits]] = True
    return None


class _FaceBounds:
    """Static face hierarchy with Cartesian bounds and a local normal slab."""

    _LEAF = 64

    def __init__(self, faces, minimum, maximum, normals):
        centers = (minimum + maximum) * .5
        bounds, slabs, children, leaves = [], [], [], []

        def build(indices):
            node = len(bounds)
            low, high = minimum[indices].min(axis=0), maximum[indices].max(axis=0)
            bounds.append((low, high))
            axis = normals[indices[len(indices) // 2]]
            projections = faces[indices] @ axis
            slabs.append((*axis, projections.min(), projections.max()))
            children.append((-1, -1))
            leaves.append(())
            if len(indices) <= self._LEAF:
                leaves[node] = indices
            else:
                center = centers[indices]
                coordinate = center[:, np.ptp(center, axis=0).argmax()]
                median = len(indices) // 2
                order = np.argpartition(coordinate, median)
                children[node] = build(indices[order[:median]]), build(indices[order[median:]])
            return node

        build(np.arange(len(faces)))
        self.lower, self.upper = np.asarray(bounds).transpose(1, 0, 2)
        self.slabs = np.asarray(slabs)
        self.children = np.asarray(children)
        self.leaves = leaves
        self.leaf_indices = np.full((len(leaves), self._LEAF), -1, dtype=np.int32)
        for node, leaf in enumerate(leaves):
            self.leaf_indices[node, :len(leaf)] = leaf
        ids = self.leaf_indices
        valid = ids >= 0
        self.face_counts = np.count_nonzero(valid, axis=1)
        self.packed_boxes = tuple((np.where(valid, minimum[:, axis][ids], np.inf),
                                   np.where(valid, maximum[:, axis][ids], -np.inf))
                                  for axis in range(3))

    def leaf_pairs(self, cloth, old, lower, upper, cloth_ids, padding=0.):
        from .avatar_bounds import leaf_levels
        levels=leaf_levels(self,cloth,old,lower,upper,cloth_ids,_EPS+padding)
        if levels is not None:
            yield from levels
            return
        endpoints = np.concatenate((cloth, old), axis=1)
        epsilon = _EPS + padding
        nodes = np.zeros(len(cloth_ids), dtype=np.int64)
        while len(nodes):
            same_box = ((self.lower[nodes] <= upper[cloth_ids] + epsilon) &
                        (self.upper[nodes] >= lower[cloth_ids] - epsilon)).all(axis=1)
            nodes, cloth_ids = nodes[same_box], cloth_ids[same_box]
            slabs = self.slabs[nodes]
            height = np.einsum('nki,ni->nk', endpoints[cloth_ids], slabs[:, :3])
            same_slab = ((height.min(axis=1) <= slabs[:, 4] + epsilon) &
                         (height.max(axis=1) >= slabs[:, 3] - epsilon))
            nodes, cloth_ids = nodes[same_slab], cloth_ids[same_slab]
            children = self.children[nodes]
            leaf = children[:, 0] < 0
            if leaf.any():
                yield cloth_ids[leaf], nodes[leaf]
            nodes = children[~leaf].ravel()
            cloth_ids = np.repeat(cloth_ids[~leaf], 2)

    def candidates(self, cloth, old, lower, upper, cloth_ids, padding=0.):
        for indices, nodes in self.leaf_pairs(cloth, old, lower, upper, cloth_ids, padding):
            for face, node in zip(indices, nodes):
                yield face, self.leaves[node]


def _solid_shells(vertices, triangles, components, lower, upper, full_tree):
    shells = []
    for component in components:
        low, high = lower[component].min(axis=0), upper[component].max(axis=0)
        if len(component) == len(triangles):
            tree = full_tree
        else:
            indices, mapped = np.unique(triangles[component], return_inverse=True)
            tree = _tree(vertices[indices], mapped.reshape((-1, 3)))
        shells.append((tree, low, high))
    return shells


def _inside_shell(tree, point, limit):
    if tree.find_nearest(point, _EPS)[0] is not None:
        return False
    first = _inside_tree(tree, point, _RAYS[0], limit)
    second = _inside_tree(tree, point, _RAYS[1], limit)
    return first if first == second else _inside_tree(tree, point, _RAYS[2], limit)


def _inside_shells(shells, point):
    for tree, low, high in shells:
        if np.any(point <= low) or np.any(point >= high):
            continue
        limit = float(np.linalg.norm(high - low)) + _EPS * 4
        if _inside_shell(tree, point, limit):
            return True
    return False


@lru_cache(maxsize=4)
def _welded_components(connectivity, vertex_count):
    triangles = np.frombuffer(connectivity, dtype=np.int64).reshape((-1, 3))
    return tuple(_closed_components(*_edges(triangles, vertex_count)))


def closed_mesh_contains(vertices, triangles, tree, points):
    """Test world points only against closed components of an existing BVH."""
    # Exact duplicate vertices from split normals still describe the same shell.
    _, indices = np.unique(vertices, axis=0, return_inverse=True)
    connectivity = np.asarray(indices[triangles], dtype=np.int64).tobytes()
    components = _welded_components(connectivity, len(vertices))
    inside = np.zeros(len(points), dtype=bool)
    if not components:
        return inside
    faces = vertices[triangles]
    shells = _solid_shells(vertices, triangles, components, faces.min(axis=1), faces.max(axis=1), tree)
    for shell, low, high in shells:
        limit = float(np.linalg.norm(high - low)) + _EPS * 4
        nearby = np.flatnonzero(~inside & ((points > low) & (points < high)).all(axis=1))
        for index in nearby:
            inside[index] = _inside_shell(shell, points[index], limit)
    return inside


class Surface:
    def __init__(self, vertices, triangles, clearance_mm):
        vertices = np.asarray(vertices, dtype=np.float64)
        triangles = np.asarray(triangles, dtype=np.int64).reshape((-1, 3))
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
            raise ValueError('静态人台没有有限的世界坐标。')
        if not len(triangles) or triangles.min() < 0 or triangles.max() >= len(vertices):
            raise ValueError('静态人台没有有效的三角面。')
        self.clearance = float(clearance_mm) * .001
        if not math.isfinite(self.clearance) or self.clearance < 0.:
            raise ValueError('人台接触间隙须为非负毫米数。')
        corners = vertices[triangles]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        triangles = triangles[np.linalg.norm(normals, axis=1) > 1e-18]
        if not len(triangles):
            raise ValueError('静态人台没有非退化三角面。')
        used = vertices[triangles]
        self.origin = (used.min(axis=(0, 1)) + used.max(axis=(0, 1))) * .5
        local = vertices - self.origin
        self.faces = local[triangles]
        self.lower, self.upper = self.faces.min(axis=1), self.faces.max(axis=1)
        self.minimum, self.maximum = self.lower.min(axis=0), self.upper.max(axis=0)
        self.normals = _normal(self.faces)
        self._face_bounds = _FaceBounds(self.faces, self.lower, self.upper, self.normals)
        self._bvh = _tree(local, triangles)
        # Exact duplicate vertices from split normals still describe the same shell.
        _, indices = np.unique(local, axis=0, return_inverse=True)
        keys, order, left, right = _edges(indices[triangles], len(local))
        shared = np.abs(_dot(self.normals[left // 3], self.normals[right // 3])) > 1. - 1e-8
        self.shared = np.zeros(triangles.size, dtype=bool)
        self.shared[left[shared]], self.shared[right[shared]] = True, True
        self.shared = self.shared.reshape((-1, 3))
        components = _closed_components(keys, order, left, right)
        self._closed = _solid_shells(local, triangles, components, self.lower, self.upper, self._bvh)

    def distance(self, world):
        point = np.asarray(world, dtype=np.float64) - self.origin
        return float(self._bvh.find_nearest(point)[3])

    def near_skin(self, centers, reach):
        """Conservatively reject spheres using the static distance to a nearby grid point."""
        if not hasattr(self, '_distance_grid'):
            self._grid_step = max(.008, float(np.ptp([self.minimum, self.maximum],axis=0).max())/192.)
            shape = np.ceil((self.maximum-self.minimum)/self._grid_step).astype(int)+1
            self._distance_grid = np.full(shape,np.nan,dtype=np.float32)
        grid = self._distance_grid
        idx = np.clip(np.rint((centers-self.minimum)/self._grid_step).astype(np.intp),0,np.array(grid.shape)-1)
        keys = np.ravel_multi_index(idx.T,grid.shape)
        missing = np.unique(keys[np.isnan(grid.ravel()[keys])])
        if len(missing):
            sites = self.minimum+np.stack(np.unravel_index(missing,grid.shape),axis=1)*self._grid_step
            grid.ravel()[missing] = [self._bvh.find_nearest(point)[3] for point in sites]
        extent = np.linalg.norm(centers-(self.minimum+idx*self._grid_step),axis=1)
        # The BVH uses host floats. Include its query/storage rounding in the bound.
        guard = 64*np.finfo(np.float32).eps*(1.+np.maximum(abs(self.minimum),abs(self.maximum)).max()+extent)
        return grid.ravel()[keys] <= reach+extent+guard

    def _inside(self, point):
        return _inside_shells(self._closed, point)

    def preflight(self, piece_id, coords, faces):
        x = np.asarray(coords, dtype=np.float64) - self.origin
        inside_bounds = np.zeros(len(x), dtype=bool)
        for _, low, high in self._closed:
            inside_bounds |= ((x > low) & (x < high)).all(axis=1)
        for index in np.flatnonzero(inside_bounds):
            if self._inside(x[index]):
                self._fail(piece_id, x[index], initial=True)
        hit = self._face_hit(x, np.asarray(faces, dtype=np.int64).reshape((-1, 3)))
        if hit is not None:
            self._fail(piece_id, hit[1], initial=True)

    def bind(self, group, *, material_charts=None):
        return _Contacts(self, group, material_charts=material_charts)

    def _fail(self, piece_id, point, *, initial=False):
        message = ('起摆时裁片已穿入人台，请先挪开裁片。' if initial
                   else '布面有穿过人台的趋势，已保留上一次安全位置。')
        raise ContactError(message, piece_id, point + self.origin)

    def segment_hit(self, start, end):
        """First transverse avatar hit between two world-space points, in metres."""
        delta = np.asarray(end) - np.asarray(start)
        length = float(np.linalg.norm(delta))
        if length <= _EPS:
            return None
        crossing = self._cross(np.asarray(start) - self.origin, delta, length)
        return (crossing[0] + self.origin).tolist() if crossing is not None else None

    def _cross(self, before, delta, length):
        direction = delta / length
        origin, remaining = before, length
        while remaining > _EPS:
            point, _, index, distance = self._bvh.ray_cast(origin, direction, remaining)
            if point is None or remaining - distance <= _EPS:
                return None
            site = np.asarray(point)
            normal = self.normals[index]
            facing = float(direction @ normal)
            if abs(facing) > 1e-8:
                side = -normal if facing > 0. else normal
                if distance > _EPS:
                    return site, side
                probe = min(remaining * .5, 4 * _EPS / abs(facing))
                if origin is before and self._closed and self._inside(site + probe * direction):
                    return site, side
            origin = site + 2 * _EPS * direction
            remaining -= max(distance, 0.) + 2 * _EPS
        return None

    def _face_hit(self, x, faces, previous=None, neighbors=None):
        if previous is None or neighbors is None or len(faces)<128:
            return self._face_hit_full(x,faces,previous,neighbors)
        # A published negative sweep remains negative for an unchanged triangle
        # and its three opposite vertices. Replay a positive subset in original
        # batch order, since the public diagnostic reports the first witness.
        cache=getattr(self,'_clear_sweep',None)
        if cache is not None and cache[0] is faces and cache[1] is neighbors:
            delta=np.any(x!=cache[2],axis=1)
            moved=delta|np.any(previous!=cache[3],axis=1)
            changed=moved[faces].any(axis=1)|np.r_[delta,False][neighbors].any(axis=1)
            rows=np.flatnonzero(changed)
            if not len(rows):
                return None
            if len(rows)<len(faces)//2:
                if self._face_hit_full(x,faces[rows],previous,neighbors[rows]) is None:
                    self._clear_sweep=(faces,neighbors,x.copy(),previous.copy())
                    return None
        hit=self._face_hit_full(x,faces,previous,neighbors)
        if hit is None:
            self._clear_sweep=(faces,neighbors,x.copy(),previous.copy())
        return hit

    def _face_hit_full(self, x, faces, previous=None, neighbors=None):
        if not len(faces):
            return None
        cloth = x[faces]
        old = cloth if previous is None else previous[faces]
        lower = np.minimum(cloth.min(axis=1), old.min(axis=1))
        upper = np.maximum(cloth.max(axis=1), old.max(axis=1))
        face_indices = np.flatnonzero(((lower <= self.maximum + _EPS) &
                                       (upper >= self.minimum - _EPS)).all(axis=1))
        if not len(face_indices):
            return None
        if neighbors is None:
            neighbors = _opposites(faces, len(x))
        adjacent = np.vstack((x, np.full((1, 3), np.nan)))[neighbors]
        # Preserve the traversal and the old 32768-pair narrow phase boundaries.
        bounds = self._face_bounds
        low, high = lower - _EPS, upper + _EPS
        batch_rows, batch_cols, used = [], [], 0

        def narrow():
            if batch_cols:
                return self._pair_hit(cloth,old,adjacent,lower,upper,np.concatenate(batch_rows),
                                      np.concatenate(batch_cols),previous is not None)
            return None

        for rows, nodes in bounds.leaf_pairs(cloth,old,lower,upper,face_indices):
            prefix = np.r_[0,np.cumsum(bounds.face_counts[nodes])]
            first = 0
            while first < len(nodes):
                boundary = prefix[first]+32768-used
                end = min(len(nodes),np.searchsorted(prefix,boundary))
                subset, group = rows[first:end], nodes[first:end]
                box_min, box_max = bounds.packed_boxes[0]
                keep = (box_min[group]<=high[subset,0,None]) & (box_max[group]>=low[subset,0,None])
                for axis in (1,2):
                    box_min, box_max = bounds.packed_boxes[axis]
                    keep &= (box_min[group]<=high[subset,axis,None]) & (box_max[group]>=low[subset,axis,None])
                r, c = np.nonzero(keep)
                if len(r):
                    batch_rows.append(subset[r])
                    batch_cols.append(bounds.leaf_indices[group[r],c])
                used += prefix[end]-prefix[first]
                if used >= 32768:
                    hit = narrow()
                    if hit is not None:
                        return hit
                    used = 0
                    batch_rows.clear()
                    batch_cols.clear()
                first = end
        return narrow()

    def _pair_hit(self, cloth, old, adjacent, lower, upper, cloth_ids, body_ids, swept):
        cloth_ids = np.asarray(cloth_ids, dtype=np.int64)
        body_ids = np.asarray(body_ids, dtype=np.int64)
        eligible = ((self.lower[body_ids] <= upper[cloth_ids] + _EPS) &
                    (self.upper[body_ids] >= lower[cloth_ids] - _EPS)).all(axis=1)
        cloth_ids, body_ids = cloth_ids[eligible], body_ids[eligible]
        from .avatar_bounds import possible_triangles
        cloth_ids,body_ids=possible_triangles(cloth,old,self.faces,cloth_ids,body_ids,_EPS)
        if not len(cloth_ids):
            return None
        shape, body, normals = cloth[cloth_ids], self.faces[body_ids], self.normals[body_ids]
        start = old[cloth_ids]
        begin_side = _dot(start - body[:, :1], normals[:, None])
        end_side = _dot(shape - body[:, :1], normals[:, None])
        meets_plane = ((np.minimum(begin_side, end_side).min(axis=1) < -_EPS) &
                       (np.maximum(begin_side, end_side).max(axis=1) > _EPS))
        on_plane = np.abs(end_side).min(axis=1) <= _EPS
        chosen = np.flatnonzero(meets_plane | on_plane)
        hit = _intersections(shape[chosen], body[chosen], normals[chosen])
        if hit is not None:
            return cloth_ids[chosen[hit[0]]], hit[1]
        on_edge = np.abs(end_side) <= _EPS
        aligned = np.flatnonzero(on_edge.sum(axis=1) == 2)
        for edge, (left, right) in enumerate(_SIDES):
            candidates = aligned[~on_edge[aligned, (edge + 2) % 3]]
            points = adjacent[cloth_ids[candidates], edge]
            sides = _dot(points - body[candidates, 0], normals[candidates])
            across = sides * np.sign(end_side[candidates, (edge + 2) % 3]) < -_EPS
            for index in candidates[across]:
                hit = _coplanar_edge(*shape[index, [left, right]], body[index], self.shared[body_ids[index]])
                if hit is not None:
                    return cloth_ids[index], hit
        if swept:
            chosen = np.flatnonzero(meets_plane & (np.abs(shape - start).max(axis=(1, 2)) > _EPS))
            hit = _swept_crossing(start[chosen], shape[chosen], body[chosen])
            if hit is not None:
                return cloth_ids[chosen[hit[0]]], hit[1]
        return None


class _Contacts:
    def __init__(self, surface, group, *, material_charts=None):
        self.surface = surface
        self.faces = np.asarray(group.triangles, dtype=np.int64).reshape((-1, 3))
        self.neighbors = _opposites(self.faces, len(group.points))
        self.incident = [[] for _ in group.points]
        for face_id, face in enumerate(self.faces):
            for vertex in face:
                self.incident[vertex].append(face_id)
        self.owners = np.empty(len(group.points), dtype=object)
        for piece_id, offset, count in group.pieces:
            self.owners[offset:offset + count] = piece_id
        from .face_contact import MaterialNeighbors
        self.material_neighbors = MaterialNeighbors.build(group,self.faces,material_charts,surface.clearance)
        self.sewing = None

    def project(self, x, old, *, inverse_mass=None):
        surface = self.surface
        before, current = old - surface.origin, x - surface.origin
        # Preserve the contact side of an open sheet across substeps even
        # when its requested margin is zero.
        gap = max(surface.clearance, 4 * _EPS)
        delta = current - before
        lengths = np.linalg.norm(delta, axis=1)
        eligible = ((np.minimum(before, current) <= surface.maximum + gap + _EPS) &
                    (np.maximum(before, current) >= surface.minimum - gap - _EPS)).all(axis=1)
        rows = np.flatnonzero(eligible)
        eligible[rows] &= surface.near_skin((before[rows]+current[rows])*.5, lengths[rows]*.5+gap+_EPS)
        if inverse_mass is not None:
            eligible &= np.asarray(inverse_mass) > 0.
        touched = np.zeros(len(x), dtype=bool)
        normals = np.zeros_like(current)
        for index in np.flatnonzero(eligible & (lengths > _EPS)):
            hit = surface._cross(before[index], delta[index], lengths[index])
            if hit is None:
                continue
            site, side = hit
            current[index] += max(gap - float((current[index] - site) @ side), 0.) * side
            touched[index], normals[index] = True, side

        candidates = np.flatnonzero(eligible)
        for _ in range(3):
            indices, sites, faces, distances = [], [], [], []
            from .avatar_bounds import possible_skin
            possible=possible_skin(surface,current[candidates],gap+_EPS)
            if possible is not None:
                candidates=candidates[possible]
            for index in candidates:
                site, _, face, distance = surface._bvh.find_nearest(current[index], gap + _EPS)
                if site is not None:
                    indices.append(index)
                    sites.append(tuple(site))
                    faces.append(face)
                    distances.append(distance)
            if not indices:
                break
            indices, sites, distances = np.asarray(indices), np.asarray(sites), np.asarray(distances)
            offset = current[indices] - sites
            sides = offset / np.maximum(np.linalg.norm(offset, axis=1)[:, None], 1e-30)
            coincident = distances <= _EPS
            planes = surface.normals[np.asarray(faces)[coincident]]
            facing = _dot(before[indices[coincident]] - sites[coincident], planes)
            endpoint = _dot(offset[coincident], planes)
            facing = np.where(np.abs(facing) > _EPS / 8, facing, endpoint)
            dominant = planes[np.arange(len(planes)), np.abs(planes).argmax(axis=1)]
            facing = np.where(np.abs(facing) > _EPS / 8, facing, dominant)
            sides[coincident] = np.where(facing[:, None] >= 0., planes, -planes)
            penetrating = distances < gap - _EPS
            new_contact = ~touched[indices] | penetrating
            normals[indices[new_contact]] = sides[new_contact]
            touched[indices] = True
            candidates = indices[penetrating]
            current[candidates] = sites[penetrating] + gap * sides[penetrating]
        # Apply the net vertex-contact correction through the same sewn stations
        # used by the face-contact pass. An unloaded bank can move without
        # touching the body itself; it must not gain a friction contact.
        propagated = None
        if self.sewing is not None and self.sewing.regions:
            initial = x - surface.origin
            incident = np.flatnonzero(touched & (np.max(np.abs(current-initial), axis=1) > 1e-14))
            if len(incident):
                propagated, shifts = self.sewing.distribute(incident, current[incident]-initial[incident])
                current[incident] = initial[incident]
                current[propagated] = initial[propagated] + shifts
        from . import face_contact
        clusters = self.material_neighbors
        if clusters:
            clusters.coherent(x-surface.origin,current,inverse_mass,touched,normals)
        written = face_contact.project(self, current, before, gap, inverse_mass, touched, normals)
        indices = np.flatnonzero(touched)
        if propagated is not None:
            x[propagated] = current[propagated] + surface.origin
        if written is not None:
            x[written] = current[written] + surface.origin
        x[indices] = current[indices] + surface.origin
        return indices, normals[indices]

    def verify(self, x, old):
        surface = self.surface
        before, current = old - surface.origin, x - surface.origin
        delta = current - before
        lengths = np.linalg.norm(delta, axis=1)
        eligible = ((np.minimum(before, current) <= surface.maximum + _EPS) &
                    (np.maximum(before, current) >= surface.minimum - _EPS)).all(axis=1)
        for index in np.flatnonzero(eligible & (lengths > _EPS)):
            hit = surface._cross(before[index], delta[index], lengths[index])
            if hit is not None:
                surface._fail(self.owners[index], hit[0])
        hit = surface._face_hit(current, self.faces, before, self.neighbors)
        if hit is not None:
            index, point = hit
            surface._fail(self.owners[self.faces[index, 0]], point)
