"""Implicit orthotropic cloth elasticity in the original two-dimensional paper chart."""

import numpy as np


# Stiffness divided by the reference areal density. User values are relative
# compliances around these membrane and flexural baselines.
_EXTENSION = 180.
_SHEAR = 70.
_BENDING = .0025
_PROPERTIES = ('warp_stretch', 'weft_stretch', 'warp_bend', 'weft_bend')


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def _norm(rows):
    return np.linalg.norm(rows, axis=1)


def _unit(rows):
    return rows / np.maximum(_norm(rows), 1e-12)[:, None]


def _directional(chart, triangles, axis):
    a, b, c = chart[triangles].transpose(1, 0, 2)
    p, q = b - a, c - a
    det = p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]
    if np.any(np.abs(det) < 1e-16):
        raise ValueError('纸样材料坐标含有退化三角形，无法计算经纬方向。')
    dx, dy = axis[..., 0], axis[..., 1]
    j = (q[:, 1] * dx - q[:, 0] * dy) / det
    k = (p[:, 0] * dy - p[:, 1] * dx) / det
    return np.column_stack((-j - k, j, k)), np.abs(det) * .5


def _bend_normal(world, hinges):
    a, b, c, d = world[hinges].transpose(1, 0, 2)
    edge = b - a
    left, right = _unit(np.cross(edge, c - a)), _unit(np.cross(d - a, edge))
    average = left + right
    return np.where((_norm(average) > 1e-8)[:, None], _unit(average), left)


def _basis(axis):
    return np.stack((axis, (-axis[1], axis[0])))


def _band_order(count, rows, cols):
    """Reverse Cuthill-McKee ordering on the material's local stiffness graph."""
    graph = [[] for _ in range(count)]
    for row, col in zip(rows, cols):
        if row != col:
            graph[row].append(col)
    degree = [len(neighbors) for neighbors in graph]
    for neighbors in graph:
        neighbors.sort(key=degree.__getitem__)
    seen = bytearray(count)
    order = []
    for root in sorted(range(count), key=degree.__getitem__):
        if seen[root]:
            continue
        seen[root] = 1
        queue = [root]
        for point in queue:
            for neighbor in graph[point]:
                if not seen[neighbor]:
                    seen[neighbor] = 1
                    queue.append(neighbor)
        order.extend(reversed(queue))
    return np.asarray(order, dtype=np.int64)


class _BlockSystem:
    """Factor a narrow mesh matrix once per time step size, without a dense point matrix."""

    _BLOCK = 32

    @classmethod
    def create(cls, sparse, mass):
        rows, cols, entries = sparse
        count = len(mass)
        order = _band_order(count, rows, cols)
        indices = np.empty_like(order)
        indices[order] = np.arange(count)
        rows, cols = indices[rows], indices[cols]
        size = cls._BLOCK
        bands = int(np.max(np.abs(rows // size - cols // size)))
        blocks = (count + size - 1) // size
        if bands > 7 or blocks * (bands + 1) * size * size > 6_000_000:
            return None
        return cls(rows, cols, entries, order, mass, blocks, bands)

    def __init__(self, rows, cols, values, order, mass, blocks, bands):
        size = self._BLOCK
        lower = rows // size >= cols // size
        rows, cols = rows[lower], cols[lower]
        self.bands, self.order = bands, order
        self.blocks = np.zeros((blocks, bands + 1, size, size))
        self.blocks[rows // size, rows // size - cols // size, rows % size, cols % size] = values[lower]
        self.mass = np.ones(blocks * size)
        self.mass[:len(mass)] = mass[order]
        self.factored = None

    def factor(self, inertia):
        if self.factored is not None and self.factored[0] == inertia:
            return self.factored[1:]
        size = self._BLOCK
        band = self.blocks.copy()
        diagonal = np.arange(size)
        band[:, 0, diagonal, diagonal] += inertia * self.mass.reshape((-1, size))
        inverse = np.empty_like(band[:, 0])
        identity = np.eye(size)
        for i in range(len(band)):
            stop = min(i + self.bands + 1, len(band))
            inverse[i] = np.linalg.solve(np.linalg.cholesky(band[i, 0]), identity)
            for j in range(i + 1, stop):
                band[j, j - i] = band[j, j - i] @ inverse[i].T
            for j in range(i + 1, stop):
                for k in range(j, stop):
                    band[k, k - j] -= band[k, k - i] @ band[j, j - i].T
        self.factored = inertia, band, inverse
        return band, inverse

    def solve(self, residual, inertia):
        band, inverse = self.factor(inertia)
        count, columns = residual.shape
        result = np.zeros((len(band), self._BLOCK, columns))
        flat = result.reshape((-1, columns))
        flat[:count] = residual[self.order]
        for i in range(len(band)):
            for j in range(max(0, i - self.bands), i):
                result[i] -= band[i, i - j] @ result[j]
            result[i] = inverse[i] @ result[i]
        for i in reversed(range(len(band))):
            for j in range(i + 1, min(i + self.bands + 1, len(band))):
                result[i] -= band[j, j - i].T @ result[j]
            result[i] = inverse[i].T @ result[i]
        displacement = np.empty_like(residual)
        displacement[self.order] = flat[:count]
        return displacement


class _Sheet:
    """One material sheet. The constant implicit matrix connects the whole piece."""

    def __init__(self, segment, world, inverse, reference, chart, warp, factors, triangles, hinges,
                 *, paper_rest=False, shear_ease=1.):
        self.segment, self.count = segment, len(chart)
        self.triangles, self.hinges = triangles, hinges
        self.triangle_count = len(triangles)
        basis = _basis(warp)
        dw, area = _directional(chart, triangles, basis[0])
        dv, _ = _directional(chart, triangles, basis[1])
        cw = area / reference
        shear = cw * _SHEAR / shear_ease
        weights = np.concatenate((cw * _EXTENSION / factors[0], cw * _EXTENSION / factors[1], shear, shear))

        # The jump of the material derivative across an edge estimates
        # curvature on the corresponding dual strip. Only its normal
        # component is penalized, leaving in-plane extension independent.
        a, b, c, d = chart[hinges].transpose(1, 0, 2)
        edge = b - a
        length = _norm(edge)
        across = _unit(np.column_stack((-edge[:, 1], edge[:, 0])))
        left, _ = _directional(chart, hinges[:, (0, 1, 2)], across)
        right, _ = _directional(chart, hinges[:, (0, 1, 3)], across)
        jump = np.column_stack((left[:, :2] - right[:, :2], left[:, 2], -right[:, 2]))
        span = np.abs(_dot(c - a, across)) + np.abs(_dot(d - a, across))
        warp_share = np.clip(_dot(across, basis[0]) ** 2, 0., 1.)
        stiffness = (warp_share / np.sqrt(factors[2]) + (1. - warp_share) / np.sqrt(factors[3])) ** 2
        bending = length * _BENDING * stiffness / (np.maximum(span, 1e-12) * reference)

        supports = np.column_stack((triangles, triangles[:, 0]))
        self.indices = np.concatenate((supports, supports, supports, supports, hinges))
        w = np.column_stack((dw, np.zeros(len(dw))))
        v = np.column_stack((dv, np.zeros(len(dv))))
        self.coefficients = np.concatenate((w, v, w, v, jump))
        self.flat_indices = self.indices.ravel()
        self.weighted = np.r_[weights, bending][:, None] * self.coefficients
        initial = self._project(world)
        u, v, curvature = self._components(initial)
        if paper_rest:
            # u and v are world distances per metre of the orthonormal paper basis.
            self.rest_length = (np.ones(len(triangles)), np.ones(len(triangles)))
            self.rest_shear = np.full(len(triangles), np.pi / 2.)
            self.rest_bend = np.zeros(len(hinges))
            self.rest_double_area = 2. * area
        else:
            self.rest_length = (_norm(u), _norm(v))
            self.rest_shear = np.arctan2(_norm(np.cross(u, v)), _dot(u, v))
            self.rest_bend = _dot(curvature, _bend_normal(world, hinges))
            a, b, c = world[triangles].transpose(1, 0, 2)
            self.rest_double_area = _norm(np.cross(b - a, c - a))
        self.rest_shear_axis = _unit(np.cross(u, v))

        # Positional constraints, including an off-vertex pin, start on the placed surface.
        self.rest = world.copy()
        self.inverse = inverse.copy()
        self.elastic_diagonal = np.bincount(self.flat_indices, (self.weighted * self.coefficients).ravel(),
                                            minlength=self.count)
        self.locked = np.empty(0, dtype=np.int64)
        self.anchor_cache = None
        self.anchors = None
        self._prepare_free()

    def physical_weights(self, reference):
        return (reference * np.einsum('ij,ij->i', self.weighted, self.coefficients)
                / np.einsum('ij,ij->i', self.coefficients, self.coefficients))

    def _prepare_free(self):
        free = self.inverse > 0.
        free[self.locked] = False
        self.free = np.flatnonzero(free)
        self.mass = 1. / self.inverse[self.free]
        self.diagonal = self.elastic_diagonal[self.free]
        self.spectrum = self._basis_matrix() if 0 < len(self.free) <= 256 else None
        self.sparse = self._stiffness_entries() if len(self.free) > 256 else None
        self.block_system = _BlockSystem.create(self.sparse, self.mass) if self.sparse is not None else None

    def bind_anchors(self, rows, dt):
        if self.anchor_cache is not None and self.anchor_cache[0] is rows and self.anchor_cache[1] == dt:
            return
        self.anchor_cache = rows, dt
        locked, distributed = [], []
        start = self.segment.start
        for row in (rows or {}).values():
            if not start <= next(iter(row)) < self.segment.stop:
                continue
            largest = max(row, key=row.get)
            if row[largest] >= 1. - 1e-12:
                locked.append(largest - start)
            else:
                distributed.append(row)
        locked = np.unique(np.asarray(locked, dtype=np.int64))
        if not np.array_equal(locked, self.locked):
            self.locked = locked
            self._prepare_free()
        self.anchors = None
        if distributed and len(self.free):
            basis = np.zeros((len(distributed), self.count))
            for index, row in enumerate(distributed):
                for vertex, weight in row.items():
                    basis[index, vertex - start] = weight
            rhs = basis[:, self.free]
            response = self._displacement(rhs.T.copy(), 1. / (dt * dt))
            constraint = rhs @ response
            gram = (constraint + constraint.T) * .5
            self.anchors = (basis, rhs, basis @ self.rest,
                            response @ np.linalg.pinv(gram, hermitian=True, rcond=1e-10))

    def _basis_matrix(self):
        count = len(self.free)
        local = np.full(self.count, -1, dtype=np.int64)
        local[self.free] = np.arange(count)
        supports = local[self.indices]
        first, second = np.broadcast_arrays(supports[:, :, None], supports[:, None, :])
        accepted = (first >= 0) & (second >= 0)
        values = self.weighted[:, :, None] * self.coefficients[:, None, :]
        matrix = np.zeros((count, count))
        np.add.at(matrix, (first[accepted], second[accepted]), values[accepted])
        root_mass = np.sqrt(self.mass)
        matrix /= root_mass[:, None] * root_mass
        eigenvalues, modes = np.linalg.eigh(matrix)
        return np.maximum(eigenvalues, 0.), modes, root_mass

    def _stiffness_entries(self):
        count = len(self.free)
        local = np.full(self.count, -1, dtype=np.int64)
        local[self.free] = np.arange(count)
        supports = local[self.indices]
        rows, cols = np.broadcast_arrays(supports[:, :, None], supports[:, None, :])
        contributions = self.weighted[:, :, None] * self.coefficients[:, None, :]
        accepted = (rows >= 0) & (cols >= 0) & (contributions != 0.)
        keys = rows[accepted] * count + cols[accepted]
        unique, inverse = np.unique(keys, return_inverse=True)
        return unique // count, unique % count, np.bincount(inverse, contributions[accepted])

    def _project(self, world):
        return np.einsum('ij,ijk->ik', self.coefficients, world[self.indices])

    def _transpose(self, rows):
        return np.stack([np.bincount(self.flat_indices, (self.weighted * row[:, None]).ravel(),
                                     minlength=self.count) for row in rows.T], axis=1)

    def _components(self, rows):
        n = self.triangle_count
        return rows[:n], rows[n:2*n], rows[4*n:]

    def _targets(self, world, positions):
        u, v, bend = self._components(positions)
        desired_u = _unit(u) * self.rest_length[0][:, None]
        desired_v = _unit(v) * self.rest_length[1][:, None]
        cross = np.cross(u, v)
        magnitude = _norm(cross)
        angle = np.arctan2(magnitude, _dot(u, v))
        normal = np.where((magnitude > 1e-12)[:, None], _unit(cross), self.rest_shear_axis)
        rotate = ((angle - self.rest_shear) * .5)[:, None]
        sine, cosine = np.sin(rotate), np.cos(rotate)
        shear_u = u * (cosine - 1.) + np.cross(normal, u) * sine
        shear_v = v * (cosine - 1.) - np.cross(normal, v) * sine
        bend_normal = _bend_normal(world, self.hinges)
        bend_delta = (self.rest_bend - _dot(bend, bend_normal))[:, None] * bend_normal
        return np.concatenate((desired_u - u, desired_v - v, shear_u, shear_v, bend_delta))

    def _displacement(self, residual, inverse_dt_sq):
        if self.spectrum is not None:
            values, modes, root = self.spectrum
            scaled = modes.T @ (residual / root[:, None])
            return (modes @ (scaled / (values + inverse_dt_sq)[:, None])) / root[:, None]
        if self.block_system is not None:
            try:
                return self.block_system.solve(residual, inverse_dt_sq)
            except np.linalg.LinAlgError:
                self.block_system = None
        mass = (self.mass * inverse_dt_sq)[:, None]
        diagonal = self.diagonal[:, None] + mass
        result = np.zeros_like(residual)
        direction = residual / diagonal
        product = _dot(residual.T, direction.T)
        tolerance = max(float(np.abs(residual).max()) * 1e-6, 1e-8)
        columns = residual.shape[1]
        rows, cols, values = self.sparse
        for _ in range(64):
            response = np.stack([np.bincount(rows, values * column[cols], minlength=len(self.free))
                                 for column in direction.T], axis=1) + direction * mass
            quad = _dot(direction.T, response.T)
            step = np.divide(product, quad, out=np.zeros(columns), where=quad > 1e-30)
            result += direction * step
            residual -= response * step
            if np.abs(residual).max() < tolerance:
                break
            scaled = residual / diagonal
            next_product = _dot(residual.T, scaled.T)
            beta = np.divide(next_product, product, out=np.zeros(columns), where=product > 1e-30)
            direction = scaled + direction * beta
            product = next_product
        return result

    def solve(self, points, predictor, dt, project_constraints=None):
        local = points[self.segment]
        if len(self.locked):
            local[self.locked] = self.rest[self.locked]
        if not len(self.free):
            return
        target = predictor[self.segment][self.free]
        step = 1. / (dt * dt)
        inertia = (step * self.mass)[:, None]
        if len(self.free) == self.count and self.anchors is None:
            local += np.average(target - local, axis=0, weights=self.mass)
        for _ in range(8):
            projected = self._project(local)
            strain = self._targets(local, projected)
            residual = (target - local[self.free]) * inertia + self._transpose(strain)[self.free]
            if project_constraints is None and self.anchors is None and np.abs(residual).max() < 1e-8:
                break
            delta = self._displacement(residual, step)
            if self.anchors is not None:
                basis, free_basis, anchor, response = self.anchors
                delta -= response @ (basis @ local + free_basis @ delta - anchor)
            local[self.free] += delta
            if project_constraints is not None:
                project_constraints(points)
                continue
            if np.abs(delta).max() < 1e-7:
                break

    def distribute_stitch(self, points, prior, dt):
        """Propagate a seam's nodal pull through the material sheet."""
        local, before = points[self.segment], prior[self.segment]
        proposed = local[self.free] - before[self.free]
        local[:] = before
        if not len(self.free) or not np.any(proposed):
            return
        step = 1. / (dt * dt)
        delta = self._displacement((step * self.mass)[:, None] * proposed, step)
        if self.anchors is not None:
            _, free_basis, _, response = self.anchors
            delta -= response @ (free_basis @ delta)
        local[self.free] += delta


def build(group, world, inverse, reference, adjacent, materials, *, crease_edges=(), loose_edges=(),
          dart_creases=()):
    """Build material sheets and identify precisely the vertices they manage."""
    enabled = np.zeros(len(world), dtype=bool)
    result = []
    for pid, offset, length in group.pieces:
        if pid not in materials:
            continue
        xy, direction, fabric = materials[pid]
        rest_shape = fabric.get('rest_shape', 'PLACEMENT')
        if rest_shape not in ('PAPER', 'PLACEMENT'):
            raise ValueError(f'裁片 {pid} 的布料自然形无效。')
        paper_rest = rest_shape == 'PAPER'
        shear = fabric.get('shear_ease', 1.)
        if isinstance(shear, bool) or not isinstance(shear, (float, int)) or not .1 <= shear <= 10.:
            raise ValueError(f'裁片 {pid} 的剪切柔量须在 0.1 至 10 之间。')
        coords, axis = np.asarray(xy, dtype=float), np.asarray(direction, dtype=float)
        relative = np.asarray([fabric[name] for name in _PROPERTIES], dtype=float)
        if coords.shape != (length, 2) or not np.isfinite(coords).all():
            raise ValueError(f'裁片 {pid} 的材料坐标与求解网格不一致。')
        if axis.shape != (2,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-12:
            raise ValueError(f'裁片 {pid} 需要有效的经向。')
        if not np.isfinite(relative).all() or (relative < .1).any() or (relative[:2] > 10.).any():
            raise ValueError('拉伸柔量范围为 0.1 至 10，弯曲柔量至少为 0.1。')
        end = offset + length
        segment = slice(offset, end)
        enabled[segment] = True
        triangles = np.asarray([face for face in group.triangles if offset <= face[0] < end])
        hinges = np.asarray([(a, b, other[0], other[1]) for (a, b), other in adjacent.items()
                             if offset <= a < end and len(other) == 2 and other[0] != other[1] and
                             (a,b) not in crease_edges and not (paper_rest and (a,b) in dart_creases)],
                            dtype=np.int64).reshape((-1, 4))
        result.append(_Sheet(segment, world[segment], inverse[segment], reference, coords * .001,
                             axis / np.linalg.norm(axis), relative, triangles - offset, hinges - offset,
                             paper_rest=paper_rest, shear_ease=shear))
        if loose_edges:
            for i,(a,b,_,_) in enumerate(hinges):
                if (a,b) in loose_edges:
                    result[-1].rest_bend[i]=0.
    return enabled, tuple(result)
