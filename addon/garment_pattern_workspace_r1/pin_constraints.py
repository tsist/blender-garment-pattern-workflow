"""Mass-weighted point constraints on the simulated material triangles."""

from collections import defaultdict

import numpy as np


class _PinCluster:
    def __init__(self, rows, rest, inverse_mass, floor_height):
        vertices = sorted({vertex for row in rows for vertex in row})
        self.indices = np.asarray(vertices)
        local = {vertex: column for column, vertex in enumerate(vertices)}
        self.rest = rest[self.indices]
        self.floor = np.minimum(self.rest[:, 2], floor_height)
        self.scale = np.sqrt(inverse_mass[self.indices])[:, None]
        barycentric = np.zeros((len(rows), len(vertices)))
        for index, row in enumerate(rows):
            for vertex, weight in row.items():
                barycentric[index, local[vertex]] = weight

        # An orthonormal row basis handles overlapping or exactly coincident
        # anchors without applying the same correction all over again.
        _, singular, basis = np.linalg.svd(barycentric * self.scale.T, full_matrices=False)
        self.basis = basis[singular > singular[0] * 1e-10]

    def _normal_motion(self, delta):
        return self.scale * (self.basis.T @ (self.basis @ (delta / self.scale)))

    def project(self, points):
        positions = points[self.indices]
        positions -= self._normal_motion(positions - self.rest)
        below = positions[:, 2] < self.floor
        if np.any(below):
            # Move along the constrained plane toward the feasible rest height.
            # This keeps the anchor exact even within the ground contact skin.
            height = self.rest[:, 2]
            fraction = np.min((height[below] - self.floor[below]) / (height[below] - positions[below, 2]))
            positions[:, 2] = height + fraction * (positions[:, 2] - height)
        points[self.indices] = positions

    def project_velocity(self, velocity):
        velocity[self.indices] -= self._normal_motion(velocity[self.indices])


class PinConstraints:
    def __init__(self, bindings, rest, inverse_mass, floor_height):
        self.rest = rest
        self.inverse_mass = inverse_mass
        self.floor_height = floor_height
        self.rows = {pin_id: {vertex: weight for vertex, weight in zip(vertices, weights) if weight != 0.}
                     for pin_id, (vertices, weights) in bindings.items()}
        self.clusters, self.floor = self._prepare(self.rows)

    def _prepare(self, rows):
        incident = defaultdict(list)
        for pin_id, row in rows.items():
            for vertex in row:
                incident[vertex].append(pin_id)
        clusters = []
        visited = set()
        floor = np.full(len(self.rest), self.floor_height) if rows else self.floor_height
        for pin_id in rows:
            if pin_id in visited:
                continue
            queue = [pin_id]
            visited.add(pin_id)
            for current in queue:
                for vertex in rows[current]:
                    for neighbor in incident[vertex]:
                        if neighbor not in visited:
                            visited.add(neighbor)
                            queue.append(neighbor)
            cluster = _PinCluster([rows[key] for key in queue], self.rest, self.inverse_mass, self.floor_height)
            clusters.append(cluster)
            floor[cluster.indices] = cluster.floor
        return clusters, floor

    def release(self, ids):
        released = self.rows.keys() & ids
        if released:
            remaining = {pin_id: row for pin_id, row in self.rows.items() if pin_id not in released}
            self.clusters, self.floor = self._prepare(remaining)
            self.rows = remaining
        return released

    def project(self, positions):
        for cluster in self.clusters:
            cluster.project(positions)

    def project_velocity(self, velocity):
        for cluster in self.clusters:
            cluster.project_velocity(velocity)
