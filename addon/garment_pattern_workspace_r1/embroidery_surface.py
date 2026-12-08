"""Attach the thread vertices around a worked buttonhole to their own fabric lip."""
import math

import numpy as np


REST = "gpw_stitch_rest"


def editable_eye_mesh(template):
    mesh = template.copy()
    mesh.name = "锁眼绣线 · 随布面"
    coords = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    mesh.attributes.new(REST, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", coords)
    return mesh


def _unit(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-20)


class Binding:
    def __init__(self, mesh, chart, record):
        self.chart = chart
        self.mesh = mesh
        self.parameters = (tuple(record["xy"]), record["angle_deg"], record["size_mm"])
        count = len(mesh.vertices)
        coords = np.empty(3 * count, dtype=np.float32)
        mesh.attributes[REST].data.foreach_get("vector", coords)
        local = coords.reshape(-1, 3).astype(np.float64)
        center, angle, size = self.parameters
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        paper = center + size * (local[:, :2] @ np.asarray(((c, s), (-s, c))))
        self.height = (local[:, 2] * size * .001 + .00004)[:, None]

        # A thread can overhang the cut. Store its nearest material point and the
        # short tangent offset separately, so the two lips cannot exchange sides.
        candidates = chart._candidates(paper.min(axis=0), paper.max(axis=0), pad=size * .10)
        uv = np.asarray(chart.paper, dtype=np.float64)
        nearest = np.full(count, np.inf)
        chosen = np.full(count, -1, dtype=np.intp)
        weights = np.zeros((count, 3))
        for face_id in candidates:
            face = chart.faces[face_id]
            tri = uv[list(face)]
            ab, ac = tri[1] - tri[0], tri[2] - tri[0]
            area = ab[0] * ac[1] - ab[1] * ac[0]
            if abs(area) < 1e-14:
                continue
            delta = paper - tri[0]
            b = (delta[:, 0] * ac[1] - delta[:, 1] * ac[0]) / area
            c = (ab[0] * delta[:, 1] - ab[1] * delta[:, 0]) / area
            a = 1. - b - c
            inside = (np.minimum(np.minimum(a, b), c) >= -1e-9) & (nearest > 0.)
            chosen[inside] = face_id
            weights[inside] = np.column_stack((a[inside], b[inside], c[inside]))
            nearest[inside] = 0.
            for first, last in ((0,1), (1,2), (2,0)):
                edge = tri[last] - tri[first]
                along = np.clip(((paper - tri[first]) @ edge) / (edge @ edge), 0., 1.)
                remainder = paper - tri[first] - along[:, None] * edge
                squared = np.einsum("ij,ij->i", remainder, remainder)
                closer = squared < nearest
                chosen[closer] = face_id
                weights[closer] = 0.
                weights[closer, first] = 1. - along[closer]
                weights[closer, last] = along[closer]
                nearest[closer] = squared[closer]
        if (chosen < 0).any():
            raise ValueError("锁眼附近缺少可承载绣线的布面。")
        used, self.per_vertex = np.unique(chosen, return_inverse=True)
        self.triangles = np.asarray([chart.faces[i] for i in used], dtype=np.intp)
        tri_uv = uv[self.triangles]
        self.weights = weights
        base = np.einsum("ij,ijk->ik", weights, tri_uv[self.per_vertex])
        self.overhang_m = (paper - base) * .001
        ab, ac = tri_uv[:, 1] - tri_uv[:, 0], tri_uv[:, 2] - tri_uv[:, 0]
        area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        self.dx_coefficients = np.column_stack((ac[:, 1] / area, -ab[:, 1] / area))
        self.winding = np.sign(area)[:, None]

    def write(self, world_positions, matrix):
        pos = np.asarray(world_positions, dtype=np.float64)[self.triangles]
        ab, ac = pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]
        normal = _unit(np.cross(ab, ac)) * self.winding
        dx = _unit(self.dx_coefficients[:, :1] * ab + self.dx_coefficients[:, 1:] * ac)
        dy = np.cross(normal, dx)
        idx = self.per_vertex
        world = np.einsum("ij,ijk->ik", self.weights, pos[idx])
        world += self.height * normal[idx] + self.overhang_m[:, :1] * dx[idx] + self.overhang_m[:, 1:] * dy[idx]
        inverse = np.asarray(matrix.inverted())
        local = world @ inverse[:3, :3].T + inverse[:3, 3]
        self.mesh.vertices.foreach_set("co", np.ascontiguousarray(local, dtype=np.float32).ravel())
        self.mesh.update()
