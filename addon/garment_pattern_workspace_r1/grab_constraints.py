"""Finite, damped traction on one connected material neighborhood."""
import numpy as np
from uuid import uuid4

from . import pins


def vector(value, size, name):
    try:
        a = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f'{name}需要 {size} 个有限数值。') from error
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f'{name}需要 {size} 个有限数值。')
    return a


class NativeCloth:
    """Last published native modifier samples, for picking or taking over mid-flight."""

    pins = internal_crossing = None

    def __init__(self, points):
        self.x = np.asarray(points, dtype=float)
        self.velocity = np.zeros_like(self.x)
        self.crossing = None

    def publish(self, points, fps):
        current = np.asarray(points, dtype=float)
        self.velocity = (current - self.x) * fps
        self.x = current

    def checkpoint(self):
        return self.x, self.velocity

    def restore(self, checkpoint):
        self.x, self.velocity = checkpoint


class Grab:
    def __init__(self, piece_id, paper_mm, radius_mm, chart, faces, offset, positions):
        self.piece_id = piece_id
        self.grab_id = uuid4().hex
        self.paper = vector(paper_mm, 2, '纸样落点')
        self.radius = float(radius_mm)
        if not np.isfinite(self.radius) or self.radius <= 0.:
            raise ValueError('抓取半径须为正的有限毫米数。')
        bound = pins.bind_triangle(self.paper, chart, faces)
        if bound is None:
            raise ValueError('拉布落点未命中该片的材料三角面。')
        corners, self.bary = bound
        self.support = np.array(corners, dtype=np.intp) + offset
        self.origin = self.position(positions)
        self.target = self.origin.copy()
        # Restrict the brush to the connected part of its disk in the flat chart.
        # A slit or disconnected patch inside that circle must not receive traction.
        d = np.linalg.norm(np.asarray(chart)-self.paper, axis=1)
        inside = d < self.radius
        inside[list(corners)] = True
        edges = {}
        for a,b,c in faces:
            for i,j in ((a,b),(b,c),(c,a)):
                if inside[i] and inside[j]:
                    edges.setdefault(i,set()).add(j)
                    edges.setdefault(j,set()).add(i)
        active = set(corners)
        queue = list(corners)
        while queue:
            more = edges.get(queue.pop(),set()) - active
            active.update(more)
            queue.extend(more)
        local = np.array(sorted(active),dtype=np.intp)
        weights = np.square(np.maximum(0.,1.-np.minimum(1.,d[local]/self.radius)**2))
        # An arbitrarily small brush still applies a point load through its three
        # barycentric supports, including when no mesh vertex lies in the disk.
        ids = np.searchsorted(local,corners)
        weights[ids] = np.maximum(weights[ids],np.asarray(self.bary)/max(self.bary))
        self.nodes = local + offset
        self.weights = weights[:,None]

    def position(self, positions):
        return np.asarray(self.bary) @ positions[self.support]

    def pull(self, positions, velocity, dt):
        delta = self.target-self.position(positions)
        # Scaling before taking the norm keeps finite, very distant pointer
        # coordinates from overflowing the norm and breaking the direction.
        scale = max(float(np.max(np.abs(delta))),1.e-12)
        unit = delta/scale
        norm = np.linalg.norm(unit)
        desired = unit * min(24.*min(scale,1.),.95/max(norm,1.e-12))
        change = (desired-self.position(velocity))*min(1.,60.*dt)
        change *= min(1.,60.*dt/max(float(np.linalg.norm(change)),1.e-12))
        velocity[self.nodes] += self.weights*change

    def info(self, positions):
        return dict(grab_id=self.grab_id,piece_id=self.piece_id,paper_mm=self.paper.tolist(),radius_mm=self.radius,
                    origin_world=self.origin.tolist(),target_world=self.target.tolist(),
                    actual_world=self.position(positions).tolist())


class FrozenContacts:
    """Use separate frozen panels as obstacles without joining their physical systems."""

    def __init__(self, group, mobile, others, internal):
        from .cloth_crossing import ClothCrossing
        from .seam_solver import Group

        pieces = list(group.pieces)
        faces = list(group.triangles)
        self.count = len(group.points)
        start = self.count
        positions = []
        pairs = list(internal.pairs) if internal is not None else []
        for pid, (points, triangles) in sorted(others.items()):
            pieces.append((pid, start, len(points)))
            faces.extend(tuple(i + start for i in tri) for tri in triangles)
            start += len(points)
            positions.append(points)
            pairs.extend((piece, pid) for piece in sorted(mobile))
        self.static = np.concatenate(positions)
        self.immovable = np.zeros(len(self.static))
        self.contact = ClothCrossing(Group(tuple(pieces), (), tuple(faces), ()), pairs)

    def project(self, old, x, inverse_mass, pins=None, *, skin):
        before = np.concatenate((old, self.static))
        current = np.concatenate((x, self.static))
        weights = np.concatenate((inverse_mass, self.immovable))
        self.contact.project(before, current, weights, pins, skin=skin)
        x[:] = current[:self.count]

    def intersection_keys(self, positions):
        return self.contact.intersection_keys(np.concatenate((positions, self.static)))

    def bounded_intersections(self, old, proposed):
        query = self.contact.bounded_intersections(np.concatenate((old, self.static)),
                                                   np.concatenate((proposed, self.static)))
        return lambda x: query(np.concatenate((x, self.static)))
