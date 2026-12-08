"""Continuous unilateral contact between deforming kinematic skin and cloth, in world metres."""
from types import SimpleNamespace
import numpy as np
from .cloth_crossing import ClothCrossing, _constrain, _separating_normal
from .avatar_surface import ContactError


class MovingSkin:
    def __init__(self, cloth_faces, body_faces, cloth_count, body_count):
        self.n = cloth_count
        group = SimpleNamespace(triangles=np.vstack((cloth_faces, np.asarray(body_faces) + cloth_count)),
                                pieces=(('cloth', 0, cloth_count), ('body', cloth_count, body_count)))
        self.cross = ClothCrossing(group, (('cloth', 'body'),))

    def events(self, x, q, skin, target):
        start = np.vstack((x, skin))
        end = np.vstack((q, target))
        return self._events(start,end)

    def _events(self, start, end):
        batches,pairs = self.cross._contacts(start,end)
        if batches:
            return batches,pairs
        nodes,weights,normals=[],[],[]
        for faces in self.cross._intersections(end):
            normal=_separating_normal(start[faces],end[faces])
            if normal is None:
                continue
            cloth,body=faces
            outer=int(np.argmax(end[body]@normal))
            coeff=np.zeros(4)
            coeff[0],coeff[outer+1]=1.,-1.
            for node in cloth:
                if (end[node]-end[body[outer]])@normal>2e-7:
                    continue
                nodes.append([node,*body])
                weights.append(coeff)
                normals.append(normal)
        if nodes:
            batches=[(np.asarray(nodes),np.asarray(weights),np.asarray(normals),np.ones(len(nodes)))]
        return batches,pairs

    def resolve(self, x, proposed, skin, target, inverse_mass, clearance, owners=None):
        """Resolve incoming signed vertex/face and edge/edge impacts; only cloth can move."""
        current = np.vstack((proposed, target))
        old = np.vstack((x, skin))
        mass = np.r_[inverse_mass, np.zeros(len(target))]
        corrected = 0
        first = None
        for iteration in range(12):
            events, pairs = self._events(old, current)
            if not events:
                # Endpoint contact at exactly t=1 and float32 rounding receive a separate check.
                pierced = self.cross._intersections(current)
                if not len(pierced):
                    return current[:self.n].copy(), dict(impulses=corrected, first=first, iterations=iteration)
                node = int(pierced[0, 0, 0])
                break
            ids, weights, normals, times = (np.concatenate(columns) for columns in zip(*events))
            if first is None:
                first = float(times.min())
            progress = False
            for idx in np.argsort(times, kind='stable'):
                nodes = ids[idx]
                applied = _constrain(current, nodes, weights[idx], normals[idx], clearance, mass, None)
                if applied:
                    corrected += 1
                    progress = True
            node = int(ids[0][ids[0] < self.n][0])
            if not progress:
                break
        owner = owners[node] if owners is not None else 'cloth'
        raise ContactError('运动人台连续碰撞未能消除，上一帧保留。', owner, current[node])

