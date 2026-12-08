"""Strict playback crossings between triangles incident to just one common material vertex."""
from itertools import combinations

import numpy as np

from . import cloth_crossing


def _unit(v):
    length = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, length, out=np.zeros_like(v), where=length > 0.)


class CornerPlayback:
    """Cache the incidence fan. All public pair indices refer to the original triangle array."""

    def __init__(self, triangles):
        self.triangles = np.asarray(triangles, dtype=np.int32)
        incident = {}
        for face, tri in enumerate(self.triangles):
            for corner, vertex in enumerate(tri):
                incident.setdefault(int(vertex), []).append(3*face + corner)
        corners = np.asarray([pair for fan in incident.values() for pair in combinations(fan, 2)],
                             dtype=np.int32).reshape(-1, 2)
        left, right = self.triangles[corners//3].transpose(1, 0, 2)
        common = (left[:, :, None] == right[:, None, :]).sum(axis=(1, 2))
        self.corners = corners[common == 1]
        self.pairs = self.corners//3

    def candidate_pairs(self, before, after):
        """A plane through the common moving corner can strictly separate both entire swept fans."""
        if not len(self.pairs):
            return self.pairs
        # Each directed triangle edge is stored once; a corner has an outgoing edge
        # and the negative of its predecessor. The certificate normal stays fixed in world space.
        def edges(points):
            verts = np.asarray(points, dtype=np.float64)[self.triangles]
            return (np.roll(verts, -1, axis=1)-verts).reshape(-1, 3)

        initial, final = edges(before), edges(after)
        rays = _unit(initial)
        bisectors = _unit(rays - np.roll(rays.reshape(-1, 3, 3), 1, axis=1).reshape(-1, 3))
        left, right = self.corners.T
        normal = bisectors[left] - bisectors[right]
        prior_left = 3*(left//3) + (left+2)%3
        prior_right = 3*(right//3) + (right+2)%3
        # A positive margin at both ends proves separation throughout a linear interval.
        # Using the largest edge norm for roundoff is conservative, including at degenerate fans.
        scale = max(np.abs(initial).max(), np.abs(final).max())
        tolerance = 64*np.finfo(float).eps*scale
        separated = np.ones(len(left), dtype=bool)
        for side in (initial, final):
            for ids, sign in ((left, 1.), (prior_left, -1.), (right, -1.), (prior_right, 1.)):
                separated &= sign*np.einsum("ij,ij->i", normal, side[ids]) > tolerance
        return self.pairs[~separated]

    def probe(self, before, after, pairs=None):
        """Return a verified (linear time fraction, original triangles), or None. Boundary-only touch is valid."""
        x = np.asarray(before, dtype=np.float64)
        y = np.asarray(after, dtype=np.float64)
        if pairs is None:
            pairs = self.candidate_pairs(x, y)
        pairs = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
        if not len(pairs):
            return None
        faces = self.triangles[pairs]
        delta = y-x

        def witness(fraction):
            points = x if fraction == 0. else y if fraction == 1. else x+fraction*delta
            hits = np.flatnonzero(cloth_crossing._strict_piercing(points, faces))
            if len(hits):
                return float(fraction), faces[hits[0]]
            return None

        for fraction in (0., .5, 1.):
            hit = witness(fraction)
            if hit is not None:
                return hit
        if not np.any(delta):
            return None
        # Shared-endpoint primitives have an identically zero volume. Only distinct
        # four-node VF and EE contacts can bound an open span of distant penetration.
        a, b = faces.transpose(1, 0, 2)
        vf, ee = [], []
        for source, target in ((a, b), (b, a)):
            for i in range(3):
                remote = ~(source[:, i, None] == target).any(axis=1)
                vf.append(np.column_stack((source[remote, i], target[remote])))
        for i in range(3):
            u = a[:, [i, (i+1)%3]]
            for j in range(3):
                v = b[:, [j, (j+1)%3]]
                distinct = ~(u[:, :, None] == v[:, None, :]).any(axis=(1, 2))
                ee.append(np.column_stack((u[distinct], v[distinct])))
        events = (cloth_crossing._events(x, delta, np.concatenate(vf), False) +
                  cloth_crossing._events(x, delta, np.concatenate(ee), True))
        if events:
            cuts = np.unique(np.concatenate(([0., 1.], *(batch[3] for batch in events))))
            for fraction in (cuts[:-1] + cuts[1:])*.5:
                hit = witness(fraction)
                if hit is not None:
                    return hit
        return None
