"""Tension-only ordinary stitches between directed stations on the original mesh."""
from operator import index

import numpy as np

from . import dart_physics, seam_solver


def _bank(binding, size):
    i, j, w = binding
    i, j, w = index(i), index(j), float(w)
    if not (0 <= i < size and 0 <= j < size and 0. <= w <= 1.):
        raise ValueError('普通缝的边界顶点或插值权重无效。')
    if i == j or w == 0.:
        return {i: 1.}
    if w == 1.:
        return {j: 1.}
    return {i: 1.-w, j: w}


class _Block:
    def __init__(self, entries, x, inverse, materials):
        self.bindings = tuple(pair for pair, _ in entries)
        self.nodes = np.array(sorted({n for _, row in entries for n in row}), dtype=np.intp)
        self.jac = np.zeros((len(entries), len(self.nodes)))
        columns = {n: k for k, n in enumerate(self.nodes)}
        for r, (_, row) in enumerate(entries):
            for n, value in row.items():
                self.jac[r, columns[n]] = value
        self.rest = self.distances(x)
        self.inverse = inverse
        self.sheets = []
        plain = np.ones(len(self.nodes), dtype=bool)
        for sheet in materials:
            cols = np.flatnonzero((self.nodes >= sheet.segment.start) & (self.nodes < sheet.segment.stop))
            if len(cols):
                self.sheets.append((sheet, cols))
                plain[cols] = False
        self.plain_cols = np.flatnonzero(plain)
        self.cache = None

    def distances(self, x):
        return np.linalg.norm(self.jac @ x[self.nodes], axis=1)

    def _plain_response(self, pins):
        # Real pin clusters are disjoint. Include their complete support when a
        # stitch loads one vertex of a barycentric pin on an ordinary sheet.
        nodes = self.nodes[self.plain_cols]
        incident = set(nodes)
        clusters = [c for c in pins.clusters if not incident.isdisjoint(c.indices)] if pins else []
        domain = np.unique(np.concatenate([nodes, *(c.indices for c in clusters)])) if clusters else nodes
        slots = np.searchsorted(domain, nodes)
        response = np.zeros((len(domain),len(self.rest)))
        response[slots] = self.inverse[nodes,None] * self.jac[:,self.plain_cols].T
        for cluster in clusters:
            ix = np.searchsorted(domain,cluster.indices)
            # Project column impulses through the same mass-weighted pin nullspace.
            scaled = np.divide(response[ix],cluster.scale,out=np.zeros_like(response[ix]),where=cluster.scale>0.)
            response[ix] -= cluster.scale * (cluster.basis.T @ (cluster.basis @ scaled))
        return domain, response, self.jac[:,self.plain_cols] @ response[slots]

    def prepare(self, dt, pins=None):
        if not np.isfinite(dt) or dt <= 0.:
            raise ValueError('普通缝需要正的有限子步。')
        # bind_anchors and release replace, rather than mutate, their current
        # cache/row objects. Keep the references alive until the next rebuild.
        rows = pins.rows if pins else None
        anchors = tuple(sheet.anchor_cache for sheet, _ in self.sheets)
        if (self.cache is not None and self.cache[0]==dt and self.cache[1] is rows
                and all(a is b for a,b in zip(anchors,self.cache[2]))):
            return
        self.responses = []
        gram = np.zeros((len(self.rest),len(self.rest)))
        if len(self.plain_cols):
            nodes, response, gram = self._plain_response(pins)
            self.responses.append((nodes,response))
        for sheet,cols in self.sheets:
            # A whole frozen piece carries the reaction without moving. Exclude
            # its sheet mobility from both the stitch response and its Gram matrix.
            if not np.any(self.inverse[sheet.segment]):
                continue
            local = self.nodes[cols] - sheet.segment.start
            loads = np.zeros((len(self.rest),sheet.count))
            loads[:,local] = self.jac[:,cols]
            # (M/dt²+K)^-1 / dt² has the same mobility units as the plain
            # inverse masses. Only sheets actually touched by this block enter.
            response = dart_physics._material_response(sheet,loads,dt) / (dt*dt)
            gram += self.jac[:,cols] @ response[local]
            self.responses.append((sheet.segment,response))
        gram = (gram+gram.T)*.5
        self.active = np.flatnonzero(gram.diagonal()>1e-14)
        self.scale = np.sqrt(gram.diagonal()[self.active,None])
        if len(self.active):
            metric = gram[np.ix_(self.active,self.active)] / (self.scale*self.scale.T)
            metric[np.diag_indices_from(metric)] += .015
            values,basis = np.linalg.eigh(metric)
            values = np.maximum(values,1e-8)
            self.compliance = (basis / values) @ basis.T
            self.step = values.min()
        self.cache = dt,rows,anchors

    def solve(self, x, targets):
        if not len(self.active):
            return
        delta = (self.jac @ x[self.nodes])[self.active] / self.scale
        radius = np.broadcast_to(targets,self.rest.shape)[self.active,None] / self.scale
        length = np.linalg.norm(delta,axis=1,keepdims=True)
        if np.all(length<=radius):
            return
        # Each post-solve stitch vector may lie anywhere inside its target
        # ball. Minimize correction energy over these balls. At an optimum an
        # interior row has no load; a boundary row has only outward tension.
        # Updating the vector direction matters when unequal edges ease together.
        gap = delta*np.minimum(1.,radius/np.maximum(length,1e-30))
        trial = gap
        for k in range(24):
            projected = trial+self.step*(self.compliance @ (delta-trial))
            projected *= np.minimum(1.,radius/np.maximum(np.linalg.norm(projected,axis=1,keepdims=True),1e-30))
            change = projected-gap
            gap = projected
            if np.max(abs(change)*self.scale)<1e-10:
                break
            trial = gap+(k/(k+3.))*change
        impulse = np.zeros((len(self.rest),3))
        impulse[self.active] = (self.compliance @ (delta-gap))/self.scale
        for indices,response in self.responses:
            x[indices] -= response @ impulse


def point_block(pair, x, inverse, materials):
    """One tensile bound between two barycentric stations inside material faces."""
    jacobian = {}
    for bank, sign in ((pair.button, 1.), (pair.hole, -1.)):
        for n,weight in zip(bank.nodes,bank.weights):
            jacobian[n] = jacobian.get(n,0.) + sign*weight
    jacobian = {n:w for n,w in jacobian.items() if abs(w) > 4*np.finfo(float).eps}
    if not jacobian:
        raise ValueError('同一材料点不能与自身形成扣合。')
    return _Block([((),jacobian)],x,inverse,materials)


def build_blocks(lanes, x, inverse, materials):
    """Build deterministic small station blocks, merging identical physical rows."""
    blocks, seen, terminal_lanes = [], {}, {}
    for lane in lanes:
        entries = []
        stations = seam_solver.station_pairs(lane)
        for index,(left,right) in enumerate(stations):
            row = _bank(left,len(x))
            for n,value in _bank(right,len(x)).items():
                row[n] = row.get(n,0.)-value
            # Reversing a linear binding computes 1-(1-w). Discard only
            # unit-weight roundoff so a mathematically identical bank stays null.
            row = {n:value for n,value in row.items() if abs(value)>4*np.finfo(float).eps}
            if not row:
                continue
            sign = 1. if row[min(row)]>0 else -1.
            key = tuple(sorted((n,round(sign*v,15)) for n,v in row.items()))
            if index in (0,len(stations)-1):
                terminal_lanes.setdefault(key,set()).add(lane.seam_id)
            if key in seen:
                continue
            seen[key]=len(seen)
            entries.append(((tuple(left),tuple(right)),row))
            if len(entries)==32:
                blocks.append(_Block(entries,x,inverse,materials))
                entries = []
        if entries:
            blocks.append(_Block(entries,x,inverse,materials))
    shared={seen[key] for key,owners in terminal_lanes.items() if len(owners)>1}
    offset=0
    for block in blocks:
        block.shared_ends=tuple(i for i in range(len(block.rest)) if offset+i in shared)
        offset+=len(block.rest)
    return tuple(blocks)
