"""Bind both shores of a button to original material triangles, including open pairs."""
from dataclasses import dataclass
from math import isfinite

from . import mesh_geometry, pins, seam_solver, worked_holes


def structure(document):
    parts = document.get('fasteners', {})
    pairs = document.get('fastener_pairs', {})
    if not parts and not pairs:
        return ()
    from .piece_mesh import _signature
    return _signature((parts, {key:{name:value for name,value in row.items() if name != 'closed'}
                               for key,row in pairs.items()}))


@dataclass(frozen=True)
class Station:
    piece: str
    nodes: tuple
    weights: tuple

    def shifted(self, offsets):
        return Station(self.piece, tuple(offsets[self.piece]+i for i in self.nodes), self.weights)


@dataclass(frozen=True)
class Pair:
    key: str
    button: Station
    hole: Station
    stem_m: float
    closed: bool

    def shifted(self, offsets):
        return Pair(self.key, self.button.shifted(offsets), self.hole.shifted(offsets), self.stem_m, self.closed)


class Constraint:
    """A reversible tensile constraint with no accumulated draw or latch impulse."""

    def __init__(self, pair, x, inverse, materials):
        from .weighted_sewing import point_block
        self.block = point_block(pair, x, inverse, materials)
        self.stem = pair.stem_m
        self.closed = pair.closed
        self.target = self.stem

    def begin_substep(self, x, dt):
        distance = float(self.block.distances(x)[0])
        self.target = max(self.stem, distance - .182 * dt)


def collect(document, charts, initial):
    parts = document.get('fasteners', {})
    result = []
    for key,row in sorted(document.get('fastener_pairs', {}).items()):
        if not row.get('valid', True):
            raise seam_solver.SeamSolverError(f'扣合 {key}：{row.get("reason") or "关联无效"}')
        stations = []
        for side,kind in (('button','BUTTON'),('hole','HOLE')):
            part = parts.get(row[side], {})
            pid = part.get('piece')
            if part.get('kind') != kind or pid not in initial or not part.get('valid',True):
                raise seam_solver.SeamSolverError(f'扣合 {key} 的材料定位无效，请重新定位。')
            samples = worked_holes.shores(part)
            nodes,weights = [],[]
            for sample in samples:
                binding = pins.bind_triangle(sample, charts[pid], initial[pid][1],
                                             boundary_tolerance_mm=0. if part.get('worked') else mesh_geometry._BOUNDARY_ERROR)
                if binding is None:
                    raise seam_solver.SeamSolverError(f'扣合 {key} 的材料点没有对应布面。')
                node,weight = binding
                nodes.extend(node)
                weights.extend(w/len(samples) for w in weight)
            stations.append(Station(pid,tuple(nodes),tuple(weights)))
        stem = float(parts[row['button']]['stem_mm']) * .001
        if not isfinite(stem) or stem < 0. or type(row['closed']) is not bool:
            raise seam_solver.SeamSolverError(f'扣合 {key} 的缝脚长度或开合值无效。')
        result.append(Pair(key,*stations,stem,row['closed']))
    return tuple(result)
