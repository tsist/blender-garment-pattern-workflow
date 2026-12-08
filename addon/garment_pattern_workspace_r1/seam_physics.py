"""Bounded XPBD cloth assembly in world metres, with no placement animation."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, repeat
import math

import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import dart_physics, grain_physics, pleat_physics, seam_solver, weighted_sewing
from .avatar_surface import ContactError
from .pin_constraints import PinConstraints


def _colors(items):
    """Every constraint in a batch has independent vertices."""
    occupied, colors = defaultdict(int), []
    for constraint in items:
        bits = 0
        for vertex in constraint:
            bits |= occupied[vertex]
        color = ((bits + 1) & ~bits).bit_length() - 1
        if color == len(colors):
            colors.append([])
        colors[color].append(constraint)
        for vertex in constraint:
            occupied[vertex] |= 1 << color
    return tuple(np.asarray(batch, dtype=np.int32).T for batch in colors)


class _Distance:
    def __init__(self, indices, positions, weights, alpha):
        self.indices = indices
        i, j = indices
        self.rest = np.linalg.norm(positions[i] - positions[j], axis=1)
        self.weights = weights[indices]
        self.total = np.sum(self.weights, axis=0) + alpha
        self.alpha = alpha
        self.force = np.zeros(len(self.rest))

    def solve(self, x, target=None, total=None):
        i, j = self.indices
        delta = x[i] - x[j]
        length = np.maximum(np.linalg.norm(delta, axis=1), 1e-12)
        rest = self.rest if target is None else target
        update = (rest - length - self.alpha * self.force) / (self.total if total is None else total)
        if target is not None:
            # A stitch under tension pulls; a slack stitch does not push.
            update = np.minimum(update, -self.force)
        self.force += update
        correction = (update / length)[:, None] * delta
        x[i] += correction * self.weights[0, :, None]
        x[j] -= correction * self.weights[1, :, None]


class _Area:
    def __init__(self, indices, positions, weights):
        self.indices = indices
        a, b, c = positions[indices]
        self.rest = np.linalg.norm(np.cross(b-a, c-a), axis=1)
        self.weights = weights[indices]
        self.force = np.zeros(len(self.rest))

    def solve(self, x):
        i, j, k = self.indices
        a, b, c = x[self.indices]
        normal = np.cross(b-a, c-a)
        area = np.maximum(np.linalg.norm(normal, axis=1), 1e-14)
        direction = normal / area[:, None]
        grad = np.stack((np.cross(b-c, direction), np.cross(c-a, direction), np.cross(a-b, direction)))
        alpha = 2e-8
        scale = np.sum(self.weights * np.sum(grad*grad, axis=2), axis=0) + alpha
        update = (self.rest - area - alpha*self.force) / scale
        self.force += update
        displacement = grad * (update * self.weights)[:, :, None]
        x[i] += displacement[0]
        x[j] += displacement[1]
        x[k] += displacement[2]


def _topology(group, x):
    adjacent = defaultdict(list)
    mass = np.zeros(len(x))
    for a, b, c in group.triangles:
        area = np.linalg.norm(np.cross(x[b]-x[a], x[c]-x[a])) / 6
        mass[[a,b,c]] += area
        adjacent[tuple(sorted((a,b)))].append(c)
        adjacent[tuple(sorted((b,c)))].append(a)
        adjacent[tuple(sorted((c,a)))].append(b)
    reference = np.median(mass[mass > 0])
    inverse = reference / np.clip(mass, reference*.17, reference*12)
    bends = {tuple(sorted(values)) for values in adjacent.values() if len(values) == 2 and values[0] != values[1]}
    return inverse, adjacent, tuple(sorted(bends - adjacent.keys())), mass, reference


def _material_masses(group, materials, placed_area, reference, inverse):
    """Lump paper area into nodal mass, retaining each legacy sheet's original convention."""
    natural_area = placed_area.copy()
    mass = placed_area.copy()
    density_segments = []
    has_paper_rest = False
    for pid, first, count in group.pieces:
        if pid not in materials:
            continue
        xy, _, fabric = materials[pid]
        paper = fabric.get('rest_shape') == 'PAPER'
        if not paper and 'areal_density_g_m2' not in fabric:
            continue
        density = fabric.get('areal_density_g_m2', 1000.)
        if not np.isfinite(density) or density <= 0.:
            raise ValueError('面密度必须是有限正数。')
        chart = np.asarray(xy, dtype=float) * .001
        if chart.shape != (count, 2) or not np.isfinite(chart).all():
            raise ValueError(f'裁片 {pid} 的材料坐标与求解网格不一致。')
        faces = np.asarray([f for f in group.triangles if first <= f[0] < first + count],
                           dtype=np.int64).reshape(-1, 3) - first
        a, b, c = chart[faces].transpose(1, 0, 2)
        u, v = b - a, c - a
        sixth = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 6.
        segment = slice(first, first + count)
        kg = np.bincount(faces.ravel(), weights=np.repeat(sixth * density * .001, 3), minlength=count)
        if not np.isfinite(kg).all() or np.any(kg <= 0.):
            raise ValueError(f'裁片 {pid} 需要有效的纸样净面积和节点质量。')
        mass[segment] = kg
        density_segments.append(segment)
        if paper:
            has_paper_rest = True
            natural_area[segment] = np.bincount(faces.ravel(), weights=np.repeat(sixth, 3), minlength=count)
    if has_paper_rest:
        reference = np.median(natural_area[natural_area > 0.])
        inverse = reference / np.clip(natural_area, reference * .17, reference * 12)
    for segment in density_segments:
        inverse[segment] = reference / mass[segment]
    return mass, reference, inverse


class _Contacts:
    thickness = .0018

    def __init__(self, group, rest, structural, weights):
        self.faces = group.triangles
        self.indices = np.asarray(self.faces, dtype=np.int32)
        self.weights = weights
        near = [set((i,)) for i in range(len(rest))]
        incident = [set() for _ in rest]
        piece = np.zeros(len(rest), dtype=np.int32)
        for label, (_, offset, count) in enumerate(group.pieces):
            piece[offset:offset+count] = label
        for fid, face in enumerate(self.faces):
            for vertex in face:
                incident[vertex].add(fid)
        for a, b in structural:
            near[a].add(b)
            near[b].add(a)
        # The retained wedge is folded into three contacting plies. Its pressed
        # layer spacing is smaller than the loose-cloth broad contact margin.
        self.pressed_faces = {}
        self.pleat_faces = {}
        for dart in getattr(group,'darts',()):
            nodes = {v for row in dart.rows for v in row[:3]}
            nodes.update(ns[0] for ns,_,_ in dart.interior)
            skin = set.union(*(near[v] for v in nodes))
            faces = set.union(*(incident[v] for v in skin))
            for v in skin:
                self.pressed_faces.setdefault(v,set()).update(faces)
        for pleat in getattr(group,'pleats',()):
            # Opposing pleat plies may touch at the pressed cloth thickness.
            # The reduced margin applies only across the registered material strips.
            for layers in pleat.plies:
                patches=[set(fid for v in layer for fid in incident[v]) for layer in layers]
                for index,layer in enumerate(layers):
                    opposite=frozenset().union(*(faces for n,faces in enumerate(patches) if n!=index))
                    for v in layer:
                        self.pleat_faces.setdefault(v,[]).append(opposite)
            for nodes, weights in pleat.sewn:
                sides=[{v for v,w in zip(nodes[part],weights[part]) if abs(w)>1e-9}
                       for part in (slice(0,3),slice(3,6))]
                for own,other in (sides,sides[::-1]):
                    faces=set().union(*(incident[v] for v in other))
                    for v in own:
                        self.pressed_faces.setdefault(v,set()).update(faces)
        ignore = [neighbors.union(*(near[v] for v in neighbors)) for neighbors in near]
        for a, b in group.stitches:
            ignore[a].add(b)
            ignore[b].add(a)
        tree = KDTree(len(rest))
        for i, point in enumerate(rest):
            tree.insert(point, i)
        tree.balance()
        attached_faces = defaultdict(set)
        for lane in group.lanes:
            faces_by_station = [
                tuple(set().union(*(incident[v] for v, weight in _support(end)))
                      for end in station)
                for station in seam_solver.station_pairs(lane)
            ]
            for index, pair in enumerate(faces_by_station):
                neighborhood = faces_by_station[max(index - 2, 0):index + 3]
                for side in (0, 1):
                    other = set().union(*(nearby[1-side] for nearby in neighborhood))
                    vertices = {v for face in pair[side] for v in self.faces[face]}
                    for vertex in vertices:
                        attached_faces[vertex].update(other)
        self.ignore = []
        for i, point in enumerate(rest):
            ignore[i].update(j for _, j, _ in tree.find_range(point, self.thickness) if piece[i] == piece[j])
            faces = set.union(*(incident[j] for j in ignore[i]))
            faces.update(attached_faces[i])
            self.ignore.append(faces)

    def solve(self, x, previous):
        """Mass-weighted vertex/triangle separation against the prior contact side."""
        tree = BVHTree.FromPolygons(x.tolist(), self.faces, all_triangles=True)
        if tree is None:
            return
        points, faces, positions, normals, clearances = [], [], [], [], []
        for index, point in enumerate(x):
            excluded = self.ignore[index]
            pressed = self.pressed_faces.get(index, ())
            pleated = self.pleat_faces.get(index, ())
            usable = (hit for hit in tree.find_nearest_range(point, self.thickness) if hit[2] not in excluded
                      and (hit[3] < .00028 or (hit[2] not in pressed and
                           not any(hit[2] in patch for patch in pleated))))
            hit = min(usable, key=lambda item: item[3], default=None)
            if hit is not None:
                location, normal, face_id, _ = hit
                points.append(index)
                faces.append(face_id)
                positions.append(tuple(location))
                normals.append(tuple(normal))
                clearances.append(.00028 if face_id in pressed or any(face_id in patch for patch in pleated)
                                  else self.thickness)
        if not points:
            return
        faces = self.indices[faces]
        normals = np.asarray(normals)
        positions = np.asarray(positions)
        a, b, c = x[faces].transpose((1,0,2))
        ab, ac, q = b-a, c-a, positions-a

        def dot(left, right):
            return np.einsum('ij,ij->i', left, right)

        aa, cc, mix = dot(ab,ab), dot(ac,ac), dot(ab,ac)
        denom = np.maximum(aa*cc - mix*mix, 1e-22)
        u = np.clip((cc*dot(ab,q)-mix*dot(ac,q))/denom, 0, 1)
        v = np.clip((aa*dot(ac,q)-mix*dot(ab,q))/denom, 0, 1-u)
        bary = np.column_stack((1-u-v,u,v))
        previous_face = (bary[:,:,None] * previous[faces]).sum(axis=1)
        before = dot(normals, previous[points]-previous_face)
        now = dot(normals, x[points]-positions)
        side = np.where(np.where(np.abs(before) > 1e-5, before, now) >= 0, 1., -1.)
        depth = np.clip(np.asarray(clearances) - side*now, 0., .0025)
        masses = self.weights[faces] * bary
        total = self.weights[points] + (masses*bary).sum(axis=1)
        impulse = (side*depth / np.maximum(total, 1e-12))[:,None]*normals
        contact = _ContactBatch(points, faces, side[:,None]*normals, bary, self.weights[points], masses, depth)
        shift = contact.distribute(impulse, x.shape)
        x += shift
        return contact, shift


@dataclass
class _ContactBatch:
    points: list
    faces: np.ndarray
    normals: np.ndarray
    barycentric: np.ndarray
    point_weight: np.ndarray
    face_weights: np.ndarray
    depth: np.ndarray

    def distribute(self, impulse, shape):
        correction, count = np.zeros(shape), np.zeros(shape[0])
        np.add.at(correction, self.points, impulse*self.point_weight[:,None])
        np.add.at(correction, self.faces.ravel(), (-self.face_weights[:,:,None]*impulse[:,None,:]).reshape((-1,3)))
        np.add.at(count, self.points, 1)
        np.add.at(count, self.faces.ravel(), 1)
        return correction / np.maximum(count, 1)[:,None]

    def dissipate(self, velocity, dt):
        target = (self.barycentric[:,:,None]*velocity[self.faces]).sum(axis=1)
        relative = velocity[self.points] - target
        normal_speed = np.einsum('ij,ij->i', self.normals, relative)
        incoming = np.maximum(-normal_speed, 0.)
        tangent = relative - normal_speed[:,None]*self.normals
        speed = np.maximum(np.linalg.norm(tangent, axis=1), 1e-12)
        friction = np.minimum(.21*(incoming + self.depth/dt)/speed, 1.)
        correction = incoming[:,None]*self.normals - friction[:,None]*tangent
        weight = self.point_weight + (self.face_weights*self.barycentric).sum(axis=1)
        velocity += self.distribute(correction/np.maximum(weight[:,None], 1e-12), velocity.shape)


def _support(binding):
    """Return the native vertices carrying force at one material station."""
    i, j, fraction = binding
    if i == j or fraction <= 1e-12:
        return ((i, 1.),)
    if fraction >= 1. - 1e-12:
        return ((j, 1.),)
    return ((i, 1. - fraction), (j, fraction))


def _compatible_airborne_lanes(lanes, positions):
    """Check whether all stitches can draw together without competing for a piece."""
    piece_directions = defaultdict(list)
    mates = {}
    for lane in lanes:
        stations = seam_solver.station_pairs(lane)
        if lane.a == lane.b or len(stations) < 2:
            return False

        points = np.asarray([[seam_solver.sample_binding(binding, positions)
                              for binding in pair] for pair in stations])
        tangents = points[-1] - points[0]
        length_product = float(np.prod(np.linalg.norm(tangents, axis=1)))
        if length_product <= 1e-12 or float(tangents[0] @ tangents[1]) < .8*length_product:
            return False
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=2).sum(axis=0)
        if lengths.min() < .88*lengths.max():
            return False

        gaps = points[:, 1] - points[:, 0]
        gap_lengths = np.linalg.norm(gaps, axis=1)
        if gap_lengths.min() <= 1e-6:
            return False
        directions = gaps / gap_lengths[:, None]
        center = directions.mean(axis=0)
        center_length = np.linalg.norm(center)
        if center_length <= 1e-6 or np.min(directions @ center) < .8*center_length:
            return False
        along = center / center_length
        for piece, direction in ((lane.a, along), (lane.b, -along)):
            if any(float(prior @ direction) < .8 for prior in piece_directions[piece]):
                return False
            piece_directions[piece].append(direction)
        for pair in stations:
            a, b = (tuple(sorted(_support(binding))) for binding in pair)
            if mates.setdefault(a, b) != b or mates.setdefault(b, a) != a:
                return False
    return bool(lanes)


class Solver:
    """Advance a connected cloth group with its sewing and temporary point constraints."""

    def __init__(self, group, pin_bindings=None, avatar=None, *, materials=None, fixed_vertices=(), material_charts=None):
        self.x = np.array(group.points, dtype=np.float64)
        self.velocity = np.zeros_like(self.x)
        self.inverse, adjacent, bends, self.mass, reference = _topology(group, self.x)
        # Separation of coincident seam banks is a geometric start condition.
        # Keep its original bounded velocity when the fabric's inertia changes.
        seed_inverse = self.inverse.copy()
        self.material_reference_area = np.median(self.mass)
        if materials and any('areal_density_g_m2' in fabric or fabric.get('rest_shape') == 'PAPER'
                             for _, _, fabric in materials.values()):
            self.mass, reference, self.inverse = _material_masses(group, materials, self.mass, reference,
                                                                  self.inverse)
            self.material_reference_area = reference
        darts = getattr(group,'darts',())
        dart_creases = set()
        if darts:
            pressed = set()
            for dart in darts:
                a,b,_,p,q,_ = dart.rows[0]
                mouth_a,mouth_b = dart.rows[-1][:2]
                tip = p if p not in (mouth_a,mouth_b) else q
                for column in range(3):
                    line = [tip,*(row[column] for row in dart.rows)]
                    for i,j in zip(line,line[1:]):
                        other = adjacent.get(tuple(sorted((i,j))),())
                        if len(other)==2:
                            pressed.add(tuple(sorted(other)))
                            dart_creases.add(tuple(sorted((i,j))))
            # The signed fold law replaces the flat-rest bend on the three
            # authored fold lines. All membrane and area constraints stay active.
            bends = tuple(pair for pair in bends if pair not in pressed)
        structural = tuple(adjacent)
        pleats = getattr(group, 'pleats', ())
        crease_edges = {tuple(sorted((a,b))) for p in pleats for a,b,_,s in p.lines if s>0.}
        loose_edges = {tuple(sorted((a,b))) for p in pleats for a,b,_,s in p.lines if s==0.}
        if crease_edges:
            crease_bends = {tuple(sorted(adjacent[e])) for e in crease_edges if len(adjacent.get(e,()))==2}
            bends = tuple(pair for pair in bends if pair not in crease_bends)
        self.fixed = np.unique(np.asarray(fixed_vertices, dtype=np.int64))
        if len(self.fixed) and (self.fixed[0] < 0 or self.fixed[-1] >= len(self.x)):
            raise ValueError('夹持顶点索引超出布料网格。')
        self.permanent_fixed = self.fixed
        self.grab = None
        self.inverse[self.fixed] = 0.
        seed_inverse[self.fixed] = 0.
        self.materials = ()
        edges, areas = structural, group.triangles
        if materials:
            mask, self.materials = grain_physics.build(group, self.x, self.inverse, reference, adjacent, materials,
                                                        crease_edges=crease_edges, loose_edges=loose_edges,
                                                        dart_creases=dart_creases)
            edges, bends, areas = (tuple(row for row in rows if not mask[row[0]])
                                   for rows in (edges, bends, areas))
        self.edges = tuple(_Distance(batch,self.x,self.inverse,.0005) for batch in _colors(edges))
        self.bends = tuple(_Distance(batch,self.x,self.inverse,28.0) for batch in _colors(bends))
        if loose_edges:
            # Turning off the authoring spring restores the natural flat bend
            # even when the starting geometry has been folded for arrangement.
            flat={}
            for a,b in loose_edges:
                lateral=adjacent.get((a,b),())
                if len(lateral)!=2:
                    continue
                edge=self.x[b]-self.x[a]
                edge/=np.linalg.norm(edge)
                legs=self.x[list(lateral)]-self.x[a]
                along=legs@edge
                height=np.linalg.norm(legs-along[:,None]*edge,axis=1)
                flat[tuple(sorted(lateral))]=math.hypot(along[0]-along[1],sum(height))
            for bend in self.bends:
                for i,pair in enumerate(bend.indices.T):
                    if tuple(sorted(pair)) in flat:
                        bend.rest[i]=flat[tuple(sorted(pair))]
        self.areas = tuple(_Area(batch,self.x,self.inverse) for batch in _colors(areas))
        dart_edges = {tuple(sorted((a,b))) for dart in darts for a,b,*_ in dart.rows}
        ordinary = tuple(pair for pair in group.stitches if pair not in dart_edges)
        self.sewing = tuple(_Distance(batch,self.x,self.inverse,.002) for batch in _colors(ordinary))
        self.folds = tuple(dart_physics.Fold(dart,self.x,self.inverse,
                           next((s for s in self.materials if s.segment.start <= dart.rows[0][0] < s.segment.stop),None))
                           for dart in darts)
        self.fold_sets = []
        for sheet in dict.fromkeys(fold.sheet for fold in self.folds):
            cluster = [fold for fold in self.folds if fold.sheet is sheet]
            self.fold_sets.append(cluster[0] if len(cluster)==1 else dart_physics.FoldSet(cluster))
        self.mixed_stitches = tuple((k,start,dart_physics.SeamBlock(row.indices.T[start:start+32],self.materials,
                                                                    self.inverse))
                                    for k,row in enumerate(self.sewing) for start in range(0,len(row.rest),32)
                                    ) if darts or self.materials else ()
        weighted_lanes = tuple(lane for lane in group.lanes if getattr(lane, 'bindings', ()))
        self.native_sewing = weighted_sewing.build_blocks(weighted_lanes, self.x, self.inverse, self.materials)
        from .fastener_physics import Constraint
        self.fasteners = {pair.key: Constraint(pair, self.x, self.inverse, self.materials)
                          for pair in getattr(group, 'fasteners', ())}
        self.crossing = None
        self.group_brush_contact = None
        self.group_self_contact = None
        self.floor_crossing = None
        self.split_ground_contact = False
        own_shores = sorted({pair.button.piece for pair in getattr(group, 'fasteners', ())
                             if pair.button.piece == pair.hole.piece})
        if self.native_sewing or len(group.pieces) > 1 or own_shores:
            from .cloth_crossing import ClothCrossing
            self_pairs = [(pid, pid) for pid, _, _ in group.pieces]
            if self.native_sewing or self.fasteners:
                # A sewn fold can cross its own panel while still airborne,
                # before any brush, floor or external contact activates.
                watched = self_pairs if self.native_sewing else [(pid, pid) for pid in own_shores]
                pairs = (*combinations((pid for pid, _, _ in group.pieces), 2), *watched)
                self.crossing = ClothCrossing(group, pairs)
                if self.native_sewing:
                    self.group_brush_contact = self.crossing
                    floor_pairs = (*combinations((pid for pid, _, _ in group.pieces), 2),
                                   *((pid, pid) for pid in own_shores))
                    self.floor_crossing = ClothCrossing(group, floor_pairs)
            self.group_self_contact = ClothCrossing(group, self_pairs)
        self.internal_crossing = self.crossing
        self.stitch_constraints = self.sewing + self.native_sewing
        self.thread_lengths = tuple(np.maximum(block.rest, .00005) for block in self.native_sewing)
        self.close_sewing_cache = None
        self.contacts = _Contacts(group, self.x.copy(), structural, self.inverse)
        self.hinges = pleat_physics.Hinges(pleats, group.triangles, self.x, self.inverse) if pleats else None
        self.fold_contact = dart_physics.FoldContact(group.triangles,self.inverse) if darts or pleats else None
        if self.fold_contact and len(group.pieces)>1:
            self.fold_contact = dart_physics.PanelFoldContacts(group, self.inverse)
        self.contact_pin_rows = None
        self.contact_inverse = self.inverse
        self.avatar = None
        if avatar is not None:
            if material_charts is None and materials:
                material_charts = {pid: row[0] for pid, row in materials.items()}
            self.avatar = avatar.bind(group, material_charts=material_charts) if material_charts else avatar.bind(group)
            if self.native_sewing:
                from .seam_contact import SeamContact
                self.avatar.sewing = SeamContact(self.native_sewing)
        self.pins = PinConstraints(pin_bindings, self.x, self.inverse, self.contacts.thickness) if pin_bindings else None
        self.contraction = 0.0
        self.maximum_gap = max((float(row.rest.max()) for row in self.stitch_constraints), default=0.)
        self.airborne_limits = self._airborne_stitch_limits(group, structural) if self.pins is None else None
        self.airborne_speed = .60 if len(group.lanes) > 1 else .70
        self.draw_elapsed = 0.0
        # Tiny local asymmetry resolves exactly coplanar contact ambiguity.
        for index, (a,b) in enumerate(group.stitches):
            perturbation = .005 * math.sin(index * 1.83 + .7)
            self.velocity[a,2] += perturbation * seed_inverse[a]
            self.velocity[b,2] -= perturbation * seed_inverse[b]

        index = len(group.stitches)
        for block in self.native_sewing:
            for first, second in block.bindings:
                impulse = .005 * math.sin(index * 1.83 + .7)
                for side, sign in ((first, 1.), (second, -1.)):
                    for vertex, share in _support(side):
                        self.velocity[vertex, 2] += sign * impulse * share * seed_inverse[vertex]
                index += 1

    def freeze_vertices(self, indices):
        fixed = np.union1d(self.permanent_fixed, np.asarray(indices, dtype=np.intp))
        changed = not np.array_equal(self.fixed, fixed)
        self.fixed = fixed
        self.velocity[self.fixed] = 0.
        self.contacts.weights = self.inverse.copy() if len(self.fixed) else self.inverse
        self.contacts.weights[self.fixed] = 0.
        if changed:
            for block in (*self.native_sewing, *(link.block for link in self.fasteners.values())):
                block.inverse = self.contacts.weights
                block.cache = None
        self.contact_pin_rows = None

    def _airborne_stitch_limits(self, group, structural):
        # Reserve the fast draw for a substantial gap with enough room to fall.
        if self.maximum_gap < .047 or float(self.x[:, 2].min()) < max(.20, 1.8*self.maximum_gap):
            return None
        if not _compatible_airborne_lanes(group.lanes, self.x):
            return None

        incident = {vertex: [] for row in self.sewing for vertex in row.indices.ravel()}
        for block in self.native_sewing:
            incident.update((v, []) for pair in block.bindings for end in pair for v, _ in _support(end))
        structural_rows = ((row.indices.T, row.rest) for row in self.edges)
        if self.materials:
            indices = np.asarray(structural)
            lengths = np.linalg.norm(self.x[indices[:, 0]] - self.x[indices[:, 1]], axis=1)
            structural_rows = ((indices, lengths),)
        for indices, lengths in structural_rows:
            for (a, b), length in zip(indices, lengths):
                if a in incident:
                    incident[a].append(length)
                if b in incident:
                    incident[b].append(length)
        # The typical edge length avoids basing the pull on tiny supplemental edges.
        spacing = {vertex: np.percentile(lengths, 65) for vertex, lengths in incident.items()}
        # Reduce simultaneous pulls that can add up on a piece shared by several seams.
        simultaneous_scale = .75 if len(group.lanes) > 1 else 1.0
        limits = []
        for row in self.sewing:
            local_edges = np.array([[spacing[vertex] for vertex in side] for side in row.indices])
            shares = row.weights / row.weights.sum(axis=0)
            travel = np.min(local_edges / shares, axis=0)
            limits.append(np.clip(58*travel, .28, .92)*simultaneous_scale)
        for block in self.native_sewing:
            travels = []
            for ends in block.bindings:
                supports = [_support(end) for end in ends]
                mobility = [sum(self.inverse[v] * w*w for v, w in end) for end in supports]
                total = sum(mobility)
                # The biggest motion of any supporting vertex sets the draw limit.
                travel = min((spacing[v] * total / (self.inverse[v] * w)
                              for end in supports for v, w in end if self.inverse[v] > 0.), default=0.)
                travels.append(travel)
            limits.append(np.clip(58*np.asarray(travels), .28, .92) * simultaneous_scale)
        return tuple(limits)

    def _stitch_targets(self, dt, distances):
        speed = .182
        limits = repeat(.237)
        if self.airborne_limits is not None:
            self.draw_elapsed += dt
            phase = min(1., self.draw_elapsed / .075)
            speed = .13 + (self.airborne_speed - .13)*phase*phase*(3. - 2.*phase)
            limits = (limit*(.3 + .7*np.clip(distance/.012, 0., 1.)**.7)
                      for limit, distance in zip(self.airborne_limits, distances))
        self.contraction += speed*dt
        # Follow the solved gap when material or contact slows the draw.
        requested = tuple(np.maximum(np.maximum(.00005, row.rest-self.contraction), distance-limit*dt)
                          for row, distance, limit in zip(self.stitch_constraints, distances, limits))
        # A pinned seam that has drawn closed keeps its thread length after unloading.
        # Contact can limit how quickly cloth approaches, but cannot pay thread back out.
        offset = len(self.sewing)
        self.thread_lengths = tuple(np.minimum(prior, length) for prior, length
                                    in zip(self.thread_lengths, requested[offset:]))
        return requested[:offset] + self.thread_lengths

    def checkpoint(self):
        state=self.x.copy(), self.velocity.copy(), self.contraction, self.draw_elapsed
        state = (*state, self.hinges.time) if self.hinges else state
        return (*state, self.thread_lengths)

    def restore(self, checkpoint):
        points, velocity, self.contraction, self.draw_elapsed = checkpoint[:4]
        self.x, self.velocity = points.copy(), velocity.copy()
        if self.hinges:
            self.hinges.time = checkpoint[4]
        self.thread_lengths = checkpoint[-1]

    def _close_sewing_totals(self, dt):
        key = dt, tuple(self.pins.rows) if self.pins is not None else ()
        if self.close_sewing_cache and self.close_sewing_cache[0] == key:
            return self.close_sewing_cache[1]
        totals = [row.total.copy() for row in self.sewing]
        inertia = 1. / (dt * dt)
        for sheet in self.materials:
            start, end = sheet.segment.start, sheet.segment.stop
            dofs = np.full(sheet.count, -1, dtype=np.int64)
            dofs[sheet.free] = np.arange(len(sheet.free))
            for row, total in zip(self.sewing, totals):
                belongs = (row.indices >= start) & (row.indices < end)
                total -= np.sum(row.weights * belongs, axis=0)
                if not len(sheet.free):
                    continue
                stitches = np.flatnonzero(belongs.any(axis=0))
                for strip in range(0, len(stitches), 32):
                    indices = stitches[strip:strip + 32]
                    rhs = np.zeros((len(sheet.free), len(indices)))
                    for side, sign in enumerate((1., -1.)):
                        present = np.flatnonzero(belongs[side, indices])
                        mapped = dofs[row.indices[side, indices[present]] - start]
                        movable = mapped >= 0
                        rhs[mapped[movable], present[movable]] += sign
                    response = sheet._displacement(rhs.copy(), inertia)
                    if sheet.anchors is not None:
                        _, basis, _, correction = sheet.anchors
                        response -= correction @ (basis @ response)
                    total[indices] += np.maximum(np.sum(rhs * response, axis=0) * inertia, 0.)
        self.close_sewing_cache = key, totals
        return totals

    def _sew(self, x, targets, dt, close_totals=None):
        if self.mixed_stitches:
            for k, start, block in self.mixed_stitches:
                block.solve(x, targets[k][start:start+len(block.a)])
        else:
            prior = x.copy() if self.materials and self.sewing else None
            totals = repeat(None) if close_totals is None else close_totals
            for constraint, rest, total in zip(self.sewing, targets, totals):
                constraint.solve(x, rest, total)
            if prior is not None:
                for sheet in self.materials:
                    sheet.distribute_stitch(x, prior, dt)
        for block, rest in zip(self.native_sewing, targets[len(self.sewing):]):
            block.solve(x, rest)
        for link in self.fasteners.values():
            if link.closed:
                link.block.solve(x, link.target)

    def _project_body(self, x, old, pins, floor):
        touched, normals = self.avatar.project(x, old, inverse_mass=self.contact_inverse)
        if not len(touched) or not self.native_sewing:
            return touched, normals
        # Body projection can separate the two shores after the sewing pass. Resolve
        # both inequalities on the same substep, with body verification still last.
        directions = None
        for _ in range(4):
            active = [(block, length) for block, length in zip(self.native_sewing, self.thread_lengths)
                      if np.any((length < .001) & (block.distances(x) > length + .00025))]
            if not active:
                break
            if directions is None:
                directions = np.zeros_like(x)
                directions[touched] = normals
            for block, length in active:
                block.solve(x, length)
            x[:, 2] = np.maximum(x[:, 2], floor)
            if pins is not None:
                pins.project(x)
            if len(self.fixed):
                x[self.fixed] = old[self.fixed]
            corrected, contact_normals = self.avatar.project(x, old, inverse_mass=self.contact_inverse)
            directions[corrected] = contact_normals
            touched = np.union1d(touched, corrected)
        return (touched, normals) if directions is None else (touched, directions[touched])

    def _effective_crossing(self):
        if self.split_ground_contact and self.crossing is self.internal_crossing:
            return self.floor_crossing
        # The direct brush history is checkpointed independently from the
        # complete seam group's swept collider. Cancel restores the history;
        # an external frozen obstacle already wraps the complete collider.
        if self.group_brush_contact is not None and self.crossing is self.internal_crossing:
            if self.internal_crossing is not None and any(a == b for a,b in self.internal_crossing.pairs):
                return self.group_brush_contact
        return self.crossing

    def _verify_body_after_cloth(self, x, old, before_cloth, pins, floor, touch, normals, body_shift):
        try:
            self.avatar.verify(x, old)
            return touch, normals
        except ContactError as error:
            if before_cloth is None or np.array_equal(before_cloth, x):
                raise
            # Only repair a conflict introduced by the later cloth projection.
            # An unsafe material prediction still goes through timestep recovery.
            self.avatar.verify(before_cloth, old)
            original_error = error

        crossing = self._effective_crossing()
        existing = crossing.intersection_keys(x)
        directions = np.zeros_like(x)
        directions[touch] = normals
        for _ in range(3):
            before = x.copy()
            corrected, contact_normals = self.avatar.project(x, old, inverse_mass=self.contact_inverse)
            body_shift += x - before
            touch = np.union1d(touch, corrected)
            directions[corrected] = contact_normals
            x[:, 2] = np.maximum(x[:, 2], floor)
            if pins is not None:
                pins.project(x)
            if len(self.fixed):
                x[self.fixed] = old[self.fixed]
            if crossing.intersection_keys(x) - existing:
                crossing.project(old, x, self.contact_inverse, pins, skin=1e-6)
                if crossing.intersection_keys(x) - existing:
                    continue
            try:
                self.avatar.verify(x, old)
                return touch, directions[touch]
            except ContactError:
                continue
        raise original_error

    def _finish_cloth_contacts(self, x, old, pins, floor, *, external=False):
        """Accept only reachable new positions for material involved in a strict crossing."""
        at_floor = (self.group_self_contact is not None and
                    (np.any(old[:, 2] <= floor + 1e-8) or np.any(x[:, 2] <= floor + 1e-8)))
        floor = np.minimum(floor, 1e-6)
        lift = None
        if np.any(x[:, 2] < floor - 1e-9):
            before = x[:, 2].copy()
            np.maximum(x[:, 2], floor, out=x[:, 2])
            if pins:
                pins.project(x)
            x[self.fixed] = old[self.fixed]
            lift = x[:, 2] - before
        watched = self.internal_crossing and any(a == b for a, b in self.internal_crossing.pairs)
        if not external and not watched and not self.fasteners and not at_floor and lift is None:
            return lift, ()
        monitors = [self._effective_crossing()]
        if self.split_ground_contact or ((at_floor or external) and not (watched and self.group_brush_contact is not None)):
            # A ground correction or brush load travels through seams. Check
            # the complete connected group at the published precision, then
            # limit only the vertex supports of the new intersections.
            monitors.append(self.group_self_contact)
        monitors = [monitor for monitor in monitors if monitor is not None]
        pierced = set().union(*(monitor.intersection_keys(x) for monitor in monitors))
        if not pierced:
            return lift, ()
        queries = [monitor.bounded_intersections(old, x) for monitor in monitors]
        def query(positions):
            return set().union(*(test(positions) for test in queries))
        existing = query(old)
        added = pierced - existing
        if not added:
            return lift, ()
        proposed = x.copy()
        limited = np.empty(0, dtype=np.intp)
        while added:
            nodes = np.unique(list(added))
            # The external frozen obstacle uses indices after the movable group.
            nodes = np.union1d(limited, nodes[nodes < len(x)])
            for cluster in getattr(pins, 'clusters', ()):
                if np.intersect1d(cluster.indices, nodes).size:
                    nodes = np.union1d(nodes, cluster.indices)
            if len(nodes) == len(limited):
                raise ValueError('接触区无法恢复到上一个可信布面。')
            limited = nodes
            delta = proposed[nodes] - old[nodes]
            for factor in (.5, .25, .125, 0.):
                x[nodes] = old[nodes] + factor * delta
                added = query(x) - existing
                if not added:
                    return lift, limited
            # An unchanged neighboring face blocked this contact patch. Include
            # only the newly implicated vertices and anchor supports, then retry.

    def _limit_body_motion(self, x, old, pins):
        """Backtrack only material touching the body, keeping anchor supports together."""
        body = self.avatar
        try:
            body.verify(x, old)
            return ()
        except ContactError:
            body.verify(old, old)
        surface = body.surface
        desired = x.copy()
        before = old - surface.origin
        limited = np.zeros(len(old), dtype=bool)
        fractions = np.ones(len(old))
        while True:
            current = x - surface.origin
            paths = current - before
            lengths = np.linalg.norm(paths, axis=1)
            close = ((np.minimum(before,current) <= surface.maximum + 1e-6) &
                     (np.maximum(before,current) >= surface.minimum - 1e-6)).all(axis=1)
            indices = [i for i in np.flatnonzero(close & (lengths > 1e-9))
                       if surface._cross(before[i], paths[i], lengths[i]) is not None]
            face = surface._face_hit(current, body.faces, before, body.neighbors)
            if face is not None:
                indices.extend(body.faces[face[0]])
            if not indices:
                body.verify(x, old)
                return np.flatnonzero(limited)
            nodes = np.unique(indices)
            for cluster in getattr(pins, 'clusters', ()):
                if np.intersect1d(cluster.indices, nodes).size:
                    nodes = np.union1d(nodes, cluster.indices)
            factor = fractions[nodes].min() * .5
            if factor < .0625:
                factor = 0.
            if not np.any(fractions[nodes] > factor):
                body.verify(x, old)
                raise ValueError('人体接触处无法取回可信材料位置。')
            limited[nodes] = True
            fractions[nodes] = factor
            x[nodes] = old[nodes] + factor * (desired[nodes] - old[nodes])

    def verify_joint_contacts(self, x, old, pins, floor, *, body_verified=False):
        """Return ground lift and limited material after cloth and body accept the same positions."""
        lift_total = None
        limited = np.empty(0, dtype=np.intp)
        for _ in range(len(x) + 1):
            lift, cloth_nodes = self._finish_cloth_contacts(x, old, pins, floor, external=True)
            if lift is not None:
                lift_total = lift.copy() if lift_total is None else lift_total + lift
            if len(cloth_nodes):
                limited = np.union1d(limited,cloth_nodes)
            if self.avatar is None or (body_verified and lift is None and not len(cloth_nodes)):
                return lift_total, limited
            body_nodes = self._limit_body_motion(x, old, pins)
            if not len(body_nodes):
                return lift_total, limited
            limited = np.union1d(limited,body_nodes)
            body_verified = True
        raise ValueError('同片、缝组与人体接触未能恢复到共同可信位置。')

    def protect_external_step(self, old, prior, dt):
        """Keep contact corrections within the already solved pin, seam and body limits."""
        x = self.x
        pins = self.pins if self.pins and self.pins.rows else None
        for block, target in zip(self.native_sewing, self.thread_lengths):
            limit = np.maximum(target, block.distances(prior))
            if np.any(block.distances(x) > limit + .00005):
                block.solve(x, limit)
        for link in self.fasteners.values():
            if link.closed:
                link.block.solve(x, np.maximum(link.stem, link.block.distances(prior)))
        if self.avatar is not None:
            self.avatar.project(x, old, inverse_mass=self.contact_inverse)
        np.maximum(x[:,2], 0., out=x[:,2])
        if pins:
            pins.project(x)
        x[self.fixed] = old[self.fixed]
        self.verify_joint_contacts(x, old, pins, 0.)
        self.velocity += (x-prior)/dt
        if pins:
            pins.project_velocity(self.velocity)
        self.velocity[self.fixed] = 0.

    def advance(self, fps=24, substeps=4, *, gravity=9.81, acceleration=None, reconcile_contacts=False,
                coupled_contact=False):
        if self.native_sewing and fps*substeps < 384:
            floor = self.pins.floor if self.pins is not None and self.pins.rows else .0018
            incoming = self.x[:,2] + np.minimum(self.velocity[:,2],0.)/fps - .5*gravity/fps**2
            near = incoming <= floor
            if np.any(near):
                faces = self.contacts.indices
                local = self.x[faces[near[faces].any(axis=1)]]
                normal = np.cross(local[:,1]-local[:,0],local[:,2]-local[:,0])
                size = np.linalg.norm(normal,axis=1)
                # A vertical patch meeting a horizontal plane edge-on has no
                # transverse contact lever arm. Resolve that impact at the same
                # finest interval already supported by the component integrator.
                if np.any((size>1e-18) & (normal[:,2]**2 < .5*size**2)):
                    substeps = max(substeps,math.ceil(384/fps))
        dt = 1 / (fps*substeps)
        if acceleration is not None:
            acceleration = np.asarray(acceleration, dtype=np.float64)
            if acceleration.shape != self.x.shape or not np.isfinite(acceleration).all():
                raise ValueError('外载加速度须给出每个布料顶点的三个有限分量。')
        pins = self.pins if self.pins is not None and self.pins.rows else None
        active_rows = pins.rows if pins else False
        if self.contact_pin_rows is not active_rows:
            self.contact_inverse = self.inverse
            if len(self.fixed) or pins:
                self.contact_inverse = self.inverse.copy()
                self.contact_inverse[self.fixed] = 0.
            if pins:
                for binding in pins.rows.values():
                    vertex = max(binding, key=binding.get)
                    if binding[vertex] >= 1. - 1e-12:
                        self.contact_inverse[vertex] = 0.
            if self.hinges:
                self.fold_contact.inverse = self.contact_inverse
            self.contact_pin_rows = active_rows
        floor = pins.floor if pins is not None else .0018
        for sheet in self.materials:
            sheet.bind_anchors(pins.rows if pins is not None else None, dt)
        for fold in self.folds:
            fold.prepare(dt)
        for group in self.fold_sets:
            if isinstance(group,dart_physics.FoldSet):
                group.prepare(dt)
            group.floor=floor
        for _,_,block in self.mixed_stitches:
            block.prepare(dt)
        for block in self.native_sewing:
            block.prepare(dt, pins)
        closed_fasteners = tuple(link for link in self.fasteners.values() if link.closed)
        for link in closed_fasteners:
            link.block.prepare(dt, pins)
        for _ in range(substeps):
            old = self.x.copy()
            for link in closed_fasteners:
                link.begin_substep(old, dt)
            if self.hinges:
                self.hinges.prepare(dt)
            for fold in self.folds:
                fold.prepare_fold(self.contraction*(.045/.182),self.contacts.thickness)
            self.velocity[:,2] -= gravity*dt
            if self.grab is not None:
                self.grab.pull(old,self.velocity,dt)
            if acceleration is not None:
                self.velocity += acceleration * dt
            self.velocity *= math.exp(-(32 if self.folds else 7)*dt)
            if len(self.fixed):
                self.velocity[self.fixed] = 0.
            x = self.x + self.velocity*dt
            if self.materials:
                predictor = x.copy()
                for sheet in self.materials:
                    x[sheet.segment] = old[sheet.segment]
                    folds = [fold for fold in self.fold_sets if fold.sheet is sheet]
                    if folds:
                        def press(points):
                            for fold in folds:
                                fold.solve(points)
                        sheet.solve(x,predictor,dt,press)
                    else:
                        sheet.solve(x,predictor,dt)
            contact = None
            for constraint in (*self.edges,*self.bends,*self.areas,*self.sewing):
                constraint.force.fill(0)
            distances = tuple(np.linalg.norm(old[row.indices[0]]-old[row.indices[1]], axis=1) for row in self.sewing)
            distances += tuple(block.distances(old) for block in self.native_sewing)
            target = self._stitch_targets(dt, distances)
            if self.avatar is not None and self.native_sewing:
                self.avatar.sewing.prepare(old, self.thread_lengths, self.contact_inverse, pins)
            # Separate penetration correction from velocity once the stitches have
            # drawn in. While still closing, the material is transferring load.
            resting = (not self.stitch_constraints or self.contraction > self.maximum_gap + .025 and
                       all(float(distance.max()) < .004 for distance in distances))
            close_totals = (self._close_sewing_totals(dt) if resting and self.materials and self.sewing
                            and not self.mixed_stitches else None)
            floor_shift = np.zeros(len(x)) if resting else None
            for iteration in range(7):
                for constraint in self.edges:
                    constraint.solve(x)
                if iteration % 2 == 0:
                    for constraint in self.bends:
                        constraint.solve(x)
                    for constraint in self.areas:
                        constraint.solve(x)
                self._sew(x, target, dt, close_totals)
                for fold in self.fold_sets:
                    fold.solve(x)
                if self.hinges:
                    self.hinges.solve(x)
                if iteration == 6:
                    if len(self.fixed):
                        x[self.fixed] = old[self.fixed]
                    contact = self.contacts.solve(x,old)
                    self._sew(x, target, dt, close_totals)
                if resting:
                    floor_shift += np.maximum(floor - x[:,2], 0.)
                x[:,2] = np.maximum(x[:,2], floor)
                if self.avatar is not None and iteration == 6:
                    before_contact = x.copy()
                    touch, normals = self._project_body(x, old, pins, floor)
                    body_shift = x - before_contact
                if pins is not None:
                    pins.project(x)
                if len(self.fixed):
                    x[self.fixed] = old[self.fixed]
            if self.fold_contact:
                self.fold_contact.solve(x,old)
                if pins is not None:
                    pins.project(x)
            if len(self.fixed):
                x[self.fixed] = old[self.fixed]
            # At a floor impact, resolving same-sheet planar impulses together
            # with panel contacts can lift a fold and regenerate its velocity.
            # Resolve panel contacts first, then limit same-sheet crossings on
            # the floor-projected positions in _finish_cloth_contacts.
            self.split_ground_contact = (self.floor_crossing is not None and self.grab is None
                                         and self.crossing is self.internal_crossing
                                         and (np.any(old[:,2] <= floor + 1e-8)
                                              or np.any(x[:,2] <= floor + 1e-8)))
            before_cloth = x.copy() if reconcile_contacts and self.crossing is not None else None
            if self.crossing is not None:
                self._effective_crossing().project(old, x, self.contact_inverse, pins, skin=1e-6)
            if len(self.fixed):
                x[self.fixed] = old[self.fixed]
            body_limited = ()
            if self.avatar is not None:
                try:
                    touch, normals = self._verify_body_after_cloth(
                        x, old, before_cloth, pins, floor, touch, normals, body_shift)
                except ContactError:
                    if not coupled_contact:
                        raise
                    body_limited = self._limit_body_motion(x, old, pins)
            limited = ()
            lift = None
            if coupled_contact:
                lift,limited = self.verify_joint_contacts(x, old, pins, floor, body_verified=True)
            elif self.crossing is not None:
                lift,limited = self._finish_cloth_contacts(x, old, pins, floor)
                if self.avatar is not None and (lift is not None or len(limited)):
                    self.avatar.verify(x, old)
            if lift is not None and resting:
                floor_shift += lift
            moved = x-old
            if self.avatar is not None:
                moved -= body_shift
            if resting:
                moved[:,2] -= floor_shift
                if contact:
                    batch, shift = contact
                    moved -= shift
            self.velocity = moved/dt
            if resting and contact:
                batch.dissipate(self.velocity, dt)
            if len(limited):
                self.velocity[limited] = (x[limited] - old[limited]) / dt
            if len(body_limited):
                self.velocity[body_limited] = (x[body_limited] - old[body_limited]) / dt
            grounded = x[:,2] < (.00181 if pins is None else floor + .00001)
            if resting:
                self.velocity[grounded,2] = np.maximum(self.velocity[grounded,2], 0.)
            self.velocity[grounded,:2] *= .93
            if self.avatar is not None and len(touch):
                # Remove inward velocity, then consume tangential slip with a
                # Coulomb friction impulse proportional to normal support.
                speed = self.velocity[touch]
                normal_speed = np.einsum('ij,ij->i', speed, normals)
                inward = np.maximum(-normal_speed, 0.)
                tangent = speed - normal_speed[:,None]*normals
                slip = np.linalg.norm(tangent, axis=1)
                friction = np.minimum(1., .40*inward / np.maximum(1e-12, slip))
                self.velocity[touch] = speed + inward[:,None]*normals - friction[:,None]*tangent
            if pins is not None:
                pins.project_velocity(self.velocity)
            if len(self.fixed):
                self.velocity[self.fixed] = 0.
            self.x = x
        return tuple(map(tuple, self.x.tolist()))
