"""Protect the last trustworthy cloth frame when numerical strain is excessive."""

import math
import numpy as np


class AssemblyError(ValueError):
    def __init__(self, message, seam_ids, *, material_issue=None, motion_issue=None):
        super().__init__(message)
        self.seam_ids = seam_ids
        self.material_issue = material_issue
        self.motion_issue = motion_issue


def _dimensions(points, faces):
    a, b, c = np.asarray(points)[faces].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    return np.column_stack([np.linalg.norm(v, axis=1) for v in (np.cross(ab, ac), ab, ac, c - b)])


class _Material:
    """Measure how much actual sheet is distorted, independently of seam subdivision."""

    minimum = (.35, .45, .45, .45)
    maximum = (2.4, 2.1, 2.1, 2.1)

    def __init__(self, points, faces):
        self.faces = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
        rest = _dimensions(points, self.faces)
        self.rest = rest
        self.lower = rest * self.minimum
        self.upper = rest * self.maximum
        self.area = rest[:, 0]
        self.threshold = self.area.sum() / 8

    def distortion(self, points):
        current = _dimensions(points, self.faces)
        bad = np.any((current < self.lower) | (current > self.upper), axis=1)
        # A contracting face is measured in the rest chart. An expanding sliver
        # must still be counted if it has grown large on the simulated surface.
        contributions = np.maximum(self.area[bad], current[bad, 0])
        total = contributions.sum()
        if not total > self.threshold:
            return None
        face = int(np.flatnonzero(bad)[contributions.argmax()])
        # Cross-product lengths are twice the triangle area, in square metres.
        to_mm2 = 500_000.
        low = current[face] < self.lower[face]
        column = int(np.flatnonzero(low | (current[face] > self.upper[face]))[0])
        unit = to_mm2 if column == 0 else 1000.
        trigger = dict(quantity=('area', 'AB', 'AC', 'BC')[column],
                       side='min' if low[column] else 'max',
                       limit_ratio=(self.minimum if low[column] else self.maximum)[column],
                       reference=float(self.rest[face, column] * unit),
                       attempted=float(current[face, column] * unit))
        return dict(face=face, bad_faces=int(bad.sum()),
                    reference_mm2=float(self.area[face] * to_mm2),
                    attempted_mm2=float(current[face, 0] * to_mm2),
                    counted_mm2=float(total * to_mm2), limit_mm2=float(self.threshold * to_mm2), trigger=trigger)


class Trust:
    """Check finite solver motion and material shape before exposing a new frame."""

    def __init__(self, initial, groups, pinned_pieces=()):
        self.references = {}
        self.anchor_heights = {pid: np.asarray(initial[pid][0])[:, 2] for pid in pinned_pieces}
        for group in groups:
            if not group.has_sewing:
                continue
            # Sewing can draw a small panel all the way to a distant partner.
            # Their common initial footprint bounds legitimate horizontal travel.
            bounds = tuple((min(axis), max(axis)) for axis in zip(*group.points))
            drop = max(0., bounds[2][1])
            horizontal_bounds = bounds[:2]
            for pid, _, _ in group.pieces:
                points, faces = initial[pid]
                extent = math.hypot(*(max(axis) - min(axis) for axis in zip(*points)))
                lateral_step = max(.040, extent * .17)
                self.references[pid] = (_Material(points, faces), lateral_step, max(.180, extent * 1.25),
                                        horizontal_bounds, drop, tuple(lane.seam_id for lane in group.lanes))

    def _step_too_large(self, pid, coords, old, lateral, vertical, fps, anchored, released):
        if anchored:
            # A suspended cloth edge can convert its fall into a lateral swing.
            # Use only descent already seen on the previous trustworthy frame.
            height = np.asarray(old)[:, 2]
            drop = float(np.max(self.anchor_heights[pid] - height, initial=0.))
            travel = lateral + math.sqrt(2 * 9.81 * drop) / fps
            return any(math.dist(a, b) > travel for a, b in zip(coords, old))
        if released is not None:
            # On the first frame after unlocking, accept the established direction
            # of motion as well as the ordinary step limit. An added impulse still fails.
            for a, b, velocity in zip(coords, old, released):
                dx, dy = a[0]-b[0], a[1]-b[1]
                if abs(a[2] - b[2]) > vertical:
                    return True
                if math.hypot(dx, dy) > lateral and math.hypot(dx-velocity[0]/fps, dy-velocity[1]/fps) > lateral:
                    return True
            return False
        return any(math.hypot(a[0] - b[0], a[1] - b[1]) > lateral
                   or abs(a[2] - b[2]) > vertical for a, b in zip(coords, old))

    def _motion_issue(self, pid, coords, old, lateral, vertical, fps, anchored, released):
        """Locate the worst vertex on an already refused frame."""
        old = np.asarray(old)
        motion = np.asarray(coords) - old
        if anchored:
            drop = float(np.max(self.anchor_heights[pid] - old[:, 2], initial=0.))
            limit = lateral + math.sqrt(2 * 9.81 * drop) / fps
            def excess(v):
                return np.linalg.norm(v, axis=1) - limit
        else:
            def excess(v):
                horizontal = np.linalg.norm(v[:, :2], axis=1)
                if released is not None:
                    drift = np.asarray(released)[:, :2] / fps
                    horizontal = np.minimum(horizontal, np.linalg.norm(v[:, :2] - drift, axis=1))
                return np.maximum(horizontal - lateral, np.abs(v[:, 2]) - vertical)
        over = excess(motion)
        node = int(np.argmax(over))
        return dict(node=node, horizontal_mm=1000.*float(np.linalg.norm(motion[node, :2])),
                    vertical_mm=1000.*float(abs(motion[node, 2])), excess_mm=1000.*float(over[node]))

    def verify(self, current, previous, document, fps=24, *, anchored=(), release_motion=None, supported_travel=None):
        for pid, (material, step_limit, margin, bounds, drop, seams) in self.references.items():
            coords, _ = current[pid]
            old, _ = previous[pid]
            evidence = None
            motion = None
            vertical_step = step_limit + math.sqrt(2 * 9.81 * drop) / fps
            if min(point[2] for point in coords) < -.002:
                issue = '有顶点穿过地面'
            elif self._step_too_large(pid, coords, old, step_limit, vertical_step, fps,
                                      pid in anchored, release_motion.get(pid) if release_motion else None) and (
                    supported_travel is None or not supported_travel.permits(pid,coords,old,step_limit,vertical_step)):
                issue = '单帧移动过大，缝合出现急跳'
                motion = self._motion_issue(pid, coords, old, step_limit, vertical_step, fps, pid in anchored,
                                            release_motion.get(pid) if release_motion else None)
            else:
                center = (sum(p[0] for p in coords) / len(coords), sum(p[1] for p in coords) / len(coords))
                if any(value < low - margin or value > high + margin for value, (low, high) in zip(center, bounds)):
                    issue = '裁片已飞出这组缝片的摆放区域'
                elif (evidence := material.distortion(coords)) is not None:
                    issue = '局部布面过度拉伸或压缩'
                else:
                    continue
            record = document['pieces'][pid]
            raise AssemblyError(f'裁片「{record["name"]}」{issue}。已停在上一个可信帧。请核对缝边的摆位和方向。',
                                seams, material_issue=(pid, evidence) if evidence is not None else None,
                                motion_issue=(pid, motion) if motion is not None else None)
