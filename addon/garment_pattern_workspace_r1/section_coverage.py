"""Check one garment panel around a measured horizontal skin section in world mm."""
import numpy as np

from . import api, avatar_reference, body_section, expressions, internal_surface, live_cloth


def _cross(left, right):
    return left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]


def _slice(triangles, height):
    inside = (triangles[:, :, 2].min(axis=1) <= height) & (triangles[:, :, 2].max(axis=1) >= height)
    section = triangles[inside]
    ordered = np.take_along_axis(section, np.argsort(section[:, :, 2])[:, :, None], axis=1)
    flat = ordered[:, 0, 2] == ordered[:, 2, 2]
    a, b, c = ordered[~flat].transpose(1, 0, 2)

    def at_z(start, end):
        ratio = (height - start[:, 2]) / (end[:, 2] - start[:, 2])
        return start[:, :2] + ratio[:, None] * (end[:, :2] - start[:, :2])

    first = at_z(a, c)
    lower = (height < b[:, 2]) | (b[:, 2] == c[:, 2])
    second = np.empty_like(first)
    second[lower] = at_z(a[lower], b[lower])
    second[~lower] = at_z(b[~lower], c[~lower])
    planar = ordered[flat, :, :2]
    starts = np.concatenate((first, planar.reshape(-1, 2)))
    ends = np.concatenate((second, np.roll(planar, -1, axis=1).reshape(-1, 2)))
    return starts, ends, planar


def _first(surface, origin, direction, minimum):
    starts, ends, planar = surface
    delta, edges = starts - origin, ends - starts
    denom = _cross(direction, edges)
    tol = 1e-7  # world millimetres
    if minimum <= 0 and len(planar):
        turns = _cross(np.roll(planar, -1, axis=1) - planar, origin - planar)
        area = _cross(planar[:, 1] - planar[:, 0], planar[:, 2] - planar[:, 0])
        if np.any((abs(area) > tol**2) & ((turns.min(axis=1) >= 0) | (turns.max(axis=1) <= 0))):
            return 0.
    skew = np.abs(denom) > tol
    t = _cross(delta[skew], edges[skew]) / denom[skew]
    u = _cross(delta[skew], direction) / denom[skew]
    hits = t[(u >= -1e-10) & (u <= 1. + 1e-10) & (t >= minimum)]
    aligned = ~skew & (abs(_cross(delta, direction)) <= tol)
    if aligned.any():
        near = delta[aligned] @ direction
        far = (ends[aligned] - origin) @ direction
        valid = np.maximum(near, far) >= minimum
        hits = np.concatenate((hits, np.maximum(minimum, np.minimum(near, far)[valid])))
    return max(0., float(hits.min())) if len(hits) else float('inf')


def measure(loop, avatar_triangles, panel_triangles, reach):
    height = loop[0, 2]
    body = _slice(avatar_triangles, height)
    cloth = _slice(panel_triangles, height)
    ring = loop[:, :2]
    edges = np.roll(ring, -1, axis=0) - ring
    lengths = np.linalg.norm(edges, axis=1)
    area = _cross(ring - ring[0], edges).sum()
    if abs(area) < 1e-8:
        raise ValueError('人台水平截线退化，请重新取点。')
    ends = np.cumsum(lengths)
    samples = []
    for distance in (np.arange(72) + .5) * ends[-1] / 72:
        i = np.searchsorted(ends, distance, side='right')
        tangent = edges[i] / lengths[i]
        origin = ring[i] + tangent * (distance - (ends[i] - lengths[i]))
        direction = np.sign(area) * np.array([tangent[1], -tangent[0]])
        gap = _first(cloth, origin, direction, -1e-7)
        obstacle = _first(body, origin, direction, 1e-5)
        limit = min(reach, obstacle)
        found = gap <= limit + 1e-7
        end = origin + direction * (gap if found else limit)
        samples.append(dict(skin_mm=[*origin.tolist(), float(height)],
                            end_mm=[*end.tolist(), float(height)],
                            status='FABRIC' if found else ('BODY' if obstacle <= reach else 'OPEN'),
                            gap_mm=gap if found else None))
    return dict(covered=sum(p['status'] == 'FABRIC' for p in samples), total=len(samples),
                reach_mm=reach, height_mm=float(height), stations=samples)


def inspect(scene, reference, pick_world_mm, piece_id, *, height_mm=None, reach_mm=80., expected_geometry=None):
    reach = expressions.number(reach_mm)
    if reach <= 0.:
        raise ValueError('查找布面的距离须大于零毫米。')
    if live_cloth.state(scene) == live_cloth.RUNNING or live_cloth.inputs_changed(scene):
        raise ValueError('请暂停在有效的试衣帧，或还原到摆位后再检查。')
    run = live_cloth._session(scene)
    if run and run.avatar and not avatar_reference.unchanged(scene, run.avatar):
        raise ValueError('试衣使用的人台已改变，请从摆位重算。')
    document = api.view(scene)
    if piece_id not in document['pieces']:
        raise ValueError('请先选要检查的裁片。')
    section = body_section._observation(scene, reference, pick_world_mm, height=height_mm,
                                        expected_geometry=expected_geometry, fresh=True)
    mesh = body_section._geometry(scene, reference, fresh=False)
    height = section['pick_mm'][2]
    ids = mesh.triangles[(mesh.low <= height) & (mesh.high >= height)]
    if run:
        surface = live_cloth.surfaces(scene).get(piece_id)
        if surface is None:
            raise ValueError('这张裁片没有可检查的暂停布面。')
        vertices, faces = surface
    else:
        surface = internal_surface._surface(scene, document, piece_id)
        if surface is None:
            raise ValueError('这张裁片没有有效的摆位布面。')
        vertices, chart, _ = surface
        faces = chart.faces
    panel = np.asarray(vertices, dtype=float)[np.asarray(faces, dtype=int)] * 1000.
    result = measure(np.asarray(section['points_mm']), mesh.vertices[ids], panel, reach)
    return dict(result, piece_id=piece_id, piece_name=document['pieces'][piece_id]['name'],
                frame=live_cloth.frame(scene), phase='PAUSED' if run else 'PLACED',
                reference=reference.name, geometry_signature=mesh.signature, revision=document['revision'])
