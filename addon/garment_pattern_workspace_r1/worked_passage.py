"""Check the straight pull between material anchors against the actual cloth layers."""
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import pins, worked_holes


def connected(document):
    return [key for key, pair in document.get('fastener_pairs', {}).items()
            if pair['closed'] and pair['valid'] and document['fasteners'][pair['hole']].get('worked')]


def requested(before, document):
    parts = document['fasteners']
    old_parts = before['fasteners']
    old_pairs = before['fastener_pairs']
    changed_openings = any(piece.get('worked_holes') != before['pieces'].get(pid, {}).get('worked_holes')
                           for pid, piece in document['pieces'].items())
    result = []
    for key in connected(document):
        pair = document['fastener_pairs'][key]
        previous = old_pairs.get(key, {})
        same_ends = all(previous.get(side) == pair[side] for side in ('button', 'hole'))
        moved = any(parts[pair[side]]['xy'] != old_parts.get(pair[side], {}).get('xy') or
                    parts[pair[side]]['piece'] != old_parts.get(pair[side], {}).get('piece')
                    for side in ('button', 'hole'))
        if not previous.get('closed') or not same_ends or moved or changed_openings:
            result.append(key)
    return result


def _anchor(part, surfaces, charts):
    piece = part['piece']
    coords, faces = surfaces[piece]
    points = []
    for xy in worked_holes.shores(part):
        bound = pins.bind_triangle(xy, charts[piece], faces, boundary_tolerance_mm=0.)
        if bound is None:
            raise ValueError(f'「{part["name"]}」在当前三角网上缺少材料定位，请检查扣位。')
        nodes, weights = bound
        points.append(sum((Vector(coords[i]) * w for i, w in zip(nodes, weights)), Vector((0, 0, 0))))
    return sum(points, Vector((0, 0, 0))) / len(points)


def check(document, keys, surfaces, charts, avatar):
    trees = {}
    for key in keys:
        pair = document['fastener_pairs'][key]
        button, eye = (document['fasteners'][pair[side]] for side in ('button', 'hole'))
        start, end = (_anchor(part, surfaces, charts) for part in (button, eye))
        delta = end - start
        # Exclude the attachment point and the target itself, but include folds
        # of their own panels if they cross the open segment.
        trim = 1.e-6
        if delta.length <= 2 * trim:
            continue
        unit = delta.normalized()
        origin = start + trim * unit
        reach = delta.length - 2 * trim
        hits = []
        for pid, (coords, faces) in surfaces.items():
            if pid not in trees:
                trees[pid] = BVHTree.FromPolygons(coords, faces, all_triangles=True)
            hit, _, _, distance = trees[pid].ray_cast(origin, unit, reach)
            if hit is not None:
                hits.append((distance, document['pieces'][pid]['name']))
        if avatar is not None:
            hit = avatar.surface.segment_hit(origin, end - trim * unit)
            if hit is not None:
                hits.append(((Vector(hit) - origin).length, '人台'))
        if hits:
            obstacle = min(hits)[1]
            raise ValueError(f'「{button["name"]}」到「{eye["name"]}」的连线被「{obstacle}」挡住。'
                             '请检查里外层的实扣眼与摆位，再复扣。')


def check_edit(scene, before, document):
    keys = requested(before, document)
    if not keys:
        return
    from . import avatar_reference, live_cloth
    run = live_cloth._session(scene)
    if (run is not None and before['pieces'] == document['pieces']
            and before['placements'] == document['placements'] and not live_cloth.inputs_changed(scene)):
        check(document, keys, run.surfaces, run.material_charts, run.avatar)
        return
    # At the pattern table, a pairing can be planned before the two panels are placed.
    # For a proposed placement/topology edit use the same native mesh staging as commit.
    placed = {pid for pid, pose in document['placements'].items() if pose['placed']}
    keys = [key for key in keys if all(document['fasteners'][document['fastener_pairs'][key][side]]['piece']
                                       in placed for side in ('button', 'hole'))]
    if not keys:
        return
    check_placements(scene, document, keys, placed, avatar_reference.capture(scene))


def check_placements(scene, document, keys, piece_ids, avatar):
    """Inspect the proposed native meshes before replacing any managed mesh or undo state."""
    from . import piece_mesh
    records, queued = piece_mesh._records(scene), piece_mesh._requests(scene)
    surfaces, charts = {}, {}
    for pid in sorted(piece_ids):
        spacing = queued.get(pid, {}).get('spacing')
        update = piece_mesh._stage(scene, document, pid, records.get(pid), spacing, automatic=False)
        try:
            mesh = update.new_mesh if update.new_mesh is not None else update.obj.data
            coords = update.coords if update.coords is not None else piece_mesh._coordinates(mesh)
            faces = piece_mesh._triangles(mesh)
            paper = piece_mesh._rest(mesh)
            points = tuple(zip(coords[::3], coords[1::3], coords[2::3]))
            triangles = tuple(zip(faces[::3], faces[1::3], faces[2::3]))
            surfaces[pid] = points, triangles
            charts[pid] = tuple(zip(paper[::3], paper[1::3]))
        finally:
            piece_mesh._discard(update.new_mesh)
    check(document, keys, surfaces, charts, avatar)
