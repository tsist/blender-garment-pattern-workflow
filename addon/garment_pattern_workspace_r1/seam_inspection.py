"""Read paired material stations and check their straight closure paths against the avatar."""
from math import dist

from . import api, avatar_reference, internal_surface, live_cloth, placement, seam_solver


def _shore(scene, document, run, sid, coast, fractions):
    side = document['seams'][sid][coast]
    pid = side['piece']
    piece = document['pieces'][pid]
    path = seam_solver.side_path(document, side)
    curves = {segment.edge: segment.curve for segment in path.segments}
    folded = any(row['arrange'] for row in piece.get('pleats', {}).values())
    pose = document['placements'][pid]
    result = []
    for fraction in fractions:
        edge, t = path.location(fraction)
        paper = curves[edge].point(t)
        if run:
            if sid in run.seam_paths:
                world = live_cloth.seam_point(scene, sid, coast, fraction)
            else:
                world = live_cloth.side_point(scene, side, fraction)
            if world is None:
                raise ValueError('当前布面无法定位这条缝的净边。')
        elif folded or pose.get('wrap'):
            world = internal_surface.point(scene, document, pid, paper)
            if world is None:
                raise ValueError('当前折叠布面无法定位这条净边。')
        else:
            world = [mm * .001 for mm in placement.map_point(pose, paper)]
        result.append(dict(piece=pid, edge=edge, fraction=fraction, distance_mm=fraction * path.length,
                           paper_mm=list(paper), world_m=list(world)))
    return result


def inspect(scene, seam_ids, *, include_disabled=False):
    run = live_cloth._session(scene)
    if run and run.state != live_cloth.PAUSED:
        raise ValueError('先按空格暂停，再检查当前布面上的缝路。')
    document = run.document if run else api.view(scene)
    records = document['seams']
    if seam_ids is None:
        ids = [sid for sid, record in records.items() if include_disabled or record['enabled']]
    elif isinstance(seam_ids, str):
        ids = [seam_ids]
    else:
        ids = list(dict.fromkeys(seam_ids))
    if not ids or any(sid not in records for sid in ids):
        raise ValueError('请选择工程里已有的配缝。')
    if run:
        snapshot = run.avatar
        if not avatar_reference.unchanged(scene, snapshot):
            raise ValueError('人台已改动，请先从原摆位重算。')
    else:
        snapshot = avatar_reference.capture(scene)
    if snapshot is None:
        raise ValueError('请在右窗「人台碰撞」选择人台并开启参与碰撞。')
    result = dict(phase='PAUSED' if run else 'PLACEMENT', frame=run.frame if run else 0,
                  revision=document['revision'], reference=scene.gpw_place.reference.name,
                  avatar_geometry=snapshot.signature[2].hex(),
                  seams={}, skipped={})
    a_fractions = tuple(i / 20 for i in range(21))
    for sid in ids:
        record = records[sid]
        plan = document['notch_plans'].get(sid)
        if (not record['enabled'] and not include_disabled) or not record['valid'] or (plan and plan['enabled'] and not plan['valid']):
            result['skipped'][sid] = record.get('message') or '缝已停用或分段对位需要确认。'
            continue
        knots = seam_solver.pairing(document, sid)
        b_fractions = [seam_solver.mapped_fraction(knots, f) for f in a_fractions] if knots else a_fractions
        a = _shore(scene, document, run, sid, 'a', a_fractions)
        b = _shore(scene, document, run, sid, 'b', b_fractions)
        stations = []
        for i, (left, right) in enumerate(zip(a, b)):
            start, end = left['world_m'], right['world_m']
            hit = snapshot.surface.segment_hit(start, end)
            stations.append(dict(index=i, a=left, b=right, gap_mm=1000 * dist(start, end), hit_world_m=hit))
        blocked = [s['index'] for s in stations if s['hit_world_m'] is not None]
        row = dict(name=record['name'], enabled=record['enabled'], stations=stations, blocked=blocked,
                   max_gap_mm=max(s['gap_mm'] for s in stations))
        if not record['enabled']:
            row['preview_key'] = api._signature([scene.session_uid, run.owner if run else None,
                                                 result['revision'], result['frame'], snapshot.signature[2].hex(),
                                                 scene.gpw_place.reference.session_uid, sid, stations])
        result['seams'][sid] = row
    return result
