"""Read material anchor distances and geometric compatibility of closed fastenings."""
from itertools import combinations
from math import dist

from . import api, internal_surface, live_cloth, worked_holes


def _pair(doc, identifier):
    pairs = doc['fastener_pairs']
    return pairs.get(identifier) or next((p for p in pairs.values()
                                          if identifier in (p['button'], p['hole'])), None)


def _position(scene, doc, part):
    pid = part['piece']
    if live_cloth.state(scene) == live_cloth.IDLE and not doc['placements'][pid]['placed']:
        return None
    samples = [internal_surface.point(scene, doc, pid, xy) for xy in worked_holes.shores(part)]
    if any(point is None for point in samples):
        return None
    return tuple(1000 * sum(axis) / len(samples) for axis in zip(*samples))


def _current_gap(scene, doc, pair):
    if not pair['valid']:
        return None
    p, q = (_position(scene, doc, doc['fasteners'][pair[k]]) for k in ('button', 'hole'))
    return None if p is None or q is None else dist(p, q)


def _support(binding):
    return {i: w for i,w in zip(*binding) if w > 1e-7}


def _direct(chart, a, b):
    """Prove continuous coverage down to the same material vertex/edge at each crossing."""
    covered, last = 0., None
    for low, high, start, end in chart._segments(a, b):
        if low > covered + 1e-9:
            return False
        if last is not None:
            lhs, rhs = _support(last), _support(start)
            if any(abs(lhs.get(i, 0.)-rhs.get(i, 0.)) > 2e-7 for i in lhs.keys() | rhs.keys()):
                return False
        covered, last = high, end
    return covered >= 1.-1e-9


def snapshot_key(scene, doc):
    run = live_cloth._session(scene)
    return (id(doc), id(run), id(run.surfaces) if run else None, live_cloth.state(scene), live_cloth.frame(scene),
            live_cloth.frozen_pieces(scene))


def inspect_fit(scene, identifier, *, compare=True):
    """Inspect one pair/endpoint. Enumerate comparisons on demand at rest or on a paused frame.

    Distances are millimetres. A missing numerical bound means that its geometric
    assumptions were not proved. A required extension is a necessary path-average
    extension, never a constitutive or solver measurement.
    """
    doc = api.view(scene)
    pair = _pair(doc, identifier)
    if pair is None:
        raise ValueError('请选择已配对的纽扣或扣眼。')
    parts = doc['fasteners']
    phase = live_cloth.state(scene)
    run = live_cloth._session(scene)
    result = dict(pair=pair['id'], state=phase, frame=live_cloth.frame(scene),
                  closed=pair['closed'], closure_model='MATERIAL_ANCHORS', passage_verified=False,
                  target_stem_mm=parts[pair['button']]['stem_mm'],
                  gap_mm=None, comparisons=[], note='')
    if not pair['valid']:
        result['note'] = pair['reason']
        return result
    if run is not None and run.fastener_document is not doc:
        # A document-only edit may retain the same simulation inputs.
        try:
            live_cloth.validate_fastener_sync(scene, doc)
        except (RuntimeError, ValueError) as error:
            result['note'] = str(error)
            return result
        if live_cloth.inputs_changed(scene):
            result['note'] = '试衣输入已改变，请从当前摆位重启模拟。'
            return result
    result['gap_mm'] = _current_gap(scene, doc, pair)
    if not compare:
        return result
    if phase == live_cloth.RUNNING:
        result['note'] = '暂停试衣后可比较同两片的闭合扣。'
        return result
    sides = tuple(parts[pair[k]]['piece'] for k in ('button','hole'))
    if sides[0] == sides[1]:
        result['note'] = '此配对在同一片上，无法比较两岸。'
        return result
    frozen = set(live_cloth.frozen_pieces(scene)).intersection(sides)
    fixed = next(iter(frozen)) if phase == live_cloth.PAUSED and len(frozen)==1 else None
    movable = next((p for p in sides if p != fixed), None) if fixed else None
    accepted = []
    for item in doc['fastener_pairs'].values():
        if item['closed'] and item['valid']:
            ends = {parts[item[k]]['piece']: parts[item[k]] for k in ('button','hole')}
            if ends.keys() == set(sides):
                accepted.append((item, ends))
    positions = {}
    surface = internal_surface._surface(scene, doc, movable) if movable else None
    for (a, left),(b, right) in combinations(accepted, 2):
        paper = {p: dist(left[p]['xy'], right[p]['xy']) for p in sides}
        stems = parts[a['button']]['stem_mm'] + parts[b['button']]['stem_mm']
        row = dict(pairs=[a['id'], b['id']], endpoints=[a['button'],a['hole'],b['button'],b['hole']],
                   paper_distances_mm=paper, paper_difference_mm=abs(paper[sides[0]]-paper[sides[1]]),
                   fixed_piece=fixed, mobile_piece=movable, stem_sum_mm=stems,
                   fixed_chord_mm=None, material_path_mm=None, minimum_extension_pct=None,
                   reason='需要一岸整片冻结、另一岸可动。')
        result['comparisons'].append(row)
        if fixed is None:
            continue
        if any(p.get('worked') for p in (*left.values(), *right.values())):
            row['reason'] = '实槽双岸均值是虚拟锚，无法确认单条材料路径。'
            continue
        for part in (left[fixed], right[fixed]):
            if part['id'] not in positions:
                positions[part['id']] = _position(scene, doc, part)
        x,y = (positions[r[fixed]['id']] for r in (left,right))
        if x is None or y is None:
            row['reason'] = '固定岸的三维材料锚不可读。'
            continue
        row['fixed_chord_mm'] = dist(x,y)
        length = paper[movable]
        if length <= 1e-8:
            row['reason'] = '可动岸两站重合，无法换算伸长率。'
            continue
        if surface is None or not _direct(surface[1], left[movable]['xy'], right[movable]['xy']):
            row['reason'] = '直线经过缺口、孔或未确认的布面，材料路径未确认。'
            continue
        row.update(material_path_mm=length,
                   minimum_extension_pct=100*max(0.,(row['fixed_chord_mm']-stems)/length-1.),
                   reason='')
    result['comparisons'].sort(key=lambda r: (-(r['minimum_extension_pct'] or 0.),
                                               -r['paper_difference_mm'], r['pairs']))
    if not result['comparisons']:
        result['note'] = '同两片至少需要两对有效的闭合扣。'
    return result

