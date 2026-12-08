"""Migrate directed seam intervals, paper notches and their measured ease across a cut."""

from dataclasses import dataclass
import math
from uuid import NAMESPACE_URL, uuid5

from . import geometry, notches, seam_solver, seams


# Lengths and locations are analytic chart millimetres throughout this module.
_TOL = 1e-6
_TABLES = ('seams', *notches.TABLES)


@dataclass(frozen=True)
class _Span:
    piece: str
    edge: str
    start: float
    end: float
    distance_start: float
    distance_end: float

    def at(self, distance):
        fraction = (distance - self.distance_start) / (self.distance_end - self.distance_start)
        return self.start + (self.end - self.start) * min(1., max(0., fraction))


def _issue(issues, code, key, message, xy=None, **detail):
    kind = 'notch' if 'NOTCH' in code else 'seam'
    issues.append(dict(kind=kind, code=code, key=key, message=message, xy=xy, options=[], **detail))


def _identity(prefix, operation, *keys):
    material = '/'.join(f'{len(key)}:{key}' for key in (operation, *keys))
    return f'{prefix}-{uuid5(NAMESPACE_URL, material).hex}'


def _at_destination(row, mm):
    lo, hi = row['source_start_mm'], row['source_end_mm']
    ratio = min(1., max(0., (mm - lo) / (hi - lo)))
    return row['destination_start_mm'] + ratio * (row['destination_end_mm'] - row['destination_start_mm'])


def _mapped_spans(document, side, split):
    old_spans, length = seams._resolve(document, side)
    spans, station = [], 0.
    for edge, _, start, end in old_spans:
        lo, hi = sorted((start, end))
        if side['piece'] != split['piece']:
            spans.append(_Span(side['piece'], edge, start, end, station, station + hi - lo))
        else:
            reversed_edge = end < start
            entries = sorted(split['edge_map'].get(edge, ()), key=lambda row: row['source_start_mm'],
                             reverse=reversed_edge)
            covered = 0.
            for entry in entries:
                a, b = max(lo, entry['source_start_mm']), min(hi, entry['source_end_mm'])
                if b - a <= _TOL:
                    continue
                covered += b - a
                if reversed_edge:
                    a, b = b, a
                spans.append(_Span(entry['piece'], entry['edge'], _at_destination(entry, a),
                                   _at_destination(entry, b), station + abs(start - a), station + abs(start - b)))
            if abs(covered - (hi - lo)) > _TOL:
                raise ValueError(f'原边 {edge} 的配缝范围未完整落入两张子片。')
        station += hi - lo
    return spans, length


def _encode_side(doc, spans, lower, upper):
    selected = [(span, max(lower, span.distance_start), min(upper, span.distance_end))
                for span in spans if min(upper, span.distance_end) - max(lower, span.distance_start) > _TOL]
    if not selected:
        raise ValueError('切后的某个配缝分段没有正长度。')
    pid = selected[0][0].piece
    if any(span.piece != pid for span, _, _ in selected):
        raise ValueError('切后的配缝区间仍同时属于两张子片。')
    traversed = [(span.edge, span.at(lo), span.at(hi)) for span, lo, hi in selected]
    reverse = traversed[0][2] < traversed[0][1]
    forward = [(edge, end, start) for edge, start, end in reversed(traversed)] if reverse else traversed
    if any(end <= start for _, start, end in forward):
        raise ValueError('切后的配缝边方向不一致。')
    piece = doc['pieces'][pid]
    edge_ids = [row[0] for row in forward]
    lengths = [geometry.edge_length(piece, seams._edge_index(piece, edge)) for edge in edge_ids]
    if any(lo > _TOL for _, lo, _ in forward[1:]) or any(
            abs(hi - length) > _TOL for (_, _, hi), length in zip(forward[:-1], lengths)):
        raise ValueError('切后的配缝跨过了净边中尚未配对的间段。')
    start, end = max(0., forward[0][1]), min(lengths[-1], forward[-1][2])
    supplied = dict(piece=pid, edge=edge_ids[0], reverse=reverse,
                    start_mm=None if start <= _TOL else start,
                    end_mm=None if abs(end - lengths[-1]) <= _TOL else sum(lengths[:-1]) + end)
    if len(edge_ids) > 1:
        supplied['chain'] = edge_ids
    return seams._bind(doc, supplied)


def _owner_breaks(spans, length):
    return [left.distance_end / length for left, right in zip(spans, spans[1:]) if left.piece != right.piece]


def _correspondence(spans, lengths, stations, extra_breaks=((), ())):
    left, right = spans
    a_length, b_length = lengths
    inverse = tuple((b, a) for a, b in stations)
    candidates = sorted([0., 1., *_owner_breaks(left, a_length), *extra_breaks[0],
                         *(seam_solver.mapped_fraction(inverse, value) for value in
                           [*_owner_breaks(right, b_length), *extra_breaks[1]])])
    cuts = [candidates[0]]
    for value in candidates[1:]:
        if (value - cuts[-1]) * min(lengths) > _TOL:
            cuts.append(value)
        elif value == 1.:
            cuts[-1] = value
    result = [(value * a_length, seam_solver.mapped_fraction(stations, value) * b_length) for value in cuts]
    return list(zip(result, result[1:]))


def _copy_old_side(side, new_piece_id, lower, upper, length, original_piece):
    return side['piece'] == new_piece_id != original_piece and lower <= _TOL and abs(upper - length) <= _TOL


def _partition_seam(document, destination, split, record, plan, operation, occupied):
    original = document['seams'][record['id']]
    if original['enabled'] and original.get('needs_ease_confirmation'):
        raise ValueError(original['message'])
    a, la = _mapped_spans(document, record['a'], split)
    b, lb = _mapped_spans(document, record['b'], split)
    active_plan = bool(plan and plan['enabled'])
    if active_plan and not plan['valid']:
        raise ValueError(plan['message'] or '原有启用的分段对位尚未通过，请先修正。')
    stations = tuple(tuple(row) for row in plan['stations']) if active_plan else ()
    find_breaks = split.get('discontinuities')
    breaks = (find_breaks(a, la), find_breaks(b, lb)) if find_breaks else ((), ())
    partitions = _correspondence((a, b), (la, lb), stations, breaks)
    entries = []
    for (start_a, start_b), (end_a, end_b) in partitions:
        a_side = _encode_side(destination, a, start_a, end_a)
        b_side = _encode_side(destination, b, start_b, end_b)
        if _copy_old_side(record['a'], a_side['piece'], start_a, end_a, la, split['piece']):
            a_side = record['a']
        if _copy_old_side(record['b'], b_side['piece'], start_b, end_b, lb, split['piece']):
            b_side = record['b']
        metrics, _, _ = seams._measure(destination, a_side, b_side)
        available = record['ease_confirmed'] or (active_plan and metrics['needs_ease'])
        part = dict(record, a=a_side, b=b_side, ease_confirmed=bool(available))
        if 'approved_difference_mm' in record:
            if original.get('needs_ease_confirmation'):
                part['ease_confirmed'] = False
                part.pop('approved_difference_mm')
            else:
                part['approved_difference_mm'] = metrics['length_b_mm'] - metrics['length_a_mm']
        entries.append(dict(record=part, a_range_mm=[start_a, end_a], b_range_mm=[start_b, end_b]))
    keeper = next((i for i, entry in enumerate(entries)
                   if any(record[ab]['piece'] == split['piece'] == entry['record'][ab]['piece'] for ab in ('a','b'))), 0)
    for i, entry in enumerate(entries):
        old_key = record['id']
        key = old_key if i == keeper else _identity('cut-old-seam', operation, old_key, str(i))
        if key != old_key and key in occupied:
            raise ValueError(f'切后分段配缝编号 {key} 已由其他记录占用。')
        title = record['name'] if i == keeper else f'{record["name"]} · 切分 {i + 1}'
        entry['record'].update(id=key, name=title)
    return entries


def _mark_candidates(mark, split, ends):
    xy = mark['xy']
    cut_end = next((end for end in ends if math.dist(xy, end['xy']) <= _TOL), None)
    sources = [(mark['edge'], mark['edge_mm'])]
    if cut_end is not None:
        equivalents = cut_end.get('equivalents') or ({'edge': cut_end['edge'], 'source_mm': cut_end['source_mm']},)
        sources.extend((entry['edge'], entry['source_mm']) for entry in equivalents)
    choices = {}
    for edge, mm in sources:
        for entry in split['edge_map'].get(edge, ()):
            if entry['source_start_mm'] - _TOL <= mm <= entry['source_end_mm'] + _TOL:
                choices.setdefault(entry['side'], (entry, _at_destination(entry, mm)))
    return choices


def _other_mark(old, mark_id):
    for pair in old['notch_pairs'].values():
        if mark_id in (pair['a'], pair['b']):
            other_id = pair['b'] if mark_id == pair['a'] else pair['a']
            other = old['notches'].get(other_id)
            if other and other['valid']:
                return dict(other_xy=other['xy'], other_piece=other['piece'], pair_id=pair['id'])
    return {}


def _move_notches(old, destination, tables, split, choices, issues):
    for key, record in list(tables['notches'].items()):
        if record['piece'] != split['piece']:
            continue
        issue_key = 'notch:' + key
        mark = old['notches'][key]
        if not mark['valid']:
            _issue(issues, 'INVALID_OLD_NOTCH', issue_key, mark['message'])
            continue
        candidates = _mark_candidates(mark, split, split['ends'])
        if not candidates:
            _issue(issues, 'UNMAPPED_OLD_NOTCH', issue_key, f'剪口「{mark["name"]}」未找到切后的归属。', mark['xy'])
            continue
        choice = choices.get(issue_key)
        if len(candidates) > 1 and choice not in candidates:
            issue = dict(kind='notch', code='CUT_ENDPOINT_NOTCH', key=issue_key,
                         message=f'剪口「{mark["name"]}」压在切口端点，请指定归属。',
                         xy=mark['xy'], options=[dict(value=side, label=f'归到 {side} 片') for side in sorted(candidates)])
            issues.append(dict(issue, **_other_mark(old, key)))
        entry, mm = candidates[choice if choice in candidates else next(iter(sorted(candidates)))]
        pid, edge = entry['piece'], entry['edge']
        piece = destination['pieces'][pid]
        if (pid, edge) == (mark['piece'], mark['edge']):
            retained = notches._mark(destination, record)
            if retained['valid'] and math.dist(retained['xy'], mark['xy']) <= _TOL:
                continue
        reverse = record['side']['reverse']
        side = seams._bind(destination, dict(piece=pid, edge=edge, reverse=reverse))
        length = geometry.edge_length(piece, seams._edge_index(piece, edge))
        distance = max(0., min(length, length - mm if reverse else mm))
        moved = dict(record, piece=pid, side=side, distance_mm=distance)
        verified = notches._mark(destination, moved)
        if not verified['valid'] or math.dist(verified['xy'], mark['xy']) > _TOL:
            _issue(issues, 'NOTCH_LOCATION_DRIFT', issue_key, f'剪口「{mark["name"]}」切后位置改变，请复核净边。', mark['xy'])
        else:
            tables['notches'][key] = moved


def _in_interval(distance, bounds):
    if distance is None or not bounds[0] - _TOL <= distance <= bounds[1] + _TOL:
        return None
    if abs(distance - bounds[0]) <= _TOL:
        return 'START'
    if abs(distance - bounds[1]) <= _TOL:
        return 'END'
    return 'INSIDE'


def _ranges_of_plan(plan):
    """Read accepted station gaps as actual material intervals before slicing."""
    a = b = 0.
    ranges = []
    for row in plan.get('segments', ()):
        end_a, end_b = a + row['length_a_mm'], b + row['length_b_mm']
        ranges.append((a, b, end_a, end_b, row['changed']))
        a, b = end_a, end_b
    return ranges


def _inherits_confirmation(ranges, a0, b0, a1, b1):
    for lo_a, lo_b, hi_a, hi_b, changed in ranges:
        if changed or a0 < lo_a - _TOL or a1 > hi_a + _TOL:
            continue
        ratio = (hi_b - lo_b) / (hi_a - lo_a)
        if max(abs(lo_b + ratio * (a - lo_a) - b) for a, b in ((a0, b0), (a1, b1))) <= _TOL:
            return True
    return False


def _paired_distances(old, original, pair_id):
    pair = old['notch_pairs'].get(pair_id)
    if not pair:
        return None
    sides = [seams._resolve(old, original[ab])[0] for ab in ('a', 'b')]
    pieces = [old['pieces'][original[ab]['piece']] for ab in ('a', 'b')]
    ma, mb = (old['notches'][pair[ab]] for ab in ('a', 'b'))
    valid = []
    for marks in ((ma, mb), (mb, ma)):
        distances = [notches._along(piece, spans, mark) for piece, spans, mark in zip(pieces, sides, marks)]
        if all(distance is not None for distance in distances):
            valid.append((distances, marks))
    return valid[0] if len(valid) == 1 else None


def _migrate_plans(old, destination, original, entries, saved, issues):
    path = old['notch_plans'].get(original['id'])
    old_ranges = _ranges_of_plan(path or {})
    destinations = {entry['record']['id']: dict(interior=[], endpoint=[]) for entry in entries}
    for pair_id in saved['pairs']:
        stations = _paired_distances(old, original, pair_id)
        found = False
        if stations:
            distances, marks = stations
            for entry in entries:
                cases = [_in_interval(distance, entry[ab + '_range_mm']) for ab, distance in zip(('a', 'b'), distances)]
                if cases[0] is None or cases[0] != cases[1]:
                    continue
                record = entry['record']
                current = [destination['notches'][mark['id']] for mark in marks]
                on_child = all(notches._along(destination['pieces'][record[ab]['piece']],
                                              seams._resolve(destination, record[ab])[0], mark) is not None
                               for ab, mark in zip(('a', 'b'), current))
                if on_child:
                    found = True
                    bucket = 'interior' if cases == ['INSIDE', 'INSIDE'] else 'endpoint'
                    destinations[record['id']][bucket].append(pair_id)
        if not found:
            detail = old['notch_pairs'].get(pair_id, {})
            _issue(issues, 'UNMAPPED_NOTCH_PAIR', 'notch-pair:' + pair_id,
                   f'剪口对「{detail.get("name", pair_id)}」不能按原对应归入同一道切后配缝。请先复核原分段对位。')
    records = {}
    for entry in entries:
        sid = entry['record']['id']
        candidate = destinations[sid]
        entry['endpoint_pairs'] = candidate['endpoint']
        if not candidate['interior']:
            # Endpoints already correspond through the seam itself. The global
            # notch pair remains visible, without a duplicate interior station.
            continue
        value = dict(enabled=saved['enabled'], pairs=candidate['interior'], confirmed=[])
        measured = notches._plan(destination, sid, dict(value, enabled=False))
        if not measured['valid']:
            _issue(issues, 'INVALID_CHILD_NOTCH_PLAN', sid, measured['message'])
            continue
        a, b = entry['a_range_mm'][0], entry['b_range_mm'][0]
        for segment in measured['segments']:
            end_a, end_b = a + segment['length_a_mm'], b + segment['length_b_mm']
            if _inherits_confirmation(old_ranges, a, b, end_a, end_b):
                value['confirmed'].append({key: segment[key] for key in ('start_pair', 'end_pair', 'marks', 'difference_mm')})
            a, b = end_a, end_b
        checked = notches._plan(destination, sid, value)
        if value['enabled'] and not checked['valid']:
            _issue(issues, 'UNCONFIRMED_CHILD_EASE', sid, checked['message'])
        records[sid] = value
    return records


def _evaluated(destination, tables):
    proposed = dict(destination, seams=seams.evaluate(destination, tables['seams']))
    notches.evaluate(proposed, tables)
    return proposed


def _preview(partitions, evaluated):
    result = []
    for old_id, entries in partitions.items():
        parts = []
        for entry in entries:
            sid = entry['record']['id']
            row = evaluated['seams'][sid]
            plan = evaluated['notch_plans'].get(sid, {})
            la, lb = row['length_a_mm'], row['length_b_mm']
            parts.append(dict(id=sid, name=row['name'], a=row['a'], b=row['b'],
                              a_range_mm=entry['a_range_mm'], b_range_mm=entry['b_range_mm'],
                              length_a_mm=la, length_b_mm=lb, difference_mm=lb - la if la is not None and lb is not None else None,
                              enabled=row['enabled'], ease_confirmed=row['ease_confirmed'],
                              plan_enabled=plan.get('enabled', False), segments=plan.get('segments', []),
                              stations=plan.get('stations', []), endpoint_pairs=entry.get('endpoint_pairs', [])))
        result.append(dict(source=old_id, parts=parts))
    return result


def prepare(document, source, split, *, operation_id, destination, sew=True, notch_choices=None):
    """Stage all seam-side dependencies against candidate child contours without mutation."""
    tables = {key: dict(source.get(key, {})) for key in _TABLES}
    issues, partitions = [], {}
    old = _evaluated(document, tables)
    _move_notches(old, destination, tables, split, notch_choices or {}, issues)
    original = tables['seams'].copy()
    pending_plans = tables['notch_plans'].copy()
    for key, record in original.items():
        if not any(record[ab]['piece'] == split['piece'] for ab in ('a', 'b')):
            continue
        try:
            entries = _partition_seam(document, destination, split, record, old['notch_plans'].get(key),
                                      operation_id, tables['seams'])
        except ValueError as error:
            _issue(issues, 'INVALID_OLD_SEAM', key, f'配缝「{record["name"]}」：{error}')
            continue
        partitions[key] = entries
        tables['seams'].update((part['record']['id'], part['record']) for part in entries)
        tables['notch_plans'].pop(key, None)

    new_key = None
    if sew:
        new_key = _identity('cut-seam', operation_id)
        try:
            if new_key in tables['seams']:
                raise ValueError('这次切片的新缝编号已被占用。')
            a, b = (seams._bind(destination, split['cut_chains'][side]) for side in ('A', 'B'))
            metrics, _, _ = seams._measure(destination, a, b)
            if metrics['needs_ease']:
                raise ValueError('切口两岸的净弧长不一致，须先复核切线再配缝。')
            if any(math.dist(seams.sample_side(destination, a, fraction),
                             seams.sample_side(destination, b, fraction)) > _TOL
                   for fraction in (0., .25, .5, .75, 1.)):
                raise ValueError('切口两岸没有按相同材料站位和方向对应，须先复核切线。')
            line = document.get('internal_lines', {}).get(split['line'], {})
            tables['seams'][new_key] = dict(id=new_key, name=f'{line.get("name", "款式线")} · 切口回缝',
                                           a=a, b=b, enabled=True, ease_confirmed=False)
        except ValueError as error:
            _issue(issues, 'INVALID_CUT_SEAM', new_key, str(error))
            new_key = None

    interim = _evaluated(destination, tables)
    for key, entries in partitions.items():
        if key in pending_plans:
            tables['notch_plans'].update(_migrate_plans(old, interim, original[key], entries, pending_plans[key], issues))
    evaluated = _evaluated(destination, tables)
    affected = [part['record']['id'] for entries in partitions.values() for part in entries]
    if new_key:
        affected.append(new_key)
    for key in affected:
        row = evaluated['seams'][key]
        if row['enabled'] and not row['valid']:
            _issue(issues, 'INVALID_CHILD_SEAM', key, f'配缝「{row["name"]}」：{row["message"]}')
    return dict(tables, evaluated={key: evaluated[key] for key in _TABLES},
                issues=issues, old_seams=_preview(partitions, evaluated), new_seam=new_key)
