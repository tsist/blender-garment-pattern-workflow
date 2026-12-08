"""Production marks in local paper millimetres, from an evaluated api.view snapshot."""
import math

from . import dart_geometry, geometry, internal_lines, pins, worked_holes
from .allowance_geometry import FLATNESS_MM


def _xy(point):
    if (not isinstance(point, (list, tuple)) or len(point) != 2
            or not all(isinstance(v, (float, int)) and not isinstance(v, bool)
                       and math.isfinite(v) for v in point)):
        raise ValueError('图元含缺失或非有限的二维毫米坐标。')
    return tuple(point)


def _path(role, coords, closed, source_id, name, **details):
    points = [_xy(point) for point in coords]
    if closed and len(points) > 1 and points[0] == points[-1]:
        points.pop()
    if len(set(points)) < (3 if closed else 2):
        raise ValueError(f'「{name}」缺少足够的不同端点。')
    return dict(role=role, xy=points, closed=closed, source_id=source_id, name=name, **details)


def _sample(row, closed):
    if len(row['edges']) != len(row['points']) - int(not closed):
        raise ValueError('端点数和有向边数不一致。')
    points = []
    for i in range(len(row['edges'])):
        span = geometry.sample_edge(row, i, tolerance=FLATNESS_MM)
        points.extend(span if i == 0 else span[1:])
    return points


def _valid(row, caption):
    if row.get('valid') is not True:
        reason = row.get('message') or row.get('reason') or '缺少有效的求值结果。'
        raise ValueError(f'「{caption}」无法交接。{reason}')


def _cut(piece, shape, marks, output):
    pid = piece['id']
    for mark in marks.values():
        _valid(mark, mark['name'])
    net = _path('NET', _sample(piece, True), True, pid, '净样线')
    output['paths'].append(net)
    if shape is None:
        cut = net['xy']
        knives = {}
    else:
        _valid(shape, '裁剪线')
        cut = shape['outline']
        knives = {knife['id']: knife for knife in shape['notches']}
        if len(knives) != len(shape['notches']) or set(knives) != set(marks):
            raise ValueError('裁线上求值的刀口与净边剪口不一致，请检查剪口引用。')
    output['paths'].append(_path('CUT', cut, True, pid, '裁剪线'))
    for key, mark in marks.items():
        name = mark['name']
        knife = knives.get(key)
        if knife is None or knife.get('net_only'):
            # An alignment station on a net edge does not authorize a slit into fabric.
            output['points'].append(dict(role='NOTCH', xy=_xy(mark['xy']), source_id=key, name=name))
        else:
            if not knife['strokes'] or knife['edge'] != mark['edge']:
                raise ValueError(f'剪口「{name}」缺少可定位的刀路线。')
            for stroke in knife['strokes']:
                output['paths'].append(_path('NOTCH', stroke, False, key, name))


def _grain_spans(piece, boundaries, holes, origin, axis):
    """Every open interior interval of a scanline, excluding collinear banks and holes."""
    cuts = set()
    collinear = []
    for curve in boundaries:
        roots = internal_lines._projection_roots(curve, origin, axis)
        parallel = roots is None
        if parallel:
            roots = (0., 1., *dart_geometry._projection_extrema(curve, axis))
        distances = [geometry._dot(geometry._sub(curve.point(t), origin), axis) for t in roots]
        cuts.update(distances)
        if parallel:
            collinear.append((min(distances), max(distances)))
    cuts = sorted(cuts)
    spans = []
    for lo, hi in zip(cuts, cuts[1:]):
        mid = (lo + hi) / 2.
        if hi - lo <= 1e-6 or any(a <= mid <= b for a, b in collinear):
            continue
        xy = geometry._add(origin, geometry._scale(axis, mid))
        if pins._contains(piece, xy) and not any(worked_holes.inside(xy, loop) for loop in holes):
            spans.append((lo, hi))
    # Prefer the interval containing or nearest the projected authoring anchor.
    return sorted(spans, key=lambda span: (max(span[0], -span[1], 0.), span[0] - span[1]))


def _grain_arrow(origin, axis, span, boundaries):
    lo, hi = span
    inset = .12 * (hi - lo)
    length = min(70., hi - lo - 2. * inset)
    start = min(max(0., lo + inset), hi - inset - length)

    def at(station):
        return geometry._add(origin, geometry._scale(axis, station))

    a, tip = at(start), at(start + length)
    base = at(start + length - min(4., length * .18))
    normal = geometry._left(axis)
    width = min(1.5, length * .07)
    # The shaft is strictly interior. A wing starting at its tip stays inside
    # precisely until it first meets a boundary, including a concave bank.
    for _ in range(25):
        delta = geometry._scale(normal, width)
        left, right = geometry._add(base, delta), geometry._sub(base, delta)
        wings = [geometry._Curve(tip, end, {'kind': 'LINE'}) for end in (left, right)]
        if not any(next(internal_lines._line_contacts(wing, edge), None) is not None
                   for wing in wings for edge in boundaries):
            return (a, tip), (left, tip, right), width
        width *= .5
    return None


def _grain(piece, row, output):
    origin, direction = row.get('origin'), row.get('direction')
    if origin is None and direction is None:
        return
    if origin is None or direction is None:
        raise ValueError('布纹缺少起点或方向，请重新指定经向。')
    origin, direction = _xy(origin), _xy(direction)
    length = math.hypot(*direction)
    if length <= 1e-7:
        raise ValueError('布纹方向为零，请重新指定经向。')
    axis = geometry._scale(direction, 1. / length)
    normal = geometry._left(axis)
    boundaries = [geometry._curve(piece, i) for i in range(len(piece['edges']))]
    limits = [geometry._dot(geometry._sub(curve.point(t), origin), normal)
              for curve in boundaries for t in (0., 1., *dart_geometry._projection_extrema(curve, normal))]
    lo, hi = min(limits), max(limits)
    holes = [worked_holes.polygon(center, angle, size, size)
             for _, center, angle, size in piece.get('worked_holes', ())]
    for loop in holes:
        boundaries.extend(geometry._Curve(a, b, {'kind': 'LINE'})
                          for a, b in zip(loop, loop[1:] + loop[:1]))

    # The author specifies warp direction. First try the original infinite
    # axis, even when its anchor is outside. Then parallel interior sections.
    best = None
    offsets = (0., (lo+hi)/2., lo+(hi-lo)/3., hi-(hi-lo)/3.)
    for offset in dict.fromkeys(offsets):
        base = geometry._add(origin, geometry._scale(normal, offset))
        for span in _grain_spans(piece, boundaries, holes, base, axis):
            arrow = _grain_arrow(base, axis, span, boundaries)
            if arrow and (best is None or arrow[2] > best[2]):
                best = arrow
            if best and best[2] >= .35:
                break
        if best and best[2] >= .35:
            break
    if best is None:
        raise ValueError('裁片内部没有可标示布纹的线段，请检查净样轮廓。')
    shaft, head, _ = best
    pid = piece['id']
    output['paths'].append(_path('GRAIN', shaft, False, pid, '经向', origin=origin, direction=axis))
    output['paths'].append(_path('GRAIN_HEAD', head, False, pid, '经向箭头'))
    output['grain_set'] = True


def _folds(piece, paths):
    for key, dart in dart_geometry.resolve_all(piece).items():
        record = piece['darts'][key]
        name = record.get('name', key)
        for station, label in (('mouth_a', '省腿 A'), ('center', '折中线'), ('mouth_b', '省腿 B')):
            paths.append(_path('DART', (dart[station], dart['tip']), False, key, f'{name} · {label}',
                               station=station, fold_side=record.get('fold_side', 'A')))
    guides = piece.get('pleat_guides', {})
    if guides.keys() != piece.get('pleats', {}).keys():
        raise ValueError('褶裥与纸样折线引用不一致，请检查褶裥。')
    for key, group in guides.items():
        record = piece['pleats'][key]
        name = record.get('name', key)
        if not group['units']:
            raise ValueError(f'褶裥「{name}」没有可定位的褶线。')
        for unit_number, unit in enumerate(group['units'], 1):
            if not unit['lines']:
                raise ValueError(f'褶裥「{name}」第 {unit_number} 组缺少折线。')
            for i, line in enumerate(unit['lines']):
                hinges = unit['hinges']
                label = '对位线'
                if i in hinges:
                    label = '折线' if hinges.index(i) % 2 == 0 else '褶脊'
                elif i == unit['center_row']:
                    label = '中线'
                paths.append(_path('PLEAT', line, False, key, f'{name} · {unit_number}.{i+1} {label}',
                                   kind=group['kind'], use=label))


def _fasteners(piece, parts, output):
    outline = None
    holes = {}
    polygons = []
    for key, part in parts.items():
        name = part['name']
        _valid(part, name)
        xy = _xy(part['xy'])
        if part['kind'] == 'BUTTON':
            output['points'].append(dict(role='DRILL', xy=xy, source_id=key, name=name, use='BUTTON_CENTER'))
            continue
        if part['kind'] != 'HOLE':
            raise ValueError(f'扣件「{name}」的类型无效。')
        size, angle = part['size_mm'], part['angle_deg']
        if not math.isfinite(size) or size <= 0 or not math.isfinite(angle):
            raise ValueError(f'扣眼「{name}」尺寸或方向无效。')
        worked = part.get('worked', False)
        if worked:
            coords = worked_holes.polygon(xy, angle, size, size)
            holes[key] = (xy, angle, size)
        else:
            coords = [worked_holes._local(xy, angle, s * size / 2, 0.) for s in (-1, 1)]
        if outline is None:
            outline = internal_lines._outline(piece)
        ends = coords[1:] + (coords[:1] if worked else [])
        spans = [geometry._Curve(a, b, {'kind': 'LINE'}) for a, b in zip(coords, ends)]
        if internal_lines._outside(piece, spans, outline) is not None:
            raise ValueError(f'扣眼「{name}」跨出净样，请调整位置或长度。')
        if worked:
            if any(list(internal_lines._line_contacts(span, edge))
                   for span in spans for edge, _, _ in outline):
                raise ValueError(f'实开扣眼「{name}」接触净边，请移入片内。')
            for other_name, polygon in polygons:
                if (worked_holes.inside(coords[0], polygon) or worked_holes.inside(polygon[0], coords)
                        or any(geometry._segments_contact(span.a, span.b, a, b)
                               for span in spans for a, b in zip(polygon, polygon[1:] + polygon[:1]))):
                    raise ValueError(f'实开扣眼「{name}」与「{other_name}」相交，请调整位置。')
            polygons.append((name, coords))
        output['paths'].append(_path('OPENING' if worked else 'BUTTONHOLE', coords, worked, key, name))
    # The aperture is also a material boundary on the evaluated piece. Ensure
    # a stale or incomplete reference cannot silently omit or invent a cut.
    slots = piece.get('worked_holes', ())
    represented = {key: (_xy(xy), angle, size) for key, xy, angle, size in slots}
    if len(represented) != len(slots) or represented != holes:
        raise ValueError('扣眼实开槽与纸样上的扣件引用不一致，请检查扣眼。')


def validate_source(raw, piece_ids=None):
    """Catch production references the normal viewport evaluator can filter out."""
    pieces = raw.get('pieces', {})
    selected = set(pieces if piece_ids is None else [piece_ids] if isinstance(piece_ids, str) else piece_ids)
    for table, label in (('grains', '布纹'), ('allowances', '缝份')):
        for owner, settings in raw.get(table, {}).items():
            if owner not in selected and (owner in pieces or piece_ids is not None):
                continue
            if owner not in pieces:
                raise ValueError(f'{label}设置引用的裁片「{owner}」已失效。')
            if not isinstance(settings, dict):
                raise ValueError(f'裁片「{pieces[owner]["name"]}」的{label}设置格式无效。')
            if table == 'allowances':
                for key in settings.get('notches', {}):
                    mark = raw.get('notches', {}).get(key)
                    if mark is None or mark.get('piece') != owner:
                        raise ValueError(f'裁片「{pieces[owner]["name"]}」的刀口设置引用了失效剪口「{key}」。')


def build(document, piece_ids=None):
    """Return independent local-mm production primitives in document/selection order."""
    pieces = document.get('pieces', {})
    if isinstance(piece_ids, str):
        piece_ids = [piece_ids]
    ids = list(pieces if piece_ids is None else piece_ids)
    if not ids:
        raise ValueError('请选择至少一张有净边的裁片。')
    if len(set(ids)) != len(ids) or any(pid not in pieces for pid in ids):
        raise ValueError('裁片编号重复或已失效，请重新选择。')
    by_piece = {pid: {} for pid in ids}
    for table in ('notches', 'internal_lines', 'fasteners'):
        for key, row in document.get(table, {}).items():
            owner = row.get('piece')
            if owner not in pieces and piece_ids is None:
                raise ValueError(f'工艺记录「{key}」引用的裁片已失效。')
            if owner in by_piece:
                by_piece[owner].setdefault(table, {})[key] = row
    for table in ('grains', 'allowances'):
        if piece_ids is None and document.get(table, {}).keys() - pieces.keys():
            raise ValueError('缝份或布纹引用的裁片已失效。')

    results = []
    for pid in ids:
        piece, rows = pieces[pid], by_piece[pid]
        name = piece.get('name')
        if piece.get('id') != pid or not isinstance(name, str) or not name.strip():
            raise ValueError(f'裁片「{pid}」缺少有效名称或稳定编号。')
        result = dict(id=pid, name=name, paths=[], points=[], labels=[], grain_set=False)
        try:
            _cut(piece, document.get('allowances', {}).get(pid), rows.get('notches', {}), result)
            for key, line in rows.get('internal_lines', {}).items():
                _valid(line, line['name'])
                result['paths'].append(_path('INTERNAL', _sample(line, line['closed']),
                                             line['closed'], key, line['name']))
            grain = document.get('grains', {}).get(pid, {})
            fabric_id = grain.get('fabric')
            if fabric_id is not None:
                fabric = document.get('fabrics', {}).get(fabric_id)
                if not fabric:
                    raise ValueError('布纹所分配的面料已失效，请重新指定。')
                result['fabric_name'] = fabric['name']
            _grain(piece, grain, result)
            _folds(piece, result['paths'])
            _fasteners(piece, rows.get('fasteners', {}), result)
        except (TypeError, IndexError, KeyError, ArithmeticError, AttributeError) as exc:
            raise ValueError(f'裁片「{name}」缺少必要的二维纸样数据，或数据格式无效。{exc}') from exc
        except ValueError as exc:
            raise ValueError(f'裁片「{name}」：{exc}') from exc
        results.append(result)
    return results
