"""Resolve internal-line placement using the paper canvas snapping rules."""

from dataclasses import dataclass, replace
from itertools import chain

from . import geometry, internal_lines, snapping, workspace


@dataclass(frozen=True)
class Aim:
    xy: tuple
    target: snapping.Target | None = None
    alignment: snapping.Target | None = None
    reference: snapping.Target | None = None


@dataclass(frozen=True)
class Translation:
    delta: tuple
    aim: Aim


@dataclass(frozen=True)
class _Query:
    sources: '_Sources'
    point: tuple
    paper: tuple
    radius: float
    layout: tuple
    references: '_References'

    def at(self, point):
        return replace(self, point=point, paper=snapping.add(point, self.layout))


class _References:
    def __init__(self, document, outlines):
        self.index = snapping.Index()
        self.owners = {}
        for mark in outlines.points.values():
            piece_id, point_id = mark.key
            source = ('outline', piece_id)
            self.owners[source] = piece_id
            self.index.insert(snapping.Target(mark.point, 'POINT', (source, point_id)))
        for line in document['internal_lines'].values():
            piece_id = line['piece']
            if not line['valid']:
                continue
            source = ('line', line['id'])
            self.owners[source] = piece_id
            offset = document['pieces'][piece_id]['layout']
            for mark in line['points']:
                paper = snapping.add((mark['x'], mark['y']), offset)
                self.index.insert(snapping.Target(paper, 'POINT', (source, mark['id'])))

    def visible(self, context):
        seen = {}

        def test(source):
            piece_id = self.owners[source]
            if piece_id not in seen:
                seen[piece_id] = workspace.is_visible(context, piece_id, '2D')
            return seen[piece_id]

        return test


class _Sources:
    def __init__(self, document, shape, piece_id):
        from .canvas import Shape

        self.index = snapping.Index()
        self.geometry = {}
        self._insert(('outline', piece_id), shape)
        for line in document['internal_lines'].values():
            if line['piece'] == piece_id and line['valid']:
                self._insert(('line', line['id']), Shape(dict(line, layout=(0., 0.)), fill=False))

    def _insert(self, source, shape):
        self.geometry[source] = shape.piece
        layout = shape.piece['layout']
        for record in shape.snap_records():
            if isinstance(record, snapping.Span):
                a, b = (snapping.subtract(xy, layout) for xy in (record.start, record.end))
                self.index.insert(snapping.Span(source, record.edge, a, b, record.t0, record.t1, record.linear))
            else:
                point = snapping.subtract(record.point, layout)
                self.index.insert(snapping.Target(point, record.kind, (source, record.key[1])))

    def evaluate(self, source, edge, parameter):
        return geometry.point_at(self.geometry[source], edge, parameter)


_scenes = {}


def clear():
    """Drop cached geometry when a project closes or is replaced."""
    _scenes.clear()


def _input(context, pixel, piece_id):
    from . import canvas

    region, view = context.region, context.region_data
    if (not piece_id or workspace.role(context) != '2D' or region is None or region.type != 'WINDOW'
            or view is None or not workspace.is_visible(context, piece_id, '2D')
            or workspace.is_locked(context, piece_id, '2D')):
        return None
    paper = canvas._paper(region, view, pixel)
    if paper is None:
        return None
    document, shapes, outlines = canvas._cached(context)
    shape = shapes.get(piece_id)
    if shape is None:
        return None
    token = context.scene.session_uid
    cached = _scenes.get(token)
    if cached is None or cached[0] is not document:
        cached = _scenes[token] = document, {}, _References(document, outlines)
    sources = cached[1].get(piece_id)
    if sources is None:
        sources = cached[1][piece_id] = _Sources(document, shape, piece_id)
    layout = tuple(shape.piece['layout'])
    return _Query(sources, snapping.subtract(paper, layout), paper,
                  canvas._pick_radius(region, view, pixel, paper), layout, cached[2])


def _draft_points(knots, exclude_knot=None):
    return {('draft', index): snapping.Target(knot.point, 'POINT', ('draft', index))
            for index, knot in enumerate(knots) if index != exclude_knot}


def _local_mark(record, layout):
    return snapping.Target(snapping.subtract(record.point, layout), 'POINT', record.key)


def _reference(query, draft_points, key, visible, accept):
    if key in draft_points:
        return draft_points[key]
    target = query.references.index.points.get(key)
    return (_local_mark(target, query.layout) if target is not None and visible(key[0])
            and (accept is None or accept(target)) else None)


def _exclude(sources, identifier, point_id):
    if not identifier:
        return None
    source = ('line', identifier)
    record = sources.geometry.get(source)

    def other_line(mark):
        return (mark.piece if isinstance(mark, snapping.Span) else mark.key[0]) != source

    index = next((i for i, point in enumerate(record['points']) if point['id'] == point_id), None) if record else None
    if index is None:
        return other_line
    edge_indices = {i for i in (index - 1, index) if 0 <= i < len(record['edges'])}
    if index == 0 and record['closed']:
        edge_indices.add(len(record['edges']) - 1)
    edges = {record['edges'][i]['id'] for i in edge_indices}

    def accept(mark):
        if isinstance(mark, snapping.Span):
            return mark.piece != source or mark.edge not in edge_indices
        return mark.key[0] != source or mark.key[1] not in (edges if mark.kind == 'MID' else {point_id})

    return accept


def _guide_rank(point, target):
    guide = target.guides[0]
    return snapping.distance(point, target.point), snapping.distance(point, guide.origin.point), repr(guide.origin.key)


def _guides(query, radius, origin, explicit, visible, accept, force, draft_points):
    point = query.point
    direct = []
    if origin is not None:
        direct = query.sources.index.alignments(point, radius, lambda _: True, reference=origin, force=force)
    if force or explicit:
        return sorted(direct, key=lambda target: _guide_rank(point, target))[:1]

    per_axis = {option.guides[0].axis: option for option in direct}
    for axis in ('H', 'V'):
        minimum_run = max(radius * .34, 1e-7)
        best = per_axis.get(axis)
        best_rank = _guide_rank(point, best) if best is not None else None
        saved = (_local_mark(mark, query.layout) for mark in query.references.index._by_axis(axis, query.paper, radius)
                 if visible(mark.key[0]) and (accept is None or accept(mark)))
        for local in chain(saved, draft_points.values()):
            projected = snapping._projection(point, local, axis)
            if snapping.distance(projected, point) > radius or snapping.distance(projected, local.point) < minimum_run:
                continue
            target = snapping._alignment(projected, (snapping.Guide(axis, local),))
            rank = _guide_rank(point, target)
            if best_rank is None or rank < best_rank:
                best, best_rank = target, rank
        if best is not None:
            per_axis[axis] = best
    return sorted(per_axis.values(), key=lambda target: _guide_rank(point, target))


def _preferred(query, options):
    if not options:
        return None
    first = options[0]
    if first.guides[0].axis not in {'H', 'V'}:
        return first
    other = next((target for target in options[1:] if target.guides[0].axis in {'H', 'V'}), None)
    if other is None:
        return first
    guides = first.guides + other.guides
    joint = snapping._intersection(*guides)
    minimum_run = max(query.radius * .6 * .34, 1e-7)
    return snapping._alignment(joint, guides) if all(
        snapping.distance(joint, guide.origin.point) >= minimum_run for guide in guides) else first


def _on_axis(xy, guide):
    return snapping.distance(xy, snapping._projection(xy, guide.origin, guide.axis)) <= 1e-6


def _edge_guide(query, target, options):
    source, edge = target.key
    curve = geometry._curve(query.sources.geometry[source], edge)
    guides = tuple(item.guides[0] for item in options)
    matches = []
    for guide in guides:
        roots = internal_lines._projection_roots(curve, guide.origin.point, snapping._AXES[guide.axis])
        points = (target.point,) if roots is None else (curve.point(parameter) for parameter in roots)
        for point in points:
            gap = snapping.distance(point, query.point)
            if gap <= query.radius and _on_axis(point, guide):
                related = tuple(item for item in guides if _on_axis(point, item))
                matches.append((-len(related), gap, point, related))
    if not matches:
        return None
    _, _, point, related = min(matches, key=lambda match: match[:3])
    return replace(target, point=point), snapping._alignment(point, related)


def _aim(context, query, knots, reference, no_snap, force, origin, exclude_line, exclude_point, exclude_knot):
    sources, point, radius = query.sources, query.point, query.radius
    draft_points = _draft_points(knots, exclude_knot)
    visible = query.references.visible(context)
    accept = _exclude(sources, exclude_line, exclude_point)
    fixed = _reference(query, draft_points, reference, visible, accept)
    if no_snap:
        return Aim(point, reference=fixed)
    previous = draft_points.get(('draft', len(knots) - 1))
    fallback = snapping.Target(origin, 'POINT', ('origin', 0)) if origin is not None and force else None
    origin = fixed or fallback or previous
    targets = sources.index.candidates(point, radius, sources.evaluate, lambda _: True, accept=accept)
    for (_, index), mark in draft_points.items():
        if index == len(knots) - 1 or snapping.distance(point, mark.point) > radius:
            continue
        if index == 0 and len(knots) >= 3 and exclude_knot is None:
            targets.append(snapping.Target(mark.point, 'CLOSE', mark.key))
        else:
            targets.append(mark)

    options = _guides(query, radius * .6, origin, fixed is not None, visible, accept, force, draft_points)
    guide = _preferred(query, options)
    if guide is not None and guide.guides[0].axis not in {'H', 'V'}:
        options = [guide]
    joined = {}
    if guide is not None:
        if force:
            for target in targets:
                if target.kind == 'EDGE' and (fit := _edge_guide(query, target, options)) is not None:
                    joined[target.key] = fit
            axis_guide = guide.guides[0]
            targets = [target for target in targets if target.kind == 'CLOSE' or _on_axis(target.point, axis_guide)
                       or target.kind == 'EDGE' and target.key in joined]
    if guide is not None:
        targets.append(guide)
    target = next(iter(snapping.sort_targets(targets, point)), None)
    if target is None:
        return Aim(point, reference=fixed)
    if target.kind == 'EDGE' and options:
        fit = joined.get(target.key) if force else _edge_guide(query, target, options)
        if fit is not None:
            target, alignment = fit
            return Aim(target.point, target, alignment, fixed)
    exact = query.at(target.point)
    alignment = target if target.kind == 'ALIGN' else _preferred(
        exact, _guides(exact, 1e-6, origin, fixed is not None, visible, accept, False, draft_points))
    return Aim(target.point, target, alignment, fixed)


def aim(context, pixel, piece_id, *, knots=(), reference=None, no_snap=False, force=False,
        offset=(0., 0.), operation_xy=None, origin=None, exclude_line=None, exclude_point=None, exclude_knot=None):
    """Return the same local-millimetre point for drawing feedback and for placement."""
    query = _input(context, pixel, piece_id)
    if query is None:
        return None
    point = snapping.add(query.point, offset) if operation_xy is None else tuple(operation_xy)
    return _aim(context, query.at(point), knots, reference, no_snap, force, origin,
                exclude_line, exclude_point, exclude_knot)


def translate(context, pixel, piece_id, *, grabbed, points, exclude_line=None,
              reference=None, no_snap=False, force=False):
    """Apply one common delta from an actual grab point or an eligible line vertex."""
    query = _input(context, pixel, piece_id)
    if query is None:
        return None
    raw = snapping.subtract(query.point, grabbed)
    anchors = tuple(points) or (grabbed,)
    first = snapping.add(anchors[0], raw)
    initial = _aim(context, query.at(first), (), reference, no_snap, force, anchors[0], exclude_line, None, None)
    if no_snap:
        return Translation(raw, initial)
    choices = [(first, initial)]
    for point in anchors[1:]:
        desired = snapping.add(point, raw)
        result = _aim(context, query.at(desired), (), reference, False, force, point, exclude_line, None, None)
        choices.append((desired, result))
    best = min((pair for pair in choices if pair[1].target is not None),
               key=lambda pair: (snapping.distance(pair[0], pair[1].xy), snapping.PRIORITY[pair[1].target.kind]),
               default=None)
    if best is None:
        return Translation(raw, initial)
    wanted, result = best
    return Translation(snapping.add(raw, snapping.subtract(result.xy, wanted)), result)


def pin(context, pixel, piece_id, *, knots=(), reference=None):
    """Toggle a fixed point, including a visible outline vertex on another piece."""
    query = _input(context, pixel, piece_id)
    if query is None:
        return None
    point, radius = query.point, query.radius
    visible = query.references.visible(context)
    nearby = (_local_mark(record, query.layout) for record in query.references.index.near(query.paper, radius)
              if visible(record.key[0]))

    def rank(target):
        source = target.key[0]
        foreign = isinstance(source, tuple) and query.references.owners[source] != piece_id
        return snapping.distance(target.point, point), foreign, repr(target.key)

    options = (target for target in (*_draft_points(knots).values(), *nearby)
               if snapping.distance(target.point, point) <= radius)
    selected = min(options, key=rank, default=None)
    return selected.key if selected is not None and selected.key != reference else None
