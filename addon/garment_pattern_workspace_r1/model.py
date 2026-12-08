"""Authoring records and their evaluated contours. Coordinates are in mm."""

from copy import deepcopy
import math

from . import expressions, geometry


def new_piece(id, name, points, edges=None):
    if not isinstance(id, str) or not id.strip():
        raise ValueError('裁片需要稳定的字符串 ID')
    pts = []
    for i, item in enumerate(points):
        point = deepcopy(item) if isinstance(item, dict) else dict(x=item[0], y=item[1])
        point.setdefault('id', f'p{i + 1}')
        pts.append(point)
    outline = []
    for i in range(len(pts)):
        edge = deepcopy(edges[i]) if edges is not None and i < len(edges) else {}
        edge.setdefault('id', f'e{i + 1}')
        edge.setdefault('kind', 'LINE')
        outline.append(edge)
    if edges is not None and len(edges) != len(pts):
        raise ValueError('点和有向边数不相等')
    return dict(id=id, name=str(name), points=pts, edges=outline, anchors=[], layout=[0., 0.])


def _index(items, key):
    for i, item in enumerate(items):
        if item['id'] == key:
            return i
    raise ValueError(f'引用 {key!r} 已失效，请重选')


def _xy(point):
    return point['x'], point['y']


def _shift(pair, dx, dy):
    return [pair[0] + dx, pair[1] + dy]


def resolve_value(piece, params, value):
    """Evaluate a construction operand against the current construction stage."""
    def param(key):
        if key not in params:
            raise ValueError(f'未知尺寸 {key!r}')
        return params[key]

    def point(key):
        return piece['points'][_index(piece['points'], key)]

    def edge(key):
        return _index(piece['edges'], key)

    def along(key, distance, axis):
        i = edge(key)
        return geometry.point_at(piece, i, geometry.edge_parameter_at_distance(piece, i, distance))[axis]

    return expressions.evaluate(value, param, {
        'px':lambda k:point(k)['x'], 'py':lambda k:point(k)['y'],
        'edge_length':lambda k:geometry.edge_length(piece,edge(k)),
        'along_x':lambda k,d:along(k,d,0), 'along_y':lambda k,d:along(k,d,1)})


def _base(source, params):
    piece = deepcopy(source)
    piece.pop('operations', None)
    pts, edges = piece['points'], piece['edges']
    if len(pts) < 3 or len(pts) != len(edges):
        raise ValueError('闭合净样至少有三个点，且边与点一一对应')
    for records in (pts, edges):
        if len({r.get('id') for r in records}) != len(records):
            raise ValueError('同片存在重复点或边 ID')
    finished, stack = set(), []

    def param(key):
        if key not in params:
            raise ValueError(f'未知尺寸 {key!r}')
        return params[key]

    def point_coord(key, axis):
        idx = _index(pts, key)
        return resolve('point', idx, axis)

    def edge_index(key):
        idx = _index(edges, key)
        for j in (idx, (idx + 1) % len(pts)):
            for axis in ('x', 'y'):
                resolve('point', j, axis)
        resolve('edge', idx, '')
        return idx

    def along(key, distance, axis):
        i = edge_index(key)
        t = geometry.edge_parameter_at_distance(piece, i, distance)
        return geometry.point_at(piece, i, t)[axis]

    funcs = {'px': lambda key: point_coord(key, 'x'), 'py': lambda key: point_coord(key, 'y'),
             'edge_length': lambda key: geometry.edge_length(piece, edge_index(key)),
             'along_x': lambda key, d: along(key, d, 0), 'along_y': lambda key, d: along(key, d, 1)}

    def resolve(kind, index, axis):
        record = pts[index] if kind == 'point' else edges[index]
        tag = (kind, index, axis)
        if tag not in finished:
            if tag in stack:
                raise ValueError(f'循环几何引用 {record["id"]}.{axis}')
            stack.append(tag)
            try:
                if kind == 'point':
                    form = record.get('formula', {})
                    raw = form.get(axis, record[axis])
                    if isinstance(raw, str):
                        record.setdefault('formula', {})[axis] = raw
                    offset = record.get('offset', [0., 0.])
                    record[axis] = expressions.evaluate(raw, param, funcs) + expressions.number(offset[0 if axis == 'x' else 1])
                else:
                    for k in ('c1', 'c2', 'center'):
                        if k in record:
                            record[k] = [expressions.evaluate(v, param, funcs) for v in record[k]]
                            if k in ('c1', 'c2'):
                                end = index if k == 'c1' else (index+1) % len(pts)
                                record[k] = _shift(record[k], *pts[end].get('offset', (0, 0)))
                    if 'sweep' in record:
                        record['sweep'] = expressions.evaluate(record['sweep'], param, funcs)
                        j = (index + 1) % len(pts)
                        if any(pts[k].get('offset', [0, 0]) != [0, 0] for k in (index, j)) or 'center' not in record:
                            a = [resolve('point', index, axis) for axis in ('x','y')]
                            b = [resolve('point', j, axis) for axis in ('x','y')]
                            record.update(geometry.arc_from_endpoints(a, b, record['sweep']))
            finally:
                stack.pop()
            finished.add(tag)
        return record[axis] if axis else None

    for i in range(len(pts)):
        resolve('point', i, 'x')
        resolve('point', i, 'y')
        resolve('edge', i, '')
    piece['layout'] = [expressions.number(v) for v in piece.get('layout', (0, 0))]
    if len(piece['layout']) != 2:
        raise ValueError('二维桌面位置需两个坐标')
    return piece


def _move(piece, point_indices, dx, dy):
    pts = piece['points']
    for i in point_indices:
        p = pts[i]
        p['x'], p['y'] = _shift(_xy(p), dx, dy)
        p['offset'] = _shift(p.get('offset', [0., 0.]), dx, dy)
    for i, e in enumerate(piece['edges']):
        j = (i + 1) % len(pts)
        if i not in point_indices and j not in point_indices:
            continue
        if e['kind'] == 'CUBIC':
            if i in point_indices:
                e['c1'] = _shift(e['c1'], dx, dy)
            if j in point_indices:
                e['c2'] = _shift(e['c2'], dx, dy)
        elif e['kind'] == 'ARC':
            e.update(geometry.arc_from_endpoints(_xy(pts[i]), _xy(pts[j]), e['sweep']))


def _linear_handles(a, b):
    return [[(1-t)*a[0]+t*b[0], (1-t)*a[1]+t*b[1]] for t in (1/3, 2/3)]


def _set_edge(piece, index, values, resolve):
    edge = piece['edges'][index]
    kind = values.get('kind', edge['kind'])
    a = _xy(piece['points'][index])
    b = _xy(piece['points'][(index+1) % len(piece['points'])])
    updated = {k:v for k,v in edge.items() if k not in {'kind','c1','c2','center','sweep'}}
    updated['kind'] = kind
    if kind == 'CUBIC':
        straight = _linear_handles(a, b)
        for j, key in enumerate(('c1', 'c2')):
            handle = values.get(key, edge.get(key, straight[j]))
            updated[key] = [resolve(x) for x in handle]
    elif kind == 'ARC':
        sweep = resolve(values.get('sweep', edge.get('sweep', math.pi / 2)))
        updated.update(geometry.arc_from_endpoints(a, b, sweep))
    elif kind != 'LINE':
        raise ValueError(f'未知边类型 {kind!r}')
    piece['edges'][index] = updated


def _drop_point(piece, index, merging):
    pts, edges = piece['points'], piece['edges']
    if len(pts) <= 3:
        raise ValueError('删除后少于三个点')
    prev = (index - 1) % len(pts)
    affected = {edges[index]['id'], edges[prev]['id']}
    if any(a['edge'] in affected for a in piece.get('anchors', [])):
        raise ValueError(f'边 {sorted(affected)} 存在沿弧定位，请先明确重绑')
    if merging and math.dist(_xy(pts[prev]), _xy(pts[index])) > 1e-6:
        raise ValueError('仅可合并相邻的重合点')
    edges[prev] = (deepcopy(edges[index]) if merging else {'kind':'LINE','id':edges[prev]['id']})
    del pts[index], edges[index]


def _tangent(piece, i, mode):
    p = piece['points'][i]
    if mode not in ('CORNER', 'SMOOTH', 'FOLLOW_IN', 'FOLLOW_OUT'):
        raise ValueError(f'不支持的切向模式 {mode!r}')
    p['mode'] = mode
    if mode != 'SMOOTH':
        return
    pts = piece['points']; n = len(pts)
    a, b = _xy(pts[(i-1)%n]), _xy(pts[(i+1)%n]); x,y = _xy(p)
    length = math.dist(a,b)
    if length < 1e-9:
        raise ValueError(f'点 {p["id"]} 的两邻点重合，无法确定公切线')
    tx,ty=(b[0]-a[0])/length,(b[1]-a[1])/length
    for j, key, neighbor, sign in (((i-1)%n,'c2',a,-1),(i,'c1',b,1)):
        _set_edge(piece,j,{'kind':'CUBIC'},expressions.number)
        d = math.dist((x,y), neighbor)/3
        piece['edges'][j][key] = [x+sign*tx*d,y+sign*ty*d]


def enforce_tangencies(piece):
    """Keep the selected reference edge intact and steer only the opposite handle."""
    points = piece['points']
    for i, point in enumerate(points):
        mode = point.get('mode')
        if mode not in ('FOLLOW_IN', 'FOLLOW_OUT'):
            continue
        incoming = (i - 1) % len(points)
        follows_in = mode == 'FOLLOW_IN'
        reference, target = (incoming, i) if follows_in else (i, incoming)
        edge = piece['edges'][target]
        if edge['kind'] == 'ARC':
            raise ValueError(f'边 {edge["id"]} 是定形圆弧。请选择另一侧跟随或先将该边转为自由曲线')
        tangent = geometry._curve(piece, reference).velocity(1.0 if follows_in else 0.0)
        magnitude = math.hypot(*tangent)
        if magnitude <= 1e-9:
            # A cubic with a collapsed first handle can still have a well-defined
            # limiting tangent, taken from its next distinct control point.
            ref = geometry._curve(piece, reference)
            if ref.kind == 'CUBIC':
                controls = reversed(ref.control[:-1]) if follows_in else iter(ref.control[1:])
                x, y = _xy(point)
                for a, b in controls:
                    tangent = (x - a, y - b) if follows_in else (a - x, b - y)
                    magnitude = math.hypot(*tangent)
                    if magnitude > 1e-9:
                        break
        if magnitude <= 1e-9:
            raise ValueError(f'点 {point["id"]} 的参考边没有可用切向')
        if edge['kind'] == 'LINE':
            _set_edge(piece, target, {'kind': 'CUBIC'}, expressions.number)
        edge = piece['edges'][target]
        key = 'c1' if follows_in else 'c2'
        x, y = _xy(point)
        length = math.dist((x, y), edge[key])
        if length <= 1e-9:
            other = points[(i + (1 if follows_in else -1)) % len(points)]
            length = math.dist((x, y), _xy(other)) / 3.0
        ratio = (length if follows_in else -length) / magnitude
        edge[key] = [x + tangent[0] * ratio, y + tangent[1] * ratio]


def apply_action(piece, act, resolve):
    op = act['op']; pts, edges = piece['points'], piece['edges']
    if op == 'dart_record':
        rows = piece.setdefault('darts', {})
        if act['record'] is None:
            rows.pop(act['dart_id'], None)
        else:
            rows[act['dart_id']] = deepcopy(act['record'])
        return piece
    if op == 'dart_transfer':
        from . import dart_transfer
        return dart_transfer.transfer(piece, piece['darts'][act['dart_id']], act['transfer'])[0]
    if op == 'translate_layout':
        piece['layout'] = _shift(piece['layout'], resolve(act['dx']), resolve(act['dy']))
    elif op in ('move_point','clear_offset','move_edge'):
        if op == 'move_edge':
            i = _index(edges,act['edge']); indices = {i,(i+1)%len(pts)}
        else:
            i = _index(pts,act['point']); indices = {i}
        if op == 'clear_offset':
            dx,dy=pts[i].get('offset',(0,0)); dx,dy=-dx,-dy
        else:
            dx,dy=resolve(act['dx']),resolve(act['dy'])
        _move(piece,indices,dx,dy)
    elif op == 'set_edge':
        i = _index(edges, act['edge'])
        if act['values'].get('kind') == 'LINE' and (
                pts[i].get('mode') == 'FOLLOW_IN' or pts[(i + 1) % len(pts)].get('mode') == 'FOLLOW_OUT'):
            raise ValueError(f'边 {act["edge"]} 正在跟随相邻边切向，请先在连接点选择角点解除约束')
        _set_edge(piece, i, act['values'], resolve)
    elif op == 'set_formula':
        i = _index(pts, act['point'])
        axis = act['axis']
        if axis not in ('x', 'y'):
            raise ValueError('轴须为 x 或 y')
        offset = list(pts[i].get('offset', [0., 0.]))
        expression = act['expr']
        calculated = resolve(expression if expression != '' else act['value'])
        change = calculated + offset[0 if axis == 'x' else 1] - pts[i][axis]
        _move(piece, {i}, change if axis == 'x' else 0., change if axis == 'y' else 0.)
        pts[i]['offset'] = offset
        if isinstance(expression, str) and expression.strip():
            pts[i].setdefault('formula', {})[axis] = expression
        else:
            pts[i].get('formula', {}).pop(axis, None)
    elif op == 'split_edge':
        return geometry.split_edge(piece,_index(edges,act['edge']),resolve(act['distance']),act.get('point_id'),act.get('edge_id'))
    elif op == 'fillet':
        return geometry.apply_fillet(piece,_index(pts,act['vertex']),resolve(act['radius']),act.get('choice',0))
    elif op in ('remove_point','merge_points'):
        _drop_point(piece,_index(pts,act['point']),op=='merge_points')
    elif op == 'tangent':
        _tangent(piece,_index(pts,act['vertex']),act['mode'])
    else:
        raise ValueError(f'未知编辑动作 {op!r}')
    return piece


def resolve_piece(source, params, *, with_pleat_maps=False):
    try:
        piece = _base(source, params)
        enforce_tangencies(piece)
        for act in source.get('operations', []):
            piece = apply_action(piece, act, lambda value: resolve_value(piece, params, value))
            enforce_tangencies(piece)
        geometry.validate(piece)
        if piece.get('darts'):
            from . import dart_geometry
            dart_geometry.resolve_all(piece)
        maps = []
        if piece.get('pleats'):
            from . import pleat_geometry
            piece, maps = pleat_geometry.apply(piece, piece['pleats'], return_maps=True)
        return (piece, maps) if with_pleat_maps else piece
    except geometry.GeometryError as exc:
        raise geometry.GeometryError(f'裁片 {source.get("id", "?")}：{exc}',
                                     edge_ids=exc.edge_ids, point_ids=exc.point_ids) from exc
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError) as exc:
        raise ValueError(f'裁片 {source.get("id", "?")}：{exc}') from exc
