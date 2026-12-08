"""Small, deterministic numeric language for dimensions saved in .blend files."""

import ast
from copy import deepcopy
import math
import operator
from functools import lru_cache


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'需要数值，得到 {value!r}')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('尺寸必须是有限数值')
    return value


_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub,
           ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Mod: operator.mod}
_FUNCS = {'abs': abs, 'min': min, 'max': max, 'sqrt': math.sqrt,
          'sin': math.sin, 'cos': math.cos, 'tan': math.tan, 'atan2': math.atan2,
          'radians': math.radians, 'degrees': math.degrees, 'hypot': math.hypot}
_HORIZONTAL_CALLS = {'px', 'along_x'}
# One outer wrapper can carry the coordinate change of a derived formula.
# The original expression inside still has the ordinary character and AST budgets.
_TRANSFORMS = {'mirror_x': (True, True), 'mirror_y': (True, False),
               'negate_formula': (False, True)}


def _formula_parts(source):
    transform, opening, rest = source.partition('(')
    if opening and rest.endswith(')') and transform in _TRANSFORMS:
        return rest[:-1], transform
    return source, None


@lru_cache(maxsize=1024)
def _tree(source):
    original, transform = _formula_parts(source)
    if len(original) > 512:
        raise ValueError('公式过长')
    try:
        node = ast.parse(original.strip() if transform is not None else original, mode='eval').body
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError(f'公式语法错误：{source}') from exc
    if sum(1 for _ in ast.walk(node)) > 96:
        raise ValueError('公式过于复杂')
    if transform is not None:
        return ast.Call(func=ast.Name(id=transform, ctx=ast.Load()), args=[node], keywords=[])
    return node


def _negate(node):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return node.operand
    return ast.UnaryOp(op=ast.USub(), operand=node)


class _ReflectReferences(ast.NodeTransformer):
    def visit_Call(self, node):
        node = self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in _HORIZONTAL_CALLS:
            return _negate(node)
        return node

    def visit_UnaryOp(self, node):
        node = self.generic_visit(node)
        return _negate(node.operand) if isinstance(node.op, ast.USub) else node


def _wrap_formula(source, reflect_x, invert):
    for op, flags in _TRANSFORMS.items():
        if flags == (reflect_x, invert):
            return f'{op}({source})'
    return source


@lru_cache(maxsize=1024)
def reflect_formula(value, invert=False):
    """Keep dimensions live, negating horizontal chart queries before the result sign."""
    source, transform = _formula_parts(value.strip())
    if transform is not None:
        reflect_x, inverted = _TRANSFORMS[transform]
        return _wrap_formula(source, not reflect_x, inverted != invert)
    tree = _ReflectReferences().visit(deepcopy(_tree(source)))
    reflected = ast.unparse(_negate(tree) if invert else tree)
    try:
        _tree(reflected)
    except ValueError:
        return _wrap_formula(source, True, invert)
    return reflected


def evaluate(value, symbol, geometry_calls=None):
    if not isinstance(value, str):
        return number(value)
    if not value.strip():
        raise ValueError('公式为空')
    geometry_calls = geometry_calls or {}
    tree = _tree(value.strip())
    reflect_x = invert = False
    if (isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name)
            and tree.func.id in _TRANSFORMS and len(tree.args) == 1 and not tree.keywords):
        reflect_x, invert = _TRANSFORMS[tree.func.id]
        tree = tree.args[0]

    def visit(node):
        if isinstance(node, ast.Constant):
            return number(node.value)
        if isinstance(node, ast.Name):
            return math.pi if node.id == 'pi' else symbol(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = visit(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return number(_BINARY[type(node.op)](visit(node.left), visit(node.right)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name in _FUNCS:
                return number(_FUNCS[name](*(visit(a) for a in node.args)))
            if name in geometry_calls:
                args = [a.value if isinstance(a, ast.Constant) and isinstance(a.value, str)
                        else visit(a) for a in node.args]
                result = number(geometry_calls[name](*args))
                return -result if reflect_x and name in _HORIZONTAL_CALLS else result
        raise ValueError(f'不支持的公式项：{ast.unparse(node)}')

    try:
        result = number(visit(tree))
        return -result if invert else result
    except (ArithmeticError, TypeError, RecursionError) as exc:
        raise ValueError(f'公式 {value!r} 无法计算：{exc}') from exc


def parameters(source):
    resolved = {}
    stack = []

    def resolve(name):
        if name in resolved:
            return resolved[name]
        if name not in source:
            raise ValueError(f'尺寸 {name!r} 不存在')
        if name in stack:
            raise ValueError('尺寸循环引用：' + ' → '.join(stack + [name]))
        stack.append(name)
        try:
            resolved[name] = evaluate(source[name], resolve)
        finally:
            stack.pop()
        return resolved[name]

    for name in source:
        if not isinstance(name, str) or not name.isidentifier() or name in {'pi', *_FUNCS}:
            raise ValueError(f'无效尺寸名称：{name!r}')
        resolve(name)
    return resolved
