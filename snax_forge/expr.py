"""Values: an int, or a small integer expression over names.

Shared by SNAX-BRM and SNAX-DFG. A value is a plain int or a string expression: names, ints,
``+ - * //``, ``>>`` (a right shift by a value), parentheses, ``max(a, b)``, ``min(a, b)``, ``width(t)`` (a dtype's bits) and,
in tasklet code, a value cast ``int8(x)`` ... ``uint64(x)`` wrapping as NumPy's ``astype``.
Expressions are parsed with ``ast`` and walked, never passed to ``eval``. The arithmetic works
on Python ints, NumPy integer scalars and arrays (``max``, ``min`` elementwise), so the
reference executor can evaluate a subset for a whole map nest at once. What binds the names (a
BRM's params, a graph's symbols and map variables) is the caller's.

Entry points: ``check``, ``names``, ``is_name``, ``constant``, ``evaluate``, ``bounds`` (its
range of values) and ``outside`` on one expression; ``canonical``, the stored form (an int, or the text ``ast.unparse`` writes), so
rewritten and hand-written files diff cleanly; ``substitute``; ``linear``, an affine value's
constant and per-variable coefficients; and, on tasklet code, ``statements``,
``canonical_code``, ``rename_code``, ``check_code``, ``strip_casts`` and ``unify``, a match
against a code whose slots stand for an int constant or a scalar argument, ``+``, ``*``, ``max``
and ``min`` commuting.
"""

from __future__ import annotations

import ast
import copy
import functools
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import numpy as np

Value = int | str

_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.RShift: lambda a, b: a >> b,  # NB (D220): by a value; a floor, as // by its power of two
}
# the grammar's calls, two arguments each, elementwise on index arrays
CALLS = {"max": np.maximum, "min": np.minimum}
# and its one-argument call on a dtype's name: its bits
DTYPE_CALLS = {"width"}
# and the value casts, one argument each, as NumPy's astype (wrapping)
CASTS = ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64")


class ExprError(ValueError):
    """A value that is not an int or a valid expression."""


def _parse(expr: str) -> ast.expr:
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise ExprError(f"cannot parse {expr!r}") from e
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            _check_call(node, expr)
            continue
        ok = isinstance(node, (ast.Expression, ast.Name, ast.Load, ast.BinOp, ast.UnaryOp))
        ok = ok or type(node) in _BINOPS or isinstance(node, ast.USub)
        ok = ok or (isinstance(node, ast.Constant) and type(node.value) is int)
        if not ok:
            raise ExprError(f"{expr!r}: {type(node).__name__} is not allowed")
    return tree.body


@functools.lru_cache(maxsize=8192)
def _parsed(expr: str) -> ast.expr:
    """``_parse``'s tree, one per string, shared: only for the callers that never change it
    (``check``, ``names``, ``is_name``, ``evaluate``, ``canonical``); a caller that rewrites a
    tree (``substitute``) parses its own."""
    return _parse(expr)


def _check_call(node: ast.Call, expr: str) -> None:
    """``max(a, b)``, ``min(a, b)``, ``width(name)`` or a cast ``int32(x)``; any other call is
    an error."""
    fn = node.func.id if isinstance(node.func, ast.Name) else None
    if fn in CASTS:
        if len(node.args) != 1 or node.keywords:
            raise ExprError(f"{expr!r}: the cast {fn} takes exactly one argument")
        return
    if fn in DTYPE_CALLS:
        if len(node.args) != 1 or node.keywords or not isinstance(node.args[0], ast.Name):
            raise ExprError(f"{expr!r}: {fn} takes exactly one argument, a name")
        return
    if fn not in CALLS:
        raise ExprError(f"{expr!r}: call {ast.unparse(node)!r} is not allowed (only max, min, "
                        "width and the integer casts)")  # fmt: skip
    if len(node.args) != 2 or node.keywords:
        raise ExprError(f"{expr!r}: {fn} takes exactly two arguments")


def _names(tree: ast.AST) -> set[str]:
    """The names in ``tree``, not counting a call's function (``max``)."""
    funcs = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in funcs}


def check(v: Any, what: str) -> None:
    """``v`` is an int or a string that parses as an expression."""
    if type(v) is int:
        return
    if not isinstance(v, str):
        raise ExprError(f"{what}: must be an int or an expression string, got {v!r}")
    try:
        _parsed(v)
    except ExprError as e:
        raise ExprError(f"{what}: {e}") from None


@functools.lru_cache(maxsize=8192)
def _names_of(expr: str) -> frozenset[str]:
    """``_names`` of ``expr``'s shared tree, once per string: the executor asks per beat."""
    return frozenset(_names(_parsed(expr)))


def names(v: Value) -> set[str]:
    """The names ``v`` refers to (none for an int)."""
    if type(v) is int:
        return set()
    return set(_names_of(v))


def ordered_names(v: Value) -> list[str]:
    """The names ``v`` refers to, each once, in the order they first appear in its text."""
    if type(v) is int:
        return []
    out: list[str] = []

    def walk(node: ast.expr) -> None:
        if isinstance(node, ast.Name):
            out.append(node.id)
        elif isinstance(node, ast.BinOp):
            walk(node.left)
            walk(node.right)
        elif isinstance(node, ast.UnaryOp):
            walk(node.operand)
        elif isinstance(node, ast.Call):
            for a in node.args:
                walk(a)

    walk(_parsed(v))
    return list(dict.fromkeys(out))


def occurrences(v: Value, name: str) -> int:
    """How many times ``v`` reads ``name``."""
    if type(v) is int:
        return 0
    funcs = {id(n.func) for n in ast.walk(_parsed(v)) if isinstance(n, ast.Call)}
    return sum(1 for n in ast.walk(_parsed(v))
               if isinstance(n, ast.Name) and n.id == name and id(n) not in funcs)  # fmt: skip


def outside(v: Any, allowed: Iterable[str], what: str) -> list[str]:
    """``check`` of ``v``, then the names it uses that are not ``allowed``, sorted."""
    check(v, what)
    return sorted(names(v) - set(allowed))


def is_name(v: Value) -> bool:
    """``v`` is a bare name."""
    return isinstance(v, str) and isinstance(_parsed(v), ast.Name)


def constant(v: Value) -> int | None:
    """The value of ``v`` if it refers to no name, else None."""
    return evaluate(v, {}) if not names(v) else None


def _is_int(x: Any) -> bool:
    if type(x) is int or isinstance(x, np.integer):
        return True
    return isinstance(x, np.ndarray) and x.dtype.kind in "iu"


def _width(x: Any, v: Value) -> int:
    """``width(t)``: the bits of dtype ``t``, a NumPy name (``"int64"``: 64)."""
    if isinstance(x, str):
        try:
            return np.dtype(x).itemsize * 8
        except TypeError:
            pass
    raise ExprError(f"{v!r}: width of {x!r}, which is not a dtype's name")


def evaluate(v: Value, env: Mapping[str, Any]) -> Any:
    """``v`` with its names taken from ``env`` (ints or NumPy integer arrays; a dtype's name for
    ``width``'s argument)."""
    if type(v) is int:
        return v

    def walk(node: ast.expr) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ExprError(f"{v!r}: no value for {node.id!r}")
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            return -_int(walk(node.operand))
        if isinstance(node, ast.Call) and node.func.id in DTYPE_CALLS:
            return _width(walk(node.args[0]), v)
        if isinstance(node, ast.Call) and node.func.id in CASTS:
            return np.asarray(_int(walk(node.args[0]))).astype(node.func.id)[()]
        if isinstance(node, ast.Call):
            a, b = (_int(walk(x)) for x in node.args)
            r = CALLS[node.func.id](a, b)
            return int(r) if type(a) is int and type(b) is int else r
        return _BINOPS[type(node.op)](_int(walk(node.left)), _int(walk(node.right)))

    def _int(x: Any) -> Any:
        if not _is_int(x):
            raise ExprError(f"{v!r}: arithmetic on non-int {x!r}")
        return x

    return walk(_parsed(v))


def _shift_bounds(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    """The range of ``x >> y`` for x in ``a`` and y in ``b``: monotone in each, a floor."""
    inf = float("inf")
    if b[0] < 0:
        return -inf, inf  # a negative shift raises at run time

    def sh(x: float, y: float) -> float:
        if x in (inf, -inf):
            return x
        if y == inf:
            return 0 if x >= 0 else -1
        return int(x) >> int(y)

    corners = [sh(x, y) for x in a for y in b]
    return min(corners), max(corners)


def bounds(v: Value, ranges: Mapping[str, tuple[int, int]]) -> tuple[float, float]:
    """The smallest and largest value of ``v`` when each name lies in its ``ranges`` entry
    (both ends included), a name without one unbounded (``-inf``, ``inf``). Exact for one use
    of each name; a cast keeps its argument's range when every value fits, else gives its
    dtype's."""
    inf = float("inf")
    if type(v) is int:
        return v, v

    def mul(x: float, y: float) -> float:
        return 0 if x == 0 or y == 0 else x * y  # an unbounded value times 0 is 0

    def div(x: float, y: float) -> float:
        return x // y if abs(x) != inf else x * (1 if y > 0 else -1)

    def walk(node: ast.expr) -> tuple[float, float]:
        if isinstance(node, ast.Constant):
            return node.value, node.value
        if isinstance(node, ast.Name):
            return ranges.get(node.id, (-inf, inf))
        if isinstance(node, ast.UnaryOp):
            lo, hi = walk(node.operand)
            return -hi, -lo
        if isinstance(node, ast.Call) and node.func.id in CASTS:
            (lo, hi), info = walk(node.args[0]), np.iinfo(node.func.id)
            return (lo, hi) if info.min <= lo and hi <= info.max else (int(info.min), int(info.max))
        if isinstance(node, ast.Call) and node.func.id in CALLS:
            (a0, a1), (b0, b1) = (walk(x) for x in node.args)
            pick = max if node.func.id == "max" else min
            return pick(a0, b0), pick(a1, b1)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            (a0, a1), (b0, b1) = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                return a0 + b0, a1 + b1
            if isinstance(node.op, ast.Sub):
                return a0 - b1, a1 - b0
            if isinstance(node.op, ast.RShift):
                return _shift_bounds((a0, a1), (b0, b1))
            if isinstance(node.op, ast.FloorDiv) and (b0 <= 0 <= b1 or inf in (-b0, b1)):
                return -inf, inf  # a divisor that may be 0, or is unbounded
            f = mul if isinstance(node.op, ast.Mult) else div
            corners = [f(x, y) for x in (a0, a1) for y in (b0, b1)]  # monotone in each
            return min(corners), max(corners)
        raise ExprError(f"{v!r}: no range for {ast.unparse(node)!r}")

    return walk(_parse(v))


# =============================================================================
# Stored form, substitution, affine parts
# =============================================================================


def canonical(v: Value) -> Value:
    """The stored form of ``v``: an int if it has no names, else ``ast.unparse``'s text."""
    return v if type(v) is int else _canonical(v)


@functools.lru_cache(maxsize=16384)
def _canonical(v: str) -> Value:
    if not _names_of(v):
        return int(evaluate(v, {}))
    return ast.unparse(_parsed(v))


def substitute(v: Value, values: Mapping[str, Value]) -> Value:
    """``v`` with every name in ``values`` replaced by its value, in canonical form."""
    if type(v) is int:
        return v
    trees = {k: ast.Constant(x) if type(x) is int else _parse(x) for k, x in values.items()}

    class Swap(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            return copy.deepcopy(trees[node.id]) if node.id in trees else node

        def visit_Call(self, node: ast.Call) -> ast.expr:  # the arguments, never ``max``
            node.args = [self.visit(a) for a in node.args]
            return node

    return canonical(ast.unparse(Swap().visit(_parse(v))))


def linear(v: Value, variables: Iterable[str]) -> tuple[Value, dict[str, int]]:
    """``v`` as ``const + sum(coeff[x] * x)`` over ``variables``.

    ``const`` is a canonical value that uses none of the variables; every
    coefficient is an int, one per variable in the given order (0 if it does
    not occur). Raises ExprError if ``v`` is not affine in the variables: a
    product of two variables, a variable times a name that is not one of them,
    or a variable under ``//``; and on any ``max`` or ``min``.
    """
    order = list(variables)
    var = set(order)
    Part = tuple[ast.expr | None, dict[str, int]]

    def join(a: ast.expr | None, b: ast.expr | None, op: ast.operator) -> ast.expr | None:
        if b is None:
            return a
        if a is None:
            return b if isinstance(op, ast.Add) else ast.UnaryOp(ast.USub(), b)
        return ast.BinOp(a, op, b)

    def zero(c: ast.expr | None) -> ast.expr:
        return ast.Constant(0) if c is None else c

    def has_vars(p: Part) -> bool:
        return any(n != 0 for n in p[1].values())

    def scale(p: Part, k: int) -> Part:
        c, co = p
        c = None if c is None else ast.BinOp(c, ast.Mult(), ast.Constant(k))
        return c, {x: k * n for x, n in co.items()}

    def factor(p: Part) -> int:
        """The int value of a part without variables."""
        text = ast.unparse(zero(p[0]))
        if names(text):
            raise ExprError(f"{v!r}: not affine, a variable is multiplied by {text!r}")
        return evaluate(text, {})

    def walk(node: ast.expr) -> Part:
        if isinstance(node, ast.Constant):
            return node, {}
        if isinstance(node, ast.Name):
            return (None, {node.id: 1}) if node.id in var else (node, {})
        if isinstance(node, ast.UnaryOp):
            return scale(walk(node.operand), -1)
        left, right = walk(node.left), walk(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            sign = 1 if isinstance(node.op, ast.Add) else -1
            co = dict(left[1])
            for x, n in right[1].items():
                co[x] = co.get(x, 0) + sign * n
            return join(left[0], right[0], node.op), co
        if isinstance(node.op, ast.Mult):
            if has_vars(left) and has_vars(right):
                raise ExprError(f"{v!r}: not affine, a product of variables")
            if has_vars(left) or has_vars(right):
                var_side, k_side = (left, right) if has_vars(left) else (right, left)
                return scale(var_side, factor(k_side))
            return ast.BinOp(zero(left[0]), node.op, zero(right[0])), {}
        if has_vars(left) or has_vars(right):  # FloorDiv, RShift
            op = ">>" if isinstance(node.op, ast.RShift) else "//"
            raise ExprError(f"{v!r}: not affine, a variable under {op}")
        return ast.BinOp(zero(left[0]), node.op, zero(right[0])), {}

    if type(v) is int:
        return v, dict.fromkeys(order, 0)
    tree = _parse(v)
    if any(isinstance(n, ast.Call) for n in ast.walk(tree)):
        raise ExprError(f"{v!r}: not affine, max and min are not linear")
    const, co = walk(tree)
    coeffs = {x: co.get(x, 0) for x in order}
    return (0 if const is None else canonical(ast.unparse(_fold(const)))), coeffs


def _fold(node: ast.expr) -> ast.expr:
    """Fold the parts of ``linear``'s constant that have no names (``1 * 4`` -> ``4``)."""
    if isinstance(node, ast.UnaryOp):
        inner = _fold(node.operand)
        if isinstance(inner, ast.Constant):
            return ast.Constant(-inner.value)
        return ast.UnaryOp(node.op, inner)
    if not isinstance(node, ast.BinOp):
        return node
    left, right = _fold(node.left), _fold(node.right)
    lc = left.value if isinstance(left, ast.Constant) else None
    rc = right.value if isinstance(right, ast.Constant) else None
    if lc is not None and rc is not None:
        return ast.Constant(_BINOPS[type(node.op)](lc, rc))
    if isinstance(node.op, ast.Mult) and 0 in (lc, rc):
        return ast.Constant(0)
    if isinstance(node.op, ast.Mult) and 1 in (lc, rc):
        return right if lc == 1 else left
    if isinstance(node.op, (ast.Add, ast.Sub)) and rc == 0:
        return left
    if isinstance(node.op, ast.Add) and lc == 0:
        return right
    return ast.BinOp(left, node.op, right)


# =============================================================================
# Code: one assignment per line
# =============================================================================


def statements(code: Any, what: str) -> list[tuple[str, Value]]:
    """``code`` as ``(target, expression)`` pairs: one ``name = expression`` per line.

    The expressions are in the grammar above and canonical. Used for a
    tasklet's code, an accelerated node's code and a BRM's function code;
    which names a target and an expression may use is the caller's rule.
    """
    if not isinstance(code, str):
        raise ExprError(f"{what}: must be a string, got {code!r}")
    return list(_statements(code, what))


@functools.lru_cache(maxsize=4096)
def _statements(code: str, what: str) -> tuple[tuple[str, Value], ...]:
    """``statements``' pairs, one tuple per code string (an error is raised again each time)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise ExprError(f"{what}: cannot parse {code!r}") from e
    out = []
    for st in tree.body:
        ok = isinstance(st, ast.Assign) and len(st.targets) == 1
        if not ok or not isinstance(st.targets[0], ast.Name):
            raise ExprError(f"{what}: {ast.unparse(st)!r} is not 'output = expression'")
        rhs = ast.unparse(st.value)
        try:
            _parse(rhs)
        except ExprError as e:
            raise ExprError(f"{what}: {e}") from None
        out.append((st.targets[0].id, canonical(rhs)))
    if not out:
        raise ExprError(f"{what}: no statement")
    return tuple(out)


def canonical_code(code: Any, what: str) -> str:
    """``code`` in its stored form: one canonical ``target = expression`` per line."""
    return "\n".join(f"{t} = {e}" for t, e in statements(code, what))


def rename_code(code: str, names: Mapping[str, str]) -> str:
    """``code`` (valid, see ``statements``) with targets and names renamed, canonical."""
    lines = statements(code, "code")
    return "\n".join(f"{names.get(t, t)} = {substitute(e, names)}" for t, e in lines)


def check_code(
    code: Any, inputs: Iterable[str], outputs: Iterable[str], what: str
) -> list[tuple[str, Value]]:
    """``statements`` of ``code``, each output assigned once, only inputs read."""
    lines = statements(code, what)
    outs, ins = list(outputs), set(inputs)
    targets = [t for t, _ in lines]
    for t in targets:
        if t not in outs:
            raise ExprError(f"{what}: assigns {t!r}, which is not an output")
    for o in outs:
        if targets.count(o) != 1:
            raise ExprError(f"{what}: output {o!r} must be assigned exactly once")
    for _, e in lines:
        for name in sorted(names(e)):
            if name not in ins:
                raise ExprError(f"{what}: {name!r} is not an input")
    return lines


def strip_casts(code: str, what: str) -> tuple[str, dict[str, str]]:
    """``code`` (valid, see ``statements``) without its value casts, and the dtype each name
    was cast to: ``out = int32(a) * int32(b)`` gives ``out = a * b`` and ``{a: int32, b:
    int32}``. A cast of a statement's whole value (``out = int8(min(a, 127))``) is given under
    its target, the narrowest where there are several: whether the output's own wrap makes it
    redundant is the caller's to say. Any other cast of anything but a name, or one name cast
    to two types, is an ExprError."""
    casts: dict[str, str] = {}

    class Strip(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.expr:
            self.generic_visit(node)
            if not (isinstance(node.func, ast.Name) and node.func.id in CASTS):
                return node
            (arg,) = node.args
            if not isinstance(arg, ast.Name):
                raise ExprError(f"{what}: the cast {ast.unparse(node)!r} is of an expression, "
                                "not of an input")  # fmt: skip
            if casts.setdefault(arg.id, node.func.id) != node.func.id:
                raise ExprError(f"{what}: {arg.id} is cast to {casts[arg.id]} and to "
                                f"{node.func.id}")  # fmt: skip
            return arg

    lines = []
    for t, e in statements(code, what):
        tree = _parse(str(e))
        while (isinstance(tree, ast.Call) and tree.func.id in CASTS
               and not isinstance(tree.args[0], ast.Name)):  # fmt: skip
            if t not in casts or np.dtype(tree.func.id).itemsize < np.dtype(casts[t]).itemsize:
                casts[t] = tree.func.id
            tree = tree.args[0]
        tree = Strip().visit(tree)
        lines.append(f"{t} = {canonical(ast.unparse(tree))}")
    return "\n".join(lines), casts


# the operators and calls ``unify`` lets commute: ``a + b`` is ``b + a``, ``max(a, 0)`` ``max(0,
# a)``
COMMUTING_OPS = (ast.Add, ast.Mult)
COMMUTING_CALLS = frozenset({"max", "min"})


def unify(
    pattern: str, code: str, slots: Iterable[str], scalars: Iterable[str] = ()
) -> dict[str, int | str] | None:
    """The slot values that make ``code`` equal ``pattern``, or None when none do.

    Both are valid code (``statements``), compared statement by statement and tree by tree.
    A name in ``slots`` matches a sub-expression of ``code`` with no names whose value is an
    int (``0``, ``-3``, ``2 * 4``), its value an int, or a name in ``scalars`` (a kernel's
    scalar argument, read as it is), its value that name; a slot used twice must match the
    same thing. ``+``, ``*``, ``max`` and ``min`` commute on their two operands, at any
    depth: the operands are tried in their order first, then swapped. Everything else must be
    the same: names, int literals, operators and calls. So ``out = max(a, k)`` takes
    ``out = max(a, 0)`` and ``out = max(0, a)`` with ``k = 0``, ``out = k1 * a + b`` takes
    ``out = b + alpha * a`` with ``k1 = 'alpha'`` (``alpha`` in ``scalars``), and neither
    takes ``out = max(a, b)``.
    """
    names_, scalars_ = set(slots), set(scalars)
    p_lines, c_lines = statements(pattern, "pattern"), statements(code, "code")
    if len(p_lines) != len(c_lines) or any(
        tp != tc for (tp, _), (tc, _) in zip(p_lines, c_lines, strict=True)
    ):
        return None

    def value(c: ast.expr) -> int | str | None:
        if isinstance(c, ast.Name) and c.id in scalars_:
            return c.id
        if _names(c):
            return None
        try:
            v = evaluate(ast.unparse(c), {})
        except (ExprError, ZeroDivisionError):
            return None
        return v if type(v) is int else None

    def pairs(p: ast.expr, c: ast.expr) -> list[list[tuple[ast.expr, ast.expr]]]:
        """The ways to match ``p``'s operands against ``c``'s, in the order tried."""
        if isinstance(p, ast.BinOp):
            same = [(p.left, c.left), (p.right, c.right)]
            if isinstance(p.op, COMMUTING_OPS):
                return [same, [(p.left, c.right), (p.right, c.left)]]
            return [same]
        assert isinstance(p, ast.Call) and isinstance(c, ast.Call)
        same = list(zip(p.args, c.args, strict=True))
        if p.func.id in COMMUTING_CALLS and len(p.args) == 2:
            return [same, [(p.args[0], c.args[1]), (p.args[1], c.args[0])]]
        return [same]

    def match(p: ast.expr, c: ast.expr, found: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Every way ``c`` matches ``p`` extending ``found``, in the order tried."""
        if isinstance(p, ast.Name) and p.id in names_:
            v = value(c)
            if v is not None and found.get(p.id, v) == v:
                yield found | {p.id: v}
            return
        if type(p) is not type(c):
            return
        if isinstance(p, ast.Name):
            if p.id == c.id:
                yield found
            return
        if isinstance(p, ast.Constant):
            if p.value == c.value:
                yield found
            return
        if isinstance(p, ast.UnaryOp):
            if type(p.op) is type(c.op):
                yield from match(p.operand, c.operand, found)
            return
        if isinstance(p, ast.BinOp) and type(p.op) is not type(c.op):
            return
        if isinstance(p, ast.Call) and (p.func.id != c.func.id or len(p.args) != len(c.args)):
            return
        if not isinstance(p, (ast.BinOp, ast.Call)):
            return
        for way in pairs(p, c):
            yield from every(way, found)

    def every(
        way: list[tuple[ast.expr, ast.expr]], found: dict[str, Any]
    ) -> Iterator[dict[str, Any]]:
        if not way:
            yield found
            return
        (pp, cc), rest = way[0], way[1:]
        for got in match(pp, cc, found):
            yield from every(rest, got)

    way = [
        (_parse(str(ep)), _parse(str(ec)))
        for (_, ep), (_, ec) in zip(p_lines, c_lines, strict=True)
    ]
    return next(every(way, {}), None)
