"""SDFG importer: a simplified DaCe SDFG -> a ``.snaxdfg`` graph (CONTRACTS, "SNAX-DFG").

``import_kernel`` builds a kernel's SDFG from its ``SPEC`` and expands it (sdfg/expand.py);
``import_sdfg`` takes any SDFG as given. Neither derives nor decides anything: arrays become
containers (a non-transient Scalar one of shape [1] with ``sdfg.scalar``), the one state the
body, each MapEntry/MapExit pair one map per parameter (outermost first), a Tasklet a tasklet,
and a Reduce library node one map per input dimension around ``out = in1`` with a ``reduce``.
The only folds done here: a Reduce's scalar copied into an array, or its view copied whole into
a non-transient array, becomes a direct write; the casts and an ``astype``'s convert map fold
as CONTRACTS, "SNAX-DFG" says (into value casts ``int32(x)`` on their readers, a chain of
them composed); a convert map narrowing a transient stays a nest, its narrow output kept.

Names: containers keep the kernel's (a transient's without underscores); maps, tasklets and
connectors take their DaCe name lower case without underscores (``clean``, ``fresh_all``),
``_1`` added on a clash; a map variable is named after its dimension (loops.py's
``import_names``), else by depth (``i``, ``j``, ...). Anything else (several states, other
library nodes, nested SDFGs, a ``wcr`` memlet, dependent map ranges, other casts or views, code
outside the grammar) raises ``SdfgImportError`` naming the construct.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable
from typing import Any

import dace
import numpy as np
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard import Reduce
from dace.sdfg import nodes as dn
from dace.sdfg.utils import dfs_topological_sort

from snax_forge import expr
from snax_forge.common import fresh
from snax_forge.expr import ExprError, Value

from .graph import SCALAR, Container, Graph, Memlet, Node
from .kinds import DfgError
from .loops import import_names
from .reduce import REDUCE_OPS, Reduction
from .subset import format_dim

VARIABLES = ("i", "j", "k", "l")
# DaCe's reduction type -> (reduce op, base name of the map and tasklet)
REDUCTIONS = {
    dace.dtypes.ReductionType.Sum: ("add", "sum"),
    dace.dtypes.ReductionType.Product: ("mul", "prod"),
    dace.dtypes.ReductionType.Min: ("min", "min"),
    dace.dtypes.ReductionType.Max: ("max", "max"),
}


class SdfgImportError(DfgError):
    """An SDFG construct the importer does not support (yet)."""


# =============================================================================
# Names
# =============================================================================


def clean(label: str) -> str:
    """A DaCe label as a readable name: no leading, trailing or doubled underscores, lower case."""
    name = re.sub(r"_+", "_", label.strip("_")).lower()
    return name if name.isidentifier() else f"n_{re.sub(r'[^0-9a-z_]', '_', name)}"


def _variable(depth: int, taken: set[str]) -> str:
    base = VARIABLES[depth] if depth < len(VARIABLES) else f"i{depth}"
    return fresh(base, taken)


# =============================================================================
# Expressions: DaCe/sympy text -> the expression grammar
# =============================================================================


class _Sympy(ast.NodeTransformer):
    """DaCe's sympy text in the grammar's terms: ``x**n`` with a literal n >= 1 as n factors of
    x, ``int_floor(a, b)`` and ``floor(a / b)`` as ``a // b``."""

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        n = node.right
        if (
            isinstance(node.op, ast.Pow)
            and isinstance(n, ast.Constant)
            and type(n.value) is int
            and n.value >= 1
        ):
            out: ast.expr = node.left
            for _ in range(n.value - 1):
                out = ast.BinOp(out, ast.Mult(), node.left)
            return out
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        name, args = getattr(node.func, "id", None), node.args
        if name == "int_floor" and len(args) == 2:
            return ast.BinOp(args[0], ast.FloorDiv(), args[1])
        if name == "floor" and len(args) == 1 and isinstance(getattr(args[0], "op", None), ast.Div):
            return ast.BinOp(args[0].left, ast.FloorDiv(), args[0].right)
        return node


def _from_sympy(text: str) -> str:
    """``text`` with sympy's powers and floors in the grammar (a 3-D array's stride ``L**2``,
    a shape ``int_floor(D, 4)``)."""
    if "**" not in text and "floor" not in text:
        return text
    try:
        return ast.unparse(_Sympy().visit(ast.parse(text, mode="eval")))
    except SyntaxError:
        return text


def _value(v: Any, rename: dict[str, str], what: str) -> Value:
    """A sympy value or string as a canonical value, DaCe names replaced by ours; sympy's
    powers and floors (a stacked array's stride ``C**2``, a shape ``int_floor(D, 4)``) in the
    grammar's terms (``_from_sympy``)."""
    text = _from_sympy(str(v))
    try:
        expr.check(text, what)
    except ExprError as e:
        raise SdfgImportError(f"{e} (outside the expression grammar)") from None
    return expr.substitute(text, rename)


def _sym(*xs: Any) -> Any:
    """DaCe values (range entries, names) as sympy expressions; one value alone, else a tuple."""
    out = tuple(dace.symbolic.pystr_to_symbolic(str(x)) for x in xs)
    return out[0] if len(out) == 1 else out


def _range(r: tuple[Any, Any, Any], rename: dict[str, str], what: str) -> tuple[Value, ...]:
    """A DaCe range entry (begin, end inclusive, step) as (begin, end exclusive, step).

    The arithmetic is done by sympy before anything is written, so ``0:N``
    comes back as ``0:N``, not ``0:N - 1 + 1``.
    """
    begin, end, step = _sym(*r)
    s = _value(step, rename, what)
    if type(s) is not int or s < 1:
        raise SdfgImportError(f"{what}: step {step} is not a positive constant")
    return (_value(begin, rename, what), _value(end + 1, rename, what), s)


def _subset(m: dace.Memlet, rename: dict[str, str], what: str) -> list[Value]:
    """A memlet's subset, one dimension per container dimension (subset.py)."""
    if not isinstance(m.subset, (dace.subsets.Range, dace.subsets.Indices)):
        raise SdfgImportError(f"{what}: subset {m.subset} is not a range or index")
    dims = []
    for r in m.subset.ndrange():
        begin, end, _ = _sym(*r)
        if (end - begin) == 0:
            dims.append(_value(begin, rename, what))
        else:
            dims.append(format_dim(_range(r, rename, what)))
    return dims


# =============================================================================
# The importer
# =============================================================================


class _Importer:
    def __init__(self, sdfg: dace.SDFG, name: str):
        self.sdfg = sdfg
        self.name = name
        self.ids: set[str] = set()
        self.containers: dict[str, str] = {}  # DaCe array name -> container name

    # --- graph ---

    def run(self) -> Graph:
        states = list(self.sdfg.states())
        if len(states) != 1:
            labels = [s.label for s in states]
            # control flow is open item 36
            raise SdfgImportError(
                f"{self.name}: {len(states)} states {labels}; only one is imported "
                "(no control flow yet)"
            )
        (self.state,) = states
        symbols = sorted(str(s) for s in self.sdfg.free_symbols)
        for s in symbols:
            if not s.isidentifier():
                raise SdfgImportError(f"{self.name}: symbol {s!r} is not a name")
        self._check_nodes()
        self._fold_reduce_outputs()
        self._check_edges()
        containers = self._containers(set(symbols))
        self.outer_names = set(symbols) | set(containers)  # never a map variable
        body = self._scope(None, {}, 0)
        body = _fold_converts(body, containers, self.containers)
        g = Graph(self.name, dict.fromkeys(symbols), containers, body)
        import_names(g)  # each variable after its dimension (loops.py)
        return Graph.from_dict(g.to_dict())

    def _containers(self, symbols: set[str]) -> dict[str, Container]:
        out: dict[str, Container] = {}
        taken = set(symbols)
        for name, d in self.sdfg.arrays.items():
            if name in self.gone:
                continue
            what = f"{self.name}: array {name!r}"
            scalar = type(d) is dace.data.Scalar
            if scalar and d.transient:
                raise SdfgImportError(
                    f"{what}: a transient Scalar is not imported (only a Reduce's result copied "
                    "into a container is folded)"
                )
            if type(d) is not dace.data.Array and not scalar:
                raise SdfgImportError(
                    f"{what}: a {type(d).__name__} is not imported (only arrays and scalars)"
                )
            new = fresh(clean(name) if d.transient else name, taken)
            if not new.isidentifier():
                raise SdfgImportError(f"{what}: not a usable container name")
            shape = [_value(s, {}, f"{what} shape") for s in d.shape]
            expected = [expr.canonical(_c_stride(shape, i)) for i in range(len(shape))]
            strides = [_value(s, {}, f"{what} strides") for s in d.strides]
            if not all((_sym(a) - _sym(b)) == 0 for a, b in zip(strides, expected, strict=True)):
                raise SdfgImportError(f"{what}: strides {strides} are not the default {expected}")
            if any(_value(o, {}, f"{what} offset") != 0 for o in d.offset):
                raise SdfgImportError(f"{what}: a nonzero offset {list(d.offset)} is not imported")
            attrs = {SCALAR: True} if scalar else {}
            out[new] = Container(shape, d.dtype.as_numpy_dtype().name, bool(d.transient), attrs)
            self.containers[name] = new
        return out

    def _check_nodes(self) -> None:
        st = self.state
        for n in st.nodes():
            what = f"{self.name}: node {n.label!r}"
            if isinstance(n, Reduce):
                if st.entry_node(n) is not None:
                    raise SdfgImportError(f"{what}: a Reduce inside a map is not imported")
                continue
            if isinstance(n, dn.LibraryNode):
                raise SdfgImportError(
                    f"{what}: library node {type(n).__name__} is not imported (only Reduce)"
                )
            if isinstance(n, dn.NestedSDFG):
                raise SdfgImportError(f"{what}: nested SDFGs are not imported")
            if not isinstance(n, (dn.AccessNode, dn.MapEntry, dn.MapExit, dn.Tasklet)):
                raise SdfgImportError(f"{what}: a {type(n).__name__} is not imported")
            if isinstance(n, dn.AccessNode) and st.entry_node(n) is not None:
                raise SdfgImportError(f"{what}: an access node inside a map is not imported")

    def _check_edges(self) -> None:
        for e in self.state.edges():
            if e in self.folded:
                continue
            views = [
                n.data
                for n in (e.src, e.dst)
                if isinstance(n, dn.AccessNode)
                and isinstance(self.sdfg.arrays[n.data], dace.data.View)
            ]
            if views:
                raise SdfgImportError(
                    f"{self.name}: view {views[0]!r} is not imported (only a view a Reduce writes, "
                    "copied whole into a non-transient array of its shape, is folded)"
                )
            if isinstance(e.src, dn.AccessNode) and isinstance(e.dst, dn.AccessNode):
                raise SdfgImportError(
                    f"{self.name}: copy {e.src.data!r} -> {e.dst.data!r} is not imported "
                    "(simplify leaves none for vecadd)"
                )
            if e.data.wcr is not None:
                raise SdfgImportError(
                    f"{self.name}: write-conflict resolution on {e.data} not from a Reduce is "
                    "not imported (a fold into the element's contents)"
                )
            if e.data.dynamic:
                raise SdfgImportError(f"{self.name}: dynamic memlet {e.data} is not imported")

    def _fold_reduce_outputs(self) -> None:
        """Every Reduce's output: its own memlet, or the target of the copy of its scalar or view."""
        st = self.state
        self.reduce_out: dict[Reduce, dace.Memlet] = {}
        self.skip: set[Any] = set()  # the folded copy tasklets
        self.folded: set[Any] = set()  # the edges into and out of a folded view
        self.gone: set[str] = set()  # the folded scalars and views
        for red in (n for n in st.nodes() if isinstance(n, Reduce)):
            what = f"{self.name}: reduce {red.label!r}"
            ins, outs = st.in_edges(red), st.out_edges(red)
            if len(ins) != 1 or len(outs) != 1:
                raise SdfgImportError(
                    f"{what}: {len(ins)} inputs and {len(outs)} outputs, not 1 and 1"
                )
            tmp = outs[0].dst
            desc = self.sdfg.arrays[tmp.data]
            if isinstance(tmp, dn.AccessNode) and isinstance(desc, dace.data.View):
                self.reduce_out[red] = self._fold_view(outs[0], what)
                continue
            if not desc.transient or type(desc) is not dace.data.Scalar:
                self.reduce_out[red] = outs[0].data  # written as it is, no fold
                continue
            readers = st.out_edges(tmp)
            copy = readers[0].dst if len(readers) == 1 else None
            ok = (
                isinstance(copy, dn.Tasklet)
                and len(st.in_edges(tmp)) == 1
                and [n for n in st.data_nodes() if n.data == tmp.data] == [tmp]
                and _is_copy(copy)
                and len(st.out_edges(copy)) == 1
                and isinstance(st.out_edges(copy)[0].dst, dn.AccessNode)
            )
            if not ok:
                raise SdfgImportError(
                    f"{what}: its result {tmp.data!r} is used other than by one copy into a "
                    "container; only that copy is folded"
                )
            self.reduce_out[red] = st.out_edges(copy)[0].data
            self.skip.add(copy)
            self.gone.add(tmp.data)

    def _fold_view(self, out: Any, what: str) -> dace.Memlet:
        """A Reduce's view copied whole into an array of its shape: the Reduce writes the array."""
        st = self.state
        view = out.dst
        readers = st.out_edges(view)
        edge = readers[0] if len(readers) == 1 else None
        target = edge.dst if edge is not None else None
        tdesc = self.sdfg.arrays[target.data] if isinstance(target, dn.AccessNode) else None
        vdesc = self.sdfg.arrays[view.data]
        ok = (
            tdesc is not None
            and type(tdesc) is dace.data.Array
            and not tdesc.transient
            and len(st.in_edges(view)) == 1
            and [n for n in st.data_nodes() if n.data == view.data] == [view]
            and _same_shape(vdesc.shape, tdesc.shape)
            and _whole(edge.data.src_subset, vdesc)
            and _whole(edge.data.dst_subset, tdesc)
        )
        if not ok:
            raise SdfgImportError(
                f"{what}: view {view.data!r} is used other than by one copy of the whole view "
                "into a non-transient array of its shape; only that copy is folded"
            )
        self.folded |= {out, edge}
        self.gone.add(view.data)
        return dace.Memlet(data=target.data, subset=str(out.data.subset))

    # --- scopes ---

    def _scope(self, entry: dn.MapEntry | None, rename: dict[str, str], depth: int) -> list[Node]:
        children = set(self.state.scope_children()[entry])
        body = []
        for n in dfs_topological_sort(self.state):
            if n not in children:
                continue
            if isinstance(n, dn.MapEntry):
                body.append(self._map(n, rename, depth))
            elif isinstance(n, Reduce):
                body.append(self._reduce(n))
            elif isinstance(n, dn.Tasklet) and n not in self.skip:
                body.append(self._tasklet(n, rename))
        return body

    def _map(self, entry: dn.MapEntry, rename: dict[str, str], depth: int) -> Node:
        """A map over k parameters as k nested maps, outermost first, in DaCe's order."""
        m = entry.map
        what = f"{self.name}: map {m.label!r}"
        params = [str(p) for p in m.params]
        levels = []  # (var, range) per parameter
        inner = dict(rename)
        for param, rng in zip(params, m.range.ranges, strict=True):
            deps = sorted({str(x) for r in rng for x in _sym(r).free_symbols} & set(params))
            if deps:
                raise SdfgImportError(
                    f"{what}: the range of {param!r} depends on {deps[0]!r} of the same map "
                    "(nested maps need independent ranges)"
                )
            var = _variable(depth + len(levels), self.outer_names | set(inner.values()))
            levels.append((var, format_dim(_range(rng, rename, f"{what} range"))))
            inner[param] = var
        ids = [fresh(clean(m.label), self.ids) for _ in levels]
        body = self._scope(entry, inner, depth + len(levels))
        for (var, rng), node_id in reversed(list(zip(levels, ids, strict=True))):
            body = [Node(node_id, "map", attrs={"var": var, "range": rng}, body=body)]
        return body[0]

    def _reduce(self, red: Reduce) -> Node:
        """A top-level Reduce as nested maps around ``out = in1`` with a ``reduce`` output."""
        what = f"{self.name}: reduce {red.label!r}"
        rtype = detect_reduction_type(red.wcr)
        if rtype not in REDUCTIONS:
            raise SdfgImportError(
                f"{what}: a {rtype.name} reduction is not imported (Sum, Product, Min, Max)"
            )
        op, base = REDUCTIONS[rtype]
        src = self.state.in_edges(red)[0].data
        dst = self.reduce_out[red]
        in_ranges, out_ranges = src.subset.ndrange(), dst.subset.ndrange()
        rank = len(in_ranges)
        axes = list(range(rank)) if red.axes is None else sorted(red.axes)

        variables: list[str] = []
        taken = set(self.outer_names)
        ranges = []
        for d, r in enumerate(in_ranges):
            b, e, s = _range(r, {}, f"{what} input")
            if s != 1:
                raise SdfgImportError(f"{what}: input dimension {d} has step {s}, not 1")
            variables.append(_variable(d, taken))
            ranges.append((b, e, s))
        out_subset = _reduce_out_subset(in_ranges, out_ranges, axes, variables, what)

        target = self.containers[dst.data]
        dtype = np.dtype(self.sdfg.arrays[dst.data].dtype.as_numpy_dtype())
        identity = red.identity
        if identity is None:
            identity = REDUCE_OPS[op].identity(dtype)
        elif int(identity) != identity:
            raise SdfgImportError(f"{what}: identity {identity!r} is not an integer")
        tasklet = Node(
            fresh(base, self.ids),
            "tasklet",
            inputs={"in1": Memlet(self.containers[src.data], list(variables))},
            outputs={"out": Memlet(target, out_subset, Reduction(op, int(identity)))},
            attrs={"code": "out = in1"},
        )
        ids = [fresh(f"{base}_map", self.ids) for _ in variables]
        node = tasklet
        for d in reversed(range(rank)):
            node = Node(
                ids[d],
                "map",
                attrs={"var": variables[d], "range": format_dim(ranges[d])},
                body=[node],
            )
        return node

    def _tasklet(self, t: dn.Tasklet, rename: dict[str, str]) -> Node:
        what = f"{self.name}: tasklet {t.label!r}"
        if t.code.language != dace.Language.Python:
            raise SdfgImportError(f"{what}: {t.code.language} code is not imported (only Python)")
        conns = fresh_all([*t.in_connectors, *t.out_connectors])
        inputs = self._memlets((e.dst_conn, e.data) for e in self.state.in_edges(t))
        outputs = self._memlets((e.src_conn, e.data) for e in self.state.out_edges(t))
        dtypes = {self.sdfg.arrays[m.data].dtype.as_numpy_dtype().name for m in outputs.values()}
        ins = [self.sdfg.arrays[m.data].dtype.as_numpy_dtype().name for m in inputs.values()]
        allowed = (
            set() if len(dtypes) != 1 else dtypes | {np.result_type(*ins).name} if ins else dtypes
        )
        code = _rename_code(_fold_casts(t.code.as_string, allowed, what), conns, what)
        return Node(
            fresh(clean(t.label), self.ids),
            "tasklet",
            inputs={
                conns[c]: Memlet(self.containers[m.data], _subset(m, rename, f"{what} {c}"))
                for c, m in inputs.items()
            },
            outputs={
                conns[c]: Memlet(self.containers[m.data], _subset(m, rename, f"{what} {c}"))
                for c, m in outputs.items()
            },
            attrs={"code": code},
        )

    def _memlets(self, edges: Iterable[tuple[str | None, dace.Memlet]]) -> dict[str, dace.Memlet]:
        out = {}
        for conn, m in edges:
            if conn is None or m.is_empty():
                raise SdfgImportError(
                    f"{self.name}: an empty or unconnected memlet is not imported"
                )
            out[conn] = m
        return out


def _length(r: tuple[Any, Any, Any]) -> Any:
    """The number of elements of a DaCe range entry (begin, end inclusive, step 1)."""
    b, e, _ = _sym(*r)
    return e - b + 1


def _reduce_out_subset(
    in_ranges: list[Any], out_ranges: list[Any], axes: list[int], variables: list[str], what: str
) -> list[Value]:
    """A Reduce's output memlet over the maps of its input dimensions (``variables``).

    Each output dimension is either a kept input dimension, indexed by that
    dimension's variable, or (reduced) a single element. DaCe writes the
    output with the reduced dimensions dropped, kept with length 1, or, for a
    reduction to one element, as any one-element subset.
    """
    rank = len(in_ranges)
    kept = [d for d in range(rank) if d not in axes]
    if not kept and all(_length(r) == 1 for r in out_ranges):  # to one element
        pairs: dict[int, int] = {}
    elif len(out_ranges) == len(kept):
        pairs = dict(zip(range(len(out_ranges)), kept, strict=True))
    elif len(out_ranges) == rank:  # the reduced dimensions kept with length 1
        pairs = {k: k for k in kept}
        for k in axes:
            if _length(out_ranges[k]) != 1:
                raise SdfgImportError(f"{what}: reduced dimension {k} of the output is not 1")
    else:
        raise SdfgImportError(
            f"{what}: an output of {len(out_ranges)} dimensions for {rank} input dimensions "
            f"reduced over {axes}"
        )
    out: list[Value] = []
    for k, r in enumerate(out_ranges):
        ob = _sym(r[0])
        if k not in pairs:
            out.append(_value(ob, {}, f"{what} output"))
            continue
        d = pairs[k]
        if r[2] != 1 or (_length(r) - _length(in_ranges[d])) != 0:
            raise SdfgImportError(
                f"{what}: output dimension {k} does not match input dimension {d} one to one"
            )
        index = ob - _sym(in_ranges[d][0]) + _sym(variables[d])
        out.append(_value(index, {}, f"{what} output"))
    return out


def _same_shape(a: Iterable[Any], b: Iterable[Any]) -> bool:
    a, b = list(a), list(b)
    return len(a) == len(b) and all((_sym(x) - _sym(y)) == 0 for x, y in zip(a, b, strict=True))


def _whole(subset: Any, desc: Any) -> bool:
    """``subset`` is every element of ``desc``, in order, step 1."""
    if subset is None or len(subset.ndrange()) != len(desc.shape):
        return False
    for r, n in zip(subset.ndrange(), desc.shape, strict=True):
        b, e, s, n = _sym(*r, n)
        if b != 0 or s != 1 or (e + 1 - n) != 0:
            return False
    return True


def _is_copy(t: dn.Tasklet) -> bool:
    """A tasklet ``out = in`` with one input and one output: what a store of a scalar leaves."""
    if t.code.language != dace.Language.Python or len(t.in_connectors) != 1:
        return False
    if len(t.out_connectors) != 1:
        return False
    try:
        (st,) = ast.parse(t.code.as_string).body
    except (SyntaxError, ValueError):
        return False
    return (
        isinstance(st, ast.Assign)
        and [ast.unparse(x) for x in st.targets] == list(t.out_connectors)
        and isinstance(st.value, ast.Name)
        and st.value.id in t.in_connectors
    )


def fresh_all(names: list[str]) -> dict[str, str]:
    """Readable names for DaCe connectors (``__in1`` -> ``in1``), none clashing."""
    taken: set[str] = set()
    return {n: fresh(clean(n), taken) for n in names}


def _c_stride(shape: list[Value], i: int) -> Value:
    """The default (row-major) stride of dimension ``i``, in elements."""
    rest = shape[i + 1 :]
    return "1" if not rest else " * ".join(f"({s})" for s in rest)


def _int_constant(node: ast.expr) -> int | None:
    """The value of an int literal, or of a negated one; else None."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _int_constant(node.operand)
        return None if inner is None else -inner
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def _fold_casts(code: str, dtypes: set[str], what: str) -> str:
    """Tasklet code with each ``dace.<int type>(<int constant>)`` replaced by the constant, and
    each integer cast of a value kept as a value cast (``int32(x)``).

    A constant only when cast to the type of the tasklet's output or its inputs' result type
    (``dtypes``: there it is NumPy's weak literal) and it fits; any other cast is an error.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code  # the grammar check names it
    out = sorted(dtypes)

    class Fold(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.expr:
            self.generic_visit(node)
            f = node.func
            dace_attr = isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
            ty = getattr(dace, f.attr, None) if dace_attr and f.value.id == "dace" else None
            if not isinstance(ty, dace.dtypes.typeclass):
                return node  # not a cast; the grammar check names it
            dtype = np.dtype(ty.as_numpy_dtype())
            one = len(node.args) == 1 and not node.keywords
            value = _int_constant(node.args[0]) if one else None
            if dtype.kind not in "iu":
                why = f"a cast to {dtype.name}, not an integer type"
            elif not one:
                why = "not a cast of one value"
            elif value is None:  # a value cast, kept in the grammar's form
                return ast.Call(ast.Name(dtype.name, ast.Load()), node.args, [])
            elif dtype.name not in out:
                why = f"a cast to {dtype.name}, not the output's or the op's type {out}"
            elif not np.iinfo(dtype).min <= value <= np.iinfo(dtype).max:
                why = f"{value} does not fit in {dtype.name}"
            else:
                return ast.Constant(value)
            raise SdfgImportError(
                f"{what}: cast {ast.unparse(node)!r} is not imported, {why} (only an integer "
                "cast of a value, or a constant cast to the output's type, is)"
            )

    return ast.unparse(Fold().visit(tree))


def _convert(top: Node, containers: dict[str, Container]) -> tuple[str, str, str] | None:
    """``(source, transient, dtype)`` when ``top`` is a convert map: maps down to one tasklet
    ``out = T(inp)`` (or ``out = inp``) writing every element of a transient from the same
    element of a container of its shape; else None."""
    chain, n = [], top
    while n.kind == "map" and len(n.body or []) == 1:
        chain.append(n)
        n = n.body[0]
    if not chain or n.kind != "tasklet" or len(n.inputs) != 1 or len(n.outputs) != 1:
        return None
    (cin, m_in), (_, m_out) = *n.inputs.items(), *n.outputs.items()
    lines = expr.statements(n.attrs["code"], n.id)
    if len(lines) != 1 or m_out.reduce is not None:
        return None
    rhs = str(lines[0][1])
    src, tmp = containers[m_in.data], containers[m_out.data]
    dtype = next((t for t in expr.CASTS if rhs == f"{t}({cin})"), src.dtype if rhs == cin else None)
    variables = [m.attrs["var"] for m in chain]
    whole = all(m.attrs["range"] == f"0:{dim}" for m, dim in zip(chain, tmp.shape, strict=False))
    # a computed value cast narrower stays a nest: its narrow transient goes through memory
    narrows = src.transient and np.dtype(tmp.dtype).itemsize < np.dtype(src.dtype).itemsize
    ok = (
        dtype == tmp.dtype
        and not narrows
        and tmp.transient
        and m_in.data != m_out.data
        and len(chain) == len(tmp.shape) == len(src.shape)
        and src.shape == tmp.shape
        and whole
        and m_in.subset == m_out.subset == variables
    )
    return (m_in.data, m_out.data, dtype) if ok else None


def _fold_converts(body: list[Node], containers: dict[str, Container],
                   dace_names: dict[str, str]) -> list[Node]:  # fmt: skip
    """``body`` with every convert map (``_convert``) folded into its readers, in place on
    ``containers``; the ``tmp<k>`` named after DaCe's ``__tmp<k>`` that follow a folded one
    renumbered to close the gap (the module doc)."""
    folds = {}
    for top in body:
        found = _convert(top, containers)
        if found is not None:
            folds[id(top)] = found
    if not folds:
        return body
    by_tmp = {tmp: (src, [dt]) for src, tmp, dt in folds.values()}
    for tmp, (src, casts) in by_tmp.items():  # a convert of a folded one's transient: compose
        while src in by_tmp:
            src, inner = by_tmp[src]
            casts = [*inner, *casts]  # innermost first
        by_tmp[tmp] = (src, _needed_casts(containers[src].dtype, casts))

    def visit(nodes: list[Node]) -> None:
        for n in nodes:
            if n.body:
                visit(n.body)
            if n.kind != "tasklet":
                continue
            for c, m in n.inputs.items():
                if m.data not in by_tmp:
                    continue
                src, casts = by_tmp[m.data]
                m.data = src
                if casts:
                    value = c
                    for dt in casts:
                        value = f"{dt}({value})"
                    n.attrs["code"] = "\n".join(
                        f"{t} = {expr.substitute(e, {c: value})}"
                        for t, e in expr.statements(n.attrs["code"], n.id)
                    )

    out = [n for n in body if id(n) not in folds]
    visit(out)
    for tmp in by_tmp:
        del containers[tmp]
    # DaCe numbers its transients __tmp0, __tmp1, ... in order: close the folded ones' gaps
    number = {ours: int(m[1]) for d, ours in dace_names.items()
              if (m := re.fullmatch(r"__tmp(\d+)", d)) and ours == f"tmp{m[1]}"}  # fmt: skip
    gone = sorted(number[t] for t in by_tmp if t in number)
    renamed = {t: f"tmp{k - sum(g < k for g in gone)}" for t, k in number.items()
               if t in containers and any(g < k for g in gone)}  # fmt: skip
    if renamed:
        kept = [(renamed.get(k, k), c) for k, c in containers.items()]  # in their order
        containers.clear()
        containers.update(kept)
        _rename_data(out, renamed)
    return out


def _needed_casts(dtype: str, casts: list[str]) -> list[str]:
    """The casts (innermost first) a value of ``dtype`` needs to give what ``casts`` give: a
    cast that holds every value it is given (int8 to int16) changes no value, so only the
    outermost of those stays, and none when the value is already of its type."""
    out: list[str] = []
    for k, dt in enumerate(casts):
        last = k == len(casts) - 1
        if np.can_cast(dtype, dt, "safe") and not (last and dt != dtype):
            continue
        out.append(dt)
        dtype = dt
    return out


def _rename_data(nodes: list[Node], renamed: dict[str, str]) -> None:
    """Every memlet on a container in ``renamed`` moved to its new name (the importer makes no
    seeded fold)."""
    for n in nodes:
        for m in n.memlets():
            m.data = renamed.get(m.data, m.data)
        if n.body:
            _rename_data(n.body, renamed)


def _rename_code(code: str, conns: dict[str, str], what: str) -> str:
    """Tasklet code with its connectors renamed, checked against the expression grammar."""
    try:
        return expr.rename_code(code, conns)
    except ExprError as e:
        raise SdfgImportError(f"{what}: {e} (outside the expression grammar)") from None


# =============================================================================
# Entry points
# =============================================================================


def import_sdfg(sdfg: dace.SDFG, name: str) -> Graph:
    """The ``.snaxdfg`` graph of a simplified SDFG, named ``name``."""
    return _Importer(sdfg, name).run()


def import_kernel(kernel: str, dtypes: dict[str, str] | None = None,
                  types: str | None = None) -> Graph:  # fmt: skip
    """Build the kernel's simplified SDFG (as ``pixi run sdfg`` does), expand it
    (``sdfg/expand.py``: MatMul and Transpose into dot's shape) and import it; at the kernel's
    preset ``types`` (``i8``) and ``dtypes`` (a recipe's: containers or type parameters) on top,
    a DfgError naming an unknown one. The type parameters set go into the graph's
    ``type_params``."""
    from snax_forge.sdfg.build import build
    from snax_forge.sdfg.expand import expand
    from snax_forge.sdfg.loader import load

    spec = load(kernel)
    what = f"recipe types for kernel {kernel}"
    try:
        chosen = spec.kernel_dtypes(types, dict(dtypes or {}), what)
        spec = spec.with_types(chosen, what)
    except ValueError as e:
        raise DfgError(str(e)) from None
    g = import_sdfg(expand(build(spec, simplify=True)), spec.name)
    g.type_params = spec.type_params(chosen)
    return g
