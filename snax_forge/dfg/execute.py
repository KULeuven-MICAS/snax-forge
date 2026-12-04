"""Reference executor: run a ``.snaxdfg`` (CONTRACTS, "SNAX-DFG") in NumPy.

``execute(graph, inputs)`` gives a graph's outputs at any step of the flow, as imported, split
or bound, so SNAX-SANDBOX checks every transform against it and data.h's goldens come from it;
``against_reference`` sets a run beside a kernel's reference. ``inputs`` holds one array per
non-transient container (0-d or 1-element for an ``sdfg.scalar``); a null symbol is read off the
input shapes. Only integer containers are run. Each kind's executor is registered
(``register_executor``): a map runs its body once over an index grid, an axis per variable; a
tasklet gathers, evaluates and writes back, all reads before all writes, a fold through
``ufunc.at``; an accelerated node runs firing by firing through its BRM's function
(``brm.function_of``), the temporal maps around it its firing loop and every map further out a
task per iteration; a link runs as the container it replaced; a transpose copies its input,
permuted (``np.transpose``), into its output. Pad lanes (dfg/pad.py) are read as
``pad_value`` and never written. ``named_rates`` gives a named rate's value, the product of the
innermost firing loops its port's memlet does not depend on (dot's T = N / W); bind and
SNAX-LOWER use it too. An index outside its container, two iterations writing one element
without a fold, or a spatial map around an accelerated node outside its firing loops raise
``ExecutionError``; the spatial maps just around it are its copies, each run as a task.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from math import prod
from typing import Any

import numpy as np

from snax_forge import expr
from snax_forge.expr import ExprError, Value

from .graph import SCALAR, Graph, Memlet, Node
from .kinds import DfgError
from .loops import DIM, PIECE
from .pad import pad_value, padded_shape, tailed_split, valid_count
from .subset import parse_dim

SEED = "seed"  # a fold's seed port, brm.SEED


class ExecutionError(DfgError):
    """A graph the reference executor cannot run, or a run that went wrong."""


@dataclass
class Loop:
    """One enclosing map: its node, variable and values."""

    node: Node
    var: str
    values: np.ndarray


@dataclass
class Context:
    """What a node's executor sees: the data, the symbols and the enclosing maps."""

    graph: Graph
    symbols: dict[str, int]
    data: dict[str, np.ndarray]
    loops: list[Loop] = field(default_factory=list)

    def grid(self) -> dict[str, Any]:
        """Symbols plus every enclosing variable as a broadcasting index array."""
        env: dict[str, Any] = dict(self.symbols)
        depth = len(self.loops)
        for d, loop in enumerate(self.loops):
            shape = [1] * depth
            shape[d] = len(loop.values)
            env[loop.var] = loop.values.reshape(shape)
        return env

    def shape(self) -> tuple[int, ...]:
        return tuple(len(loop.values) for loop in self.loops)


Executor = Callable[[Node, Context], None]
EXECUTORS: dict[str, Executor] = {}


def register_executor(kind: str, fn: Executor) -> None:
    """How the reference executor runs nodes of ``kind`` (principle 6)."""
    if kind in EXECUTORS:
        raise ValueError(f"executor for {kind!r} already registered")
    EXECUTORS[kind] = fn


# =============================================================================
# Entry point
# =============================================================================


def execute(graph: Graph, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Run ``graph`` on ``inputs``; every container's final contents, by name."""
    symbols = bind_symbols(graph, inputs)
    data: dict[str, np.ndarray] = {}
    for name, c in graph.containers.items():
        dtype = np.dtype(c.dtype)
        if dtype.kind not in "iu":
            raise ExecutionError(f"container {name!r}: {c.dtype} is not an integer type")
        shape = tuple(_int(s, symbols, f"container {name!r}.shape") for s in c.shape)
        if c.transient:
            data[name] = np.zeros(shape, dtype)
            continue
        arr = np.asarray(inputs[name])
        if c.attrs.get(SCALAR) and arr.shape == ():  # a kernel's scalar argument
            arr = arr.reshape(1)
        if arr.shape != shape or arr.dtype != dtype:
            raise ExecutionError(
                f"input {name!r}: {arr.dtype}{list(arr.shape)} given, "
                f"the graph has {c.dtype}{list(shape)}"
            )
        data[name] = arr.copy()
    ctx = Context(graph, symbols, data)
    run_body(graph.body, ctx)
    return data


def against_reference(
    spec: Any, inputs: Mapping[str, Any], run: Callable[[dict[str, Any]], Mapping[str, Any]]
) -> dict[str, tuple[Any, Any]]:
    """``run`` and a kernel's ``reference`` (its spec's), each on its own copy of ``inputs``:
    per output container (the spec's ``inout``) what ``run`` gave and what the reference gave."""

    def copy() -> dict[str, Any]:
        return {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in inputs.items()}

    ref = copy()
    spec.reference(**ref)
    got = run(copy())
    return {c: (got[c], ref[c]) for c in spec.inout}


def bind_symbols(graph: Graph, inputs: Mapping[str, np.ndarray]) -> dict[str, int]:
    """The graph's symbol values: bound in the graph, or read off the input shapes."""
    missing = [k for k, c in graph.containers.items() if not c.transient and k not in inputs]
    if missing:
        raise ExecutionError(f"{graph.name}: no input for container {missing[0]!r}")
    unknown = sorted(set(inputs) - set(graph.containers))
    if unknown:
        raise ExecutionError(f"{graph.name}: input {unknown[0]!r} is not a container")
    seen: dict[str, int] = {}
    for name, c in graph.containers.items():
        if c.transient:
            continue
        arr_shape = np.shape(inputs[name])
        if c.attrs.get(SCALAR) and arr_shape == ():
            arr_shape = (1,)
        if len(arr_shape) != len(c.shape):
            raise ExecutionError(
                f"input {name!r}: {len(arr_shape)} dimensions, the graph has {len(c.shape)}"
            )
        for s, n in zip(c.shape, arr_shape, strict=True):
            if isinstance(s, str) and expr.is_name(s) and seen.setdefault(s, n) != n:
                raise ExecutionError(f"symbol {s!r}: inputs give both {seen[s]} and {n}")
    out: dict[str, int] = {}
    for s, v in graph.symbols.items():
        if v is not None:
            if s in seen and seen[s] != v:
                raise ExecutionError(
                    f"symbol {s!r}: the graph binds {v}, the inputs give {seen[s]}"
                )
            out[s] = v
        elif s in seen:
            out[s] = seen[s]
        else:
            raise ExecutionError(f"symbol {s!r}: not bound by the graph nor by an input shape")
    return out


def run_body(body: list[Node], ctx: Context) -> None:
    for node in body:
        if node.kind not in EXECUTORS:
            raise ExecutionError(f"node {node.id!r}: no executor for kind {node.kind!r}")
        EXECUTORS[node.kind](node, ctx)


# =============================================================================
# Helpers
# =============================================================================


def _int(v: Value, env: Mapping[str, Any], what: str) -> int:
    try:
        x = expr.evaluate(v, env)
    except ExprError as e:
        raise ExecutionError(f"{what}: {e}") from None
    if not isinstance(x, (int, np.integer)):
        raise ExecutionError(f"{what}: {v!r} depends on an enclosing variable")
    return int(x)


def _check_bounds(idx: Any, size: int, m: Memlet, dim: Value, what: str) -> None:
    if np.size(idx) and (np.min(idx) < 0 or np.max(idx) >= size):
        raise ExecutionError(f"{what}: {m.data}[{dim}] leaves 0:{size}")


def _grid_indices(
    m: Memlet, env: Mapping[str, Any], ctx: Context, what: str, valid: Any = None
) -> tuple[Any, ...]:
    """A tasklet's subset over the whole grid: one index array per dimension. With ``valid``
    (a tail's lane mask over the grid), a pad lane's index is checked against the padding and
    read at 0 (its value is never used)."""
    out = []
    for dim, size in zip(m.subset, ctx.data[m.data].shape, strict=True):
        try:
            idx = expr.evaluate(dim, env)
        except ExprError as e:
            raise ExecutionError(f"{what}: {e}") from None
        if valid is None:
            _check_bounds(idx, size, m, dim, what)
        else:
            idx = np.array(np.broadcast_to(idx, valid.shape))
            _check_bounds(idx[valid], size, m, dim, what)
        out.append(idx)
    if valid is None:
        return tuple(out)
    _check_pads([i[~valid] for i in out], padded_shape(ctx.graph, m.data), m, what)
    for idx in out:
        idx[~valid] = 0
    return tuple(out)


def _check_pads(idx: list[Any], padded: tuple[int, ...], m: Memlet, what: str) -> None:
    """A pad lane's read stays inside the padded container, row-major: along the last
    dimension of a matrix it may run on into the next row (a stencil's offset)."""
    flat = sum(np.asarray(i) * prod(padded[d + 1 :]) for d, i in enumerate(idx))
    if np.size(flat) and (min(np.min(i) for i in idx) < 0 or np.max(flat) >= prod(padded)):
        raise ExecutionError(f"{what} (a pad lane): {m.data}[{', '.join(map(str, m.subset))}] "
                             f"leaves its padded {list(padded)}")  # fmt: skip


def _tasklet_lanes(ctx: Context, env: Mapping[str, Any]) -> Any:
    """The valid lanes over a tasklet's grid: under each tailed split map, ``W * v_t + v_s``
    below its valid count, over the chain of its dimension's pieces nested right below it (a
    row padded to whole words is split twice), or over its pieces that are copies, spatial maps
    outside the innermost (the lanes), wherever they moved (the pixels' tile of a copied array);
    None when no enclosing map has a tail."""
    mask = None
    lanes_at = len(ctx.loops) - 1 if ctx.loops and _spatial(ctx.loops[-1]) else None
    for i, loop in enumerate(ctx.loops[:-1]):
        if tailed_split(loop.node) is None:
            continue
        dim, piece = loop.node.attrs.get(DIM), loop.node.attrs.get(PIECE, 0)
        copies = [lp for k, lp in enumerate(ctx.loops[i + 1 :], i + 1)
                  if dim is not None and lp.node.attrs.get(DIM) == dim and k != lanes_at
                  and _spatial(lp) and lp.node.attrs.get(PIECE, 0) > piece]  # fmt: skip
        inner = ctx.loops[i + 1]
        if copies:
            pos = env[loop.var]
            for lp in sorted(copies, key=lambda lp: lp.node.attrs.get(PIECE, 0)):
                pos = pos * len(lp.values) + env[lp.var]
        elif any(n is inner.node for n in loop.node.body):
            pos = len(inner.values) * env[loop.var] + env[inner.var]
            outer = inner
            for below in ctx.loops[i + 2 :]:
                if (dim is None or inner.node.attrs.get(DIM) != dim
                        or below.node.attrs.get(DIM) != dim
                        or not any(n is below.node for n in outer.node.body)):  # fmt: skip
                    break
                pos = pos * len(below.values) + env[below.var]
                outer = below
        else:
            continue
        lanes = pos < valid_count(ctx.graph, loop.node)
        mask = lanes if mask is None else mask & lanes
    return None if mask is None else np.broadcast_to(mask, ctx.shape())


def _spatial(loop: Loop) -> bool:
    return loop.node.attrs.get("loop.kind") == "spatial"


@dataclass(frozen=True)
class _BeatPlan:
    """What a memlet's beats share, worked out once per accelerated node: per dimension its
    parts and, along a range, each tailed loop's lanes per step (W); the padded shape."""

    dims: tuple[tuple[Value, tuple[Value, ...], dict[str, dict[str, int]]], ...]
    padded: tuple[int, ...] | None


def _beat_plan(m: Memlet, ctx: Context, what: str, tails: Mapping[str, int],
               pieces: Mapping[str, tuple[str, ...]]) -> _BeatPlan:  # fmt: skip
    """``pieces``: per tailed loop, its variable and those of the pieces of its dimension split
    below it (a row padded to whole words is split twice)."""
    dims = []
    for dim in m.subset:
        parts = parse_dim(dim, what)
        steps: dict[str, dict[str, int]] = {}
        if tails and len(parts) == 3:
            _, co = expr.linear(parts[0], sorted({u for p in pieces.values() for u in p}))
            steps = {v: {u: co[u] // parts[2] for u in pieces[v] if co[u]}
                     for v in tails if co[v]}  # fmt: skip
        dims.append((dim, parts, steps))
    return _BeatPlan(tuple(dims), padded_shape(ctx.graph, m.data) if tails else None)


def _beat_indices(
    m: Memlet, env: Mapping[str, int], ctx: Context, what: str, plan: _BeatPlan,
    tails: Mapping[str, int],
) -> tuple[tuple[Any, ...], Any]:  # fmt: skip
    """An accelerated node's subset for one firing: an open mesh over its ranges, and which of
    its elements are valid lanes. ``tails`` maps each tailed firing loop's variable to its
    valid count: along a range whose start that loop moves by W per step, lane j is valid
    when ``W * v_t + j`` is below the count; a pad lane is checked against the padding."""
    axes, valid = [], []
    padded = plan.padded
    for (dim, parts, steps), size in zip(plan.dims, ctx.data[m.data].shape, strict=True):
        if len(parts) == 1:
            ax = np.array([_int(parts[0], env, what)])
        else:
            ax = np.arange(_int(parts[0], env, what), _int(parts[1], env, what), parts[2])
        ok = np.ones(len(ax), bool)
        for v, ws in steps.items():
            ok &= sum(w * env[u] for u, w in ws.items()) + np.arange(len(ax)) < tails[v]
        _check_bounds(ax[ok], size, m, dim, what)
        axes.append(ax)
        valid.append(ok)
    mask = np.ones([len(a) for a in axes], bool)
    for d, ok in enumerate(valid):
        shape = [1] * len(axes)
        shape[d] = len(ok)
        mask = mask & ok.reshape(shape)
    if padded is not None and not mask.all():
        mesh = np.ix_(*axes)
        _check_pads([np.broadcast_to(a, mask.shape)[~mask] for a in mesh], padded, m, what)
    for ax, ok in zip(axes, valid, strict=True):
        ax[~ok] = 0
    return np.ix_(*axes), mask


# =============================================================================
# map
# =============================================================================


def _run_map(node: Node, ctx: Context) -> None:
    what = f"node {node.id!r}"
    begin, end, step = parse_dim(node.attrs["range"], f"{what}.range")
    env = dict(ctx.symbols)
    lo, hi = _int(begin, env, f"{what}.range"), _int(end, env, f"{what}.range")
    ctx.loops.append(Loop(node, node.attrs["var"], np.arange(lo, hi, step)))
    try:
        run_body(node.body or [], ctx)
    finally:
        ctx.loops.pop()


# =============================================================================
# tasklet
# =============================================================================


def _run_tasklet(node: Node, ctx: Context) -> None:
    what = f"node {node.id!r}"
    env = ctx.grid()
    grid = ctx.shape()
    valid = _tasklet_lanes(ctx, env)  # None: every lane is the kernel's
    values = {}
    for c, m in node.inputs.items():
        values[c] = ctx.data[m.data][_grid_indices(m, env, ctx, f"{what}.inputs.{c}", valid)]
    seeds = {}  # a seeded fold's start values, read with the inputs, before any write
    for c, m in node.outputs.items():
        if m.reduce is not None and m.reduce.seed is not None:
            sm = Memlet(m.reduce.seed.data, list(m.reduce.seed.subset))
            idx = _grid_indices(sm, env, ctx, f"{what}.outputs.{c}.reduce.seed", valid)
            seed = np.broadcast_to(ctx.data[sm.data][idx], grid)
            seeds[c] = np.array(seed[valid] if valid is not None else seed)
    results = {}
    for target, rhs in expr.statements(node.attrs["code"], f"{what}.attrs.code"):
        try:
            results[target] = expr.evaluate(rhs, values)
        except ExprError as e:
            raise ExecutionError(f"{what}.attrs.code: {e}") from None
    for c, m in node.outputs.items():
        arr = ctx.data[m.data]
        idx = _grid_indices(m, env, ctx, f"{what}.outputs.{c}", valid)
        full = tuple(np.broadcast_to(i, grid) for i in idx)
        value = np.broadcast_to(results[c], grid).astype(arr.dtype)
        if valid is not None:  # the pad lanes write nothing
            full, value = tuple(i[valid] for i in full), value[valid]
        if m.reduce is not None:  # a reduction: start from the identity (or the seed), fold
            start = seeds[c] if c in seeds else np.array(m.reduce.identity)
            arr[full] = start.astype(arr.dtype)
            m.reduce.ufunc.at(arr, full, value)
            continue
        flat = np.ravel_multi_index(full, arr.shape)
        if np.unique(flat).size != np.size(flat):
            raise ExecutionError(
                f"{what}.outputs.{c}: several iterations write one element of {m.data!r} "
                "(a write conflict; a reduction says so with a reduce on the memlet)"
            )
        arr[full] = value


# =============================================================================
# accelerated
# =============================================================================


def _accel(node: Node, what: str, ctx: Context) -> tuple[Any, Any, list[str]]:
    """The node's instance and function, each slot read from a scalar (an input connector that
    is no BRM port, named after the slot) at its element's value, and each slot written per task
    (``csrs``) at its literal; and the scalars' slots."""
    from snax_forge.brm import BrmError, function_of, load_brm, port_dtypes

    a = node.attrs
    try:
        brm = load_brm(a["brm"])
        ports = {p.name for p in brm.interface.ports}
        slots = [c for c in node.inputs if c not in ports]
        design = brm.params("design")
        values: dict[str, int] = {}
        for c in slots:
            if c not in design or c in a["params"]:
                raise ExecutionError(
                    f"{what}.inputs.{c}: neither a port of {a['brm']!r} nor an unset slot of it"
                )
            m = node.inputs[c]
            idx = tuple(_int(d, ctx.symbols, f"{what}.inputs.{c}") for d in m.subset)
            values[c] = int(ctx.data[m.data][idx])
        values |= a.get("csrs", {})  # literals written per task
        instance = brm.resolve(a["implementation"], a["params"] | values)
        fn = function_of(instance, port_dtypes(ctx.graph, node), a.get("opType"))
        return instance, fn, slots
    except BrmError as e:
        raise ExecutionError(f"{what}: {e}") from None


def named_rates(
    ports: Mapping[str, tuple[Memlet, int | str]],
    loops: list[tuple[str, int]],
    what: str,
    banks: Mapping[str, int] | None = None,
    carried: Collection[str] = (),
) -> dict[str, int]:
    """Each named rate's value over the firing ``loops`` (var, count), outermost first.

    ``ports`` maps a port to its memlet and rate. For a named rate, the
    innermost loops its memlet does not use are the ones one beat folds over;
    the rate is the product of their counts. A port of a bank of R rows (``banks``)
    first takes the innermost loops it uses whose counts multiply to R, its rows, then folds
    the unused loops outside them; its rate counts both. A ``carried`` port may skip a
    loop outside one it uses: that loop revisits its elements. Two ports naming one rate must
    agree. A ``seed`` may skip one too: each job reads its seed again, a bias per
    channel for every pixel. Raises ExecutionError naming the port.
    """
    out: dict[str, int] = {}
    for port, (m, rate) in sorted(ports.items(), key=lambda kv: kv[0] == SEED):  # the seed last
        if not isinstance(rate, str):
            continue
        used = m.names
        k = len(loops)
        rows = (banks or {}).get(port, 1)
        if rows > 1:  # the bank's loops: innermost, used, their counts multiplying to R
            got = 1
            while k and loops[k - 1][0] in used and got < rows:
                got *= loops[k - 1][1]
                k -= 1
            if got != rows:
                inner = ", ".join(f"{v} {c}" for v, c in loops[k:]) or "none"
                raise ExecutionError(
                    f"{what}: port {port!r} ({m.data}{m.subset}) is a bank of {rows} rows, the "
                    f"innermost loops it uses run {inner}: split its loop by {rows} times the "
                    "lanes and move the fold's loop outside it"
                )
        if port == SEED and rate in out:  # once a job: its fold's output's rate
            continue
        while k and loops[k - 1][0] not in used:
            k -= 1
        skipped = [var for var, _ in loops[:k] if var not in used]
        if skipped and port not in carried and port != SEED:
            raise ExecutionError(
                f"{what}: port {port!r} ({m.data}{m.subset}) does not use loop {skipped[0]!r}, "
                "which is outside a loop it uses: a named rate folds innermost loops only"
            )
        value = int(np.prod([count for _, count in loops[k:]], dtype=int))
        if out.setdefault(rate, value) != value:
            raise ExecutionError(f"{what}: rate {rate!r} is {out[rate]} and {value} on two ports")
    return out


def _run_accelerated(node: Node, ctx: Context) -> None:
    from snax_forge.brm import accepted, check_dtypes

    what = f"node {node.id!r}"
    if node.body:
        raise ExecutionError(f"{what}: a nested accelerated block is not run yet")
    instance, cfg, slots = _accel(node, what, ctx)
    if instance.brm.function.code is not None and node.attrs["code"] != instance.code:
        raise ExecutionError(
            f"{what}.attrs.code: {node.attrs['code']!r}, but {node.attrs['brm']!r} "
            f"computes {instance.code!r}"
        )
    for side, conns, ports in (
        ("inputs", node.inputs, cfg.inputs),
        ("outputs", node.outputs, cfg.outputs),
    ):
        names = [p.name for p in ports]
        if sorted(c for c in conns if c not in slots) != sorted(names):
            raise ExecutionError(
                f"{what}.{side}: connectors {list(conns)}, the BRM's ports {names}"
            )
    dtypes = {
        p.name: ctx.graph.containers[(node.inputs | node.outputs)[p.name].data].dtype
        for p in cfg.ports
    }
    if refused := check_dtypes(
        instance.brm, dtypes, node.attrs["code"], node.attrs["params"] | node.attrs.get("csrs", {})
    ):
        raise ExecutionError(
            f"{what}: {'; '.join(refused)}; accepted output dtypes for these inputs: "
            f"{accepted(instance.brm, dtypes)}"
        )
    loops = list(ctx.loops)
    copies = []  # NB (D217): the spatial maps just around it are its copies, each on its own
    while loops and loops[-1].node.attrs.get("loop.kind") == "spatial":
        copies.insert(0, loops.pop())
    if any(loop.node.attrs.get("loop.kind") == "spatial" for loop in loops):
        raise ExecutionError(f"{what}: a spatial map outside its firing loops; its copies sit "
                             "inside every firing loop")  # fmt: skip
    task = 0
    for loop in reversed(loops):
        if loop.node.attrs.get("loop.kind") != "temporal":
            break
        task += 1
    outer, inner = loops[: len(loops) - task], loops[len(loops) - task :]
    outer = [*outer, *copies]  # a copy runs as a task of its own: copies share no state
    n = int(np.prod([len(loop.values) for loop in inner], dtype=int))
    memlets = node.inputs | node.outputs
    params = {"n": n} | named_rates(
        {p.name: (memlets[p.name], p.rate) for p in cfg.ports},
        [(loop.var, len(loop.values)) for loop in inner],
        what,
        {p.name: p.rows for p in cfg.ports if p.rows > 1},
        carried_ports(node),
    )
    try:  # the kind's schedule (brm/function.py): rates, then the ports due at k
        rate = cfg.rates(params)
    except ValueError as e:
        raise ExecutionError(f"{what}: {e}") from None
    written = {m.data: np.zeros(ctx.data[m.data].shape, bool) for m in node.outputs.values()}
    carry = node.attrs.get("carry", False)  # the seed its own output, first the identity
    tails = {lp.var: valid_count(ctx.graph, lp.node) for lp in inner if tailed_split(lp.node)}
    pieces = {lp.var: tuple(below.var for below in inner[i:]
                            if below.node.attrs.get(DIM) == lp.node.attrs.get(DIM))
              for i, lp in enumerate(inner) if lp.var in tails}  # fmt: skip
    pads = {m.data: pad_value(ctx.graph, m.data) for m in node.inputs.values()} if tails else {}
    pad_copies = _pad_copies(inner, copies, tails, what)
    in_what = {name: f"{what}.inputs.{name}" for name in node.inputs}
    out_what = {name: f"{what}.outputs.{name}" for name in node.outputs}
    plans = {  # the beats' shared work, once for the node
        **{
            ("in", n): _beat_plan(m, ctx, in_what[n], tails, pieces) for n, m in node.inputs.items()
        },
        **{
            ("out", n): _beat_plan(m, ctx, out_what[n], tails, pieces)
            for n, m in node.outputs.items()
        },
    }
    for point in itertools.product(*(loop.values for loop in outer)):
        state: dict[str, Any] = {}
        env0 = dict(ctx.symbols) | {lp.var: int(v) for lp, v in zip(outer, point, strict=True)}
        for k, beat in enumerate(itertools.product(*(loop.values for loop in inner))):
            env = env0 | {lp.var: int(v) for lp, v in zip(inner, beat, strict=True)}
            pad = any(pos(env) >= n for pos, n in pad_copies)  # a copy past a tail: all pads
            ins = {}
            for name in cfg.due(k, rate, "in"):
                p, m = cfg.port(name), node.inputs[name]
                if pad:
                    ins[name] = np.full(p.lanes, pads.get(m.data, 0))
                    continue
                idx, ok = _beat_indices(m, env, ctx, in_what[name], plans["in", name], tails)
                beat = np.array(ctx.data[m.data][idx])
                beat[~ok] = pads.get(m.data, 0)  # a pad lane reads the pad
                if carry and name == "seed":  # not written by this unit yet: the identity, 0,
                    beat[~written[m.data][idx]] = 0  # as every seeded datapath adds
                ins[name] = _lanes(_broadcast(beat, p), p, what)
            outs = cfg.fn(k, ins, state, params)
            due = cfg.due(k, rate, "out")
            if sorted(outs) != sorted(due):
                raise ExecutionError(f"{what}: firing {k} gave {sorted(outs)}")
            for p in map(cfg.port, due):
                if pad:  # a pad copy's outputs land in the padding: nothing to write
                    continue
                m = node.outputs[p.name]
                plan = plans["out", p.name]
                idx, ok = _beat_indices(m, env, ctx, out_what[p.name], plan, tails)
                arr = ctx.data[m.data]
                beat_out = _lanes(np.asarray(outs[p.name]), p, what).reshape(ok.shape)
                at = tuple(i[ok] for i in np.broadcast_arrays(*idx))  # the valid lanes only
                if written[m.data][at].any() and not carry:
                    raise ExecutionError(
                        f"{what}.outputs.{p.name}: firing {k} writes an element twice"
                    )
                written[m.data][at] = True
                arr[at] = beat_out[ok].astype(arr.dtype)


def _pad_copies(inner: list[Loop], copies: list[Loop], tails: Mapping[str, int],
                what: str) -> list[tuple[Callable[[Mapping[str, int]], int], int]]:  # fmt: skip
    """Per tailed firing loop whose split's inner pieces are copies (the pixels' tile
    copied over a unit), the position ``W v_t + v_s`` of a copy and the valid count: a copy at
    or past it is a pad copy, its lanes all pads, its outputs written nowhere."""
    out = []
    for lp in inner:
        if lp.var not in tails:
            continue
        dim, piece = lp.node.attrs.get(DIM), lp.node.attrs.get(PIECE, 0)
        mine = sorted((c for c in copies if dim is not None and c.node.attrs.get(DIM) == dim
                       and c.node.attrs.get(PIECE, 0) > piece),
                      key=lambda c: c.node.attrs.get(PIECE, 0))  # fmt: skip
        if not mine:
            continue
        if any(lq.node.attrs.get(DIM) == dim for lq in inner if lq is not lp):
            raise ExecutionError(f"{what}: {lp.var}'s tail is split over copies and firing loops "
                                 "both; not run yet")  # fmt: skip
        sizes = [(c.var, len(c.values)) for c in mine]

        def pos(env: Mapping[str, int], v: str = lp.var, sizes: list = sizes) -> int:
            x = env[v]
            for var, n in sizes:
                x = x * n + env[var]
            return x

        out.append((pos, tails[lp.var]))
    return out


def carried_ports(node: Node) -> tuple[str, ...]:
    """A carried unit's ports that revisit their elements: its seed and its outputs."""
    return ("seed", *node.outputs) if node.attrs.get("carry") else ()


def _broadcast(x: np.ndarray, port: Any) -> np.ndarray:
    """An input beat of one element on a port of more lanes given to every lane (bind
    reads an input that does not use the lane variable as one lane, on a datapath whose lanes
    compute on their own); any other beat as it is."""
    flat = np.asarray(x).reshape(-1)
    return np.repeat(flat, port.lanes) if flat.size == 1 and port.lanes > 1 else x


def _lanes(x: np.ndarray, port: Any, what: str) -> np.ndarray:
    """A beat as the kind takes it: one axis of ``lanes`` elements."""
    flat = np.asarray(x).reshape(-1)
    if flat.size != port.lanes:
        raise ExecutionError(f"{what}: port {port.name!r} has {port.lanes} lanes, got {flat.size}")
    return flat


register_executor("map", _run_map)
register_executor("tasklet", _run_tasklet)
register_executor("accelerated", _run_accelerated)
# A link runs as the transient it replaced: its writer and reader still name it
register_executor("link", lambda node, ctx: None)
# A fork is one read given to several units; each still names the container
register_executor("fork", lambda node, ctx: None)
# A halo is one read cut into its unit's taps; each still names the container
register_executor("halo", lambda node, ctx: None)


def _run_transpose(node: Node, ctx: Context) -> None:
    """A transpose: its input's whole container, permuted by ``perm``, into its output's."""
    (src,), (dst,) = node.inputs.values(), node.outputs.values()
    ctx.data[dst.data][...] = np.transpose(ctx.data[src.data], node.attrs["perm"])


register_executor("transpose", _run_transpose)
