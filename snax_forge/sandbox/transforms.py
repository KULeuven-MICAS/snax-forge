"""Sandbox transforms: each takes a graph and returns a new one.

``register_transform(name, fn, ints=..., site=...)`` registers one: ``fn(graph, **params)``
never changes its input and returns a new ``Graph``, validated as any graph is (the reference
check after the step is run.py's). ``ints`` names the int params, which a recipe may give as
expressions over its own params.

A site (``site(graph, selected)``; ``site_of`` takes the editor's selection) is the graph-shape
test of where a transform applies: it returns the params the selection fills, or raises the
error the transform raises there, since the transform calls it first. A site decides from the
graph alone; the checks on the user's params (a factor, a kind, a BRM) stay in the transform.

Here: ``split``, ``split_map``, ``tag_map``, ``untag_map``, ``bind``, ``unbind``, ``join_map``,
``interchange_map``, ``encapsulate`` and ``unencapsulate``, as CONTRACTS, "Recipe" defines them
(bind's code match: "Block runtime model"). ``interchange`` is ``interchange_map`` with the
partner as a plain argument, since ``with`` is a Python keyword.
"""

from __future__ import annotations

import ast
import copy
import itertools
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from snax_forge import expr
from snax_forge.brm.brm import SEED
from snax_forge.common import fresh
from snax_forge.dfg import (
    REDUCE_OPS,
    Container,
    DfgError,
    Graph,
    Memlet,
    Node,
    Seed,
    loops,
    named_rates,
    parse_dim,
)
from snax_forge.dfg.graph import SCALAR, TRANSPOSE
from snax_forge.dfg.kinds import CSRS
from snax_forge.dfg.subset import dim_names, format_dim, map_range
from snax_forge.expr import ExprError

from .patterns import fused_tree, match, reduce_ops
from .recipe import SandboxError

Transform = Callable[..., Graph]
Site = Callable[[Graph, str], dict[str, Any]]
MultiSite = Callable[[Graph, list[str]], dict[str, Any]]


@dataclass(frozen=True)
class TransformSpec:
    fn: Transform
    ints: tuple[str, ...] = ()
    site: Site | None = None
    multi: MultiSite | None = None  # its site over a selection of several items
    # the inputs the step fixes, {container: array} from (graph, **params): its reference check
    # runs the graph before it and after it on them (run.py's checked_step; bake_scalar's value)
    fixes: Callable[..., dict[str, Any]] | None = None
    # the params the user gives, in order, when the function cannot name them (a keyword:
    # interchange_map's ``with``); otherwise its signature's after the graph (``param_names``)
    params: tuple[str, ...] | None = None

    def param_names(self) -> list[str]:
        """The params a step gives, in order."""
        if self.params is not None:
            return list(self.params)
        import inspect

        return list(inspect.signature(self.fn).parameters)[1:]


TRANSFORMS: dict[str, TransformSpec] = {}


def register_transform(
    name: str,
    fn: Transform,
    ints: tuple[str, ...] = (),
    site: Site | None = None,
    multi: MultiSite | None = None,
    fixes: Callable[..., dict[str, Any]] | None = None,
    params: tuple[str, ...] | None = None,
) -> None:
    """Make ``{"transform": name}`` usable in a recipe (principle 6), with its site,
    for a transform that takes several items its site over a selection (``multi``), and for
    one that fixes an input (``bake_scalar``) the inputs it fixes (``fixes``), and for one whose
    params a Python signature cannot name (a keyword) its params (``params``)."""
    if name in TRANSFORMS:
        raise ValueError(f"transform {name!r} already registered")
    TRANSFORMS[name] = TransformSpec(fn, tuple(ints), site, multi, fixes, params)


def site_of(name: str, g: Graph, selected: str | list[str]) -> dict[str, Any]:
    """Transform ``name``'s site on a selection, one item or several: one item goes to its
    ``site`` as before (or its ``multi`` when it has one, which must agree); several to its
    ``multi``, and a transform without one refuses them (``site.one``, "takes one
    selection")."""
    spec = TRANSFORMS[name]
    items = [selected] if isinstance(selected, str) else list(selected)
    if len(items) == 1 and spec.site is not None and spec.multi is None:
        return spec.site(g, items[0])
    if spec.multi is not None:
        return spec.multi(g, items)
    raise SiteError(f"{name}: takes one selection, not {len(items)}")


class SiteError(SandboxError):
    """A selection a transform's site cannot take: several items for a one-item site."""

    code = "site.one"


def load_brm(name: str) -> Any:
    """The library BRM called ``name`` (a seam for tests)."""
    from snax_forge.brm import load_brm as load

    return load(name)


# =============================================================================
# Helpers
# =============================================================================


def _copy(g: Graph) -> Graph:
    return copy.deepcopy(g)


def _locate(g: Graph, node_id: str) -> tuple[list[Node], int, tuple[Node, ...]]:
    """The body list holding ``node_id``, its index there, and its enclosing nodes."""

    def go(body: list[Node], outer: tuple[Node, ...]) -> Any:
        for i, n in enumerate(body):
            if n.id == node_id:
                return body, i, outer
            if n.body:
                found = go(n.body, (*outer, n))
                if found:
                    return found
        return None

    found = go(g.body, ())
    if not found:
        raise SandboxError(f"{g.name}: no node {node_id!r}")
    return found


def _map_dims(body: list[Node], fn: Callable[[Any], Any], splits: bool = False) -> None:
    """``fn`` on every memlet subset dimension and map range under ``body`` (an accelerated
    node's ``replaced`` subtree included); with ``splits``, on each split's range too."""
    for n in body:
        for m in n.memlets():
            m.map_dims(fn)
        if n.kind == "map":
            n.attrs["range"] = fn(n.attrs["range"])
            if splits and n.attrs.get("loop.split"):
                n.attrs["loop.split"] = loops.split_record(n.attrs["loop.split"], fn)
        if n.kind == "accelerated" and n.attrs.get("replaced"):
            old = Node.from_dict(n.attrs["replaced"], n.id)
            _map_dims([old], fn, splits)
            n.attrs["replaced"] = old.to_dict()
        if n.body:
            _map_dims(n.body, fn, splits)


def _substitute_body(body: list[Node], values: Mapping[str, Any]) -> None:
    """Replace names in every memlet subset, map range and split range under ``body``."""
    _map_dims(body, lambda d: _substitute_dim(d, values), splits=True)


def _substitute_dim(d: Any, values: Mapping[str, Any]) -> Any:
    return format_dim(tuple(expr.substitute(p, values) for p in parse_dim(d, "dimension")))


def _bound(g: Graph, v: Any, what: str) -> int:
    env = g.bound_symbols
    try:
        return expr.evaluate(v, env)
    except ExprError as e:
        raise SandboxError(f"{what}: {e} (bind the symbol in the recipe)") from None


def _result(g: Graph) -> Graph:
    """``g`` rebuilt from its dict, so the new graph is validated as a file would be."""
    try:
        return Graph.from_dict(g.to_dict())
    except DfgError as e:
        raise SandboxError(f"the result is not a valid graph: {e}") from None


def _map_node(g: Graph, map: str, what: str) -> Node:
    body, i, _ = _locate(g, map)
    if body[i].kind != "map":
        raise SandboxError(f"{what}: a {body[i].kind!r} is not a map")
    return body[i]


# =============================================================================
# split and split_map
# =============================================================================


def _split_site(g: Graph, map: str, what: str) -> dict[str, Any]:
    """An untagged map with a step of 1."""
    node = _map_node(g, map, what)
    if "loop.kind" in node.attrs:
        raise SandboxError(f"{what}: already {node.attrs['loop.kind']}")
    if parse_dim(node.attrs["range"], what)[2] != 1:
        raise SandboxError(f"{what}: only a step of 1 is split, the range is {node.attrs['range']}")
    return {"map": map}


# The suffix of a split's inner map id: ``split``'s neutral one and ``split_map``'s (and
# ``split_reduce``'s), which tags in the same step. The variables follow loops.py's rule.
SPLIT_NEUTRAL = "_inner"
SPLIT_TAGGED = "_s"


def split(g: Graph, map: str, factor: int) -> Graph:
    return _split(g, map, factor, f"split {map!r}", SPLIT_NEUTRAL)[0]


def split_map(g: Graph, map: str, factor: int) -> Graph:
    g, inner = _split(g, map, factor, f"split_map {map!r}", SPLIT_TAGGED)
    return tag_map(tag_map(g, map, "temporal"), inner, "spatial")


def _named(g: Graph) -> Graph:
    """``g`` with every variable named by loops.py's rule, as a new valid graph."""
    loops.rename(g)
    return _result(g)


def _split(g: Graph, map: str, factor: int, what: str, suffix: str) -> tuple[Graph, str]:
    """``split`` with the inner map id's ``suffix``: the graph and the inner map's id. The map
    keeps its piece k of its dimension, the inner map is piece k + 1, the pieces below move
    down one (loops.py)."""
    _split_site(g, map, what)
    if type(factor) is not int or factor < 1:
        raise SandboxError(f"{what}: factor {factor!r} must be a positive int")
    g = _copy(g)
    body, i, _ = _locate(g, map)
    node = body[i]
    begin = parse_dim(node.attrs["range"], what)[0]
    length = _length(node)
    n = _bound(g, length, what)
    tail = n % factor != 0
    var = node.attrs["var"]
    taken = _names(g)
    var_t, var_s = fresh(f"{var}_1", taken), fresh(f"{var}_2", taken)  # named below
    loops.ensure(node)
    dim, k = node.attrs[loops.DIM], node.attrs[loops.PIECE]
    loops.renumber(g, node, k, 1)
    ids = {nd.id for nd, _ in g.walk()}
    inner = Node(
        fresh(f"{map}{suffix}", ids),
        "map",
        attrs={"var": var_s, "range": f"0:{factor}", loops.DIM: dim, loops.PIECE: k + 1},
        body=node.body,
    )
    start = "" if begin == 0 else f"{begin} + "
    _substitute_body(inner.body, {var: f"{start}{factor} * {var_t} + {var_s}"})
    if factor == 1:  # one lane: the outer loop is the whole length, without ``// 1``
        firings = length
    else:
        firings = f"({length} + {factor - 1}) // {factor}" if tail else f"({length}) // {factor}"
    split = {"var": var, "range": node.attrs["range"]}  # for join_map
    if tail:  # the lanes past n are padding
        split["valid"] = expr.canonical(length)
    if node.attrs.get("loop.split"):  # split before: join_map gives its record back
        split["prior"] = node.attrs["loop.split"]
    node.attrs = {
        "var": var_t,
        "range": format_dim((0, expr.canonical(firings), 1)),
        **{k: v for k, v in node.attrs.items() if k not in ("var", "range")},
        "loop.split": split,
    }
    node.body = [inner]
    return _named(g), inner.id


def _names(g: Graph) -> set[str]:
    """The symbols, containers and map variables of ``g``: what a new name must avoid."""
    return set(g.symbols) | set(g.containers) | {n.attrs["var"] for n, _ in g.walk()
                                                  if n.kind == "map"}  # fmt: skip


# =============================================================================
# tag_map and untag_map
# =============================================================================

TAGS = ("temporal", "tile", "spatial")


def _tag_site(g: Graph, map: str, what: str) -> dict[str, Any]:
    """An untagged map."""
    node = _map_node(g, map, what)
    if "loop.kind" in node.attrs:
        raise SandboxError(f"{what}: already {node.attrs['loop.kind']}")
    return {"map": map}


def tag_map(g: Graph, map: str, kind: str) -> Graph:
    what = f"tag_map {map!r}"
    _tag_site(g, map, what)
    if kind not in TAGS:
        raise SandboxError(f"{what}: kind {kind!r} is not one of {list(TAGS)}")
    from .compose import retag  # a fused nest's level: both nests tagged (compose.py)

    again = retag(g, map, lambda h, m: tag_map(h, m, kind))
    if again is not None:
        return again
    g = _copy(g)
    node = g.node(map)
    loops.ensure(node)
    attrs: dict[str, Any] = {}
    for k, v in node.attrs.items():  # the kind before loop.split, as split_map writes them
        if k == "loop.split":
            attrs["loop.kind"] = kind
        attrs[k] = v
    node.attrs = {**attrs, "loop.kind": kind}
    return _named(g)


def _untag_site(g: Graph, map: str, what: str) -> dict[str, Any]:
    """A tagged map no bound unit is inside."""
    body, i, _ = _locate(g, map)
    node = body[i]
    if node.kind != "map" or "loop.kind" not in node.attrs:
        raise SandboxError(f"{what}: not a tagged map")
    inside = [n.id for n, outer in g.walk()
              if n.kind == "accelerated" and any(o is node for o in outer)]  # fmt: skip
    if inside:
        raise SandboxError(f"{what}: the bound unit {inside[0]!r} is inside it (unbind first)")
    return {"map": map}


def untag_map(g: Graph, map: str) -> Graph:
    """The inverse of tag_map: the map without its tag."""
    _untag_site(g, map, f"untag_map {map!r}")
    from .compose import retag  # a fused nest's level: both nests untagged (compose.py)

    again = retag(g, map, untag_map)
    if again is not None:
        return again
    g = _copy(g)
    node = g.node(map)
    loops.ensure(node)
    node.attrs = {k: v for k, v in node.attrs.items() if k != "loop.kind"}
    return _named(g)


# =============================================================================
# bind
# =============================================================================


def bind(
    g: Graph,
    node: str,
    brm: str,
    implementation: str,
    instance: str,
    params: Mapping[str, Any] | None = None,
    lane_maps: int = 1,
    csr: Sequence[str] | None = None,
) -> Graph:
    g = _copy(g)
    what = f"bind {node!r}"
    site = _bind_site(g, node, what, lane_maps)
    bound = _bind_check(g, site, brm, implementation, params, what, csr or ())
    return _bind_rewrite(g, site, bound, brm, implementation, instance, what)


@dataclass(frozen=True)
class _Site:
    """Where ``bind`` binds: the tasklet (a fused nest's two as one, ``pattern`` the node its
    ports are matched on), its spatial map and the firing loops around it, outermost first."""

    tasklet: Node
    pattern: Node
    smap: Node
    temporal: list[Node]
    copies: tuple[Node, ...] = ()  # spatial maps between the firing loops and the lanes
    lanes_out: tuple[Node, ...] = ()  # spatial maps around ``smap`` that are lanes with it

    @property
    def lane_maps(self) -> list[Node]:
        """The maps the lanes run over, outermost first: lane k of a unit over loops of n_1, ...,
        n_d is the index (k_1, ..., k_d) in row-major order."""
        return [*self.lanes_out, self.smap]

    @property
    def top(self) -> Node:
        """The outermost lane map, which the accelerated node replaces."""
        return self.lane_maps[0]


def _bind_params(g: Graph, node: str) -> dict[str, Any]:
    """bind's site: ``_bind_site``."""
    _bind_site(g, node, f"bind {node!r}")
    return {"node": node}


@dataclass(frozen=True)
class _Bound:
    """What ``bind`` checked: the BRM, connector -> port, the instance, the spatial map's
    variable and bound, the tasklet's memlets and its folding outputs."""

    brm: Any
    ports: dict[str, str]
    inst: Any
    var_s: str
    end: int  # the lanes, the product of the lane maps' bounds
    memlets: dict[str, Memlet]
    folds: set[str]
    code: str  # the matched code entry's
    scalars: dict[str, Memlet]  # slot -> the scalar operand it is read from (a CSR)
    op_type: str | None = None  # the op's type set by the kernel's casts, when not its inputs'
    broadcasts: frozenset[str] = frozenset()  # inputs read as one lane for all
    lane_ends: tuple[tuple[str, int], ...] = ()  # (variable, bound) of each lane map, outer first
    csrs: dict[str, int] | None = None  # slot -> a literal written into its CSR per task


def _bind_site(g: Graph, node: str, what: str, lane_maps: int = 1) -> _Site:
    """The match: the node is the only node of a spatial map, or a fused nest's spatial map;
    with ``lane_maps`` above 1 the spatial maps just around that, each of one node, are lanes
    with it; the spatial maps just around the lanes are its copies, every map further out
    temporal."""
    body, i, outer = _locate(g, node)
    if body[i].kind == "map":  # a fused nest's spatial map (fuse_map): its tasklets as one
        smap, found = body[i], fused_tree(body[i])
        if found is not None:
            tasklet, pattern_node = found[1], smap
        elif _lane_fold_map(smap):  # a spatial map of one folding tasklet (lane_accumulate)
            tasklet, pattern_node = smap.body[0], smap
        else:
            raise SandboxError(f"{what}: a map binds only as a fused nest, a spatial map of two "
                               "tasklets (fuse_map), or as a spatial map of one tasklet whose "
                               "output folds (a lane fold)")  # fmt: skip
    else:
        tasklet = pattern_node = body[i]
        smap = outer[-1] if outer else None
        if smap is None or smap.attrs.get("loop.kind") != "spatial" or len(smap.body or []) != 1:
            raise SandboxError(f"{what}: must be the only node of a spatial map (split the map "
                               "first)")  # fmt: skip
        outer = outer[:-1]
    outer = list(outer)
    if lane_maps < 1:
        raise SandboxError(f"{what}: lane_maps is {lane_maps}; the lanes run over one map or more")
    lanes_out: list[Node] = []  # NB (D220): a unit's lanes may run over several maps
    for _ in range(lane_maps - 1):
        m = outer.pop() if outer else None
        if m is None or m.attrs.get("loop.kind") != "spatial" or len(m.body or []) != 1:
            raise SandboxError(f"{what}: lane_maps = {lane_maps} takes the {lane_maps} spatial "
                               "maps around it, each the only node of the one outside it; tag "
                               "them spatial or bind with fewer")  # fmt: skip
        lanes_out.insert(0, m)
    copies: list[Node] = []  # NB (D217): spatial maps just outside the lanes are its copies
    while outer and outer[-1].attrs.get("loop.kind") == "spatial":
        copies.insert(0, outer.pop())
    temporal = list(outer)
    for m in temporal:
        kind = m.attrs.get("loop.kind")
        if kind == "tile":
            raise SandboxError(f"{what}: map {m.id!r} is a tile; tiles are not lowered yet")
        if kind is None:
            raise SandboxError(
                f"{what}: map {m.id!r} around it is untagged; the maps around the spatial map are "
                "its firing loops: tag it temporal with tag_map"
            )
        if kind == "spatial":
            raise SandboxError(
                f"{what}: map {m.id!r} around it is spatial but outside a firing loop; its "
                "copies sit inside every firing loop: interchange_map it inward"
            )
        if kind != "temporal":
            raise SandboxError(
                f"{what}: map {m.id!r} around it is {kind}; the maps around the spatial map are "
                "its firing loops, temporal: untag_map it, then tag_map it temporal"
            )
    for m in copies:
        if len(m.body or []) != 1:
            raise SandboxError(
                f"{what}: copy map {m.id!r} holds {len(m.body or [])} nodes; copies wrap one "
                "nest (split the map first)"
            )
        _length(m)  # a copy map runs from 0 by step 1
    return _Site(tasklet, pattern_node, smap, temporal, tuple(copies), tuple(lanes_out))


def bank_hint(g: Graph, site: _Site) -> int | None:
    """The rows a bank at ``site`` would take: where the output's index changes along
    temporal loops inside a loop it does not use (its sum), the product of those inner loops'
    counts; None where no bank fits or a count is not bound."""
    used = set().union(*(m.names for m in site.tasklet.outputs.values()))
    loops, k, rows = site.temporal, len(site.temporal), 1
    try:
        while k and loops[k - 1].attrs["var"] in used:
            k -= 1
            rows *= len(map_range(loops[k].attrs["range"], g.bound_symbols, loops[k].id))
    except (DfgError, ExprError, KeyError):
        return None
    if k == len(loops) or all(m.attrs["var"] in used for m in loops[:k]):
        return None
    return rows


def _lane_fold_map(m: Node) -> bool:
    """A spatial map whose body is one tasklet with a folding output: ``bind`` takes the map
    (patterns.py's ``lane_fold`` without a front op)."""
    kids = m.body or []
    return (
        m.attrs.get("loop.kind") == "spatial"
        and len(kids) == 1
        and kids[0].kind == "tasklet"
        and any(o.reduce is not None for o in kids[0].outputs.values())
    )


def _bind_check(g: Graph, site: _Site, brm: str, implementation: str,
                params: Mapping[str, Any] | None, what: str,
                csr: Sequence[str] = ()) -> _Bound:  # fmt: skip
    """The check: the BRM's ports match the tasklet's, their dtypes are accepted, it computes
    what the tasklet computes, and its lanes are the spatial bound (the design params: the
    lanes param from that bound, the rest given or default)."""
    from snax_forge.brm import BrmError, function_of

    try:
        b = load_brm(brm)
    except BrmError as e:
        raise SandboxError(f"{what}: {e}") from None
    conn_dtypes = {
        c: g.containers[m.data].dtype
        for c, m in (site.tasklet.inputs | site.tasklet.outputs).items()
    }
    site, casts = _without_casts(site, conn_dtypes, what)
    tasklet = site.tasklet
    given = dict(params or {})
    seeds = _bind_seeds(site, b, brm, given, what)
    scalars = _scalar_inputs(g, site, what)
    ports = match(site.pattern, b, conn_dtypes, frozenset(scalars))
    _check_port_dtypes(b, ports, conn_dtypes, what, tasklet)
    _bind_fold_op(b, site, given, what)
    if seeds:
        given[SEED] = 1  # the seed's port, on the seed's element (_bind_rewrite)
    names = _scalar_names(b, scalars)
    entry, ports, slots = _bind_entry(b, brm, tasklet, ports, names, given, what)
    _check_port_dtypes(b, ports, conn_dtypes, what, tasklet)  # the entry's assignment
    computes = _computes(tasklet, ports, names)
    op_type, cast_op_type = _op_types(tasklet, ports, conn_dtypes, casts)
    from_scalar = _bind_slots(b, brm, entry, tasklet, ports, slots, names, conn_dtypes, given,
                              computes, cast_op_type or op_type, what)  # fmt: skip
    lane_ends, end, memlets, folds, broadcasts = _bind_lanes(
        g, site, b, ports, given, _lanewise(b, implementation), what
    )
    csrs = _bind_csrs(csr, entry.code, slots, given, from_scalar, what)
    try:
        inst = b.resolve(implementation, given, [*from_scalar, *csrs])
        function_of(inst)  # the params its kind refuses (simd's d not a power of two)
    except BrmError as e:
        raise SandboxError(f"{what}: {e}") from None
    if inst.code != entry.code:  # a slot given that the matched entry leaves unset
        extra = [k for k in b.all_slots() if k in inst.params and k not in slots]
        raise SandboxError(
            f"{what}: {', '.join(f'{k} = {inst.params[k]!r}' for k in extra)} given, but the "
            f"tasklet computes {computes!r}, {brm!r}'s {entry.code!r}, which leaves "
            f"{' and '.join(extra)} unset"
        )
    lane_port = next(ports[c] for c in memlets if c not in folds | broadcasts)
    if inst.lanes(lane_port) != end:
        raise SandboxError(f"{what}: the BRM has {inst.lanes(lane_port)} lanes, the map {end}")
    for c in folds:
        if inst.lanes(ports[c]) != 1:
            raise SandboxError(
                f"{what}: {c} folds every lane into one, port {ports[c]!r} has "
                f"{inst.lanes(ports[c])} lanes"
            )
    kept = cast_op_type if cast_op_type != op_type else None
    return _Bound(b, ports, inst, lane_ends[-1][0], end, memlets, folds, entry.code, from_scalar,
                  kept, frozenset(broadcasts), lane_ends, csrs or None)  # fmt: skip


def _bind_csrs(
    csr: Sequence[str],
    code: str,
    slots: Mapping[str, Any],
    given: dict[str, Any],
    from_scalar: Mapping[str, Memlet],
    what: str,
) -> dict[str, int]:
    """The slots ``csr`` names, taken out of ``given``: each a literal of the matched entry's
    code, written into its CSR per task, so binds that differ only there share one
    unit. d stays a power of two: the unit shifts by it."""
    out: dict[str, int] = {}
    for k in csr:
        if k in from_scalar:
            raise SandboxError(f"{what}: csr names {k}, which the tasklet reads from the scalar "
                               f"{from_scalar[k].data}: a CSR already")  # fmt: skip
        if type(slots.get(k)) is not int:
            raise SandboxError(f"{what}: csr names {k}, no literal slot of the code {code!r}")
        v = given.pop(k)
        if k == "d" and (v <= 0 or v & (v - 1)):
            raise SandboxError(f"{what}: d = {v} is not a power of two: the unit divides by "
                               "shifting")  # fmt: skip
        out[k] = v
    return out


def _bind_fold_op(b: Any, site: _Site, given: dict[str, Any], what: str) -> None:
    """A reduce BRM whose pattern takes several ops (accumulate's add or max) gets its ``op``
    param from the fold the tasklet does; one given that differs is refused."""
    if b.pattern.family != "reduce" or len(reduce_ops(b.pattern.attrs)) < 2:
        return
    (m,) = site.tasklet.outputs.values()
    op = m.reduce.op
    if given.get("op", op) != op:
        raise SandboxError(f"{what}: op = {given['op']!r} given, but the tasklet folds with "
                           f"{op!r}")  # fmt: skip
    given["op"] = op


def _lanewise(b: Any, implementation: str) -> bool:
    """Whether the implementation's datapath computes each lane on its own (``gen``'s
    registry), so an input may be a broadcast."""
    from snax_forge.gen.blocks import DATAPATHS  # gen imports brm

    impl = b.implementations.get(implementation)
    if impl is None or impl.binding is None:
        return False
    dp = DATAPATHS.get(impl.binding.get("datapath"))
    return dp is not None and dp.lanewise


def _without_casts(site: _Site, conn_dtypes: Mapping[str, str],
                   what: str) -> tuple[_Site, dict[str, str]]:  # fmt: skip
    """The site with its tasklets' value casts stripped (a copy: the graph keeps them, and
    ``replaced`` with them), and the dtype each input connector of the bound tasklet is cast
    to. A cast that does not hold every value of its input (int32 to int8, int8 to uint32) is
    refused: the datapaths only extend. A cast of an output's whole value is dropped when it is
    as wide as the output, whose own wrap gives the same bits, and refused when
    narrower."""
    try:
        _, casts = expr.strip_casts(site.tasklet.attrs["code"], what)
    except ExprError as e:
        raise SandboxError(str(e)) from None
    if not casts:
        return site, {}
    for c in [c for c in casts if c in site.tasklet.outputs]:
        dt = casts.pop(c)
        if np.dtype(dt).itemsize < np.dtype(conn_dtypes[c]).itemsize:
            raise SandboxError(f"{what}: the cast {dt}(...) of output {c} ({conn_dtypes[c]}) "
                               f"wraps its value narrower than the output; the hardware wraps "
                               f"only into the output's dtype: drop the cast or give {c} "
                               f"the dtype {dt}")  # fmt: skip
    for c, dt in casts.items():
        if not np.can_cast(conn_dtypes[c], dt, "safe"):
            raise SandboxError(f"{what}: the cast {dt}({c}) of {conn_dtypes[c]} does not hold "
                               f"every value of its input; the hardware only extends: cast to a "
                               f"type that holds {conn_dtypes[c]}")  # fmt: skip

    def strip(n: Node) -> Node:
        n = Node.from_dict(n.to_dict(), n.id)
        for t in _tasklets(n):
            t.attrs["code"] = expr.strip_casts(t.attrs["code"], what)[0]
        return n

    pattern = strip(site.pattern)
    if site.pattern is site.tasklet:
        tasklet = pattern
    elif (found := fused_tree(pattern)) is not None:
        tasklet = found[1]
    else:  # a lane fold: the spatial map of one tasklet
        tasklet = pattern.body[0]
    return _Site(tasklet, pattern, site.smap, site.temporal, site.copies, site.lanes_out), casts


def _tasklets(n: Node) -> list[Node]:
    """``n`` if it is a tasklet, and every tasklet under it."""
    out = [n] if n.kind == "tasklet" else []
    for k in n.body or []:
        out += _tasklets(k)
    return out


def _op_types(tasklet: Node, ports: Mapping[str, str], conn_dtypes: Mapping[str, str],
              casts: Mapping[str, str]) -> tuple[str | None, str | None]:  # fmt: skip
    """The op's type from its array inputs' containers (NumPy's result type) and, with
    casts, from the casts' types (None without); None where there is no integer result type."""
    from snax_forge.brm import result_type

    ins = [c for c in tasklet.inputs if c in ports]

    def rt(dts: list[str]) -> str | None:
        try:
            return result_type(dts)
        except ValueError:
            return None  # no integer result type: check_dtypes refused it above

    plain = rt([conn_dtypes[c] for c in ins]) if ins else None
    cast = rt([casts.get(c, conn_dtypes[c]) for c in ins]) if casts and ins else None
    return plain, cast


def _bind_seeds(site: _Site, b: Any, brm: str, given: Mapping[str, Any],
                what: str) -> dict[str, Memlet]:  # fmt: skip
    """The fold's seeds, checked against the BRM's seed port and a given ``seed``."""
    seeds = _seeds(site)
    given_seed = given.get(SEED)
    if seeds and not any(p.name == SEED for p in b.interface.ports):
        (s,) = seeds.values()
        raise SandboxError(f"{what}: the fold is seeded from {s.data}; {brm!r} has no seed port "
                           "(TreeAccumulate, SerialAccumulate and Mac take one): unfuse_seed "
                           "first")  # fmt: skip
    if given_seed is not None and given_seed != int(bool(seeds)):
        raise SandboxError(f"{what}: seed = {given_seed!r} given, but the fold is "
                           f"{'seeded' if seeds else 'not seeded'} (fuse_seed sets it)")  # fmt: skip
    return seeds


def _bind_entry(b: Any, brm: str, tasklet: Node, ports: dict[str, str], names: dict[str, str],
                given: dict[str, Any], what: str) -> tuple[Any, dict[str, str], dict[str, Any]]:  # fmt: skip
    """The BRM's code entry that computes what the tasklet computes, its ports and slots; its
    params go into ``given``, refused where a given one differs."""
    entries = b.function.entries()
    if not entries:
        raise SandboxError(f"{what}: brm {brm!r} does not say what it computes (function.code)")
    entry, ports, slots = _entry(b, entries, ports, tasklet, names, given)
    if entry is None:
        computes = _computes(tasklet, ports, names)
        listed = (
            repr(entries[0].code)
            if isinstance(b.function.code, str)
            else "one of " + ", ".join(f"{e.code!r} ({_params_text(e.params)})" for e in entries)
        )
        raise SandboxError(
            f"{what}: the tasklet computes {computes!r} on the BRM's ports, {brm!r} computes "
            f"{listed}"
        )
    computes = _computes(tasklet, ports, names)
    for k, v in entry.params.items():
        if k in given and given[k] != v:
            raise SandboxError(
                f"{what}: {k} = {given[k]!r} given, but the tasklet computes {computes!r}, "
                f"{brm!r}'s code at {k} = {v!r}"
            )
        given[k] = v
    return entry, ports, slots


def _bind_slots(b: Any, brm: str, entry: Any, tasklet: Node, ports: dict[str, str],
                slots: dict[str, Any], names: dict[str, str], conn_dtypes: dict[str, Any],
                given: dict[str, Any], computes: str, op_type: str | None,
                what: str) -> dict[str, Memlet]:  # fmt: skip
    """The entry's slots: a literal goes into ``given`` (it must fit ``op_type``), a scalar
    operand is read from its container; the latter returned by slot."""
    from snax_forge.brm import fits

    from_scalar: dict[str, Memlet] = {}
    for k, v in slots.items():
        if isinstance(v, str):  # a scalar operand: the slot is read from its container (a CSR)
            c = names[v]
            m = tasklet.inputs[c]
            if k in given:
                raise SandboxError(
                    f"{what}: {k} = {given[k]!r} given, but the tasklet computes {computes!r}, "
                    f"{brm!r}'s {entry.code!r} with its slot {k} from the scalar {m.data}"
                )
            dt = conn_dtypes[c]
            if op_type is not None and not np.can_cast(dt, op_type, "safe"):
                raise SandboxError(
                    f"{what}: {k} reads the scalar {m.data}, {dt}, which the op type {op_type} "
                    "does not hold (NumPy's result type of the input ports' dtypes or casts)"
                )
            from_scalar[k] = m
            continue
        if k in given and given[k] != v:
            raise SandboxError(
                f"{what}: {k} = {given[k]!r} given, but the tasklet computes {computes!r}, "
                f"{brm!r}'s {entry.code!r} at its slot {k} = {v!r}"
            )
        if op_type is not None and not fits(v, op_type):
            raise SandboxError(
                f"{what}: {k} = {v} does not fit the op type {op_type} (NumPy's result type of "
                "the input ports' dtypes or casts; the literal is weak, NEP 50)"
            )
        given[k] = v
    return from_scalar


def _bind_lanes(g: Graph, site: _Site, b: Any, ports: dict[str, str], given: dict[str, Any],
                lanewise: bool, what: str,
                ) -> tuple[tuple[tuple[str, int], ...], int, dict[str, Memlet], set[str],
                           set[str]]:  # fmt: skip
    """Each lane map's variable and bound, the lanes (their product), the bound memlets, the
    folding outputs and the broadcast inputs; the lanes param set to the lanes in ``given``.
    An input that does not use the spatial variables is a broadcast on a ``lanewise`` datapath,
    one lane given to all, and refused on any other; a memlet uses all of them or none."""
    tasklet = site.tasklet
    lane_ends = []
    for smap in site.lane_maps:
        begin, e, step = parse_dim(smap.attrs["range"], what)
        if begin != 0 or step != 1:
            raise SandboxError(
                f"{what}: the spatial map must run over 0:<end>, not {smap.attrs['range']}"
            )
        # a symbol (tag_map spatial on an unsplit map) at its value
        lane_ends.append((smap.attrs["var"], _bound(g, e, what)))
    end = int(np.prod([e for _, e in lane_ends]))
    lane_vars = {v for v, _ in lane_ends}
    var_s = " and ".join(repr(v) for v, _ in lane_ends)
    memlets = {c: m for c, m in (tasklet.inputs | tasklet.outputs).items() if c in ports}
    for c, m in memlets.items():
        if m.names & lane_vars and not lane_vars <= m.names:
            raise SandboxError(f"{what}: {c} {m.data}{m.subset} uses "
                               f"{sorted(m.names & lane_vars)} of the lane variables "
                               f"{sorted(lane_vars)}; a port's lanes run over all of them or none "
                               "(bind with fewer lane_maps)")  # fmt: skip
    # a folding output that does not use the spatial variable takes one lane
    folds = {c for c, m in tasklet.outputs.items()
             if m.reduce is not None and not m.names & lane_vars}  # fmt: skip
    broadcasts = set()
    for c, m in memlets.items():
        if c in folds or m.names & lane_vars:
            continue
        if c in tasklet.inputs and lanewise:
            broadcasts.add(c)
            continue
        raise SandboxError(
            f"{what}: {c} {m.data}{m.subset} does not use the spatial variable {var_s}"
            + (
                "; only an input of a datapath whose lanes compute on their own (SimdLanes, "
                "Mac) is read as a broadcast, one lane for all of them: bind it as mac or simd"
                if c in tasklet.inputs
                else ""
            )
        )
    lanes = {b.port(ports[c]).lanes for c in memlets if c not in folds}
    if len(lanes) != 1:
        raise SandboxError(
            f"{what}: the BRM's ports have different lanes {sorted(map(str, lanes))}"
        )
    (lanes_v,) = lanes
    if expr.is_name(lanes_v):
        if lanes_v in given and given[lanes_v] != end:
            raise SandboxError(
                f"{what}: {lanes_v} = {given[lanes_v]} given, the spatial bound is {end}"
            )
        given[lanes_v] = end
    return tuple(lane_ends), end, memlets, folds, broadcasts


def _seeds(site: _Site) -> dict[str, Any]:
    """The seeded folds under the bind's site (seed.py's ``fuse_seed``): connector -> its
    reduce's seed, over every tasklet of the spatial map (a fused nest's second too)."""
    found = {}
    for t in [site.tasklet, *(n for n in site.smap.body or [] if n.kind == "tasklet")]:
        for c, m in t.outputs.items():
            if m.reduce is not None and m.reduce.seed is not None:
                found[c] = m.reduce.seed
            elif m.reduce is not None and m.reduce.carry:  # its own output
                found[c] = Seed(m.data, tuple(m.subset))
    return found


def _carried(site: _Site) -> bool:
    """Whether the bind's fold is carried: its seed is its own output."""
    return any(m.reduce is not None and m.reduce.carry
               for t in [site.tasklet, *(n for n in site.smap.body or [] if n.kind == "tasklet")]
               for m in t.outputs.values())  # fmt: skip


def _scalar_inputs(g: Graph, site: _Site, what: str) -> dict[str, Memlet]:
    """The tasklet's scalar operands: each input whose memlet names no variable of the maps
    around it (the same element every firing), on a kernel's scalar argument (``sdfg.scalar``),
    which goes to a slot, not a port; such an input on any other container is refused,
    naming it. An input on a scalar whose subset uses a map variable stays an array input."""
    variables = {m.attrs["var"] for m in [*site.temporal, *site.copies, *site.lane_maps]}
    out: dict[str, Memlet] = {}
    for c, m in site.tasklet.inputs.items():
        if m.names & variables:
            continue
        if SCALAR not in g.containers[m.data].attrs:
            raise SandboxError(
                f"{what}: {c} reads {m.data}{m.subset}, the same element in every firing; a "
                f"slot takes a kernel's scalar argument (sdfg.scalar), and {m.data} is not one"
            )
        out[c] = m
    return out


def _scalar_names(b: Any, scalars: Mapping[str, Memlet]) -> dict[str, str]:
    """Each scalar operand's name in the code ``bind`` matches: its container's (``alpha``), or
    with ``_s`` appended while that is a port's or a design param's name; name -> connector.
    Two connectors on one container share the name: they read the same element."""
    taken = {p.name for p in b.interface.ports} | set(b.params("design"))
    out: dict[str, str] = {}
    for c, m in scalars.items():
        name = m.data
        while name in taken:
            name = f"{name}_s"
        out.setdefault(name, c)
    return out


def _computes(tasklet: Node, ports: Mapping[str, str], names: Mapping[str, str]) -> str:
    """The tasklet's code on the BRM's ports, a scalar operand under its name (``_scalar_names``)."""
    by_conn = {tasklet.inputs[c].data: n for n, c in names.items()}
    rename = dict(ports) | {c: by_conn[m.data] for c, m in tasklet.inputs.items()
                            if c not in ports and m.data in by_conn}  # fmt: skip
    return expr.rename_code(tasklet.attrs["code"], rename)


def _check_port_dtypes(b: Any, ports: Mapping[str, str], conn_dtypes: Mapping[str, str],
                       what: str, tasklet: Node) -> None:  # fmt: skip
    """``check_dtypes`` on the ports' dtypes and the tasklet's code on the ports (a scalar
    operand under a name of its own, unbounded)."""
    from snax_forge.brm import accepted, check_dtypes

    dtypes = {p: conn_dtypes[c] for c, p in ports.items()}
    names = {c: ports.get(c, f"scalar_{c}") for c in tasklet.inputs | tasklet.outputs}
    code = expr.rename_code(tasklet.attrs["code"], names)
    if refused := check_dtypes(b, dtypes, code):
        raise SandboxError(
            f"{what}: {'; '.join(refused)}; accepted output dtypes for these inputs: "
            f"{accepted(b, dtypes)}"
        )


def _entry(b: Any, entries: list[Any], ports: Mapping[str, str], tasklet: Node,
           names: Mapping[str, str], given: Mapping[str, Any],
           ) -> tuple[Any, dict[str, str], dict[str, int | str]]:  # fmt: skip
    """The first code entry whose present ports (at the defaults, ``given`` and its params) take
    the tasklet's array inputs, in some assignment, and whose code is the tasklet's on them up
    to its slots (``expr.unify``, a slot an int or a scalar operand's name, ``names``): the
    entry, connector -> port, and the slot values; or ``(None, ports, {})``. The matcher's
    assignment (the inputs in the order they first appear onto the ports in order) is tried on
    every entry first, then every other assignment, entry by entry: a blur's ``a + 2 b + c``
    takes the entry that scales b before one that scales a with the inputs swapped."""
    arrays = [c for c in ports if c in tasklet.inputs]
    outs = {c: p for c, p in ports.items() if c in tasklet.outputs}
    for in_order in (True, False):
        for e in entries:
            present = b.present(b.defaults() | dict(given) | e.params)
            ins = [p.name for p in present if p.direction == "in" and p.name != SEED]
            if {p.name for p in present if p.direction == "out"} != set(outs.values()):
                continue
            if len(ins) != len(arrays):
                continue
            for perm in [tuple(ins)] if in_order else itertools.permutations(ins):
                mapping = dict(zip(arrays, perm, strict=True)) | outs
                found = expr.unify(e.code, _computes(tasklet, mapping, names), b.slots(e), names)
                if found is not None:
                    return e, mapping, found
    return None, dict(ports), {}


def _params_text(params: Mapping[str, Any]) -> str:
    """A code entry's params as the refusals write them: ``op = 'add'``."""
    return ", ".join(f"{k} = {v!r}" for k, v in params.items()) or "any params"


def _bind_rewrite(g: Graph, site: _Site, bound: _Bound, brm: str, implementation: str,
                  instance: str, what: str) -> Graph:  # fmt: skip
    """The rewrite: each memlet's spatial variable becomes the lanes' range (a fold's last
    index one lane), its order checked against the BRM's nest unless the port is a stream,
    and the spatial map replaced by the accelerated node."""
    from snax_forge.brm import memlet_ordered, task_nest

    tasklet, smap, temporal = site.tasklet, site.smap, site.temporal
    b, ports, inst, folds = bound.brm, bound.ports, bound.inst, bound.folds
    counts = [_bound(g, _length(m), what) for m in temporal]
    n = int(np.prod(counts, dtype=int))
    loops = [(m.attrs["var"], k) for m, k in zip(temporal, counts, strict=True)]
    with_seed = {ports[c]: (m, b.port(ports[c]).rate) for c, m in bound.memlets.items()}
    for seed in _seeds(site).values():  # one beat per job, as its fold's output
        with_seed[SEED] = (Memlet(seed.data, list(seed.subset)), b.port(SEED).rate)
    banks = {
        p: inst.params["rows"]
        for p in with_seed
        if inst.params.get("rows", 1) > 1 and (b.port(p).direction == "out" or p == SEED)
    }  # a bank's output a beat a row, and a seeded bank's seed
    carried = (
        {SEED, *(p for p in with_seed if b.port(p).direction == "out")} if _carried(site) else ()
    )
    try:
        rates = named_rates(with_seed, loops, what, banks, carried)
    except DfgError as e:
        raise SandboxError(str(e)) from None
    task = {"n": n} | rates
    by_nest = not memlet_ordered(b)  # stream: the memlet is the order, no nest to check
    new_in: dict[str, Memlet] = {}
    new_out: dict[str, Memlet] = {}
    for side, conns, out in (
        ("inputs", tasklet.inputs, new_in),
        ("outputs", tasklet.outputs, new_out),
    ):
        for c, m in conns.items():
            if c not in ports:  # a scalar operand: its slot's connector, below
                continue
            port = ports[c]
            nest = None
            if by_nest:
                try:
                    nest = task_nest(inst, port, task)
                except ValueError as e:
                    raise SandboxError(f"{what}: {e}") from None
            if c in folds or c in bound.broadcasts:  # one lane: the last index a range of one
                dims = [*m.subset[:-1], _one_lane(m.subset[-1], f"{what}.{side}.{c}")]
                out[port] = Memlet(m.data, dims)
                beats = [lp for lp in temporal if lp.attrs["var"] in m.names]
                if nest is not None:
                    _check_order(g, m, beats, None, nest.indices(), f"{what} port {port!r}",
                                 site.copies)  # fmt: skip
                continue
            out[port] = Memlet(m.data, _lanes_dims(m, bound.lane_ends, f"{what}.{side}.{c}"))
            if nest is not None:
                _check_order(g, m, temporal, site.lane_maps, nest.indices(),
                             f"{what} port {port!r}", site.copies)  # fmt: skip
    for seed in _seeds(site).values():  # the seed's elements, its fold's output's lanes
        sm = Memlet(seed.data, list(seed.subset))
        if bound.var_s in sm.names:  # a lane fold's (Mac): the lanes' range
            new_in[SEED] = Memlet(seed.data, _lanes_dims(sm, bound.lane_ends, f"{what}.seed"))
        else:  # a fold that sums its lanes: one lane
            new_in[SEED] = Memlet(seed.data, [*sm.subset[:-1], _one_lane(sm.subset[-1],
                                                                          f"{what}.seed")])  # fmt: skip
    for slot, m in bound.scalars.items():  # a slot read from a scalar: a connector of its name
        new_in[slot] = Memlet(m.data, list(m.subset))
    for m in (*new_in.values(), *new_out.values()):
        m.map_dims(_symbol_coefficients(g, what))
    acc = Node(
        tasklet.id,
        "accelerated",
        inputs=new_in,
        outputs=new_out,
        attrs={
            "instance": instance,
            "brm": brm,
            "implementation": implementation,
            "code": bound.code,
            "params": dict(inst.params),
            "replaced": site.top.to_dict(),  # for unbind
        },
        body=[],
    )
    if bound.op_type is not None:  # the kernel's casts set the op's type
        acc.attrs["opType"] = bound.op_type
    if bound.csrs:  # literals written into their CSRs per task
        acc.attrs[CSRS] = dict(bound.csrs)
    if _carried(site):  # the seed is its own output, the first visit the identity
        acc.attrs["carry"] = True
    marks = tasklet.attrs.get(TRANSPOSE, {})  # mark_transpose's, onto the port (transpose.py)
    if any(c in ports for c in marks):
        acc.attrs[TRANSPOSE] = {ports[c]: list(p) for c, p in marks.items() if c in ports}
    fused = site.pattern is smap and fused_tree(smap) is not None
    if fused and (taken := _take_locals(g, smap)):  # a fused nest's local value
        acc.attrs["locals"] = taken  # goes with its two tasklets
    parent_body, j, _ = _locate(g, site.top.id)
    parent_body[j] = acc
    return _result(g)


def _take_locals(g: Graph, smap: Node) -> list[dict[str, Any]]:
    """The fused nest's local values (``loop.local``: each tasklet's output but the last's,
    which only the fused tasklets name) taken out of the graph, each with its index among the
    containers, for ``unbind`` to put back."""
    found = fused_tree(smap)
    assert found is not None  # _bind_site took the map as a fused nest
    names = list(g.containers)
    out = []
    for t in found[0][:-1]:
        (m,) = t.outputs.values()
        if "loop.local" in g.containers[m.data].attrs:
            out.append((names.index(m.data), m.data))
    taken = [{"name": n, "index": i, "container": g.containers[n].to_dict()} for i, n in out]
    for _, n in out:
        del g.containers[n]
    return taken


def _length(m: Node) -> str:
    begin, end, step = parse_dim(m.attrs["range"], m.id)
    if step != 1:
        raise SandboxError(f"map {m.id!r}: a temporal map with a step is not bound yet")
    return end if begin == 0 else f"({end}) - ({begin})"


def _symbol_coefficients(g: Graph, what: str) -> Callable[[Any], Any]:
    """A dimension whose loop variable is multiplied by symbols (a head's columns,
    ``i * (D // 4)``) at the recipe's sizes, so its firing loops' strides are ints
    (connect.temporal, LOWER); any other dimension as it is."""
    symbols = g.bound_symbols

    def fold(d: Any) -> Any:
        parts = parse_dim(d, what)
        variables = sorted(set().union(*(expr.names(str(p)) for p in parts)) - set(g.symbols))
        try:
            for p in parts[:2]:
                expr.linear(p, variables)
        except expr.ExprError:
            return format_dim(tuple(_affine(expr.substitute(p, symbols), variables)
                                    for p in parts))  # fmt: skip
        return d

    return fold


def _affine(v: Any, variables: Sequence[str]) -> Any:
    """``v`` written as its constant plus each variable times its int coefficient."""
    const, co = expr.linear(v, variables)
    terms = [f"{k} * {x}" for x, k in co.items() if k] + ([str(const)] if const != 0 else [])
    return expr.canonical(" + ".join(terms) or "0")


def _one_lane(d: Any, what: str) -> Any:
    """An index as the range of one lane, ``c`` -> ``c:c + 1``."""
    parts = parse_dim(d, what)
    if len(parts) != 1:
        raise SandboxError(f"{what}: {d!r} is already a range")
    return format_dim((parts[0], expr.canonical(f"({parts[0]}) + 1"), 1))


def _lanes_dims(m: Memlet, lane_ends: Sequence[tuple[str, int]], what: str) -> list[Any]:
    """The memlet with the one dimension over each lane map's variable as its range; the
    other dimensions (a row index in 2-D) stay as they are. Lane maps index dimensions of their
    own, so each range is one lane map's."""
    dims = list(m.subset)
    taken: set[int] = set()
    for var, lanes in lane_ends:
        over = [k for k, d in enumerate(m.subset) if var in dim_names(d)]
        if len(over) != 1 or over[0] in taken:
            raise SandboxError(
                f"{what}: {m.data}{m.subset} uses the spatial variable {var!r} in {len(over)} "
                "dimensions"
                + (" or one another lane variable uses" if over else "")
                + "; each lane variable runs along a dimension of its own"
            )
        taken.add(over[0])
        dims[over[0]] = _lanes_dim(dims[over[0]], var, lanes, what)
    return dims


def _lanes_dim(d: Any, var: str, lanes: int, what: str) -> Any:
    """A dimension over the spatial variable as the range of the lanes."""
    parts = parse_dim(d, what)
    if len(parts) != 1:
        raise SandboxError(f"{what}: {d!r} is already a range")
    try:
        const, coeff = expr.linear(parts[0], [var])
    except ExprError as e:
        raise SandboxError(f"{what}: {e}") from None
    c = coeff[var]
    if c == 0:
        raise SandboxError(f"{what}: {d!r} does not use the spatial variable {var!r}")
    if c < 0:
        raise SandboxError(f"{what}: {d!r} runs the lanes backwards")
    return format_dim((const, expr.canonical(f"{const} + {c * lanes}"), c))


def _check_order(
    g: Graph,
    m: Memlet,
    temporal: list[Node],
    smap: Node | Sequence[Node] | None,
    want: np.ndarray,
    what: str,
    copies: tuple[Node, ...] = (),
) -> None:
    """The memlet over the temporal maps and the lanes gives the nest's order.

    ``smap`` None: a folding output, one lane, over the temporal maps its
    memlet uses (one beat per T firings). Each copy's order is its own: checked on the
    first copy, the others moved by their copy variables.
    """
    env: dict[str, Any] = dict(g.bound_symbols)
    env |= {c.attrs["var"]: 0 for c in copies}
    lane_maps = [] if smap is None else [smap] if isinstance(smap, Node) else list(smap)
    loops = [*temporal, *lane_maps]
    for d, lp in enumerate(loops):
        try:
            values = np.array(map_range(lp.attrs["range"], g.bound_symbols, lp.id))
        except ExprError as e:
            raise SandboxError(f"{what}: {e} (bind the symbol in the recipe)") from None
        shape = [1] * len(loops)
        shape[d] = len(values)
        env[lp.attrs["var"]] = values.reshape(shape)
    full = tuple(len(np.asarray(env[lp.attrs["var"]]).reshape(-1)) for lp in loops)
    lanes = int(np.prod(full[len(temporal) :]))
    got = np.stack(
        [np.broadcast_to(np.asarray(expr.evaluate(dim, env)), full) for dim in m.subset], axis=-1
    ).reshape(-1, lanes, len(m.subset))
    if got.shape != want.shape or not np.array_equal(got - got[0, 0], want - want[0, 0]):
        raise SandboxError(f"{what}: the memlet {m.data}{m.subset} does not give the BRM's order")


# =============================================================================
# unbind and join_map: the inverses
# =============================================================================


def _unbind_site(g: Graph, node: str, what: str) -> dict[str, Any]:
    """An accelerated node that records what it replaced, on no link."""
    body, i, _ = _locate(g, node)
    acc = body[i]
    if acc.kind != "accelerated":
        raise SandboxError(f"{what}: a {acc.kind!r} is not an accelerated node")
    if acc.attrs.get("replaced") is None:
        raise SandboxError(f"{what}: it records nothing it replaced (written by hand?)")
    inst = acc.attrs["instance"]
    linked = [n.attrs["container"] for n, _ in g.walk()
              if n.kind == "link" and inst in (n.attrs["from"], n.attrs["to"])]  # fmt: skip
    if linked:
        raise SandboxError(
            f"{what}: its instance {inst!r} is on the link of {linked} (unlink first)"
        )
    return {"node": node}


def unbind(g: Graph, node: str) -> Graph:
    """The accelerated node ``node`` replaced by the subtree ``bind`` replaced."""
    what = f"unbind {node!r}"
    _unbind_site(g, node, what)
    g = _copy(g)
    body, i, _ = _locate(g, node)
    taken = body[i].attrs.get("locals", [])
    body[i] = Node.from_dict(body[i].attrs["replaced"], what)
    if taken:  # a fused nest's local values back where they were among the containers
        items = list(g.containers.items())
        for rec in sorted(taken, key=lambda r: r["index"]):
            items.insert(rec["index"], (rec["name"], Container.from_dict(rec["container"], what)))
        g.containers = dict(items)
    return _result(g)


def _join_site(g: Graph, map: str, what: str) -> dict[str, Any]:
    """A map with ``loop.split`` whose only child is a map."""
    body, i, _ = _locate(g, map)
    outer = body[i]
    if outer.kind != "map" or outer.attrs.get("loop.split") is None:
        raise SandboxError(f"{what}: not a map split by split or split_map (no loop.split)")
    kids = outer.body or []
    if len(kids) != 1 or kids[0].kind != "map":
        raise SandboxError(f"{what}: its only child must be the inner map (unbind first)")
    if kids[0].attrs.get("loop.split") is not None:
        raise SandboxError(f"{what}: its inner piece {kids[0].id!r} was split since (join_map "
                           f"{kids[0].id!r} first)")  # fmt: skip
    dim, inner = outer.attrs.get(loops.DIM), kids[0].attrs.get(loops.DIM)
    if dim is not None and inner != dim:
        raise SandboxError(f"{what}: its only child {kids[0].id!r} is a piece of {inner!r}, not "
                           f"of {dim!r}; join_map joins a map and its inner piece "
                           "(interchange_map them back first)")  # fmt: skip
    return {"map": map}


def join_map(g: Graph, map: str) -> Graph:
    """The inverse of split: a split map and its inner map become the map they were.

    Needs ``loop.split`` (the var and range before the split) and the
    inner map as the outer map's only child, whatever their tags; the
    joined map has none, and takes back its record before (``prior``). Every
    index under it is written back over the old variable: split's own
    ``b + f * v_t + v_s`` wherever it still stands becomes ``v`` (the text
    before the split), and any other index affine in the two, ``k + c * (b + f
    * v_t + v_s)`` (one a later transform rewrote), becomes ``k + c * v``; an
    index in another form is an error, since it is not what split wrote. The
    variables are then named again by dfg/loops.py's rule.
    """
    what = f"join_map {map!r}"
    _join_site(g, map, what)
    g = _copy(g)
    body, i, _ = _locate(g, map)
    outer = body[i]
    split = outer.attrs["loop.split"]
    (inner,) = outer.body
    v_t, v_s = outer.attrs["var"], inner.attrs["var"]
    named = loops.DIM in outer.attrs  # renamed by the rule below, else the recorded name
    var = fresh(f"{split['var']}_joined", _names(g)) if named else split["var"]
    begin, _, _ = parse_dim(split["range"], what)
    b0, factor, step = parse_dim(inner.attrs["range"], what)
    if b0 != 0 or step != 1 or type(factor) is not int:
        raise SandboxError(f"{what}: the inner map must run over 0:<int>")

    start = "" if begin == 0 else f"{begin} + "
    wrote = ast.dump(ast.parse(f"{start}{factor} * {v_t} + {v_s}", mode="eval").body)

    def back(part: Any) -> Any:
        exact = _unsplit(part, wrote, var, {v_t, v_s})
        if exact is not None:  # split's own expression, as it wrote it: the old text
            return exact
        try:
            const, co = expr.linear(part, [v_t, v_s])
        except ExprError as e:
            raise SandboxError(f"{what}: {e}") from None
        c = co[v_s]
        if co[v_t] != factor * c:
            raise SandboxError(f"{what}: {part!r} is not an index split_map wrote")
        if c == 0:
            return part
        k = expr.linear(f"({const}) - {c} * ({begin})", [])[0]
        term = var if c == 1 else f"-{var}" if c == -1 else f"{c} * {var}"
        if k == 0:
            return expr.canonical(term)
        if type(k) is int and k < 0:
            return expr.canonical(f"{term} - {-k}")
        return expr.canonical(f"{term} + {k}")

    def back_dim(d: Any) -> Any:
        return format_dim(tuple(back(p) for p in parse_dim(d, what)))

    _map_dims(inner.body or [], back_dim)
    prior = split.get("prior")  # the record before this split, where it was
    rest = {k: prior if k == "loop.split" else v for k, v in outer.attrs.items()
            if k not in ("var", "range", "loop.kind") and (k != "loop.split" or prior)}  # fmt: skip
    body[i] = Node(
        outer.id, "map", attrs={"var": var, "range": split["range"], **rest}, body=inner.body
    )
    if named:  # the inner piece is gone: the pieces below it move up one
        loops.renumber(g, body[i], inner.attrs.get(loops.PIECE, 0), -1)
    return _named(g)


def _unsplit(part: Any, wrote: str, var: str, gone: set[str]) -> Any | None:
    """``part`` with every sub-expression that is split's (``wrote``, an ``ast.dump``) put back
    as ``var``, or None when a split variable is left (an index another transform rewrote)."""
    if type(part) is int:
        return part

    class Back(ast.NodeTransformer):
        def visit(self, node: ast.AST) -> ast.AST:
            if ast.dump(node) == wrote:
                return ast.Name(var, ast.Load())
            return super().visit(node)

    text = expr.canonical(ast.unparse(Back().visit(ast.parse(str(part), mode="eval").body)))
    return None if dim_names(text) & gone else text


# =============================================================================
# interchange_map: its own inverse
# =============================================================================


def _nest(g: Graph, x_id: str, y_id: str, what: str) -> tuple[tuple[Node, ...], list[Node]]:
    """The perfect nest from the outer of the two maps down to the inner one: the nodes around
    its top and the chain, top first, each map but the last holding exactly one map."""
    if x_id == y_id:
        raise SandboxError(f"{what}: a map trades places with another map, not with itself")
    x, y = _map_node(g, x_id, what), _map_node(g, y_id, what)
    _, _, around_x = _locate(g, x_id)
    _, _, around_y = _locate(g, y_id)
    if any(o is x for o in around_y):
        top, bottom, around = x, y, around_x
    elif any(o is y for o in around_x):
        top, bottom, around = y, x, around_y
    else:
        raise SandboxError(f"{what}: not in one nest, neither map is inside the other")
    chain = [top]
    while chain[-1] is not bottom:
        kids = chain[-1].body or []
        if len(kids) != 1 or kids[0].kind != "map":
            held = ", ".join(f"the {k.kind} {k.id!r}" for k in kids)
            raise SandboxError(f"{what}: not one perfect nest: {chain[-1].id!r} holds {held}; "
                               f"every map from {top.id!r} down to {bottom.id}'s parent holds "
                               "one map and nothing else")  # fmt: skip
        chain.append(kids[0])
    return around, chain


def _interchange_check(g: Graph, x_id: str, y_id: str, what: str) -> list[Node]:
    """The two maps free to trade places (CONTRACTS, "Recipe"): the chain from the outer to the
    inner."""
    around, chain = _nest(g, x_id, y_id, what)
    top, bottom = chain[0], chain[-1]
    for o in around:
        if o.kind == "accelerated":
            raise SandboxError(f"{what}: inside the accelerated node {o.id!r} (unbind first)")
    under = list(_nodes_under(bottom.body or []))
    for n in under:
        if n.kind == "accelerated":
            raise SandboxError(f"{what}: the bound unit {n.id!r} is inside {bottom.id!r} (unbind "
                               "first)")  # fmt: skip
    for m in chain:
        if m.attrs.get("loop.fused") is not None:
            raise SandboxError(f"{what}: {m.id!r} is a fused nest's outer map (unfuse_map "
                               "first)")  # fmt: skip
    after = [bottom, *chain[1:-1], top]
    for i, m in enumerate(after):
        for inner in after[i:]:
            if inner.attrs["var"] in dim_names(m.attrs["range"]):
                raise SandboxError(f"{what}: after the swap {m.id}'s range {m.attrs['range']} "
                                   f"would name {inner.id}'s variable {inner.attrs['var']!r}, a "
                                   "map then inside it; a range names only the variables of the "
                                   "maps around it")  # fmt: skip
    moved = {top.attrs["var"], bottom.attrs["var"]}
    for n in under:
        for c, m in n.outputs.items():
            red = m.reduce
            if red is None or REDUCE_OPS[red.op].order_free:
                continue
            over = [lp.attrs["var"] for lp in chain if lp.attrs["var"] not in m.names]
            if len(over) >= 2 and moved & set(over):
                raise SandboxError(
                    f"{what}: {n.id}'s {c} folds over {', '.join(map(repr, over))} with "
                    f"{red.op!r}, whose result depends on the order (not associative and "
                    "commutative); the swap reorders its writes"
                )
    return chain


def partners(g: Graph, map: str) -> list[tuple[str, str | None]]:
    """Every map above and below ``map`` in its nest, top to bottom (the maps around it, then
    those under it, depth first), each with None if it trades places with ``map`` or the
    refusal if not."""
    _, _, around = _locate(g, map)
    x = _map_node(g, map, f"interchange_map {map!r}")
    above = [o.id for o in around if o.kind == "map"]
    below = [n.id for n in _nodes_under(x.body or []) if n.kind == "map"]
    out: list[tuple[str, str | None]] = []
    for p in [*above, *below]:
        try:
            _interchange_check(g, map, p, f"interchange_map {map!r} with {p!r}")
            out.append((p, None))
        except SandboxError as e:
            out.append((p, str(e)))
    return out


def _interchange_site(g: Graph, map: str) -> dict[str, Any]:
    """A map with at least one partner (``partners``); the transform's pair check is
    ``_interchange_check``."""
    what = f"interchange_map {map!r}"
    _map_node(g, map, what)
    found = partners(g, map)
    if not found:
        raise SandboxError(f"{what}: no map above or below it")
    if all(why is not None for _, why in found):
        raise SandboxError(f"{what}: no map above or below it trades places with it: "
                           + "; ".join(why for _, why in found if why))  # fmt: skip
    return {"map": map}


def _nodes_under(body: list[Node]) -> Iterator[Node]:
    """Every live node in ``body``, depth first (not an accelerated node's ``replaced``)."""
    for n in body:
        yield n
        yield from _nodes_under(n.body or [])


def interchange(g: Graph, map: str, partner: str) -> Graph:
    """``map`` and ``partner`` trade places in their perfect nest (CONTRACTS, "Recipe"); its own
    inverse, the pair in either order."""
    _interchange_site(g, map)  # the site's refusal first, as every transform's
    g = _copy(g)
    chain = _interchange_check(g, map, partner, f"interchange_map {map!r} with {partner!r}")
    top, bottom = chain[0], chain[-1]
    body, i, _ = _locate(g, top.id)
    deepest = bottom.body
    new_top = Node(bottom.id, "map", attrs=bottom.attrs, body=[])
    new_bottom = Node(top.id, "map", attrs=top.attrs, body=deepest)
    middle = chain[1:-1]
    levels = [new_top, *middle, new_bottom]
    for outer, inner in itertools.pairwise(levels):
        outer.body = [inner]
    body[i] = new_top
    return _result(g)


def interchange_map(g: Graph, map: str, **partner: str) -> Graph:
    """The registered transform, ``{"map": X, "with": Y}`` (``with`` is a Python keyword:
    ``interchange``'s ``partner``)."""
    if set(partner) != {"with"}:
        raise SandboxError(f"interchange_map {map!r}: takes map and with, got "
                           f"{sorted(['map', *partner])}")  # fmt: skip
    return interchange(g, map, partner["with"])


# =============================================================================
# encapsulate and unencapsulate
# =============================================================================


def _accelerated(g: Graph) -> list[Node]:
    """The live accelerated nodes, in execution order (not the ``replaced`` history)."""
    return [n for n, _ in g.walk() if n.kind == "accelerated"]


def _unit(g: Graph, selected: str) -> list[Node]:
    """The nodes of the unit ``selected`` names: an accelerated node's id or an instance."""
    nodes = _accelerated(g)
    by_id = [n for n in nodes if n.id == selected]
    inst = by_id[0].attrs["instance"] if by_id else selected
    return [n for n in nodes if n.attrs["instance"] == inst]


def _encapsulate_site(g: Graph, selected: str) -> dict[str, Any]:
    """A unit in no accelerator."""
    unit = _unit(g, selected)
    if not unit:
        order = list(dict.fromkeys(n.attrs["instance"] for n in _accelerated(g)))
        raise SandboxError(f"encapsulate: no instance {selected!r} (instances: {order})")
    inst = unit[0].attrs["instance"]
    inside = sorted({n.attrs["accelerator"] for n in unit if "accelerator" in n.attrs})
    if inside:
        raise SandboxError(f"encapsulate: {inst!r} is in accelerator {inside[0]!r} already "
                           "(unencapsulate it first)")  # fmt: skip
    return {"units": [inst]}


def selected_units(g: Graph, selected: list[str]) -> list[str]:
    """The instances a selection stands for, in the graph's order: a unit's node id or instance
    itself, a group's name its units, an accelerator's name its groups' units; an item
    that names none of these is a SandboxError."""
    nodes = _accelerated(g)
    order = list(dict.fromkeys(n.attrs["instance"] for n in nodes))
    picked: set[str] = set()
    for s in selected:
        mine = {n.attrs["instance"] for n in nodes
                if s in (n.id, n.attrs["instance"], n.attrs.get("group"), n.attrs.get("accelerator"))}  # fmt: skip
        if not mine:
            raise SandboxError(f"encapsulate: {s!r} is no unit, group or accelerator "
                               f"(instances: {order})")  # fmt: skip
        picked |= mine
    return [u for u in order if u in picked]


def _encapsulate_multi(g: Graph, selected: list[str]) -> dict[str, Any]:
    """Units and groups (outlines or boxes), all in no accelerator: their units, in the graph's
    order."""
    units = selected_units(g, selected)
    for u in units:
        _encapsulate_site(g, u)
    return {"units": units}


def encapsulate(g: Graph, accelerator: str, units: list[str]) -> Graph:
    """The groups of ``units`` (instances) as one accelerator named ``accelerator``."""
    for u in units if isinstance(units, list) else []:
        if isinstance(u, str):
            _encapsulate_site(g, u)
    g = _copy(g)
    what = f"encapsulate {accelerator!r}"
    if not isinstance(accelerator, str) or not accelerator.isidentifier():
        raise SandboxError(f"{what}: the accelerator must be a name")
    if not isinstance(units, list) or not units or not all(isinstance(u, str) for u in units):
        raise SandboxError(f"{what}: units must be a non-empty list of instances")
    if len(set(units)) != len(units):
        raise SandboxError(f"{what}: a unit is listed twice in {units}")
    nodes = _accelerated(g)
    order = list(dict.fromkeys(n.attrs["instance"] for n in nodes))
    taken = {n.attrs["accelerator"] for n in nodes if "accelerator" in n.attrs}
    if accelerator in order or accelerator in taken:
        what_has = "an instance" if accelerator in order else "an accelerator"
        raise SandboxError(f"{what}: {what_has} is already named {accelerator!r}")
    for u in units:
        if u not in order:  # a unit's node id: the site took it, units name instances
            raise SandboxError(f"{what}: no instance {u!r} (instances: {order})")
    graph_order = [u for u in order if u in units]
    if graph_order != units:
        raise SandboxError(f"{what}: units {units} in another order than the graph runs them, "
                           f"{graph_order}; the groups keep the graph's order")  # fmt: skip

    def group(n: Node) -> str:
        return n.attrs.get("group", n.attrs["instance"])

    groups = {group(n) for n in nodes if n.attrs["instance"] in units}
    left = [u for u in order if u not in units
            and any(group(n) in groups for n in nodes if n.attrs["instance"] == u)]  # fmt: skip
    if left:  # a group is one streamer set's: all its units or none
        raise SandboxError(f"{what}: {left} share a group with {units} but are not listed; "
                           f"list every unit of the groups {sorted(groups)}")  # fmt: skip
    for n in nodes:
        if n.attrs["instance"] in units:
            n.attrs["accelerator"] = accelerator
    return _result(g)


def _unencapsulate_site(g: Graph, selected: str) -> dict[str, Any]:
    """A unit in an accelerator, or the accelerator's name."""
    what = f"unencapsulate {selected!r}"
    if any(n.attrs.get("accelerator") == selected for n in _accelerated(g)):
        return {"accelerator": selected}
    unit = _unit(g, selected)
    if not unit:
        raise SandboxError(f"{what}: no accelerator of that name")
    if "accelerator" not in unit[0].attrs:  # a unit's nodes share it (DfgError otherwise)
        raise SandboxError(f"{what}: the unit {unit[0].attrs['instance']!r} is in no accelerator")
    return {"accelerator": unit[0].attrs["accelerator"]}


def unencapsulate(g: Graph, accelerator: str) -> Graph:
    """The inverse of encapsulate: each group of ``accelerator`` its own accelerator again; one
    whose groups share its movers (``share_ports``) is refused (unshare_ports first)."""
    if _unencapsulate_site(g, accelerator)["accelerator"] != accelerator:  # a unit's name
        raise SandboxError(f"unencapsulate {accelerator!r}: no accelerator of that name")
    shared = [c for c, cont in g.containers.items()
              if cont.attrs.get("hw.share_ports", {}).get("accelerator") == accelerator]  # fmt: skip
    if shared:
        raise SandboxError(f"unencapsulate {accelerator!r}: its groups share their movers on "
                           f"{shared} (unshare_ports first)")  # fmt: skip
    g = _copy(g)
    for n in _accelerated(g):
        if n.attrs.get("accelerator") == accelerator:
            del n.attrs["accelerator"]
    return _result(g)


register_transform(
    "split", split, ints=("factor",), site=lambda g, s: _split_site(g, s, f"split {s!r}")
)
register_transform("split_map", split_map, ints=("factor",),
                   site=lambda g, s: _split_site(g, s, f"split_map {s!r}"))  # fmt: skip
register_transform("tag_map", tag_map, site=lambda g, s: _tag_site(g, s, f"tag_map {s!r}"))
register_transform("untag_map", untag_map, site=lambda g, s: _untag_site(g, s, f"untag_map {s!r}"))
register_transform("bind", bind, site=_bind_params)
register_transform("unbind", unbind, site=lambda g, s: _unbind_site(g, s, f"unbind {s!r}"))
register_transform("join_map", join_map, site=lambda g, s: _join_site(g, s, f"join_map {s!r}"))
register_transform(
    "interchange_map", interchange_map, site=_interchange_site, params=("map", "with")
)
register_transform("encapsulate", encapsulate, site=_encapsulate_site, multi=_encapsulate_multi)
register_transform("unencapsulate", unencapsulate, site=_unencapsulate_site)
