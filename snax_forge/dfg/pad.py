"""Padding: a loop bound that is not a multiple of its split factor.

Splitting a map over n iterations by a W that does not divide n (``split``, ``split_map``) runs
the outer map ceil(n / W) times and records ``valid: n`` in ``loop.split`` (CONTRACTS,
"SNAX-DFG"): a lane whose ``W * v_t + v_s`` is n or more is a pad lane. The container is padded
in memory, in the data, never by the hardware. ``padded_shape`` rounds each dimension a tailed
split's loop indexes up to a multiple of W; ``pad_value`` is what a pad element holds, the
identity of the fold that reads the container (``fold_op``) at its dtype, else 0 (readers that
need different pads raise ``DfgError``); ``code_on_pads`` is what a unit writes into its
output's pad lanes, its code on its inputs' pads, None when it cannot say. ``tailed_split``,
``valid_count`` and ``split_factor`` read a split's record. A pad lane read at an offset runs
on into the next row (row-major), and past the container's end at the last row; a halo's stream
(sandbox/halo.py) reads H beats past its last one: the padded shape has whole rows more after
the end for either. The reference executor reads a pad lane as ``pad_value`` and never writes
one, checking it stays inside the padded container; the memory plan lays a container out over
its padded shape, and data.h fills the pads.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import prod
from typing import Any

import numpy as np

from snax_forge import expr

from .graph import Graph, Node
from .kinds import DfgError
from .reduce import REDUCE_OPS
from .subset import map_range, parse_dim


def tailed_split(node: Node) -> dict[str, Any] | None:
    """A map's ``loop.split`` when its split left a tail (it has ``valid``), else None."""
    split = node.attrs.get("loop.split") if node.kind == "map" else None
    return split if split is not None and "valid" in split else None


def valid_count(graph: Graph, node: Node) -> int:
    """The valid count of a tailed split map, at the graph's bound symbols."""
    return int(expr.evaluate(tailed_split(node)["valid"], graph.bound_symbols))


def _users(graph: Graph, c: str) -> Iterator[tuple[Node, tuple[Node, ...]]]:
    for node, outer in graph.walk():
        if node.kind in ("tasklet", "accelerated") and any(m.data == c for m in node.memlets()):
            yield node, outer


def _maps_below(node: Node) -> Iterator[Node]:
    for kid in node.body or []:
        if kid.kind == "map":
            yield kid
            yield from _maps_below(kid)


def split_factor(node: Node) -> int:
    """W of a tailed split map, the elements one step of it moves: the lengths of the pieces of
    its dimension below it (the split's inner piece, wherever it moved, and any piece that one
    was split into in turn), times, once bound, the lanes its accelerated node's ranges move per
    step of the last piece; else its only child map's length whatever its tag (``split`` leaves
    it untagged), else its spatial map's."""
    var = node.attrs["var"]
    dim, piece = node.attrs.get("loop.dim"), node.attrs.get("loop.piece")
    if dim is not None and piece is not None:
        below = sorted((k for k in _maps_below(node) if k.attrs.get("loop.dim") == dim
                        and k.attrs.get("loop.piece", 0) > piece),
                       key=lambda k: k.attrs["loop.piece"])  # fmt: skip
        if below:
            w = 1
            for kid in below:
                begin, end, _ = parse_dim(kid.attrs["range"], kid.id)
                w *= int(end) - int(begin)
            return w * _lanes_below(below[-1])
    kids = node.body or []
    only = len(kids) == 1 and kids[0].kind == "map" and node.attrs.get("loop.split")
    for kid in kids:
        if kid.kind == "map" and (only or kid.attrs.get("loop.kind") == "spatial"):
            begin, end, _ = parse_dim(kid.attrs["range"], kid.id)
            return int(end) - int(begin)
        for m in kid.memlets():
            for dim in m.subset:
                parts = parse_dim(dim, kid.id)
                if len(parts) == 3 and var in expr.names(parts[0]):
                    return expr.linear(parts[0], [var])[1][var] // parts[2]
    raise DfgError(f"map {node.id}: a tailed split without a spatial map or bound lanes")


def _lanes_below(node: Node) -> int:
    """The lanes an accelerated node below ``node`` moves per step of its variable; 1 when its
    lanes are a map or nothing below is bound."""
    var = node.attrs["var"]
    for kid in node.body or []:
        if kid.kind != "accelerated":
            continue
        for m in kid.memlets():
            for d in m.subset:
                parts = parse_dim(d, kid.id)
                if len(parts) == 3 and var in expr.names(parts[0]):
                    return expr.linear(parts[0], [var])[1][var] // parts[2]
    return 1


# NB (D144): padding lives in the data; the hardware masks nothing, so every pad lane must hold
# a value its reader ignores (zero, or a max or min fold's identity).
def padded_shape(graph: Graph, c: str) -> tuple[int, ...]:
    """``c``'s shape with each dimension a tailed split indexes rounded up to a multiple of its
    factor W; see the module doc."""
    symbols = graph.bound_symbols
    shape = [int(expr.evaluate(s, symbols)) for s in graph.containers[c].shape]
    padded = list(shape)
    for node, outer in _users(graph, c):
        factors = {m.attrs["var"]: split_factor(m) for m in outer if tailed_split(m)}
        if not factors:
            continue
        for m in node.memlets():
            if m.data != c:
                continue
            for d, dim in enumerate(m.subset):
                names = set().union(*(expr.names(p) for p in parse_dim(dim, f"node {node.id}")))
                for var, w in factors.items():
                    if var in names:
                        padded[d] = max(padded[d], -(-shape[d] // w) * w)
    # elements past the padded end: a pad lane's read at an offset (a stencil's j + 2 runs on
    # into the next row, past the last row at the end) and a halo's H beats past its stream's last
    extra = max([_spill(graph, c, padded, node, outer) for node, outer in _users(graph, c)]
                + [-(-(len(h.attrs["ports"]) - 1) // h.attrs["lanes"]) * h.attrs["lanes"]
                   for h, _ in graph.walk()
                   if h.kind == "halo" and h.attrs["container"] == c], default=0)  # fmt: skip
    if extra > 0:  # whole rows after the container's end
        padded[0] += -(-extra // prod(padded[1:])) if len(padded) > 1 else extra
    return tuple(padded)


def _spill(graph: Graph, c: str, padded: list[int], node: Node, outer: tuple[Node, ...]) -> int:
    """How far past ``c``'s padded end ``node``'s reads under a tailed split reach, in elements:
    its last index along the last dimension, every loop at its last value, past that
    dimension's padding (row-major, so only the last row's spill leaves the container). Rows
    only: a vector has no next row, and a read past its padding stays refused."""
    maps = [m for m in outer if m.kind == "map"]
    if len(padded) < 2 or not any(tailed_split(m) for m in maps):
        return 0
    symbols = graph.bound_symbols
    last = {m.attrs["var"]: max(map_range(m.attrs["range"], symbols, m.id), default=0)
            for m in maps}  # fmt: skip
    out = 0
    for m in node.memlets():
        if m.data != c:
            continue
        parts = parse_dim(m.subset[-1], f"node {node.id}")
        top = parts[0] if len(parts) == 1 else f"{parts[1]} - 1"
        _, co = expr.linear(top, list(last))
        if any(v < 0 for v in co.values()):
            continue
        spill = int(expr.evaluate(top, {**symbols, **last})) - (padded[-1] - 1)
        if spill < padded[-1]:  # into the next row, no further
            out = max(out, spill)
    return out


def _tasklets(node: Node) -> Iterator[Node]:
    if node.kind == "tasklet":
        yield node
    for n in node.body or []:
        yield from _tasklets(n)


def fold_op(node: Node) -> str | None:
    """The op a node folds its inputs with: a tasklet's ``reduce`` output, an accelerated node's
    through the subtree it replaced; None when it does not fold."""
    if node.kind == "accelerated":
        replaced = node.attrs.get("replaced")
        if not replaced:
            return None
        tasks = list(_tasklets(Node.from_dict(replaced, node.id)))
    else:
        tasks = [node]
    ops = {m.reduce.op for t in tasks for m in t.outputs.values() if m.reduce is not None}
    return ops.pop() if len(ops) == 1 else None


def code_on_pads(graph: Graph, node: Node, pads: dict[str, int]) -> int | None:
    """What ``node`` writes into its one output's pad lanes, given its inputs' pad contents by
    port; see the module doc."""
    code = node.attrs.get("code")
    if code is None or len(node.outputs) != 1:
        return None
    ((port, out),) = node.outputs.items()
    values = {p: np.array(pads[p], dtype=graph.containers[m.data].dtype)
              for p, m in node.inputs.items()}  # fmt: skip
    results: dict[str, Any] = {}
    try:
        for target, rhs in expr.statements(code, f"node {node.id}.attrs.code"):
            results[target] = expr.evaluate(rhs, values | results)
    except (expr.ExprError, KeyError, TypeError, ValueError):
        return None
    if port not in results:
        return None
    return int(np.asarray(results[port]).astype(graph.containers[out.data].dtype))


def pad_value(graph: Graph, c: str) -> int:
    """What ``c``'s pad elements hold; see the module doc."""
    dtype = np.dtype(graph.containers[c].dtype)
    need: dict[int, list[str]] = {}
    for node, _ in _users(graph, c):
        if not any(m.data == c for m in node.inputs.values()):
            continue
        op = fold_op(node)
        if op is not None:
            need.setdefault(int(REDUCE_OPS[op].identity(dtype)), []).append(f"{node.id} ({op})")
    if len(need) > 1:
        readers = "; ".join(f"{', '.join(ids)} need {v}" for v, ids in sorted(need.items()))
        raise DfgError(f"container {c}: its readers need different pads: {readers}")
    return next(iter(need), 0)
