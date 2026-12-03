"""The fold's seed: the reduction x' = x (+) fold_j(a_j) done in the fold itself, in place or
into a new container z = x (+) fold_j(a_j) (a layer's bias added into new sums).

``fuse_seed(first, second)`` and ``unfuse_seed(map)``, as CONTRACTS, "Recipe" defines them; x
may be read under fewer loops than the fold's output, into a new container (a broadcast seed: a bias
per channel over every pixel);
``carry_seed(map)`` and ``uncarry_seed(map)``, a fold carried across a strip loop.
``first`` is a map of a fold's nest (``fold_of``), or a map ``split_reduce`` split, standing for
its final sum; ``second`` a map of the elementwise nest that reads the fold's result. The
fold's kept loops (those its output moves with) and the nest's loops must run over the same
elements, compared at the graph's symbol values. The fold's reduce then holds ``seed`` in
place of ``identity`` (dfg/reduce.py), exact for any registered op on integers.

The fold's tasklet records what went (``sandbox.seeded``: the transient, its index and
identity, and the nest with where it stood), which ``split_reduce`` moves to the final sum and
``join_reduce`` back; ``unfuse_seed`` puts the nest and the transient back, names as at
import. The site and the editor: ``seed_choices``, ``seed_seconds``, ``seed_pairs``,
``seeded_choices``, ``fold_map``, and ``seed_link`` (the viewer's partners). ``bind`` takes a
seeded fold only on a BRM with a ``seed`` port (``accumulate`` at ``seed`` 1).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from snax_forge import expr
from snax_forge.dfg import Container, Graph, Memlet, Node, Reduction, Seed
from snax_forge.dfg.graph import SEEDED
from snax_forge.dfg.subset import map_range
from snax_forge.expr import ExprError

from .compose import range_text
from .recipe import SandboxError
from .transforms import _copy, _locate, _result, register_transform

# the reader's code for each registered op, on the transient's and x's connectors
_OP_CODE = {"add": "{t} + {x}", "mul": "{t} * {x}", "min": "min({t}, {x})",
            "max": "max({t}, {x})"}  # fmt: skip


def fold_of(g: Graph, map: str, what: str) -> tuple[Node, tuple[Node, ...]]:
    """The folding tasklet of ``map``'s nest and its enclosing nodes (module doc): ``map`` a map
    of the chain down to it, or a map split_reduce split, standing for its final sum."""
    body, i, _ = _locate(g, map)
    node = body[i]
    if node.kind != "map":
        raise SandboxError(f"{what}: a {node.kind!r} is not a map")
    rec = node.attrs.get("loop.split_reduce")
    if rec is not None:  # the final sum writes the output
        try:
            body, i, _ = _locate(g, rec["final"])
        except SandboxError:
            raise SandboxError(f"{what}: its final sum {rec['final']!r} is bound (unbind it "
                               "first)") from None  # fmt: skip
        node = body[i]
    while True:
        kids = node.body or []
        if len(kids) != 1:
            raise SandboxError(f"{what}: must be a map of a nest around one folding tasklet, and "
                               f"{node.id} holds {len(kids)} nodes")  # fmt: skip
        (node,) = kids
        if node.kind == "map":
            continue
        if node.kind == "accelerated":
            raise SandboxError(f"{what}: its fold is bound as {node.attrs['instance']!r} (unbind "
                               "first)")  # fmt: skip
        if node.kind != "tasklet":
            raise SandboxError(f"{what}: must be a map of a nest around one folding tasklet, not "
                               f"a {node.kind!r}")  # fmt: skip
        break
    folds = [m for m in node.outputs.values() if m.reduce is not None]
    if len(node.outputs) != 1 or len(folds) != 1:
        raise SandboxError(f"{what}: its tasklet {node.id} must fold its one output "
                           "(a reduce)")  # fmt: skip
    _, _, outer = _locate(g, node.id)
    return node, outer


def _text(m: Memlet) -> str:
    return f"{m.data}[{', '.join(str(d) for d in m.subset)}]"


def _indices(g: Graph, outer: tuple[Node, ...], m: Memlet, what: str) -> np.ndarray:
    """The elements ``m`` names over every iteration of the maps ``outer``, one row each."""
    env: dict[str, Any] = dict(g.bound_symbols)
    maps = [o for o in outer if o.kind == "map"]
    try:
        ranges = [np.array(map_range(o.attrs["range"], env, o.id)) for o in maps]
        full = tuple(len(r) for r in ranges)
        for k, (o, r) in enumerate(zip(maps, ranges, strict=True)):  # one axis per map
            env[o.attrs["var"]] = r.reshape([len(r) if j == k else 1 for j in range(len(maps))])
        dims = [np.broadcast_to(np.asarray(expr.evaluate(d, env)), full) for d in m.subset]
    except ExprError as e:
        raise SandboxError(f"{what}: {e} (bind the symbols first: a recipe's step 0)") from None
    return np.stack(dims, axis=-1).reshape(-1, len(m.subset)).astype(int)


def _shape(g: Graph, c: str, what: str) -> tuple[int, ...]:
    try:
        return tuple(expr.evaluate(s, g.bound_symbols) for s in g.containers[c].shape)
    except ExprError as e:
        raise SandboxError(f"{what}: {e} (bind the symbols first: a recipe's step 0)") from None


def _valid(rows: np.ndarray, shape: tuple[int, ...], outer: tuple[Node, ...]) -> np.ndarray:
    """The rows inside ``shape``; under a tailed split the pad lanes' rows past it go."""
    inside = np.all((rows >= 0) & (rows < np.array(shape)), axis=1)
    if any(o.kind == "map" and (o.attrs.get("loop.split") or {}).get("valid") for o in outer):
        return rows[inside]
    return rows


def _nest_root(g: Graph, node: Node) -> tuple[Node, Node | None, list[Node]]:
    """The outermost map of ``node``'s chain of single-child maps, its parent (None at the top)
    and the body holding it."""
    _, _, outer = _locate(g, node.id)
    root = node
    k = len(outer)
    while k and outer[k - 1].kind == "map" and len(outer[k - 1].body or []) == 1:
        root = outer[k - 1]
        k -= 1
    parent = outer[k - 1] if k else None
    return root, parent, parent.body if parent is not None else g.body


def _reader_chain(g: Graph, reader: Node) -> list[Node]:
    """The maps of the elementwise nest around ``reader``, outermost first: ``second``'s
    choices (its chain of single-child maps)."""
    root, _, _ = _nest_root(g, reader)
    chain: list[Node] = []
    node = root
    while node.kind == "map":
        chain.append(node)
        node = (node.body or [node])[0]
    return chain


def seed_seconds(g: Graph, first: str, what: str | None = None) -> list[str]:
    """The maps ``second`` takes for ``first`` (module doc), outermost first; SandboxError
    with the site's refusal when ``first`` takes none."""
    what = what or f"fuse_seed {first!r}"
    found = _check(g, first, what)
    chain = _reader_chain(g, found["reader"])
    if not chain:
        raise SandboxError(f"{what}: {found['t']}'s reader {found['reader'].id} is in no map")
    return [m.id for m in chain]


def _site(g: Graph, map: str) -> dict[str, Any]:
    """fuse_seed's site: a map of a fold's nest that passes fuse_seed's checks (CONTRACTS,
    "Recipe"), ``second`` the elementwise nest's outermost map; or a map of such a nest,
    ``first`` the outermost map of the fold's nest that reads into it; refused as ``map`` taken
    as ``first`` is."""
    try:
        return {"first": map, "second": seed_seconds(g, map)[0]}
    except SandboxError as e:
        firsts = [a for a, b in seed_pairs(g) if b == map]
        if not firsts:
            raise e from None
        return {"first": firsts[0], "second": map}


def seed_choices(g: Graph, map: str) -> list[dict[str, str]]:
    """The pairs ``fuse_seed`` takes with ``map`` on one side, each ``{"first", "second"}``
    (the editor's drop-down): its seconds when it is a fold's map, else the folds' maps that
    read into it."""
    try:
        return [{"first": map, "second": m} for m in seed_seconds(g, map)]
    except SandboxError:
        return [{"first": a, "second": b} for a, b in seed_pairs(g) if b == map]


def _multi(g: Graph, selected: list[str]) -> dict[str, Any]:
    """One map, ``_site``'s; or two, ``first`` and ``second`` in the order selected."""
    if len(selected) == 1:
        return _site(g, selected[0])
    if len(selected) != 2:
        raise SandboxError(f"fuse_seed: takes one map or two, not {len(selected)}")
    first, second = selected
    _second(g, first, second)
    return {"first": first, "second": second}


def _second(g: Graph, first: str, second: str) -> None:
    what = f"fuse_seed {first!r} {second!r}"
    seconds = seed_seconds(g, first, what)
    if second not in seconds:
        raise SandboxError(f"{what}: {second!r} is not a map of the elementwise nest that reads "
                           f"the fold's result ({', '.join(seconds)})")  # fmt: skip


def _check(g: Graph, map: str, what: str) -> dict[str, Any]:
    fold, outer = fold_of(g, map, what)
    ((cout, om),) = fold.outputs.items()
    red = om.reduce
    assert red is not None
    t = om.data
    if red.seed is not None:
        raise SandboxError(f"{what}: {fold.id} is seeded from {red.seed.data} already "
                           "(unfuse_seed first)")  # fmt: skip
    if not g.containers[t].transient:
        raise SandboxError(f"{what}: {fold.id} folds into {t}, which is not a transient; the seed "
                           "takes a transient that one elementwise nest adds to x")  # fmt: skip
    if np.issubdtype(np.dtype(g.containers[t].dtype), np.floating):
        raise SandboxError(f"{what}: {t} is {g.containers[t].dtype}, a float op type; seeding "
                           "reorders the fold, exact on integers only")  # fmt: skip
    readers, others = [], []
    for n, _ in g.walk():
        if n is fold:
            continue
        if n.kind == "link" and n.attrs.get("container") == t:
            others.append(f"the link {n.id}")
        if any(m.data == t for m in n.outputs.values()):
            others.append(f"{n.id} (a writer)")
        if any(m.data == t for m in n.inputs.values()):
            readers.append(n)
    if others or len(readers) != 1:
        named = [*(r.id for r in readers), *others]
        raise SandboxError(f"{what}: {t} has another reader: {named}; the seed takes a transient "
                           "whose only reader is the elementwise nest t (+) x")  # fmt: skip
    (r,) = readers
    if r.kind == "accelerated":
        raise SandboxError(f"{what}: {t}'s reader {r.id} is bound (unbind first)")
    cts = [c for c, m in r.inputs.items() if m.data == t]
    if r.kind != "tasklet" or len(r.inputs) != 2 or len(r.outputs) != 1 or len(cts) != 1:
        raise SandboxError(f"{what}: {t}'s reader {r.id} must be a tasklet computing {t} "
                           f"{red.op} x from two inputs")  # fmt: skip
    (ct,) = cts
    (cx,) = [c for c in r.inputs if c != ct]
    ((rout, wm),) = r.outputs.items()
    x = r.inputs[cx].data
    want = f"{rout} = " + _OP_CODE[red.op].format(t=ct, x=cx)
    if expr.unify(want, r.attrs["code"], ()) is None:
        raise SandboxError(f"{what}: {t}'s reader {r.id} computes {r.attrs['code']!r}, a "
                           f"different op from the fold's {red.op} ({want!r})")  # fmt: skip
    z = wm.data
    if wm.reduce is not None:
        raise SandboxError(f"{what}: {r.id} folds into {z}; the seed takes an elementwise "
                           f"x {red.op} {t}")  # fmt: skip
    _, _, r_outer = _locate(g, r.id)
    shape = _shape(g, t, what)
    broadcast = _shape(g, x, what) != shape
    for c in dict.fromkeys((z,) if broadcast else (x, z)):
        if _shape(g, c, what) != shape:
            raise SandboxError(f"{what}: {c} has shape {_shape(g, c, what)}, {t} {shape}: a "
                               "different subset")  # fmt: skip
    rt = _valid(_indices(g, r_outer, r.inputs[ct], what), shape, r_outer)
    rx = _valid(_indices(g, r_outer, r.inputs[cx], what), _shape(g, x, what), r_outer)
    rw = _valid(_indices(g, r_outer, wm, what), shape, r_outer)
    every = {tuple(i) for i in np.ndindex(*shape)}
    once = len(rt) == len(every) and {tuple(i) for i in rt} == every
    if not (once and np.array_equal(rt, rw) and (broadcast or np.array_equal(rt, rx))):
        raise SandboxError(f"{what}: {r.id} reads {_text(r.inputs[ct])} and {_text(r.inputs[cx])}, "
                           f"writes {_text(wm)}: a different subset; the seed needs each element "
                           f"of {t} once, {x} at its index")  # fmt: skip
    written = _valid(_indices(g, outer, om, what), shape, outer)
    if {tuple(i) for i in written} != every:
        raise SandboxError(f"{what}: {fold.id} writes part of {_text(om)} only: a different "
                           "subset from its reader's")  # fmt: skip
    order = [n for n, _ in g.walk()]
    between = order[order.index(fold) : order.index(r)]
    for n in between:
        names = [m.data for m in n.memlets()]
        for c in dict.fromkeys((x, z)):
            if c in names or (n.kind == "link" and n.attrs.get("container") == c):
                raise SandboxError(f"{what}: {n.id} names {c} between the fold and its reader; "
                                   f"the fold would {'read' if c == x else 'write'} {c} before "
                                   "it")  # fmt: skip
    seed = tuple(om.subset)
    if broadcast:
        seed = _broadcast_subset(r.inputs[ct], r.inputs[cx], om, what)
    return {"fold": fold, "cout": cout, "reader": r, "x": x, "t": t, "z": z, "seed": seed}


def _broadcast_subset(mt: Memlet, mx: Memlet, om: Memlet, what: str) -> tuple[Any, ...]:
    """x's subset in the fold's terms: the reader's variables, each one dimension of its
    t, become the fold's subset in that dimension; x reads under fewer of them (a bias per
    channel over every pixel)."""
    names = {}
    for d, f in zip(mt.subset, om.subset, strict=True):
        if not expr.is_name(d) or d in names:
            raise SandboxError(f"{what}: {_text(mt)} is not one variable a dimension; a broadcast "
                               "seed maps the reader's variables onto the fold's subset")  # fmt: skip
        names[d] = f
    if missing := sorted(set().union(*(expr.names(d) for d in mx.subset)) - set(names)):
        raise SandboxError(f"{what}: {_text(mx)} uses {missing[0]!r}, which indexes no dimension "
                           f"of {_text(mt)}")  # fmt: skip
    return tuple(expr.canonical(expr.substitute(d, names)) for d in mx.subset)


# NB (D163): the seed is read once per job, on its first firing; TreeAccumulate and
# SerialAccumulate in RTL and in SNAX-GVSoC take it the same way.
def fuse_seed(g: Graph, first: str, second: str) -> Graph:
    what = f"fuse_seed {first!r} {second!r}"
    _site(g, first)  # the site's refusal first, as every transform's
    _second(g, first, second)
    g = _copy(g)
    found = _check(g, first, what)
    fold, cout, r, x, t, z = (found[k] for k in ("fold", "cout", "reader", "x", "t", "z"))
    om = fold.outputs[cout]
    assert om.reduce is not None
    root, parent, body = _nest_root(g, r)
    k = next(i for i, n in enumerate(body) if n is root)
    names = list(g.containers)
    fold.attrs[SEEDED] = {
        "container": t,
        "definition": g.containers[t].to_dict(),
        "index": names.index(t),
        "identity": om.reduce.identity,
        "nest": root.to_dict(),
        "parent": parent.id if parent is not None else None,
        # null: right after the node holding the fold (or first), whatever its id becomes
        "after": None if k == 0 or _holds(body[k - 1], fold) else body[k - 1].id,
    }
    fold.outputs[cout] = Memlet(z, list(om.subset), Reduction(om.reduce.op, None,
                                                              Seed(x, found["seed"])))  # fmt: skip
    del body[k]
    del g.containers[t]
    return _result(g)


def _unseed_site(g: Graph, map: str) -> dict[str, Any]:
    _unseed_check(g, map, f"unfuse_seed {map!r}")
    return {"map": map}


def _unseed_check(g: Graph, map: str, what: str) -> tuple[Node, dict[str, Any]]:
    fold, _ = fold_of(g, map, what)
    ((_, om),) = fold.outputs.items()
    rec = fold.attrs.get(SEEDED)
    if om.reduce is None or om.reduce.seed is None or rec is None:
        raise SandboxError(f"{what}: {fold.id}'s fold is not seeded by fuse_seed")
    t = rec["container"]
    taken = set(g.symbols) | set(g.containers) | {n.attrs["var"] for n, _ in g.walk()
                                                  if n.kind == "map"}  # fmt: skip
    if t in taken:
        raise SandboxError(f"{what}: the graph has a name {t!r} again")
    ids = {n.id for n, _ in g.walk()}
    nest = Node.from_dict(rec["nest"], what)
    back = [n.id for n in _ids(nest) if n.id in ids]
    if back:
        raise SandboxError(f"{what}: the graph has a node {back[0]!r} again")
    if rec["parent"] is not None and rec["parent"] not in ids:
        raise SandboxError(f"{what}: the map {rec['parent']!r} that held the nest is gone")
    return fold, rec


def _holds(n: Node, fold: Node) -> bool:
    """``n`` is ``fold`` or holds it."""
    return any(x is fold for x in _ids(n))


def _ids(n: Node) -> list[Node]:
    return [n, *(k for c in n.body or [] for k in _ids(c))]


def unfuse_seed(g: Graph, map: str) -> Graph:
    """The inverse of fuse_seed: the elementwise nest and the transient back."""
    what = f"unfuse_seed {map!r}"
    _unseed_check(g, map, what)
    g = _copy(g)
    fold, rec = _unseed_check(g, map, what)
    ((cout, om),) = fold.outputs.items()
    assert om.reduce is not None
    t = rec["container"]
    items = list(g.containers.items())
    items.insert(min(rec["index"], len(items)), (t, Container.from_dict(rec["definition"], what)))
    g.containers = dict(items)
    fold.outputs[cout] = Memlet(t, list(om.subset), Reduction(om.reduce.op, rec["identity"]))
    body = g.body if rec["parent"] is None else (g.node(rec["parent"]).body or [])
    ids = [n.id for n in body]
    holder = next((i for i, n in enumerate(body) if _holds(n, fold)), None)
    if rec["after"] in ids:
        at = ids.index(rec["after"]) + 1
    else:  # after the node holding the fold (or first)
        at = 0 if holder is None else holder + 1
    body.insert(at, Node.from_dict(rec["nest"], what))
    del fold.attrs[SEEDED]
    return _result(g)


def fold_map(g: Graph, fold: Node) -> str:
    """The map that names ``fold`` in a recipe and the editor: the map split_reduce split, for
    its final sum, else the outermost map of the fold's chain whose variable the fold's output
    does not move with (matvec's ``sum_map_1``, before and after its split)."""
    _, _, outer = _locate(g, fold.id)
    srs = {n.attrs["loop.split_reduce"]["final"]: n.id for n, _ in g.walk()
           if n.kind == "map" and n.attrs.get("loop.split_reduce")}  # fmt: skip
    chain: list[Node] = []
    for o in reversed(outer):
        if o.kind != "map" or (chain and len(o.body or []) != 1):
            break
        chain.insert(0, o)
        if o.id in srs:
            return srs[o.id]
    ((_, om),) = fold.outputs.items()
    return next((o.id for o in chain if o.attrs["var"] not in om.names), chain[-1].id)


def seeded_choices(g: Graph) -> list[dict[str, str]]:
    """The folds ``unfuse_seed`` takes, one each in the graph's order: its map (``fold_map``),
    its tasklet, what it folded into, the seed's container and the reader's code (the
    editor's drop-down)."""
    out: list[dict[str, str]] = []
    for n, _ in g.walk():
        if n.kind != "tasklet" or not any(m.reduce is not None for m in n.outputs.values()):
            continue
        try:
            m = fold_map(g, n)
            _unseed_check(g, m, "")
        except (StopIteration, IndexError, SandboxError):
            continue
        ((_, om),) = n.outputs.items()
        assert om.reduce is not None
        into, x = n.attrs[SEEDED]["container"], om.data
        reads = f"{x} = " + _OP_CODE[om.reduce.op].format(t=into, x=x)
        out.append({"map": m, "fold": n.id, "into": into, "x": x, "reads": reads})
    return out


def seed_pairs(g: Graph) -> list[tuple[str, str]]:
    """Every (first, second) ``fuse_seed`` takes in ``g`` (``seed_seconds`` on each map), in the
    graph's order."""
    out: list[tuple[str, str]] = []
    for n, _ in g.walk():
        if n.kind != "map":
            continue
        try:
            seconds = seed_seconds(g, n.id)
        except SandboxError:
            continue
        out += [(n.id, s) for s in seconds]
    return out


def seed_link(g: Graph, first: str, second: str) -> dict[str, Any]:
    """The transient between ``first``'s fold and ``second``'s nest and the loops matched: the
    fold's kept loops (the maps around it its output moves with) against the nest's, level by
    level, ``{"container": "tmp1", "subset": ["m"], "writer": "sum", "loops": [["m_t", "m",
    "0:8"]]}``, the subset the nest reads; the
    two sides' ranges joined by `` = `` where they differ (``0:8 = 0:4``), and the leftover
    loops of the longer side with an empty partner."""
    _second(g, first, second)
    found = _check(g, first, "")
    fold, r = found["fold"], found["reader"]
    ((_, om),) = fold.outputs.items()
    _, _, outer = _locate(g, fold.id)
    kept = [o for o in outer if o.kind == "map" and o.attrs["var"] in om.names]
    mine = _reader_chain(g, r)
    loops = []
    for k in range(max(len(kept), len(mine))):
        a = kept[k] if k < len(kept) else None
        b = mine[k] if k < len(mine) else None
        ra = range_text(g, a.attrs["range"]) if a else None
        rb = range_text(g, b.attrs["range"]) if b else None
        text = ra if ra == rb or rb is None else rb if ra is None else f"{ra} = {rb}"
        loops.append([a.attrs["var"] if a else "", b.attrs["var"] if b else "", text])
    (read,) = [m for m in r.inputs.values() if m.data == found["t"]]
    return {"container": found["t"], "subset": [str(d) for d in read.subset], "writer": fold.id,
            "loops": loops}  # fmt: skip


def _carry_check(g: Graph, map: str, what: str, carried: bool) -> tuple[Node, str, Memlet]:
    """The fold of ``map``'s nest, its output connector and memlet: for ``carry_seed`` an
    unseeded fold whose output skips a map outside one it moves with (a strip loop), for
    ``uncarry_seed`` a carried fold."""
    fold, outer = fold_of(g, map, what)
    ((cout, om),) = fold.outputs.items()
    red = om.reduce
    assert red is not None
    if carried:
        if not red.carry:
            raise SandboxError(f"{what}: {fold.id}'s fold is not carried (carry_seed sets it)")
        return fold, cout, om
    if red.carry:
        raise SandboxError(f"{what}: {fold.id}'s fold is carried already")
    if red.seed is not None:
        raise SandboxError(f"{what}: {fold.id}'s fold is seeded from {red.seed.data} "
                           "(unfuse_seed first): a carried fold starts from the identity")  # fmt: skip
    maps = [m for m in outer if m.kind == "map"]
    used = [i for i, m in enumerate(maps) if m.attrs["var"] in om.names]
    if not used or not any(m.attrs["var"] not in om.names for m in maps[: used[0]]):
        raise SandboxError(f"{what}: {_text(om)} is written once per element: no map outside "
                           "the ones it moves with revisits it (split the fold's loop and "
                           "interchange_map its outer part outermost first)")  # fmt: skip
    return fold, cout, om


def _carry_site(g: Graph, map: str) -> dict[str, Any]:
    _carry_check(g, map, f"carry_seed {map!r}", False)
    return {"map": map}


def _uncarry_site(g: Graph, map: str) -> dict[str, Any]:
    _carry_check(g, map, f"uncarry_seed {map!r}", True)
    return {"map": map}


def carry_seed(g: Graph, map: str) -> Graph:
    """The fold of ``map``'s nest carried: its output, revisited by a map outside the
    ones it moves with, starts each visit from the last one's value, the first from the
    identity; ``bind`` gives the unit its own output as its seed."""
    what = f"carry_seed {map!r}"
    _carry_check(g, map, what, False)
    g = _copy(g)
    fold, cout, om = _carry_check(g, map, what, False)
    assert om.reduce is not None
    fold.outputs[cout] = Memlet(om.data, list(om.subset), Reduction(om.reduce.op,
                                                                    om.reduce.identity, None, True))  # fmt: skip
    return _result(g)


def uncarry_seed(g: Graph, map: str) -> Graph:
    """The inverse of carry_seed: the plain fold back."""
    what = f"uncarry_seed {map!r}"
    _carry_check(g, map, what, True)
    g = _copy(g)
    fold, cout, om = _carry_check(g, map, what, True)
    assert om.reduce is not None
    fold.outputs[cout] = Memlet(om.data, list(om.subset), Reduction(om.reduce.op,
                                                                    om.reduce.identity))  # fmt: skip
    return _result(g)


register_transform("fuse_seed", fuse_seed, site=_site, multi=_multi)
register_transform("unfuse_seed", unfuse_seed, site=_unseed_site)
register_transform("carry_seed", carry_seed, site=_carry_site)
register_transform("uncarry_seed", uncarry_seed, site=_uncarry_site)
