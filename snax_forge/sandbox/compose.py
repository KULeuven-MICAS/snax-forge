"""The transforms that compose units into one accelerator, each with its inverse.

``split_reduce`` and ``join_reduce`` split a fold into lane partials and a final sum;
``fuse_map`` and ``unfuse_map`` fuse two nests into one, the transient between them a local
value; ``link`` and ``unlink`` make a transient between two bound units a link node, merging
their groups into a chain. CONTRACTS, "Recipe" defines each. They register as any transform
(transforms.py), with their sites: ``split_reduce``'s an untagged map around one folding
tasklet, ``join_reduce``'s and ``unfuse_map``'s a map that records what made it,
``fuse_map``'s a map that fuses with its next or previous sibling, ``link``'s a transient
between two bound units (``group`` an end's, else the graph's name), ``unlink``'s a link node
or its container.

For the editor and the viewer: ``fuse_choices`` and ``fuse_pairs`` list what ``fuse_map``
takes, ``fuse_near`` what it takes after one split (``FuseRangeError``'s ``fix``), ``retag``
tags a level of a fused nest on both sides, and ``fuse_link``, ``beats``, ``range_text`` and
``link_text`` describe what a fuse or a link matches.
"""

from __future__ import annotations

import copy
from itertools import product
from typing import Any

from snax_forge import expr
from snax_forge.brm.brm import BrmError
from snax_forge.common import CodedError, fresh
from snax_forge.design.streamers import (
    LoopError,
    bank_loops,
    copy_loops,
    firing_loops,
    instance_of,
    is_held,
)
from snax_forge.dfg import Container, Graph, Memlet, Node, Reduction, loops
from snax_forge.dfg.graph import SEEDED
from snax_forge.dfg.subset import dim_names, map_range, parse_dim

from .recipe import SandboxError
from .transforms import (
    _accelerated,
    _bound,
    _copy,
    _length,
    _locate,
    _result,
    _substitute_body,
    join_map,
    load_brm,
    register_transform,
    split_map,
    tag_map,
)


class FuseRangeError(SandboxError):
    """fuse_map's refusal of two nests whose ranges differ at a level because one side is split
    and the other not; ``fix`` the split that makes them agree, ``{"map", "factor"}``."""

    def __init__(self, message: str, fix: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.fix = fix


class LinkError(CodedError, SandboxError):
    """A link the sandbox refuses; ``code`` names the rule (``link.<rule>``, ``unlink.<rule>``)."""


def _taken(g: Graph) -> set[str]:
    """Every name a new container or variable must avoid."""
    return (
        set(g.symbols)
        | set(g.containers)
        | {n.attrs["var"] for n, _ in g.walk() if n.kind == "map"}
    )


# =============================================================================
# split_reduce and join_reduce
# =============================================================================


def _split_reduce_site(g: Graph, map: str) -> dict[str, Any]:
    """An untagged map around one tasklet that folds into an element not moving with it."""
    what = f"split_reduce {map!r}"
    body, i, _ = _locate(g, map)
    node = body[i]
    if node.kind == "map" and "loop.kind" in node.attrs:
        raise SandboxError(f"{what}: already {node.attrs['loop.kind']}")
    kids = node.body or []
    if node.kind != "map" or len(kids) != 1 or kids[0].kind != "tasklet":
        raise SandboxError(f"{what}: must be a map around one tasklet")
    t = kids[0]
    folds = [(c, m) for c, m in t.outputs.items() if m.reduce is not None]
    if len(t.outputs) != 1 or len(folds) != 1 or node.attrs["var"] in folds[0][1].names:
        raise SandboxError(f"{what}: its tasklet must fold its one output into an element that "
                           f"does not move with {node.attrs['var']!r} (a reduction)")  # fmt: skip
    return {"map": map}


def split_reduce(g: Graph, map: str, factor: int) -> Graph:
    what = f"split_reduce {map!r}"
    _split_reduce_site(g, map)
    body, i, outer = _locate(g, map)
    node = body[i]
    if type(factor) is int and factor > 0 and _bound(g, _length(node), what) % factor:
        raise SandboxError(f"{what}: the length is not a multiple of {factor}; the partials' "
                           "padding is not placed yet")  # fmt: skip
    g = split_map(g, map, factor)
    body, i, outer = _locate(g, map)
    node = body[i]
    (smap,) = node.body
    (t,) = smap.body
    (cout, om), (cin,) = next(iter(t.outputs.items())), t.inputs
    enclosing = {m.attrs["var"] for m in outer if m.kind == "map"}
    kept = [k for k, d in enumerate(om.subset) if dim_names(d) & enclosing]
    taken = _taken(g)
    red = om.reduce
    seeded = t.attrs.pop(SEEDED, None) if red is not None and red.seed is not None else None
    # a seeded fold's partials are named after the transient the seed took, as before the seed
    partial = fresh(f"{seeded['container'] if seeded else om.data}_partial", taken)
    out = g.containers[om.data]
    g.containers[partial] = Container([*(out.shape[k] for k in kept), factor], out.dtype, True)
    index = [om.subset[k] for k in kept]
    if seeded is not None:  # the partials start from the identity, the final sum from the seed
        red = Reduction(red.op, seeded["identity"])
    t.outputs[cout] = Memlet(partial, [*index, smap.attrs["var"]], red)
    dim = fresh(f"{node.attrs[loops.DIM]}_f", taken | {partial})  # its own dimension
    var = fresh(f"{dim}_s", taken)  # named by the rule below
    ids = {n.id for n, _ in g.walk()}
    final_t = Node(fresh(f"{t.id}_final", ids), "tasklet", inputs={cin: Memlet(partial, [*index, var])},
                   outputs={cout: om}, attrs={"code": t.attrs["code"],
                                              **({SEEDED: seeded} if seeded else {})})  # fmt: skip
    final = Node(fresh(f"{map}_final", ids | {final_t.id}), "map",
                 attrs={"var": var, "range": f"0:{factor}", loops.DIM: dim, loops.PIECE: 1,
                        "loop.kind": "spatial"}, body=[final_t])  # fmt: skip
    node.attrs["loop.split_reduce"] = {"partial": partial, "final": final.id}
    body.insert(i + 1, final)
    loops.rename(g)
    return _result(g)


def _join_reduce_site(g: Graph, map: str) -> dict[str, Any]:
    """A map with ``loop.split_reduce``."""
    body, i, _ = _locate(g, map)
    node = body[i]
    if node.kind != "map" or node.attrs.get("loop.split_reduce") is None:
        raise SandboxError(
            f"join_reduce {map!r}: not a map split by split_reduce (no loop.split_reduce)"
        )
    return {"map": map}


def join_reduce(g: Graph, map: str) -> Graph:
    """The inverse of split_reduce: the partials and the final sum gone, the map joined."""
    _join_reduce_site(g, map)
    g = _copy(g)
    what = f"join_reduce {map!r}"
    body, i, _ = _locate(g, map)
    node = body[i]
    rec = node.attrs["loop.split_reduce"]
    try:
        fbody, j, _ = _locate(g, rec["final"])
    except SandboxError:
        raise SandboxError(
            f"{what}: its final sum {rec['final']!r} is bound (unbind it first)"
        ) from None
    final = fbody[j]
    kids = node.body or []
    inner = kids[0].body if len(kids) == 1 and kids[0].kind == "map" else None
    if not inner or len(inner) != 1 or inner[0].kind != "tasklet" or fbody is not body:
        raise SandboxError(f"{what}: its spatial map must hold its tasklet again (unbind and "
                           "unfuse_map first)")  # fmt: skip
    ft = (final.body or [None])[0]
    if ft is None or ft.kind != "tasklet":
        raise SandboxError(f"{what}: the final sum {final.id!r} is bound (unbind it first)")
    users = [n.id for n, _ in g.walk() if any(m.data == rec["partial"] for m in
             n.memlets())] + [n.id for n, _ in g.walk()
             if n.kind == "link" and n.attrs["container"] == rec["partial"]]  # fmt: skip
    if sorted(users) != sorted([inner[0].id, ft.id]):
        raise SandboxError(f"{what}: {rec['partial']} is named by {users} (unlink first)")
    (cout,) = inner[0].outputs
    inner[0].outputs[cout] = ft.outputs[cout]
    if SEEDED in ft.attrs:  # the seed's record back with the seed
        inner[0].attrs[SEEDED] = ft.attrs[SEEDED]
    del body[j]
    del g.containers[rec["partial"]]
    del node.attrs["loop.split_reduce"]
    return join_map(_result(g), map)


# =============================================================================
# fuse_map and unfuse_map
# =============================================================================


def _count(g: Graph, n: Node) -> int | None:
    try:
        return len(map_range(n.attrs["range"], g.bound_symbols, n.id))
    except (expr.ExprError, SandboxError, ValueError):
        return None


def _range_refusal(g: Graph, f: Node, s: Node, what: str) -> SandboxError:
    """Different ranges at one level (``f`` the first's map, ``s`` the second's): with the fix
    when one is split and the other not (its count times its one child's is the other's)."""
    text = {f.id: f"{f.id} runs {range_text(g, f.attrs['range'])}",
            s.id: f"{s.id} runs {range_text(g, s.attrs['range'])}"}  # fmt: skip
    for x, y in ((s, f), (f, s)):  # x split, y not
        kids = x.body or []
        if len(kids) != 1 or kids[0].kind != "map":
            continue
        nx, nc, ny = _count(g, x), _count(g, kids[0]), _count(g, y)
        if None in (nx, nc, ny) or nx * nc != ny:  # type: ignore[operator]
            continue
        text[x.id] += f" and its child {range_text(g, kids[0].attrs['range'])}"
        return FuseRangeError(f"{what}: {text[f.id]}, {text[s.id]}: split_map {y.id} {nc} first",
                              {"map": y.id, "factor": nc})  # fmt: skip
    return SandboxError(f"{what}: {text[f.id]}, {text[s.id]}; fused nests have the same "
                        "ranges")  # fmt: skip


def _lane_dims(n: Node) -> tuple[Node, str, Node] | None:
    """A nest's spatial map, the variable it was split from, and its tasklet; None without one
    spatial map or one tasklet at the bottom."""
    maps = []
    while n.kind == "map" and len(n.body or []) == 1:
        maps.append(n)
        n = n.body[0]
    spatial = [m for m in maps if m.attrs.get("loop.kind") == "spatial"]
    if n.kind != "tasklet" or len(spatial) != 1:
        return None
    (s,) = spatial
    split = next((m.attrs["loop.split"] for m in maps if m.id + "_s" == s.id
                  and isinstance(m.attrs.get("loop.split"), dict)), {})  # fmt: skip
    return s, split.get("var", s.attrs["var"]), n


def _lanes_refusal(first: Node, second: Node, what: str) -> SandboxError | None:
    """The two nests' lanes on different dimensions of the transient that joins them (the row
    form on one side, the column form on the other), or None."""
    a, b = _lane_dims(first), _lane_dims(second)
    if a is None or b is None:
        return None
    (sf, vf, tf), (ss, vs, ts) = a, b
    writes = list(tf.outputs.values())
    reads = [m for m in ts.inputs.values() if writes and m.data == writes[0].data]
    if len(writes) != 1 or len(reads) != 1:
        return None

    def dim(m: Memlet, var: str) -> int | None:
        hits = [i for i, d in enumerate(m.subset) if var in dim_names(d)]
        return hits[0] if len(hits) == 1 else None

    df, ds = dim(writes[0], sf.attrs["var"]), dim(reads[0], ss.attrs["var"])
    if df is None or ds is None or df == ds:
        return None
    local = writes[0].data
    return SandboxError(f"{what}: {sf.id} puts the lanes on {local}'s dimension {df} ({vf}), "
                        f"{ss.id} on its dimension {ds} ({vs}); fused nests put their lanes on "
                        f"one dimension: split the map over {vs} in the first nest, or over {vf} "
                        "in the second")  # fmt: skip


def _tasklets_only(n: Node) -> list[Node] | None:
    """A map's body when it is tasklets only, else None."""
    kids = n.body or []
    return kids if n.kind == "map" and kids and all(k.kind == "tasklet" for k in kids) else None


def _fuse(g: Graph, first: Node, second: Node, what: str) -> tuple[Node, str, list[list[str]]]:
    """``first`` and ``second`` fused (CONTRACTS, "Recipe"), the local container and the tags an
    untagged side takes first (``[map, kind]`` each; the fused node is then the first's
    untagged at those levels: fuse_map tags and fuses again); SandboxError. Either side may be a
    fused nest already, its tasklets side by side at its innermost map (a tree: gray's ``77 R``
    and ``150 G`` joined by an add); one value the first writes and the second reads joins
    them either way."""
    lanes = _lanes_refusal(first, second, what)
    if lanes is not None:
        raise lanes
    rename: dict[str, str] = {}
    pairs: list[tuple[Node, Node]] = []
    tree = False
    f, s = first, second
    while f.kind == "map" and s.kind == "map":
        lf, ls = _tasklets_only(f), _tasklets_only(s)
        if lf is not None and ls is not None and (len(lf) > 1 or len(ls) > 1):
            rename[s.attrs["var"]] = f.attrs["var"]
            pairs.append((f, s))
            tree = True
            break
        if len(f.body or []) != 1 or not s.body:
            raise SandboxError(f"{what}: {f.id} and {s.id} are not nests of the same depth down "
                               "to one tasklet each")  # fmt: skip
        rename[s.attrs["var"]] = f.attrs["var"]
        pairs.append((f, s))
        f, s = f.body[0], s.body[0]
    second = copy.deepcopy(second)
    _substitute_body([second], rename)
    f, s = first, second
    levels, tags = [], []
    for k, (of, os_) in enumerate(pairs):
        if f.attrs["range"] != s.attrs["range"]:
            raise _range_refusal(g, of, os_, what)
        kf, ks = f.attrs.get("loop.kind"), s.attrs.get("loop.kind")
        if kf != ks and kf is not None and ks is not None:
            raise SandboxError(f"{what}: {f.id} is {kf}, {s.id} {ks}; fused nests have the same "
                               "tags (an untagged map takes the other's)")  # fmt: skip
        if kf != ks:
            tags.append([of.id, ks] if kf is None else [os_.id, kf])
        if tree and k == len(pairs) - 1:
            levels.append((f, []))
            break
        levels.append((f, s.body[1:]))
        f, s = f.body[0], s.body[0]
    if tree:
        firsts, seconds = list(f.body), list(s.body)
    elif f.kind != "tasklet" or s.kind != "tasklet":
        raise SandboxError(f"{what}: {f.id} and {s.id} are not nests of the same depth down to "
                           "one tasklet each")  # fmt: skip
    else:
        firsts, seconds = [f], [s]
    joins = [(t, m) for t in firsts for m in t.outputs.values()
             if any(r.data == m.data for t2 in seconds for r in t2.inputs.values())]  # fmt: skip
    if len(joins) != 1:
        names = [t.id for t in firsts]
        raise SandboxError(
            f"{what}: {', '.join(names)} and {', '.join(t.id for t in seconds)} are "
            "not joined by a transient the first writes and the second reads at "
            "the same index" + ("" if len(joins) < 2 else " (one, not several)")
        )
    t1, write = joins[0]
    reads = [r for t2 in seconds for r in t2.inputs.values() if r.data == write.data]
    if len(t1.outputs) != 1 or len(reads) != 1 or reads[0].subset != write.subset:
        raise SandboxError(f"{what}: {t1.id} and {seconds[-1].id} are not joined by a transient "
                           "the first writes and the second reads at the same index")  # fmt: skip
    local = write.data
    if not g.containers[local].transient or write.reduce is not None:
        raise SandboxError(f"{what}: {local} is not a transient written plainly")
    users = {n.id for n, _ in g.walk()
             for m in n.memlets() if m.data == local}  # fmt: skip
    others = users - {t.id for t in (*firsts, *seconds)}
    if others:
        raise SandboxError(f"{what}: {local} is named by {sorted(others)} too; a local value is "
                           f"the {'fused' if tree else 'two'} tasklets' only")  # fmt: skip
    inner: list[Node] = [*copy.deepcopy(firsts), *seconds]
    for f, extra in reversed(levels):
        node = Node(f.id, "map", attrs=copy.deepcopy(f.attrs), body=[*inner, *extra])
        inner = [node]
    return inner[0], local, tags


def _fuse_next(g: Graph, first: str) -> dict[str, Any]:
    """``first`` fused with its next sibling, a map it fuses with (``_fuse``); ``second`` that
    map."""
    body, i, _ = _locate(g, first)
    if i + 1 >= len(body):
        raise SandboxError(f"fuse_map {first!r}: nothing comes right after it in one body")
    f, s = body[i], body[i + 1]
    what = f"fuse_map {first!r} {s.id!r}"
    if f.kind != "map" or s.kind != "map":
        raise SandboxError(f"{what}: both must be maps")
    _fuse(g, f, s, what)
    return {"first": first, "second": s.id}


def _fuse_site(g: Graph, map: str) -> dict[str, Any]:
    """A map that fuses with its next sibling (``first``) or its previous one (``second``), the
    next first; refused as the map fused with its next sibling is."""
    try:
        return _fuse_next(g, map)
    except SandboxError as e:
        why = e
    body, i, _ = _locate(g, map)
    if i > 0 and body[i - 1].kind == "map" and body[i].kind == "map":
        try:
            return _fuse_next(g, body[i - 1].id)
        except SandboxError:
            pass
    raise why


def fuse_choices(g: Graph, map: str) -> list[dict[str, str]]:
    """The pairs ``fuse_map`` takes with ``map`` on one side, next sibling first then previous,
    each ``{"first", "second"}`` in body order (the editor's drop-down)."""
    out = []
    body, i, _ = _locate(g, map)
    for k in (i, i - 1):
        if 0 <= k < len(body) and body[k].kind == "map":
            try:
                out.append(_fuse_next(g, body[k].id))
            except SandboxError:
                continue
    return [c for c in out if map in c.values()]


def _fuse_multi(g: Graph, selected: list[str]) -> dict[str, Any]:
    """One map, ``_fuse_site``'s; or two, ``first`` and ``second`` in the order selected, the
    second right after the first in one body."""
    if len(selected) == 1:
        return _fuse_site(g, selected[0])
    if len(selected) != 2:
        raise SandboxError(f"fuse_map: takes one map or two, not {len(selected)}")
    first, second = selected
    got = _fuse_next(g, first)
    if got["second"] != second:
        raise SandboxError(f"fuse_map {first!r} {second!r}: {second!r} must come right after "
                           f"{first!r} in one body (after it comes {got['second']!r})")  # fmt: skip
    return got


def fuse_map(g: Graph, first: str, second: str) -> Graph:
    what = f"fuse_map {first!r} {second!r}"
    if _fuse_next(g, first)["second"] != second:
        raise SandboxError(f"{what}: {second!r} must come right after {first!r} in one body")
    body, i, _ = _locate(g, first)
    for m, kind in _fuse(g, body[i], body[i + 1], what)[2]:  # an untagged side takes the tag
        g = tag_map(g, m, kind)
    g = _copy(g)
    body, i, _ = _locate(g, first)
    f, s = body[i], body[i + 1]
    fused, local, _ = _fuse(g, f, s, what)
    fused.attrs["loop.fused"] = {"first": f.to_dict(), "second": s.to_dict(), "local": local}
    body[i : i + 2] = [fused]
    g.containers[local].attrs["loop.local"] = fused.id
    return _result(g)


def fuse_pairs(g: Graph) -> list[tuple[str, str]]:
    """Every (first, second) ``fuse_map`` takes in ``g`` (``_fuse_next`` on each map), in the
    graph's order."""
    out: list[tuple[str, str]] = []
    for n, _ in g.walk():
        if n.kind != "map":
            continue
        try:
            out.append((n.id, _fuse_next(g, n.id)["second"]))
        except SandboxError:
            continue
    return out


def fuse_link(g: Graph, first: str, second: str) -> dict[str, Any]:
    """The transient between the two nests ``fuse_map`` fuses and the loops matched, level by
    level: ``{"container": "tmp0", "subset": ["m", "n"], "writer": "mult", "loops": [["m",
    "m", "0:8"], ["n", "n", "0:512"]]}`` (matvec_acc's mult and sum), the subset the second
    reads; SandboxError as the site."""
    if _fuse_next(g, first)["second"] != second:
        raise SandboxError(f"fuse_map {first!r} {second!r}: {second!r} must come right after "
                           f"{first!r} in one body")  # fmt: skip
    f, s = g.node(first), g.node(second)
    matched = []
    while f.kind == "map":
        matched.append([f.attrs["var"], s.attrs["var"], range_text(g, f.attrs["range"])])
        fs, ss = f.body or [], s.body or []
        f, s = fs[0], ss[0]
    # either side may be a fused nest, several tasklets side by side: the join is the one
    # write of the first that the second reads
    joins = [(w, m, r) for w in fs for m in w.outputs.values()
             for t in ss for r in t.inputs.values() if r.data == m.data]  # fmt: skip
    if not joins:
        raise SandboxError(f"fuse_map {first!r} {second!r}: {second!r} reads nothing {first!r} "
                           "writes")  # fmt: skip
    w, write, read = joins[0]
    return {"container": write.data, "subset": [str(d) for d in read.subset], "writer": w.id,
            "loops": matched}  # fmt: skip


def fuse_near(g: Graph) -> list[tuple[str, str, str]]:
    """Every (first, second, refusal) ``fuse_map`` refuses only for different ranges (a
    ``FuseRangeError``) and takes after its fix alone: the viewer's near partners."""
    out: list[tuple[str, str, str]] = []
    for n, _ in g.walk():
        if n.kind != "map":
            continue
        try:
            _fuse_next(g, n.id)
        except FuseRangeError as e:
            assert e.fix is not None
            body, i, _ = _locate(g, n.id)
            second = body[i + 1].id
            try:
                if (
                    _fuse_next(split_map(g, e.fix["map"], e.fix["factor"]), n.id)["second"]
                    == second
                ):
                    out.append((n.id, second, str(e)))
            except SandboxError:
                continue
        except SandboxError:
            continue
    return out


def _fused_level(g: Graph, map: str) -> tuple[Node, int] | None:
    """The fused nest whose chain holds ``map`` (``loop.fused``) and ``map``'s level in it."""
    for n, _ in g.walk():
        if n.kind != "map" or n.attrs.get("loop.fused") is None:
            continue
        x, k = n, 0
        while x.kind == "map":
            if x.id == map:
                return n, k
            if not x.body:
                break
            x, k = x.body[0], k + 1
    return None


def retag(g: Graph, map: str, fn: Any) -> Graph | None:
    """``fn`` (tag_map's or untag_map's) on ``map``'s level of both nests of the fused nest
    holding it, fused again (module doc); None when no fused nest holds it or its record no
    longer holds (``unfuse_map`` refuses)."""
    found = _fused_level(g, map)
    if found is None:
        return None
    fused, k = found
    rec = fused.attrs["loop.fused"]
    try:
        apart = unfuse_map(g, fused.id)
    except SandboxError:
        return None
    other = rec["second"]
    for _ in range(k):
        other = other["body"][0]
    return fuse_map(fn(fn(apart, map), other["id"]), fused.id, rec["second"]["id"])


def range_text(g: Graph, rng: str) -> str:
    """A map's range at the graph's symbols, ``0:8``; as written where they are unknown."""
    try:
        return ":".join(str(expr.evaluate(p, g.bound_symbols)) for p in rng.split(":"))
    except expr.ExprError:
        return rng


def link_text(link: dict[str, Any]) -> str:
    """``fuse_link``'s or seed.py's ``seed_link``'s as one line: ``tmp0[m, n] · m = m (0:8), n
    = n (0:512)``; a loop of one side only by its name and range."""
    loops = [f"{a} = {b} ({r})" if a and b else f"{a or b} ({r})" for a, b, r in link["loops"]]
    return f"{link['container']}[{', '.join(link['subset'])}] · {', '.join(loops)}"


def _unfuse_site(g: Graph, map: str) -> dict[str, Any]:
    """A map with ``loop.fused``."""
    body, i, _ = _locate(g, map)
    if body[i].kind != "map" or body[i].attrs.get("loop.fused") is None:
        raise SandboxError(f"unfuse_map {map!r}: not a nest fuse_map made (no loop.fused)")
    return {"map": map}


def unfuse_map(g: Graph, map: str) -> Graph:
    """The inverse of fuse_map: the two nests it fused, when nothing changed since."""
    _unfuse_site(g, map)
    g = _copy(g)
    what = f"unfuse_map {map!r}"
    body, i, _ = _locate(g, map)
    node = body[i]
    rec = node.attrs["loop.fused"]
    if rec["local"] not in g.containers:  # bind took the local value with the nest
        raise SandboxError(f"{what}: the nest changed since fuse_map (unbind first)")
    f, s = Node.from_dict(rec["first"], what), Node.from_dict(rec["second"], what)
    again, _, _ = _fuse(g, f, s, what)
    again.attrs["loop.fused"] = rec
    if again.to_dict() != node.to_dict():
        raise SandboxError(f"{what}: the nest changed since fuse_map (unbind first)")
    body[i : i + 1] = [f, s]
    del g.containers[rec["local"]].attrs["loop.local"]
    return _result(g)


# =============================================================================
# link and unlink
# =============================================================================


def _path(body: list[Node], node_id: str) -> list[tuple[list[Node], int]] | None:
    """The body lists and indices from the top down to ``node_id``."""
    for k, n in enumerate(body):
        if n.id == node_id:
            return [(body, k)]
        if n.body:
            sub = _path(n.body, node_id)
            if sub:
                return [(body, k), *sub]
    return None


def beats(g: Graph, node: Node, port: str) -> list[tuple[tuple[int, ...], ...]]:
    """The elements an accelerated node's ``port`` moves, beat by beat: its memlet over its
    firing loops, outermost first (for a named rate the loops it uses: one beat per T
    firings; a held input one a bank row), at the graph's symbols; each beat its
    lanes' indices, row-major."""
    m = (node.inputs | node.outputs)[port]
    rate = load_brm(node.attrs["brm"]).port(port).rate
    outer = next(o for n, o in g.walk() if n is node)
    loops = [o for o in outer if o.kind == "map"]
    if rate != 1:
        loops = [lp for lp in loops if lp.attrs["var"] in m.names]
    elif port in node.inputs and (rows := _held_rows(g, node, port)):
        loops = [lp for lp in loops if lp.id not in rows]
    symbols = g.bound_symbols
    ranges = [list(map_range(lp.attrs["range"], symbols, lp.id)) for lp in loops]
    out = []
    for values in product(*ranges):
        env = symbols | dict(zip((lp.attrs["var"] for lp in loops), values, strict=True))
        dims = []
        for d in m.subset:
            parts = parse_dim(d, m.data)
            ends = [expr.evaluate(p, env) for p in parts[:2]]
            dims.append(ends[:1] if len(parts) == 1 else list(range(ends[0], ends[1], parts[2])))
        out.append(tuple(product(*dims)))
    return out


def _held_rows(g: Graph, node: Node, port: str) -> set[str]:
    """The bank's row maps a held input skips, none when it is not held or its unit's
    maps are not all firing loops yet."""
    try:
        loops = firing_loops(g, node)
        inst = instance_of(node)
    except (LoopError, BrmError):
        return set()
    if not is_held(inst, port, node.inputs[port], loops):
        return set()
    return {lp.map for lp in bank_loops(inst, loops)}


def _group(n: Node) -> str:
    return n.attrs.get("group", n.attrs["instance"])


def _ends(g: Graph, container: str) -> tuple[Node, Node]:
    """The writer and the reader of a transient two bound units share: link's site."""
    what = f"link {container!r}"
    c = g.containers.get(container)
    if c is None or not c.transient or "loop.local" in c.attrs:
        raise LinkError("link.container", f"{what}: not a transient container of the graph "
                        "(a fused nest's local value is no link)")  # fmt: skip
    if any(n.kind == "link" and n.attrs["container"] == container for n, _ in g.walk()):
        raise LinkError("link.container", f"{what}: already a link")
    writers = [n for n, _ in g.walk() if any(m.data == container for m in n.outputs.values())]
    readers = [n for n, _ in g.walk() if any(m.data == container for m in n.inputs.values())]
    if len(writers) != 1 or len(readers) != 1:
        raise LinkError("link.container", f"{what}: written by {[n.id for n in writers]}, read "
                        f"by {[n.id for n in readers]}; a link has one writer and one reader")  # fmt: skip
    (w,), (r,) = writers, readers
    if w.kind != "accelerated" or r.kind != "accelerated":
        raise LinkError("link.unbound", f"{what}: {w.id} ({w.kind}) to {r.id} ({r.kind}); both "
                        "ends of a link are bound units (bind them first)")  # fmt: skip
    return w, r


def _fork_of(g: Graph, container: str) -> Node | None:
    return next((n for n, _ in g.walk() if n.kind == "fork" and n.attrs["container"] == container),
                None)  # fmt: skip


def _named(g: Graph, selected: str) -> str:
    """A fork node's container, else ``selected`` as given."""
    return next((n.attrs["container"] for n, _ in g.walk() if n.kind == "fork" and n.id == selected),
                selected)  # fmt: skip


def _linked_to(g: Graph) -> set[str]:
    return {n.attrs["to"] for n, _ in g.walk() if n.kind == "link"}


def _branch(g: Graph, fork: Node, what: str) -> str:
    """The reader a forked container's link buffers: the one fed by a link in its chain,
    else the one after the first, when there are two."""
    open_ = [r for r in fork.attrs["readers"] if r not in fork.attrs.get("buffers", {})]
    fed = [r for r in open_ if r.split(".")[0] in _linked_to(g)]
    if len(fed) == 1 and len(open_) > 1:
        return fed[0]
    if not fed and len(open_) == 2:
        return open_[1]
    raise LinkError("link.fork", f"{what}: the fork gives {open_} with {fed} fed by a link; a "
                    "link on a forked read buffers the branch to the one reader down a chain")  # fmt: skip


def _link_site(g: Graph, container: str) -> dict[str, Any]:
    """``container`` and a ``group``: an end's group name, else the graph's, or the next free
    one (``mvt_v2``) when another unit's instance or group has it (mvt's second half); a
    forked container's, its fork's group (the fork node selected names its container)."""
    container = _named(g, container)
    if (fork := _fork_of(g, container)) is not None:
        _branch(g, fork, f"link {container!r}")  # offered only while a branch can take a buffer
        reader = fork.attrs["readers"][0].split(".")[0]
        return {
            "container": container,
            "group": next(_group(n) for n in _accelerated(g) if n.attrs["instance"] == reader),
        }
    w, r = _ends(g, container)
    named = w.attrs.get("group", r.attrs.get("group"))
    if named is not None:
        return {"container": container, "group": named}
    mine = {w.attrs["instance"], r.attrs["instance"]}
    others = [n for n in _accelerated(g) if n.attrs["instance"] not in mine]
    taken = {n.attrs["instance"] for n in others} | {_group(n) for n in others}
    return {"container": container, "group": fresh(g.name, taken)}


def _link_fork(g: Graph, container: str, depth: int, group: str) -> Graph:
    """A buffer of ``depth`` on a forked read's branch to a reader down a chain: the
    fork node's ``buffers``; LOWER holds the depth to the beats before that reader fires."""
    g = _copy(g)
    what = f"link {container!r}"
    fork = _fork_of(g, container)
    reader = _branch(g, fork, what)  # first, as the site refuses
    if type(depth) is not int or depth < 1:
        raise LinkError("link.container", f"{what}: depth {depth!r}; a forked read's branch is "
                        "a buffer, depth 1 or more")  # fmt: skip
    have = _link_site(g, container)["group"]
    if group != have:
        raise LinkError("link.group", f"{what}: the fork's group is {have!r}, not {group!r}")
    fork.attrs["buffers"] = {**fork.attrs.get("buffers", {}), reader: depth}
    return _result(g)


def link(g: Graph, container: str, depth: int, group: str) -> Graph:
    container = _named(g, container)
    if _fork_of(g, container) is not None:
        return _link_fork(g, container, depth, group)
    g = _copy(g)
    w, r = _ends(g, container)  # the site
    what = f"link {container!r}"
    if type(depth) is not int or depth < 0:
        raise LinkError("link.container", f"{what}: depth {depth!r}; 0 is a wire, >= 1 a buffer")
    for f, _ in g.walk():  # a fork's reader taken down a chain needs its branch buffered first
        if f.kind != "fork":
            continue
        end = next((x for x in f.attrs["readers"] if x.split(".")[0] == r.attrs["instance"]), None)
        if end is not None and end not in f.attrs.get("buffers", {}):
            raise LinkError("link.fork", f"{what}: {end} takes {f.attrs['container']} from a "
                            f"fork; link {f.attrs['container']} first (a buffer on its "
                            "branch)")  # fmt: skip
    (wp,) = [p for p, m in w.outputs.items() if m.data == container]
    rps = [p for p, m in r.inputs.items() if m.data == container]
    halo = next((n for n, _ in g.walk() if n.kind == "halo" and n.attrs["container"] == container),
                None)  # fmt: skip
    if halo is not None:  # the link gives the halo's stream: its first tap's beats
        rp = halo.attrs["ports"][0]
    elif len(rps) > 1:
        raise LinkError("link.halo", f"{what}: {r.id} reads it on {rps}; a link gives one port, "
                        "so cut its reads into a halo's taps first (halo_read)")  # fmt: skip
    else:
        (rp,) = rps
    wc, rc = ([lp.count for lp in copy_loops(g, n)] for n in (w, r))
    if wc != rc:  # NB (D217): the copies wrap the whole group, every unit alike
        raise LinkError("link.copies", f"{what}: {w.id} has copies {wc}, {r.id} {rc}; a link "
                        "joins units copied alike: split and move their spatial maps the same "
                        "way")  # fmt: skip
    wb, rb = beats(g, w, wp), beats(g, r, rp)
    if wb != rb:
        raise LinkError("link.order", f"{what}: {w.id}.{wp} gives {len(wb)} beats of "
                        f"{len(wb[0]) if wb else 0} lanes, {r.id}.{rp} takes {len(rb)} of "
                        f"{len(rb[0]) if rb else 0}, or another order; a link passes the beats "
                        "as they are")  # fmt: skip
    nodes = _accelerated(g)
    merged = {_group(w), _group(r)}
    members = {n.attrs["instance"] for n in nodes if _group(n) in merged}
    if not isinstance(group, str) or not group.isidentifier():
        raise LinkError("link.group", f"{what}: group {group!r} is not a name")
    named = {
        n.attrs["group"] for n in nodes if n.attrs["instance"] in members and "group" in n.attrs
    }
    if named - {group}:
        raise LinkError("link.group", f"{what}: a unit's group is already {sorted(named)}, not "
                        f"{group!r}")  # fmt: skip
    others = {n.attrs["instance"] for n in nodes} - members
    if group in others or group in {_group(n) for n in nodes if n.attrs["instance"] in others}:
        raise LinkError("link.group", f"{what}: {group!r} names another instance or group")
    accs = {n.attrs.get("accelerator") for n in nodes if n.attrs["instance"] in members}
    if len(accs) > 1:
        raise LinkError(
            "link.group", f"{what}: its units are in accelerators {sorted(map(str, accs))}"
        )
    wpath, rpath = _path(g.body, w.id), _path(g.body, r.id)
    k = 0
    while (
        k + 1 < min(len(wpath), len(rpath))
        and wpath[k][0] is rpath[k][0]
        and wpath[k][1] == rpath[k][1]
    ):
        k += 1
    shared, wi, ri = rpath[k][0], wpath[k][1], rpath[k][1]
    if wpath[k][0] is not shared or wi >= ri:
        raise LinkError("link.order", f"{what}: {w.id} does not run before {r.id}")
    order = list(dict.fromkeys(n.attrs["instance"] for n in nodes
                               if n.attrs["instance"] in members))  # fmt: skip
    hops = [(k.attrs["from"], k.attrs["to"]) for k, _ in g.walk()
            if k.kind == "link" and k.attrs["from"] in members]  # fmt: skip
    hops.append((w.attrs["instance"], r.attrs["instance"]))
    problem = chains_problem(order, hops, fork_sets(g, members))
    if problem is not None:
        raise LinkError("link.chain", f"{what}: the group's links {hops} over its units {order}: "
                        f"{problem}")  # fmt: skip
    for n in nodes:
        if n.attrs["instance"] in members:
            n.attrs["group"] = group
    ids = {n.id for n, _ in g.walk()}
    node = Node(fresh(container, ids), "link", attrs={"container": container, "depth": depth,
                "from": w.attrs["instance"], "to": r.attrs["instance"]})  # fmt: skip
    shared.insert(ri, node)
    return _result(g)


def fork_sets(g: Graph, members: set[str]) -> list[set[str]]:
    """The instances each fork node joins, those among ``members``."""
    return [{r.split(".")[0] for r in n.attrs["readers"]} & members
            for n, _ in g.walk() if n.kind == "fork"]  # fmt: skip


def chains_problem(order: list[str], hops: list[tuple[str, str]],
                   forked: list[set[str]]) -> str | None:  # fmt: skip
    """Why a group's units ``order`` (the graph's order) and links ``hops`` are not chains,
    each a tree of links into its sink, joined by forks (``forked``, the units each joins);
    None when they are. Each unit gives to one link at most and may take several, one an
    input (a join); each link goes forward, and the links and forks join every unit."""
    at = {u: k for k, u in enumerate(order)}
    froms = [a for a, _ in hops]
    twice = sorted({u for u in froms if froms.count(u) > 1})
    if twice:
        return f"{twice} give to two links; a unit gives its results to one link"
    if any(at[a] >= at[b] for a, b in hops):
        return "a link goes back in the graph's order"
    parent = {u: u for u in order}

    def root(u: str) -> str:
        while parent[u] != u:
            u = parent[u]
        return u

    for a, b in hops:
        parent[root(a)] = root(b)
    for f in forked:
        f = sorted(f)
        for u in f[1:]:
            parent[root(u)] = root(f[0])
    if len({root(u) for u in order}) > 1:
        return "its chains are not joined by a fork (fork_read)"
    return None


def _unlink_site(g: Graph, selected: str) -> dict[str, Any]:
    """A link node, or its container; a forked container with a buffered branch."""
    for n, _ in g.walk():
        if n.kind == "link" and selected in (n.id, n.attrs["container"]):
            return {"container": n.attrs["container"]}
        if n.kind == "fork" and n.attrs.get("buffers") and selected == n.attrs["container"]:
            return {"container": selected}
    raise SandboxError(f"unlink {selected!r}: no link of that container")


def unlink(g: Graph, container: str) -> Graph:
    """The inverse of link: the link node gone, the group taken off every unit left alone."""
    if _unlink_site(g, container)["container"] != container:  # a link node's id
        raise SandboxError(f"unlink {container!r}: no link of that container")
    g = _copy(g)
    what = f"unlink {container!r}"
    if (fork := _fork_of(g, container)) is not None and fork.attrs.get("buffers"):
        (reader,) = list(fork.attrs["buffers"])[-1:]
        if reader.split(".")[0] in _linked_to(g):
            raise LinkError("unlink.fork", f"{what}: {reader} is fed by a link too; unlink that "
                            "first")  # fmt: skip
        del fork.attrs["buffers"][reader]
        if not fork.attrs["buffers"]:
            del fork.attrs["buffers"]
        return _result(g)
    found = [n for n, _ in g.walk() if n.kind == "link" and n.attrs["container"] == container]
    body, i, _ = _locate(g, found[0].id)
    gone = body.pop(i)
    nodes = _accelerated(g)
    name = next(_group(n) for n in nodes if n.attrs["instance"] == gone.attrs["from"])
    members = {n.attrs["instance"] for n in nodes if _group(n) == name}
    parent = {u: u for u in members}

    def root(u: str) -> str:
        while parent[u] != u:
            u = parent[u]
        return u

    for n, _ in g.walk():
        if n.kind == "link" and n.attrs["from"] in members:
            parent[root(n.attrs["from"])] = root(n.attrs["to"])
    for f in fork_sets(g, members):
        f = sorted(f)
        for u in f[1:]:
            parent[root(u)] = root(f[0])
    parts: dict[str, set[str]] = {}
    for u in members:
        parts.setdefault(root(u), set()).add(u)
    if sum(len(p) > 1 for p in parts.values()) > 1:
        raise LinkError("unlink.group", f"{what}: group {name!r} would fall into "
                        f"{sorted(map(sorted, parts.values()))}; unlink the others first")  # fmt: skip
    alone = {u for p in parts.values() if len(p) == 1 for u in p}
    for n in nodes:
        if n.attrs["instance"] in alone:
            n.attrs.pop("group", None)
    return _result(g)


register_transform("split_reduce", split_reduce, ints=("factor",), site=_split_reduce_site)
register_transform("join_reduce", join_reduce, site=_join_reduce_site)
register_transform("fuse_map", fuse_map, site=_fuse_site, multi=_fuse_multi)
register_transform("unfuse_map", unfuse_map, site=_unfuse_site)
register_transform("link", link, ints=("depth",), site=_link_site)
register_transform("unlink", unlink, site=_unlink_site)
