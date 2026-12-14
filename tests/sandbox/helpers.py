"""Shared helpers for the SNAX-SANDBOX tests.

The graphs are the SNAX-DFG fixtures of tests/dfg/fixtures (vecadd as
imported, split, accelerated); the recipe is the checked-in
``recipes/elementwise/vecadd_v1.json``. ``restricted_brm`` is ``simd`` with W
limited to 4 and 8, for the "a W the BRM does not allow" case.

For the sites: ``recipe_graphs(name)``, every recipe's graphs from its
input to its last step (``vecadd_v1_4`` from vecadd's last, as README.md runs
it), ``SELECTED``, the param each transform's site fills from the selection,
and ``default_calls``, a transform's params with the user's ones at defaults.

``bound_simd(prog, w)``, a program of ``simd_programs.py`` imported, fused into one nest, its
outer maps temporal and its innermost split by ``w``, bound to ``simd`` (instance ``acc``): row
order, each row's beats one after another.

``split`` and ``split_map`` name a split differently: ``tagged_names`` gives the map from
the first's names to the second's on the same graph, and ``renamed`` a graph's text under it.
"""

from __future__ import annotations

import json
import re
from functools import cache
from typing import Any

from snax_forge.brm import LIBRARY, Brm, library_names, load_brm
from snax_forge.dfg import Graph
from snax_forge.sandbox import (
    TRANSFORMS,
    Recipe,
    SandboxError,
    apply_recipe,
    bind,
    fuse_map,
    split,
    split_map,
)
from snax_forge.sandbox.compose import fuse_pairs
from snax_forge.sandbox.recipe import recipe_paths
from snax_forge.sandbox.transforms import _locate, tag_map
from tests.helpers import FIXTURES, recipe_path

RECIPE = recipe_path("vecadd_v1")


def graph(name: str) -> Graph:
    return Graph.load(FIXTURES / f"{name}.snaxdfg")


def recipe() -> Recipe:
    return Recipe.load(RECIPE)


def restricted_brm() -> Brm:
    d = json.loads((LIBRARY / "simd.json").read_text())
    d["interface"]["params"]["W"]["values"] = [4, 8]
    return Brm.from_dict(d)


RECIPES = sorted(recipe_paths())  # every recipe's name, from every folder (find_recipe)
# Whole models, whose graphs are too large for the sweeps over every step's graph (the sites'
# refusals on one of ds_cnn's unbound graphs take more than a minute): they apply and check as
# every recipe does, and test_models.py checks their last graph.
KWS = ("ds_cnn_v1", "ds_cnn_v1_1")  # keyword spotting, tests/sandbox/test_models.py
LAYERS = ("encoder_int_v1", "encoder_int_v2")  # a transformer layer, test_encoder.py
MODELS = KWS + LAYERS  # whole models, tested on their last graph only
# The models with the conv's bias held (ds_cnn_v1_4 is ds_cnn_v1_3 with the pointwise on movers
# of its own): test_models.py checks their last graph's design and task list.
HELD_MODELS = ("ds_cnn_v1_2", "ds_cnn_v1_3", "ds_cnn_v1_4")
LARGE = (*MODELS, *HELD_MODELS)
STEPPED = [r for r in RECIPES if r not in LARGE]  # the per-step sweeps' recipes
START = {"vecadd_v1_4": "vecadd_v1"}  # starts from that recipe's last graph

# The param a transform's site fills from the selected node or container
SELECTED = {
    "split": "map", "split_map": "map", "tag_map": "map", "untag_map": "map", "join_map": "map",
    "split_reduce": "map", "join_reduce": "map", "fuse_map": "first", "unfuse_map": "map",
    "bind": "node", "unbind": "node", "link": "container", "unlink": "container",
    "encapsulate": "units", "unencapsulate": "accelerator", "bake_scalar": "container",
    "unbake_scalar": "container", "interchange_map": "map", "fuse_seed": "first", "unfuse_seed": "map", "factor_out": "container", "unfactor_out": "container", "carry_seed": "map", "uncarry_seed": "map",
    "hold_seed": "unit", "unhold_seed": "unit", "drain_output": "unit", "undrain_output": "unit",
    "mark_transpose": "node", "unmark_transpose": "node", "data_transpose": "node",
    "share": "group", "unshare": "group",
    "share_ports": "container", "unshare_ports": "container",
    "fork_read": "container", "unfork_read": "container",
    "halo_read": "container", "unhalo_read": "container",
    "lift": "at", "unlift": "name", "apply_recipe": "block", "unapply": "block",
    "name_block": "nodes",
}  # fmt: skip
DEFAULTS = {"factor": 4, "kind": "temporal", "depth": 1, "group": "g", "accelerator": "acc",
            "value": 3, "kernel": "dot", "recipe": "dot/dot_v3", "name": "block", "words": 4}  # fmt: skip


@cache
def recipe_graphs(name: str) -> tuple[Recipe, tuple[Graph, ...]]:
    """The recipe and its graphs: the input (symbols bound), then one per step, each checked
    against the reference but a whole model's (``LARGE``), whose last graph alone is: their
    transforms are checked step by step in the smaller recipes, and every step's check of a
    whole model took minutes a test."""
    from snax_forge.dfg.import_sdfg import import_kernel

    r = Recipe.load(recipe_path(name))
    start = (
        recipe_graphs(START[name])[1][-1]
        if name in START
        else import_kernel(r.kernel, r.dtypes, r.types)
    )
    check = "last" if name in LARGE else True
    return r, tuple(res.graph for res in apply_recipe(r, start, check=check))


def selections(g: Graph) -> list[str]:
    """Every live node id and every container name."""
    return [n.id for n, _ in g.walk()] + list(g.containers)


def default_calls(g: Graph, name: str, selected: str) -> list[dict[str, Any]]:
    """``name``'s params for ``selected``, the user's at DEFAULTS; bind once per library BRM
    and implementation; fuse_map's ``second`` the next sibling, if any."""
    params: dict[str, Any] = {}
    for p in TRANSFORMS[name].param_names():
        if p == SELECTED[name]:
            params[p] = [selected] if p in ("units", "nodes") else selected
        elif p == "with":  # interchange_map: the first other map, any
            maps = [n.id for n, _ in g.walk() if n.kind == "map" and n.id != selected]
            params[p] = maps[0] if maps else selected
        elif p == "second":
            try:
                body, k, _ = _locate(g, selected)
            except SandboxError:
                body, k = [], 0
            params[p] = body[k + 1].id if k + 1 < len(body) else selected
        elif p in DEFAULTS:
            params[p] = DEFAULTS[p]
    if name != "bind":
        return [params]
    return [params | {"brm": b, "implementation": i, "instance": "u"}
            for b in library_names() for i in load_brm(b).implementations]  # fmt: skip


# mvt's sizes for the sandbox's and the viewer's mvt tests (``mvt``)
SIZES = {"M": 8, "N": 16}


def mvt() -> Graph:
    """mvt as imported, at SIZES."""
    from snax_forge.sandbox import bind_recipe_symbols
    from tests.helpers import imported

    r = Recipe.from_dict({"name": "mvt", "kernel": "mvt", "symbols": SIZES, "steps": []})
    return bind_recipe_symbols(r, imported("mvt"))


def step(transform: str, **params: Any) -> dict[str, Any]:
    """A recipe step."""
    return {"transform": transform, "params": params}


def tagged_names(g: Graph, map: str, factor: int) -> dict[str, str]:
    """``split``'s names of ``map``'s split on ``g`` -> ``split_map``'s, where they differ: the
    inner id (``_inner``, ``_s``) and, before any tag, the variables (``n_1``, ``n_1_t``)."""
    a, b = split(g, map, factor), split_map(g, map, factor)
    (ia,), (ib,) = a.node(map).body, b.node(map).body
    pairs = [(a.node(map).attrs["var"], b.node(map).attrs["var"]), (ia.attrs["var"], ib.attrs["var"]),
             (ia.id, ib.id)]  # fmt: skip
    return {x: y for x, y in pairs if x != y}


def renamed(g: Graph, names: dict[str, str]) -> str:
    """``g``'s JSON with every whole name in ``names`` replaced, but in a ``loop.split`` record:
    it keeps the variable the map had before its split, which a split of a split piece shares
    with the piece's own (matvec_v8's ``m_2``)."""
    rx = re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\b")
    parts = re.split(r'("loop\.split": \{[^}]*\})', g.to_json())
    return "".join(p if p.startswith('"loop.split"') else rx.sub(lambda m: names[m[1]], p)
                   for p in parts)  # fmt: skip


def bound_simd(prog: Any, w: int = 4, **symbols: int) -> Graph:
    """``prog`` (a ``simd_programs`` program) imported at ``symbols``, fused into one nest by
    ``fuse_map``, the maps around the innermost tagged temporal, the innermost split by ``w``
    and its tasklet bound to ``simd`` (``chisel_tiled_spatial``, instance ``acc``)."""
    from snax_forge.dfg.import_sdfg import import_sdfg

    g = import_sdfg(prog.to_sdfg(simplify=True), prog.name.rsplit("_programs_", 1)[1])
    g.symbols.update(symbols)
    while pairs := fuse_pairs(g):
        g = fuse_map(g, *pairs[0])
    inner = g.body[0]
    while inner.body[0].kind == "map":
        g = tag_map(g, inner.id, "temporal")
        inner = inner.body[0]
    g = split_map(g, inner.id, w)
    (t,) = g.node(f"{inner.id}_s").body
    return bind(g, node=t.id, brm="simd", implementation="chisel_tiled_spatial", instance="acc")
