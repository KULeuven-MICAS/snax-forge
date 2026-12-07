"""connect.beat: a copied unit's tasks lay a port's beat alike (``beat_programs.py``). Both
products go on one 8 × 8 × 8 inner array (``matmul_v4``'s steps, the second shared onto the
first). ``c = a b`` reads b by its rows, a word spanning the eight column copies; ``d = a btᵀ``
reads bt along the reduction, a word one copy's eight lanes. The shell wires one beat map, so
the second task would read the wrong elements and is refused; with both products in the second
form the check passes."""

from __future__ import annotations

from functools import cache
from typing import Any

from snax_forge.design import Design, Platform, run_checks
from snax_forge.dfg.import_sdfg import import_sdfg
from snax_forge.sandbox import Recipe, apply_recipe

from . import beat_programs as progs
from .helpers import SNAX_FORGE


def _nests(g) -> list[tuple[list[str], str]]:
    """Each top-level nest's three maps and its tasklet, in program order."""
    out = []
    for nest in g.body:
        maps, n = [], nest
        while n.kind == "map":
            maps.append(n.id)
            (n,) = n.body
        out.append((maps, n.id))
    return out


def _array(maps: list[str], node: str, brm: str, impl: str, inst: str) -> list[dict[str, Any]]:
    m, n, k = maps
    steps = [("split_map", {"map": x, "factor": 8}) for x in maps]
    steps += [("interchange_map", {"map": f"{m}_s", "with": n}),
              ("interchange_map", {"map": f"{n}_s", "with": k}),
              ("interchange_map", {"map": f"{m}_s", "with": k}),
              ("bind", {"node": node, "brm": brm, "implementation": impl, "instance": inst})]  # fmt: skip
    return [{"transform": t, "params": p} for t, p in steps]


@cache
def beats(name: str) -> list[tuple[str, str]]:
    """connect.beat's problems with ``name``'s two products on one array: (where, fix)."""
    prog = getattr(progs, name)
    g = import_sdfg(prog.to_sdfg(simplify=True), name)
    steps: list[dict[str, Any]] = []
    for group, (prod, total), container in zip(("", "_d"), (_nests(g)[0:2], _nests(g)[2:4]),
                                               ("c_prod", "d_prod"), strict=True):  # fmt: skip
        steps += _array(*prod, "simd", "chisel_tiled_spatial", f"mul{group}")
        steps += _array(*total, "accumulate", "chisel_adder_tree", f"sum{group}")
        steps.append({"transform": "link",
                      "params": {"container": container, "depth": 0, "group": f"array{group}"}})  # fmt: skip
    steps.append({"transform": "share", "params": {"group": "array_d", "with": "array"}})
    r = Recipe.from_dict({"name": name, "kernel": name, "params": {"M": 16, "N": 16, "K": 16},
                          "symbols": {"M": "M", "N": "N", "K": "K"}, "steps": steps})  # fmt: skip
    last = apply_recipe(r, g, check="last")[-1].graph
    problems = run_checks(Design(Platform.load(SNAX_FORGE), last))
    return [(p.where, p.fix) for p in problems if p.code == "connect.beat"]


def test_an_operand_read_along_the_reduction_beside_one_read_by_rows_is_refused():
    ((where, fix),) = beats("two_forms")
    assert where.endswith(".b")  # bt, on the array's b port
    assert fix.startswith("store bt so its copies and lanes run along the same dimensions as")


def test_both_operands_read_along_the_reduction_lay_the_beat_alike():
    assert beats("one_form") == []
