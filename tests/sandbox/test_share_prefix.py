"""``share`` onto a prefix of another group's chain, on ``mm_tail_int_v2`` at its check size.

e @ v's group (``mmu``: a product into a sum) runs on the first two units of x @ w's (``mm``:
mul -> sum -> requant): its nodes are renamed onto ``mul`` and ``sum``, its sum's node keeps the
requant it now runs through in ``sandbox.tail``, at identity (d 1, lo and hi int32's limits);
the reference check is unchanged and ``unshare`` gives the graph back. Refused: a requant whose
d is baked (the fix names ``csr``), and a group that matches no chain's first units.
"""

from __future__ import annotations

import json

import pytest

from snax_forge.design.streamers import TAIL, group_runs, tail_nodes
from snax_forge.sandbox import Recipe, SandboxError, apply_recipe
from snax_forge.sandbox.share import share, unshare
from tests.helpers import imported, recipe_path, steps

CHECK = {"M": 8, "K": 8, "N": 8, "L": 8}


@pytest.fixture(scope="module")
def graphs():
    return steps("mm_tail_int_v2", **CHECK)


def test_the_product_runs_on_the_chains_first_two_units(graphs):
    g = graphs[-1]
    nodes = {n.id: n for n, _ in g.walk() if n.kind == "accelerated"}
    assert (nodes["u_mult"].attrs["instance"], nodes["sum_1"].attrs["instance"]) == ("mul", "sum")
    assert nodes["sum_1"].attrs["group"] == "mm"
    assert nodes["sum_1"].attrs[TAIL] == {
        "port": "out",
        "units": [{"unit": "requant", "input": "a", "output": "out",
                   "csrs": {"d": 1, "lo": -(2**31), "hi": 2**31 - 1}}],
    }  # fmt: skip
    (t,) = tail_nodes(g)
    assert (t.attrs["instance"], t.outputs["out"].data, t.attrs["csrs"]["d"]) == ("requant", "u", 1)
    (run_z, run_u) = group_runs(g)["mm"]
    assert [n.id for n in run_u.values()] == ["u_mult", "sum_1", "sum_1_requant"]
    assert [n.id for n in run_z.values()][:2] == ["z_mult", "sum"]


def test_unshare_gives_the_graph_back(graphs):
    before, after = graphs[-2], graphs[-1]
    assert unshare(after, "mmu").to_dict() == before.to_dict()


def _without_csr() -> Recipe:
    r = json.loads(recipe_path("mm_tail_int_v2").read_text())
    for s in r["steps"]:
        if s["transform"] == "bind" and s["params"]["instance"] == "requant":
            del s["params"]["csr"]
    r["steps"] = r["steps"][:-1]  # up to the share
    return Recipe.from_dict(r).with_params(CHECK)


def test_a_requant_with_d_baked_is_refused_with_the_fix():
    r = _without_csr()
    g = apply_recipe(r, imported(r.kernel, r.dtypes, r.types), check=False)[-1].graph
    with pytest.raises(SandboxError, match=r"mm: requant, after the shared units in mm's chain, "
                                           r"takes d, lo, hi baked.*csr: \['d', 'lo', 'hi'\]"):  # fmt: skip
        share(g, "mmu", **{"with": "mm"})


def test_a_group_that_starts_no_chain_is_refused(graphs):
    g = graphs[-2]
    with pytest.raises(SandboxError, match=r"share 'mm': no group of its shape"):
        share(g, "mm", **{"with": "mmu"})
