"""A transformer encoder layer's two recipes (``helpers.LAYERS``) on their last graph, at the
check size (L 8, D 32, F 64): ``encoder_int_v1`` with every intermediate through L1, placed by
``reuse``, and ``encoder_int_v2`` with the requant linked behind the array. The design checks
pass, the last graph computes the kernel's own reference, the tasks run in the layer's order,
every site refuses as its transform does, and the last graph draws well formed."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pytest

from snax_forge.design import Design, DesignPoint, MemorySpec, Platform, run_checks
from snax_forge.design.streamers import accelerator_of, group_of
from snax_forge.dfg.import_sdfg import import_kernel
from snax_forge.dfg.reference import kernel_spec, reference_check
from snax_forge.lower import task_list
from snax_forge.lower.tasks import Configure
from snax_forge.sandbox import Recipe, apply_recipe
from snax_forge.sandbox.transforms import _accelerated
from snax_forge.viz.dfg.api import Entry, graph_view
from tests.design.helpers import SNAX_FORGE
from tests.helpers import recipe_path
from tests.viz.test_drawing import problems

from .helpers import LAYERS
from .test_sites import _refusals_match

BY_LAYER = [pytest.param(m, marks=pytest.mark.xdist_group(f"recipe-{m}")) for m in LAYERS]
SPEC = {"encoder_int_v1": MemorySpec().with_changes([("passes.placement", "reuse")]),
        "encoder_int_v2": MemorySpec()}  # fmt: skip


@cache
def last(name: str):
    """The recipe's last graph, the reference checked on it only."""
    r = Recipe.load(recipe_path(name))
    return apply_recipe(r, import_kernel(r.kernel, r.dtypes, r.types), check="last")[-1].graph


@cache
def design(name: str) -> Design:
    """The design, its checks run (which plan its memory)."""
    d = Design(Platform.load(SNAX_FORGE), last(name), memory_spec=SPEC[name])
    run_checks(d)
    return d


@pytest.mark.parametrize("name", BY_LAYER)
def test_the_design_checks_pass(name):
    assert run_checks(design(name)) == []


def test_t1_keeps_one_array_for_the_fourteen_products_and_reuses_l1():
    """Every product on the array's mul and sum (E V's int16 A among them), the five requants
    on one unit; apart its containers would not fit 128 KiB at full size, so `reuse` places a
    later container on the bytes of an earlier one."""
    g = last("encoder_int_v1")
    muls = [n for n in _accelerated(g) if n.attrs["instance"] == "mul"]
    assert len(muls) == 8 and {g.containers[n.inputs["a"].data].dtype for n in muls} == {
        "int8", "int16"}  # fmt: skip
    assert len([n for n in _accelerated(g) if n.attrs["instance"] == "requant"]) == 5
    d = design("encoder_int_v1")
    ctx = d.context()
    span = {c: ctx.block(c, m["l1"]).extent(ctx.elem_bytes(c))
            for c, m in d.memory.layouts.items() if "l1" in m}  # fmt: skip
    assert any(a < b and span[a][0] < span[b][1] and span[b][0] < span[a][1]
               for a in span for b in span)  # fmt: skip


def test_t2_runs_e_v_wo_and_w2_on_the_array_s_prefix():
    """One array group with its requant; E V, Wo and W2 run on its first two units, the requant
    at identity for them; c goes from the row sum to recip over a link."""
    g = last("encoder_int_v2")
    assert {group_of(n) for n in _accelerated(g) if n.attrs["instance"] in ("mul", "sum")} == {
        "array"}  # fmt: skip
    assert "c" not in {m.data for n in _accelerated(g) for m in n.outputs.values()
                       if accelerator_of(n) != "softmax"}  # fmt: skip


@pytest.mark.parametrize("name", BY_LAYER)
def test_the_tasks_follow_the_layer(name):
    """The array runs Q, K, the scores, V, E V, Wo, W1 and W2 in that order; T1 has 20
    accelerator tasks, T2 14 (its requants and recip run inside other groups' tasks)."""
    tasks = task_list(DesignPoint.of(design(name), name)).steps
    runs = [s for s in tasks if isinstance(s, Configure) and s.type == "accel"]
    arrays = [s.task_name.removesuffix("_array") for s in runs if s.component == "array"]
    products = ("35", "43", "78", "52", "107", "122", "131", "140")  # their lines in the kernel
    assert arrays == [f"kernel_encoder_int_encoder_int_{n}" for n in products]
    assert len(runs) == {"encoder_int_v1": 20, "encoder_int_v2": 14}[name]


@pytest.mark.parametrize("name", BY_LAYER)
def test_the_last_graph_computes_the_kernel_reference(name):
    reference_check(kernel_spec("encoder_int", ""), last(name), 0, "full")


@pytest.mark.parametrize("name", BY_LAYER)
def test_every_site_refuses_as_its_transform_on_the_last_graph(name):
    _refusals_match(last(name))


@pytest.mark.parametrize("name", BY_LAYER)
def test_the_last_graph_draws_well_formed(name):
    view = graph_view(Entry(name, Path(f"{name}.snaxdfg"), last(name), None))
    assert problems(view["drawing"]) == []
