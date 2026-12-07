"""Whole models (``helpers.MODELS``), on their last graph only: keyword spotting's ``ds_cnn_v1``
and ``ds_cnn_v1_1`` at their small default (3 × 2 output pixels, 16 channels). The four
depthwise layers run on one group and the four pointwise on another (``share``), so LOWER runs
each group once per layer, in the model's order; ``ds_cnn_v1_1`` puts the five groups on one
accelerator whose movers they share, the ports of other shapes laid on them as runs of words. The design
checks pass, the last graph computes the kernel's own reference (not only the import's), every
site refuses as its transform does, and the last graph draws well formed."""

from __future__ import annotations

from pathlib import Path

import pytest

from snax_forge.design import Design, DesignPoint, Platform, run_checks
from snax_forge.design.streamers import (
    accelerator_of,
    group_of,
    instances,
    resolve,
    set_channels,
    shared_movers,
)
from snax_forge.dfg.reference import kernel_spec, reference_check
from snax_forge.lower import task_list
from snax_forge.lower.tasks import Configure
from snax_forge.sandbox.transforms import _accelerated
from snax_forge.viz.dfg.api import Entry, graph_view
from tests.design.helpers import SNAX_FORGE
from tests.viz.test_drawing import problems

from .helpers import MODELS, recipe_graphs
from .test_sites import _refusals_match

GROUPS = ("conv", "dw1", "pw1", "pool", "fc")
# each case on its recipe's xdist group, where recipe_graphs is cached with its sweeps
BY_MODEL = [pytest.param(m, marks=pytest.mark.xdist_group(f"recipe-{m}")) for m in MODELS]


def last(name: str) -> object:
    return recipe_graphs(name)[1][-1]


@pytest.mark.parametrize("name", BY_MODEL)
def test_one_group_per_layer_type_each_run_once_per_layer(name):
    g = last(name)
    assert list(dict.fromkeys(group_of(n) for n in _accelerated(g))) == list(GROUPS)
    d = Design(Platform.load(SNAX_FORGE), g)
    assert run_checks(d) == []
    tasks = task_list(DesignPoint.of(d, name)).steps
    runs = [s.component for s in tasks if isinstance(s, Configure) and s.component in GROUPS]
    assert runs == ["conv", *["dw1", "pw1"] * 4, "pool", "fc"]


@pytest.mark.parametrize("name", BY_MODEL)
def test_the_padded_buffers_are_loaded_before_their_interiors_are_written(name):
    """pa and pb are inputs at zero whose interiors the conv and the pointwise write and whose
    borders the depthwise reads: each is loaded before its first write, the writer after it
    (``kept_by_load``), as data.h's zeros must be in L1."""
    g = last(name)
    d = Design(Platform.load(SNAX_FORGE), g)
    assert run_checks(d) == []
    steps = task_list(DesignPoint.of(d, name)).steps
    configs = [s for s in steps if isinstance(s, Configure)]
    order = [c.task_name for c in configs]
    first_accel = next(i for i, c in enumerate(configs) if c.type == "accel")
    assert order.index("load_pa") < first_accel  # before the conv writes pa
    for c in ("pa", "pb"):
        writers = [x for x in configs if x.type == "streamer" and f"load_{c}" in x.after]
        assert writers, f"no streamer waits on load_{c}"


@pytest.mark.parametrize("name", BY_MODEL)
@pytest.mark.parametrize("data", ["kernel", "full"])
def test_the_last_graph_computes_the_kernel_reference(name, data):
    """The sandbox checks each step against the import; this checks the import against
    ``ds_cnn_ref`` too (the goldens' check), so a tasklet that wraps where the reference widens
    fails here, not first in the flow."""
    reference_check(kernel_spec("ds_cnn", ""), last(name), 0, data)


@pytest.mark.xdist_group("recipe-ds_cnn_v1_1")
def test_the_shared_model_takes_one_set_of_movers():
    """ds_cnn_v1_1: one accelerator, four movers whose users are the groups' k-th widest ports;
    reader 0 takes the depthwise's 3 × 3 window, the conv's bias (8 words) as a run on it."""
    g = last("ds_cnn_v1_1")
    assert {accelerator_of(n) for n in _accelerated(g)} == {"kws"}
    d = Design(Platform.load(SNAX_FORGE), g)
    shell = resolve(d.platform, g, instances(g))
    (movers,) = shared_movers(g, shell).values()
    assert [(m.name, m.spatial_bounds) for m in movers] == [
        ("reader0", (1, 3, 3)), ("reader1", (1, 3, 3)), ("reader2", (4,)), ("writer0", (2,))]  # fmt: skip
    seed = movers[0].user("mac_seed")
    assert (seed.num_ch, seed.bounds) == (8, (8,))
    assert movers[0].strides("mac_seed", [8]) == [8, 8, 24]
    assert set_channels(g, shell) == {"kws": 24}  # the movers' 9 + 9 + 4 + 2 channels


@pytest.mark.parametrize("name", BY_MODEL)
def test_every_site_refuses_as_its_transform_on_the_last_graph(name):
    _refusals_match(last(name))


@pytest.mark.parametrize("name", BY_MODEL)
def test_the_last_graph_draws_well_formed(name):
    view = graph_view(Entry(name, Path(f"{name}.snaxdfg"), last(name), None))
    assert problems(view["drawing"]) == []


@pytest.mark.parametrize("held, plain, fewer", [
    pytest.param(h, p, k, marks=pytest.mark.xdist_group(f"recipe-{h}"))
    for h, p, k in (("ds_cnn_v1_2", "ds_cnn_v1", 4), ("ds_cnn_v1_3", "ds_cnn_v1_1", 0))])  # fmt: skip
def test_a_held_bias_takes_fewer_crossbar_inputs_and_lowers_once_a_tile(held, plain, fewer):
    """ds_cnn_v1_2 and _v1_3: the conv's 16 int32 bias (8 words) held, read in parts of 4
    words, so the separate conv takes 4 inputs fewer; on the shared movers its 8 words rode
    the depthwise's 9-channel reader already at this size (at KWS's, 32 words raised it to 33);
    LOWER reads it once and gives the conv's 6 jobs (a pixel each) to its one load."""
    d, e = (Design(Platform.load(SNAX_FORGE), last(n)) for n in (held, plain))
    assert run_checks(d) == [] and run_checks(e) == []
    found = set_channels(d.graph, resolve(d.platform, d.graph, instances(d.graph)))
    before = set_channels(e.graph, resolve(e.platform, e.graph, instances(e.graph)))
    assert sum(found.values()) == sum(before.values()) - fewer
    steps = task_list(DesignPoint.of(d, held)).steps
    conv = next(s for s in steps if isinstance(s, Configure) and s.component == "conv")
    assert conv.values["mac"]["seed_jobs"] == 6


@pytest.mark.xdist_group("recipe-ds_cnn_v1_4")
def test_the_pointwise_apart_keeps_its_own_movers_and_the_rest_share_theirs():
    """ds_cnn_v1_4: the conv, depthwise, pool and classifier on one accelerator whose movers
    they share (``share_ports`` on a9 marks it), as ds_cnn_v1_3's; the pointwise its own
    accelerator, so its ports keep their own shape."""
    g = last("ds_cnn_v1_4")
    by = {group_of(n): accelerator_of(n) for n in _accelerated(g)}
    assert by == {"conv": "kws", "dw1": "kws", "pw1": "pw1", "pool": "kws", "fc": "kws"}
    d = Design(Platform.load(SNAX_FORGE), g)
    assert run_checks(d) == []
    shell = resolve(d.platform, g, instances(g))
    assert set_channels(g, shell) == {"pw1": 16, "kws": 24}
    (movers,) = shared_movers(g, shell).values()
    assert {u.group for m in movers for u in m.users} == {"conv", "dw1", "pool", "fc"}
