"""A held seed loaded ahead and a drained output on ``mlp_int_v5_1`` at 8 × 16 (the recipe's
small sizes, K / K_u = 4 beats a job): the bias of 8 int32 (4 words) read a word a beat a job
ahead, the requant's results (4 words at int32, 1 at int8) written a word a beat; the crossbar
inputs, the cycles the estimate gives, LOWER's parts loops, and the description SNAX-GVSoC reads
and the Chisel builds."""

from __future__ import annotations

from functools import cache

import pytest

from snax_forge.design import Design, DesignPoint, Platform, run_checks
from snax_forge.design.check import xbar_inputs
from snax_forge.design.streamers import resolve
from snax_forge.estimate import estimate
from snax_forge.gen.accelerator import describe
from snax_forge.gen.rtl import catalogue, check_unit
from snax_forge.lower import task_list
from snax_forge.lower.tasks import Configure
from snax_forge.sandbox import (
    SandboxError,
    drain_output,
    hold_seed,
    undrain_output,
    unhold_seed,
)
from tests.design.helpers import SNAX_FORGE
from tests.gen.helpers import validate
from tests.helpers import steps

SIZE = {"N_u": 8, "K_u": 16}


@cache
def graphs():
    """mlp_int_v5's last graph, then held ahead, then drained (mlp_int_v5_1's last two steps)."""
    return steps("mlp_int_v5_1", **SIZE)[-3:]


def design(g):
    d = Design(Platform.load(SNAX_FORGE), g)
    assert run_checks(d) == []
    return d


def test_hold_ahead_and_drain_round_trip():
    plain, held, drained = graphs()
    assert undrain_output(drained, "requant1").to_dict() == held.to_dict()
    assert unhold_seed(held, "sum1").to_dict() == plain.to_dict()


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: hold_seed(graphs()[0], "sum1", 1, 2), "ahead 2 must be 0"),
        (lambda: drain_output(graphs()[0], "requant1", 0), "positive int"),
        (lambda: drain_output(graphs()[2], "requant1", 1), "drained already"),
        (lambda: undrain_output(graphs()[0], "requant1"), "not drained"),
        (lambda: drain_output(graphs()[0], "nope", 1), "no bound unit"),
        (lambda: drain_output(graphs()[0], "sum1", 1), "over a link"),
        (lambda: drain_output(steps("matvec_v9")[-1], "sum", 1), "carried"),
        (lambda: drain_output(steps("matmul_v2")[-1], "mac", 1), "is a bank"),
        (lambda: drain_output(steps("bicg_v4")[-1], "sum", 1), "joined by a fork"),
    ],
)
def test_refuses_with_the_fix(call, message):
    with pytest.raises(SandboxError, match=message):
        call()


def test_the_streamers_take_a_word_a_beat():
    plain, _, drained = graphs()
    a, d = design(plain), design(drained)
    p, q = (resolve(x.platform, x.graph, x.instances) for x in (a, d))
    assert (p["sum1_seed"].num_ch, q["sum1_seed"].num_ch) == (4, 1)
    assert (p["requant1_out"].num_ch, q["requant1_out"].num_ch) == (4, 1)
    assert q["requant1_out"].temporal_dims == p["requant1_out"].temporal_dims + 1  # the parts
    assert sum(xbar_inputs(d)) == sum(xbar_inputs(a)) - 6


def test_a_drain_of_words_that_do_not_split_the_beat_is_refused():
    g = drain_output(graphs()[1], "requant1", 3)  # 4 int32 words in parts of 3
    assert [p.code for p in run_checks(Design(Platform.load(SNAX_FORGE), g))] == ["connect.drain"]


def test_the_estimate_adds_the_first_loads_and_the_last_drains():
    """No job waits (4 beats a job, P_w = 4, P_o = 1 at int8 and 4 at int32): each of the three
    tasks adds its first load's 4 parts, and its last drain its parts, 1, 1 and 4."""
    plain, _, drained = graphs()
    a, b = (estimate(design(g).graph, Platform.load(SNAX_FORGE)) for g in (plain, drained))
    assert b.total_cycles == a.total_cycles + 3 * 4 + 1 + 1 + 4
    (ga,), (gb,) = a.groups, b.groups
    assert [y - x for (_, y), (_, x) in zip(gb.run_cycles, ga.run_cycles, strict=True)] == [
        5, 5, 8,
    ]  # fmt: skip


def test_lower_writes_the_parts_innermost():
    """The seed's reader and the writer run the parts as their innermost loop, a word (8 bytes)
    a part: 4 for the seed, 1 for an int8 task's results and 4 for the int32 one's; SEED_JOBS 1,
    a load a job."""
    steps_ = task_list(DesignPoint.of(design(graphs()[2]), "mlp")).steps
    conf = [s for s in steps_ if isinstance(s, Configure)]
    seeds = [s.values for s in conf if s.task_name.endswith("sum1_seed")]
    outs = [s.values for s in conf if s.task_name.endswith("requant1_out")]
    assert [(v["temporal_bounds"][0], v["temporal_strides"][0]) for v in seeds] == [(4, 8)] * 3
    assert [(v["temporal_bounds"][0], v["temporal_strides"][0]) for v in outs] == [
        (1, 8), (1, 8), (4, 8),
    ]  # fmt: skip
    accs = [s.values["sum1"] for s in conf if s.type == "accel"]
    assert [v["seed_jobs"] for v in accs] == [1, 1, 1]


def test_the_description_carries_ahead_and_the_drain_parts(tmp_path):
    point = DesignPoint.of(design(graphs()[2]), "mlp")
    acc = describe(point, str(tmp_path / "design_point.json"))
    units = {u.name: u for g in acc.groups for u in g.units}
    seed, out = units["sum1"].ports["seed"], units["requant1"].ports["out"]
    assert (seed.seed_parts, seed.seed_ahead) == (4, True)
    assert (out.dtypes, out.drain_parts) == (("int32", "int8"), (4, 1))
    validate("accelerator", acc.to_dict())
    for u in units.values():
        check_unit(acc, u, catalogue())
