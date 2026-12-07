"""A held seed on KWS's conv, ``conv2d_int_v1`` at its defaults (3 × 2 pixels, 16 output
channels): the bias b[co], the same for every pixel, read once into the unit in parts of a
narrower streamer; the crossbar inputs, the beats and the cycles the estimate gives, LOWER's
streamer and SEED_JOBS, and the description SNAX-GVSoC reads; the RTL refuses it until the Chisel
takes one."""

from __future__ import annotations

from functools import cache

import pytest

from snax_forge.design import Design, DesignPoint, Platform, run_checks
from snax_forge.design.check import xbar_inputs
from snax_forge.design.streamers import resolve
from snax_forge.estimate import estimate
from snax_forge.estimate.data import ports
from snax_forge.gen.accelerator import describe
from snax_forge.gen.blocks import GenError
from snax_forge.gen.rtl import catalogue, check_unit
from snax_forge.lower import task_list
from snax_forge.lower.tasks import Configure
from snax_forge.sandbox import SandboxError, hold_seed, unhold_seed
from tests.design.helpers import SNAX_FORGE
from tests.gen.helpers import validate
from tests.helpers import steps

WORDS = 2  # of the bias' 8 (16 int32), so 4 parts


@cache
def bound():
    return steps("conv2d_int_v1")[-1]


@cache
def held():
    return hold_seed(bound(), "mac", WORDS)


def design(g):
    d = Design(Platform.load(SNAX_FORGE), g)
    assert run_checks(d) == []
    return d


def test_hold_and_unhold_round_trip():
    assert unhold_seed(held(), "mac").to_dict() == bound().to_dict()


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: hold_seed(bound(), "requant", 2), "requant has no seed"),
        (lambda: hold_seed(held(), "mac", 2), "already"),
        (lambda: unhold_seed(bound(), "mac"), "not held"),
        (lambda: hold_seed(bound(), "mac", 0), "positive int"),
        (lambda: hold_seed(bound(), "nope", 2), "no bound unit"),
    ],
)
def test_hold_seed_refuses_with_the_fix(call, message):
    with pytest.raises(SandboxError, match=message):
        call()


def test_the_seeds_streamer_takes_the_parts_on_fewer_channels():
    plain = resolve(Platform.load(SNAX_FORGE), bound(), design(bound()).instances)["mac_seed"]
    d = design(held())
    s = resolve(d.platform, d.graph, d.instances)["mac_seed"]
    assert (plain.num_ch, s.num_ch) == (8, WORDS)
    assert (plain.temporal_dims, s.temporal_dims) == (3, 1)  # the pixels' loops, then the parts
    assert sum(xbar_inputs(d)) == sum(xbar_inputs(design(bound()))) - (8 - WORDS)


def test_the_estimate_reads_it_once_and_waits_for_its_parts():
    p, q = ports(bound())["mac.seed"], ports(held())["mac.seed"]
    assert (p.beats, p.num_ch) == (6, 8)  # every pixel's fold, 8 words a beat
    assert (q.beats, q.num_ch) == (4, WORDS)  # once, in 4 parts
    a, b = (estimate(design(g).graph, Platform.load(SNAX_FORGE)) for g in (bound(), held()))
    assert b.total_cycles == a.total_cycles + 4


def test_lower_reads_the_parts_once_and_writes_the_jobs_a_load_starts():
    """The seed's streamer runs the parts as its innermost loop (WORDS words, 16 bytes, a part)
    and no pixel loop; the unit's SEED_JOBS is its 6 jobs (a pixel each) over its one load."""
    steps_ = task_list(DesignPoint.of(design(held()), "conv")).steps
    seed = next(s for s in steps_ if isinstance(s, Configure) and s.task_name.endswith("mac_seed"))
    assert (seed.values["temporal_bounds"], seed.values["temporal_strides"]) == ([4], [16])
    acc = next(s for s in steps_ if isinstance(s, Configure) and s.type == "accel")
    assert acc.values["mac"]["seed_jobs"] == 6
    plain = task_list(DesignPoint.of(design(bound()), "conv")).steps
    assert all("seed_jobs" not in str(s.values) for s in plain if isinstance(s, Configure))


def test_the_description_holds_its_parts_and_the_rtl_waits_for_the_chisel(tmp_path):
    """accelerator.json: the seed port's parts and the unit's SEED_JOBS CSR, which SNAX-GVSoC
    reads; gen-rtl refuses it until the Chisel builds a held seed."""
    point = DesignPoint.of(design(held()), "conv")
    acc = describe(point, str(tmp_path / "design_point.json"))
    (mac,) = [u for g in acc.groups for u in g.units if u.name == "mac"]
    assert mac.ports["seed"].seed_parts == 4
    assert "SEED_JOBS" in [c.name for c in mac.csrs]
    validate("accelerator", acc.to_dict())
    with pytest.raises(GenError, match="unhold_seed for the RTL"):
        check_unit(acc, mac, catalogue())
