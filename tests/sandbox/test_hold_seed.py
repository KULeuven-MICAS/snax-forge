"""A held seed on KWS's conv, ``conv2d_int_v1`` at its defaults (3 × 2 pixels, 16 output
channels): the bias b[co], the same for every pixel, read once into the unit in parts of a
narrower streamer; the crossbar inputs, the beats and the cycles the estimate gives, and LOWER's
refusal until SNAX-GVSoC and the RTL take one."""

from __future__ import annotations

from functools import cache

import pytest

from snax_forge.design import Design, DesignPoint, Platform, run_checks
from snax_forge.design.check import xbar_inputs
from snax_forge.design.streamers import resolve
from snax_forge.estimate import estimate
from snax_forge.estimate.data import ports
from snax_forge.lower import task_list
from snax_forge.lower.derive import LowerError
from snax_forge.sandbox import SandboxError, hold_seed, unhold_seed
from tests.design.helpers import SNAX_FORGE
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


def test_lower_refuses_a_held_seed_until_the_model_takes_one():
    with pytest.raises(LowerError, match="unhold_seed to run it"):
        task_list(DesignPoint.of(design(held()), "conv"))
