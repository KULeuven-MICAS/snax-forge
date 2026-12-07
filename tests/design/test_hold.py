"""A held broadcast on a unit without a bank: iexp's row max and qmul's reciprocal.

At N 32, M 32, W 8 in row order (each row's 4 beats one after another) the row value skips the
innermost firing loop, so it is held for its 4 firings: ``hold_loops`` gives that loop,
``port_loops`` drops it, so ``connect.pack`` sees the value read once a row, contiguous, and the
design checks pass (read every beat, a sliced value would step 0 elements a beat). Two held
inputs of one unit that skip loops of different counts are refused (``connect.hold``).
"""

from __future__ import annotations

import pytest

from snax_forge.design import Design, Platform, run_checks
from snax_forge.design.streamers import (
    accelerated,
    firing_loops,
    hold_beats,
    hold_loops,
    instance_of,
    is_held,
    port_loops,
)
from tests.sandbox import simd_programs as progs
from tests.sandbox.helpers import bound_simd

from .helpers import SNAX_FORGE

ROW = {"N": 32, "M": 32}


def _unit(g):
    (n,) = accelerated(g)
    return n, instance_of(n), firing_loops(g, n)


@pytest.mark.parametrize("prog", [progs.iexp, progs.qmul])
def test_the_row_value_is_held_for_its_row_and_the_design_checks_pass(prog):
    g = bound_simd(prog, 8, **ROW)
    n, inst, loops = _unit(g)
    assert [(lp.count) for lp in loops] == [32, 4]
    assert [lp.count for lp in hold_loops(inst, "b", n.inputs["b"], loops)] == [4]
    assert not is_held(inst, "a", n.inputs["a"], loops)
    assert [lp.count for lp in port_loops(inst, "b", n.inputs["b"], loops)] == [32]
    assert hold_beats(inst, dict(n.inputs), loops) == 4
    assert run_checks(Design(Platform.load(SNAX_FORGE), g)) == []


def test_one_beat_a_row_holds_nothing():
    """At M = W a row is one beat: the value is read every firing, as before."""
    g = bound_simd(progs.iexp, 8, N=32, M=8)
    n, inst, loops = _unit(g)
    assert not is_held(inst, "b", n.inputs["b"], loops)
    assert hold_beats(inst, dict(n.inputs), loops) == 1
    assert run_checks(Design(Platform.load(SNAX_FORGE), g)) == []


def test_two_held_inputs_of_different_rates_are_refused():
    """x[i] skips p and the beats of a row (H = 2 · 2), y[i, p] only the beats (H = 2)."""
    g = bound_simd(progs.two_rates, 8, N=4, P=2, M=16)
    n, inst, loops = _unit(g)
    with pytest.raises(ValueError, match=r"b every 4, c every 2 firings"):
        hold_beats(inst, dict(n.inputs), loops)
    (p,) = run_checks(Design(Platform.load(SNAX_FORGE), g))
    assert p.code == "connect.hold"
    assert "interchange_map" in p.fix
