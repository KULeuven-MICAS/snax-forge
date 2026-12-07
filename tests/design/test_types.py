"""A port's element type per task in the design checks and the shell.

``mm_tail_int_v1`` (x @ w and e @ v on one inner array, the requant through L1) and
``mm_tail_int_v2`` (the requant linked behind the array, e @ v on the chain's first two units)
at their check size: ``mul.a`` takes int8 and int16, v2's ``requant.out`` int8 and int32; the
checks pass and the shell's streamer for such a port is the widest type's, masked. Refused: a
port taking int8 and uint8 (one signedness), with the fix.
"""

from __future__ import annotations

import pytest

from snax_forge.design import Design, Platform, run_checks
from snax_forge.design.streamers import port_types, resolve, type_bounds, word_bounds
from snax_forge.dfg import Graph
from tests.helpers import steps

from .helpers import SNAX_FORGE

CHECK = {"M": 8, "K": 8, "N": 8, "L": 8}


@pytest.mark.parametrize("recipe", ["mm_tail_int_v1", "mm_tail_int_v2"])
def test_both_recipes_pass_the_checks(recipe):
    g = steps(recipe, **CHECK)[-1]
    d = Design(Platform.load(SNAX_FORGE), g)
    assert run_checks(d) == []
    assert port_types(g, "mul", "a") == ["int16", "int8"]
    s = resolve(d.platform, g, d.instances)["mul_a"]
    assert (s.dtype, s.dtypes, s.masked, s.num_ch) == ("int16", ("int16", "int8"), True, 16)
    assert (word_bounds(s), type_bounds(g, s, "int8", 64)) == ((2, 8), (1, 8))
    assert not resolve(d.platform, g, d.instances)["mul_b"].masked


def test_the_tail_writer_takes_int8_and_int32():
    g = steps("mm_tail_int_v2", **CHECK)[-1]
    d = Design(Platform.load(SNAX_FORGE), g)
    assert run_checks(d) == []
    s = resolve(d.platform, g, d.instances)["requant_out"]
    assert (s.dtypes, s.num_ch, word_bounds(s), type_bounds(g, s, "int8", 64)) == (
        ("int32", "int8"), 32, (4, 8), (1, 8))  # fmt: skip


def test_one_signedness_on_a_port():
    gd = steps("mm_tail_int_v1", **CHECK)[-1].to_dict()
    gd["containers"]["e"]["dtype"] = "uint8"
    problems = [p for p in run_checks(Design(Platform.load(SNAX_FORGE), Graph.from_dict(gd)))
                if p.code == "connect.dtype" and p.where == "streamer mul_a"]  # fmt: skip
    (p,) = problems
    assert "gets int8 from z_mult, uint8 from u_mult" in p.message
    assert "only when all are signed or all unsigned ints" in p.message
    assert "one signedness" in p.fix
