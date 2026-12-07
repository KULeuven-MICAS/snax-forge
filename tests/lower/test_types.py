"""LOWER's per-task element type and a prefix group's tail at identity.

``mm_tail_int_v2`` at its check size (8 × 8 × 8): x @ w's run writes ``A_TYPE`` 1 and
``OUT_TYPE`` 1 (int8 both), the requant at its own literals, and turns on 8 of ``mul_a``'s 16
channels and of ``requant_out``'s 32; e @ v's run writes both types 0 (int16, int32), the
requant at identity (d 1, lo and hi int32's limits), every channel on; its sum's output goes
out through the requant's writer. A unit without a typed port writes no type.
"""

from __future__ import annotations

import pytest

from snax_forge.design import Design, DesignPoint, Platform, run_checks
from snax_forge.lower import task_list
from snax_forge.lower.c import job_writes
from tests.design.helpers import SNAX_FORGE
from tests.helpers import steps

CHECK = {"M": 8, "K": 8, "N": 8, "L": 8}


@pytest.fixture(scope="module")
def tasks():
    d = Design(Platform.load(SNAX_FORGE), steps("mm_tail_int_v2", **CHECK)[-1])
    assert run_checks(d) == []
    point = DesignPoint.of(d, "mm_tail_int_v2")
    return point, task_list(point)


def _accel(tasks, name):
    return next(s for s in tasks[1].accel_steps() if s.task_name == name)


def _streamer(tasks, name):
    return next(s for s in tasks[1].steps if getattr(s, "task_name", None) == name)


def test_each_run_writes_its_types_and_the_requant_its_literals_or_identity(tasks):
    z, u = _accel(tasks, "z_mult_mm").values, _accel(tasks, "u_mult_mm").values
    assert (z["mul"]["types"], z["requant"]["types"]) == ({"a": 1}, {"out": 1})
    assert (u["mul"]["types"], u["requant"]["types"]) == ({"a": 0}, {"out": 0})
    assert {k: z["requant"][k] for k in ("d", "lo", "hi")} == {
        "d": {"value": 1024}, "lo": {"value": -128}, "hi": {"value": 127}}  # fmt: skip
    assert {k: u["requant"][k] for k in ("d", "lo", "hi")} == {
        "d": {"value": 1}, "lo": {"value": -(2**31)}, "hi": {"value": 2**31 - 1}}  # fmt: skip
    assert "types" not in z["sum"]
    assert (z["requant"]["n"], u["requant"]["n"]) == (1, 1)  # one result of the 8 x 8 array


def test_a_narrower_task_turns_on_its_first_channels(tasks):
    assert _streamer(tasks, "z_mult_mul_a").values["channels"] == 8
    assert _streamer(tasks, "u_mult_mul_a").values["channels"] == 16
    assert _streamer(tasks, "floordiv_requant_out").values["channels"] == 8
    tail = _streamer(tasks, "sum_1_requant_requant_out")
    assert tail.values["channels"] == 32
    assert "channels" not in _streamer(tasks, "z_mult_mul_b").values


def test_the_program_writes_each_types_csr_after_the_units_others(tasks):
    point, _ = tasks
    from snax_forge.design.streamers import instances

    found = instances(point.graph)
    writes = job_writes(found, _accel(tasks, "u_mult_mm").values, set())
    assert [(u, k, v) for u, k, v in writes if k.endswith("_TYPE")] == [
        ("mul", "A_TYPE", 0), ("requant", "OUT_TYPE", 0)]  # fmt: skip
