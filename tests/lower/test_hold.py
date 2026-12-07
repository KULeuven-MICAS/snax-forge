"""LOWER's HOLD_BEATS: a unit without a bank that holds a broadcast gets its H per task.

iexp and qmul at N 32, M 32, W 8 in row order: the task's values carry ``hold`` 4 (a row's 4
beats), the program writes HOLD_BEATS 4 after the unit's other CSRs, and m's (f's) streamer runs
over the rows alone; at M = W nothing is held and nothing is written. A task list's ``hold`` below
2 is refused.
"""

from __future__ import annotations

import pytest

from snax_forge.design import Design, DesignPoint, Platform, run_checks
from snax_forge.design.streamers import instances
from snax_forge.lower import task_list
from snax_forge.lower.c import job_values
from snax_forge.lower.tasks import TaskList, check_values
from tests.design.helpers import SNAX_FORGE
from tests.sandbox import simd_programs as progs
from tests.sandbox.helpers import bound_simd


def _point(prog, **symbols: int) -> DesignPoint:
    d = Design(Platform.load(SNAX_FORGE), bound_simd(prog, 8, **symbols))
    assert run_checks(d) == []  # the memory plan too
    return DesignPoint.of(d, "p")


@pytest.mark.parametrize(("prog", "words"), [(progs.iexp, 4), (progs.qmul, 16)])
def test_the_task_holds_the_row_value_for_its_four_beats(prog, words):
    """m int8 (8 a word), f int32 (2 a word): the 32 row values one pop a row."""
    point = _point(prog, N=32, M=32)
    (task,) = task_list(point).accel_steps()
    assert task.values == {"n": 128, "hold": 4}
    inst = instances(point.graph)["acc"]
    assert job_values(inst, task.values) == {"JOBS": 128, "HOLD_BEATS": 4}
    streams = {s.component: s.values for s in task_list(point).steps
               if getattr(s, "type", None) == "streamer"}  # fmt: skip
    assert streams["acc_b"]["temporal_bounds"] == [words]


def test_one_beat_a_row_writes_no_hold_beats():
    point = _point(progs.iexp, N=32, M=8)
    (task,) = task_list(point).accel_steps()
    assert task.values == {"n": 32}


def test_a_hold_below_two_is_refused():
    point = _point(progs.iexp, N=32, M=32)
    d = task_list(point).to_dict()
    accel = next(s for s in d["steps"] if s.get("type") == "accel")
    accel["values"]["hold"] = 1
    with pytest.raises(ValueError, match=r"hold 1; the firings a held input keeps its beat"):
        check_values(TaskList.from_dict(d), point)
