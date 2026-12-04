"""Lanes over two maps on KWS's depthwise layer, ``dwconv2d_int_v1`` at 4 × 5 × 16: the 3 × 3
taps of a window are one unit's 9 lanes (kh, kw), copied over 8 channels; each lane map
becomes a range of its own on the bound memlets, the beat holds the taps as one run (tap t of
copy c at element 8 t + c), and LOWER gives each lane map a spatial stride. Beside it the
conv's row form, ``conv2d_int_v2``, whose seed b[co] uses only a copy variable: it folds what
its fold's output folds, read again for every pixel."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pytest

from snax_forge.design import Design, DesignPoint, Platform, run_checks
from snax_forge.design.streamers import beat_map, port_shape
from snax_forge.lower import task_list
from snax_forge.sandbox import SandboxError, bind, unbind
from snax_forge.viz.dfg.api import Entry, graph_view
from tests.design.helpers import SNAX_FORGE
from tests.helpers import steps

SMALL = {"H": 4, "W": 5, "C": 16}


@cache
def dw() -> tuple:
    return steps("dwconv2d_int_v1", **SMALL)


def _node(g, name):
    (n,) = [n for n, _ in g.walk() if n.id == name]
    return n


def _streamer(d: Design, group: str, name: str):
    (s,) = [s for s in task_list(DesignPoint.of(d, group)).steps
            if getattr(s, "component", "") == name]  # fmt: skip
    return s


def test_each_lane_map_is_a_range_of_the_bound_memlets():
    mul = _node(dw()[-1], "kernel_dwconv2d_int_dwconv2d_int_27")
    assert mul.inputs["a"].subset == ["h_t:h_t + 3", "w_t:w_t + 3", "8 * c_1_t + c_2_s"]
    assert mul.inputs["b"].subset == ["0:3", "0:3", "8 * c_1_t + c_2_s"]
    assert mul.attrs["params"]["W"] == 9


def test_the_taps_are_one_run_of_the_beat():
    g = dw()[-1]
    mul = _node(g, "kernel_dwconv2d_int_dwconv2d_int_27")
    assert port_shape(g, mul, "a", [9]) == [8, 3, 3]  # copies in a word, then kw, then kh
    assert beat_map(g, mul, "a", [9]) == ([1], 8)


def test_the_design_checks_pass_and_lower_gives_each_lane_map_a_stride():
    d = Design(Platform.load(SNAX_FORGE), dw()[-1])
    assert run_checks(d) == []
    a = _streamer(d, "dw", "mul_a")
    # x is 6 × 7 × 16 int8: a channel tile 8 bytes, a pixel 16, a row 112
    assert a.values["spatial_strides"] == [8, 16, 112]
    assert a.values["temporal_bounds"] == [2, 5, 4]
    assert a.values["temporal_strides"] == [8, 16, 112]


def test_unbind_gives_back_both_lane_maps():
    before = dw()[6]  # the product nest tagged, before its bind
    after = bind(before, "kernel_dwconv2d_int_dwconv2d_int_27", "simd", "chisel_tiled_spatial",
                 "mul", lane_maps=2)  # fmt: skip
    assert unbind(after, "kernel_dwconv2d_int_dwconv2d_int_27").to_dict() == before.to_dict()


def test_more_lane_maps_than_spatial_maps_are_refused():
    with pytest.raises(SandboxError, match="lane_maps = 4 takes the 4 spatial maps"):
        bind(dw()[6], "kernel_dwconv2d_int_dwconv2d_int_27", "simd", "chisel_tiled_spatial",
             "mul", lane_maps=4)  # fmt: skip


def test_a_seed_on_a_copy_variable_folds_its_outputs_loops():
    g = steps("conv2d_int_v2", H=3, W=2, CO=16)[-1]
    d = Design(Platform.load(SNAX_FORGE), g)
    assert run_checks(d) == []
    seed = _streamer(d, "conv", "sum_seed")
    # b[co] over the copies: read again for each of the 3 × 2 pixels, the window's 10 rows folded
    assert seed.values["temporal_bounds"] == [2, 3]
    assert seed.values["temporal_strides"] == [0, 0]


def test_a_link_between_copied_units_moves_one_beat_a_firing():
    """The viewer's link boxes: one beat a firing carries all 8 copies, so the copy loop is
    not among the loops the link moves a beat under."""
    g = dw()[-1]
    v = graph_view(Entry(g.name, Path(g.name), g, None), expanded=("dw",))
    subs = {b["id"]: b.get("sub") for b in v["drawing"]["nodes"] if b["kind"] == "link"}
    assert subs == {"link:mul.out>sum.a": "a beat per h_t, w_t, c_1_t",
                    "link:sum.out>requant.a": "a beat per h_t, w_t, c_1_t"}  # fmt: skip
