"""A broadcast seed on KWS's pointwise layer, ``pwconv2d_int_v2`` at 12 pixels, 16 × 16:
the bias b[co] seeds the array's sums z[p, co], read again for every pixel tile; the pixels'
tail (12 on 8) leaves pad copies, which read pads and write nothing; the design checks pass
(a tail on the copies' loop sums no pad), and LOWER gives the seed's streamer the pixel loop
at stride 0."""

from __future__ import annotations

from functools import cache

from snax_forge.design import Design, DesignPoint, Platform, run_checks
from snax_forge.lower import task_list
from tests.design.helpers import SNAX_FORGE
from tests.helpers import steps

SMALL = {"P": 12, "CI": 16, "CO": 16}


@cache
def bound():
    return steps("pwconv2d_int_v2", **SMALL)[-1]


def test_the_seed_reads_the_bias_per_channel_in_the_folds_terms():
    (fold,) = [n for n, _ in bound().walk() if n.id == "sum"]
    seed = fold.inputs["seed"]
    assert seed.data == "b" and seed.subset == ["8 * co_1_t + co_2_s:8 * co_1_t + co_2_s + 1"]


def test_the_design_checks_pass_with_the_pixels_tail_on_the_copies():
    assert run_checks(Design(Platform.load(SNAX_FORGE), bound())) == []


def test_the_seeds_streamer_runs_over_the_pixel_tiles_at_stride_0():
    d = Design(Platform.load(SNAX_FORGE), bound())
    assert run_checks(d) == []  # plans the memory
    (seed,) = [s for s in task_list(DesignPoint.of(d, "pw")).steps
               if getattr(s, "component", "") == "sum_seed"]  # fmt: skip
    # the output channels' tiles (2, a tile 8 int32 apart), then the pixels' (2, stride 0)
    assert seed.values["temporal_bounds"] == [2, 2]
    assert seed.values["temporal_strides"] == [32, 0]
