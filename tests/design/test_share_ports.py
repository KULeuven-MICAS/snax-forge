"""Shared movers: the crossbar's inputs by hand, the movers and their masks, the
fit rule, and the crossbar's warning and limit."""

from __future__ import annotations

import pytest

from snax_forge.design import Design
from snax_forge.design.check import NOTES, run_checks
from snax_forge.design.platform import Platform
from snax_forge.design.streamers import mover_bounds, mover_strides
from tests.helpers import steps

from .helpers import SNAX_FORGE


@pytest.mark.slow
def test_above_64_inputs_a_note_above_128_a_refusal():
    """Mvt_2 at W = 8 (84 inputs) and vecmul at W = 32 (98) pass with the note
    design.xbar_inputs; vecmul at W = 64 (194) is refused (connect.xbar_inputs); shared, mvt_v2
    takes 50 and gets no note."""
    pf = Platform.load(SNAX_FORGE)
    for name, params, n in (("mvt_v2", {"W_x1": 8, "W_x2": 8}, 84),
                            ("vecmul_v1", {"W": 32, "N": 2048}, 98)):  # fmt: skip
        d = Design(pf, steps(name, **params)[-1])
        assert run_checks(d) == []
        (note,) = NOTES["design.xbar_inputs"](d)
        assert note.message.startswith(f"{n} TCDM crossbar inputs, above 64 (l1.warn_xbar_inputs)")
    d = Design(pf, steps("mvt_v2_2", W_x1=8, W_x2=8)[-1])
    assert list(NOTES["design.xbar_inputs"](d)) == []
    wide = Design(pf, steps("vecmul_v1", W=64, N=2048)[-1])
    (p,) = [p for p in run_checks(wide) if p.code == "connect.xbar_inputs"]
    assert p.message.startswith("194 TCDM crossbar inputs, the platform takes at most 128")
    assert p.fix == "fewer lanes, or share_ports on a container between two accelerators"


def test_a_mover_takes_its_most_dimensional_users_shape_raised_to_its_widest():
    """Keyword spotting's reader 0 at its size; the conv's bias (32 words in a row), the
    pointwise's weights (8) and the pool's one word ride the depthwise's 3 × 3 window, raised
    to 3 × 11 so that 32 fit; ports of one shape keep it, as before."""
    users = [((32,), 32), ((1, 3, 3), 9), ((1, 8), 8), ((1,), 1)]
    assert mover_bounds(users) == (1, 3, 11)
    assert mover_bounds([((4,), 4), ((2,), 2)]) == (4,)
    assert mover_bounds([((2, 4), 8), ((2, 3), 6)]) == (2, 4)


def test_a_run_nests_its_stride_over_the_movers_dimensions():
    """A run's channel c lands on its c-th word: the conv's bias at 8 bytes a word on 1 × 3 ×
    11 strides 8, 8, 24, so channel i1 + 3 i2 is at 8 (i1 + 3 i2); the pointwise's weights, a
    run on their second dimension (16 bytes apart), at 16, 16, 48; a port of the mover's shape
    keeps its strides."""
    assert mover_strides((32,), [8], (1, 3, 11)) == [8, 8, 24]
    assert mover_strides((1, 8), [8, 16], (1, 3, 11)) == [16, 16, 48]
    assert mover_strides((1, 3, 3), [8, 16, 64], (1, 3, 11)) == [8, 16, 64]
    with pytest.raises(ValueError, match=r"spatial bounds \[2, 2\] on a mover of \[3, 2\]"):
        mover_strides((2, 2), [8, 16], (3, 2))
