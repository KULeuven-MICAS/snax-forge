"""gray_blur_threshold: bit for bit against a loop over Python ints at both sizes and at both
ends of t's range, the README's 6 × 8 example, t's range keeping T two-valued on full-range
data, and the import (slow): Y, X and V stay uint8, and the graph's executor equals the
reference."""

from __future__ import annotations

import numpy as np
import pytest

from snax_forge.sdfg.loader import load

NAME = "gray_blur_threshold"
SIZES = load(NAME).sweep_sizes
LO, HI = load(NAME).ranges["t"]


def _loop(r, g, b, t: int) -> list[list[int]]:
    """The four passes over Python ints: no wrap, floor division, the border skipped."""
    rows, cols = len(r), len(r[0])
    y = [[(77 * int(r[i][j]) + 150 * int(g[i][j]) + 29 * int(b[i][j])) // 256
          for j in range(cols)] for i in range(rows)]  # fmt: skip
    x = [[(y[i][j] + 2 * y[i][j + 1] + y[i][j + 2]) // 4 for j in range(cols - 2)]
         for i in range(rows)]  # fmt: skip
    v = [[(x[i][j] + 2 * x[i + 1][j] + x[i + 2][j]) // 4 for j in range(cols - 2)]
         for i in range(rows - 2)]  # fmt: skip
    return [[255 if p >= t else 0 for p in row] for row in v]


@pytest.mark.parametrize("sizes", SIZES, ids=lambda s: f"{s['rows']}x{s['cols']}")
@pytest.mark.parametrize("t", (LO, 128, HI))
def test_the_kernel_is_the_integer_pipeline_bit_for_bit(sizes, t):
    spec = load(NAME)
    args = spec.make_inputs(np.random.default_rng(1), **sizes)
    args["t"] = np.int16(t)
    want = _loop(args["R"], args["G"], args["B"], t)
    spec.reference(**args)
    assert args["T"].dtype == np.uint8 and args["T"].tolist() == want


def test_the_readme_example():
    """A bright square on a dark background, t = 150: the blurs round its corners off."""
    square = np.zeros((6, 8), dtype=bool)
    square[1:5, 3:7] = True
    r, g, b = (np.where(square, hi, lo).astype(np.uint8)
               for lo, hi in ((60, 230), (50, 210), (40, 170)))  # fmt: skip
    out = np.zeros((4, 6), dtype=np.uint8)
    load(NAME).reference(R=r, G=g, B=b, t=np.int16(150), T=out)
    assert out.tolist() == [
        [0, 0, 0, 255, 255, 0],
        [0, 0, 255, 255, 255, 255],
        [0, 0, 255, 255, 255, 255],
        [0, 0, 0, 255, 255, 0],
    ]


@pytest.mark.parametrize("sizes", SIZES, ids=lambda s: f"{s['rows']}x{s['cols']}")
def test_t_inside_its_range_keeps_both_values_in_t(sizes):
    """On uniform RGB, V has a mean near 126 and a spread near 18: at either end of t's range
    between 10 % and 90 % of T is 255, so a check sees both values."""
    spec = load(NAME)
    for t in (LO, HI):
        args = spec.make_inputs(np.random.default_rng(0), **sizes)
        args["t"] = np.int16(t)
        spec.reference(**args)
        assert 0.1 < np.mean(args["T"] == 255) < 0.9


@pytest.mark.slow  # each import builds its SDFG in DaCe
def test_the_import_keeps_the_passes_uint8_and_computes_the_reference():
    from snax_forge.dfg.import_sdfg import import_kernel
    from snax_forge.dfg.reference import reference_check

    g = import_kernel(NAME)
    assert {g.containers[c].dtype for c in ("y", "x", "v", "T")} == {"uint8"}
    for sizes in SIZES:
        for s, v in sizes.items():
            g.symbols[s.upper()] = v
        for data in ("kernel", "full"):
            gold = reference_check(load(NAME), g, seed=3, data=data)  # raises on a difference
            assert LO <= int(gold.inputs["t"]) <= HI
