"""blur_rows: bit for bit against a loop over Python ints at both sizes, equal to
gray_blur_threshold's row blur, and the import (slow): X stays uint8 and the graph's executor
equals the reference."""

from __future__ import annotations

import numpy as np
import pytest

from snax_forge.sdfg.loader import load

NAME = "blur_rows"
SIZES = load(NAME).sweep_sizes


@pytest.mark.parametrize("sizes", SIZES, ids=lambda s: f"{s['rows']}x{s['cols']}")
def test_the_kernel_is_the_integer_blur_bit_for_bit(sizes):
    spec = load(NAME)
    args = spec.make_inputs(np.random.default_rng(1), **sizes)
    y = args["Y"].tolist()
    want = [[(r[j] + 2 * r[j + 1] + r[j + 2]) // 4 for j in range(len(r) - 2)] for r in y]
    spec.reference(**args)
    assert args["X"].dtype == np.uint8 and args["X"].tolist() == want


@pytest.mark.slow  # the import builds its SDFG in DaCe
def test_the_import_keeps_x_uint8_and_computes_the_reference():
    from snax_forge.dfg.import_sdfg import import_kernel
    from snax_forge.dfg.reference import reference_check

    g = import_kernel(NAME)
    assert g.containers["X"].dtype == "uint8"
    for sizes in SIZES:
        g.symbols.update({s.upper(): v for s, v in sizes.items()})
        for data in ("kernel", "full"):
            reference_check(load(NAME), g, seed=3, data=data)  # raises on a difference
