"""A pointwise (1 × 1) convolution, NHWC, with a bias and a requant: a matmul over the pixels.

The P pixels of an H × W image are the rows: ``z = x @ w + b``, x (P, CI), w (CI, CO), then
``out = min(max(z // 2^10, 0), 127)`` as int8, (P, CO), NHWC again. The product imports as
``matmul``'s (DaCe's MatMul: an elementwise product over (p, co, ci) and a sum over ci), so
GEMM1's arrays bind on it. Sizes: keyword spotting's 125 × 64 → 64 (the defaults) and a small
one for tests. ``kernels/dl/README.md``.
"""

import dace
import numpy as np

from snax_forge.sdfg.spec import KernelSpec

P, CI, CO = dace.symbol("P"), dace.symbol("CI"), dace.symbol("CO")
BIAS = (-(2**15), 2**15 - 1)
KWS = {"p": 125, "ci": 64, "co": 64}
SMALL = {"p": 12, "ci": 16, "co": 16}


def pwconv2d_int(x, wt, b, out):
    z = x @ wt.astype(np.int32) + b
    out[:] = np.minimum(np.maximum(z // np.int32(1024), 0), 127).astype(np.int8)


def make_inputs(rng, p=125, ci=64, co=64):
    """x and the weights over all of int8, the bias over ``BIAS``."""

    def i8(*shape):
        return rng.integers(-128, 127, size=shape, dtype=np.int8, endpoint=True)

    return {
        "x": i8(p, ci),
        "wt": i8(ci, co),
        "b": rng.integers(*BIAS, size=co, dtype=np.int32, endpoint=True),
        "out": np.zeros((p, co), dtype=np.int8),
    }


SPEC = KernelSpec(
    name="pwconv2d_int",
    func=pwconv2d_int,
    domain="dl",
    descriptors={
        "x": dace.int8[P, CI],
        "wt": dace.int8[CI, CO],
        "b": dace.int32[CO],
        "out": dace.int8[P, CO],
    },
    make_inputs=make_inputs,
    inout=("out",),
    flops=lambda p=125, ci=64, co=64: 2 * p * ci * co,
    bytes_moved=lambda p=125, ci=64, co=64: p * ci + ci * co + 4 * co + p * co,
    tags=("conv", "matmul", "reduction"),
    sweep_sizes=(KWS, SMALL),
    ranges={"b": BIAS},
)
