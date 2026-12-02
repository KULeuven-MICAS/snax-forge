"""A depthwise 3 × 3 convolution, stride 1, NHWC, int8, with a bias and a requant.

Each channel c of the output is its own 3 × 3 window over channel c of the input:
``z[i, j, c] = b[c] + sum over (kh, kw) of x[i + kh, j + kw, c] * w[kh, kw, c]``, then
``out = min(max(z // 2^9, 0), 127)`` as int8. The input comes padded (one pixel all round, as
TF's "same"), so the output is H × W. Written as a product over the window and a sum over its
taps, the shape DaCe's matmul imports as. Sizes: keyword spotting's 25 × 5 × 64 (the
defaults) and a small one for tests. ``kernels/dl/README.md``.
"""

import dace
import numpy as np

from snax_forge.sdfg.spec import KernelSpec

H, W, C = dace.symbol("H"), dace.symbol("W"), dace.symbol("C")
BIAS = (-(2**15), 2**15 - 1)
KWS = {"h": 25, "w": 5, "c": 64}
SMALL = {"h": 4, "w": 5, "c": 16}


def dwconv2d_int(x, wt, b, out):
    prod = np.ndarray((out.shape[0], out.shape[1], out.shape[2], 3, 3), dtype=np.int32)
    xi = x.astype(np.int32)
    wi = wt.astype(np.int32)
    for i, j, c, kh, kw in dace.map[0 : out.shape[0], 0 : out.shape[1], 0 : out.shape[2], 0:3, 0:3]:
        with dace.tasklet:
            a << xi[i + kh, j + kw, c]  # noqa: F821 (DaCe's tasklet connectors)
            k << wi[kh, kw, c]  # noqa: F821 (DaCe's tasklet connectors)
            p >> prod[i, j, c, kh, kw]  # noqa: F821 (DaCe's tasklet connectors)
            p = a * k  # noqa: F821, F841
    z = np.sum(prod, axis=(3, 4)) + b
    out[:] = np.minimum(np.maximum(z // np.int32(512), 0), 127).astype(np.int8)


def dwconv2d_int_ref(x, wt, b, out):
    """The same in NumPy: one shifted slice of x per tap, int64 sums."""
    h, w = out.shape[0], out.shape[1]
    z = np.zeros(out.shape, dtype=np.int64) + b
    for kh in range(3):
        for kw in range(3):
            z += x[kh : kh + h, kw : kw + w, :].astype(np.int64) * wt[kh, kw].astype(np.int64)
    out[:] = np.minimum(np.maximum(z // 512, 0), 127).astype(np.int8)


def make_inputs(rng, h=25, w=5, c=64):
    """x padded by one pixel and the weights over all of int8, the bias over ``BIAS``."""

    def i8(*shape):
        return rng.integers(-128, 127, size=shape, dtype=np.int8, endpoint=True)

    x = np.zeros((h + 2, w + 2, c), dtype=np.int8)
    x[1:-1, 1:-1, :] = i8(h, w, c)
    return {
        "x": x,
        "wt": i8(3, 3, c),
        "b": rng.integers(*BIAS, size=c, dtype=np.int32, endpoint=True),
        "out": np.zeros((h, w, c), dtype=np.int8),
    }


SPEC = KernelSpec(
    name="dwconv2d_int",
    func=dwconv2d_int,
    domain="dl",
    descriptors={
        "x": dace.int8[H + 2, W + 2, C],
        "wt": dace.int8[3, 3, C],
        "b": dace.int32[C],
        "out": dace.int8[H, W, C],
    },
    make_inputs=make_inputs,
    inout=("out",),
    ref=dwconv2d_int_ref,
    flops=lambda h=25, w=5, c=64: 2 * 9 * h * w * c,
    bytes_moved=lambda h=25, w=5, c=64: (h + 2) * (w + 2) * c + 9 * c + 4 * c + h * w * c,
    tags=("conv", "depthwise", "reduction"),
    sweep_sizes=(KWS, SMALL),
    ranges={"b": BIAS},
)
