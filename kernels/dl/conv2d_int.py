"""A 2-D convolution, NHWC, with a bias and a requant: keyword spotting's first layer.

``z[i, j, co] = b[co] + sum over (ci, kh, kw) of x[S i + kh, S j + kw, ci] * w[kh, kw, ci, co]``,
then ``out = min(max(z // 2^10, 0), 127)`` as int8. KH × KW = 10 × 4 and stride S = 2 are
fixed, the sizes are symbols. The input comes padded (TF's "same": 49 × 10 becomes 58 × 12,
4 rows on top, 5 below, a column each side) and is stored as int32 with its values over int8's
range (``ranges``), so a window row of Cin = 1 is two aligned words. Written as a product over
the window and a sum over its taps, as ``dwconv2d_int``. Sizes: keyword spotting's 49 × 10 → 25 × 5,
1 → 64 channels (the defaults) and a small one for tests. ``kernels/dl/README.md``.
"""

import dace
import numpy as np

from snax_forge.sdfg.spec import KernelSpec

H, W, CI, CO = (dace.symbol(s) for s in ("H", "W", "CI", "CO"))
KH, KW, S = 10, 4, 2
I8 = (-128, 127)
BIAS = (-(2**15), 2**15 - 1)
KWS = {"h_in": 49, "w_in": 10, "ci": 1, "co": 64}
SMALL = {"h_in": 5, "w_in": 4, "ci": 1, "co": 16}


def conv2d_int(x, wt, b, out):
    prod = np.ndarray(
        (out.shape[0], out.shape[1], out.shape[2], wt.shape[2], KH, KW), dtype=np.int32
    )
    wi = wt.astype(np.int32)
    for i, j, co, ci, kh, kw in dace.map[
        0 : out.shape[0], 0 : out.shape[1], 0 : out.shape[2], 0 : wt.shape[2], 0:KH, 0:KW
    ]:
        with dace.tasklet:
            a << x[S * i + kh, S * j + kw, ci]  # noqa: F821 (DaCe's tasklet connectors)
            k << wi[kh, kw, ci, co]  # noqa: F821 (DaCe's tasklet connectors)
            p >> prod[i, j, co, ci, kh, kw]  # noqa: F821 (DaCe's tasklet connectors)
            p = a * k  # noqa: F821, F841
    z = np.sum(prod, axis=(3, 4, 5)) + b
    out[:] = np.minimum(np.maximum(z // np.int32(1024), 0), 127).astype(np.int8)


def conv2d_int_ref(x, wt, b, out):
    """The same in NumPy: one strided slice of x per tap, int64 sums."""
    h, w = out.shape[0], out.shape[1]
    z = np.zeros(out.shape, dtype=np.int64) + b
    for kh in range(KH):
        for kw in range(KW):
            win = x[kh : kh + S * h : S, kw : kw + S * w : S, :].astype(np.int64)
            z += win @ wt[kh, kw].astype(np.int64)
    out[:] = np.minimum(np.maximum(z // 1024, 0), 127).astype(np.int8)


def out_size(n_in: int) -> int:
    """TF's "same" output size at stride S: ceil(n_in / S)."""
    return -(-n_in // S)


def make_inputs(rng, h_in=49, w_in=10, ci=1, co=64):
    """x over int8's range (stored as int32) inside TF's "same" padding, which puts half the
    padding, rounded down, on top and at the left; the weights over int8, the bias over
    ``BIAS``."""
    h, w = out_size(h_in), out_size(w_in)
    rows, cols = S * (h - 1) + KH, S * (w - 1) + KW
    top, left = (rows - h_in) // 2, (cols - w_in) // 2
    x = np.zeros((rows, cols, ci), dtype=np.int32)
    x[top : top + h_in, left : left + w_in, :] = rng.integers(
        *I8, size=(h_in, w_in, ci), dtype=np.int32, endpoint=True
    )
    return {
        "x": x,
        "wt": rng.integers(*I8, size=(KH, KW, ci, co), dtype=np.int8, endpoint=True),
        "b": rng.integers(*BIAS, size=co, dtype=np.int32, endpoint=True),
        "out": np.zeros((h, w, co), dtype=np.int8),
    }


def macs(h_in=49, w_in=10, ci=1, co=64):
    return KH * KW * ci * co * out_size(h_in) * out_size(w_in)


SPEC = KernelSpec(
    name="conv2d_int",
    func=conv2d_int,
    domain="dl",
    descriptors={
        "x": dace.int32[S * (H - 1) + KH, S * (W - 1) + KW, CI],
        "wt": dace.int8[KH, KW, CI, CO],
        "b": dace.int32[CO],
        "out": dace.int8[H, W, CO],
    },
    make_inputs=make_inputs,
    inout=("out",),
    ref=conv2d_int_ref,
    flops=lambda **s: 2 * macs(**s),
    bytes_moved=lambda h_in=49, w_in=10, ci=1, co=64: (
        4 * (S * (out_size(h_in) - 1) + KH) * (S * (out_size(w_in) - 1) + KW) * ci
        + KH * KW * ci * co
        + 4 * co
        + out_size(h_in) * out_size(w_in) * co
    ),
    tags=("conv", "reduction"),
    sweep_sizes=(KWS, SMALL),
    ranges={"x": I8, "b": BIAS},
)
