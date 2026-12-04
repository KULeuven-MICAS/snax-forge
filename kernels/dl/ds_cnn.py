"""Keyword spotting's DS-CNN (MLPerf Tiny) in integers, whole: a conv, four depthwise-separable
pairs, an average pool and a classifier.

The layers are ``conv2d_int``, ``dwconv2d_int`` and ``pwconv2d_int`` written into one program:
the conv (10 × 4, stride 2, shift 10) writes into the interior of ``pa``, a buffer padded by
one pixel all round whose border stays zero; each depthwise (3 × 3, shift 9) reads a padded
buffer and writes ``d``; each pointwise (shift 10) reads ``d`` and writes the interior of the
other padded buffer, so ``pa`` and ``pb`` take turns, but the fourth, which writes ``act``
(``d`` and ``act`` are scratch, in L1 alone).
The pool sums the H · W pixels of each channel (shift 7), and the classifier is a matvec with a
bias and no requant, its sums the logits. The pointwise keeps the pixels as (i, j), so every
address is affine in the loops and its output lands straight in the next padded buffer. Every
requant is ``min(max(z // 2^s, 0), 127)`` as int8. The weights of the four pairs are stacked
on their first dimension. ``pa`` and ``pb`` are inputs at zero: their padding is data (as arguments they go back to
L2 at the end, as every non-transient written).
``ds_cnn_ref`` runs the same in NumPy; sizes: keyword spotting's (the defaults) and a small one.
"""

import dace
import numpy as np

from snax_forge.sdfg.spec import KernelSpec

H, W, C, N = (dace.symbol(s) for s in ("H", "W", "C", "N"))
KH, KW, S = 10, 4, 2
I8 = (-128, 127)
BIAS = (-(2**15), 2**15 - 1)
KWS = {"h": 25, "w": 5, "c": 64, "n": 12}
SMALL = {"h": 3, "w": 2, "c": 16, "n": 12}


def ds_cnn(x, w0, b0, wd, bd, wp, bp, wf, bf, pa, pb, out):
    # the conv into pa's interior
    prod0 = np.ndarray((H, W, C, 1, KH, KW), dtype=np.int32)
    for i, j, co, ci, kh, kw in dace.map[0:H, 0:W, 0:C, 0:1, 0:KH, 0:KW]:
        with dace.tasklet:
            a << x[S * i + kh, S * j + kw, ci]  # noqa: F821 (DaCe's tasklet connectors)
            k << w0[kh, kw, ci, co]  # noqa: F821 (DaCe's tasklet connectors)
            p >> prod0[i, j, co, ci, kh, kw]  # noqa: F821 (DaCe's tasklet connectors)
            p = a * k  # noqa: F821
    z0 = np.sum(prod0, axis=(3, 4, 5)) + b0
    pa[1 : H + 1, 1 : W + 1, :] = np.minimum(np.maximum(z0 // np.int32(1024), 0), 127).astype(
        np.int8
    )
    # pair 1: pa -> d -> pb
    d = np.ndarray((H, W, C), dtype=np.int8)
    prod1 = np.ndarray((H, W, C, 3, 3), dtype=np.int32)
    for i, j, ch, kh, kw in dace.map[0:H, 0:W, 0:C, 0:3, 0:3]:
        with dace.tasklet:
            a << pa[i + kh, j + kw, ch]  # noqa: F821 (DaCe's tasklet connectors)
            k << wd[0, kh, kw, ch]  # noqa: F821 (DaCe's tasklet connectors)
            p >> prod1[i, j, ch, kh, kw]
            p = dace.int32(a) * dace.int32(k)  # noqa: F821
    z1 = np.sum(prod1, axis=(3, 4)) + bd[0]
    d[:] = np.minimum(np.maximum(z1 // np.int32(512), 0), 127).astype(np.int8)
    prod2 = np.ndarray((H, W, C, C), dtype=np.int32)
    for i, j, co, ci in dace.map[0:H, 0:W, 0:C, 0:C]:
        with dace.tasklet:
            a << d[i, j, ci]  # noqa: F821 (DaCe's tasklet connectors)
            k << wp[0, ci, co]  # noqa: F821 (DaCe's tasklet connectors)
            p >> prod2[i, j, co, ci]
            p = dace.int32(a) * dace.int32(k)  # noqa: F821
    z2 = np.sum(prod2, axis=3) + bp[0]
    pb[1 : H + 1, 1 : W + 1, :] = np.minimum(np.maximum(z2 // np.int32(1024), 0), 127).astype(
        np.int8
    )
    # pair 2: pb -> d -> pa
    prod3 = np.ndarray((H, W, C, 3, 3), dtype=np.int32)
    for i, j, ch, kh, kw in dace.map[0:H, 0:W, 0:C, 0:3, 0:3]:
        with dace.tasklet:
            a << pb[i + kh, j + kw, ch]  # noqa: F821 (DaCe's tasklet connectors)
            k << wd[1, kh, kw, ch]  # noqa: F821 (DaCe's tasklet connectors)
            p >> prod3[i, j, ch, kh, kw]
            p = dace.int32(a) * dace.int32(k)  # noqa: F821
    z3 = np.sum(prod3, axis=(3, 4)) + bd[1]
    d[:] = np.minimum(np.maximum(z3 // np.int32(512), 0), 127).astype(np.int8)
    prod4 = np.ndarray((H, W, C, C), dtype=np.int32)
    for i, j, co, ci in dace.map[0:H, 0:W, 0:C, 0:C]:
        with dace.tasklet:
            a << d[i, j, ci]  # noqa: F821 (DaCe's tasklet connectors)
            k << wp[1, ci, co]  # noqa: F821 (DaCe's tasklet connectors)
            p >> prod4[i, j, co, ci]
            p = dace.int32(a) * dace.int32(k)  # noqa: F821
    z4 = np.sum(prod4, axis=3) + bp[1]
    pa[1 : H + 1, 1 : W + 1, :] = np.minimum(np.maximum(z4 // np.int32(1024), 0), 127).astype(
        np.int8
    )
    # pair 3: pa -> d -> pb
    prod5 = np.ndarray((H, W, C, 3, 3), dtype=np.int32)
    for i, j, ch, kh, kw in dace.map[0:H, 0:W, 0:C, 0:3, 0:3]:
        with dace.tasklet:
            a << pa[i + kh, j + kw, ch]  # noqa: F821 (DaCe's tasklet connectors)
            k << wd[2, kh, kw, ch]  # noqa: F821 (DaCe's tasklet connectors)
            p >> prod5[i, j, ch, kh, kw]
            p = dace.int32(a) * dace.int32(k)  # noqa: F821
    z5 = np.sum(prod5, axis=(3, 4)) + bd[2]
    d[:] = np.minimum(np.maximum(z5 // np.int32(512), 0), 127).astype(np.int8)
    prod6 = np.ndarray((H, W, C, C), dtype=np.int32)
    for i, j, co, ci in dace.map[0:H, 0:W, 0:C, 0:C]:
        with dace.tasklet:
            a << d[i, j, ci]  # noqa: F821 (DaCe's tasklet connectors)
            k << wp[2, ci, co]  # noqa: F821 (DaCe's tasklet connectors)
            p >> prod6[i, j, co, ci]
            p = dace.int32(a) * dace.int32(k)  # noqa: F821
    z6 = np.sum(prod6, axis=3) + bp[2]
    pb[1 : H + 1, 1 : W + 1, :] = np.minimum(np.maximum(z6 // np.int32(1024), 0), 127).astype(
        np.int8
    )
    # pair 4: pb -> d -> act
    prod7 = np.ndarray((H, W, C, 3, 3), dtype=np.int32)
    for i, j, ch, kh, kw in dace.map[0:H, 0:W, 0:C, 0:3, 0:3]:
        with dace.tasklet:
            a << pb[i + kh, j + kw, ch]  # noqa: F821 (DaCe's tasklet connectors)
            k << wd[3, kh, kw, ch]  # noqa: F821 (DaCe's tasklet connectors)
            p >> prod7[i, j, ch, kh, kw]
            p = dace.int32(a) * dace.int32(k)  # noqa: F821
    z7 = np.sum(prod7, axis=(3, 4)) + bd[3]
    d[:] = np.minimum(np.maximum(z7 // np.int32(512), 0), 127).astype(np.int8)
    prod8 = np.ndarray((H, W, C, C), dtype=np.int32)
    for i, j, co, ci in dace.map[0:H, 0:W, 0:C, 0:C]:
        with dace.tasklet:
            a << d[i, j, ci]  # noqa: F821 (DaCe's tasklet connectors)
            k << wp[3, ci, co]  # noqa: F821 (DaCe's tasklet connectors)
            p >> prod8[i, j, co, ci]
            p = dace.int32(a) * dace.int32(k)  # noqa: F821
    z8 = np.sum(prod8, axis=3) + bp[3]
    act = np.minimum(np.maximum(z8 // np.int32(1024), 0), 127).astype(np.int8)
    # the pool, then the classifier
    s = np.sum(act.astype(np.int32), axis=(0, 1))
    a9 = np.minimum(np.maximum(s // np.int32(128), 0), 127).astype(np.int8)
    out[:] = wf @ a9.astype(np.int32) + bf


def _requant(z: np.ndarray, shift: int) -> np.ndarray:
    return np.minimum(np.maximum(z // 2**shift, 0), 127).astype(np.int8)


def ds_cnn_ref(x, w0, b0, wd, bd, wp, bp, wf, bf, pa, pb, out):
    """The same in NumPy, layer by layer: one strided slice of the input per tap (the conv's
    and the depthwise's), int64 sums."""
    h, w, c = pa.shape[0] - 2, pa.shape[1] - 2, pa.shape[2]
    d = np.zeros((h, w, c), dtype=np.int8)
    z = np.zeros((h, w, c), dtype=np.int64) + b0
    for kh in range(KH):
        for kw in range(KW):
            z += x[kh : kh + S * h : S, kw : kw + S * w : S].astype(np.int64) @ w0[kh, kw]
    a = _requant(z, 10)
    for k in range(4):
        pad = pa if k % 2 == 0 else pb  # the DW's input: pa for pairs 1 and 3
        pad[1:-1, 1:-1] = a
        z = np.zeros((h, w, c), dtype=np.int64) + bd[k]
        for kh in range(3):
            for kw in range(3):
                z += pad[kh : kh + h, kw : kw + w].astype(np.int64) * wd[k, kh, kw]
        d[:] = _requant(z, 9)
        z = d.reshape(-1, c).astype(np.int64) @ wp[k].astype(np.int64) + bp[k]
        a = _requant(z, 10).reshape(h, w, c)
    s = a.astype(np.int64).sum(axis=(0, 1))
    out[:] = (wf.astype(np.int64) @ _requant(s, 7).astype(np.int64) + bf).astype(np.int32)


def make_inputs(rng, h=25, w=5, c=64, n=12):
    """The conv's input as ``conv2d_int``'s (keyword spotting's 49 × 10 inside TF's padding,
    int8 values stored as int32), every weight over int8, every bias over ``BIAS``; the two
    padded buffers and ``d`` at zero."""
    rows, cols = S * (h - 1) + KH, S * (w - 1) + KW
    h_in, w_in = 2 * h - 1, 2 * w
    top, left = (rows - h_in) // 2, (cols - w_in) // 2
    x = np.zeros((rows, cols, 1), dtype=np.int32)
    x[top : top + h_in, left : left + w_in, :] = rng.integers(
        *I8, size=(h_in, w_in, 1), dtype=np.int32, endpoint=True
    )

    def i8(*shape):
        return rng.integers(*I8, size=shape, dtype=np.int8, endpoint=True)

    def bias(*shape):
        return rng.integers(*BIAS, size=shape, dtype=np.int32, endpoint=True)

    return {
        "x": x,
        "w0": i8(KH, KW, 1, c),
        "b0": bias(c),
        "wd": i8(4, 3, 3, c),
        "bd": bias(4, c),
        "wp": i8(4, c, c),
        "bp": bias(4, c),
        "wf": i8(n, c),
        "bf": bias(n),
        "pa": np.zeros((h + 2, w + 2, c), dtype=np.int8),
        "pb": np.zeros((h + 2, w + 2, c), dtype=np.int8),
        "out": np.zeros(n, dtype=np.int32),
    }


def macs(h=25, w=5, c=64, n=12):
    p = h * w
    return p * c * KH * KW + 4 * (p * c * 9 + p * c * c) + n * c


SPEC = KernelSpec(
    name="ds_cnn",
    func=ds_cnn,
    domain="dl",
    descriptors={
        "x": dace.int32[S * (H - 1) + KH, S * (W - 1) + KW, 1],
        "w0": dace.int8[KH, KW, 1, C],
        "b0": dace.int32[C],
        "wd": dace.int8[4, 3, 3, C],
        "bd": dace.int32[4, C],
        "wp": dace.int8[4, C, C],
        "bp": dace.int32[4, C],
        "wf": dace.int8[N, C],
        "bf": dace.int32[N],
        "pa": dace.int8[H + 2, W + 2, C],
        "pb": dace.int8[H + 2, W + 2, C],
        "out": dace.int32[N],
    },
    make_inputs=make_inputs,
    inout=("out",),
    ref=ds_cnn_ref,
    flops=lambda **s: 2 * macs(**s),
    bytes_moved=lambda h=25, w=5, c=64, n=12: (
        4 * (S * (h - 1) + KH) * (S * (w - 1) + KW)
        + KH * KW * c
        + 4 * (9 * c + c * c)
        + n * c
        + 4 * (c + 8 * c + n)
        + 2 * (h + 2) * (w + 2) * c
        + 4 * n
    ),
    tags=("conv", "depthwise", "reduction", "multi-phase"),
    sweep_sizes=(KWS, SMALL),
    ranges={"x": I8, "b0": BIAS, "bd": BIAS, "bp": BIAS, "bf": BIAS},
)
