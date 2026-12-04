# ruff: noqa: F821 (a DaCe tasklet's connectors, a, b and out, are names only DaCe binds)
"""One transformer encoder layer in integers: four heads of attention, then the FFN.

Q, K and V are ``x @ W`` shifted by 10 and clamped to int8. Per head h (columns h*D/4 to
(h+1)*D/4): the scores shifted by 8 into int8, their row max, I-BERT's exp of the score less
the max at scale 1/16 (``z = (m - s) // 11``, ``p = s - m + 11 z``, ``e = ((p + 21)^2 + 245) >> z``,
int16), the row sum ``c``, ``u = e @ v``, then ``u * (2^23 // c)`` shifted by 23: the softmax's
divide after the product with V. ``a`` is ``o @ Wo`` shifted by 8 plus x, ``g`` the relu of
``a @ W1`` shifted by 10, ``y`` is ``g @ W2`` shifted by 10 plus a; every residual clamps to
int8. No mask, no LayerNorm, no biases. Every constant shift is a floor division by its power
of two; only ``>> z`` shifts by a value. Casts are written out and literals typed, as in
``mlp_int``. Sizes: L 32, D 64, F 256 (the defaults) and L 8, D 32, F 64 (the check size); H
is 4 at both. ``kernels/dl/README.md`` has the equations and how the constants were found.
"""

import dace
import numpy as np

from snax_forge.sdfg.spec import KernelSpec

L, D, F = (dace.symbol(s) for s in ("L", "D", "F"))
H = 4  # heads, a constant: the head width is D // H
FULL = {"l": 32, "d": 64, "f": 256}
CHECK = {"l": 8, "d": 32, "f": 64}


def _rq(z, d, lo=-128, hi=127):
    return np.minimum(np.maximum(z // d, lo), hi)


def encoder_int(x, wq, wk, wv, wo, w1, w2, y):
    zq = x @ wq.astype(np.int32)
    zk = x @ wk.astype(np.int32)
    zv = x @ wv.astype(np.int32)
    q = np.ndarray((H, L, D // H), dtype=np.int8)
    kt = np.ndarray((H, D // H, L), dtype=np.int8)
    v = np.ndarray((H, L, D // H), dtype=np.int8)
    for hq, iq, jq in dace.map[0:H, 0:L, 0 : D // H]:
        with dace.tasklet:
            a << zq[iq, hq * (D // H) + jq]
            out >> q[hq, iq, jq]
            out = min(max(a // 1024, -128), 127)
    for hk, ik, jk in dace.map[0:H, 0:L, 0 : D // H]:
        with dace.tasklet:
            a << zk[ik, hk * (D // H) + jk]
            out >> kt[hk, jk, ik]
            out = min(max(a // 1024, -128), 127)
    for hv, iv, jv in dace.map[0:H, 0:L, 0 : D // H]:
        with dace.tasklet:
            a << zv[iv, hv * (D // H) + jv]
            out >> v[hv, iv, jv]
            out = min(max(a // 1024, -128), 127)
    s = q @ kt.astype(np.int32)
    sq = np.minimum(np.maximum(s // np.int32(256), -128), 127).astype(np.int8)
    m = np.maximum.reduce(sq, axis=2, initial=-128)
    e = np.ndarray((H, L, L), dtype=np.int16)
    for he, ie, je in dace.map[0:H, 0:L, 0:L]:
        with dace.tasklet:
            a << sq[he, ie, je]
            b << m[he, ie]
            out >> e[he, ie, je]
            # p = (a - b) + 11 z + 21, z = (b - a) // 11: the score first, simd's iexp
            out = (
                (dace.int32(a) - dace.int32(b) + 11 * ((dace.int32(b) - dace.int32(a)) // 11) + 21)
                * (
                    dace.int32(a)
                    - dace.int32(b)
                    + 11 * ((dace.int32(b) - dace.int32(a)) // 11)
                    + 21
                )
                + 245
            ) >> ((dace.int32(b) - dace.int32(a)) // 11)
    c = np.add.reduce(e.astype(np.int32), axis=2)
    f = np.int32(2**23) // c
    u = e @ v.astype(np.int32)
    o = np.ndarray((L, D), dtype=np.int8)
    for ho, io, jo in dace.map[0:H, 0:L, 0 : D // H]:
        with dace.tasklet:
            a << u[ho, io, jo]
            b << f[ho, io]
            out >> o[io, ho * (D // H) + jo]
            out = min(max((a * b) // 8388608, -128), 127)
    za = o @ wo.astype(np.int32)
    a = np.minimum(np.maximum(za // np.int32(256) + x, -128), 127).astype(np.int8)
    zg = a @ w1.astype(np.int32)
    g = np.minimum(np.maximum(zg // np.int32(1024), 0), 127).astype(np.int8)
    zy = g @ w2.astype(np.int32)
    y[:] = np.minimum(np.maximum(zy // np.int32(1024) + a, -128), 127)


def encoder_int_ref(x, wq, wk, wv, wo, w1, w2, y):
    """``encoder_int`` in NumPy, the head width from x's shape (the kernel's is a symbol)."""
    dh = x.shape[1] // H
    q, k, v = (_rq(x @ w.astype(np.int32), 1024) for w in (wq, wk, wv))
    o = np.zeros(x.shape, dtype=np.int32)
    for h in range(H):
        cols = slice(h * dh, (h + 1) * dh)
        sq = _rq(q[:, cols] @ k[:, cols].T, 256)
        m = sq.max(axis=1, keepdims=True)
        z = (m - sq) // 11
        p = sq - m + 11 * z
        e = ((p + 21) * (p + 21) + 245) >> z
        f = 2**23 // e.sum(axis=1, keepdims=True)
        o[:, cols] = _rq((e @ v[:, cols]) * f, 2**23)
    a = np.minimum(np.maximum((o @ wo.astype(np.int32)) // 256 + x, -128), 127)
    g = _rq(a @ w1.astype(np.int32), 1024, lo=0)
    y[:] = np.minimum(np.maximum((g @ w2.astype(np.int32)) // 1024 + a, -128), 127)


def make_inputs(rng, l=32, d=64, f=256):
    """x and every weight over all of int8, each W stored (D_in, D_out) and read as ``x @ W``."""

    def i8(*shape):
        return rng.integers(-128, 127, size=shape, dtype=np.int8, endpoint=True)

    return {
        "x": i8(l, d),
        "wq": i8(d, d),
        "wk": i8(d, d),
        "wv": i8(d, d),
        "wo": i8(d, d),
        "w1": i8(d, f),
        "w2": i8(f, d),
        "y": np.zeros((l, d), dtype=np.int8),
    }


def macs(l=32, d=64, f=256):
    return 4 * l * d * d + 2 * l * l * d + 2 * l * d * f


SPEC = KernelSpec(
    name="encoder_int",
    func=encoder_int,
    domain="dl",
    descriptors={
        "x": dace.int8[L, D],
        "wq": dace.int8[D, D],
        "wk": dace.int8[D, D],
        "wv": dace.int8[D, D],
        "wo": dace.int8[D, D],
        "w1": dace.int8[D, F],
        "w2": dace.int8[F, D],
        "y": dace.int8[L, D],
    },
    make_inputs=make_inputs,
    inout=("y",),
    ref=encoder_int_ref,
    flops=lambda **s: 2 * macs(**s),
    bytes_moved=lambda l=32, d=64, f=256: 2 * l * d + 4 * d * d + 2 * d * f,
    tags=("matmul", "multi-phase", "softmax"),
    sweep_sizes=(FULL, CHECK),
)
