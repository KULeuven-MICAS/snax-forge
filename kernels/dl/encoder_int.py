# ruff: noqa: F821 (a DaCe tasklet's connectors, a, b and out, are names only DaCe binds)
"""One transformer encoder layer in integers: four heads of attention, then the FFN.

Every weight is stored (out, in), as PyTorch's Linear, and every product is written as the
product map and the sum MatMul expands into, each operand read along the reduction: ``x Wᵀ``
for Q, K, Wo, W1, W2, ``Wv xᵀ`` for V (so V is stored (h, c, i) and E V reads its rows), Q Kᵀ
and E Vᵀ per head. The array's B operand thus lays one beat for all 14 products. Q, K and V
are shifted by 10 and clamped to int8, head-major. Per head: the scores shifted by 8 into int8,
their row max, I-BERT's exp of the score less the max at scale 1/16 (``z = (m - s) // 11``,
``p = s - m + 11 z``, ``e = ((p + 21)^2 + 245) >> z``, int16), the row sum ``c``, ``u = e v``,
then ``u * (2^23 // c)`` shifted by 23. ``a`` is ``o Woᵀ`` shifted by 8 plus x, ``g`` the relu
of ``a W1ᵀ`` shifted by 10, ``y`` is ``g W2ᵀ`` shifted by 10 plus a; every residual clamps to
int8. No mask, no LayerNorm, no biases. Sizes: L 32, D 64, F 256 (the defaults) and L 8, D 32,
F 64 (the check size); H is 4 at both. ``kernels/dl/README.md`` has the equations.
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
    zq_prod = np.ndarray((L, D, D), dtype=np.int32)
    for iq, jq, kq in dace.map[0:L, 0:D, 0:D]:
        with dace.tasklet:
            a << x[iq, kq]
            b << wq[jq, kq]
            out >> zq_prod[iq, jq, kq]
            out = a * dace.int32(b)
    zq = np.add.reduce(zq_prod, axis=2)
    zk_prod = np.ndarray((L, D, D), dtype=np.int32)
    for ik, jk, kk in dace.map[0:L, 0:D, 0:D]:
        with dace.tasklet:
            a << x[ik, kk]
            b << wk[jk, kk]
            out >> zk_prod[ik, jk, kk]
            out = a * dace.int32(b)
    zk = np.add.reduce(zk_prod, axis=2)
    # V transposed: Wv xᵀ, so E V reads V's rows
    zv_prod = np.ndarray((D, L, D), dtype=np.int32)
    for iv, jv, kv in dace.map[0:D, 0:L, 0:D]:
        with dace.tasklet:
            a << wv[iv, kv]
            b << x[jv, kv]
            out >> zv_prod[iv, jv, kv]
            out = a * dace.int32(b)
    zv = np.add.reduce(zv_prod, axis=2)
    q = np.ndarray((H, L, D // H), dtype=np.int8)
    k = np.ndarray((H, L, D // H), dtype=np.int8)
    vt = np.ndarray((H, D // H, L), dtype=np.int8)
    for hq, rq, cq in dace.map[0:H, 0:L, 0 : D // H]:
        with dace.tasklet:
            a << zq[rq, hq * (D // H) + cq]
            out >> q[hq, rq, cq]
            out = min(max(a // 1024, -128), 127)
    for hk, rk, ck in dace.map[0:H, 0:L, 0 : D // H]:
        with dace.tasklet:
            a << zk[rk, hk * (D // H) + ck]
            out >> k[hk, rk, ck]
            out = min(max(a // 1024, -128), 127)
    for hv, cv, rv in dace.map[0:H, 0 : D // H, 0:L]:
        with dace.tasklet:
            a << zv[hv * (D // H) + cv, rv]
            out >> vt[hv, cv, rv]
            out = min(max(a // 1024, -128), 127)
    s_prod = np.ndarray((H, L, L, D // H), dtype=np.int32)
    for hs, i_s, js, ls in dace.map[0:H, 0:L, 0:L, 0 : D // H]:
        with dace.tasklet:
            a << q[hs, i_s, ls]
            b << k[hs, js, ls]
            out >> s_prod[hs, i_s, js, ls]
            out = a * dace.int32(b)
    s = np.add.reduce(s_prod, axis=3)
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
    u_prod = np.ndarray((H, L, D // H, L), dtype=np.int32)
    for hu, iu, cu, lu in dace.map[0:H, 0:L, 0 : D // H, 0:L]:
        with dace.tasklet:
            a << e[hu, iu, lu]
            b << vt[hu, cu, lu]
            out >> u_prod[hu, iu, cu, lu]
            out = a * dace.int32(b)
    u = np.add.reduce(u_prod, axis=3)
    o = np.ndarray((L, D), dtype=np.int8)
    for ho, io, jo in dace.map[0:H, 0:L, 0 : D // H]:
        with dace.tasklet:
            a << u[ho, io, jo]
            b << f[ho, io]
            out >> o[io, ho * (D // H) + jo]
            out = min(max((a * b) // 8388608, -128), 127)
    za_prod = np.ndarray((L, D, D), dtype=np.int32)
    for ia, ja, ka in dace.map[0:L, 0:D, 0:D]:
        with dace.tasklet:
            a << o[ia, ka]
            b << wo[ja, ka]
            out >> za_prod[ia, ja, ka]
            out = a * dace.int32(b)
    za = np.add.reduce(za_prod, axis=2)
    a = np.minimum(np.maximum(za // np.int32(256) + x, -128), 127).astype(np.int8)
    zg_prod = np.ndarray((L, F, D), dtype=np.int32)
    for ig, jg, kg in dace.map[0:L, 0:F, 0:D]:
        with dace.tasklet:
            p << a[ig, kg]
            b << w1[jg, kg]
            out >> zg_prod[ig, jg, kg]
            out = p * dace.int32(b)
    zg = np.add.reduce(zg_prod, axis=2)
    g = np.minimum(np.maximum(zg // np.int32(1024), 0), 127).astype(np.int8)
    zy_prod = np.ndarray((L, D, F), dtype=np.int32)
    for iy, jy, ky in dace.map[0:L, 0:D, 0:F]:
        with dace.tasklet:
            p << g[iy, ky]
            b << w2[jy, ky]
            out >> zy_prod[iy, jy, ky]
            out = p * dace.int32(b)
    zy = np.add.reduce(zy_prod, axis=2)
    y[:] = np.minimum(np.maximum(zy // np.int32(1024) + a, -128), 127)


def encoder_int_ref(x, wq, wk, wv, wo, w1, w2, y):
    """``encoder_int`` in NumPy, the head width from x's shape (the kernel's is a symbol)."""
    dh = x.shape[1] // H
    q, k, v = (_rq(x @ w.T.astype(np.int32), 1024) for w in (wq, wk, wv))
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
    a = np.minimum(np.maximum((o @ wo.T.astype(np.int32)) // 256 + x, -128), 127)
    g = _rq(a @ w1.T.astype(np.int32), 1024, lo=0)
    y[:] = np.minimum(np.maximum((g @ w2.T.astype(np.int32)) // 1024 + a, -128), 127)


def make_inputs(rng, l=32, d=64, f=256):
    """x and every weight over all of int8, each W stored (D_out, D_in) and read as ``x @ Wᵀ``."""

    def i8(*shape):
        return rng.integers(-128, 127, size=shape, dtype=np.int8, endpoint=True)

    return {
        "x": i8(l, d),
        "wq": i8(d, d),
        "wk": i8(d, d),
        "wv": i8(d, d),
        "wo": i8(d, d),
        "w1": i8(f, d),
        "w2": i8(d, f),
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
        "w1": dace.int8[F, D],
        "w2": dace.int8[D, F],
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
