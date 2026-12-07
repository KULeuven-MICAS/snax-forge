# ruff: noqa: F821, F841 (a DaCe tasklet's connectors, a, b and out, are names only DaCe binds)
"""The integer softmax's row max, exp and row sum: ``encoder_int``'s per-head piece before the
reciprocal, one head.

``m``, each row's max of the scores s; ``e = iexp(s, m)`` as ``encoder_int`` writes it (I-BERT's
exp of the score less its row's max, int16); then ``c``, the int32 sum of each row of e. m is one
value a row, read for every element of it. Sizes: N rows of M scores, 32 by 32 by default (the
encoder's L).
"""

import dace
import numpy as np

from snax_forge.sdfg.spec import KernelSpec

N, M = dace.symbol("N"), dace.symbol("M")


def softmax_exp_int(s, c):
    m = np.maximum.reduce(s, axis=1, initial=-128)
    e = np.ndarray((N, M), dtype=np.int16)
    for i, j in dace.map[0:N, 0:M]:
        with dace.tasklet:
            a << s[i, j]
            b << m[i]
            out >> e[i, j]
            # p = (a - b) + 11 z + 21, z = (b - a) // 11: simd's iexp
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
    c[:] = np.add.reduce(e.astype(np.int32), axis=1)


def softmax_exp_int_ref(s, c):
    """``softmax_exp_int`` in NumPy."""
    m = s.max(axis=1, keepdims=True).astype(np.int32)
    z = (m - s) // 11
    p = s - m + 11 * z
    c[:] = (((p + 21) * (p + 21) + 245) >> z).sum(axis=1)


def make_inputs(rng, n=32, m=32):
    """Scores over all of int8."""
    s = rng.integers(-128, 127, size=(n, m), dtype=np.int8, endpoint=True)
    return {"s": s, "c": np.zeros(n, dtype=np.int32)}


SPEC = KernelSpec(
    name="softmax_exp_int",
    func=softmax_exp_int,
    ref=softmax_exp_int_ref,
    domain="dl",
    descriptors={"s": dace.int8[N, M], "c": dace.int32[N]},
    make_inputs=make_inputs,
    inout=("c",),
    flops=lambda n=32, m=32: 9 * n * m,
    bytes_moved=lambda n=32, m=32: n * m + 4 * n,
    sweep_sizes=({"n": 32, "m": 32},),
    tags=("dl", "softmax"),
)
