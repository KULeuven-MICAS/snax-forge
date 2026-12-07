"""The encoder's two product forms in small: an int8 product requantized to int8, and an int16
product kept at int32.

``p = min(max((x @ w) // 2^10, -128), 127)`` as int8, x (M, K) and w (K, N) int8 (Q, K and V's
form); ``u = e @ v`` as int32, e (M, L) int16 over its whole range and v (L, N) int8 (E V's form).
The products import as ``matmul``'s (an elementwise product and a sum over the inner index), so
GEMM1's arrays bind on them. Sizes: M 16, K 32, N 16, L 32 (the defaults) and M 8, K 8, N 8, L 8
(the check size); every one a multiple of 8, so the 8 × 8 × 8 array fits. ``kernels/dl/README.md``.
"""

import dace
import numpy as np

from snax_forge.sdfg.spec import KernelSpec

M, K, N, L = (dace.symbol(s) for s in ("M", "K", "N", "L"))
DEFAULT = {"m": 16, "k": 32, "n": 16, "l": 32}
CHECK = {"m": 8, "k": 8, "n": 8, "l": 8}


def mm_tail_int(x, w, e, v, p, u):
    z = x @ w.astype(np.int32)
    p[:] = np.minimum(np.maximum(z // np.int32(1024), -128), 127).astype(np.int8)
    u[:] = e @ v.astype(np.int32)


def make_inputs(rng, m=16, k=32, n=16, l=32):
    """x, w and v over all of int8, e over all of int16."""

    def ints(dtype, *shape):
        info = np.iinfo(dtype)
        return rng.integers(info.min, info.max, size=shape, dtype=dtype, endpoint=True)

    return {
        "x": ints(np.int8, m, k),
        "w": ints(np.int8, k, n),
        "e": ints(np.int16, m, l),
        "v": ints(np.int8, l, n),
        "p": np.zeros((m, n), dtype=np.int8),
        "u": np.zeros((m, n), dtype=np.int32),
    }


SPEC = KernelSpec(
    name="mm_tail_int",
    func=mm_tail_int,
    domain="dl",
    descriptors={
        "x": dace.int8[M, K],
        "w": dace.int8[K, N],
        "e": dace.int16[M, L],
        "v": dace.int8[L, N],
        "p": dace.int8[M, N],
        "u": dace.int32[M, N],
    },
    make_inputs=make_inputs,
    inout=("p", "u"),
    flops=lambda m=16, k=32, n=16, l=32: 2 * m * n * (k + l),
    bytes_moved=lambda m=16, k=32, n=16, l=32: m * k + k * n + 2 * m * l + l * n + 5 * m * n,
    tags=("matmul", "reduction"),
    sweep_sizes=(DEFAULT, CHECK),
)
