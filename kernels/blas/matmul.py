"""Matrix product: C = A B, the block gemm lifts.

DaCe's MatMul expands into dot's shape over three loops: an elementwise product into a
transient ``tmp*_prod[M, N, K]``, then a sum over k folding into ``C[i, j]``, each under its
row and column maps. It binds as matvec's forms with the rows (or rows and columns) as the
jobs, and as the arrays with loops outside the lanes spatial (``recipes/matmul/``). gemm's
product lifts onto it once its scale is moved past the sum (``factor_out``).

int64 by default, B cast to ``OP_TYPE`` (A is widened inside the op, as in gesummv_types); the
type presets ``i8``, ``i16`` and ``i32`` are in ``SPEC`` (kernels/README.md).
"""

import dace
import numpy as np

from snax_forge.sdfg.spec import KernelSpec

M, N, K = dace.symbol("M"), dace.symbol("N"), dace.symbol("K")
OP_TYPE = np.int64


def matmul(A, B, C):
    C[:] = A @ B.astype(OP_TYPE)


def make_inputs(rng, m=16, n=24, k=32):
    return {
        "A": rng.integers(-8, 8, size=(m, k), dtype=np.int64),
        "B": rng.integers(-8, 8, size=(k, n), dtype=np.int64),
        "C": np.zeros((m, n), dtype=np.int64),  # assigned, not accumulated
    }


SPEC = KernelSpec(
    name="matmul",
    func=matmul,
    domain="linear-algebra",
    descriptors={"A": dace.int64[M, K], "B": dace.int64[K, N], "C": dace.int64[M, N]},
    make_inputs=make_inputs,
    inout=("C",),
    flops=lambda m=16, n=24, k=32: 2 * m * n * k,
    bytes_moved=lambda m=16, n=24, k=32: 8 * (m * k + k * n + m * n),
    tags=("matmul", "reduction"),
    types={"OP_TYPE": "int64"},
    presets={
        "i8": {"A": "int8", "B": "int8", "C": "int32", "OP_TYPE": "int32"},
        "i16": {"A": "int16", "B": "int16", "C": "int32", "OP_TYPE": "int32"},
        "i32": {"A": "int32", "B": "int32", "C": "int64", "OP_TYPE": "int64"},
    },
)
