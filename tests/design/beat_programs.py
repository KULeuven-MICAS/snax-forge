# ruff: noqa: F821 (a DaCe tasklet's connectors, x, y and out, are names only DaCe binds)
"""Two products for one inner array, written as the encoder writes its products.

``two_forms``: ``c = a b`` (b read by its rows, a word of b spanning the column copies) and
``d = a btᵀ`` (bt read along the reduction, a word one copy's lanes). ``one_form``: both
products read their second operand along the reduction.

No ``from __future__ import annotations`` here: DaCe reads a program's type hints as objects.
"""

import dace
import numpy as np

M, N, K = (dace.symbol(s) for s in "MNK")


@dace.program
def two_forms(a: dace.int8[M, K], b: dace.int8[K, N], bt: dace.int8[N, K],
              c: dace.int32[M, N], d: dace.int32[M, N]):  # fmt: skip
    c_prod = np.ndarray((M, N, K), dtype=np.int32)
    for i, j, k in dace.map[0:M, 0:N, 0:K]:
        with dace.tasklet:
            x << a[i, k]
            y << b[k, j]
            out >> c_prod[i, j, k]
            out = x * dace.int32(y)
    c[:] = np.add.reduce(c_prod, axis=2)
    d_prod = np.ndarray((M, N, K), dtype=np.int32)
    for i2, j2, k2 in dace.map[0:M, 0:N, 0:K]:
        with dace.tasklet:
            x << a[i2, k2]
            y << bt[j2, k2]
            out >> d_prod[i2, j2, k2]
            out = x * dace.int32(y)
    d[:] = np.add.reduce(d_prod, axis=2)


@dace.program
def one_form(a: dace.int8[M, K], bt: dace.int8[N, K], ct: dace.int8[N, K],
             c: dace.int32[M, N], d: dace.int32[M, N]):  # fmt: skip
    c_prod = np.ndarray((M, N, K), dtype=np.int32)
    for i, j, k in dace.map[0:M, 0:N, 0:K]:
        with dace.tasklet:
            x << a[i, k]
            y << bt[j, k]
            out >> c_prod[i, j, k]
            out = x * dace.int32(y)
    c[:] = np.add.reduce(c_prod, axis=2)
    d_prod = np.ndarray((M, N, K), dtype=np.int32)
    for i2, j2, k2 in dace.map[0:M, 0:N, 0:K]:
        with dace.tasklet:
            x << a[i2, k2]
            y << ct[j2, k2]
            out >> d_prod[i2, j2, k2]
            out = x * dace.int32(y)
    d[:] = np.add.reduce(d_prod, axis=2)
