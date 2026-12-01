# Copyright 2021 ETH Zurich and the NPBench authors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause (kernels/NPBENCH_LICENSE)
# From NPBench (github.com/spcl/npbench, f2d7f27): npbench/benchmarks/polybench/gemm/gemm_dace.py
"""PolyBench gemm with type presets: NPBench's order, B cast to ``OP_TYPE``.

int64 by default, gemm's graph but for the cast. As written the import scales A and C first
(alpha A and beta C as nests, through L1), then the product and the add; ``factor_out`` moves
alpha past the sum, so the product reads A and lifts as ``matmul``. At ``i8`` A and B int8
times at int32, alpha, beta and C int32, as gesummv_types. Tier D (PAPER §6.1).
"""

import dace
import numpy as np

from snax_forge.sdfg.spec import KernelSpec

NI, NJ, NK = (dace.symbol(s) for s in ("NI", "NJ", "NK"))
OP_TYPE = np.int64


def gemm_types(alpha, beta, C, A, B):
    C[:] = alpha * A @ B.astype(OP_TYPE) + beta * C


def make_inputs(rng, ni=16, nj=24, nk=32):
    return {
        "alpha": np.int64(3),
        "beta": np.int64(2),
        "C": rng.integers(-8, 8, size=(ni, nj), dtype=np.int64),
        "A": rng.integers(-8, 8, size=(ni, nk), dtype=np.int64),
        "B": rng.integers(-8, 8, size=(nk, nj), dtype=np.int64),
    }


_SCALARS = {"alpha": "int32", "beta": "int32", "C": "int32", "OP_TYPE": "int32"}

SPEC = KernelSpec(
    name="gemm_types",
    func=gemm_types,
    domain="linalg",
    descriptors={
        "alpha": dace.int64,
        "beta": dace.int64,
        "C": dace.int64[NI, NJ],
        "A": dace.int64[NI, NK],
        "B": dace.int64[NK, NJ],
    },
    make_inputs=make_inputs,
    inout=("C",),
    flops=lambda ni=16, nj=24, nk=32: 2 * ni * nj * nk + ni * nk + 3 * ni * nj,
    tags=("matmul", "in-place", "scalars"),
    types={"OP_TYPE": "int64"},
    presets={
        "i8": {"A": "int8", "B": "int8", **_SCALARS},
        "i16": {"A": "int16", "B": "int16", **_SCALARS},
        "i32": {
            "A": "int32",
            "B": "int32",
            "alpha": "int64",
            "beta": "int64",
            "C": "int64",
            "OP_TYPE": "int64",
        },
    },
)
