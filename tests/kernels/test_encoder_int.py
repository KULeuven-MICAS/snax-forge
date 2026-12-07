"""encoder_int: bit for bit against a loop over Python ints at both sizes, the ranges its types
rest on (E fits int16, the normalization fits int32, no score clamps), and the import (slow):
the graph's types and its executor against the reference at both sizes, on the kernel's data
and on full-range data."""

from __future__ import annotations

import numpy as np
import pytest

from snax_forge.sdfg.loader import load

SPEC = load("encoder_int")
SIZES = SPEC.sweep_sizes
H = 4


def _loop(args: dict) -> list[list[int]]:
    """The layer over Python ints: no wrap, floor division, every clamp written out."""
    x = [[int(v) for v in row] for row in args["x"]]
    w = {  # each stored (out, in): its transpose, read as x @ W
        k: [[int(v) for v in col] for col in zip(*args[k])]
        for k in ("wq", "wk", "wv", "wo", "w1", "w2")
    }
    n, d = len(x), len(x[0])
    dh = d // H

    def mm(a, b):
        return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
                for i in range(len(a))]  # fmt: skip

    def clamp(v, lo=-128, hi=127):
        return min(max(v, lo), hi)

    q, k, v = ([[clamp(z // 1024) for z in row] for row in mm(x, w[m])] for m in ("wq", "wk", "wv"))
    o = [[0] * d for _ in range(n)]
    for h in range(H):
        cols = range(h * dh, (h + 1) * dh)
        for i in range(n):
            sq = [clamp(sum(q[i][c] * k[j][c] for c in cols) // 256) for j in range(n)]
            m = max(sq)
            e = []
            for s in sq:
                z = (m - s) // 11
                p = s - m + 11 * z
                e.append(((p + 21) * (p + 21) + 245) >> z)
            f = 2**23 // sum(e)
            for c in cols:
                o[i][c] = clamp(sum(e[j] * v[j][c] for j in range(n)) * f // 2**23)
    a = [
        [clamp(za // 256 + x[i][j]) for j, za in enumerate(row)]
        for i, row in enumerate(mm(o, w["wo"]))
    ]
    g = [[clamp(zg // 1024, 0) for zg in row] for row in mm(a, w["w1"])]
    return [
        [clamp(zy // 1024 + a[i][j]) for j, zy in enumerate(row)]
        for i, row in enumerate(mm(g, w["w2"]))
    ]


@pytest.mark.parametrize("sizes", SIZES, ids=lambda s: "-".join(map(str, s.values())))
def test_the_kernel_is_the_integer_layer_bit_for_bit(sizes):
    args = SPEC.make_inputs(np.random.default_rng(1), **sizes)
    want = _loop(args)
    SPEC.reference(**args)
    assert args["y"].dtype == np.int8 and args["y"].tolist() == want


def test_the_types_hold_on_full_range_data():
    """E reaches 686 (int16), c is at least 686 so f < 2^14, |U f| stays under 2^30 (int32),
    and the scores' shift by 8 clamps at most 0.5 % of a head's scores (about 0.01 % on
    average), over 20 random layers at the full size."""
    rng = np.random.default_rng(0)
    clamped = []
    for _ in range(20):
        a = SPEC.make_inputs(rng, **SIZES[0])
        q, k, v = (np.clip((a["x"].astype(np.int64) @ a[w]) // 1024, -128, 127)
                   for w in ("wq", "wk", "wv"))  # fmt: skip
        dh = q.shape[1] // H
        for h in range(H):
            cols = slice(h * dh, (h + 1) * dh)
            s = q[:, cols] @ k[:, cols].T
            clamped.append(np.mean(np.abs(s // 256) > 127))
            m = np.clip(s // 256, -128, 127)
            qt = m - m.max(axis=1, keepdims=True)
            z = -qt // 11
            e = ((qt + 11 * z + 21) ** 2 + 245) >> z
            c = e.sum(axis=1)
            assert e.max() == 686 and c.min() >= 686 and (2**23 // c).max() < 2**14
            assert np.abs((e @ v[:, cols]) * (2**23 // c)[:, None]).max() <= 2**30
    assert max(clamped) <= 0.005 and np.mean(clamped) < 0.001


@pytest.mark.slow  # the import builds the SDFG in DaCe
def test_the_import_keeps_the_types_and_computes_the_reference():
    from snax_forge.dfg.import_sdfg import import_kernel
    from snax_forge.dfg.reference import reference_check

    g = import_kernel("encoder_int")
    types = {n: g.containers[n].dtype for n in ("q", "k", "vt", "e", "o", "a", "g", "y")}
    assert types == {"q": "int8", "k": "int8", "vt": "int8", "e": "int16", "o": "int8",
                     "a": "int8", "g": "int8", "y": "int8"}  # fmt: skip
    assert g.containers["k"].shape == g.containers["q"].shape == [4, "L", "D // 4"]
    assert g.containers["vt"].shape == [4, "D // 4", "L"]
    for sizes in SIZES:
        for s, val in sizes.items():
            g.symbols[s.upper()] = val
        for data in ("kernel", "full"):
            reference_check(SPEC, g, seed=3, data=data)  # raises on a difference
