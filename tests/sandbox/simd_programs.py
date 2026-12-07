# ruff: noqa: F821, F841 (a DaCe tasklet's connectors, a, b and out, are names only DaCe binds)
"""Small programs for the simd options the workloads need, written as their kernels write them.

DaCe reads a program's source, so they live in this file: ``requant`` (an MLP layer's int32
sums shifted and clamped into int8), ``requant_by_1000`` (a divisor that is no power of two),
``gray`` (planar RGB to luma, a tree of three products), ``blur_rows`` and ``blur_cols`` (the
1-2-1 blur along a row and down a column, three reads of one container), ``threshold`` (255
where V >= t, t a scalar), and the encoder's softmax pieces: ``rowmax`` (a row's max, a fold),
``iexp`` (I-BERT's exp against the row's max), ``recip`` (2^23 // c), ``qmul`` (U f shifted
by 23 and clamped, f one a row) and ``rqadd`` (a requant plus the residual); ``two_requants``
(the FFN's and the scores' requants, d and lo apart, for one unit with them in CSRs);
``heads`` (a requant writing
head-major, its read's column ``h * (N // 4) + c``) and ``heads_and_rows`` (it and a plain
requant, for one unit whose tasks lay their lanes over two maps and over one); ``two_rates`` (two broadcasts, one a value per row of a 3-D map, one per its inner rows, so
each would be held for a different number of firings).

No ``from __future__ import annotations`` here: DaCe reads a program's type hints as objects.
"""

import dace
import numpy as np

N = dace.symbol("N")
H, W = dace.symbol("H"), dace.symbol("W")


@dace.program
def requant(z: dace.int32[N], a: dace.int8[N]):
    a[:] = np.minimum(np.maximum(z // np.int32(1024), 0), 127).astype(np.int8)


@dace.program
def requant_by_1000(z: dace.int32[N], a: dace.int8[N]):
    a[:] = np.minimum(np.maximum(z // np.int32(1000), 0), 127).astype(np.int8)


@dace.program
def gray(R: dace.uint8[N], G: dace.uint8[N], B: dace.uint8[N], Y: dace.uint8[N]):
    Y[:] = (
        (np.uint16(77) * R.astype(np.uint16) + np.uint16(150) * G.astype(np.uint16)
         + np.uint16(29) * B.astype(np.uint16)) // np.uint16(256)
    ).astype(np.uint8)  # fmt: skip


@dace.program
def blur_rows(Y: dace.uint8[H, W], X: dace.uint8[H, W - 2]):
    X[:] = ((Y[:, :-2].astype(np.uint16) + np.uint16(2) * Y[:, 1:-1] + Y[:, 2:])
            // np.uint16(4)).astype(np.uint8)  # fmt: skip


@dace.program
def blur_cols(X: dace.uint8[H, W], V: dace.uint8[H - 2, W]):
    V[:] = ((X[:-2, :].astype(np.uint16) + np.uint16(2) * X[1:-1, :] + X[2:, :])
            // np.uint16(4)).astype(np.uint8)  # fmt: skip


@dace.program
def threshold(V: dace.uint8[N], t: dace.int16, T: dace.uint8[N]):
    T[:] = np.int16(255) * np.minimum(np.maximum(V.astype(np.int16) - t + np.int16(1), 0), 1)


M = dace.symbol("M")


@dace.program
def rowmax(s: dace.int8[N, M], m: dace.int8[N]):
    m[:] = np.maximum.reduce(s, axis=1, initial=-128)


@dace.program
def iexp(s: dace.int8[N, M], m: dace.int8[N], e: dace.int16[N, M]):
    for i, j in dace.map[0:N, 0:M]:
        with dace.tasklet:
            a << s[i, j]
            b << m[i]
            out >> e[i, j]
            out = (
                (dace.int32(a) - dace.int32(b) + 11 * ((dace.int32(b) - dace.int32(a)) // 11) + 21)
                * (dace.int32(a) - dace.int32(b) + 11 * ((dace.int32(b) - dace.int32(a)) // 11)
                   + 21)
                + 245
            ) >> ((dace.int32(b) - dace.int32(a)) // 11)  # fmt: skip


@dace.program
def recip(c: dace.int32[N], f: dace.int32[N]):
    f[:] = np.int32(2**23) // c


@dace.program
def qmul(u: dace.int32[N, M], f: dace.int32[N], o: dace.int8[N, M]):
    for i, j in dace.map[0:N, 0:M]:
        with dace.tasklet:
            a << u[i, j]
            b << f[i]
            out >> o[i, j]
            out = min(max((a * b) // 8388608, -128), 127)


@dace.program
def rqadd(z: dace.int32[N], x: dace.int8[N], y: dace.int8[N]):
    y[:] = np.minimum(np.maximum(z // np.int32(256) + x, -128), 127).astype(np.int8)


@dace.program
def two_requants(z: dace.int32[N], s: dace.int32[N], a: dace.int8[N], q: dace.int8[N]):
    a[:] = np.minimum(np.maximum(z // np.int32(1024), 0), 127).astype(np.int8)
    q[:] = np.minimum(np.maximum(s // np.int32(256), -128), 127).astype(np.int8)


P = dace.symbol("P")


@dace.program
def two_rates(z: dace.int32[N, P, M], x: dace.int32[N], y: dace.int32[N, P],
              o: dace.int32[N, P, M]):  # fmt: skip
    for i, p, j in dace.map[0:N, 0:P, 0:M]:
        with dace.tasklet:
            a << z[i, p, j]
            b << x[i]
            c << y[i, p]
            out >> o[i, p, j]
            out = (a + b + c) // 2


L = dace.symbol("L")


@dace.program
def heads(z: dace.int32[L, N], q: dace.int8[4, L, N // 4]):
    for h, i, c in dace.map[0:4, 0:L, 0 : N // 4]:
        with dace.tasklet:
            a << z[i, h * (N // 4) + c]
            out >> q[h, i, c]
            out = min(max(a // 1024, -128), 127)


@dace.program
def heads_and_rows(z: dace.int32[L, N], s: dace.int32[M], q: dace.int8[4, L, N // 4],
                   r: dace.int8[M]):  # fmt: skip
    for h, i, c in dace.map[0:4, 0:L, 0 : N // 4]:
        with dace.tasklet:
            a << z[i, h * (N // 4) + c]
            out >> q[h, i, c]
            out = min(max(a // 1024, -128), 127)
    for j in dace.map[0:M]:
        with dace.tasklet:
            a << s[j]
            out >> r[j]
            out = min(max(a // 256, -128), 127)
