"""An RGB image to a black-and-white one: grayscale, a 1-2-1 blur along the rows then down
the columns, a threshold.

Y is the BT.601 luma in integers, ``(77 R + 150 G + 29 B) // 256``; each blur is
``(a + 2 b + c) // 4`` on three shifted reads of the pass before it, so the border is skipped:
X is ROWS × (COLS − 2) and V and T are the interior, (ROWS − 2) × (COLS − 2). T is 255 where
V is at least t and 0 elsewhere, written with ``max`` and ``min`` at int16. Casts are written
out and literals typed: NumPy wraps uint8 arithmetic, and DaCe widens an untyped literal's
result to 64 bits. t is a scalar (a CSR), 128 by default and drawn over ``T_RANGE`` with
full-range data, where V lies (``ranges``). Sizes: 64 × 64 (the defaults) and 128 × 128.
``kernels/image/README.md`` has the equations and a worked example.
"""

import dace
import numpy as np

from snax_forge.sdfg.spec import KernelSpec

ROWS, COLS = dace.symbol("ROWS"), dace.symbol("COLS")
T_RANGE = (110, 146)
SMALL = {"rows": 64, "cols": 64}
LARGE = {"rows": 128, "cols": 128}


def gray_blur_threshold(R, G, B, t, T):
    Y = (
        (
            np.uint16(77) * R.astype(np.uint16)
            + np.uint16(150) * G.astype(np.uint16)
            + np.uint16(29) * B.astype(np.uint16)
        )
        // np.uint16(256)
    ).astype(np.uint8)
    X = (
        (
            Y[:, :-2].astype(np.uint16)
            + np.uint16(2) * Y[:, 1:-1].astype(np.uint16)
            + Y[:, 2:].astype(np.uint16)
        )
        // np.uint16(4)
    ).astype(np.uint8)
    V = (
        (
            X[:-2, :].astype(np.uint16)
            + np.uint16(2) * X[1:-1, :].astype(np.uint16)
            + X[2:, :].astype(np.uint16)
        )
        // np.uint16(4)
    ).astype(np.uint8)
    T[:] = np.int16(255) * np.minimum(
        np.maximum(V.astype(np.int16) - t + np.int16(1), np.int16(0)), np.int16(1)
    )


def make_inputs(rng, rows=64, cols=64):
    """R, G and B over all of uint8, t at its default 128."""

    def plane():
        return rng.integers(0, 255, size=(rows, cols), dtype=np.uint8, endpoint=True)

    return {
        "R": plane(),
        "G": plane(),
        "B": plane(),
        "t": np.int16(128),
        "T": np.zeros((rows - 2, cols - 2), dtype=np.uint8),
    }


def ops(rows=64, cols=64):
    """Adds, shifts and compares: gray 5 a pixel (3 multiplies, 2 adds), each blur 4 a pixel
    of its output (2 adds, the scale and the shift), the threshold 1."""
    x, v = rows * (cols - 2), (rows - 2) * (cols - 2)
    return 5 * rows * cols + 4 * x + 4 * v + v


SPEC = KernelSpec(
    name="gray_blur_threshold",
    func=gray_blur_threshold,
    domain="image",
    descriptors={
        "R": dace.uint8[ROWS, COLS],
        "G": dace.uint8[ROWS, COLS],
        "B": dace.uint8[ROWS, COLS],
        "t": dace.int16,
        "T": dace.uint8[ROWS - 2, COLS - 2],
    },
    make_inputs=make_inputs,
    inout=("T",),
    flops=ops,
    bytes_moved=lambda rows=64, cols=64: 3 * rows * cols + (rows - 2) * (cols - 2),
    tags=("stencil", "multi-phase"),
    sweep_sizes=(SMALL, LARGE),
    ranges={"t": T_RANGE},
)
