"""The image pipeline's row blur alone: a 1-2-1 blur along each row of a grayscale image.

X is ``(Y[:, j] + 2 Y[:, j + 1] + Y[:, j + 2]) // 4``, ROWS × (COLS − 2): the border is
skipped, as in ``gray_blur_threshold``, whose second pass it is. Its three reads are one array
shifted by 0, 1 and 2 pixels, the halo link's case. Casts are written out and literals typed,
as there. Sizes: 64 × 64 (the defaults) and 128 × 128. ``kernels/image/README.md``.
"""

import dace
import numpy as np

from snax_forge.sdfg.spec import KernelSpec

ROWS, COLS = dace.symbol("ROWS"), dace.symbol("COLS")
SMALL = {"rows": 64, "cols": 64}
LARGE = {"rows": 128, "cols": 128}


def blur_rows(Y, X):
    X[:] = (
        (
            Y[:, :-2].astype(np.uint16)
            + np.uint16(2) * Y[:, 1:-1].astype(np.uint16)
            + Y[:, 2:].astype(np.uint16)
        )
        // np.uint16(4)
    ).astype(np.uint8)


def make_inputs(rng, rows=64, cols=64):
    """Y over all of uint8."""
    return {
        "Y": rng.integers(0, 255, size=(rows, cols), dtype=np.uint8, endpoint=True),
        "X": np.zeros((rows, cols - 2), dtype=np.uint8),
    }


SPEC = KernelSpec(
    name="blur_rows",
    func=blur_rows,
    domain="image",
    descriptors={"Y": dace.uint8[ROWS, COLS], "X": dace.uint8[ROWS, COLS - 2]},
    make_inputs=make_inputs,
    inout=("X",),
    flops=lambda rows=64, cols=64: 4 * rows * (cols - 2),
    bytes_moved=lambda rows=64, cols=64: rows * cols + rows * (cols - 2),
    tags=("stencil",),
    sweep_sizes=(SMALL, LARGE),
)
