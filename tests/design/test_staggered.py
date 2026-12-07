"""The ``staggered`` layout on matmul's inner array (``matmul_v4``, int8 in, int32 out). At
64 × 64 × 64 the array's C block is 8 rows of 4 words at rows of 256 bytes, the 32 banks' span:
contiguous puts its 8 rows on the same 4 banks, ``padded_rows`` (33 words) on 4 overlapping
runs, two to four words a bank; staggered steps a row by 4 words (36), so the block takes the
32 banks once. A's and B's beats, a word in each of 8 rows of 8 words, step one bank a row
(9 words). Where no beat meets itself in a bank (16 × 24 × 32), nothing moves."""

from __future__ import annotations

from functools import cache

import numpy as np

from snax_forge.design import Platform
from snax_forge.design.memory import MEMORY_PASSES, MemoryContext
from snax_forge.dfg.import_sdfg import import_kernel
from snax_forge.sandbox import Recipe, apply_recipe
from tests.helpers import recipe_path

from .helpers import SNAX_FORGE


@cache
def layouts(layout: str, **params: int) -> dict[str, tuple[int, ...]]:
    """Each L1 container's strides in bytes under ``layout``."""
    r = Recipe.load(recipe_path("matmul_v4")).with_params(params)
    g = apply_recipe(r, import_kernel(r.kernel, r.dtypes, r.types), check="last")[-1].graph
    ctx = MemoryContext(g, Platform.load(SNAX_FORGE))
    out = MEMORY_PASSES["layout"][layout](ctx, MEMORY_PASSES["residency"]["default"](ctx))
    return {c: mems["l1"].strides for c, mems in out.items() if "l1" in mems}


def most_on_a_bank(pitch_bytes: int, run_bytes: int, rows: int = 8) -> int:
    """The most words on one of 32 banks of 8 bytes when ``rows`` rows ``pitch_bytes`` apart
    each take ``run_bytes`` from their start."""
    words = {(r * pitch_bytes + b) // 8 for r in range(rows) for b in range(run_bytes)}
    return int(np.bincount(np.array(sorted(words)) % 32).max())


def test_the_array_s_rows_step_a_block_row_and_take_every_bank_once():
    big = {"M": 64, "N": 64, "K": 64}
    contiguous, padded, staggered = (
        layouts(lay, **big) for lay in ("contiguous", "padded_rows", "staggered")
    )
    assert [s["C"] for s in (contiguous, padded, staggered)] == [(256, 4), (264, 4), (288, 4)]
    assert [most_on_a_bank(s["C"][0], 32) for s in (contiguous, padded, staggered)] == [8, 4, 1]
    for name in ("A", "B"):  # a word a row, 8 rows of 8 words
        assert staggered[name] == (72, 1)
        assert most_on_a_bank(staggered[name][0], 8) == 1 < most_on_a_bank(contiguous[name][0], 8)


def test_a_container_whose_beats_meet_in_no_bank_keeps_its_rows():
    assert layouts("staggered") == layouts("contiguous")
