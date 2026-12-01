"""Copies in the design checks: matmul's inner array (``matmul_v4``) at 16 × 24 × 32, int8 in.
A distributed port's beat spans its lanes and copies by memory stride; its contiguous run must
fill whole words (8 int8 elements), else ``connect.pack`` refuses it with the fix. A copy whose
lanes are narrower than a word is sliced on a channel of its own instead."""

from __future__ import annotations

from functools import cache

from snax_forge.design import Design, Platform, run_checks
from snax_forge.dfg.import_sdfg import import_kernel
from snax_forge.sandbox import Recipe, apply_recipe
from tests.helpers import recipe_path

from .helpers import SNAX_FORGE


@cache
def pack(**params: int) -> list[tuple[str, str, str]]:
    """connect.pack's problems on matmul_v4 at ``params``: (where, message, fix)."""
    r = Recipe.load(recipe_path("matmul_v4")).with_params(params)
    g = apply_recipe(r, import_kernel(r.kernel, r.dtypes, r.types))[-1].graph
    problems = run_checks(Design(Platform.load(SNAX_FORGE), g))
    return [(p.where, p.message, p.fix) for p in problems if p.code == "connect.pack"]


def test_the_array_at_eight_passes():
    assert pack() == []


def test_a_copy_sliced_on_its_own_channel_passes():
    # K_u = 4: each row copy's 4 lanes of A are half a word, sliced on that copy's channel
    assert pack(K_u=4) == []


def test_a_beat_narrower_than_a_word_is_refused():
    # N_u = 4: B's tile row is 4 columns (the copies), half a word of int8
    ((where, message, fix),) = pack(N_u=4)
    assert where == "node c_mult.b"
    assert "contiguous run is 4 elements of B" in message
    assert fix == "make the copies or lanes along B's last dimension a multiple of 8"
