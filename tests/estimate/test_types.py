"""mm_tail_int_v2's estimate at its check size (8 × 8 × 8): a port of several types is
priced at its widest, and a group on a prefix of the chain runs through the tail.

The array's group runs twice (x @ w, e @ v), the requant firing in both: once at its literals,
once at identity for e @ v's result; ``requant_out``'s streamer is priced at the int32 task's 32
channels, ``mul_a``'s at the int16 task's 16; each run moves its own words.
"""

from __future__ import annotations

import pytest

from .helpers import estimated

CHECK = {"M": 8, "K": 8, "N": 8, "L": 8}


@pytest.fixture(scope="module")
def est():
    return estimated("mm_tail_int_v2", **CHECK).to_dict()


def test_the_group_runs_twice_and_the_requant_fires_in_both(est):
    (g,) = est["groups"]
    assert {u: b["fires"] for u, b in g["cost"]["units"].items()} == {
        "mul": 2, "sum": 2, "requant": 2}  # fmt: skip
    assert [(r["name"], r["group"]) for r in est["runs"]] == [("z_mult", "mm"), ("u_mult", "mm")]


def test_a_typed_ports_streamer_is_priced_at_its_widest(est):
    """At 32 channels its streamer is past the table's grid (1 to 16); int8's 8 would be in it."""
    assert "requant_out" in est["cost"]["extrapolated"]


def test_each_run_moves_its_own_words(est):
    z, u = (r["words"] for r in est["runs"])
    # x, w (8 words each) and p (8 int8 words); e (16 int16 words), v (8) and u (32 int32 words)
    assert (z, u) == (24, 56)
