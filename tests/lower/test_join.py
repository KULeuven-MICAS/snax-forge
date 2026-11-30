"""LOWER's join check (``join_problem``): a branch into a join that holds no beat, beside a
later branch from the same fork, never ends; every other join does."""

from __future__ import annotations

import pytest

from snax_forge.lower.tasks import join_problem

# gesummv's shape: x forked to mul_a and mul_b, each mul -> sum, both sums into axpby
HOPS = [("mul_a", "sum_a", 0, "pa"), ("sum_a", "axpby", 0, "t1"),
        ("mul_b", "sum_b", 0, "pb"), ("sum_b", "axpby", 0, "t2")]  # fmt: skip
FORK = {"x": ["mul_a", "mul_b"]}


def lat(ma: int, sa: int, mb: int, sb: int) -> dict[str, int]:
    return {"mul_a": ma, "sum_a": sa, "mul_b": mb, "sum_b": sb, "axpby": 1}


@pytest.mark.parametrize(("ls", "never"), [
    ((0, 0, 0, 1), "t1"),  # a holds nothing, b gives a cycle later
    ((1, 0, 0, 0), "t2"),  # the other way round
    ((0, 0, 0, 0), None),  # both in the fork's cycle
    ((1, 0, 0, 1), None),  # both hold a beat
    ((1, 0, 1, 1), None),  # a stall a row, not a deadlock
    ((0, 1, 0, 1), None),  # gesummv_v4: both sums at L 1
])  # fmt: skip
def test_a_branch_that_holds_nothing_beside_a_later_one_never_ends(ls, never):
    """The cases SnaxGroupRule's Python rule runs: those it never ends are refused."""
    got = join_problem(lat(*ls), HOPS, FORK)
    if never is None:
        assert got is None
    else:
        assert got.startswith(f"{never} reaches axpby in the cycle the fork's beat comes")
        assert got.endswith(f"link {never} with a depth of 1")


def test_a_buffer_or_no_fork_ends():
    """A buffer on the branch that holds nothing ends; so do two branches with readers of
    their own (no fork joins them)."""
    buffered = [("mul_a", "sum_a", 0, "pa"), ("sum_a", "axpby", 1, "t1"), *HOPS[2:]]
    assert join_problem(lat(0, 0, 0, 1), buffered, FORK) is None
    assert join_problem(lat(0, 0, 0, 1), HOPS, {}) is None
