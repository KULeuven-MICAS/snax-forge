"""softmax_exp_int_v1's estimate: m held for its row's beats by the exp, a unit without a bank.

At N 4, M 16, W 8 a row is 2 beats: m's reader runs over the rows alone (4 int8, one word), its
slicer pops once a row, the exp pays a register of m's width for it and its control a counter of
the firings mod HOLD_BEATS; the group's cycles are the exp's firings and the tree's latency, as
without the hold (it costs no cycle).
"""

from __future__ import annotations

import pytest

from snax_forge.estimate.bits import ctrl_registers

from .helpers import estimated


@pytest.fixture(scope="module")
def est():
    return estimated("softmax_exp_int_v1", N=4, M=16).to_dict()


def test_m_is_read_once_a_row(est):
    assert est["ports"]["exp.b"]["loops"] == [["n_t", 4]]
    assert est["ports"]["exp.b"]["beats"] == 1
    assert est["ports"]["exp.a"]["beats"] == 8


def test_the_slicer_pops_once_a_row_and_the_exp_holds_m(est):
    g = next(g for g in est["groups"] if g["name"] == "softmax_exp")
    assert g["cost"]["links"]["exp.b"]["fires"] == 4
    assert g["cost"]["units"]["exp"]["fires"] == 8
    assert g["bits"]["exp"] == 8  # SimdLanes keeps nothing else


def test_the_hold_costs_no_cycle(est):
    g = next(g for g in est["groups"] if g["name"] == "softmax_exp")
    assert g["cycles"] == 8 + 2  # 8 firings, the tree's latency and the push


def test_the_control_counts_the_firings_mod_hold_beats():
    units = [{"name": "exp", "L": 0, "ii": 1, "span": 1, "hold_beats": 2},
             {"name": "sum", "L": 1, "ii": 1, "span": 1}]  # fmt: skip
    links = [{"from": "exp", "to": "sum", "depth": 0}]
    regs = dict(ctrl_registers(units, links, "sum", {"exp": 1, "sum": None}, 32))
    assert regs["exp_hold_count"] == 32
