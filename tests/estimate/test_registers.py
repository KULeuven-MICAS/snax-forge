"""A held seed's registers and a drained output's register, each a block of its own: their bits in
area and leakage, one load of all their bits per load and never per firing, a held flop costing
nothing (CONTRACTS, "Cost model"); the energy run prices them on their unit's results."""

from __future__ import annotations

from functools import cache

import pytest

from snax_forge.char import REGISTER, load
from snax_forge.design import Platform
from snax_forge.estimate import Estimate, estimate
from snax_forge.estimate.dynamic import graph_counts, port_movers, price, prices_of
from tests.helpers import steps
from tests.sandbox.helpers import recipe_graphs

from .helpers import SNAX_FORGE, estimated

# the MLP at its paper size on an 8 x 16 array, the bias held a job ahead and the output drained
# a word a beat: 32 + 16 + 2 jobs, one bias load and one drain a job
MLP = {f"D{i}": n for i, n in enumerate((256, 256, 128, 16))} | {"N_u": 8, "K_u": 16}
B1 = {"B_w": 1, "B_o": 1}


def registers(est: Estimate) -> dict[str, tuple[int, object]]:
    """Every register block by key: its bits per copy and its cost."""
    return {k: (g.bits[k], b) for g in est.groups if g.cost is not None
            for k, b in g.cost.links.items() if b.datapath == REGISTER}  # fmt: skip


@cache
def mlp() -> tuple[Estimate, Estimate]:
    return estimated("mlp_int_v5", **MLP), estimated("mlp_int_v5_1", **MLP, **B1)


def test_the_mlp_registers_load_once_a_load():
    plain, held = mlp()
    regs = registers(held)
    assert sorted(regs) == ["requant1.drain_register", "sum1.seed_register"]
    assert all(b.fires == 50 and b.results == 50 for _, b in regs.values())
    # the bias's two registers of 8 int32 (one loaded ahead) and the requant's int32 beat
    t = load("nangate45")
    bits = {k: round(b.flops_um2 / t.flop_um2) for k, (_, b) in regs.items()}  # all copies'
    assert bits == {"sum1.seed_register": 512, "requant1.drain_register": 256}
    e_load = t.e_load_pj
    nj = sum(b.task_nj for _, b in regs.values())
    assert nj == pytest.approx(50 * 768 * e_load / 1000)
    assert nj == pytest.approx(0.68, abs=0.01)
    # the units keep their pipeline's bits alone, as without the hold and the drain
    bits_of = {u: b for g in plain.groups for u, b in g.bits.items()}
    assert all(g.bits[u] == bits_of[u] for g in held.groups for u in g.units)


def test_the_energy_run_prices_them_on_the_units_results():
    _, est = mlp()
    g = steps("mlp_int_v5_1", **MLP, **B1)[-1]
    p = prices_of(g, est, port_movers(est))
    for k, (_, b) in registers(est).items():
        assert p.links[k] == (k.split(".", 1)[0], pytest.approx(b.e_fire_pj * b.fires / b.results))
    got = price(p, graph_counts(g, est)).parts["datapath"]
    assert got == pytest.approx(est.parts["datapath"].energy_nj)


@pytest.mark.xdist_group("recipe-ds_cnn_v1_2")
def test_a_kws_held_bias_loads_once_every_seed_jobs():
    """ds_cnn_v1_2 at its test size: the conv's bias held over 6 jobs (LOWER's SEED_JOBS), so its
    register loads once every 6 of the conv's results."""
    est = estimate(recipe_graphs("ds_cnn_v1_2")[1][-1], Platform.load(SNAX_FORGE))
    ((_, b),) = registers(est).values()
    assert b.fires > 0 and b.results == 6 * b.fires
    t = load("nangate45")
    assert b.task_nj == pytest.approx(b.fires * b.flops_um2 / t.flop_um2 * t.e_load_pj / 1000)
