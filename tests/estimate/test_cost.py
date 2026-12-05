"""The cost of the estimate (estimate/cost.py): the block cost model on a technology's table,
its counting, and dot 3's five parts against snax-forge-experiments' own implementation on the
clock-gated tables (``fixtures/dot3_gated.json``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from snax_forge.char import Table, load
from snax_forge.design import Platform
from snax_forge.estimate import Estimate, estimate
from snax_forge.estimate.cost import (
    Block,
    group_cost,
    sig3,
)
from tests.estimate.helpers import SNAX_FORGE
from tests.helpers import steps

from .helpers import estimated

GATED = Path(__file__).parent / "fixtures" / "dot3_gated.json"
TABLE = Table("t", 10.0, {"snax_forge": "x"}, 2.0, 0.003, 0.0015, {
    "TreeAccumulate": [{"params": {"inType": "int64", "outType": "int64", "op": "add"},
                        "lanes_rule": "interpolate",
                        "points": [{"lanes": 2, "comb_um2": 100.0, "e_comb_pj": 4.0}]}]})  # fmt: skip
TREE = {"inType": "int64", "outType": "int64", "op": "add", "lanes": 2}


def test_a_groups_ctrl_is_its_bits_times_e_ctrl_every_cycle():
    """Its energy e_ctrl n_bits per cycle; its area its flops' plus an equal comb area (a
    placeholder)."""
    g = group_cost(TABLE, {"acc": Block("TreeAccumulate", TREE, 10)}, {}, {"acc": 64}, 131, 100)
    assert (g.ctrl_bits, g.ctrl_flops_um2, g.ctrl_comb_um2, g.ctrl_um2) == (
        131,
        262.0,
        262.0,
        524.0,
    )
    assert g.to_dict()["ctrl"]["area"] == {"flops": 262.0, "comb": 262.0, "total": 524.0}
    assert g.ctrl_nj == pytest.approx(0.0015 * 131 * 100 / 1000)
    assert g.area == pytest.approx(228.0 + 524.0)
    assert g.energy == pytest.approx(g.units["acc"].task_nj + g.ctrl_nj) and g.missing == []


# Rows of snax_forge/char/nangate45/ HWCOST's hand-worked designs read
READER_8_1_8 = (31739.119316, 22.49923)  # depth, loops, channels -> area µm², pJ per beat
READER_8_1_4 = (16195.409662, 11.44502)
READER_8_1_1 = (4556.313922, 3.229712)
READER_8_2_4 = (16691.765669, 11.54413)
BANK = (13522.7, 3.53819, 6.4677)  # 512 × 64: area µm², pJ per read, pJ per write


def test_dot_1_shared_prices_each_mover_once():
    """dot 1 with share_ports: three movers of 4 channels, each priced once at its own
    depth, loops and channels on its first user; vsum.out, one channel of writer0, priced per beat
    at its one channel and no area; 14 inputs where dot 1 has 19."""
    e = estimated("dot_v1_2")
    s = {c.counts.name: c for c in e.streamer_costs}
    assert [
        (k, c.counts.mover, c.counts.channels, c.counts.mover_channels, c.counts.area)
        for k, c in s.items()
    ] == [
        ("vmul_a", "reader0", 4, 4, True),
        ("vmul_b", "reader1", 4, 4, True),
        ("vmul_out", "writer0", 4, 4, True),
        ("vsum_a", "reader0", 4, 4, False),
        ("vsum_out", "writer0", 1, 4, False),
    ]
    assert e.parts["streamers"].area_um2 == pytest.approx(3 * READER_8_1_4[0])
    assert (s["vsum_out"].area_um2, s["vsum_out"].e_beat_pj) == (0.0, READER_8_1_1[1])
    assert (e.xbar.inputs, estimated("dot_v1").xbar.inputs) == (14, 19)
    # its movers on the crossbar: reader0 and reader1 (8 read-only), writer0 (4 write-only)
    assert (e.xbar.read_only, e.xbar.write_only) == (8, 4)
    assert [x.to_dict() for x in e.streamer_counts] == [
        x.counts.to_dict() for x in e.streamer_costs]  # fmt: skip


def test_the_cost_round_trips():
    for e in (estimated("vecmul_v1", W=8, N=2048), estimated("mvt_v1_2")):
        d = e.to_dict()
        back = Estimate.from_dict(json.loads(json.dumps(d)))
        assert back.to_dict() == d and back.parts == e.parts


def test_the_energy_is_the_whole_cluster_at_the_platforms_clock():
    """The six parts' dynamic energy and the core's and the rest's idle floor, each by its
    side's factor, and every part's leakage at the platform's 2.5 ns; at 10 ns, no factor."""
    e = estimated("vecmul_v1", W=8, N=2048)
    lk, k, n = e.leakage, e.clock.k, e.total_cycles
    assert e.clock.ns == 2.5 and lk["clock_ns"] == 2.5 and lk["corrected"]
    assert lk["energy"] == pytest.approx(lk["power"] * n * 2.5e-6 * k["leak_design"])
    assert lk["fixed_energy"] == pytest.approx(lk["fixed_power"] * n * 2.5e-6 * k["leak_fixed"])
    whole = (e.dynamic * k["dyn_design"] + e.idle * k["dyn_fixed"] + lk["energy"]
             + lk["fixed_energy"])  # fmt: skip
    assert e.energy == pytest.approx(whole) and e.energy > e.dynamic
    at10 = estimate(steps("vecmul_v1", W=8, N=2048)[-1],
                    Platform.load(SNAX_FORGE).with_changes([("clock_ns", 10.0)]))  # fmt: skip
    l10 = at10.leakage
    assert at10.energy == pytest.approx(
        at10.dynamic + at10.idle + l10["energy"] + l10["fixed_energy"]
    )
    assert l10["energy"] == pytest.approx(lk["energy"] * 4 / k["leak_design"])


def test_no_technology_skips_the_cost_and_both_round_trip():
    g = steps("dot_v5", W=8, N=64)[-1]
    plain = estimate(g, None, None)
    assert plain.to_dict()["cost"] is None and plain.groups[0].cost is None
    assert plain.area is None and plain.energy is None and plain.l1 == {}
    costed = estimate(g, None, "nangate45")
    assert costed.to_dict()["cost"]["tech"] == "nangate45"
    assert costed.char_source == load("nangate45").source
    for e in (plain, costed):
        d = e.to_dict()
        assert Estimate.from_dict(json.loads(json.dumps(d))).to_dict() == d


def test_a_cost_is_shown_to_3_significant_figures():
    """An area as a reader sees it (design.md, the viewer): 3 significant figures, thousands
    split."""
    assert [sig3(x) for x in (26.33877, 63186.17, 97.2592, 0.1353, 999.6, 0.0, 2723.84)] == [
        "26.3", "63 200", "97.3", "0.135", "1 000", "0", "2 720"]  # fmt: skip
    assert sig3(None) is None


@pytest.mark.parametrize("name", ["axpy_v1", "axpy_v1_1", "relu_v1", "gesummv_v1", "gesummv_v1_1",
                                  "gesummv_v2", "gesummv_v2_1"])  # fmt: skip
def test_simd_lanes_scalar_forms_are_priced(name):
    """A SimdLanes with a scalar (one stream with k, axpby with k1 and k2, each baked or from a
    CSR) is looked up at its own entry, the CSR flags as gen-rtl sets them: none is missing and
    each unit's comb is above 0."""
    e = estimated(name)
    assert e.missing == []
    units = [
        u for g in e.groups if g.cost for u in g.cost.units.values() if u.datapath == "SimdLanes"
    ]
    assert units and all(u.found and u.comb_um2 > 0 for u in units)


def test_a_unit_behind_a_wire_from_a_fold_pays_each_partial_sum():
    """gesummv_v4's axpby (L 0) sees each of the sums' T = N/W partial sums over wires, so its
    comb is paid T times a firing; behind buffers (D = 1) once. The sums and muls keep theirs."""
    wires, buffers = (estimated("gesummv_v4", N=64, W=8, D=d) for d in (0, 1))
    at = {d: next(g.cost for g in e.groups if "axpby" in g.cost.units)
          for d, e in ((0, wires), (1, buffers))}  # fmt: skip
    a0, a1 = at[0].units["axpby"], at[1].units["axpby"]
    assert (a0.switches, a1.switches) == (8, 1)
    assert a0.e_fire_pj == pytest.approx(8 * a1.e_fire_pj)  # comb only: a unit at L 0 loads nothing
    assert all(b.switches == 1 for d in at for u, b in at[d].units.items() if u != "axpby")
    assert a0.to_dict()["switches"] == 8 and "switches" not in a1.to_dict()
    assert type(a0).from_dict(a0.to_dict()) == a0


def test_a_final_sum_behind_wires_from_lane_folds_pays_each_beat():
    """dot_v4's final sum takes the lanes' running sums over a wire: one firing a job, T beats
    of changes on its inputs; dot_v6 (the same at D = 1) once."""
    for name, want in (("dot_v4", 128), ("dot_v6", 1)):
        e = estimated(name, N=1024, W=8)
        assert [g.cost.units["sum"].switches for g in e.groups] == [want], name
