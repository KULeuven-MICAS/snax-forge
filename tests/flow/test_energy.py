"""The energy run (flow/energy.py) and its report (report/energy.py): vecadd's quiet build
written by hand, its snapshots priced by window.

On SNAX-GVSoC (marker ``gvsoc``: in the image), vecadd and dot_v3 at N = 2048, W = 8 run with
``energy``: the counts of the ``run`` window that the program fixes are the static estimate's
(each mover's grants its words, each unit's firings times its span its fires), every mover's
requests are at least its grants, and the windows' energies add up to the run's total. A
pipelined schedule (bicg_v2_1's ``pipeline``) is priced in its quiet build's one section, the
program window, its control part the static estimate's within 10 %. The tests that compare a
window with the static estimate price events only (``events_only``: no refusal fraction, floor or
transfer beat, which depend on the window's cycles and the memory plan); the terms have their own.
"""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import pairwise

import pytest

import snax_forge.estimate as estimate_mod
from snax_forge.char.tables import Terms, load_costs
from snax_forge.design import Platform
from snax_forge.estimate import estimate
from snax_forge.estimate.dynamic import graph_counts
from snax_forge.flow import run_flow
from snax_forge.flow.energy import Background, EnergyRun, counts_of, energy_of, hidden_config_of
from snax_forge.report.energy import render_energy
from snax_forge.run import cluster_from, load_cluster, parse_line
from tests.estimate.helpers import SNAX_FORGE
from tests.helpers import recipe_path, steps
from tests.run.helpers import files, snap_lines

from .helpers import needs_gvsoc

# One worker runs the module, its module-scoped flows once
pytestmark = pytest.mark.xdist_group("flow-energy")

MARKS = [{"mark": 1, "kind": "acc_config", "label": "acc config acc"},
         {"mark": 2, "kind": "run", "label": "run acc"},
         {"mark": 3, "kind": "dma_out", "label": "dma store_out"}]  # fmt: skip
MOVERS = ("acc_a", "acc_b", "acc_out")
REAL = {
    "vecadd_v1": {},
    "dot_v3": {"N": 2048, "W": 8},
}  # the recipes run on SNAX-GVSoC, their --set


@pytest.fixture
def events_only(monkeypatch):
    """The tables with neutral terms: a refusal at a grant's price (no reader's own r), no idle
    floor, no transfer beat."""

    def neutral(tech):
        c = load_costs(tech)
        fields = {k: v for k, v in c.streamer.fields.items() if k != "r_refused"}
        return replace(c, terms=Terms(), streamer=replace(c.streamer, fields=fields))

    monkeypatch.setattr(estimate_mod, "load_costs", neutral)


def events(e: EnergyRun, est) -> dict[str, float]:
    """The static estimate's parts without its memory plan's transfers, which a run window does not
    make: the banks' accesses of their beats (the engine's beat is 0 under ``events_only``)."""
    loads, stores = est.transfers
    sb, p = est.superbank_banks, e.prices
    return e.static.parts | {
        "memory": e.static.parts["memory"] - sb * (stores * p.e_rd_pj + loads * p.e_wr_pj) / 1000
    }


def totals(grants: int, stalls: int, firings: int, busy: int) -> dict:
    """Running totals: each of the three movers' 4 lanes ``grants`` and ``stalls``, core0 9 grants,
    the unit ``firings``, the group ``busy`` cycles."""
    return {"inputs": {f"{m}.lane{k}": (grants, stalls) for m in MOVERS for k in range(4)}
            | {"core0": (9, 0)},
            "group": {"busy": busy, "stall_in": 0, "stall_out": 0, "flush": 0},
            "units": {"acc": (firings, firings)}}  # fmt: skip


def run(stalls: int = 0) -> EnergyRun:
    """vecadd at N = 64, W = 4: its run window as the static estimate counts it (16 grants per lane,
    16 firings, 16 busy cycles), with ``stalls`` refusals per lane."""
    cluster = cluster_from(*files())
    graph = steps("vecadd_v1")[-1]
    snaps = [(1, 50, totals(0, 0, 0, 0)), (2, 70, totals(0, 0, 0, 0)),
             (3, 100, totals(16, stalls, 16, 16)), (-1, 140, totals(16, stalls, 16, 16))]  # fmt: skip
    lines = [parse_line(x) for x in snap_lines(cluster, snaps)]
    return energy_of(lines, cluster, MARKS, graph, estimate(graph, Platform.load(SNAX_FORGE)))


@pytest.mark.usefixtures("events_only")
def test_a_run_window_counted_as_the_graph_costs_what_the_static_estimate_says():
    e = run()
    assert [(w.kind, w.cycles) for w in e.windows] == [("boot", 50), ("acc_config", 20),
                                                        ("run", 30), ("dma_out", 40)]  # fmt: skip
    ((w, got),) = e.of_kind("run")
    est = estimate(steps("vecadd_v1")[-1], Platform.load(SNAX_FORGE))
    for part, want in events(e, est).items():
        assert got.parts[part] == pytest.approx(want, rel=1e-12), part
    assert (got.requests, got.cycles, got.fires) == (192, 16, 16)
    assert all(x.total == 0 for v, x in zip(e.windows, e.energies, strict=True) if v is not w)


@pytest.mark.usefixtures("events_only")
def test_refusals_cost_the_crossbar_and_the_streamers_and_the_windows_add_up():
    e, base = run(stalls=2), run()
    ((_, got),) = e.of_kind("run")
    ((_, want),) = base.of_kind("run")
    assert got.requests == want.requests + 24 and got.reads == want.reads
    assert got.parts["crossbar"] == pytest.approx(
        want.parts["crossbar"] + (16 * e.prices.e_xro_pj + 8 * e.prices.e_xwo_pj) / 1000
    )
    assert got.parts["memory"] == want.parts["memory"]
    assert sum(e.total.values()) == pytest.approx(sum(x.total for x in e.energies))


@pytest.mark.usefixtures("events_only")
def test_a_copy_window_costs_its_beats_at_its_superbanks_banks_and_the_engine():
    """The crossbar's copy counts reach the window's Counts and are priced by their L1 accesses:
    each beat read a read on every bank of the superbank and the engine's burst, each beat written
    a write on every bank of it; no crossbar access (the DMA's own port)."""
    cluster = cluster_from(*files())
    graph = steps("vecadd_v1")[-1]
    snaps = [(1, 50, totals(0, 0, 0, 0) | {"copies": (0, 0)}),
             (2, 70, totals(0, 0, 0, 0) | {"copies": (64, 32)}),
             (3, 100, totals(0, 0, 0, 0) | {"copies": (64, 32)}),
             (-1, 140, totals(0, 0, 0, 0) | {"copies": (64, 32)})]  # fmt: skip
    lines = [parse_line(x) for x in snap_lines(cluster, snaps)]
    e = energy_of(lines, cluster, MARKS, graph, estimate(graph, Platform.load(SNAX_FORGE)))
    w, got = e.windows[1], e.energies[1]
    assert counts_of(w, cluster).copies == (64, 32)
    p = e.prices
    l1 = Platform.load(SNAX_FORGE).l1
    assert p.superbank_banks == l1.wide_bits // l1.width_bits == 8
    assert (got.requests, got.reads, got.writes) == (0, 64 * 8, 32 * 8)
    assert got.parts["crossbar"] == 0
    assert got.parts["memory"] == pytest.approx(8 * (64 * p.e_rd_pj + 32 * p.e_wr_pj) / 1000)
    assert got.parts["dma"] == pytest.approx(64 * p.e_dma_pj / 1000)
    assert all(x.total == 0 for k, x in enumerate(e.energies) if k != 1)


def test_the_energy_run_round_trips_and_reports():
    e = run(stalls=1)
    assert EnergyRun.from_dict(e.to_dict()) == e
    text = render_energy(e)
    assert text.startswith("# Energy by window on nangate45")
    assert "| 2 | run | run acc | 30 |" in text
    assert "| static |  | one run of the accelerator | 16 |" in text
    assert "| crossbar: requests | 204 | 192 |" in text
    assert "## Leakage and the idle floor" in text and "| all | 140 | 2.816 |" in text


def test_the_program_leaves_out_boot_and_the_result_check():
    """``program`` sums the windows a profile's total_cycles counts: not boot, not the check."""
    e = run(stalls=1)
    assert e.windows[0].kind == "boot"
    want = {k: sum(x.parts[k] for w, x in zip(e.windows, e.energies, strict=True) if w.kind != "boot")
            for k in e.static.parts}  # fmt: skip
    assert e.program == pytest.approx(want) and e.program != e.total
    check = replace(e.windows[-1], kind="check")
    e2 = replace(e, windows=[*e.windows[:-1], check])
    assert e2.program == pytest.approx({k: v - e.energies[-1].parts[k] for k, v in want.items()})
    assert e.to_dict()["program"] == e.program


def test_the_run_side_counts_the_configuration_and_the_runs_alone():
    """``run_side``: the configuration and run windows, not boot, the DMA or the check; the
    whole cluster over its cycles as ``program_whole`` over the program's; none in one window of
    the whole run."""
    e = run(stalls=1)
    side = [(w, x) for w, x in zip(e.windows, e.energies, strict=True)
            if w.kind in ("acc_config", "run")]  # fmt: skip
    assert e.run_side_cycles == sum(w.cycles for w, _ in side) == 50 < e.program_cycles
    assert e.run_side == pytest.approx(
        {k: sum(x.parts[k] for _, x in side) for k in e.static.parts}
    )
    b = e.background
    whole = sum(e.run_side.values()) * b.k["dyn_design"] + sum(b.over(50).values())
    assert e.run_side_whole == pytest.approx(whole)
    assert e.to_dict()["run_side_cycles"] == 50
    one = replace(e, windows=[replace(w, kind="whole") for w in e.windows])
    assert one.run_side is None and one.run_side_cycles is None and one.run_side_whole is None


def test_a_configuration_hides_behind_the_run_before_it_up_to_that_run():
    """The default build configures a task while the run before it goes: each run's
    configuration windows hide up to that run's cycles, a DMA window between them changes
    nothing, the first run's never hide; the run side's cycles leave them out, its energy not."""
    ws = [("dma_in", 300), ("streamer_config", 40), ("acc_config", 5), ("run", 1000),
          ("streamer_config", 40), ("acc_config", 7), ("run", 30),
          ("dma_in", 500), ("streamer_config", 45), ("acc_config", 9), ("run", 400),
          ("dma_out", 90)]  # fmt: skip
    assert hidden_config_of(ws) == 47 + 30 + 0  # 47 behind 1000, 54 capped at 30
    assert hidden_config_of([("streamer_config", 40), ("acc_config", 5), ("run", 9)]) == 0
    e = run(stalls=1)
    two = replace(e, windows=[*e.windows, *[replace(w, index=w.index + 100) for w in e.windows
                                             if w.kind in ("acc_config", "run")]],
                  energies=[*e.energies, *[x for w, x in zip(e.windows, e.energies, strict=True)
                                           if w.kind in ("acc_config", "run")]])  # fmt: skip
    config = sum(w.cycles for w in e.windows if w.kind == "acc_config")
    assert two.hidden_config == min(config, max(w.cycles for w in e.windows if w.kind == "run"))
    assert two.run_side_cycles == 2 * 50 - two.hidden_config
    assert two.run_side == pytest.approx({k: 2 * v for k, v in e.run_side.items()})
    assert two.to_dict()["hidden_config"] == two.hidden_config


def test_every_window_pays_the_leakage_and_the_idle_floor_beside_its_dynamic_energy():
    """The background over a window: the design's six parts' leakage (the estimate's), the core's
    and the rest's, each over its cycles at the platform's 2.5 ns by its side's factor, and the
    fixed parts' idle floor by the fixed side's dynamic factor; the dynamic energy stays
    as it was. An energy.json written before the background reads with none."""
    e = run()
    est = estimate(steps("vecadd_v1")[-1], Platform.load(SNAX_FORGE))
    b, fixed = e.background, est.costs.fixed
    k = est.clock.k
    assert b.design_uw == pytest.approx(est.leakage["power"]) and b.clock_ns == 2.5
    assert b.k == k and k["leak_design"] > 1.0
    assert (b.core_uw, b.rest_uw) == (fixed["core"].leak_uw, fixed["rest"].leak_uw)
    assert b.idle_pj_cycle == pytest.approx(
        fixed["core"].idle_pj_cycle + fixed["rest"].idle_pj_cycle
    )
    w = e.windows[2]
    x = e.background_of(w)
    assert x["leak_design"] == pytest.approx(b.design_uw * w.cycles * 2.5e-6 * k["leak_design"])
    assert x["idle"] == pytest.approx(b.idle_pj_cycle * w.cycles / 1000 * k["dyn_fixed"])
    assert e.background_total["leak_core"] == pytest.approx(
        b.core_uw * 140 * 2.5e-6 * k["leak_fixed"]
    )
    # the program: its windows' cycles, the background over them, the whole cluster
    assert e.program_cycles == sum(v.cycles for v in e.windows if v.kind not in ("boot", "check"))
    whole = sum(e.program.values()) * k["dyn_design"] + sum(e.program_background.values())
    assert e.program_whole == pytest.approx(whole)
    assert Background.from_dict(b.to_dict()) == b
    d = e.to_dict()
    del d["background"], d["background_total"]
    for v in d["windows"]:
        del v["background"]
    old = EnergyRun.from_dict(d)
    assert old.background is None and old.background_total == {}
    assert "## Leakage and the idle floor" not in render_energy(old)


@pytest.mark.usefixtures("events_only")
def test_a_run_without_marks_is_priced_in_one_window_of_the_whole_run():
    """The default build's end snapshot alone, priced with no marks: one window, boot to the end,
    named the whole run, costing what the quiet build's run window costs."""
    cluster = cluster_from(*files())
    graph = steps("vecadd_v1")[-1]
    lines = [parse_line(x) for x in snap_lines(cluster, [(-1, 140, totals(16, 2, 16, 16))])]
    e = energy_of(lines, cluster, None, graph, estimate(graph, Platform.load(SNAX_FORGE)))
    assert [(w.kind, w.label, w.first, w.last) for w in e.windows] == [
        ("whole", "the whole run", 0, 140)]  # fmt: skip
    ((_, got),) = e.runs()
    ((_, want),) = run(stalls=2).of_kind("run")
    assert got.parts == pytest.approx(want.parts, rel=1e-12)
    assert "## The counts the whole run was priced on" in render_energy(e)


@pytest.mark.usefixtures("events_only")
def test_the_flow_runs_the_quiet_build_again_and_prices_it(tmp_path, monkeypatch):
    """vecadd through the flow with --energy, SNAX-GVSoC stubbed: the quiet build's run window
    counted as the static estimate counts it costs the static estimate's five parts."""
    from snax_forge.flow import summary

    from .helpers import stub
    from .test_flow import flow

    fake = stub(monkeypatch, tmp_path)
    f = flow(tmp_path, energy=True)
    goal, v = fake.calls[-1]
    assert goal == "run" and v["ELF"].endswith("sw/forge_quiet.elf") and v["TRACES"] == "summary"
    out = tmp_path / "flow"
    assert (out / "energy" / "energy.json").is_file() and (
        out / "energy" / "events.log.gz"
    ).is_file()
    assert (out / "report" / "energy.md").read_text() == render_energy(f.energy)
    ((w, got),) = f.energy.of_kind("run")
    for part, want in events(f.energy, estimate(f.point.graph, f.point.platform)).items():
        assert got.parts[part] == pytest.approx(want, rel=1e-12), part
    assert f"energy    sw/forge_quiet.elf, {len(f.energy.windows)} windows; window {w.index}" in (
        summary(f)
    )
    assert "energy" in f.times


@pytest.mark.usefixtures("events_only")
def test_a_pipelined_flow_prices_its_quiet_build_in_the_program_window(tmp_path, monkeypatch):
    """vecadd at ``pipeline`` through the flow with --energy, SNAX-GVSoC stubbed: the
    energy run is the quiet build, whose one section is the program window, priced as the static
    estimate prices it; the check's window after it."""
    from snax_forge.flow import summary

    from .helpers import stub
    from .test_flow import flow

    fake = stub(monkeypatch, tmp_path)
    f = flow(tmp_path, energy=True, design_sets=[("schedule", "pipeline")])
    goal, v = fake.calls[-1]
    assert goal == "run" and v["ELF"].endswith("sw/forge_quiet.elf") and v["TRACES"] == "summary"
    ((w, got),) = f.energy.of_kind("run")
    assert w.label == "program window"
    assert [x.kind for x in f.energy.windows if x.mark > 0] == ["run", "check"]
    for part, want in events(f.energy, estimate(f.point.graph, f.point.platform)).items():
        assert got.parts[part] == pytest.approx(want, rel=1e-12), part
    assert (
        f"energy    sw/forge_quiet.elf, {len(f.energy.windows)} windows; window {w.index}"
        in summary(f)
    )


def test_a_refusal_costs_its_fraction_and_every_cycle_its_floor():
    """With the tables' terms: two refusals a lane cost each mover's own r of their beats in the streamers and
    r_xbar of their accesses in the crossbar; every cycle of a window costs the streamers', the
    crossbar's and the DMA's floor, an empty window its floor alone."""
    e, base = run(stalls=2), run()
    p = e.prices
    ((w, got),) = e.of_kind("run")
    ((_, want),) = base.of_kind("run")
    granted = (16 * p.e_xro_pj + 8 * p.e_xwo_pj) / 1000
    assert got.parts["crossbar"] - want.parts["crossbar"] == pytest.approx(p.r_xbar * granted)
    assert 0 < got.parts["streamers"] - want.parts["streamers"] < 0.3 * granted * 4
    assert got.parts["memory"] == want.parts["memory"]
    assert 0.1 < p.r_strm < 0.2 and 0 <= p.r_xbar < 0.01
    assert p.r_movers and all(0.05 < r < 0.3 for r in p.r_movers.values())
    assert set(p.floor) == {"streamers", "crossbar", "dma"} and p.floor["dma"] == pytest.approx(
        3.358, abs=0.001
    )
    assert got.parts["dma"] == pytest.approx(p.floor["dma"] * w.cycles / 1000)
    dma_out = e.windows[3]
    assert e.energies[3].parts == pytest.approx(
        {
            "datapath": 0,
            "control": 0,
            **{k: v * dma_out.cycles / 1000 for k, v in p.floor.items()},
            "memory": 0,
        }
        | {"dma": p.floor["dma"] * dma_out.cycles / 1000}
    )


def test_a_transfer_costs_its_superbanks_accesses_and_the_engines_beat():
    """The banks' accesses beyond the grants and the copies are the DMA's L2 <-> L1 transfers: 16
    beats in (128 bank writes) and 2 out (16 bank reads), each beat e_l2 in the DMA and its
    superbank's accesses in the banks."""
    cluster = cluster_from(*files())
    graph = steps("vecadd_v1")[-1]
    zero = [(0, 0, 0)] * 2
    snaps = [(1, 50, totals(0, 0, 0, 0) | {"banks": zero}),
             (2, 70, totals(0, 0, 0, 0) | {"banks": [(0, 64, 0), (0, 64, 0)]}),
             (3, 100, totals(0, 0, 0, 0) | {"banks": [(0, 64, 0), (0, 64, 0)]}),
             (-1, 140, totals(0, 0, 0, 0) | {"banks": [(8, 64, 0), (8, 64, 0)]})]  # fmt: skip
    lines = [parse_line(x) for x in snap_lines(cluster, snaps)]
    e = energy_of(lines, cluster, MARKS, graph, estimate(graph, Platform.load(SNAX_FORGE)))
    p = e.prices
    load, store = e.energies[1], e.energies[3]
    assert (load.reads, load.writes, store.reads, store.writes) == (0, 128, 16, 0)
    assert load.parts["memory"] == pytest.approx(128 * p.e_wr_pj / 1000)
    assert load.parts["dma"] == pytest.approx((16 * p.e_l2_pj + p.floor["dma"] * 20) / 1000)
    assert store.parts["dma"] == pytest.approx((2 * p.e_l2_pj + p.floor["dma"] * 40) / 1000)


@pytest.fixture(scope="module", params=sorted(REAL))
def real(request, tmp_path_factory):
    """A recipe of ``REAL`` through the flow on SNAX-GVSoC with ``energy``."""
    name = request.param
    return run_flow(recipe_path(name), SNAX_FORGE, recipe_sets=REAL[name],
                    out=tmp_path_factory.mktemp(name) / "flow", energy=True)  # fmt: skip


@pytest.mark.gvsoc
@needs_gvsoc
def test_a_real_run_window_has_the_static_grants_and_fires(real):
    f, e = real, real.energy
    assert f.passed and e is not None
    point = f.point
    cluster = load_cluster(f.out / "gen" / "snax_forge.hjson",
                           f.out / "design" / "design_point.json")  # fmt: skip
    est = estimate(point.graph, point.platform)
    static = graph_counts(point.graph, est)
    ((w, _),) = e.of_kind("run")
    got = counts_of(w, cluster)
    assert sorted(got.movers) == sorted(static.movers)
    for m, (requests, grants) in got.movers.items():
        assert grants == static.movers[m][1], m
        assert requests >= grants, m
    fires = {u: b.fires for g in est.groups if g.cost for u, b in g.cost.units.items()}
    assert sorted(got.units) == sorted(fires)
    for u, (firings, _) in got.units.items():
        assert firings * e.prices.units[u][0] == fires[u], u


@pytest.mark.gvsoc
@needs_gvsoc
def test_a_real_runs_windows_add_up_to_its_total(real):
    """energy.json as written: its windows follow one another from boot, and per part their
    energies add up to its total."""
    d = json.loads((real.out / "energy" / "energy.json").read_text())
    ws = d["windows"]
    assert ws[0]["first"] == 0 and all(a["last"] == b["first"] for a, b in pairwise(ws))
    for part, total in d["total"].items():
        assert sum(w["energy"]["parts"][part] for w in ws) == pytest.approx(total), part
    assert d["total"]["memory"] > 0


@pytest.fixture(scope="module")
def pipelined(tmp_path_factory):
    """bicg_v2_1 at ``pipeline`` (64 x 64, W = 8, int8) through the flow on SNAX-GVSoC with
    ``energy``."""
    return run_flow(recipe_path("bicg_v2_1"), SNAX_FORGE, design_sets=[("schedule", "pipeline")],
                    out=tmp_path_factory.mktemp("bicg_v2_1") / "flow", energy=True)  # fmt: skip


@pytest.mark.gvsoc
@needs_gvsoc
def test_a_real_pipelined_run_is_priced_in_its_program_window(pipelined):
    """The run is sound, energy.json's one run window is the quiet build's program window,
    and its control part, each group's busy cycles at its own control bits, is the static
    estimate's within 10 %."""
    f = pipelined
    assert f.passed and f.check["data_errors"] == 0, f.check
    d = json.loads((f.out / "energy" / "energy.json").read_text())
    (w,) = [x for x in d["windows"] if x["kind"] == "run"]
    assert w["label"] == "program window" and [
        x["kind"] for x in d["windows"] if x["mark"] > 0
    ] == ["run", "check"]
    got, want = w["energy"]["parts"]["control"], d["static"]["parts"]["control"]
    assert got == pytest.approx(want, rel=0.10), (got, want)
