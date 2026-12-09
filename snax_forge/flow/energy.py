"""The energy run (CONTRACTS, "Profile and trace"): a run's snapshots priced.

    energy_of(lines, cluster, marks, graph, est) -> EnergyRun

``lines`` are a run's ``summary`` events on SNAX-GVSoC: the quiet build's (``forge_quiet.elf``)
with ``marks`` its ``obs_marks.json``, or, ``marks`` None, the default build's (``forge.elf``),
which writes no mark: one window, the whole run (a pipelined schedule's). ``est`` is the
design's costed estimate. Each window between two snapshots (run/snapshots.py) is priced at the
instances' prices (estimate/dynamic.py): its units' firings and pushes, its groups' busy cycles,
its movers' requests and grants, the crossbar's counts of the DMA's copies inside L1, the banks'
reads and writes (the DMA's transfers among them), its cycles. ``static`` is the estimate's own
six parts with the counts they were priced on. Beside the dynamic energy, each window's
``Background``: the design's leakage, the core's and the rest's, and the core's and the rest's idle
floor (the DMA's is in its part), each over the window's cycles at the estimate's clock with its
factors. ``program`` is the six parts over the program's windows, those between boot and the
result check (all of a default build's one window), ``program_cycles`` their cycles,
``program_background`` the background over them and ``program_whole`` the whole cluster: the six
parts by the design's dynamic factor and the background. ``run_side``, ``run_side_cycles`` and
``run_side_whole`` are the same over the run side, the configuration and run windows alone,
the span Fig. 14 counts; None in a run without them (a default build's or a pipelined program's one window).
``run_side_cycles`` leaves out ``hidden_config``, the configuration the default build writes
while the run before it still goes (``hidden_config_of``); its energy stays in ``run_side``.
``EnergyRun`` round-trips through ``to_dict`` / ``from_dict``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from snax_forge.char.tables import FIXED_PARTS, NO_FACTORS
from snax_forge.common import JsonFile
from snax_forge.estimate.dynamic import (
    Counts,
    Energy,
    MoverSpec,
    Prices,
    graph_counts,
    port_movers,
    price,
    prices_of,
)
from snax_forge.run import Cluster, RunError
from snax_forge.run.snapshots import BOOT, WHOLE, Window, snapshots, windows

# The windows outside the program: boot and the result check (lower/c.py's last mark)
OUTSIDE = (BOOT[0], "check")
# The run side's windows: the accelerators' runs and the core's configuration between them
RUN_SIDE = ("streamer_config", "acc_config", "run")
CONFIG = ("streamer_config", "acc_config")

if TYPE_CHECKING:
    from snax_forge.dfg import Graph
    from snax_forge.estimate import Estimate
    from snax_forge.run.events import Line

ENERGY_JSON = "energy.json"
# The background's lines, in the order shown
BACKGROUND = ("leak_design", "leak_core", "leak_rest", "idle")


@dataclass(frozen=True)
class Background:
    """What a cycle costs whatever the accelerators do: the leakage (µW) of the design's own six
    parts (the ADFG's lumped segment), of the core and of the rest of the cluster, the core's and
    the rest's idle floor (pJ a cycle on the table's prices; the DMA's is in its part), at the
    clock energy is stated at (ns) with its factors ``k``."""

    design_uw: float
    core_uw: float
    rest_uw: float
    idle_pj_cycle: float
    clock_ns: float
    k: dict[str, float] = field(default_factory=lambda: dict(NO_FACTORS))

    def over(self, cycles: int) -> dict[str, float]:
        """nJ per line (``BACKGROUND``) over ``cycles``."""
        t = cycles * self.clock_ns * 1e-6
        return {"leak_design": self.design_uw * t * self.k["leak_design"],
                "leak_core": self.core_uw * t * self.k["leak_fixed"],
                "leak_rest": self.rest_uw * t * self.k["leak_fixed"],
                "idle": self.idle_pj_cycle * cycles / 1000 * self.k["dyn_fixed"]}  # fmt: skip

    def to_dict(self) -> dict[str, Any]:
        return {"design_uw": self.design_uw, "core_uw": self.core_uw, "rest_uw": self.rest_uw,
                "idle_pj_cycle": self.idle_pj_cycle, "clock_ns": self.clock_ns,
                "k": dict(self.k)}  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Background:
        return cls(d["design_uw"], d["core_uw"], d["rest_uw"], d["idle_pj_cycle"], d["clock_ns"],
                   dict(d.get("k", NO_FACTORS)))  # fmt: skip


def background_of(est: Estimate) -> Background:
    """A costed estimate's background (``Background``). Raises ValueError when not costed."""
    leak, costs = est.leakage, est.costs
    if leak is None or costs is None:
        raise ValueError("the estimate is not costed on a platform: no leakage")
    f = costs.fixed
    clock = est.clock
    assert clock is not None
    return Background(leak["power"], f["core"].leak_uw, f["rest"].leak_uw,
                      sum(f[k].idle_pj_cycle for k in FIXED_PARTS if k != "dma"),
                      clock.ns, dict(clock.k))  # fmt: skip


def hidden_config_of(windows: Sequence[tuple[str, int]]) -> int:
    """The configuration cycles the default build hides: a run's configuration windows, up to the
    cycles of the run before it, since the serial schedule configures before its sync and the
    CSR managers take the next task's values while a run goes. The first run's are never hidden.
    ``windows`` are (kind, cycles) in program order."""
    # NB (D235): the quiet build waits on every start, so it shows each configuration apart
    hidden, pending, before = 0, 0, None
    for kind, cycles in windows:
        if kind in CONFIG:
            pending += cycles
        elif kind == "run":
            if before is not None:
                hidden += min(pending, before)
            pending, before = 0, cycles
    return hidden


@dataclass
class EnergyRun(JsonFile):
    """A run's windows, each with its energy, and the static estimate's (module doc)."""

    tech: str
    source: dict[str, str]
    prices: Prices
    windows: list[Window]
    energies: list[Energy]
    static: Energy
    background: Background | None = None  # None in an energy.json written before it

    @property
    def total(self) -> dict[str, float]:
        """nJ per part over every window."""
        return {k: sum(e.parts[k] for e in self.energies) for k in self.static.parts}

    @property
    def program(self) -> dict[str, float]:
        """nJ per part over the program's windows (module doc)."""
        es = [e for w, e in zip(self.windows, self.energies, strict=True) if w.kind not in OUTSIDE]
        return {k: sum(e.parts[k] for e in es) for k in self.static.parts}

    @property
    def program_cycles(self) -> int:
        """The program's windows' cycles (module doc)."""
        return sum(w.cycles for w in self.windows if w.kind not in OUTSIDE)

    @property
    def program_background(self) -> dict[str, float]:
        """nJ per background line over the program's windows; empty without a background."""
        if self.background is None:
            return {}
        return self.background.over(self.program_cycles)

    @property
    def program_whole(self) -> float | None:
        """nJ, the whole cluster over the program's windows at the background's clock: the
        six parts by the design's dynamic factor and every background line; None without a
        background."""
        if self.background is None:
            return None
        dyn = sum(self.program.values()) * self.background.k["dyn_design"]
        return dyn + sum(self.program_background.values())

    @property
    def run_side(self) -> dict[str, float] | None:
        """nJ per part over the run side's windows (module doc); None without them."""
        es = [e for w, e in zip(self.windows, self.energies, strict=True) if w.kind in RUN_SIDE]
        return {k: sum(e.parts[k] for e in es) for k in self.static.parts} if es else None

    @property
    def hidden_config(self) -> int | None:
        """The configuration cycles the default build hides behind the runs before them
        (``hidden_config_of``); None without a run side."""
        if not any(w.kind in RUN_SIDE for w in self.windows):
            return None
        return hidden_config_of([(w.kind, w.cycles) for w in self.windows])

    @property
    def run_side_cycles(self) -> int | None:
        """The run side's windows' cycles less ``hidden_config`` (module doc); None without them."""
        cs = [w.cycles for w in self.windows if w.kind in RUN_SIDE]
        return sum(cs) - (self.hidden_config or 0) if cs else None

    @property
    def run_side_whole(self) -> float | None:
        """nJ, the whole cluster over the run side's windows, as ``program_whole``; None without
        a background or a run side."""
        if self.background is None or self.run_side is None or self.run_side_cycles is None:
            return None
        dyn = sum(self.run_side.values()) * self.background.k["dyn_design"]
        return dyn + sum(self.background.over(self.run_side_cycles).values())

    def background_of(self, w: Window) -> dict[str, float]:
        """nJ per background line over the window's cycles; empty without a background."""
        return {} if self.background is None else self.background.over(w.cycles)

    @property
    def background_total(self) -> dict[str, float]:
        """nJ per background line over every window; empty without a background."""
        ws = [self.background_of(w) for w in self.windows]
        return {k: sum(x[k] for x in ws) for k in BACKGROUND} if self.background else {}

    def of_kind(self, kind: str) -> list[tuple[Window, Energy]]:
        return [(w, e) for w, e in zip(self.windows, self.energies, strict=True) if w.kind == kind]

    def runs(self) -> list[tuple[Window, Energy]]:
        """The accelerators' windows: the quiet build's ``run`` windows, or the default build's
        one window of the whole run."""
        return self.of_kind("run") or self.of_kind(WHOLE[0])

    def to_dict(self) -> dict[str, Any]:
        d = {"tech": self.tech, "source": dict(self.source), "prices": self.prices.to_dict(),
             "windows": [w.to_dict() | {"energy": e.to_dict()}
                         | ({"background": self.background_of(w)} if self.background else {})
                         for w, e in zip(self.windows, self.energies, strict=True)],
             "total": self.total, "program": self.program,
             "static": self.static.to_dict()}  # fmt: skip
        if self.run_side is not None:
            d |= {"run_side": self.run_side, "run_side_cycles": self.run_side_cycles,
                  "hidden_config": self.hidden_config}  # fmt: skip
        if self.background is not None:
            d |= {"background": self.background.to_dict(),
                  "background_total": self.background_total}  # fmt: skip
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EnergyRun:
        return cls(d["tech"], dict(d["source"]), Prices.from_dict(d["prices"]),
                   [Window.from_dict(w) for w in d["windows"]],
                   [Energy.from_dict(w["energy"]) for w in d["windows"]],
                   Energy.from_dict(d["static"]),
                   Background.from_dict(d["background"]) if "background" in d else None)  # fmt: skip


def mover_specs(cluster: Cluster) -> list[MoverSpec]:
    """The cluster's movers as the tables price them: depth, loops and channels its own."""
    return [MoverSpec(m.name, m.write, m.fifo_depth, m.temporal_dim, m.lanes, m.user_channels)
            for m in cluster.accelerator.movers]  # fmt: skip


def counts_of(w: Window, cluster: Cluster) -> Counts:
    """A window's counts as the pricing reads them: per unit its firings and pushes, the groups'
    busy cycles added up and per group (a group's line is written by one of its units), per mover
    its lanes' grants and stalls (requests) and grants, the crossbar's counts of the DMA's
    copies inside L1, the banks' reads and writes added up and the window's cycles."""
    movers, per_lane = {}, {}
    for m in cluster.accelerator.movers:
        lanes = [w.counters.inputs[p] for p in m.ports if p in w.counters.inputs]
        movers[m.name] = (sum(g + s for g, s in lanes), sum(g for g, _ in lanes))
        if m.users and len(lanes) == m.lanes:  # a shared mover: its beats by the lanes they use
            per_lane[m.name] = tuple(g + s for g, s in lanes)
    group = {u.name: u.group for u in cluster.accelerator.units}
    groups: dict[str, int] = {}
    for k, c in w.counters.groups.items():
        g = group.get(k, k)
        groups[g] = groups.get(g, 0) + sum(c.values())
    banks = (sum(b[0] for b in w.counters.banks), sum(b[1] for b in w.counters.banks))
    return Counts(dict(w.counters.units), w.counters.busy(), movers, w.counters.copies, groups,
                  per_lane, banks, w.cycles)  # fmt: skip


def energy_of(lines: Sequence[Line], cluster: Cluster, marks: Sequence[dict[str, Any]] | None,
              graph: Graph, est: Estimate) -> EnergyRun:  # fmt: skip
    """The windows of a run, priced (module doc): the quiet build's by its ``marks``, the default
    build's (``marks`` None) in one. A ``RunError`` (``energy.snapshots``) when the run wrote no
    snapshot, or (``energy.marks``) a mark the default build should not have written."""
    snaps = snapshots(lines, cluster)
    if not snaps:
        raise RunError("energy.snapshots", "the run wrote no `snap` lines: SNAX-GVSoC is older "
                       "than its snapshots (the submodule)")  # fmt: skip
    if marks is None and len(snaps) > 1:
        raise RunError("energy.marks", f"the default build wrote marks {[s.mark for s in snaps]}: "
                       "only the quiet build marks its sections; price that with its "
                       "obs_marks.json")  # fmt: skip
    ws = windows(snaps, marks or [], WHOLE if marks is None else BOOT)
    p = prices_of(graph, est, mover_specs(cluster))
    static = price(prices_of(graph, est, port_movers(est)), graph_counts(graph, est))
    return EnergyRun(est.tech or "", dict(est.char_source or {}), p, ws,
                     [price(p, counts_of(w, cluster)) for w in ws], static,
                     background_of(est))  # fmt: skip
