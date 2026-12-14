"""The dynamic energy (CONTRACTS, "Cost model"): the cost model's six parts with a run's counts
in place of the graph's, each priced at the instance's existing price.

    prices_of(graph, est, movers) -> Prices     what one transaction of each instance costs
    price(prices, counts) -> Energy             a window's counts priced, in nJ per part
    graph_counts(graph, est) -> Counts          the static estimate's counts, for comparison

``Counts`` are what SNAX-GVSoC counts in a window (run/snapshots.py): per unit its firings and
pushes, each group's busy-flag cycles, per mover its crossbar requests (grants and
stalls) and grants, the banks' reads and writes, the window's cycles. A unit fires its firings
times its span, a buffer link loads and a packer pushes its producer's pushes, a slicer pops on its
unit's firings (a seed's on its pushes, one a job), a held seed's or a drained output's register
loads on its unit's pushes (its results), each its loads per result of a load, each control
unit clocks its own group's busy cycles, a mover moves its grants and its own ``r`` of its refusals (its reader's, measured on the
blocks; ``r_strm``, their mean, for a mover without one) over its channels (a shared mover
each beat at the channels its user takes, from its lanes' requests, as the static estimate prices
each user at its own), the crossbar serves every grant and ``r_xbar`` of every refusal at its
mover's kind (a reader's read-only, a writer's write-only) and the banks the grants. A
copy's beats (the DMA's L1 → L1 transfers on the superbank port) cost the banks a read or a write
on every bank of the superbank and the DMA engine its energy per burst on each read beat; the
banks' other reads and writes are the DMA's L2 ↔ L1 transfers, each beat (a superbank's
accesses) the engine's ``e_l2``. The streamers, the crossbar and the DMA pay their idle
floor every cycle. With ``graph_counts`` the parts are the static estimate's
(``Estimate.parts``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from snax_forge.brm import SEED
from snax_forge.char import REGISTER, load
from snax_forge.char.tables import streamer_cost as _streamer
from snax_forge.char.tables import streamer_refusal
from snax_forge.design.streamers import group_links, instances

from .cost import PARTS
from .cycles import buffered

if TYPE_CHECKING:
    from snax_forge.dfg import Graph

    from . import Estimate


@dataclass(frozen=True)
class MoverSpec:
    """A mover as the tables price it: its name, whether it writes, its FIFO depth, loops and
    channels; a shared mover's users' channels (``share_ports``), empty otherwise."""

    name: str
    write: bool
    depth: int
    loops: int
    channels: int
    user_channels: tuple[int, ...] = ()


@dataclass(frozen=True)
class Prices:
    """One transaction of each instance, in pJ: per unit its span and energy per fire, per buffer
    link or packer (``<unit>.<port>``) its producer and energy per load or push, the control
    units' bits (in all, and per group) and e_ctrl, per mover whether it writes, its channels and its energy per beat,
    the crossbar's per request of a read-only and of a write-only input, a bank's per read
    and per write, the banks a DMA beat reads or writes (a superbank's), the DMA engine's per
    burst; per slicer (``<unit>.<port>``) its unit, the count it pops on (``firings``, a
    seed's ``pushes``) and its energy per pop; a fork's ring (its container) the same, loading on its reader's
    firings."""

    units: dict[str, tuple[int, float]]
    links: dict[str, tuple[str, float]]
    ctrl_bits: int
    e_ctrl_pj: float
    movers: dict[str, tuple[bool, int, float]]
    e_xro_pj: float
    e_xwo_pj: float
    e_rd_pj: float
    e_wr_pj: float
    superbank_banks: int
    slicers: dict[str, tuple[str, str, float]] = field(default_factory=dict)
    group_bits: dict[str, int] = field(default_factory=dict)
    # a shared mover's energy per beat at each of its users' channels, below its own
    narrow: dict[str, dict[int, float]] = field(default_factory=dict)
    e_dma_pj: float = 0.0  # the DMA engine's per burst of a copy
    # A refusal's fraction of a granted request, streamers and crossbar: 1 prices it as one
    r_strm: float = 1.0
    r_xbar: float = 1.0
    floor: dict[str, float] = field(default_factory=dict)  # pJ a cycle per part
    e_l2_pj: float = 0.0  # the DMA engine's per L2 <-> L1 beat
    r_movers: dict[str, float] = field(default_factory=dict)  # a mover's own refusal fraction

    def to_dict(self) -> dict[str, Any]:
        return {"units": {k: {"span": s, "e_fire": e} for k, (s, e) in self.units.items()},
                "links": {k: {"from": u, "e_fire": e} for k, (u, e) in self.links.items()},
                "slicers": {k: {"from": u, "count": n, "e_fire": e}
                            for k, (u, n, e) in self.slicers.items()},
                "ctrl_bits": self.ctrl_bits, "group_ctrl_bits": dict(self.group_bits),
                "e_ctrl": self.e_ctrl_pj,
                "movers": {k: {"write": w, "channels": c, "e_beat": e}
                           | ({"e_beat_at": {str(n): x for n, x in self.narrow[k].items()}}
                              if k in self.narrow else {})
                           | ({"r": self.r_movers[k]} if k in self.r_movers else {})
                           for k, (w, c, e) in self.movers.items()},
                "e_xbar_ro": self.e_xro_pj, "e_xbar_wo": self.e_xwo_pj, "e_rd": self.e_rd_pj,
                "e_wr": self.e_wr_pj, "superbank_banks": self.superbank_banks,
                "e_dma_burst": self.e_dma_pj, "r_strm": self.r_strm, "r_xbar": self.r_xbar,
                "floor": dict(self.floor), "e_l2": self.e_l2_pj}  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Prices:
        return cls({k: (v["span"], v["e_fire"]) for k, v in d["units"].items()},
                   {k: (v["from"], v["e_fire"]) for k, v in d["links"].items()},
                   d["ctrl_bits"], d["e_ctrl"],
                   {k: (v["write"], v["channels"], v["e_beat"]) for k, v in d["movers"].items()},
                   d["e_xbar_ro"], d["e_xbar_wo"], d["e_rd"], d["e_wr"],
                   d.get("superbank_banks", 1),  # an older run's prices: 1 bank
                   {k: (v["from"], v["count"], v["e_fire"])
                    for k, v in d.get("slicers", {}).items()},
                   dict(d.get("group_ctrl_bits", {})),
                   {k: {int(n): x for n, x in v["e_beat_at"].items()}
                    for k, v in d["movers"].items() if "e_beat_at" in v},
                   d.get("e_dma_burst", 0.0), d.get("r_strm", 1.0), d.get("r_xbar", 1.0),
                   dict(d.get("floor", {})), d.get("e_l2", 0.0),
                   {k: v["r"] for k, v in d["movers"].items() if "r" in v})  # fmt: skip


@dataclass
class Counts:
    """A window's counts (module doc): per unit ``(firings, pushes)``, the groups' busy-flag cycles
    added up (``busy``) and per group (``groups``), per mover ``(requests, grants)``, the
    copies' beats on the superbank port ``(reads, writes)``, per shared mover its lanes'
    requests, lane 0 first (``lanes``), the banks' reads and writes added up (``banks``) and the
    window's cycles."""

    units: dict[str, tuple[int, int]] = field(default_factory=dict)
    busy: int = 0
    movers: dict[str, tuple[int, int]] = field(default_factory=dict)
    copies: tuple[int, int] = (0, 0)
    groups: dict[str, int] = field(default_factory=dict)
    lanes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    banks: tuple[int, int] = (0, 0)
    cycles: int = 0

    def to_dict(self) -> dict[str, Any]:
        out = {"units": {k: {"firings": f, "pushes": p} for k, (f, p) in self.units.items()},
               "busy": self.busy, "groups": dict(self.groups),
               "movers": {k: {"requests": r, "grants": g}
                          for k, (r, g) in self.movers.items()},
               "copies": {"reads": self.copies[0], "writes": self.copies[1]},
               "banks": {"reads": self.banks[0], "writes": self.banks[1]},
               "cycles": self.cycles}  # fmt: skip
        if self.lanes:  # a shared mover's lanes' requests
            out["lanes"] = {k: list(v) for k, v in self.lanes.items()}
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Counts:
        cp = d.get("copies", {"reads": 0, "writes": 0})  # none in an older window
        bk = d.get("banks", {"reads": 0, "writes": 0})
        return cls({k: (v["firings"], v["pushes"]) for k, v in d["units"].items()}, d["busy"],
                   {k: (v["requests"], v["grants"]) for k, v in d["movers"].items()},
                   (cp["reads"], cp["writes"]), dict(d.get("groups", {})),
                   {k: tuple(v) for k, v in d.get("lanes", {}).items()},
                   (bk["reads"], bk["writes"]), d.get("cycles", 0))  # fmt: skip


@dataclass(frozen=True)
class Energy:
    """A window's counts priced: nJ per part (``PARTS``), and the count each part was priced on:
    ``fires`` (the units' fires, the links' loads and pushes, the slicers' pops), ``cycles`` (the busy-flag
    cycles), ``beats`` (the movers' requests over their channels), ``requests`` (the crossbar's),
    ``reads`` and ``writes`` (the banks')."""

    parts: dict[str, float]
    fires: int
    cycles: int
    beats: float
    requests: int
    reads: int
    writes: int

    @property
    def total(self) -> float:
        return sum(self.parts.values())

    def to_dict(self) -> dict[str, Any]:
        return {"parts": dict(self.parts), "total": self.total,
                "counts": {"fires": self.fires, "cycles": self.cycles, "beats": self.beats,
                           "requests": self.requests, "reads": self.reads,
                           "writes": self.writes}}  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Energy:
        c = d["counts"]
        return cls(dict(d["parts"]), c["fires"], c["cycles"], c["beats"], c["requests"],
                   c["reads"], c["writes"])  # fmt: skip


def prices_of(graph: Graph, est: Estimate, movers: Sequence[MoverSpec]) -> Prices:
    """Each instance's price per transaction from a costed estimate's own (cost.py): a unit's and
    a link's energy per fire, the control units' bits and e_ctrl, each mover's energy per beat at
    its depth, loops and channels, the crossbar's energy per access, the banks' per read and
    write, the banks a DMA beat reaches, the DMA engine's per burst and per transfer beat, the
    refusal fractions and the idle floor of the movers and the crossbar's inputs. Raises
    ValueError when ``est`` has no cost on a platform."""
    costs, x, m = est.costs, est.xbar, est.memory
    if (
        costs is None
        or x is None
        or m is None
        or est.superbank_banks is None
        or est.xbar_inputs is None
    ):
        raise ValueError("the estimate is not costed on a platform: no prices")
    insts = instances(graph)
    units: dict[str, tuple[int, float]] = {}
    links: dict[str, tuple[str, float]] = {}
    slicers: dict[str, tuple[str, str, float]] = {}
    bits = 0
    group_bits: dict[str, int] = {}
    for g in est.groups:
        if g.cost is None:
            raise ValueError(f"group {g.name} is not costed: no prices")
        bits += g.cost.ctrl_bits
        group_bits[g.name] = g.cost.ctrl_bits
        for u, b in g.cost.units.items():
            units[u] = (insts[u].span, b.e_fire_pj)
        src = _producers(graph, g.units)
        rings = _rings(graph, g.units)
        for k, b in g.cost.links.items():
            if b.datapath == REGISTER:  # loaded fires / results times a result, the run's pushes
                links[k] = (k.split(".", 1)[0],
                            b.e_fire_pj * b.fires / b.results if b.results else 0.0)  # fmt: skip
            elif b.datapath == "FifoSlicer":
                u, port = k.split(".", 1)
                slicers[k] = (u, "pushes" if port == SEED else "firings", b.e_fire_pj)
            elif k in rings:  # a fork's ring loads a beat each time its reader fires
                slicers[k] = (rings[k], "firings", b.e_fire_pj)
            else:
                links[k] = (src(k), b.e_fire_pj)
    beat = {s.name: (s.write, s.channels, _streamer(costs, s.depth, s.loops, s.channels).energy_pj)
            for s in movers}  # fmt: skip
    narrow = {s.name: {n: _streamer(costs, s.depth, s.loops, n).energy_pj
                       for n in sorted(set(s.user_channels)) if n < s.channels}
              for s in movers if any(n < s.channels for n in s.user_channels)}  # fmt: skip
    t = costs.terms
    floor = t.floor(sum(1 + s.channels for s in movers), sum(est.xbar_inputs))
    r_movers = {s.name: streamer_refusal(costs, s.depth, s.loops, s.channels) for s in movers}
    return Prices(units, links, bits, load(est.tech or "").e_ctrl_pj, beat, x.e_ro_pj, x.e_wo_pj,
                  m.e_rd_pj, m.e_wr_pj, est.superbank_banks, slicers, group_bits, narrow,
                  costs.dma_burst_pj, t.r_strm, t.r_xbar, floor, t.e_l2_pj, r_movers)  # fmt: skip


def mover_beats(
    channels: int,
    e_beat: float,
    narrow: dict[int, float],
    lanes: Sequence[int] | None,
    requests: int,
) -> tuple[float, float]:
    """A mover's beats and their energy (pJ): its requests over its channels at ``e_beat``, or, on
    a shared mover with users narrower than it (``narrow``, their channels to their energy per
    beat) and its lanes' requests, each beat at the channels its user takes: a user of n channels
    uses lanes 0 to n - 1, so lane n - 1's requests less those of the next wider user's last lane
    are the beats at n channels."""
    if not narrow or lanes is None:
        return requests / channels, requests / channels * e_beat
    # a lane's requests at least the wider lanes' (their refusals may differ lane by lane)
    at = [max(lanes[i:]) for i in range(len(lanes))]
    widths = [*sorted(narrow), channels]
    beats = energy = 0.0
    for n, wider in zip(widths, [*widths[1:], None], strict=True):
        b = at[n - 1] - (at[wider - 1] if wider is not None else 0)
        beats += b
        energy += b * narrow.get(n, e_beat)
    return beats, energy


def _rings(graph: Graph, units: Sequence[str]) -> dict[str, str]:
    """A group's fork buffers (``LinkBuffer`` keyed by the forked container) to the unit their
    branch feeds: one push per beat of the fork, so one per that unit's firing."""
    return {
        f.attrs["container"]: r.split(".", 1)[0] for r, (f, _) in buffered(graph, units).items()
    }


def _producers(graph: Graph, units: Sequence[str]) -> Callable[[str], str]:
    """A group's link or packer key to the unit whose pushes it loads: a buffer link's container to
    its producer, a packer's ``<unit>.<port>`` to its unit."""
    by = {k.attrs["container"]: frm.split(".", 1)[0] for k, frm, _ in group_links(graph, units)}
    return lambda key: by.get(key, key.split(".", 1)[0])


def price(p: Prices, c: Counts) -> Energy:
    """A window's counts priced (module doc); a unit, link or mover with no count costs 0, a count
    with no price is a ValueError."""
    for what, have, priced in (("unit", c.units, p.units), ("mover", c.movers, p.movers)):
        unknown = sorted(set(have) - set(priced))
        if unknown:
            raise ValueError(f"{what}s {unknown} have counts and no price")
    fires = {u: c.units.get(u, (0, 0))[0] * span for u, (span, _) in p.units.items()}
    loads = {k: c.units.get(u, (0, 0))[1] for k, (u, _) in p.links.items()}
    pops = {k: c.units.get(u, (0, 0))[n == "pushes"] for k, (u, n, _) in p.slicers.items()}
    dp = (sum(fires[u] * e for u, (_, e) in p.units.items())
          + sum(loads[k] * e for k, (_, e) in p.links.items())
          + sum(pops[k] * e for k, (_, _, e) in p.slicers.items()))  # fmt: skip
    beats = strm = xbar = 0.0
    requests = reads = writes = 0
    for name, (write, channels, e_beat) in p.movers.items():
        r, g = c.movers.get(name, (0, 0))
        b, e = mover_beats(channels, e_beat, p.narrow.get(name, {}), c.lanes.get(name), r)
        # NB (D210): a refusal costs the mover's r of a beat in the streamers, r_xbar of an access
        paid = (g + p.r_movers.get(name, p.r_strm) * (r - g)) / r if r else 0.0
        beats += b
        strm += e * paid
        requests += r
        xbar += (g + p.r_xbar * (r - g)) * (p.e_xwo_pj if write else p.e_xro_pj)
        if write:
            writes += g
        else:
            reads += g
    # A copy's beats: a read or a write on every bank of the superbank, no crossbar access (the
    # DMA's own port), and the engine's burst on each read beat
    cr, cw = c.copies
    reads += cr * p.superbank_banks
    writes += cw * p.superbank_banks
    # The banks' other accesses are the DMA's L2 <-> L1 transfers: a beat a superbank's
    l2_rd, l2_wr = max(c.banks[0] - reads, 0), max(c.banks[1] - writes, 0)
    reads += l2_rd
    writes += l2_wr
    l2_beats = (l2_rd + l2_wr) / p.superbank_banks
    # Each control unit over its own group's busy cycles; a window counted before
    # the groups were kept apart prices every control unit over all of them
    if c.groups and p.group_bits:
        unknown = sorted(set(c.groups) - set(p.group_bits))
        if unknown:
            raise ValueError(f"groups {unknown} have counts and no price")
        ctrl = sum(p.group_bits[g] * n for g, n in c.groups.items())
    else:
        ctrl = p.ctrl_bits * c.busy
    floor = {k: p.floor.get(k, 0.0) * c.cycles for k in ("streamers", "crossbar", "dma")}
    parts = {
        "datapath": dp / 1000,
        "control": p.e_ctrl_pj * ctrl / 1000,
        "streamers": (strm + floor["streamers"]) / 1000,
        "crossbar": (xbar + floor["crossbar"]) / 1000,
        "memory": (reads * p.e_rd_pj + writes * p.e_wr_pj) / 1000,
        "dma": (cr * p.e_dma_pj + l2_beats * p.e_l2_pj + floor["dma"])
        / 1000,  # a burst a read beat
    }
    assert tuple(parts) == PARTS
    return Energy(parts, sum(fires.values()) + sum(loads.values()) + sum(pops.values()), c.busy,
                  beats, requests, reads, writes)  # fmt: skip


def graph_counts(graph: Graph, est: Estimate) -> Counts:
    """The static estimate's counts in ``Counts``' form: a unit's firings (its fires over its
    span) and its pushes (its links' and packer's loads, a seeded unit's seed pops), each group's
    cycles (whatever the schedule), per port's
    streamer its words as requests and grants (none refused), the copies' bursts as their beats,
    one read and one write each, the banks' accesses with the memory plan's transfers
    (``Estimate.transfers``), the cycles ``total_cycles``. Priced at ``prices_of`` with the
    ports' streamers as movers, the parts are ``est.parts``' energies."""
    insts = instances(graph)
    out = Counts()
    for g in est.groups:
        if g.cost is None:
            continue
        out.busy += g.cycles
        out.groups[g.name] = g.cycles
        src, rings = _producers(graph, g.units), _rings(graph, g.units)
        pushes = {src(k): b.fires for k, b in g.cost.links.items()
                  if b.datapath not in ("FifoSlicer", REGISTER) and k not in rings}  # fmt: skip
        for k, b in g.cost.links.items():  # a seed pops once a job, its unit's results
            if b.datapath == "FifoSlicer" and k.split(".", 1)[1] == SEED:
                pushes.setdefault(k.split(".", 1)[0], b.fires)
            elif b.datapath == REGISTER and b.results is not None:
                pushes.setdefault(k.split(".", 1)[0], b.results)
        for u, b in g.cost.units.items():
            out.units[u] = (b.fires // insts[u].span, pushes.get(u, 0))
    for s in est.streamer_counts:
        out.movers[s.name] = (s.words, s.words)
    out.copies = (est.copy_bursts, est.copy_bursts)
    sb = est.superbank_banks or 0
    rd, wr = est.l1_accesses
    loads, stores = est.transfers
    out.banks = (rd + stores * sb, wr + loads * sb)
    out.cycles = est.total_cycles
    return out


def port_movers(est: Estimate) -> list[MoverSpec]:
    """The estimate's port streamers as movers (a shared mover's users each at its own channels),
    as ``graph_counts`` names them."""
    return [MoverSpec(s.name, s.write, s.depth, s.loops, s.channels) for s in est.streamer_counts]
