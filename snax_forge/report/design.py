"""The design report, ``design.md``: what was built, before any cycle is counted.

``build_design`` reads the design point, its recipe, the cluster as a run names it
(run/cluster.py) and its regions (run/regions.py); SNAX-GVSoC is not run. A flow from a bound
graph has no recipe: the header names the graph and takes the kernel from the run's functional
check. ``render_design`` writes the sections: header (kernel, recipe, symbols, platform, memory
plan), components, accelerators (per streamer set its groups, movers, channels and CSRs, then
per unit its BRM, params, latency and target II), streamers (one per mover: dtype, num_slc,
num_ch, d_out, d_in, FIFO depth, loops), memories (each layout with its padding), estimate
(``estimate_table``: per group its cycles, expected BUSY_COUNTER and cost, then the cost by part;
CONTRACTS, "Estimate" and "Cost model") and notes (the design notes, then movers whose
containers share banks, and containers the DMA moves as padded beats).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from snax_forge.char import DEFAULT_TECH
from snax_forge.design.check import IN_SERIES
from snax_forge.estimate.cost import FIXED, L1_LABEL, PARTS, caveat, dec3, heading, shares, sig3
from snax_forge.lower.layout import Layout, round_up
from snax_forge.run import Cluster, Region, padding_of, regions_of

from .markdown import grouped, kib, kv, pct, span_text, spans, table
from .record import Record


@dataclass
class Header(Record):
    kernel: str
    recipe: str
    params: dict[str, Any]
    symbols: dict[str, Any]
    platform: str
    platform_base: str | None
    platform_changes: dict[str, Any]
    passes: dict[str, str]
    pins: dict[str, Any]
    graph_from: str = ""  # a flow from a bound graph: the graph, in place of a recipe


@dataclass
class ComponentRow(Record):
    name: str
    kind: str
    detail: str


@dataclass
class AccelRow(Record):
    instance: str
    kind: str
    brm: str | None
    implementation: str | None
    params: dict[str, Any]
    latency: int
    target_ii: int
    ports: list[str]
    group: str | None = None


@dataclass
class SetRow(Record):
    """One accelerator, its streamer set: its groups, its streamer's movers, channels and
    temporal dims, its CSRs first to last and each group's own CSRs, first to last."""

    name: str
    groups: list[str]
    movers: int
    channels: int
    temporal_dims: list[int]
    first: int
    last: int
    group_csrs: dict[str, list[int]] = field(default_factory=dict)  # [first, last] per group
    shared: bool = False  # its groups share its movers (share_ports)


@dataclass
class StreamerRow(Record):
    name: str
    instance: str | None
    port: str | None
    direction: str
    dtype: str
    num_slc: int
    num_ch: int
    fifo_depth: int
    temporal_dims: int
    container: str | None
    d_out: int = 1  # a packed output's results per word
    d_in: int = 1  # a sliced input's pops per word


@dataclass
class RegionRow(Record):
    name: str
    base: int
    end: int  # the extent the memory checks use, padding included
    bytes: int
    share: float
    banks: str  # columns touched, as spans ("0–15")
    rows: str
    data_end: int  # the padded block's end
    pad_elements: int  # a tail's pads
    beat_pad_bytes: int  # up to a whole DMA beat

    @property
    def padding(self) -> str:
        parts = [f"{self.pad_elements} pad element{'s' if self.pad_elements != 1 else ''}"
                 if self.pad_elements else "",
                 f"{self.beat_pad_bytes} B to a whole beat" if self.beat_pad_bytes else ""]  # fmt: skip
        return ", ".join(p for p in parts if p) or "none"


@dataclass
class MemoryTable(Record):
    mem: str
    columns: int
    rows: int
    word_bytes: int
    size_bytes: int
    used_bytes: int
    regions: list[RegionRow] = field(default_factory=list)


@dataclass
class EstimateRow(Record):
    group: str
    cycles: int
    bottleneck: int
    ramp: int
    stall: int
    counter: int
    area_um2: float | None = None
    energy_nj: float | None = None


@dataclass
class CostRow(Record):
    """One unit, buffer link or control unit of the cost; ``found`` None for a block
    the table does not hold; ``e_fire_pj`` None for a control unit (its comb area equal to its
    flops', its comb energy negligible: a placeholder)."""

    group: str
    block: str
    datapath: str | None
    found: str | None
    fires: int | None
    bits: int
    comb_um2: float | None
    flops_um2: float
    e_fire_pj: float | None
    energy_nj: float


@dataclass
class L1Row(Record):
    """One accelerator's words in L1: through the crossbar and the banks."""

    accelerator: str
    words: int
    bits: int
    energy_nj: float
    reads: int = 0
    writes: int = 0
    xbar_nj: float = 0.0
    banks_nj: float = 0.0


@dataclass
class StreamerCostRow(Record):
    """One port's streamer priced; ``extrapolated`` the axes off the grid."""

    accelerator: str
    streamer: str
    direction: str
    depth: int
    loops: int
    channels: int
    beats: int
    area_um2: float
    e_beat_pj: float
    energy_nj: float
    extrapolated: list[str] = field(default_factory=list)


@dataclass
class PartRow(Record):
    """One part of the design's cost and its share of the totals; None where not
    costed."""

    part: str
    area_um2: float | None
    energy_nj: float | None
    area_share: float | None
    energy_share: float | None


@dataclass
class EstimateTable(Record):
    groups: list[EstimateRow]
    accelerator_cycles: int
    not_mapped: int
    l1_footprint: int
    l1_size: int | None
    tech: str | None = None
    char_source: dict[str, str] = field(default_factory=dict)
    area_um2: float | None = None
    energy_nj: float | None = None
    missing: list[str] = field(default_factory=list)
    cost: list[CostRow] = field(default_factory=list)
    bank_notes: list[str] = field(default_factory=list)  # a group's bank bound over its cycles
    unmapped_cycles: int = 0  # unmapped_iterations at UNMAPPED_CYCLES_PER_ITERATION
    unmapped_iterations: int = 0  # over every map, spatial ones included
    total_cycles: int = 0  # accelerator_cycles + unmapped_cycles + copy_cycles
    copies: list[str] = field(default_factory=list)  # each copy: its name, bursts and cycles
    copy_cycles: int = 0  # the copies' cycles at the DMA's measured rate
    l1: list[L1Row] = field(default_factory=list)  # per accelerator, its words in L1
    streamers: int = 1  # the streamer sets, one per accelerator
    csrs: int | None = None  # every CSR of the entry; None without a platform
    parts: list[PartRow] = field(default_factory=list)  # the cost by part, the fixed ones last
    area_design_um2: float | None = None  # the area without the banks, DMA and fixed parts
    leakage: dict[str, float] | None = None  # with --leakage: power, cycles, clock_ns, energy
    whole_nj: float | None = None  # the whole cluster at the platform's clock
    clock_ns: float | None = None  # the clock energy is stated at
    streamer_cost: list[StreamerCostRow] = field(default_factory=list)
    xbar: dict[str, Any] | None = None  # its inputs, banks, accesses, area and energy
    memory: dict[str, Any] | None = None  # its banks, shape, reads, writes, area and energy
    schedule: str = "serial"  # the design point's: pipelined, the longest path
    not_costed: list[str] = field(default_factory=list)
    extrapolated: list[str] = field(default_factory=list)


@dataclass
class DesignReport(Record):
    name: str
    header: Header | None
    components: list[ComponentRow]
    accelerators: list[AccelRow]
    streamers: list[StreamerRow]
    memories: list[MemoryTable]
    notes: list[str]
    groups: int = 1  # the accelerator's; with more than one, the accelerators' table names each's
    estimate: EstimateTable | None = None
    sets: list[SetRow] = field(default_factory=list)  # per accelerator (streamer set)


# =============================================================================
# Building
# =============================================================================


def _words(lay: Layout, base: int, word: int) -> np.ndarray:
    """The word index from ``base`` of every element of a layout (several narrow elements
    share a word)."""
    idx = np.indices(lay.shape).reshape(len(lay.shape), -1).T
    return (lay.address(idx) - base) // word


def _memory_tables(cluster: Cluster, regions: list[Region], point: Any) -> list[MemoryTable]:
    """L1 as banks by rows, L2 as the words of a beat by beats; the run's regions."""
    word = cluster.bank_bytes
    l2 = point.platform.l2
    geo = {
        "l1": (cluster.l1_base, cluster.banks, cluster.l1_size // (word * cluster.banks)),
        "l2": (l2.base_addr, l2.beat_bits // 8 // word, l2.size_bytes // (l2.beat_bits // 8)),
    }
    out = []
    for mem, (base, columns, rows) in geo.items():
        size = columns * rows * word
        region_rows = []
        for region in regions:
            if region.memory != mem:
                continue
            name, lay = region.container, region.layout
            w = _words(lay, base, word)
            n = int(w.size) * region.itemsize
            lo, _ = lay.extent(region.itemsize)
            pad = padding_of(point, region, cluster.dma_beat_bytes)
            beat_pad = pad.beat_pad[1] - pad.beat_pad[0] if pad.beat_pad else 0
            region_rows.append(RegionRow(name, lo, pad.end, n, n / size,
                                     spans(sorted({int(x) % columns for x in w})),
                                     span_text([int(w.min()) // columns, int(w.max()) // columns]),
                                     pad.data_end, len(pad.pads), beat_pad))  # fmt: skip
        region_rows.sort(key=lambda r: r.base)
        out.append(MemoryTable(mem, columns, rows, word, size, sum(r.bytes for r in region_rows),
                               region_rows))  # fmt: skip
    return out


def _notes(cluster: Cluster, regions: list[Region], point: Any,
           streamers: list[StreamerRow]) -> list[str]:  # fmt: skip
    """Address facts about the movers of the accelerator (module doc), the bank notes over the
    streamers of one group only: an accelerator's groups run one after the other."""
    word, banks = cluster.bank_bytes, cluster.banks
    group_of = cluster.accelerator.unit_of_mover
    row_bytes = word * banks
    l1 = {r.container: r.layout for r in regions if r.memory == "l1"}
    elem = {r.container: r.itemsize for r in regions if r.memory == "l1"}
    lays = {s.container: l1[s.container] for s in streamers if s.container in l1}
    ss = [s for s in streamers if s.container in lays]
    notes = []
    for i, a in enumerate(ss):
        for b in ss[i + 1 :]:
            if group_of(a.name) != group_of(b.name):
                continue  # two groups never stream at once
            la, lb = lays[a.container], lays[b.container]  # type: ignore[index]

            def first_banks(lay: Layout, num_ch: int) -> list[int]:
                """The banks of a mover's first beat: its first ``num_ch`` words (several
                narrow elements share one)."""
                w = list(dict.fromkeys(int(x) for x in _words(lay, cluster.l1_base, word)))
                return sorted({x % banks for x in w[:num_ch]})

            both = sorted(set(first_banks(la, a.num_ch)) & set(first_banks(lb, b.num_ch)))
            if replace(la, base=0) == replace(lb, base=0) and (lb.base - la.base) % row_bytes == 0:
                notes.append(
                    f"{a.name} and {b.name}: {a.container} and {b.container} lie "
                    f"{abs(lb.base - la.base)} B apart, a whole number of {row_bytes}-byte bank "
                    f"rows, so {a.container}[i] and {b.container}[i] are in the same bank for every i."
                )
            elif both:
                notes.append(f"{a.name} ({a.container}) and {b.name} ({b.container}) start in "
                             f"the same banks, {spans(both)}.")  # fmt: skip
    if not notes and ss:
        several = len(cluster.accelerator.units) > 1
        notes.append(f"No two streamers of {'one group' if several else 'the accelerator'} start "
                     "in the same banks.")  # fmt: skip
    beat = point.platform.l2.beat_bits // 8
    l2 = {r.container for r in regions if r.memory == "l2"}
    for name, lay in l1.items():
        if name not in l2:
            continue
        size = int(np.prod(lay.shape)) * elem[name]
        if size % beat:
            moved = round_up(size, beat)
            base = lay.base
            notes.append(
                f"{name}: {size} B, moved by the DMA as {moved // beat} whole {beat}-byte "
                f"beat{'s' if moved > beat else ''}; bytes {base + size}–{base + moved} are "
                "kept free in L1 and L2."
            )
    return notes


def file_groups(file: dict[str, Any]) -> list[dict[str, Any]]:
    """accelerator.json's groups, accelerator by accelerator."""
    return [g for a in file["accelerators"] for g in a["groups"]]


def members(file: dict[str, Any], name: str) -> list[dict[str, Any]]:
    """The slot's accelerator.json units the run's unit ``name`` stands for: a linked group's
    units (SNAX-GVSoC's one component, named after the group), else the unit itself."""
    groups = file_groups(file)
    for g in groups:
        if g["name"] == name and len(g["units"]) > 1:
            return list(g["units"])
    return [next(u for g in groups for u in g["units"] if u["name"] == name)]


def unit_view(file: dict[str, Any], instance: str) -> tuple[str, str, int, int]:
    """The kind, the control, the latency and the II of ``instance`` in the slot's
    accelerator.json: its unit's datapath under the nest controller, or a linked group's
    datapaths in chain order, each link a wire or a buffer of its depth, under the group's
    control unit (the latency the chain's); a group of several chains each chain so,
    joined by `‖`, the latency the longest chain's."""
    units = members(file, instance)
    if len(units) == 1:
        (u,) = units
        return u["datapath"], "nest controller", u["timing"]["latency"], u["timing"]["ii"]
    (g,) = (g for g in file_groups(file) if g["name"] == instance)
    by_name = {u["name"]: u for u in units}
    nxt = {k["from"].split(".")[0]: k for k in g["links"]}
    fed = {k["to"].split(".")[0] for k in g["links"]}
    kinds, latency = [], 0
    for head in (u["name"] for u in units if u["name"] not in fed):
        kind, at, lat = by_name[head]["datapath"], head, by_name[head]["timing"]["latency"]
        while at in nxt:
            link = nxt[at]
            at = link["to"].split(".")[0]
            kind += f" → {by_name[at]['datapath']}" if not link["depth"] else (
                f" →[{link['depth']}] {by_name[at]['datapath']}")  # fmt: skip
            lat += by_name[at]["timing"]["latency"]
        kinds.append(kind)
        latency = max(latency, lat)
    return " ‖ ".join(kinds), "group control unit", latency, 1


def build_design(
    name: str,
    cluster: Cluster,
    point: Any,
    recipe: Any = None,
    kernel: str = "",
    elf_symbols: dict[str, Any] | None = None,
    tech: str | None = DEFAULT_TECH,
    leakage: bool = False,
) -> DesignReport:
    """The design report of a flow (``point`` its DesignPoint, ``recipe`` its recipe, or for a
    flow from a bound graph its ``kernel``; ``elf_symbols`` its run.json's; ``tech`` the
    estimate's technology, None for no cost; ``leakage`` the parts' leakage beside the cost)."""
    from snax_forge.design import note_text, run_checks, run_notes
    from snax_forge.design.streamers import accelerated, streamer_name

    regions = regions_of(point, elf_symbols)
    design = point.design()
    run_checks(design)  # resolves the instances (BRM, implementation, params)
    instances = dict(design.instances)
    design_notes = [note_text(n).replace("\n    fix: ", " Fix: ") for n in run_notes(design)]
    header = Header(
        kernel=recipe.kernel if recipe is not None else kernel or point.graph.name,
        recipe=recipe.name if recipe is not None else point.name,
        params=dict(recipe.params) if recipe is not None else {},
        symbols=point.graph.bound_symbols,
        platform=point.platform.name,
        platform_base=point.platform.base,
        platform_changes=dict(point.platform.changes),
        passes=dict(point.memory.passes),
        pins=dict(point.memory.changes),
        graph_from="" if recipe is not None else point.graph_from,
    )
    containers: dict[str, str] = {}
    for n in accelerated(point.graph):
        for side in (n.inputs, n.outputs):
            for port, m in side.items():
                containers[streamer_name(n.attrs["instance"], port)] = m.data

    a = cluster.accelerator
    several = len(a.units) > 1
    views = {u.name: unit_view(a.description, u.name) for u in a.units}
    components = [ComponentRow(u.name, "accelerator",
                               f"{views[u.name][0]} on core{a.core}, {views[u.name][1]}, slot "
                               f"{a.slot}" + (f", group {u.group} of {a.name}" if several else ""))
                  for u in a.units]  # fmt: skip
    components += [ComponentRow(m.name, "streamer", f"{'writer' if m.write else 'reader'} "
                                f"{m.gvsoc}, num_ch {m.lanes}, FIFO depth {m.fifo_depth}")
                   for m in a.movers]  # fmt: skip
    components.append(ComponentRow("dma", "dma", f"the iDMA on core{cluster.dma_core}"))
    components += [ComponentRow(c, "core", "the accelerator's" if i == a.core
                                else "the DMA's" if i == cluster.dma_core else "")
                   for i, c in enumerate(cluster.cores)]  # fmt: skip

    accels = []
    for u in a.units:
        for m in members(a.description, u.name):  # a linked group: a row per unit, in chain order
            inst = instances.get(m["name"])
            accels.append(AccelRow(m["name"], m["datapath"], inst.brm.name if inst else None,
                                   inst.implementation if inst else None,
                                   dict(inst.params) if inst else {}, m["timing"]["latency"],
                                   m["timing"]["ii"],
                                   [f"{x.port} ← {x.name}" for x in a.movers
                                    if (m["name"] in x.user_units if x.users
                                        else point.streamers[x.name].instance == m["name"])],
                                   u.group))  # fmt: skip
    streamers = []
    for m in a.movers:
        if m.users:  # a shared mover: its first user's dtype, no one port or container
            ref = point.streamers[m.users[0]]
            streamers.append(StreamerRow(m.name, None, m.port, "write" if m.write else "read",
                                         ref.dtype, ref.num_slc, m.lanes, m.fifo_depth,
                                         m.temporal_dim, None, ref.d_out, ref.d_in))  # fmt: skip
            continue
        ref = point.streamers[m.name]
        streamers.append(StreamerRow(m.name, ref.instance, m.port, "write" if m.write else "read",
                                     ref.dtype, ref.num_slc, m.lanes, m.fifo_depth,
                                     ref.temporal_dims, containers.get(m.name), ref.d_out,
                                     ref.d_in))  # fmt: skip
    sets = []
    for acc_name, groups in a.accelerators():
        movers = [m for m in a.movers if m.set == acc_name]
        first, last = a.window(acc_name)
        sets.append(SetRow(acc_name, groups, len(movers), sum(m.lanes for m in movers),
                           [m.temporal_dim for m in movers], first, last,
                           {u.group: [u.start, u.counter] for u in a.units if u.group in groups},
                           any(m.users for m in movers)))  # fmt: skip
    return DesignReport(name, header, components, accels, streamers,
                        _memory_tables(cluster, regions, point),
                        design_notes + _notes(cluster, regions, point, streamers), len(a.units),
                        estimate_table(point, tech, leakage), sets)  # fmt: skip


def estimate_table(point: Any, tech: str | None = DEFAULT_TECH,
                   leakage: bool = False) -> EstimateTable:  # fmt: skip
    """The design point's ideal estimate as the report shows it, costed on ``tech``."""
    from snax_forge.estimate import estimate

    e = estimate(point.graph, point.platform, tech, point.schedule)
    rows = [EstimateRow(g.name, g.cycles, g.bottleneck, g.ramp, g.stall, g.counter,
                        g.cost.area if g.cost else None, g.cost.energy if g.cost else None)
            for g in e.groups]  # fmt: skip
    cost = []
    for g in e.groups:
        if g.cost is None:
            continue
        for k, b in (*g.cost.units.items(), *g.cost.links.items()):
            cost.append(CostRow(g.name, k, b.datapath, b.found, b.fires, g.bits.get(k, 0),
                                b.comb_um2, b.flops_um2, b.e_fire_pj, b.task_nj))  # fmt: skip
        c = g.cost
        cost.append(CostRow(g.name, "ctrl", "group control unit", None, None, c.ctrl_bits,
                            c.ctrl_comb_um2, c.ctrl_flops_um2, None, c.ctrl_nj))  # fmt: skip
    notes = [g.bank_bound_note for g in e.groups if g.bank_bound_note]
    notes += [e.overlap_note] if e.overlap_note else []
    got = {**e.parts, **(e.fixed or {})} if e.parts else {}
    share = shares(got) if got else {}
    parts = [PartRow(k, got[k].area_um2, got[k].energy_nj, *share[k])
             for k in (*PARTS, *FIXED) if k in got]  # fmt: skip
    return EstimateTable(rows, e.accelerator_cycles, e.not_mapped, e.l1_footprint, e.l1_size,
                         e.tech, dict(e.char_source or {}), e.area, e.dynamic, e.missing, cost,
                         notes, unmapped_cycles=e.unmapped_cycles,
                         unmapped_iterations=e.unmapped_iterations,
                         total_cycles=e.total_cycles, schedule=e.schedule,
                         copies=[f"{x.name}, {x.bursts} bursts by {x.by}" for x in e.copies],
                         copy_cycles=e.copy_cycles,
                         l1=[L1Row(a, x.words, x.bits, x.energy_nj, x.reads, x.writes, x.xbar_nj,
                                   x.banks_nj) for a, x in e.l1.items()],
                         streamers=e.streamers, csrs=e.csrs, parts=parts,
                         area_design_um2=e.area_design,
                         leakage=e.leakage if leakage else None,
                         whole_nj=e.energy, clock_ns=None if e.clock is None else e.clock.ns,
                         streamer_cost=[StreamerCostRow(
                             c.counts.accelerator, c.counts.name,
                             "write" if c.counts.write else "read", c.counts.depth,
                             c.counts.loops, c.counts.channels, c.counts.beats, c.area_um2,
                             c.e_beat_pj, c.energy_nj, list(c.extrapolated))
                             for c in e.streamer_costs],
                         xbar=None if e.xbar is None else e.xbar.to_dict(),
                         memory=None if e.memory is None else e.memory.to_dict(),
                         not_costed=e.not_costed, extrapolated=e.extrapolated)  # fmt: skip


# =============================================================================
# Rendering
# =============================================================================


def render_design(r: DesignReport) -> str:
    """``design.md``: the report as Markdown, one section per part."""
    out = [f"# Design report: {r.name}", ""]
    if r.header is not None:
        h = r.header
        base = f", base {h.platform_base}" if h.platform_base else ""
        out += table(
            ["", ""],
            [
                ["Kernel", h.kernel],
                ["Graph", h.graph_from]
                if h.graph_from
                else ["Recipe", f"{h.recipe} ({kv(h.params)})"],
                ["Symbols", kv(h.symbols)],
                ["Platform", f"{h.platform}{base}; changes: {kv(h.platform_changes)}"],
                ["Memory plan", f"{kv(h.passes)}; pins: {kv(h.pins)}"],
            ],
        )
        out.append("")
    out += ["## Cluster", ""]
    out += table(
        ["Component", "Kind", "Details"], [[c.name, c.kind, c.detail] for c in r.components]
    )
    out += ["", "## Accelerators", ""]
    out += render_sets(r.sets)
    out += ["", "### Units", ""]
    out += grouped(r.groups, 1, table(
        [
            "Instance",
            "Kind",
            "BRM",
            "Implementation",
            "Params",
            "Latency",
            "Target II",
            "Ports",
        ],
        [
            [
                a.instance,
                a.kind,
                a.brm,
                a.implementation,
                kv(a.params),
                a.latency,
                a.target_ii,
                "; ".join(a.ports),
            ]
            for a in r.accelerators
        ],
        {5, 6},
    ), [a.group for a in r.accelerators])  # fmt: skip
    out += ["", "## Streamers", ""]
    out += table(
        [
            "Streamer",
            "Serves",
            "Direction",
            "dtype",
            "num_slc",
            "num_ch",
            "d_out",
            "d_in",
            "FIFO depth",
            "Temporal loops",
            "Container",
        ],
        [
            [
                s.name,
                f"{s.instance}.{s.port}" if s.instance else None,
                s.direction,
                s.dtype,
                s.num_slc,
                s.num_ch,
                s.d_out,
                s.d_in,
                s.fifo_depth,
                s.temporal_dims,
                s.container,
            ]
            for s in r.streamers
        ],
        {4, 5, 6, 7, 8, 9},
    )
    for m in r.memories:
        if m.mem == "l1":
            title = f"{m.columns} banks × {m.rows} rows of {m.word_bytes}-byte words"
        else:
            title = f"{m.columns * m.rows} words, as {m.rows} beats of {m.columns} words"
        out += ["", f"## {m.mem.upper()}: {title}, {kib(m.size_bytes)}", ""]
        if not m.regions:
            out.append("No region lives here.")
            continue
        out += table(
            [
                "Region",
                "Base",
                "End",
                "Bytes",
                "Share",
                "Padding",
                "Banks" if m.mem == "l1" else "Words",
                "Rows" if m.mem == "l1" else "Beats",
            ],
            [
                [x.name, x.base, x.end, x.bytes, pct(x.share), x.padding, x.banks, x.rows]
                for x in m.regions
            ],
            {1, 2, 3, 4},
        )
        out += [
            "",
            f"Used: {m.used_bytes} of {m.size_bytes} bytes ({pct(m.used_bytes / m.size_bytes)}).",
        ]
    if r.estimate is not None:
        out += ["", "## Estimate", ""]
        out += render_estimate(r.estimate)
    out += ["", "## Notes", ""]
    out += [f"- {n}" for n in r.notes] or ["- None."]
    return "\n".join(out) + "\n"


def cycles_line(e: EstimateTable) -> str:
    """The Estimate's cycles: the accelerator's, the unmapped work's at one cycle per
    iteration (an assumption; left out at 0), the copies' at the DMA's measured rate (left out
    without one), the total."""
    from snax_forge.estimate import DMA_CYCLES_PER_BURST
    from snax_forge.estimate import UNMAPPED_CYCLES_PER_ITERATION as PER

    unmapped = ""
    if e.unmapped_cycles:
        each = f"{PER} cycle{'' if PER == 1 else 's'} each"
        unmapped = (f" Unmapped: {e.unmapped_cycles} cycles ({e.unmapped_iterations} iterations at "
                    f"{each}, an assumption).")  # fmt: skip
    how = "" if e.schedule in IN_SERIES else f" ({e.schedule}: the longest path through the runs)"
    copies = ""
    if e.copies:
        rate = f"{DMA_CYCLES_PER_BURST:.2f}"
        copies = (f" Copies: {e.copy_cycles} cycles ({'; '.join(e.copies)}; {rate} cycles a "
                  "burst, the DMA's rate on the RTL).")  # fmt: skip
    return (
        f"Accelerator cycles: {e.accelerator_cycles}{how}.{unmapped}{copies} "
        f"Total: {e.total_cycles}."
    )


def render_sets(rows: list[SetRow]) -> list[str]:
    """The accelerators, one streamer set each."""
    out = table(
        ["Accelerator", "Groups", "Movers", "Channels", "Temporal dims", "CSRs", "Groups' CSRs"],
        [[x.name, ", ".join(x.groups), x.movers, x.channels,
          ", ".join(map(str, x.temporal_dims)), f"{x.first}–{x.last}",
          "; ".join(f"{g} {a}–{b}" for g, (a, b) in x.group_csrs.items())] for x in rows],
        {2, 3},
    )  # fmt: skip
    out += ["", ("Each accelerator is one streamer set: its streamer's CSRs first, then its own, "
                 "packed from 960; its movers are its groups' outer ports, readers "
                 "first.")]  # fmt: skip
    shared = [x.name for x in rows if x.shared]
    if shared:
        out += ["", (f"{', '.join(shared)} {'shares' if len(shared) == 1 else 'share'} its movers "
                     "among its groups (share_ports): per role the k-th widest port of each "
                     "group on mover k, a narrower one on its first channels; a port mux picks the "
                     "group by PORT_MUX_SEL, which the program writes before each start. The mux "
                     "costs nothing here.")]  # fmt: skip
    return out


def render_estimate(e: EstimateTable) -> list[str]:
    """The estimate section: per group its cycles, then the accelerator's."""
    out = [("The ideal estimate: the group rule on ideal streams, with no bank conflicts, "
            "streamer fill, DMA or core control. The expected BUSY_COUNTER, the cycles plus the "
            "streamers' fill (3, or 2 for a group with one outer input), is a guide, not a check: "
            "a run's BUSY_COUNTER counts from its group's START until busy drops, so it includes bank "
            "conflicts and is shortened by the streamers' head start; its window is longer."),
           ""]  # fmt: skip
    costed = e.tech is not None
    cols = ["Group", "Cycles", "Bottleneck", "Ramp", "Stall", "Expected BUSY_COUNTER"]
    cols += ["Area (µm²)", "Energy (nJ)"] if costed else []
    out += table(cols, [[g.group, g.cycles, g.bottleneck, g.ramp, g.stall, g.counter]
                        + ([sig3(g.area_um2), dec3(g.energy_nj)] if costed else [])
                        for g in e.groups], set(range(1, len(cols))))  # fmt: skip
    l1 = f"{e.l1_footprint} bytes"
    if e.l1_size is not None:
        l1 += f" of {e.l1_size} ({pct(e.l1_footprint / e.l1_size)})"
    out += ["", f"{cycles_line(e)} L1 footprint: {l1}."]
    if e.bank_notes:  # the bank bound over the ideal cycles, a line per group
        out += ["", ("Bank bound: L1's single-port banks serve one word each per cycle, so these "
                     "groups' streams take more cycles of L1 time than the ideal cycles (a bound "
                     "on the streams, not on the BUSY_COUNTER):"), ""]  # fmt: skip
        out += [f"- {n}." for n in e.bank_notes]
    if costed:
        out += ["", *render_cost(e)]
    return out


def render_cost(e: EstimateTable) -> list[str]:
    """The cost subsection: how each block is costed, each port's streamer, each
    accelerator's words in L1, then the cost by part with its shares and the totals; an area
    to 3 significant figures, an energy to 3 decimals."""
    src = e.char_source.get("snax_forge_experiments", "")[:7]
    out = [f"### {heading(e.tech)}", "", caveat(), "",
           (f"The block cost model on `snax_forge/char/{e.tech}.json` (snax-forge-experiments "
            f"{src}), per run of the accelerator: a unit or buffer link pays its comb energy per "
            "fire, from the table as measured, copied (lanes × the lanes-1 point) or "
            "interpolated, and its register bits at e_load in the cycles it fires (clock-gated, a "
            "flop that holds costs nothing); a control unit its bits × e_ctrl every cycle, its "
            "area its flops' and an equal comb area (a rough estimate). HWCOST on "
            f"`snax_forge/char/{e.tech}/`: each port's streamer its area and its beats × its "
            "energy per beat at its FIFO depth, loops and channels; the crossbar its area and "
            "every word through it × its energy per access at its inputs and banks; the L1 banks "
            "their area and their reads and writes × a bank's energy per read and write (a "
            "link's container is not in L1, the DMA's traffic not counted)."),
           ""]  # fmt: skip
    out += table(["Group", "Block", "Datapath", "Found", "Fires", "Bits", "Comb (µm²)",
                  "Flops (µm²)", "e_fire (pJ)", "Energy (nJ)"],
                 [[c.group, c.block, c.datapath,
                   c.found or ("not characterized" if c.block != "ctrl" else None), c.fires,
                   c.bits, sig3(c.comb_um2), sig3(c.flops_um2), dec3(c.e_fire_pj),
                   dec3(c.energy_nj)] for c in e.cost],
                 {4, 5, 6, 7, 8, 9})  # fmt: skip
    if e.streamer_cost:
        out += ["", *table(["Accelerator", "Streamer", "Direction", "FIFO depth", "Loops",
                            "Channels", "Beats", "Area (µm²)", "e_beat (pJ)", "Energy (nJ)"],
                           [[x.accelerator, x.streamer + (" (extrapolated)" if x.extrapolated
                                                          else ""),
                             x.direction, x.depth, x.loops, x.channels, x.beats,
                             sig3(x.area_um2), dec3(x.e_beat_pj), dec3(x.energy_nj)]
                            for x in e.streamer_cost], {3, 4, 5, 6, 7, 8, 9})]  # fmt: skip
    if e.l1:
        out += ["", *table(["Accelerator", "Block", "Reads", "Writes", "Crossbar (nJ)",
                            "Banks (nJ)", "Energy (nJ)"],
                           [[x.accelerator, L1_LABEL, x.reads, x.writes, dec3(x.xbar_nj),
                             dec3(x.banks_nj), dec3(x.energy_nj)] for x in e.l1],
                           {2, 3, 4, 5, 6})]  # fmt: skip
    if e.parts:
        out += ["", "Cost by part:", "", *table(
            ["Part", "Area (µm²)", "Area share", "Energy (nJ)", "Energy share"],
            [[p.part, sig3(p.area_um2) or "not costed", _share(p.area_share),
              dec3(p.energy_nj) or ("area only" if p.part in FIXED else "not costed"),
              _share(p.energy_share)] for p in e.parts]
            + [["total", sig3(e.area_um2), None, dec3(e.energy_nj), None],
               ["the design alone (datapath, control, streamers, crossbar)",
                sig3(e.area_design_um2), None, None, None]],
            {1, 2, 3, 4})]  # fmt: skip
    if e.leakage is not None:
        lk = e.leakage
        out += ["", (f"Leakage over {lk['cycles']} cycles at {lk['clock_ns']:g} ns: the six parts "
                     f"leak {sig3(lk['power'], ' µW')}, {dec3(lk['energy'], ' nJ')}, the core and "
                     f"the rest {sig3(lk['fixed_power'], ' µW')}, "
                     f"{dec3(lk['fixed_energy'], ' nJ')}"
                     + ("" if lk.get("corrected", True) else
                        "; no correction for this clock in the tables (the 10 ns cells)")
                     + ".")]  # fmt: skip
    x, m = e.xbar, e.memory
    if x is not None and m is not None:
        out += ["", (f"The crossbar: {x['inputs']} inputs on {x['banks']} banks, "
                     f"{x['reads']} reads at {dec3(x['e_ro'], ' pJ')} and {x['writes']} writes "
                     f"at {dec3(x['e_wo'], ' pJ')} (read-write {dec3(x['e_access'], ' pJ')}). "
                     "The L1: "
                     f"{m['banks']} banks of {m['depth']} × {m['width']} bits, {m['reads']} reads "
                     f"at {dec3(m['e_rd'], ' pJ')} and {m['writes']} writes at "
                     f"{dec3(m['e_wr'], ' pJ')}.")]  # fmt: skip
    out += ["", (f"Design on {e.tech}: about {sig3(e.area_um2, ' µm²')} "
                 f"({sig3(e.area_design_um2, ' µm²')} without the banks, the DMA and the "
                 "cluster's core and rest) and "
                 + (f"{dec3(e.whole_nj, ' nJ')} per run for the whole cluster at "
                    f"{e.clock_ns:g} ns ({dec3(e.energy_nj, ' nJ')} the six parts' dynamic energy)."
                    if e.whole_nj is not None and e.clock_ns is not None
                    else f"{dec3(e.energy_nj, ' nJ')} per run."))]  # fmt: skip
    if e.missing:
        out += ["", (f"Not characterized on {e.tech} (comb counted as 0, flops counted): "
                     f"{', '.join(e.missing)}; see the notes.")]  # fmt: skip
    if e.not_costed:
        out += ["", f"Not costed: {'; '.join(e.not_costed)}."]
    if e.extrapolated:
        out += ["", (f"Outside the tables' grid, extrapolated: {', '.join(e.extrapolated)}; see "
                     "the notes.")]  # fmt: skip
    out += ["", streamers_line(e.streamers, e.csrs)]
    return out


def _share(x: float | None) -> str | None:
    return None if x is None else f"{100 * x:.1f} %"


def streamers_line(streamers: int, csrs: int | None) -> str:
    """The streamer sets (one per accelerator) and the entry's CSRs, which are not costed."""
    n = f"{streamers} streamer set{'' if streamers == 1 else 's'}"
    c = (
        ""
        if csrs is None
        else f"; {csrs} CSRs, the streamers' and the accelerators' own, not costed"
    )
    return f"{n}, one per accelerator{c}."
