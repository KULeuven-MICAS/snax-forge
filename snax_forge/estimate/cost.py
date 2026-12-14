"""The cost of a design (CONTRACTS, "Cost model"): the block model of its groups, and its
streamers, crossbar and L1 banks.

``block_cost`` and ``group_cost`` price a group's units and buffer links (``Block``) and its
control unit from a technology's table; ``streamer_cost`` prices one port's streamer
(``StreamerCounts``; a shared mover once, on its first user), ``xbar_cost`` the TCDM crossbar
(its read-only and write-only inputs from ``xbar_kinds``; the factor form by default,
``form="crosspoint"`` the option), ``memory_cost`` the L1 banks, and ``l1_cost`` an
accelerator's words through the crossbar and the banks (``L1Cost``). ``PARTS`` are the six
parts a design's cost is shown in (the DMA a copy's bursts), ``FIXED`` the cluster's parts priced
in area only, ``shares`` each one's share of the totals; every block and part also carries its
leakage (µW), which ``leakage_nj`` turns into energy over cycles. The fields keep
full precision; what a reader sees is rounded by ``sig3`` (an area, 3 significant figures) and
``dec3`` (an energy, 3 decimal places) and headed by ``heading`` and ``CAVEAT``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import floor, log10
from typing import Any

from snax_forge.char import CTRL_COMB_PER_FLOP, Table, lookup
from snax_forge.char.tables import Costs, bank
from snax_forge.char.tables import streamer_cost as _streamer
from snax_forge.char.tables import xbar_cost as _xbar

CAVEAT = ("First-order: aimed at the large costs (about 30 % of synthesis there; small blocks "
          "can be much further off); the control unit's comb area (equal to its flops') is a "
          "rough estimate; the streamers are priced per beat, the crossbar per access and the DMA "
          "per burst of a copy; the core and the rest of the cluster are priced by their area, "
          "leakage and idle floor; the energy is the whole cluster's at the platform's clock.")  # fmt: skip


def caveat() -> str:
    """The line every shown cost carries (``CAVEAT``)."""
    return CAVEAT


L1_LABEL = "L1 accesses (crossbar and banks)"  # its row in every cost table
# The parts a design's cost is shown in, in order
PARTS = ("datapath", "control", "streamers", "crossbar", "memory", "dma")
# The cluster's parts every design pays, priced in area (and leakage) only, in order
FIXED = ("core", "rest")
# A held seed's and a drained output's registers, blocks of their own by <unit>.<name>
SEED_REGISTER = "seed_register"
DRAIN_REGISTER = "drain_register"


def leakage_nj(power_uw: float, cycles: int, clock_ns: float) -> float:
    """nJ leaked by ``power_uw`` over ``cycles`` at ``clock_ns`` (µW × ns = fJ)."""
    return power_uw * cycles * clock_ns * 1e-6


def heading(tech: str) -> str:
    """What a shown cost is headed with."""
    return f"Cost estimate (first-order) on {tech}"


def sig3(x: float | None, unit: str = "") -> str | None:
    """``x`` to 3 significant figures, thousands split by a space: 26.3, 63 200, 0.135, then
    ``unit`` (``" µm²"``); None stays None."""
    if x is None:
        return None
    r = float(f"{x:.3g}")
    if r == 0:
        return f"0{unit}"
    decimals = max(0, 2 - floor(log10(abs(r))))
    return f"{r:,.{decimals}f}".replace(",", " ") + unit


def dec3(x: float | None, unit: str = "") -> str | None:
    """An energy as shown: 3 decimal places in its unit, thousands split by a space (26.285,
    97.259, 0.135, 1 234.500), then ``unit`` (``" nJ"``); None stays None. Display precision
    only: the model is first-order (``CAVEAT``)."""
    if x is None:
        return None
    return f"{x:,.3f}".replace(",", " ") + unit


@dataclass(frozen=True)
class Block:
    """A unit or buffer link to cost: its catalogue datapath (None when the generator does not
    fill it), its params as the generator fills them (lanes and depth included), its fires, and
    how many times its inputs change per fire (more than 1 behind a wire from a fold)."""

    datapath: str | None
    params: Mapping[str, Any]
    fires: int
    switches: float = 1.0
    copies: int = 1  # identical copies firing in lockstep, each priced alike
    results: int | None = None  # a register's: its unit's results, which the run counts


@dataclass
class BlockCost:
    """One unit's or buffer link's cost (CONTRACTS, "Cost model"); areas µm², energies pJ,
    ``task_nj`` nJ."""

    datapath: str | None
    fires: int
    found: str | None
    comb_um2: float
    flops_um2: float
    e_fire_pj: float
    task_nj: float
    leak_uw: float = 0.0
    switches: float = 1.0
    results: int | None = None  # a register's (``Block``): its fires per result price a push

    @property
    def total_um2(self) -> float:
        return self.comb_um2 + self.flops_um2

    def to_dict(self) -> dict[str, Any]:
        return {"datapath": self.datapath, "fires": self.fires, "found": self.found,
                "area": {"comb": self.comb_um2, "flops": self.flops_um2, "total": self.total_um2},
                "energy": {"fire": self.e_fire_pj, "task": self.task_nj},
                "leak": self.leak_uw} | (
                    {"switches": self.switches} if self.switches != 1 else {}) | (
                    {"results": self.results} if self.results is not None else {})  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BlockCost:
        a, e = d["area"], d["energy"]
        return cls(d["datapath"], d["fires"], d["found"], a["comb"], a["flops"], e["fire"],
                   e["task"], d.get("leak", 0.0), d.get("switches", 1.0),
                   d.get("results"))  # fmt: skip


@dataclass
class GroupCost:
    """One group's cost: its units' and buffer links' (by container), its control unit's, and
    the totals of all three."""

    units: dict[str, BlockCost] = field(default_factory=dict)
    links: dict[str, BlockCost] = field(default_factory=dict)
    ctrl_bits: int = 0
    ctrl_flops_um2: float = 0.0
    ctrl_nj: float = 0.0
    ctrl_leak_uw: float = 0.0

    @property
    def ctrl_comb_um2(self) -> float:
        """The control unit's comb area: equal to its flops' (a placeholder)."""
        return CTRL_COMB_PER_FLOP * self.ctrl_flops_um2

    @property
    def ctrl_um2(self) -> float:
        """The control unit's area: its flops' and its comb's."""
        return self.ctrl_flops_um2 + self.ctrl_comb_um2

    @property
    def area(self) -> float:
        """µm²: units, buffer links and the control unit (flops and comb)."""
        return sum(b.total_um2 for b in (*self.units.values(), *self.links.values())) + (
            self.ctrl_um2)  # fmt: skip

    @property
    def energy(self) -> float:
        """nJ per run of the accelerator: units, buffer links and the control unit."""
        return sum(b.task_nj for b in (*self.units.values(), *self.links.values())) + (
            self.ctrl_nj)  # fmt: skip

    @property
    def leak_uw(self) -> float:
        """µW: units, buffer links and the control unit."""
        return sum(b.leak_uw for b in (*self.units.values(), *self.links.values())) + (
            self.ctrl_leak_uw)  # fmt: skip

    @property
    def missing(self) -> list[str]:
        """The units and links not characterized (``found`` None)."""
        return [k for k, b in (*self.units.items(), *self.links.items()) if b.found is None]

    def to_dict(self) -> dict[str, Any]:
        return {"units": {k: b.to_dict() for k, b in self.units.items()},
                "links": {k: b.to_dict() for k, b in self.links.items()},
                "ctrl": {"bits": self.ctrl_bits,
                         "area": {"flops": self.ctrl_flops_um2, "comb": self.ctrl_comb_um2,
                                  "total": self.ctrl_um2}, "energy": self.ctrl_nj,
                         "leak": self.ctrl_leak_uw},
                "area": self.area, "energy": self.energy, "leak": self.leak_uw}  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GroupCost:
        c = d["ctrl"]
        area = c["area"]["flops"] if isinstance(c["area"], dict) else c["area"]  # older: flops
        return cls({k: BlockCost.from_dict(b) for k, b in d["units"].items()},
                   {k: BlockCost.from_dict(b) for k, b in d["links"].items()}, c["bits"],
                   area, c["energy"], c.get("leak", 0.0))  # fmt: skip


@dataclass(frozen=True)
class StreamerCounts:
    """One port's streamer, what the tables price it by: its ``name`` (``<instance>_<port>``), its
    ``accelerator``, whether it writes, its FIFO ``depth``, ``loops`` and
    ``channels``, and the 64-bit ``words`` it moves in L1 in one run over its ``beats``. On a
    shared mover ``mover`` names it (``reader0``), ``mover_channels`` are its channels,
    which its area is priced at, and only its first user carries that area (``area``); the
    depth and loops are the mover's, the channels the port's, which its energy per beat is
    priced at."""

    name: str
    accelerator: str
    write: bool
    depth: int
    loops: int
    channels: int
    words: int
    beats: int
    mover: str | None = None
    mover_channels: int | None = None
    area: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = {"name": self.name, "accelerator": self.accelerator, "write": self.write,
             "depth": self.depth, "loops": self.loops, "channels": self.channels,
             "words": self.words, "beats": self.beats}  # fmt: skip
        if self.mover is not None:
            d |= {"mover": self.mover, "mover_channels": self.mover_channels, "area": self.area}
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StreamerCounts:
        return cls(d["name"], d["accelerator"], d["write"], d["depth"], d["loops"],
                   d["channels"], d["words"], d["beats"], d.get("mover"),
                   d.get("mover_channels"), d.get("area", True))  # fmt: skip


@dataclass(frozen=True)
class StreamerCost:
    """A port's streamer priced: its counts, its area (µm²), its energy per beat (pJ) and per
    run (nJ), and the axes its point lay outside the table's grid on."""

    counts: StreamerCounts
    area_um2: float
    e_beat_pj: float
    energy_nj: float
    extrapolated: tuple[str, ...] = ()
    leak_uw: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return self.counts.to_dict() | {"area": self.area_um2, "e_beat": self.e_beat_pj,
                                        "energy": self.energy_nj, "leak": self.leak_uw,
                                        "extrapolated": list(self.extrapolated)}  # fmt: skip


def streamer_cost(costs: Costs, c: StreamerCounts) -> StreamerCost:
    """A streamer's area and energy per run on ``costs`` (CONTRACTS, "Cost model"); on a shared
    mover its area at the mover's channels, on its first user only, its energy at the port's."""
    got = _streamer(costs, c.depth, c.loops, c.channels)
    area, leak = got.area_um2, got.leak_uw
    extrapolated = got.extrapolated
    if c.mover_channels is not None:
        mover = _streamer(costs, c.depth, c.loops, c.mover_channels)
        area, leak = (mover.area_um2, mover.leak_uw) if c.area else (0.0, 0.0)
        extrapolated = tuple(dict.fromkeys((*got.extrapolated, *mover.extrapolated)))
    return StreamerCost(c, area, got.energy_pj, c.beats * got.energy_pj / 1000, extrapolated,
                        leak)  # fmt: skip


@dataclass(frozen=True)
class XbarCost:
    """The TCDM crossbar priced: its ``inputs`` and ``banks``, the ``reads`` and ``writes`` it
    serves in one run (the streamers' words and the copies' accesses), its area (µm²), its
    energy per access of a read-write input and of a read-only and a write-only one (pJ) and
    per run (nJ), how many of its inputs only read or only write, and the ``form`` its area was
    priced in (CONTRACTS, "Cost model")."""

    inputs: int
    banks: int
    reads: int
    writes: int
    area_um2: float
    e_access_pj: float
    e_ro_pj: float
    e_wo_pj: float
    extrapolated: tuple[str, ...] = ()
    read_only: int = 0
    write_only: int = 0
    form: str = "factor"
    leak_uw: float = 0.0

    @property
    def accesses(self) -> int:
        return self.reads + self.writes

    @property
    def energy_nj(self) -> float:
        return (self.reads * self.e_ro_pj + self.writes * self.e_wo_pj) / 1000

    def to_dict(self) -> dict[str, Any]:
        return {"inputs": self.inputs, "banks": self.banks, "accesses": self.accesses,
                "reads": self.reads, "writes": self.writes, "area": self.area_um2,
                "e_access": self.e_access_pj, "e_ro": self.e_ro_pj, "e_wo": self.e_wo_pj,
                "energy": self.energy_nj, "extrapolated": list(self.extrapolated),
                "read_only": self.read_only, "write_only": self.write_only,
                "form": self.form, "leak": self.leak_uw}  # fmt: skip


def xbar_kinds(counts: list[StreamerCounts]) -> tuple[int, int]:
    """The crossbar inputs the streamers take that only read and only write (CONTRACTS, "Cost
    model"): a reader's channels and a writer's, a shared mover's counted once at its own channels
    on its first user, as check.py's ``crossbar_inputs`` counts them."""
    ro = wo = 0
    for c in counts:
        if c.mover is not None and not c.area:
            continue
        n = c.mover_channels if c.mover is not None else c.channels
        if c.write:
            wo += n
        else:
            ro += n
    return ro, wo


def xbar_cost(costs: Costs, inputs: int, banks: int, reads: int, writes: int, read_only: int = 0,
              write_only: int = 0, form: str = "factor") -> XbarCost:  # fmt: skip
    """The crossbar's area and energy per run on ``costs`` (CONTRACTS, "Cost model"): its area at
    its inputs, ``read_only`` and ``write_only`` of them priced as such in ``form``; its accesses at
    one price per bank count, a full crossbar's (inputs = banks), a read at a read-only input's
    and a write at a write-only input's."""
    area = _xbar(costs, inputs, banks, read_only, write_only, form)
    price = _xbar(costs, banks, banks)
    g_ro, g_wo = costs.kinds.energy_factors(banks)
    out = tuple(dict.fromkeys(area.extrapolated + price.extrapolated))
    return XbarCost(inputs, banks, reads, writes, area.area_um2, price.energy_pj,
                    price.energy_pj * (1 - g_ro), price.energy_pj * (1 - g_wo), out, read_only,
                    write_only, form, area.leak_uw)  # fmt: skip


@dataclass(frozen=True)
class MemoryCost:
    """The L1 banks priced: ``n`` banks of ``depth`` words of ``width`` bits, the words read and
    written in one run, the area of all banks (µm²), a bank's energy per read and write (pJ)
    and the run's (nJ); ``found`` False when the table has no such bank (all costs 0)."""

    n: int
    depth: int
    width: int
    reads: int
    writes: int
    area_um2: float
    e_rd_pj: float
    e_wr_pj: float
    found: bool = True
    leak_uw: float = 0.0

    @property
    def energy_nj(self) -> float:
        return (self.reads * self.e_rd_pj + self.writes * self.e_wr_pj) / 1000

    def to_dict(self) -> dict[str, Any]:
        return {"banks": self.n, "depth": self.depth, "width": self.width,
                "reads": self.reads, "writes": self.writes, "area": self.area_um2,
                "e_rd": self.e_rd_pj, "e_wr": self.e_wr_pj, "energy": self.energy_nj,
                "found": self.found, "leak": self.leak_uw}  # fmt: skip


def memory_cost(costs: Costs, n: int, depth: int, width: int, reads: int,
                writes: int) -> MemoryCost:  # fmt: skip
    """The banks' area and energy per run on ``costs`` (CONTRACTS, "Cost model"); a bank the table
    lacks is costed 0 and marked."""
    b = bank(costs, depth, width)
    if b is None:
        return MemoryCost(n, depth, width, reads, writes, 0.0, 0.0, 0.0, False)
    return MemoryCost(n, depth, width, reads, writes, n * b.area_um2, b.e_rd_pj, b.e_wr_pj, True,
                      n * b.leak_uw)  # fmt: skip


@dataclass
class L1Cost:
    """One accelerator's words in L1 (module doc): the 64-bit words its streamers read and
    write there, and their energy in nJ, the crossbar's per access and the banks' per read and
    write."""

    words: int
    energy_nj: float
    reads: int = 0
    writes: int = 0
    xbar_nj: float = 0.0
    banks_nj: float = 0.0

    @property
    def bits(self) -> int:
        return 64 * self.words

    def to_dict(self) -> dict[str, Any]:
        return {"words": self.words, "bits": self.bits, "reads": self.reads,
                "writes": self.writes, "xbar": self.xbar_nj, "banks": self.banks_nj,
                "energy": self.energy_nj}  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> L1Cost:
        return cls(d["words"], d["energy"], d.get("reads", 0), d.get("writes", 0),
                   d.get("xbar", 0.0), d.get("banks", 0.0))  # fmt: skip


def l1_cost(xbar: XbarCost, memory: MemoryCost, reads: int, writes: int) -> L1Cost:
    """An accelerator's words through the crossbar and the banks."""
    x = (reads * xbar.e_ro_pj + writes * xbar.e_wo_pj) / 1000
    b = (reads * memory.e_rd_pj + writes * memory.e_wr_pj) / 1000
    return L1Cost(reads + writes, x + b, reads, writes, x, b)


@dataclass(frozen=True)
class Part:
    """One part of a design's cost (``PARTS``, ``FIXED``): its area (µm²), energy per run (nJ)
    and leakage (µW), None where not costed (a fixed part's energy)."""

    area_um2: float | None
    energy_nj: float | None
    leak_uw: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"area": self.area_um2, "energy": self.energy_nj, "leak": self.leak_uw}


def shares(parts: Mapping[str, Part]) -> dict[str, tuple[float | None, float | None]]:
    """Each part's share of the total area and of the total energy (0..1), None for a part
    not costed or a total of 0."""
    area = sum(p.area_um2 or 0.0 for p in parts.values())
    energy = sum(p.energy_nj or 0.0 for p in parts.values())

    def of(x: float | None, whole: float) -> float | None:
        return None if x is None or not whole else x / whole

    return {k: (of(p.area_um2, area), of(p.energy_nj, energy)) for k, p in parts.items()}


def block_cost(table: Table, block: Block, bits: int, cycles: int) -> BlockCost:
    """One block's cost on ``table`` (CONTRACTS, "Cost model"): its fires, each its comb energy
    once per change of its inputs (``switches``) and its bits loading (a packer's or a slicer's, the bits its table point says load per push or
    pop; a ``LinkBuffer``'s one entry of its ``depth``, a ring), each times its ``copies``; ``cycles`` is not used, a held flop costing nothing."""
    p = block.params
    got = None
    if block.datapath is not None:
        got = lookup(table, block.datapath, p, p.get("lanes", 1), p.get("depth"))
    comb, e_comb, leak = (got.comb_um2, got.e_comb_pj, got.leak_uw) if got is not None else (
        0.0, 0.0, 0.0)  # fmt: skip
    loading = got.load_bits if got is not None and got.load_bits is not None else bits
    if block.datapath == "LinkBuffer" and p.get("depth", 1) > 1:  # a ring: one entry a push
        loading = bits / p["depth"]
    e_fire = e_comb * block.switches + loading * table.e_load_pj
    k = block.copies  # a fire of all copies, each its own comb and bits
    return BlockCost(block.datapath, block.fires, got.found if got is not None else None, k * comb,
                     k * bits * table.flop_um2, k * e_fire, block.fires * k * e_fire / 1000,
                     k * (leak + bits * table.flop_leak_uw), block.switches,
                     block.results)  # fmt: skip


def group_cost(table: Table, units: Mapping[str, Block], links: Mapping[str, Block],
               bits: Mapping[str, int], ctrl_bits: int | None, cycles: int) -> GroupCost:  # fmt: skip
    """A group's cost on ``table``: ``units`` by name and buffer ``links`` by container, their
    ``bits`` the estimate's, ``ctrl_bits`` its control unit's, clocked over the group's own
    ``cycles`` (CONTRACTS, "Cost model"); the control unit leaks as its area is counted, its flops
    and as much comb."""
    n = ctrl_bits or 0
    return GroupCost({k: block_cost(table, b, bits.get(k, 0), cycles) for k, b in units.items()},
                     {k: block_cost(table, b, bits.get(k, 0), cycles) for k, b in links.items()},
                     n, n * table.flop_um2,
                     table.e_ctrl_pj * n * cycles / 1000,
                     (1 + CTRL_COMB_PER_FLOP) * n * table.flop_leak_uw)  # fmt: skip
