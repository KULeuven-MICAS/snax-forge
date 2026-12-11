"""The ideal cycles of a bound graph's groups, and the work no unit runs (CONTRACTS, "Estimate").

``groups(graph)`` gives a ``GroupEstimate`` per group (the units of one ``group``, else of one
instance, and its links) with the fields CONTRACTS lists; ``cost`` is set later by
``estimate``. ``group_cycles`` steps snax-gvsoc's group rule with every outer input valid and the
outer output ready, a sliced input through its slicer (one cycle a run), a halo's fill and
flush its rule's (H cycles a run), the one place this is done (gen/rtl.py's ``group_counter`` calls it);
``group_rule`` loads ``snax/snax_group_rule.py`` from the submodule once, and without it
``estimate.submodule`` names the fix. A unit's L, II and span are its implementation's timing
at its params, its firings and named rates SNAX-LOWER's (``unit_firings``), JOBS and each T what
the program writes (``job_writes``). ``group_blocks`` and ``datapath_blocks`` give the blocks to
cost, with and without the cycles; ``not_mapped`` counts the iterations no unit runs.
"""

from __future__ import annotations

import functools
import importlib.util
import inspect
from dataclasses import dataclass, field, replace
from math import prod
from types import ModuleType
from typing import Any

from snax_forge.brm import SEED
from snax_forge.char import REGISTER
from snax_forge.common import CodedError, repo_root
from snax_forge.design.streamers import (
    copies,
    drain_load,
    drained,
    firing_loops,
    forked_ports,
    forks,
    group_chains,
    group_links,
    group_runs,
    halo_held,
    halo_taps,
    halos,
    hold_beats,
    hold_loops,
    instance_nodes,
    instances,
    is_held,
    port_copies,
    port_per_word,
    port_types,
    seed_ahead,
    seed_load,
    stream_lanes,
    type_node,
)
from snax_forge.design.streamers import groups as graph_groups
from snax_forge.dfg import Graph, Node
from snax_forge.dfg.subset import map_range
from snax_forge.lower.c import bank_rows, fold_rate, job_writes
from snax_forge.lower.derive import unit_firings

from .bits import ctrl_bits, packer_bits, slicer_bits
from .cost import DRAIN_REGISTER, SEED_REGISTER, Block, GroupCost
from .data import WORD_BITS

SUBMODULE = repo_root() / "gvsoc" / "snax-gvsoc"
# The streamers' fill a run adds to a group's cycles: 3, or 2 with one outer input
FILL, FILL_ONE_INPUT = 3, 2


class EstimateError(CodedError):
    """A graph the estimate cannot judge; ``code`` names the rule (``estimate.<rule>``)."""


@functools.cache
def group_rule() -> ModuleType:
    """snax-gvsoc's ``snax/snax_group_rule.py``: the group control rule over edges, the same as
    the C++ SnaxGroupRule and the Chisel GroupRule (the shared group cases check all three)."""
    path = SUBMODULE / "snax" / "snax_group_rule.py"
    if not path.is_file():
        raise EstimateError("estimate.submodule", f"{path} is not there: the submodule "
                            "gvsoc/snax-gvsoc is not checked out (git submodule update --init)")  # fmt: skip
    spec = importlib.util.spec_from_file_location("snax_group_rule", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def group_cycles(units: list[dict[str, Any]], links: list[dict[str, Any]],
                 owner: str | list[str], jobs: int | list[int], ts: list[int],
                 forks: list[list[tuple[str, int]]] | None = None,
                 fork_links: list[dict[str, Any]] | None = None,
                 halos: list[dict[str, Any]] | None = None, seed_jobs: list[int] | None = None,
                 drain: list[int] | None = None) -> int | None:  # fmt: skip
    """The busy cycles of one run of a group, E - s: the group rule (``units`` with ``name``,
    ``L``, ``ii``, ``span`` and ``inputs``, its outer inputs, and optionally ``d_in``, their pops
    per word in port order, absent all 1; ``links`` ``{from, to, to_input, depth}``; ``owner``
    the unit with the outer output, or with several chains each sink in unit order, ``jobs``
    then one per chain, ``forks`` each ``(unit, outer input)`` one reader feeds, and
    ``fork_links`` a fork's buffered branches ``{fork, to, to_input, depth}``, ``halos`` each
    ``{to, input, held}``, the unit's outer input or ``"link"`` feeding its first tap and H)
    stepped with every input valid and every output ready, JOBS ``jobs`` and each unit's T
    ``ts``, a held seed's SEED_JOBS ``seed_jobs`` and a drained output's parts ``drain`` per
    unit; 0 for the empty run (a JOBS or a T 0), None for a run that does not end."""
    several = not isinstance(jobs, int)
    if 0 in (jobs if several else [jobs]) or 0 in ts:
        return 0
    mod = group_rule()
    if fork_links and "fork_links" not in inspect.signature(mod.GroupRule).parameters:
        raise EstimateError("estimate.submodule", "the submodule's group rule has no buffered "
                            "fork branches: update gvsoc/snax-gvsoc (git submodule update)")  # fmt: skip
    if halos and "halos" not in inspect.signature(mod.GroupRule).parameters:
        raise EstimateError("estimate.submodule", "the submodule's group rule has no halo: "
                            "update gvsoc/snax-gvsoc (git submodule update)")  # fmt: skip
    rule = mod.GroupRule(
        units, links, owner, forks or (), fork_links or (), *([halos] if halos else [])
    )
    n = rule.firings_per_run(jobs, ts)
    d_in = [1] * rule.n_valid
    for u, places in zip(units, rule.place, strict=True):
        for d, i in zip(u.get("d_in", [1] * u["inputs"]), places, strict=True):
            d_in[i] = max(d_in[i], d)  # a forked input: its reader's slicer, at its first
    ready = (lambda c: [True] * len(rule.outputs)) if several else (lambda c: True)
    bound = sum(n) * max(u["ii"] * u["span"] for u in units) + sum(u["L"] for u in units) + 16
    bound += sum(drain or ()) + max((u.get("seed_parts", 0) for u in units), default=0)
    more = {"seed_jobs": seed_jobs, "drain": drain} if seed_jobs or drain else {}
    _, end = rule.run(jobs, ts, lambda c: [True] * len(d_in), ready, bound, 1, d_in, **more)
    return end


def _rule_halos(cut: list[Node], insts: dict[str, Any], fed: set[str], linked: set[str],
                ) -> list[dict[str, Any]]:  # fmt: skip
    """The group's halos as the group rule takes them: per halo its unit, the place of its first
    tap among the unit's outer inputs (its ``in`` ports nothing in ``fed`` feeds), or
    ``"link"`` when a link feeds it (``linked``), and H."""
    out = []
    for h in cut:
        u, first = h.attrs["instance"], h.attrs["ports"][0]
        outer = [q for q in _ins(insts[u]) if f"{u}.{q}" not in fed]
        out.append({"to": u, "input": "link" if f"{u}.{first}" in linked else outer.index(first),
                    "held": halo_held(len(h.attrs["ports"]), h.attrs["lanes"])})  # fmt: skip
    return out


def buffered(graph: Graph, members: list[str]) -> dict[str, tuple[Node, int]]:
    """A group's buffered fork branches: each reader ``unit.port`` to its fork node and
    the buffer's depth."""
    return {r: (f, d) for f in forks(graph) for r, d in f.attrs.get("buffers", {}).items()
            if r.split(".")[0] in members}  # fmt: skip


def rule_forks(graph: Graph, members: list[str], insts: dict[str, Any], fed: set[str],
               ) -> tuple[list[list[tuple[str, int]]], list[dict[str, Any]]]:  # fmt: skip
    """The group's forks as the group rule takes them: per fork each reader's unit and
    the place of its port among the unit's outer inputs (its ``in`` ports no link feeds, nor
    a fork's buffer); and its buffered branches, ``{fork, to, to_input, depth}``, the place
    among the unit's ``in`` ports, as a link's."""
    out, branches = [], []
    for f in forks(graph):
        mine, bufs = [], f.attrs.get("buffers", {})
        for r in f.attrs["readers"]:
            u, p = r.split(".")
            if u in members and r not in bufs:
                outer = [q for q in _ins(insts[u]) if f"{u}.{q}" not in fed]
                mine.append((u, outer.index(p)))
        mine_bufs = [(r, d) for r, d in bufs.items() if r.split(".")[0] in members]
        if len(mine) + len(mine_bufs) > 1:
            for r, d in mine_bufs:
                u, p = r.split(".")
                branches.append({"fork": len(out), "to": u, "to_input": _ins(insts[u]).index(p),
                                 "depth": d})  # fmt: skip
            out.append(mine)
    return out, branches


@dataclass
class GroupEstimate:
    """One group: its units and links, its cycles and register bits (CONTRACTS, "Estimate") and,
    from data.py, the channels of its outer ports and the words they move per cycle; on a platform
    its ``bank_bound``, the fewest cycles L1's banks allow those words."""

    name: str
    units: list[str]
    cycles: int
    bottleneck: int
    ramp: int
    stall: int
    fill: int
    links: list[str] = field(default_factory=list)
    channels: int = 0
    words_per_cycle: float = 0.0
    bits: dict[str, int] = field(default_factory=dict)
    ctrl_bits: int | None = None
    cost: GroupCost | None = None
    bank_bound: int | None = None  # ceil(words / l1.n_banks); None without a platform
    n_banks: int | None = None  # the platform's, which bank_bound divides by
    # per run, its nodes and its cycles (schedule.py's runs); not written, derived again
    run_cycles: list[tuple[list[str], int]] = field(default_factory=list, compare=False)

    @property
    def counter(self) -> int:
        """The expected BUSY_COUNTER: the cycles plus the streamers' fill, a guide and not a check:
        a run's counts from START until busy drops, with bank conflicts and the
        streamers' head start, so it may be above or below this."""
        return self.cycles + self.fill

    @property
    def bank_bound_note(self) -> str | None:
        """One line when the group's streams need more cycles of L1 time than its ideal cycles
        (``bank_bound`` > ``cycles``), else None (design.md, run.md, the page): a bound on the
        streams, not on the BUSY_COUNTER."""
        if self.bank_bound is None or self.bank_bound <= self.cycles:
            return None
        words = round(self.words_per_cycle * self.cycles)
        return (f"{self.name}: the streams move {words} words over {self.n_banks} banks, at "
                f"least {self.bank_bound} cycles of L1 time against the ideal {self.cycles}")  # fmt: skip

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "units": list(self.units), "links": list(self.links),
                "cycles": self.cycles, "bottleneck": self.bottleneck, "ramp": self.ramp,
                "stall": self.stall, "fill": self.fill, "counter": self.counter,
                "channels": self.channels, "words_per_cycle": self.words_per_cycle,
                "bits": dict(self.bits), "ctrl_bits": self.ctrl_bits,
                "cost": None if self.cost is None else self.cost.to_dict(),
                "bank_bound": self.bank_bound, "n_banks": self.n_banks}  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GroupEstimate:
        return cls(d["name"], list(d["units"]), d["cycles"], d["bottleneck"], d["ramp"],
                   d["stall"], d["fill"], list(d["links"]), d["channels"],
                   d["words_per_cycle"], dict(d.get("bits", {})), d.get("ctrl_bits"),
                   GroupCost.from_dict(d["cost"]) if d.get("cost") else None,
                   d.get("bank_bound"), d.get("n_banks"))  # fmt: skip


def _ins(inst: Any) -> list[str]:
    return [p.name for p in inst.ports if p.direction == "in"]


def _bank(graph: Graph, inst: Any, node: Node, outer: list[str]) -> dict[str, Any]:
    """A unit's ``rows``, ``hold_beats`` and ``hold`` as the group rule takes them: a bank's
    rows R, a unit's H without one, and the places of its held inputs among its outer
    ones; nothing for a unit that holds nothing."""
    loops = firing_loops(graph, node)
    held = [i for i, p in enumerate(outer) if is_held(inst, p, node.inputs[p], loops)]
    if bank_rows(inst) == 1:
        h = hold_beats(inst, dict(node.inputs), loops)
        return {"hold_beats": h, "hold": held} if held else {}
    return {"rows": bank_rows(inst)} | ({"hold": held} if held else {})


def _seed_drain(graph: Graph, inst: Any, node: Node) -> dict[str, Any]:
    """A unit's held seed loaded ahead (``seed``, ``seed_parts``, ``seed_ahead``) and its drained
    output (``drain``) as the group rule takes them; nothing for a unit with neither. A held seed
    loaded before its job is priced outside the rule, its parts a load."""
    out: dict[str, Any] = {}
    if seed_ahead(node):
        out |= {"seed": True, "seed_parts": seed_load(graph, node, inst)[1], "seed_ahead": True}
    return out | ({"drain": True} if drained(node) else {})


def _held(graph: Graph, insts: dict[str, Any], nodes: dict[str, list[Node]], end: str) -> bool:
    """Whether a link's reader port ``end`` (``unit.port``) is held for a bank row."""
    u, p = end.split(".", 1)
    node = nodes[u][0]
    return is_held(insts[u], p, node.inputs[p], firing_loops(graph, node))


def _datapath_blocks(graph: Graph, insts: dict[str, Any], members: list[str],
                     ends: list[tuple[Node, str, str]], firings: dict[str, int],
                     gives: dict[str, int], branches: dict[str, tuple[Node, int]] | None = None,
                     cut: list[Node] = (), runs: int = 1, seeded: dict[str, int] | None = None,
                     ) -> tuple[dict[str, Block], dict[str, Block], dict[str, int]]:  # fmt: skip
    """Per unit and per buffer link (by container) the datapath to cost, its params as the generator
    fills them and its fires (cost.py: a unit's ``firings`` times its span, a buffer's its
    producer's ``gives``, a load per output), and per unit and link its register bits (CONTRACTS,
    "Estimate"): a wire 0 and no block; a unit the generator does not fill a block with no params
    and no bits. A packed outer output's ``FifoPacker`` joins the links by ``<unit>.<port>``, a
    fire per result; a sliced outer input's ``FifoSlicer`` (``_slicers``) too, a fire per pop: its
    unit's firings, a seed's one per job (its unit's results); a fork's buffered branch
    (``branches``) a ``LinkBuffer`` by container, a fire per push, its reader's firings
    ``LinkBuffer`` ring; a halo (``cut``) a ``HaloLink`` by container, a load per beat of its
    stream, its unit's firings and H more a run (``runs``); a held seed's registers and a drained
    output's register a ``REGISTER`` by ``<unit>.seed_register`` and ``<unit>.drain_register``, a
    load of all their bits per load (``seeded``, the seed's loads; the drain's one a result). The
    generator is imported here: gen/rtl.py imports this package."""
    from snax_forge.gen.accelerator import Unit
    from snax_forge.gen.blocks import DATAPATHS, GenError, fill_node
    from snax_forge.gen.rtl import buffer_params, catalogue, fill, flops, halo_params

    cat, nodes, filled, units, links = catalogue(), instance_nodes(graph), {}, {}, {}
    for u in members:
        inst = insts[u]
        dp = (inst.impl.binding or {}).get("datapath")
        k = copies(graph, nodes[u])  # the unit's copies, priced alike
        units[u] = Block(dp, {}, firings[u] * inst.span, copies=k)
        if dp not in DATAPATHS or dp not in cat:
            continue
        try:
            f = fill_node(dp, inst, graph, nodes[u])
        except GenError:
            continue
        filled[u] = Unit(u, inst.brm.name, dp, f.ports, dict(f.params), inst.latency,
                         inst.initiation_interval, [], f.op_type, inst.span,
                         dict(f.scalars))  # fmt: skip  # the CSR flags, as gen-rtl fills them
        units[u] = Block(dp, fill(None, filled[u], cat[dp]), firings[u] * inst.span, copies=k)
    per = _switches(insts, members, ends, firings)
    units = {u: replace(b, switches=per[u]) for u, b in units.items()}
    bits = {u: flops(b.datapath, b.params, cat) for u, b in units.items() if u in filled}
    for u, unit in filled.items():  # a bank's rows, every unit's held registers
        bits[u] = _bank_bits(graph, insts[u], nodes[u], unit, bits[u])
        # A held seed's register (two loaded ahead, the second's parts and the swap one load of
        # both) and a drained output's at its widest type's beat, each a block of its own: they
        # load once a load and hold between, a held flop costing nothing. A copied unit's
        # beat spans its copies, priced per copy, so each holds its share
        k = units[u].copies
        ahead = 2 if seed_ahead(nodes[u]) else 1
        held = seed_load(graph, nodes[u], insts[u])[0] * 64 * ahead
        if held:
            links[f"{u}.{SEED_REGISTER}"] = Block(REGISTER, {}, (seeded or {}).get(u, 0),
                                                  copies=k, results=gives[u])  # fmt: skip
            bits[f"{u}.{SEED_REGISTER}"] = -(-held // k)
        if drained(nodes[u]):
            (port,) = nodes[u].outputs
            wide = type_node(graph, u, port, port_types(graph, u, port)[0])
            links[f"{u}.{DRAIN_REGISTER}"] = Block(REGISTER, {}, gives[u], copies=k,
                                                   results=gives[u])  # fmt: skip
            bits[f"{u}.{DRAIN_REGISTER}"] = -(-drain_load(graph, wide, insts[u])[0] * 64 // k)
    for k, frm, _ in ends:
        unit, port = frm.split(".", 1)
        if unit not in filled:
            continue
        name, depth = k.attrs["container"], k.attrs["depth"]
        if depth == 0:
            bits[name] = 0
            continue
        end = filled[unit].ports[port]
        links[name] = Block("LinkBuffer", buffer_params(depth, end.lanes, end.dtype,
                                                        cat["LinkBuffer"]), gives[unit],
                            copies=units[unit].copies)  # fmt: skip
        bits[name] = flops("LinkBuffer", links[name].params, cat)
    for r, (fork, depth) in (branches or {}).items():  # a fork's FIFO, one push a beat
        unit, port = r.split(".", 1)
        if unit not in filled:
            continue
        name, end = fork.attrs["container"], filled[unit].ports[port]
        links[name] = Block("LinkBuffer", buffer_params(depth, end.lanes, end.dtype,
                                                        cat["LinkBuffer"]), firings[unit])  # fmt: skip
        bits[name] = flops("LinkBuffer", links[name].params, cat)
    for h in cut:  # a halo's link: its held beats, a load per beat of its stream
        unit, taps = h.attrs["instance"], len(h.attrs["ports"])
        if unit not in filled:
            continue
        end = filled[unit].ports[h.attrs["ports"][0]]
        loads = firings[unit] + runs * halo_held(taps, end.lanes)
        links[h.attrs["container"]] = Block("HaloLink", halo_params(taps, end.lanes, end.dtype,
                                                                    cat["HaloLink"]), loads)  # fmt: skip
        bits[h.attrs["container"]] = flops("HaloLink", links[h.attrs["container"]].params, cat)
    taken = {frm for _, frm, _ in ends}
    for u, unit in filled.items():  # a packed outer output's packer, by <unit>.<port>
        for p, port in unit.ports.items():
            if port.dir != "out" or f"{u}.{p}" in taken or port.dtype is None:
                continue
            d_out = port_per_word(graph, nodes[u], p, port.lanes, port.dtype, WORD_BITS)
            if d_out > 1:
                params = {"d_out": d_out, "lanes": port.lanes, "dtype": port.dtype}
                links[f"{u}.{p}"] = Block("FifoPacker", params, gives[u],
                                          copies=port_copies(graph, nodes[u], p))  # fmt: skip
                bits[f"{u}.{p}"] = packer_bits(d_out, port.lanes, port.dtype)
    for k, b in _slicers(graph, insts, members, ends).items():  # a sliced outer input's
        u, p = k.split(".", 1)
        node = nodes[u]  # NB (D227): a held input of a unit without a bank pops once every H
        # firings; a bank's is still priced a pop a firing, though the model pops it once a row
        held = (
            1
            if bank_rows(insts[u]) > 1
            else prod(
                lp.count
                for lp in hold_loops(insts[u], p, node.inputs[p], firing_loops(graph, node))
            )
        )
        links[k] = Block(
            "FifoSlicer",
            b.params,
            gives[u] if p == SEED else firings[u] // held,
            copies=b.copies,
        )  # one a channel of a distributed port's copies
        bits[k] = slicer_bits(b.params["d_in"])
    return units, links, bits


def _switches(insts: dict[str, Any], members: list[str], ends: list[tuple[Node, str, str]],
              firings: dict[str, int]) -> dict[str, float]:  # fmt: skip
    """Per unit how many times its inputs change per firing. A unit's output changes on
    each of its firings (a fold's partial sums included), and at L 0 also whenever its inputs do; a wire (depth 0) passes every change on,
    a buffer only its loads. So a unit behind a wire from a fold sees each partial sum: T per
    firing where the fold gives once per T. 1 where its inputs change only when it fires."""
    wires: dict[str, list[str]] = {}
    for k, frm, to in ends:
        if k.attrs["depth"] == 0:
            wires.setdefault(to.split(".", 1)[0], []).append(frm.split(".", 1)[0])
    changes: dict[str, float] = {}

    def seen(u: str) -> float:  # the changes on u's wired inputs
        return max((out(p) for p in wires.get(u, [])), default=0)

    def out(u: str) -> float:
        if u not in changes:
            changes[u] = max(firings[u], seen(u)) if insts[u].latency == 0 else firings[u]
        return changes[u]

    return {u: max(1.0, seen(u) / firings[u]) if firings[u] else 1.0 for u in members}


def _bank_bits(graph: Graph, inst: Any, node: Node, unit: Any, flops: int) -> int:
    """A unit's register bits: ``flops`` (the catalogue's, a bank's counting its ``rows`` of
    sums) and a register of the element's width per held input; a bank's read
    muxes are its lookup's comb."""
    from snax_forge.gen.blocks import port_dtype as width_of

    loops = firing_loops(graph, node)
    held = [p for p in _ins(inst) if is_held(inst, p, node.inputs[p], loops)]
    return flops + sum(width_of(unit.ports[p].dtype, p)[0] for p in held)


def _slicers(graph: Graph, insts: dict[str, Any], members: list[str],
             ends: list[tuple[Node, str, str]]) -> dict[str, Block]:  # fmt: skip
    """Each sliced outer input's ``FifoSlicer`` by ``<unit>.<port>``: its ``d_in``, lanes
    and dtype, no fires (``_datapath_blocks`` gives its pops)."""
    fed = {to for _, _, to in ends} | set(forked_ports(graph)) | set(halo_taps(graph))
    nodes, out = {}, {}
    for n, _ in graph.walk():
        if n.kind == "accelerated":
            nodes.setdefault(n.attrs["instance"], []).append(n)
    for u in members:
        for p in _ins(insts[u]):
            if f"{u}.{p}" in fed:
                continue
            dtype = port_types(graph, u, p)[0]  # the widest
            lanes = stream_lanes(graph, nodes[u][0], insts[u], p)  # one for a broadcast
            d_in = port_per_word(graph, nodes[u][0], p, lanes, dtype, WORD_BITS)
            if d_in > 1:  # one a distributed port's copy
                out[f"{u}.{p}"] = Block("FifoSlicer", {"d_in": d_in, "lanes": lanes,
                                                       "dtype": dtype}, 0,
                                        copies=port_copies(graph, nodes[u][0], p))  # fmt: skip
    return out


def _fixed_ts(graph: Graph, insts: dict[str, Any], members: list[str]) -> dict[str, int | None]:
    """Per unit its T when fixed at design time, as accelerator.py decides it: a fold's constant
    rate, 1 without a fold, None when the start carries it (a JOB_BEATS)."""
    from snax_forge.gen.accelerator import fixed_fold

    nodes, out = instance_nodes(graph), {}
    for u in members:
        if fold_rate(insts[u]) is None:
            out[u] = 1
        else:
            out[u] = fixed_fold(graph, nodes[u], insts[u])
    return out


def datapath_blocks(graph: Graph) -> dict[str, Block]:
    """Every unit (by name) and buffer link (by container) of a bound graph with the datapath
    its cost looks up and its params, without stepping the group rule (fires 0): what the
    design note ``char.missing`` reads."""
    insts, out = instances(graph), {}
    for members in graph_groups(graph).values():
        ends = group_links(graph, members)
        zero = dict.fromkeys(members, 0)
        units, bufs, _ = _datapath_blocks(
            graph, insts, members, ends, zero, zero, buffered(graph, members)
        )
        out |= units | bufs
    return out


def groups(graph: Graph, job_width: int = 32) -> list[GroupEstimate]:
    """Every group of a bound graph, in the graph's order (CONTRACTS, "Estimate"); ``job_width`` the
    platform's ``acc_csr.job_width``."""
    return [g for g, _, _ in group_blocks(graph, job_width)]


def group_blocks(graph: Graph, job_width: int = 32,
                 ) -> list[tuple[GroupEstimate, dict[str, Block], dict[str, Block]]]:  # fmt: skip
    """``groups``, each with its units and buffer links to cost (by name and by container,
    cost.py's ``Block``): per unit its firings over the group's tasks times its span, per
    buffer link its producer's outputs, its firings over its T (a fold gives once per T beats:
    dot 6's Mac once per job)."""
    insts = instances(graph)
    nodes: dict[str, list[Node]] = {}
    for n, _ in graph.walk():
        if n.kind == "accelerated":
            nodes.setdefault(n.attrs["instance"], []).append(n)
    out = []
    runs = group_runs(graph)
    for name, members in graph_groups(graph).items():
        ends = group_links(graph, members)  # one per pair of ports
        branches = buffered(graph, members)
        cut = [h for h in halos(graph) if h.attrs["instance"] in members]
        fed = {to for _, _, to in ends} | set(branches) | set(halo_taps(graph))
        taken = {frm for _, frm, _ in ends}
        slicers = _slicers(graph, insts, members, ends)
        held = sum(halo_held(len(h.attrs["ports"]), h.attrs["lanes"]) for h in cut)
        rule_units = [{"name": u, "L": insts[u].latency, "ii": insts[u].initiation_interval,
                       "span": insts[u].span,
                       "inputs": sum(f"{u}.{p}" not in fed for p in _ins(insts[u])),
                       "d_in": [slicers[k].params["d_in"] if k in slicers else 1
                                for p in _ins(insts[u]) if (k := f"{u}.{p}") not in fed]}
                      | _bank(graph, insts[u], nodes[u][0], [p for p in _ins(insts[u])
                                                             if f"{u}.{p}" not in fed])
                      | _seed_drain(graph, insts[u], nodes[u][0])
                      for u in members]  # fmt: skip
        rule_links = [{"from": frm.split(".")[0], "to": to.split(".")[0],
                       "to_input": _ins(insts[to.split(".")[0]]).index(to.split(".")[1]),
                       "depth": k.attrs["depth"]}
                      | ({"hold": True} if _held(graph, insts, nodes, to) else {})
                      for k, frm, to in ends]  # fmt: skip
        owners = [u for u in members for p in insts[u].ports
                  if p.direction == "out" and f"{u}.{p.name}" not in taken]  # fmt: skip
        owner: str | list[str] = owners[0] if len(owners) == 1 else owners
        chains = group_chains(graph, members) if len(owners) > 1 else None
        rule_fork, fork_links = rule_forks(graph, members, insts, fed)
        rule_halos = _rule_halos(cut, insts, fed, {to for _, _, to in ends})
        tasks = (  # a linked group once per run (several when nests share it)
            runs[name] if len(members) > 1 else [{members[0]: n} for n in nodes[members[0]]]
        )
        cycles = bottleneck = 0
        run_cycles: list[tuple[list[str], int]] = []
        firings, gives = dict.fromkeys(members, 0), dict.fromkeys(members, 0)
        for task in tasks:
            values = {u: unit_firings(graph, n, insts[u])[0] for u, n in task.items()}
            writes = job_writes({u: insts[u] for u in task}, values if len(task) > 1 else
                                values[members[0]], set(), chains)  # fmt: skip
            all_jobs = [v for _, k, v in writes if k.startswith("JOBS")]
            jobs: int | list[int] = all_jobs[0] if chains is None else all_jobs
            ts = [values[u][r] if (r := fold_rate(insts[u])) else 1 for u in members]
            # NB (D237): a held seed loaded ahead and a drain as the rule runs them
            seed_jobs = [values[u].get("seed_jobs", 1) if u in task else 1 for u in members]
            drain = [drain_load(graph, task[u], insts[u])[1] or 1 if u in task else 1
                     for u in members]  # fmt: skip
            ruled = any(u.get("seed_ahead") or u.get("drain") for u in rule_units)
            end = group_cycles(rule_units, rule_links, owner, jobs, ts, rule_fork, fork_links,
                               rule_halos, seed_jobs if ruled else None,
                               drain if ruled else None)  # fmt: skip
            if end is None:
                raise EstimateError("estimate.counter", f"group {name}: the group rule does not "
                                    "end")  # fmt: skip
            cycles += end
            run_cycles.append(([n.id for n in task.values()], end))
            for u in task:
                firings[u] += values[u]["n"]
                t = ts[members.index(u)]
                gives[u] += values[u]["n"] // t if t else 0  # T = 0: the empty run
            # per run (a group several nests share runs once per nest): its slowest unit
            bottleneck += max(values[u]["n"] * max(insts[u].initiation_interval, insts[u].span)
                              for u in task)  # fmt: skip
        ramp = sum(insts[u].latency + insts[u].span - 1 for u in members)
        ramp += sum(k.attrs["depth"] >= 1 for k, _, _ in ends) + len(fork_links) + held
        ramp *= len(tasks)  # each run fills the group's pipeline again
        loads = first = 0  # a held seed's parts, each load before the firings it seeds
        seeded: dict[str, int] = {}  # per unit its held seed's loads over the tasks
        for task in tasks:
            for u, n in task.items():
                _, parts, count = seed_load(graph, n, insts[u])
                seeded[u] = seeded.get(u, 0) + count
                if seed_ahead(n):  # in the rule's cycles: the task's first load waits alone
                    first += parts
                else:
                    loads += parts * count
                first += drain_load(graph, n, insts[u])[1]  # and the task's last drain
        cycles, ramp = cycles + loads, ramp + loads + first
        inputs = sum(u["inputs"] for u in rule_units)
        units, bufs, bits = _datapath_blocks(graph, insts, members, ends, firings, gives, branches,
                                             cut, len(tasks), seeded)  # fmt: skip
        g = GroupEstimate(name, list(members), cycles, bottleneck, ramp,
                          cycles - bottleneck - ramp, FILL_ONE_INPUT if inputs == 1 else FILL,
                          [k.attrs["container"] for k, _, _ in ends], bits=bits,
                          ctrl_bits=ctrl_bits(rule_units, rule_links, owner,
                                              _fixed_ts(graph, insts, members), job_width,
                                              [{"from": rule_fork[e["fork"]][0][0], "to": e["to"],
                                                "depth": e["depth"]} for e in fork_links],
                                              rule_halos))  # fmt: skip
        g.run_cycles = run_cycles
        out.append((g, units, bufs))
    return out


def not_mapped(graph: Graph, spatial: bool = False) -> int:
    """The iterations no unit runs (module doc), over every map around them but the spatial
    ones; with ``spatial``, over every map, spatial ones included: the unmapped work as
    iterations, since a tag alone runs nothing (lanes only exist once a unit runs them)."""
    symbols = graph.bound_symbols
    total = 0
    for n, outer in graph.walk():
        holds = n.kind == "map" and any(k.kind == "tasklet" for k in n.body or [])
        if holds or (n.kind == "tasklet" and not outer):
            loops = [m for m in (*outer, n) if m.kind == "map"] if holds else []
            total += prod(len(map_range(m.attrs["range"], symbols, m.id)) for m in loops
                          if spatial or m.attrs.get("loop.kind") != "spatial")  # fmt: skip
    return total
