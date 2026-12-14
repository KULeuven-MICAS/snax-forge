"""The design checks: does this platform fit this bound graph?

``run_checks`` runs every check registered with ``register_check(code, stage, fn)`` and
collects every problem (problems.py), each with its code and fix; the codes are CONTRACTS,
"Design checks". The stages: ``platform`` and ``graph`` run independently, ``connect`` only
when both passed (its checks read what they established), ``memory`` only when ``connect``
passed. ``memory.pin`` makes the plan (memory.py) when its pins and passes name what exists,
unless the ``Design`` already holds one (a design point, judged as stored).

A note is not a refusal: ``run_notes`` runs every note registered with ``register_note(code,
fn)`` once the checks passed, each a Problem whose ``fix`` removes it, and ``note_text`` prints
it. ``crossbar_inputs`` counts the TCDM crossbar's inputs.
"""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import prod
from pathlib import Path
from typing import Any

import numpy as np

from snax_forge import expr
from snax_forge.brm import (
    SEED,
    BrmError,
    Instance,
    accepted,
    check_dtypes,
    memlet_ordered,
    port_dtypes,
)
from snax_forge.dfg import DfgError, Graph, Node
from snax_forge.dfg.execute import carried_ports
from snax_forge.dfg.pad import code_on_pads, fold_op, pad_value, padded_shape, tailed_split
from snax_forge.dfg.reduce import REDUCE_OPS
from snax_forge.dfg.subset import parse_dim
from snax_forge.lower.layout import moved_bytes, round_up

from .hjson_platform import ROOT, core_count
from .memory import MemoryContext, MemoryPlan, MemorySpec, apart, lifetimes, pin_problems, plan
from .platform import DERIVED, Platform
from .problems import DesignError, Problem
from .streamers import (
    LoopError,
    ShareError,
    accelerated,
    accelerator_of,
    accelerators,
    beat_map,
    copy_loops,
    drain_load,
    drained,
    firing_loops,
    fits_on,
    halo_taps,
    halos,
    held_seed,
    hold_beats,
    instance_nodes,
    instance_of,
    is_broadcast,
    is_held,
    linked_ports,
    memlet_spatial_bounds,
    nest_spatial_bounds,
    no_streamer,
    per_word,
    port_loops,
    port_per_word,
    port_shape,
    port_types,
    port_words,
    resolve,
    seed_fold,
    set_channels,
    shared_accelerators,
    shared_movers,
    slices_per_word,
    slot_connectors,
    stream_lanes,
    streamer_name,
    tail_nodes,
    type_node,
    type_words,
    widest_first,
)

# Stage -> the stages that must have passed before it runs.
STAGES: dict[str, tuple[str, ...]] = {
    "platform": (),
    "graph": (),
    "connect": ("platform", "graph"),
    "memory": ("connect",),
}
# The design point's ``schedule`` (CONTRACTS, "Task list"): how LOWER orders the accelerators.
SCHEDULES = ("serial", "pipeline", "pipeline_compute", "sequential")
# The schedules that run the accelerators one after another; the others are pipelined
IN_SERIES = ("serial", "sequential")
# The design point's ``data``: the kernel's own ``make_inputs``, or every input uniform
# over its dtype
DATA = ("kernel", "full")
# Component names besides the shell and the accelerators: the DMA's (lower/derive.py).
FIXED = ("dma",)
# snRuntime's top of L1 (snax-gvsoc sw/snRuntime/src/start.S): a stack of
# 1 << SNRT_LOG2_STACK_SIZE bytes per hart, the thread-local storage inside it;
# below the stacks, a declared default for the rest: CLS (.cdata, .cbss), main's
# return word and the stacks' misalignment (8 B per hart)
RUNTIME_STACK = 1 << 10
RUNTIME_MARGIN = 256


@dataclass
class Design:
    """What the checks read: a platform, a bound graph, and what loading them found."""

    platform: Platform | None
    graph: Graph | None
    load_problems: list[Problem] = field(default_factory=list)
    graph_path: str = "graph"
    instances: dict[str, Instance] = field(default_factory=dict)  # filled by graph.brm
    memory_spec: MemorySpec | None = field(default_factory=MemorySpec)
    memory: MemoryPlan | None = None  # made by the memory.pin check, or given (a design point)
    schedule: str = "serial"  # one of SCHEDULES, checked by design.schedule
    data: str = "kernel"  # one of DATA, checked by design.data
    narrow_mul: bool = False  # checked by design.narrow_mul

    def context(self) -> MemoryContext:
        return MemoryContext(self.graph, self.platform)


Check = Callable[[Design], Iterable[Problem]]


@dataclass(frozen=True)
class Registered:
    code: str
    stage: str
    fn: Check


CHECKS: dict[str, Registered] = {}


def register_check(code: str, stage: str, fn: Check) -> None:
    """Add a check; it runs in its stage, in registration order."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r} ({list(STAGES)})")
    if code in CHECKS:
        raise ValueError(f"check {code!r} already registered")
    CHECKS[code] = Registered(code, stage, fn)


def load(
    graph_path: str | Path,
    platform_path: str | Path,
    sets: Sequence[tuple[str, Any]] = (),
    memory_path: str | Path | None = None,
    memory_sets: Sequence[tuple[str, Any]] = (),
    design_sets: Sequence[tuple[str, Any]] = (),
) -> Design:
    """Load the inputs; what fails to load becomes a problem, never an exception.

    The platform is the working copy (``Platform.with_changes``), with ``sets``
    applied when they are given. The memory spec starts from ``memory_path``
    (a memory working copy) or the default passes, with ``memory_sets``
    applied; the plan itself is made by the memory checks. ``design_sets`` set the
    design point's own fields (``schedule``, ``data``, ``narrow_mul``), checked by
    design.schedule, design.data and design.narrow_mul.
    """
    problems: list[Problem] = []
    schedule, data, narrow_mul = "serial", DATA[0], False
    for path, value in design_sets:
        if path == "schedule":
            schedule = value
        elif path == "data":
            data = value
        elif path == "narrow_mul":
            narrow_mul = value
        else:
            problems.append(Problem("design.schedule", f"design.{path}",
                                    "no such field; the design point's own fields are schedule, "
                                    "data and narrow_mul", f"--set design.schedule={SCHEDULES[0]}"))  # fmt: skip
    platform = None
    try:
        platform = Platform.load(platform_path).with_changes(sets)
    except DesignError as e:
        problems += e.problems
    graph = None
    try:
        graph = Graph.load(graph_path)
    except (OSError, json.JSONDecodeError, DfgError) as e:
        problems.append(Problem("graph.load", str(graph_path), str(e)))
    spec = None
    try:
        start = MemorySpec() if memory_path is None else MemorySpec.load(memory_path)
        spec = start.with_changes(memory_sets)
    except DesignError as e:
        problems += e.problems
    return Design(platform, graph, problems, str(graph_path), memory_spec=spec, schedule=schedule,
                  data=data, narrow_mul=narrow_mul)  # fmt: skip


NOTES: dict[str, Check] = {}


def register_note(code: str, fn: Check) -> None:
    """Add a note; it runs after every check passed, in registration order."""
    if code in NOTES:
        raise ValueError(f"note {code!r} already registered")
    NOTES[code] = fn


def run_notes(design: Design) -> list[Problem]:
    """Every note on a design whose checks passed (``run_checks`` resolved its instances)."""
    return [p for fn in NOTES.values() for p in fn(design)]


def note_text(note: Problem) -> str:
    """``note [code] where: message``, and its fix indented below."""
    return f"note [{note.code}] {note.where}: {note.message}" + (
        f"\n    fix: {note.fix}" if note.fix else ""
    )


def run_checks(design: Design, stages: Sequence[str] | None = None) -> list[Problem]:
    """Every problem found, stage by stage; a stage whose prerequisites failed is skipped."""
    stages = list(stages or STAGES)
    failed: set[str] = set()
    out: list[Problem] = []
    for stage in stages:
        if any(s in failed or s not in stages for s in STAGES[stage]):
            failed.add(stage)
            continue
        found = [p for c in CHECKS.values() if c.stage == stage for p in c.fn(design)]
        if found:
            failed.add(stage)
            out += found
    return out


# =============================================================================
# Helpers for messages
# =============================================================================


def _params(inst: Instance) -> str:
    return ", ".join(f"{k}={v}" for k, v in inst.params.items())


def _about(design: Design, instance: str) -> str:
    inst = design.instances[instance]
    return f"instance {instance} ({inst.brm.name}, {_params(inst)})"


def _set(path: str, value: Any) -> str:
    return f"--set platform.{path}={json.dumps(value)}"


def _subtree(node: Node) -> Iterator[Node]:
    for n in node.body or []:
        yield n
        yield from _subtree(n)


def _streamers(design: Design) -> dict[str, tuple[str, str]]:
    """Every streamer the graph needs, one per port not on a link: name -> (instance,
    port)."""
    linked = no_streamer(design.graph)
    return {
        streamer_name(i, p.name): (i, p.name)
        for i, inst in design.instances.items()
        for p in inst.ports
        if f"{i}.{p.name}" not in linked
    }


# =============================================================================
# Stage platform
# =============================================================================


def _platform_load(design: Design) -> Iterable[Problem]:
    return [p for p in design.load_problems if p.code.startswith("platform.")]


def _design_schedule(design: Design) -> Iterable[Problem]:
    """The schedule is one of ``SCHEDULES``; a ``--set design.`` path is ``schedule``."""
    yield from (p for p in design.load_problems if p.code == "design.schedule")
    if design.schedule not in SCHEDULES:
        yield Problem("design.schedule", "design.schedule",
                      f"{design.schedule!r} is no schedule; give one of {', '.join(SCHEDULES)}",
                      f"--set design.schedule={SCHEDULES[0]}")  # fmt: skip


def _design_data(design: Design) -> Iterable[Problem]:
    """The data is one of ``DATA``."""
    if design.data not in DATA:
        yield Problem("design.data", "design.data",
                      f"{design.data!r} is no data choice; give one of {', '.join(DATA)}",
                      f"--set design.data={DATA[0]}")  # fmt: skip


def _design_narrow_mul(design: Design) -> Iterable[Problem]:
    """narrow_mul is a bool."""
    if type(design.narrow_mul) is not bool:
        yield Problem("design.narrow_mul", "design.narrow_mul",
                      f"{design.narrow_mul!r} is not a bool", "--set design.narrow_mul=true")  # fmt: skip


def _platform_l2(design: Design) -> Iterable[Problem]:
    pf = design.platform
    if pf is None or pf.l2 is None:
        return
    l1, l2 = pf.l1, pf.l2
    if l2.beat_bits != l1.wide_bits:
        yield Problem(
            "platform.l2", "l2.beat_bits",
            f"{l2.beat_bits}, but the L1's wide port (the DMA's) is {l1.wide_bits} bits",
            _set("l2.beat_bits", l1.wide_bits),
        )  # fmt: skip
    for f in ("width_bits",):
        a, b = getattr(l1, f), getattr(l2, f)
        if a != b:
            yield Problem(
                "platform.l2", f"l2.{f}", f"{b!r}, but the L1's is {a!r}; L1 and L2 must agree",
                _set(f"l2.{f}", a),
            )  # fmt: skip


def _platform_banks(design: Design) -> Iterable[Problem]:
    pf = design.platform
    if pf is None or pf.l2 is None:
        return
    group = pf.l1.wide_bits // pf.l1.width_bits
    if pf.l1.n_banks % group:
        up = (pf.l1.n_banks // group + 1) * group
        yield Problem(
            "platform.banks", "l1.n_banks",
            f"{pf.l1.n_banks} is not a multiple of the DMA's port group of {group} banks "
            f"(wide_bits {pf.l1.wide_bits} / width_bits {pf.l1.width_bits})",
            _set("l1.n_banks", up),
        )  # fmt: skip


# =============================================================================
# Stage graph
# =============================================================================


def _graph_load(design: Design) -> Iterable[Problem]:
    return [p for p in design.load_problems if p.code.startswith("graph.")]


def _graph_symbols(design: Design) -> Iterable[Problem]:
    g = design.graph
    if g is None:
        return
    for s, v in g.symbols.items():
        if v is None:
            yield Problem(
                "graph.symbols", f"symbol {s}", "is not bound",
                f'bind it in the recipe: "symbols": {{"{s}": ...}}',
            )  # fmt: skip


def _graph_unbound(design: Design) -> Iterable[Problem]:
    g = design.graph
    if g is None:
        return
    found = False
    for n, outer in g.walk():
        inside = f" in {'/'.join(o.id for o in outer)}" if outer else ""
        if n.kind == "tasklet":
            found = True
            yield Problem(
                "graph.unbound", f"tasklet {n.id}{inside}",
                "is not bound to an accelerator: the program drives accelerators only",
                "bind it in the recipe: "
                f'{{"transform": "bind", "params": {{"node": "{n.id}", ...}}}}',
            )  # fmt: skip
        elif n.kind == "map" and not any(m.kind in ("accelerated", "tasklet") for m in _subtree(n)):
            found = True
            yield Problem("graph.unbound", f"map {n.id}{inside}", "holds nothing to run")
    if not found and not accelerated(g):
        yield Problem(
            "graph.unbound", g.name, "has no accelerated node",
            "bind a tasklet to a BRM in the recipe (split_map, then bind)",
        )  # fmt: skip


def _graph_brm(design: Design) -> Iterable[Problem]:
    g = design.graph
    if g is None:
        return
    for n in accelerated(g):
        where = f"node {n.id}"
        try:
            inst = instance_of(n)
        except (BrmError, ValueError) as e:
            yield Problem("graph.brm", where, str(e))
            continue
        design.instances.setdefault(n.attrs["instance"], inst)
        ports = inst.ports
        ins = [p.name for p in ports if p.direction == "in"]
        outs = [p.name for p in ports if p.direction == "out"]
        if sorted(c for c in n.inputs if c not in inst.read) != sorted(ins) or sorted(
            n.outputs
        ) != sorted(outs):  # a slot read from its container (a CSR) is no port
            yield Problem(
                "graph.brm", where,
                f"connectors {sorted(n.inputs)} -> {sorted(n.outputs)} are not the ports of "
                f"{inst.brm.name}: {ins} -> {outs}",
            )  # fmt: skip
        code = inst.code
        if code is None:
            yield Problem("graph.brm", where, f"{inst.brm.name} has no function.code to bind to "
                          f"at {inst.params}")  # fmt: skip
        elif n.attrs.get("code") != code:
            yield Problem(
                "graph.brm", where,
                f"computes {n.attrs.get('code')!r}, but {inst.brm.name} computes {code!r}",
            )  # fmt: skip


def _graph_instance(design: Design) -> Iterable[Problem]:
    g = design.graph
    if g is None or len(design.instances) != len(instance_nodes(g)):
        return  # graph.brm reported the instances it could not resolve
    names = _streamers(design)
    taken: dict[str, str] = {}
    for s, (i, p) in names.items():
        if s in taken:
            yield Problem(
                "graph.instance", f"streamer {s}",
                f"is port {p} of instance {i} and also {taken[s]}",
                "rename one of the instances in the recipe's bind",
            )  # fmt: skip
        taken[s] = f"port {p} of instance {i}"
    for i in design.instances:
        clash = "a fixed component" if i in FIXED else taken.get(i)
        if clash:
            yield Problem(
                "graph.instance", f"instance {i}", f"has the name of {clash}",
                f"rename it in the recipe's bind (the names {list(FIXED)} are taken)",
            )  # fmt: skip


# =============================================================================
# Stage connect
# =============================================================================


def _connect_streamer_key(design: Design) -> Iterable[Problem]:
    pf = design.platform
    names = list(_streamers(design))
    for e in pf.entries:
        if e not in names:
            close = difflib.get_close_matches(e, names, n=1)
            yield Problem(
                "connect.streamer_key", f"platform.streamers.{e}",
                f"no port of the graph has this streamer; the graph's streamers are {names}",
                f"did you mean {close[0]}?" if close else "remove the entry",
            )  # fmt: skip


def _connect_derived(design: Design) -> Iterable[Problem]:
    pf = design.platform
    names = _streamers(design)
    for e, entry in pf.entries.items():
        for k in DERIVED:
            if k not in entry:
                continue
            if e in names:
                i, p = names[e]
                port = design.instances[i].brm.port(p)
                src = (
                    f"direction {port.direction!r}"
                    if k == "write"
                    else f"{design.instances[i].lanes(p)} lanes"
                )
                why = f"comes from port {p} of {_about(design, i)}: {src}"
            else:
                why = "comes from the accelerator port, not the platform"
            yield Problem(
                "connect.derived",
                f"platform.streamers.{e}.{k}",
                why,
                f"remove {k!r} from the entry",
            )


def _connect_lanes(design: Design) -> Iterable[Problem]:
    pf = design.platform
    for s, (i, p) in _streamers(design).items():
        sb = pf.spatial_bounds(s)
        if sb is None:
            continue
        inst = design.instances[i]
        where = f"platform.streamers.{s}.spatial_bounds"
        lanes = inst.lanes(p)
        if prod(sb) != lanes:
            yield Problem(
                "connect.lanes", where,
                f"{sb} gives {prod(sb)} lanes, but port {p} of {_about(design, i)} has {lanes}",
                "remove spatial_bounds (it follows the port), or change the lanes in the recipe",
            )  # fmt: skip
            continue
        node = instance_nodes(design.graph)[i]
        try:
            if memlet_ordered(inst.brm):  # stream: the bound memlet's ranges
                m = (node.inputs | node.outputs)[p]
                want = memlet_spatial_bounds(m, design.graph.bound_symbols, f"node {node.id}.{p}")
                of = f"node {node.id}'s memlet {m.data}{m.subset}"
            else:
                want, of = nest_spatial_bounds(inst, p), f"port {p}'s nest"
        except ValueError as e:
            yield Problem("connect.lanes", where, str(e))
            continue
        if list(sb) != want:
            yield Problem(
                "connect.lanes", where,
                f"{sb} are not the spatial loops of {of}, {want} (fastest first)",
                f"remove spatial_bounds, or {_set(f'streamers.{s}.spatial_bounds', want)}",
            )  # fmt: skip


def _connect_dtype(design: Design) -> Iterable[Problem]:
    """Each node's containers pass its BRM's dtype rule (brm/dtypes.py): bind checked
    it, a hand-edited graph may not. A port whose nodes (and tail nodes) put several
    dtypes on it takes them by task (``_port_types``)."""
    g = design.graph
    for i, inst in design.instances.items():
        nodes = [n for n in [*accelerated(g), *tail_nodes(g)] if n.attrs["instance"] == i]
        for p in inst.ports:
            by: dict[str, list[str]] = {}
            for n in nodes:
                by.setdefault(port_dtypes(g, n)[p.name], []).append(n.id)
            if len(by) > 1:
                yield from _port_types(design, i, p.name, by, nodes)
    for n in accelerated(g):
        inst = design.instances[n.attrs["instance"]]
        dtypes = port_dtypes(g, n)
        refused = check_dtypes(
            inst.brm,
            dtypes,
            n.attrs.get("code"),
            (n.attrs.get("params") or {}) | n.attrs.get("csrs", {}),
        )
        if refused:
            yield Problem(
                "connect.dtype", f"node {n.id}", "; ".join(refused),
                "give the output containers a dtype these inputs accept "
                f"({accepted(inst.brm, dtypes)})",
            )  # fmt: skip


def _connect_beat(design: Design) -> Iterable[Problem]:
    """A copied unit's tasks lay each streamed port's beat as its first task of that element
    type does: the shell wires one beat map a type, so a task whose memlet puts
    another element in a copy's lane would read or write the wrong data."""
    g = design.graph
    linked = no_streamer(g)
    for i, inst in design.instances.items():
        nodes = [n for n in [*accelerated(g), *tail_nodes(g)] if n.attrs["instance"] == i]
        if len(nodes) < 2 or not copy_loops(g, nodes[0]):
            continue
        for p in inst.ports:
            if f"{i}.{p.name}" in linked:
                continue
            first: dict[str, tuple[str, tuple[Any, ...]]] = {}
            for n in nodes:
                m = (n.inputs | n.outputs).get(p.name)
                if m is None:
                    continue
                dt = g.containers[m.data].dtype
                try:
                    lanes = [stream_lanes(g, n, inst, p.name)]
                    got = (port_shape(g, n, p.name, lanes), beat_map(g, n, p.name, lanes))
                except (ValueError, LoopError):
                    continue  # connect.lanes and connect.pack say why
                ref, want = first.setdefault(dt, (n.id, got))
                if got != want:
                    yield Problem(
                        "connect.beat", f"node {n.id}.{p.name}",
                        f"its beat on {_about(design, i)} is {got[0]} elements with the copies "
                        f"and lanes at {got[1]}, where {ref} lays it as {want[0]} at {want[1]}: "
                        "the shell wires one beat map, so this task would read or write the "
                        f"wrong elements of {m.data}",
                        f"store {m.data} so its copies and lanes run along the same dimensions as "
                        f"{ref}'s operand (say, a product's operands both read along the "
                        "reduction), or bind this node to an instance of its own",
                    )  # fmt: skip


INT_DTYPE = re.compile(r"u?int(8|16|32|64)")


def _port_types(design: Design, unit: str, port: str, by: dict[str, list[str]],
                nodes: list[Node]) -> Iterator[Problem]:  # fmt: skip
    """a port of several dtypes takes one a task, so its types must all be signed or all
    unsigned ints, the port streamed (not on a link, a fork or a halo, nor a seed, a broadcast
    or a held input), every type wired (whole words, no slicer or packer) and a narrower
    type's words one run on the widest's (its streamer's first channels)."""
    g, pf = design.graph, design.platform
    where = f"streamer {streamer_name(unit, port)}"
    seen = ", ".join(f"{dt} from {', '.join(ids)}" for dt, ids in sorted(by.items()))
    about = f"port {port} of {_about(design, unit)} gets {seen}"
    kinds = {"signed" if dt.startswith("int") else "unsigned" for dt in by}
    if not all(INT_DTYPE.fullmatch(dt) for dt in by) or len(kinds) > 1:
        yield Problem(
            "connect.dtype", where,
            f"{about}: a port takes several element types only when all are signed or all "
            "unsigned ints",
            "give its containers one signedness, or bind the nodes of each dtype to an instance "
            "of their own in the recipe",
        )  # fmt: skip
        return
    inst = design.instances[unit]
    end = f"{unit}.{port}"
    why = ("it is on a link, a fork or a halo" if end in no_streamer(g)
           else "it is a seed" if port == SEED
           else "its accelerator shares its movers (share_ports)"
           if accelerator_of(nodes[0]) in shared_accelerators(g) else None)  # fmt: skip
    for n in nodes:
        if why is None and is_broadcast(g, n, inst, port):
            why = "it is a broadcast"
        elif why is None and port in n.inputs and is_held(inst, port, n.inputs[port],
                                                           firing_loops(g, n)):  # fmt: skip
            why = "it is held"
    if why is not None:
        yield Problem("connect.dtype", where,
                      f"{about}: only a port with a streamer of its own takes several element "
                      f"types, and {why}",
                      "bind the nodes of each dtype to an instance of their own in the recipe")  # fmt: skip
        return
    types = widest_first(by)
    words = {}
    for dt in types:
        n = type_node(g, unit, port, dt)
        m = (n.inputs | n.outputs)[port]
        el = memlet_spatial_bounds(m, g.bound_symbols, f"node {n.id}.{port}") or [1]
        shape = type_words(g, n, port, dt, pf.l1.width_bits)
        if copy_loops(g, n):
            d_out, d_in, _ = port_words(dt, port_shape(g, n, port, el), port in n.outputs,
                                        pf.l1.width_bits)  # fmt: skip
            whole = max(d_out, d_in) == 1
        else:
            whole = prod(el) % slices_per_word(dt, pf.l1.width_bits) == 0
        if not whole:
            yield Problem("connect.dtype", where,
                          f"{about}: at {dt} its beat fills part of a word; a port of several "
                          "element types is wired at each (no slicer or packer)",
                          f"make its lanes whole words at {dt}, or bind the nodes of each dtype "
                          "to an instance of their own")  # fmt: skip
            return
        words[dt] = shape
    wide = words[types[0]]
    for dt in types[1:]:
        if fits_on(words[dt], wide) is None:
            yield Problem("connect.dtype", where,
                          f"{about}: at {dt} its beat is words {list(words[dt])} on the widest's "
                          f"{list(wide)}, not one run of words, so the streamer cannot give it "
                          "on its first channels",
                          "lay the narrower container so that its beat is one run of words, or "
                          "bind the nodes of each dtype to an instance of their own")  # fmt: skip


@dataclass(frozen=True)
class _Walk:
    """How a port's memlet walks its container, in elements (row-major)."""

    shape: tuple[int, ...]
    temporal: list[tuple[str, int, int]]  # (loop, count, element stride), outermost first
    spatial: list[tuple[int, int, int]]  # (dimension, bound, element stride), fastest first
    offset: int  # the first element
    copies: list[tuple[str, int, int]] = field(default_factory=list)  # (var, count, stride)


def _element_rows(design: Design, c: str, shape: tuple[int, ...]) -> list[int] | None:
    """Each dimension's stride in elements in the L1 layout when it differs from row-major over
    ``shape`` (``padded_rows``' pitch), else None: there a word the port reads is a word of
    memory, and a gap inside one shows."""
    lay = design.memory.layouts.get(c, {}).get("l1") if design.memory is not None else None
    if lay is None or lay.tile or len(lay.strides) != len(shape):
        return None
    elem = design.context().elem_bytes(c)
    rows = [s // elem for s in lay.strides]
    return None if rows == [prod(shape[d + 1 :]) for d in range(len(shape))] else rows


def _walk(design: Design, node: Node, conn: str, rows: list[int] | None = None) -> _Walk | None:
    """The port's walk, row-major or over ``rows`` (each dimension's stride in elements); None
    when its loops or subset are not affine (connect.temporal's)."""
    g = design.graph
    m = (node.inputs | node.outputs)[conn]
    try:
        loops = firing_loops(g, node)
    except LoopError:
        return None
    cl = copy_loops(g, node)
    names = [lp.var for lp in loops] + [lp.var for lp in cl]
    symbols = g.bound_symbols
    shape = padded_shape(g, m.data)  # a tailed split's padding is in the rows
    rows = rows or [prod(shape[d + 1 :]) for d in range(len(shape))]
    stride = dict.fromkeys(names, 0)
    offset = 0
    spatial = []
    try:
        for d, dim in enumerate(m.subset):
            parts = parse_dim(dim, f"node {node.id}.{conn}")
            const, co = expr.linear(parts[0], names)
            start = expr.evaluate(const, symbols) + sum(co[lp.var] * lp.begin
                                                        for lp in [*loops, *cl])  # fmt: skip
            offset += start * rows[d]
            for v in names:
                stride[v] += co[v] * rows[d]
            if len(parts) >= 2:  # a range: the lanes along this dimension
                diff = f"({parts[1]}) - ({parts[0]})"
                length = expr.evaluate(expr.linear(diff, names)[0], symbols)
                step = expr.evaluate(parts[2], symbols) if len(parts) == 3 else 1
                spatial.append((d, len(range(0, length, step)), step * rows[d]))
    except (expr.ExprError, ValueError):
        return None
    temporal = [(lp.var, lp.count, stride[lp.var] * lp.step) for lp in loops]
    copies = [(lp.var, lp.count, stride[lp.var] * lp.step) for lp in cl
              if stride[lp.var] and lp.count > 1]  # a distributed port's copies  # fmt: skip
    return _Walk(tuple(shape), temporal, spatial[::-1], offset, copies)


def _connect_pack(design: Design) -> Iterable[Problem]:
    yield from _ports_pack(design, False)


def _memory_pack(design: Design) -> Iterable[Problem]:
    """connect.pack again where a container's L1 layout is not row-major over its padded shape
    (``padded_rows``' pitch), on the layout's strides: a gap inside a word a port reads whole or
    slices would hand it a pad as data."""
    for p in _ports_pack(design, True):
        fix = "lay the container out without the gap (memory.passes.layout)"
        fix += f", or {p.fix}" if p.fix else ""
        yield Problem("memory.pack", p.where, f"in the L1 layout, {p.message}", fix)


def _ports_pack(design: Design, layout: bool) -> Iterable[Problem]:
    """Each port's elements fill whole words: with num_slc slices (elements) of its
    container's dtype per word, the fastest spatial bound S_0 is a multiple of num_slc, the
    fastest spatial loop steps 1 element, every other loop a multiple of num_slc, and the start
    is on a word. A port whose W divides num_slc is packed (an output) or sliced (an
    input) instead (``_packed``). At num_slc = 1 every port passes. The base address is
    memory.align's. At any k, a memlet stays inside its container's padded shape (a tail's
    padding, as the reference executor requires)."""
    g, pf = design.graph, design.platform
    taps = halo_taps(g)  # a halo's tap but its first: a window of the first's stream
    linked = linked_ports(g)
    for n in [*accelerated(g), *tail_nodes(g)]:  # a tail node writes through its unit
        slots = slot_connectors(n)  # a CSR's value: no streamer, nothing packed
        for conn, m in (n.inputs | n.outputs).items():
            if conn in slots or f"{n.attrs['instance']}.{conn}" in taps:
                continue
            if not layout:
                yield from _reach(design, n, conn)
            if f"{n.attrs['instance']}.{conn}" in linked:  # wires, lane to lane: no words
                continue
            dtype = g.containers[m.data].dtype
            num_slc = slices_per_word(dtype, pf.l1.width_bits)
            rows = _element_rows(design, m.data, padded_shape(g, m.data)) if layout else None
            if layout and rows is None:
                continue  # row-major: connect.pack's
            walk = _walk(design, n, conn, rows) if num_slc > 1 else None
            if walk is None:
                continue
            out = conn in n.outputs
            lanes = prod(b for _, b, _ in walk.spatial)
            if walk.copies:  # the beat spans the copies too
                yield from _copied(f"node {n.id}.{conn}", m.data, dtype, num_slc, out, walk,
                                   pf.l1.width_bits, design, n, conn)  # fmt: skip
                continue
            if per_word(dtype, lanes, pf.l1.width_bits) > 1:
                mine = port_loops(instance_of(n), conn, m, firing_loops(g, n),
                                  conn in carried_ports(n), seed_fold(n), held_seed(n) > 0)  # fmt: skip
                yield from _packed(f"node {n.id}.{conn}", m.data, dtype, num_slc, walk,
                                   {lp.var for lp in mine}, out)  # fmt: skip
                continue
            yield from _pack(f"node {n.id}.{conn}", m.data, dtype, num_slc, out, walk)


def _copied(where: str, c: str, dtype: str, num_slc: int, out: bool, walk: _Walk,
            width_bits: int, design: Design, n: Node, conn: str) -> Iterator[Problem]:  # fmt: skip
    """A distributed port's beat: its lanes and its copies, by memory stride (``port_shape``).
    A copy's lanes narrower than a word are packed or sliced on a channel of their own, so
    each copy starts on a word; otherwise the beat's contiguous run fills whole words."""
    of = f"{dtype}, num_slc = {num_slc} slices per word"
    lanes = prod(b for _, b, _ in walk.spatial)
    if per_word(dtype, lanes, width_bits) > 1 and not any(st == 1 for _, _, st in walk.copies):
        mine = port_loops(instance_of(n), conn, (n.inputs | n.outputs)[conn],
                          firing_loops(design.graph, n), conn in carried_ports(n),
                          seed_fold(n), held_seed(n) > 0)  # fmt: skip
        yield from _packed(where, c, dtype, num_slc, replace(walk, copies=[]),
                           {lp.var for lp in mine}, out)  # fmt: skip
        for v, _, st in walk.copies:
            if st % num_slc:
                yield Problem(
                    "connect.pack", where,
                    f"copy loop {v} steps {st} elements of {c}, not a multiple of num_slc ({of}): "
                    "each copy's channel would start inside a word",
                    f"pad {c}'s rows to a multiple of {num_slc} elements",
                )  # fmt: skip
        return
    dims = [(b, st) for _, b, st in walk.spatial if b > 1] + [(b, st) for _, b, st in walk.copies]
    dims.sort(key=lambda x: x[1])
    s0, fastest = dims[0] if dims else (1, 1)
    if fastest != 1 or s0 % num_slc:
        run = s0 if fastest == 1 else 1
        yield Problem(
            "connect.pack", where,
            f"the beat's contiguous run is {run} element{'s' if run > 1 else ''} of {c} ({of}), "
            "part of a word: its lanes and copies together must fill whole words",
            f"make the copies or lanes along {c}'s last dimension a multiple of {num_slc}",
        )  # fmt: skip
        return
    bad = [(b, st) for b, st in dims[1:] if st % num_slc]
    for b, st in bad:
        yield Problem(
            "connect.pack", where,
            f"a spatial dimension of {b} steps {st} elements of {c}, not a multiple of num_slc "
            f"({of}): its words would start inside one",
            f"pad {c}'s rows to a multiple of {num_slc} elements",
        )  # fmt: skip
    loops = [(v, s_) for v, cnt, s_ in walk.temporal if cnt > 1 and s_ % num_slc]
    for v, s_ in loops:
        yield Problem(
            "connect.pack", where,
            f"loop {v} steps {s_} elements of {c}, not a multiple of num_slc ({of}): its beats "
            "would start inside a word",
            f"step it by a multiple of {num_slc} elements",
        )  # fmt: skip
    yield from _on_word(where, c, num_slc, walk.offset, of)


def _highest(g: Graph, node: Node, conn: str) -> list[int] | None:
    """Per dimension of a port's memlet the highest index it takes over the node's firing loops,
    or None when it cannot be read (connect.temporal's)."""
    m = (node.inputs | node.outputs)[conn]
    try:
        loops = firing_loops(g, node)
    except LoopError:
        return None
    symbols, out = g.bound_symbols, []
    for dim in m.subset:
        try:
            parts = parse_dim(dim, f"node {node.id}.{conn}")
            last = parts[0] if len(parts) == 1 else f"({parts[1]}) - 1"
            const, co = expr.linear(last, [lp.var for lp in loops])
            out.append(expr.evaluate(const, symbols) + sum(
                co[lp.var] * (lp.begin + (lp.count - 1) * lp.step if co[lp.var] > 0 else lp.begin)
                for lp in loops
                if lp.count
            ))  # fmt: skip
        except (expr.ExprError, ValueError):
            return None
    return out


def _reach(design: Design, node: Node, conn: str) -> Iterator[Problem]:
    """Each dimension of a port's memlet takes indices below the container's padded extent."""
    g = design.graph
    m = (node.inputs | node.outputs)[conn]
    highest = _highest(g, node, conn)
    if highest is None:
        return  # connect.temporal's
    padded = padded_shape(g, m.data)
    for d, hi in enumerate(highest):
        if hi >= padded[d]:
            yield Problem(
                "connect.pack", f"node {node.id}.{conn}",
                f"memlet {m.data}{m.subset} reaches index {hi} on dimension {d}, past its padded "
                f"extent {padded[d]} (the container's {g.containers[m.data].shape[d]}, a tail's "
                "padding included)",
            )  # fmt: skip


def _on_word(where: str, c: str, num_slc: int, offset: int, of: str) -> Iterator[Problem]:
    """A packed, sliced or wired port's walk starts on a word: its first element ``offset`` of
    ``c`` a multiple of num_slc (``of`` the dtype and packing the message names)."""
    if offset % num_slc:
        yield Problem(
            "connect.pack", where,
            f"starts at element {offset} of {c}, not on a word ({of})",
            f"start it at a multiple of {num_slc} elements",
        )  # fmt: skip


def _pack(
    where: str, c: str, dtype: str, num_slc: int, out: bool, walk: _Walk
) -> Iterator[Problem]:
    shape = list(walk.shape)
    lanes = prod(b for _, b, _ in walk.spatial)
    s0, fastest = (walk.spatial[0][1], walk.spatial[0][2]) if walk.spatial else (1, 1)
    of = f"{dtype}, num_slc = {num_slc} slices per word"
    if lanes < num_slc:  # W not dividing num_slc: neither sliced nor packed
        fits = [w for w in range(1, num_slc) if num_slc % w == 0]
        how = "packed" if out else "sliced"
        yield Problem(
            "connect.pack", where,
            f"W = {lanes} lane{'s' if lanes > 1 else ''} < num_slc = {num_slc} ({of}) and does not "
            f"divide it: a beat would fill part of a word, and only a W dividing num_slc is {how}",
            f"give the port W = {', '.join(map(str, fits))} ({how}) or a multiple of {num_slc} "
            f"(wired), or make the container {c} int64 or uint64 (one element per word)",
        )  # fmt: skip
        return
    if s0 % num_slc:
        yield Problem(
            "connect.pack", where,
            f"the fastest spatial bound S_0 = {s0} is not a multiple of num_slc ({of}): a beat's "
            "fastest lanes must fill whole words",
            f"make the fastest spatial bound a multiple of {num_slc} (the split factor in the recipe)",
        )  # fmt: skip
        return  # a loop stepping by S_0 fails only because of it: one cause, one problem
    if fastest != 1:
        yield Problem(
            "connect.pack", where,
            f"the lanes do not run along contiguous elements: the fastest spatial loop steps "
            f"{fastest} elements of {c}{shape}, not 1 ({of})",
            f"make {c} a container of 64-bit elements (int64 or uint64, one per word), or change "
            "the loop order so the lanes run along its last dimension",
        )  # fmt: skip
        return
    loops = [(f"loop {v}", s) for v, count, s in walk.temporal if count > 1]
    loops += [(f"the spatial loop over dimension {d}", s) for d, b, s in walk.spatial[1:] if b > 1]
    bad = [(name, s) for name, s in loops if s % num_slc]
    row = shape[-1] if len(shape) > 1 else None
    if bad and row is not None and row % num_slc:
        steps = ", ".join(f"{name} steps {s}" for name, s in bad)
        yield Problem(
            "connect.pack", where,
            f"row stride {row} of {c}{shape} is not a multiple of num_slc ({of}): {steps} elements, "
            "so its beats would start inside a word",
            f"pad the leading dimension to {round_up(row, num_slc)}",
        )  # fmt: skip
        return
    for name, s in bad:
        yield Problem(
            "connect.pack", where,
            f"{name} steps {s} elements of {c}, not a multiple of num_slc ({of}): its beats would "
            "start inside a word",
            f"step it by a multiple of {num_slc} elements",
        )  # fmt: skip
    yield from _on_word(where, c, num_slc, walk.offset, of)


def _packed(
    where: str, c: str, dtype: str, num_slc: int, walk: _Walk, names: set[str], out: bool = True
) -> Iterator[Problem]:
    """A packed output or a sliced input: d = num_slc / W beats to a word, so its
    beats are contiguous (the innermost of its own loops, ``names``, steps W elements), its start
    and every outer step whole words (a step of 0 re-reads them), and with an outer loop d
    divides the innermost count, since only the run's last word may be short."""
    lanes = prod(b for _, b, _ in walk.spatial)
    d_out = num_slc // lanes
    d, beats, which = ("d_out", "results", "pushes") if out else ("d_in", "pops", "pops")
    how = "packed" if out else "sliced"
    of = f"{dtype}, num_slc = {num_slc}, W = {lanes}: {how} {d} = {d_out} {beats} " + (
        "to a word" if out else "from a word"
    )
    if any(b > 1 for _, b, _ in walk.spatial[1:]) or (walk.spatial and walk.spatial[0][2] != 1):
        yield Problem(
            "connect.pack", where,
            f"the lanes do not run along contiguous elements of {c} ({of})",
            "change the loop order so the lanes run along its last dimension",
        )  # fmt: skip
        return
    loops = [(v, n, s) for v, n, s in walk.temporal if v in names and n > 1]  # outermost first
    if loops:
        v, n, s = loops[-1]
        if s != lanes:
            yield Problem(
                "connect.pack", where,
                f"loop {v} steps {s} elements of {c}, not W = {lanes}: the {which} are not "
                f"contiguous ({of})",
                f"make the {'output' if out else 'input'}'s innermost loop step {lanes} "
                f"element{'s' if lanes > 1 else ''}",
            )  # fmt: skip
            return
        if len(loops) > 1 and n % d_out:  # its outer steps fail only because of it
            yield Problem(
                "connect.pack", where,
                f"loop {v} {'pushes' if out else 'pops'} {n} {beats} per pass, not a multiple of "
                f"{d} = {d_out}: a word would end inside the pass, and only the run's last word "
                f"may be short ({of})",
                f"pad the row to {round_up(n, d_out) * lanes} elements",
            )  # fmt: skip
            return
        for v2, _, s2 in loops[:-1]:
            if s2 % num_slc:
                yield Problem(
                    "connect.pack", where,
                    f"loop {v2} steps {s2} elements of {c}, not whole words ({of})",
                    f"pad the leading dimension to {round_up(s2, num_slc)}",
                )  # fmt: skip
    yield from _on_word(where, c, num_slc, walk.offset, of)


def pad_content(g: Graph, c: str, seen: frozenset[str] = frozenset()) -> int | None | str:
    """What ``c``'s pad words hold in L1 when a fold reads them: ``pad_value`` for a
    container no accelerator writes (data.h fills its pads, the DMA moves them); for one that
    units write, the value every writer gives there, its code evaluated on its inputs' pad
    contents (dfg/pad.py's ``code_on_pads``), when each writes its whole padded extent and is
    not a fold; ``"unwritten"`` when a writer stops short of the padded extent, so the pad words
    are never written; None when it cannot say."""
    writers = [n for n in accelerated(g) if any(m.data == c for m in n.outputs.values())]
    if not writers:
        return pad_value(g, c)
    if c in seen:
        return None
    padded, got = padded_shape(g, c), set()
    for w in writers:
        conn = next(k for k, m in w.outputs.items() if m.data == c)
        highest = _highest(g, w, conn)
        if highest is None or fold_op(w) is not None:
            return None
        if any(hi + 1 < p for hi, p in zip(highest, padded, strict=True)):
            return "unwritten"
        pads = {}
        for k, m in w.inputs.items():
            v = pad_content(g, m.data, seen | {c})
            if not isinstance(v, int):
                return None
            pads[k] = v
        got.add(code_on_pads(g, w, pads))
    return got.pop() if len(got) == 1 and None not in got else None


def _connect_pad(design: Design) -> Iterable[Problem]:
    """A tail's padding is in the data, never masked by the hardware: a container an
    accelerator writes holds its pad lanes' values too, so a fold may read it through a tail on
    a loop it reduces only when those are the fold's identity (``pad_content``: dot 1 at W_mul = W_sum = 10, 0 ×
    0 = 0, add's); a producer that never writes the pad words is refused until the program
    writes the identity there; and every reader of a container must need the
    same pad."""
    g = design.graph
    nodes = accelerated(g)
    outer = {n.id: o for n, o in g.walk()}
    for c in g.containers:
        writers = [n.id for n in nodes if any(m.data == c for m in n.outputs.values())]
        for n in nodes:
            tailed = {m.attrs["var"] for m in outer[n.id] if tailed_split(m)}
            reads = [m for m in n.inputs.values() if m.data == c]
            if not (writers and tailed and fold_op(n) and reads):
                continue
            # a tail on a loop the fold's output moves with (the pixels of a copied array) gives
            # pad outputs, which land in the output's padding; only a reduced loop's tail sums pads
            summed = tailed - set().union(*(m.names for m in n.outputs.values()))
            if not any(summed & set(m.names) for m in reads):
                continue
            held = pad_content(g, c)
            identity = int(REDUCE_OPS[fold_op(n)].identity(np.dtype(g.containers[c].dtype)))
            if held == identity:
                continue
            # the program writing the identity into unwritten pads is open item 106
            item = ("; they are never written, so the program would have to write the fold's "
                    "identity there before the fold's task") if held == "unwritten" else ""  # fmt: skip
            yield Problem(
                "connect.pad", f"container {c}",
                f"is written by {', '.join(writers)} and read through a tail by the fold "
                f"{n.id}: the producer's pad lanes would reach the fold (the hardware masks "
                f"nothing{item})",
                "a size that divides W, or a split factor that divides n",
            )  # fmt: skip
        try:
            pad_value(g, c)
        except DfgError as e:
            yield Problem("connect.pad", f"container {c}", str(e).split(": ", 1)[1])


def _connect_halo(design: Design) -> Iterable[Problem]:
    """A halo names a bound unit that reads its container on its taps."""
    g = design.graph
    nodes = {n.attrs["instance"]: n for n in accelerated(g)}
    for h in halos(g):
        c, unit, ports = h.attrs["container"], h.attrs["instance"], h.attrs["ports"]
        where = f"halo {h.id}"
        n = nodes.get(unit)
        if n is None or any(n.inputs.get(p) is None or n.inputs[p].data != c for p in ports):
            yield Problem("connect.halo", where,
                          f"unit {unit} does not read {c} on {ports}; unhalo_read it and "
                          "halo_read it again on the bound unit")  # fmt: skip


def _connect_hold(design: Design) -> Iterable[Problem]:
    """A unit without a bank holds its held inputs for one H, each from its streamer."""
    g = design.graph
    linked = linked_ports(g)
    for n in accelerated(g):
        inst, where = instance_of(n), f"node {n.id}"
        if inst.params.get("rows", 1) > 1:
            continue  # a bank holds its held inputs for its rows
        try:
            loops = firing_loops(g, n)
        except LoopError:
            continue  # connect.temporal's
        try:
            hold_beats(inst, n.inputs, loops)
        except ValueError as e:
            yield Problem("connect.hold", where, str(e),
                          "interchange_map so the inputs skip the same innermost loops, or "
                          "read one as a full stream")  # fmt: skip
        for p in inst.ports:
            name = f"{n.attrs['instance']}.{p.name}"
            if name in linked and p.name in n.inputs and is_held(inst, p.name, n.inputs[p.name],
                                                                 loops):  # fmt: skip
                yield Problem(
                    "connect.hold",
                    f"{where}.{p.name}",
                    "a held input of a unit without a bank comes over a link; only "
                    "a bank's takes one",
                    f"unlink {n.inputs[p.name].data}, so its streamer reads it",
                )


def _connect_drain(design: Design) -> Iterable[Problem]:
    """A drained output's writer takes each type's beat in whole parts of its words: B parts
    the widest's w_0 words (B = min(words, w_0)), and a narrower type's w_t is a multiple of B
    or below it (its last part's channels masked); its results are not packed."""
    g = design.graph
    done = set()
    for n in accelerated(g):
        u = n.attrs["instance"]
        if not drained(n) or u in done or len(n.outputs) != 1:
            continue
        done.add(u)
        inst, (port,) = instance_of(n), n.outputs
        where = f"node {n.id}.{port}"
        for dtype in port_types(g, u, port):
            node = type_node(g, u, port, dtype)
            lanes = stream_lanes(g, node, inst, port)
            if port_per_word(g, node, port, lanes, dtype, 64) > 1:
                yield Problem("connect.drain", where, f"its {dtype} results are packed "
                              f"{lanes} lanes into a word over several pushes; a drain takes "
                              "a job's results whole", f"undrain_output {u}")  # fmt: skip
                break
        widths = [drain_load(g, type_node(g, u, port, t), inst)[0]
                  for t in port_types(g, u, port)]  # fmt: skip
        b = min(drained(n), widths[0])
        if widths[0] % b or any(w % b and w > b for w in widths[1:]):
            yield Problem("connect.drain", where, f"its beats of {widths} words do not split "
                          f"into parts of {b} words", "drain_output with words that divide "
                          f"the widest beat's {widths[0]} words and every wider one's")  # fmt: skip


def _memory_halo(design: Design) -> Iterable[Problem]:
    """A halo's container lies in L1 as contiguous rows (no pitch): its stream runs on across
    rows, the first tap's beats one run of addresses."""
    if design.memory is None:
        return
    for h in halos(design.graph):
        c, where = h.attrs["container"], f"halo {h.id}"
        lay = design.memory.layouts.get(c, {}).get("l1")
        if lay is None:
            continue
        ctx = design.context()  # against the padded shape, not the block (a pitched row's)
        flat = type(lay).contiguous(lay.base, ctx.padded(c), ctx.elem_bytes(c))
        if lay.tile or lay.strides != flat.strides:
            yield Problem("memory.halo", where,
                          f"{c}'s L1 strides {list(lay.strides)} are not contiguous "
                          f"{list(flat.strides)}; a halo's stream runs on across rows, so its "
                          "container's rows are not pitched",
                          "--set memory.passes.layout=contiguous")  # fmt: skip


def _port_spatial_bounds(design: Design, s: str, i: str, p: str) -> list[int] | None:
    """A streamer's spatial bounds as the shell resolves them (streamers.py); None if they
    cannot be read (connect.lanes reports it)."""
    sb = design.platform.spatial_bounds(s)
    if sb is not None:
        return sb
    inst = design.instances[i]
    try:
        if memlet_ordered(inst.brm):
            node = instance_nodes(design.graph)[i]
            m = (node.inputs | node.outputs)[p]
            return memlet_spatial_bounds(m, design.graph.bound_symbols, f"node {node.id}.{p}")
        return nest_spatial_bounds(inst, p)
    except ValueError:
        return None


def _connect_num_ch(design: Design) -> Iterable[Problem]:
    """A streamer entry's ``num_ch`` against the wire default W / num_slc: only that is
    placed for now; a packed output's and a sliced input's is 1."""
    g, pf = design.graph, design.platform
    for s, (i, p) in _streamers(design).items():
        num_ch = pf.num_ch(s)
        sb = None if num_ch is None else _port_spatial_bounds(design, s, i, p)
        if sb is None:
            continue
        node = instance_nodes(g)[i]
        dtype = g.containers[(node.inputs | node.outputs)[p].data].dtype
        num_slc = slices_per_word(dtype, pf.l1.width_bits)
        lanes = prod(sb)
        if per_word(dtype, lanes, pf.l1.width_bits) > 1:
            if num_ch != 1:
                what, how = ("an output", "packed") if p in node.outputs else ("an input", "sliced")
                yield Problem(
                    "connect.num_ch", f"platform.streamers.{s}.num_ch",
                    f"num_ch = {num_ch} for {what} of {lanes} lane{'s' if lanes > 1 else ''} "
                    f"of {dtype} {how} {num_slc // lanes} to a word: a {how} port has one "
                    "channel",
                    f"remove num_ch, or {_set(f'streamers.{s}.num_ch', 1)}",
                )  # fmt: skip
            continue
        if lanes % num_slc or num_ch == lanes // num_slc:  # num_slc not dividing W: pack's
            continue
        wire = lanes // num_slc
        allowed = [d for d in range(1, wire + 1) if wire % d == 0]
        listed = ", ".join(f"{d} (the wire default)" if d == wire else str(d) for d in allowed)
        yield Problem(
            "connect.num_ch", f"platform.streamers.{s}.num_ch",
            f"num_ch = {num_ch} for {lanes} lanes of {dtype} (num_slc = {num_slc}): rho = num_ch "
            f"* num_slc / W = {Fraction(num_ch * num_slc, lanes)}. Only the wire default "
            f"W / num_slc = {wire} is placed for now: rho != 1 needs the FIFO slicer, which the "
            f"flow does not place yet. With rho <= 1, num_ch may be {listed}; a value with "
            "rho > 1 never helps a unit firing once per cycle",
            f"remove num_ch, or {_set(f'streamers.{s}.num_ch', wire)}",
        )  # fmt: skip


def crossbar_inputs(platform: Platform, graph: Graph,
                    insts: dict[str, Instance]) -> tuple[int, int] | None:  # fmt: skip
    """The TCDM crossbar's inputs as the generator's cluster file gives them to SNAX-GVSoC
    (snitch_cluster.py): the accelerator's ports, its streamer sets' channels
    (``snax_tcdm_ports``, gen/csrs.py's ``channels``: num_ch summed, a shared set's movers'
    in place of its ports', streamers.py's ``set_channels``), then a port per core of the
    platform's hjson and one for AXI; as (channels, others). None when the streamers do not
    resolve (another connect check names why) or there are none. The one place the inputs are
    counted: the check below and HWCOST's crossbar cost (estimate) read it."""
    per = accelerator_channels(platform, graph, insts)
    try:
        cores = runtime_cores(platform)
    except (ValueError, DesignError):
        return None
    if not per or sum(per.values()) == 0:
        return None
    return sum(per.values()), (cores or 0) + 1


def accelerator_channels(platform: Platform, graph: Graph,
                         insts: dict[str, Instance]) -> dict[str, int] | None:  # fmt: skip
    """Each accelerator's streamer channels, the crossbar inputs ``crossbar_inputs`` sums, by
    accelerator in the graph's order; None when the streamers do not resolve."""
    try:
        return set_channels(graph, resolve(platform, graph, insts))
    except (ValueError, DesignError):
        return None


def xbar_inputs(design: Design) -> tuple[int, int] | None:
    """``crossbar_inputs`` of a design."""
    return crossbar_inputs(design.platform, design.graph, design.instances)


def xbar_by_accelerator(design: Design) -> dict[str, int] | None:
    """``accelerator_channels`` of a design."""
    return accelerator_channels(design.platform, design.graph, design.instances)


def _connect_xbar_inputs(design: Design) -> Iterable[Problem]:
    """No more crossbar inputs than the platform's ``l1.max_xbar_inputs``."""
    counted = xbar_inputs(design)
    limit = design.platform.l1.max_xbar_inputs
    if counted is None or sum(counted) <= limit:
        return
    channels, others = counted
    where = ", ".join(accelerators(design.graph)) or "graph"
    yield Problem(
        "connect.xbar_inputs", where,
        f"{channels + others} TCDM crossbar inputs, the platform takes at most {limit} "
        f"({channels} streamer channels, {others} for the core{'s' if others > 2 else ''} and AXI; "
        "l1.max_xbar_inputs, 128 as checked against SNAX's crossbar RTL)",
        "fewer lanes, or share_ports on a container between two accelerators",
    )  # fmt: skip


def _design_xbar_inputs(design: Design) -> Iterable[Problem]:
    """More crossbar inputs than the platform's ``l1.warn_xbar_inputs``: the design passes,
    its crossbar cost extrapolated beyond the tables and beyond SNAX's own crossbar."""
    counted = xbar_inputs(design)
    warn = design.platform.l1.warn_xbar_inputs
    if counted is None or sum(counted) <= warn:
        return
    channels, others = counted
    yield Problem(
        "design.xbar_inputs", ", ".join(accelerators(design.graph)) or "graph",
        f"{channels + others} TCDM crossbar inputs, above {warn} (l1.warn_xbar_inputs): beyond "
        "SNAX's own crossbar, its cost extrapolated from the tables",
        "fewer lanes, or share_ports on a container between two accelerators",
    )  # fmt: skip


def _connect_share(design: Design) -> Iterable[Problem]:
    """A shared set's ports fit its movers (streamers.py's ``shared_movers``)."""
    try:
        found = resolve(design.platform, design.graph, design.instances)
    except (ValueError, DesignError, BrmError, DfgError):
        return  # another connect check names why
    try:
        shared_movers(design.graph, found)
    except ShareError as e:
        yield Problem("share.shape", ", ".join(accelerators(design.graph)), str(e),
                      "unshare_ports on its container, or ports of one shape")  # fmt: skip


def _connect_temporal(design: Design) -> Iterable[Problem]:
    """Every map around a node is a firing loop, and every subset is affine in them.

    Each streamer gets one temporal loop per firing loop its memlet runs over
    (streamers.py): the graph says how many, not the platform.
    """
    g = design.graph
    for n in accelerated(g):
        try:
            loops = firing_loops(g, n)
        except LoopError as e:
            yield Problem("connect.temporal", f"node {n.id}", str(e))
            continue
        for conn, m in {**n.inputs, **n.outputs}.items():
            try:
                for dim in m.subset:
                    for part in parse_dim(dim, "subset")[:2]:
                        expr.linear(part, [lp.var for lp in loops])
            except expr.ExprError as e:
                yield Problem(
                    "connect.temporal", f"node {n.id}.{conn}",
                    f"subset {m.subset} is not affine in the firing loops: {e}",
                )  # fmt: skip


# =============================================================================
# Stage memory
# =============================================================================


def _memory_pin(design: Design) -> Iterable[Problem]:
    """Pins and passes name what exists; then the plan is made (unless one was given)."""
    yield from (p for p in design.load_problems if p.code.startswith("memory."))
    if design.memory_spec is None:
        return
    if design.memory is not None:  # a design point's stored plan is judged as it is
        return
    ctx = design.context()
    found = pin_problems(ctx, design.memory_spec)
    if found:
        yield from found
        return
    try:
        design.memory = plan(ctx, design.memory_spec)
    except (ValueError, KeyError, TypeError) as e:
        yield Problem("memory.pin", "memory.passes", f"the passes failed: {e}")


def _layouts(design: Design) -> Iterator[tuple[str, str, Any]]:
    if design.memory is None:
        return
    for c, mems in design.memory.layouts.items():
        for m, lay in mems.items():
            yield c, m, lay


def _memory_residency(design: Design) -> Iterable[Problem]:
    if design.memory is None:
        return
    ctx, lays = design.context(), design.memory.layouts
    for c, m, _ in _layouts(design):
        if c not in design.graph.containers:
            yield Problem("memory.residency", f"container {c}", "is not a container of the graph")
        elif m not in ctx.memories:
            yield Problem(
                "memory.residency", f"{c} in {m}", f"the platform has no {m} ({ctx.memories})"
            )
    for c, cont in design.graph.containers.items():
        if not cont.transient and not lays.get(c):
            yield Problem("memory.residency", f"container {c}", "lives in no memory")
    linked = linked_ports(design.graph)
    taps = halo_taps(design.graph)
    for n in accelerated(design.graph):
        slots = slot_connectors(n)
        for conn, mlet in {**n.inputs, **n.outputs}.items():
            if f"{n.attrs['instance']}.{conn}" in linked:  # a link: no L1, no streamer
                continue
            if f"{n.attrs['instance']}.{conn}" in taps:  # its halo's first tap is checked
                continue
            if conn in slots:  # a CSR's value: the core reads it where it lives
                continue
            if "l1" not in lays.get(mlet.data, {}):
                yield Problem(
                    "memory.residency", f"container {mlet.data}",
                    f"is read or written by {n.id}.{conn}, but has no L1 layout: "
                    "the streamers reach only the L1",
                )  # fmt: skip


def _memory_layout(design: Design) -> Iterable[Problem]:
    ctx = design.context() if design.memory is not None else None
    for c, m, lay in _layouts(design):
        if c not in design.graph.containers:
            continue
        want = ctx.shape(c)
        if tuple(lay.shape) != want:
            yield Problem(
                "memory.layout", f"{c} in {m}",
                f"shape {list(lay.shape)} is not the container's {list(want)}",
            )  # fmt: skip


def _memory_align(design: Design) -> Iterable[Problem]:
    if design.memory is None:
        return
    ctx = design.context()
    for c, m, lay in _layouts(design):
        if m != "l1":  # an L2 layout's base is the link's
            continue
        word, elem = ctx.word_bytes(m), ctx.elem_bytes(c)
        where = f"{c} in {m}"
        if lay.base % word:
            yield Problem(
                "memory.align", where, f"base {lay.base} must be a multiple of the {word}-byte word",
                f"--set memory.{c}.{m}.base={round_up(lay.base, word)}",
            )  # fmt: skip
            continue
        if any(s % elem for s in (*lay.strides, *lay.tile_strides)):
            yield Problem(
                "memory.align", where,
                f"strides {list(lay.strides)} must be multiples of the {elem}-byte element "
                f"({design.graph.containers[c].dtype})",
            )  # fmt: skip
            continue
        mems = design.memory.layouts.get(c, {})
        if "l2" not in mems:
            continue
        beat = ctx.beat_bytes
        # pads in, and a pitched row's gap (padded_rows): its block, lower.layout.over
        contiguous = type(lay).contiguous(lay.base, ctx.block(c, lay).shape, elem)
        block = ctx.block(c, lay)
        ts = block.tile_slot(elem)
        if ts is not None and ts[0] < ts[1] and not ts[0] % beat:  # tiles with gaps
            if lay.base % beat:
                yield Problem(
                    "memory.align", where,
                    f"base {lay.base} is not on a {beat}-byte beat, and the DMA moves whole beats",
                    f"--set memory.{c}.{m}.base={round_up(lay.base, beat)}",
                )  # fmt: skip
            continue
        if not block.in_order(elem):  # row-major, or tiled in order
            yield Problem(
                "memory.align", where,
                f"strides {list(lay.strides)} are not contiguous {list(contiguous.strides)}; "
                "the DMA moves a container as whole contiguous beats",
            )  # fmt: skip
        elif lay.base % beat:
            yield Problem(
                "memory.align", where,
                f"base {lay.base} is not on a {beat}-byte beat, and the DMA moves whole beats",
                f"--set memory.{c}.{m}.base={round_up(lay.base, beat)}",
            )  # fmt: skip


def _extent(lay: Any, elem_bytes: int, beat: int | None = None) -> tuple[int, int]:
    """Bytes ``[lo, hi)`` a layout of ``elem_bytes`` elements covers; with ``beat``, up to the
    end of its last beat."""
    lo, hi = lay.extent(elem_bytes)
    if beat is None or not lay.in_order(elem_bytes):  # tiles with gaps move whole tiles
        return lo, hi
    return lo, lo + moved_bytes(lay, elem_bytes, beat)


def _moved_beats(design: Design, beat: int) -> dict[str, int | None]:
    """Per container, the DMA's ``beat`` if the DMA moves it (it lives in L2 and L1), else None."""
    return {
        c: beat if "l1" in mems and "l2" in mems else None
        for c, mems in design.memory.layouts.items()
    }


def _memory_fit(design: Design) -> Iterable[Problem]:
    if design.memory is None:
        return
    ctx = design.context()
    pf = design.platform
    moved = _moved_beats(design, ctx.beat_bytes)
    for c, m, lay in _layouts(design):
        if m not in ctx.memories:
            continue
        # an L2 layout has base 0, its array's address the link's: only its size counts
        start, end = ctx.span(m) if m == "l1" else (0, pf.l2.size_bytes)
        lo, hi = _extent(ctx.block(c, lay), ctx.elem_bytes(c), moved[c])
        if lo < start or hi > end:
            pinned = (c, m) in design.memory.spec.pins()
            if m == "l1":
                l1 = pf.l1
                row = l1.n_banks * (l1.width_bits // 8)
                rows = -(-(hi - l1.base_addr) // row)
                fix = f"--set platform.l1.rows={max(rows, l1.rows)}, or tile the loop in the recipe"
                size = f"L1 is {end - start} B ({l1.n_banks} banks x {l1.rows} rows x {row // l1.n_banks} B)"  # fmt: skip
                size += f" at [{start}, {end})"
            else:
                fix = f"--set platform.l2.size_bytes={round_up(hi, pf.l2.beat_bytes)}"
                size = f"L2 is {end} B"
            if lo < start:  # below the memory's first byte (a nonzero base): only a pin moves it
                fix = (
                    f"pin it at or above {start} (--set memory.{c}.{m}.base={start + lay.base - lo})"
                    if pinned
                    else None
                )
            elif pinned:
                fix = f"pin it lower (--set memory.{c}.{m}.base=...), or {fix}"
            yield Problem("memory.fit", f"{c} in {m}", f"spans bytes [{lo}, {hi}); {size}", fix)


def runtime_cores(platform: Platform) -> int | None:
    """The cores of a platform's source hjson, whose stacks snRuntime keeps at the top of L1;
    None without one (no program runs on it) or when it is not under snax-forge's root (the
    generator reads it from its own root, and refuses one it cannot read: gen.source)."""
    if platform.hjson is None or not (ROOT / platform.hjson).is_file():
        return None
    return core_count(ROOT / platform.hjson)


def _memory_runtime(design: Design) -> Iterable[Problem]:
    if design.memory is None or "l1" not in design.context().memories:
        return
    try:
        cores = runtime_cores(design.platform)
    except DesignError as e:
        yield Problem("memory.runtime", "platform.hjson", f"cannot count its cores: {e}")
        return
    if cores is None:
        return
    top = cores * RUNTIME_STACK + RUNTIME_MARGIN
    ctx = design.context()
    start, end = ctx.span("l1")
    limit = end - top
    moved = _moved_beats(design, ctx.beat_bytes)
    for c, m, lay in _layouts(design):
        if m != "l1":
            continue
        lo, hi = _extent(ctx.block(c, lay), ctx.elem_bytes(c), moved[c])
        if hi <= limit or lo < start or hi > end:  # past the end is memory.fit's
            continue
        align = moved[c] or ctx.word_bytes(m)
        base = (limit - (hi - lo)) // align * align + lay.base - lo
        yield Problem(
            "memory.runtime", f"{c} in l1",
            f"spans bytes [{lo}, {hi}); snRuntime keeps [{limit}, {end}) at the top of L1 "
            f"({top} B: a {RUNTIME_STACK} B stack for each of the {cores} "
            f"core{'s' if cores != 1 else ''} of {design.platform.hjson}, {RUNTIME_MARGIN} B for "
            "CLS and TLS)",
            f"pin it lower (--set memory.{c}.l1.base={base})" if base >= start else None,
        )  # fmt: skip


def _memory_overlap(design: Design) -> Iterable[Problem]:
    if design.memory is None:
        return
    ctx = design.context()
    pins = design.memory.spec.pins()
    moved = _moved_beats(design, ctx.beat_bytes)
    life = lifetimes(design.graph)
    for m in ("l1",):  # L2 holds data.h's arrays, which the link places apart
        items = [(c, lay) for c, mm, lay in _layouts(design) if mm == m]
        for (a, la), (b, lb) in _pairs(items):
            if apart(life[a], life[b]):  # no step uses both: LOWER orders them
                continue
            ea, eb = ctx.elem_bytes(a), ctx.elem_bytes(b)
            la, lb = ctx.block(a, la), ctx.block(b, lb)  # a tail's pads take memory
            alo, ahi = _extent(la, ea, moved[a])
            blo, bhi = _extent(lb, eb, moved[b])
            if alo >= bhi or blo >= ahi:
                continue
            shared = _shared(la, lb, ea, eb, moved[a], moved[b])
            if not shared:
                continue
            pinned = [x for x in (a, b) if (x, m) in pins]
            fix = None
            if pinned:
                order = list(design.memory.changes)
                p = max(pinned, key=lambda x: order.index(f"{x}.{m}.base"))  # the latest pin
                end = max(
                    _extent(ctx.block(x, lay), ctx.elem_bytes(x))[1]
                    for x, mm, lay in _layouts(design)
                    if mm == m
                )
                free = round_up(end, ctx.beat_bytes)
                fix = (
                    f"move the pin past everything: --set memory.{p}.{m}.base={free}, or remove it"
                )
            yield Problem(
                "memory.overlap", f"{a} and {b} in {m}",
                f"share {shared} bytes: {a} [{alo}, {ahi}), {b} [{blo}, {bhi})"
                + (f"; pinned: {', '.join(pinned)}" if pinned else ""),
                fix,
            )  # fmt: skip


def _pairs(items: list[Any]) -> Iterator[tuple[Any, Any]]:
    for i, x in enumerate(items):
        for y in items[i + 1 :]:
            yield x, y


def _shared(
    la: Any, lb: Any, elem_a: int, elem_b: int, beat_a: int | None = None,
    beat_b: int | None = None,
) -> int:  # fmt: skip
    """Bytes two layouts both use (each element its ``elem_*`` bytes; a moved one's padding
    too)."""
    import numpy as np

    def byte_addrs(lay: Any, elem: int, beat: int | None) -> Any:
        if beat is not None and lay.in_order(elem):  # the DMA writes the whole last beat
            return np.arange(lay.base, lay.base + moved_bytes(lay, elem, beat))
        idx = np.indices(lay.shape).reshape(len(lay.shape), -1).T
        return (lay.address(idx)[:, None] + np.arange(elem)).ravel()

    return int(np.intersect1d(byte_addrs(la, elem_a, beat_a), byte_addrs(lb, elem_b, beat_b)).size)


for _code, _stage, _fn in (
    ("platform.load", "platform", _platform_load),
    ("platform.l2", "platform", _platform_l2),
    ("platform.banks", "platform", _platform_banks),
    ("design.schedule", "platform", _design_schedule),
    ("design.data", "platform", _design_data),
    ("design.narrow_mul", "platform", _design_narrow_mul),
    ("graph.load", "graph", _graph_load),
    ("graph.symbols", "graph", _graph_symbols),
    ("graph.unbound", "graph", _graph_unbound),
    ("graph.brm", "graph", _graph_brm),
    ("graph.instance", "graph", _graph_instance),
    ("connect.streamer_key", "connect", _connect_streamer_key),
    ("connect.derived", "connect", _connect_derived),
    ("connect.lanes", "connect", _connect_lanes),
    ("connect.dtype", "connect", _connect_dtype),
    ("connect.beat", "connect", _connect_beat),
    ("connect.pack", "connect", _connect_pack),
    ("connect.pad", "connect", _connect_pad),
    ("connect.halo", "connect", _connect_halo),
    ("connect.hold", "connect", _connect_hold),
    ("connect.drain", "connect", _connect_drain),
    ("connect.num_ch", "connect", _connect_num_ch),
    ("share.shape", "connect", _connect_share),
    ("connect.xbar_inputs", "connect", _connect_xbar_inputs),
    ("connect.temporal", "connect", _connect_temporal),
    ("memory.pin", "memory", _memory_pin),
    ("memory.residency", "memory", _memory_residency),
    ("memory.layout", "memory", _memory_layout),
    ("memory.align", "memory", _memory_align),
    ("memory.pack", "memory", _memory_pack),
    ("memory.halo", "memory", _memory_halo),
    ("memory.fit", "memory", _memory_fit),
    ("memory.runtime", "memory", _memory_runtime),
    ("memory.overlap", "memory", _memory_overlap),
):
    register_check(_code, _stage, _fn)


# =============================================================================
# Notes
# =============================================================================


def _design_serial_one_lane(design: Design) -> Iterable[Problem]:
    """A unit bound to SerialAccumulate at lanes 1: it reads its one lane per beat, the work of
    TreeAccumulate at lanes 1 (dot 4's shape), so valid but with no reason to exist."""
    for name, inst in design.instances.items():
        b = inst.impl.binding or {}
        if b.get("datapath") != "SerialAccumulate" or inst.value(b["args"]["lanes"]) != 1:
            continue
        tree = "chisel_adder_tree"  # accumulate's TreeAccumulate at W lanes
        yield Problem("design.serial_one_lane", name,
                      "SerialAccumulate at lanes 1 reads one lane per beat, the same work as "
                      "TreeAccumulate at lanes 1",
                      f"bind {tree}" if tree in inst.brm.implementations else None)  # fmt: skip


def _char_missing(design: Design) -> Iterable[Problem]:
    """A bound unit or a buffer link the estimate's technology does not characterize
    (snax_forge/char/'s ``lookup`` None): its cost counts its comb part as 0."""
    from snax_forge.char import DEFAULT_TECH, load, lookup
    from snax_forge.estimate.cycles import datapath_blocks

    table = load(DEFAULT_TECH)
    for name, b in datapath_blocks(design.graph).items():
        p = b.params
        if b.datapath is None or (p and lookup(table, b.datapath, p, p["lanes"], p.get("depth"))):
            continue
        at = f" at lanes {p['lanes']}" if "lanes" in p else ""
        at += f" (depth {p['depth']})" if "depth" in p else ""
        yield Problem("char.missing", name, f"not characterized: {b.datapath}{at} on {table.tech}")


def _cost_extrapolated(design: Design) -> Iterable[Problem]:
    """A streamer or the crossbar priced outside HWCOST's tables' grid (snax_forge/char/
    tables.py): its cost is extrapolated along the axes named; and an L1 bank the table
    does not hold, costed 0."""
    from snax_forge.char import DEFAULT_TECH
    from snax_forge.char.tables import bank, load_costs

    costs, pf = load_costs(DEFAULT_TECH), design.platform
    if costs is None or pf is None:
        return
    from .streamers import instances as graph_instances

    try:
        insts = design.instances or graph_instances(design.graph)
        found = resolve(pf, design.graph, insts)
    except (ValueError, DesignError, BrmError, DfgError):
        return

    def outside(axes: dict[str, tuple[int, ...]], q: dict[str, int]) -> list[str]:
        return [f"{a} {v} (grid {axes[a][0]}–{axes[a][-1]})" for a, v in q.items()
                if not axes[a][0] <= v <= axes[a][-1]]  # fmt: skip

    for s in found.values():
        q = {"depth": s.options.fifo_depth, "loops": s.temporal_dims, "channels": s.num_ch}
        if off := outside(costs.streamer.axes, q):
            yield Problem("cost.extrapolated", s.name,
                          f"streamer outside the table's grid on {', '.join(off)}: its cost "
                          f"extrapolated on {costs.tech}")  # fmt: skip
    counted = crossbar_inputs(pf, design.graph, insts)
    if counted is not None:
        q = {"inputs": sum(counted), "banks": pf.l1.n_banks}
        if off := outside(costs.xbar.axes, q):
            yield Problem("cost.extrapolated", "crossbar",
                          f"crossbar outside the table's grid on {', '.join(off)}: its cost "
                          f"extrapolated on {costs.tech}")  # fmt: skip
    if bank(costs, pf.l1.rows, pf.l1.width_bits) is None:
        yield Problem("cost.extrapolated", "platform.l1",
                      f"no {pf.l1.rows} × {pf.l1.width_bits} bank in {costs.tech}'s table, which "
                      "is never interpolated: the memory costed 0")  # fmt: skip


register_note("design.serial_one_lane", _design_serial_one_lane)
register_note("design.xbar_inputs", _design_xbar_inputs)
register_note("char.missing", _char_missing)
register_note("cost.extrapolated", _cost_extrapolated)
