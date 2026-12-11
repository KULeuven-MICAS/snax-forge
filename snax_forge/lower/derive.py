"""Design point -> task list.

``task_list`` derives the task list (tasks.py) from a design point and decides nothing; what it
derives, loads, streamer and idle-mover tasks, accelerator tasks, serial syncs, starts, stores
and the final syncs, is CONTRACTS, "Task list" (its "Derived" part). Each accelerated node is
one tile: every map around it is a temporal firing loop (``unit_firings``). Every configure and
sync uses the platform's ``wait_mode``; a load moves the whole layout as contiguous beats, a
``transpose`` node (data_transpose's copy, rank 2) is ``transpose_<dst>``, one L1-to-L1 burst per
element, where its first reader's loads are (``copy``).

``memlet_values`` gives a streamer task's values from a memlet and the container's L1 layout:
base ``layout.base + sum_d (c_d + sum_k a_dk * b_k) * strides[d]`` for firing loops ``v_k``
(begin ``b_k``, step ``s_k``); one temporal loop per firing loop, innermost first, stride
``sum_d a_dk * s_k * strides[d]``; one spatial loop per range dimension, the last range first.
The spatial bounds must be the streamer's, and for an ``affine`` BRM the addresses visited beat
by beat (``addresses``) must be the nest's through the same layout (streams.py). A packed
output's writer and a sliced input's reader move words (``packed_values``). The design point's ``schedule``
orders the accelerators: ``serial`` adds ``serial_syncs``, ``sequential`` a sync after every
start (``sequential``); ``pipeline`` moves the stores past other accelerators' starts
(``later_stores``), and ``pipeline_compute`` also gathers the starts with only loads to wait for
(``gathered``). A ``LowerError`` names what does not fit.
"""

from __future__ import annotations

from dataclasses import replace
from math import prod
from typing import TYPE_CHECKING, Any

import numpy as np

from snax_forge import expr
from snax_forge.brm import SEED, Instance, memlet_ordered
from snax_forge.design.memory import MemoryContext, lifetimes
from snax_forge.design.streamers import (
    TAIL_OF,
    Loop,
    accelerated,
    accelerator_of,
    accelerators,
    copy_loops,
    drain_load,
    drained,
    firing_loops,
    group_runs,
    halo_of,
    held_seed,
    hold_beats,
    instances,
    mover_strides,
    no_streamer,
    port_loops,
    seed_fold,
    slices_per_word,
    streamer_name,
    type_bounds,
    word_bounds,
)
from snax_forge.design.streamers import groups as unit_groups
from snax_forge.dfg import DfgError, Graph, Memlet, Node, named_rates
from snax_forge.dfg.execute import carried_ports
from snax_forge.dfg.pad import padded_shape
from snax_forge.dfg.subset import parse_dim

from .c import fold_rate
from .layout import Layout, dma_side, moved_bytes, over
from .streams import StreamError, in_words, streamer_values
from .tasks import Configure, Start, Sync, TaskList

if TYPE_CHECKING:
    from snax_forge.design.point import DesignPoint


class LowerError(ValueError):
    """A design point whose task list cannot be derived; the message names the node."""


def memlet_values(
    m: Memlet, loops: list[Loop], layout: Layout, symbols: dict[str, int], what: str,
    num_slc: int = 1, copies: list[Loop] | None = None, itemsize: int = 1,
) -> tuple[dict[str, Any], list[int]]:  # fmt: skip
    """A streamer's values for memlet ``m`` over ``loops``, in words as streams.py's (the
    fastest spatial stride a channel's, ``num_slc`` elements on); and its spatial bounds, in
    elements, fastest first. With ``copies``, the unit's copy loops, the beat spans the copies
    the memlet uses too, its dimensions by stride as ``port_shape`` orders them, a leading
    1 when none is contiguous (``itemsize`` bytes)."""
    copies = copies or []
    names = [lp.var for lp in loops] + [lp.var for lp in copies]
    base = layout.base
    tstrides = [0] * len(loops)
    spatial: list[tuple[int, int]] = []
    cdims: list[tuple[int, int]] = []  # (count, byte stride) of each copy the memlet uses
    for d, dim in enumerate(m.subset):
        parts = parse_dim(dim, what)
        try:
            const, co = expr.linear(parts[0], names)
        except expr.ExprError as e:
            raise LowerError(f"{what}: {dim!r} is not affine in {names}: {e}") from None
        start = expr.evaluate(const, symbols) + sum(co[lp.var] * lp.begin
                                                    for lp in [*loops, *copies])  # fmt: skip
        # NB (D218): a tiled dimension moves whole tiles (a step of whole tiles) or inside one
        part = layout.parts()[d]
        t, outer, inner = part
        base += (start // t) * outer + (start % t) * inner if layout.tile else start * inner
        reach = start % t  # the furthest element inside the tile a beat or loop takes
        for i, lp in enumerate(loops):
            st, r = _tiled_stride(co[lp.var] * lp.step, lp.count, part, bool(layout.tile))
            tstrides[i] += st
            reach += r
        for lp in copies:
            if co[lp.var]:
                st, r = _tiled_stride(int(co[lp.var]) * lp.step, lp.count, part, bool(layout.tile))
                cdims.append((lp.count, int(st)))
                reach += r
        if len(parts) == 3:
            _, end_co = expr.linear(parts[1], names)
            if end_co != co:
                raise LowerError(f"{what}: range {dim!r} changes length with {names}")
            length = expr.evaluate(expr.linear(f"({parts[1]}) - ({parts[0]})", names)[0], symbols)
            lanes = len(range(0, length, parts[2]))
            st, r = _tiled_stride(parts[2], lanes, part, bool(layout.tile))
            spatial.append((lanes, st))
            reach += r
        if layout.tile and reach >= t:
            raise LowerError(
                f"{what}: {dim!r} runs across the tiles of {m.data}'s tiled layout (tile "
                f"{list(layout.tile)}): a beat or a loop inside a tile must stay in it",
            )
    temporal = list(zip([lp.count for lp in loops], tstrides, strict=True))[::-1]
    if not temporal:
        temporal = [(1, 0)]  # one beat
    fastest = spatial[::-1]
    if cdims:  # a distributed port: lanes and copies by stride
        fastest = sorted([d for d in [*spatial, *cdims] if d[0] > 1] or [(1, itemsize)],
                         key=lambda d: abs(d[1]))  # fmt: skip
        if abs(fastest[0][1]) != itemsize:
            fastest = [(1, itemsize), *fastest]
    values = {
        "base": base,
        "temporal_bounds": [b for b, _ in temporal],
        "temporal_strides": [s for _, s in temporal],
        "spatial_strides": in_words([s for _, s in fastest], num_slc),
    }
    return values, [b for b, _ in fastest]


def _tiled_stride(delta: int, count: int, part: tuple[int, int, int],
                  tiled: bool) -> tuple[int, int]:  # fmt: skip
    """A step of ``delta`` elements along a dimension laid out as ``part`` (tile extent, stride
    between tiles, inside one; ``Layout.parts``), taken ``count`` times: its byte stride and how
    far inside the tile it reaches (0 for a step of whole tiles)."""
    t, outer, inner = part
    if not tiled or not delta:
        return delta * inner, 0
    if delta % t == 0:
        return delta // t * outer, 0
    return delta * inner, abs(delta) * (count - 1)


def packed_values(values: dict[str, Any], d: int) -> dict[str, Any]:
    """A packed output's writer values, or a sliced input's reader values (CONTRACTS, "Task
    list"): its innermost loop of more than one beat, (n, s), becomes (ceil(n / d), d * s), one
    word per d beats (d_out pushes, d_in pops); the outer loops and the base stay (connect.pack
    checked that they are whole words)."""
    bounds, strides = list(values["temporal_bounds"]), list(values["temporal_strides"])
    k = next((i for i, n in enumerate(bounds) if n > 1), None)  # innermost first
    if k is not None:
        bounds[k], strides[k] = -(-bounds[k] // d), strides[k] * d
    return {**values, "temporal_bounds": bounds, "temporal_strides": strides}


def halo_values(values: dict[str, Any], halo: Node, dtype: str, what: str) -> dict[str, Any]:
    """A halo's stream: its first tap's beats as one loop, each beat W elements on from
    the one before (CONTRACTS, "Task list"); the link flushes its last H windows itself. A
    first tap whose beats do not follow each other is a ``LowerError``."""
    bounds = values["temporal_bounds"]
    step = halo.attrs["lanes"] * np.dtype(dtype).itemsize
    starts = addresses({**values, "spatial_strides": []}, [])[:, 0]
    if len(starts) > 1 and not np.array_equal(np.diff(starts), np.full(len(starts) - 1, step)):
        raise LowerError(f"{what}: the halo's beats start at {starts[:4].tolist()}...; a halo's "
                         f"stream takes one beat after another, {step} bytes apart")  # fmt: skip
    beats = int(np.prod(bounds)) if bounds else 1
    return {**values, "temporal_bounds": [beats], "temporal_strides": [step]}


def addresses(values: dict[str, Any], spatial_bounds: list[int]) -> np.ndarray:
    """The byte addresses a streamer's values visit, beat by beat: (beats, lanes). For a packed
    port give the bounds in channels (the fastest S_0 / num_slc): each address is then a word."""
    t = list(zip(values["temporal_bounds"], values["temporal_strides"], strict=True))[::-1]
    s = list(zip(spatial_bounds, values["spatial_strides"], strict=True))[::-1]
    grid = np.full([b for b, _ in t] + [b for b, _ in s], values["base"], dtype=np.int64)
    for axis, (b, stride) in enumerate(t + s):
        shape = [1] * grid.ndim
        shape[axis] = b
        grid = grid + (np.arange(b) * stride).reshape(shape)
    lanes = int(np.prod([b for b, _ in s])) if s else 1
    return grid.reshape(-1, lanes)


def task_list(point: DesignPoint) -> TaskList:
    """The task list of a design point under its schedule; see the module doc. Raises
    LowerError."""
    tasks = _Derivation(point).run()
    if point.schedule == "serial":
        return serial_syncs(tasks, point)
    if point.schedule == "sequential":
        return sequential(tasks)
    tasks = later_stores(tasks, point)
    return gathered(tasks, point) if point.schedule == "pipeline_compute" else tasks


def accelerator_components(point: DesignPoint) -> dict[str, str]:
    """Each component an accelerator task runs on (a unit, or a linked group) -> its
    accelerator, the streamer set it is in."""
    group = {u: k for k, units in unit_groups(point.graph).items() for u in units}
    out: dict[str, str] = {}
    for acc, units in accelerators(point.graph).items():
        for u in units:
            out[u] = out[group[u]] = acc
    return out


# Accelerators run in series: the next one is configured while the current one runs and
# started after a sync on it.
def serial_syncs(tasks: TaskList, point: DesignPoint) -> TaskList:
    """``tasks`` with the serial syncs (CONTRACTS, "Task list"): before each start of an accelerator
    task whose accelerator is not the previous accelerator task's, a ``sync`` on that previous
    task, in its ``wait_mode``, unless an ``after`` of the start's tasks holds it, or a sync on it
    comes after its start already. The configures stay where they are, before the sync."""
    acc_of = accelerator_components(point)
    conf = tasks.configured()
    steps: list[Any] = []
    prev: tuple[str, str] | None = None  # (accelerator, its accelerator task)
    synced: set[str] = set()
    for step in tasks.steps:
        if isinstance(step, Sync):
            synced.add(step.task)
        if isinstance(step, Start):
            accel = [t for t in step.tasks if conf[t].type == "accel"]
            if accel:
                acc = acc_of[conf[accel[0]].component]
                after = {a for t in step.tasks for a in conf[t].after}
                if prev is not None and prev[0] != acc and prev[1] not in after | synced:
                    steps.append(Sync(prev[1], conf[prev[1]].wait_mode))
                    synced.add(prev[1])
                prev = (acc, accel[0])
        steps.append(step)
    return TaskList(tasks.name, steps)


def sequential(tasks: TaskList) -> TaskList:
    """``tasks`` with a sync right after every start (CONTRACTS, "Task list"): on its
    accelerator task, else its last task (a DMA's), so each step, configures included, begins
    after the previous one has ended. A later sync on a task already synced is left out."""
    conf = tasks.configured()
    steps: list[Any] = []
    synced: set[str] = set()
    for step in tasks.steps:
        if isinstance(step, Sync) and step.task in synced:
            continue
        steps.append(step)
        if isinstance(step, Start):
            t = next((t for t in step.tasks if conf[t].type == "accel"), step.tasks[-1])
            steps.append(Sync(t, conf[t].wait_mode))
            synced.update(step.tasks)
    return TaskList(tasks.name, steps)


def _task_accelerator(point: DesignPoint, conf: dict[str, Configure]) -> dict[str, str]:
    """Each streamer and accelerator task -> its accelerator."""
    acc_of = accelerator_components(point)
    out = {}
    for t, c in conf.items():
        if c.type == "accel":
            out[t] = acc_of[c.component]
        elif c.type == "streamer":
            out[t] = acc_of[point.streamers[c.component].instance]
    return out


def _store(step: Any) -> bool:
    return isinstance(step, Configure) and step.type == "dma" and \
        step.values["direction"] == "l1_to_l2"  # fmt: skip


def _accel_start(step: Any, conf: dict[str, Configure]) -> bool:
    return isinstance(step, Start) and any(conf[t].type == "accel" for t in step.tasks)


# NB (D179): a store waits for its writer, so before another accelerator's start it would hold
# that start until the writer's accelerator ends.
def later_stores(tasks: TaskList, point: DesignPoint) -> TaskList:
    """``tasks`` with each store (its configure and start) moved past the later accelerators'
    blocks (their loads, configures and start) until a block of its own accelerator, which waits
    for the same run anyway, else to before the final syncs (CONTRACTS, "Task list"). A store is
    of a container's last write, so nothing after it writes that container in L1."""
    conf = tasks.configured()
    acc = _task_accelerator(point, conf)
    steps = tasks.steps
    next_acc: list[str | None] = [None] * (len(steps) + 1)  # the next accelerator start's
    for i in range(len(steps) - 1, -1, -1):
        s = steps[i]
        next_acc[i] = acc[next(t for t in s.tasks if t in acc)] if _accel_start(s, conf) \
            else next_acc[i + 1]  # fmt: skip
    out: list[Any] = []
    pending: list[tuple[str, list[Any]]] = []  # (its writer's accelerator, configure and start)

    def flush(own: str | None = None, needed: frozenset[str] = frozenset()) -> None:
        """Out with the pending stores of accelerator ``own`` and those ``needed`` names; with
        no ``own``, every one."""
        nonlocal pending
        go = [own is None or a == own or pair[0].task_name in needed for a, pair in pending]
        out.extend(x for (_, pair), g in zip(pending, go, strict=True) if g for x in pair)
        pending = [p for p, g in zip(pending, go, strict=True) if not g]

    i = 0
    while i < len(steps):
        s = steps[i]
        if _store(s) and i + 1 < len(steps) and steps[i + 1] == Start([s.task_name]):
            pending.append((acc[s.after[0]], [s, steps[i + 1]]))
            i += 2
            continue
        if isinstance(s, Sync) or next_acc[i] is None:
            flush()
        else:
            flush(next_acc[i], frozenset(s.after) if isinstance(s, Configure) else frozenset())
        out.append(s)
        i += 1
    flush()
    return TaskList(tasks.name, out)


def gathered(tasks: TaskList, point: DesignPoint) -> TaskList:
    """``tasks`` (``later_stores``'s) with the starts that have only loads to wait for gathered
    (CONTRACTS, "Task list"): a block is the steps up to an accelerator start; consecutive blocks
    whose tasks' ``after`` are DMA tasks only, with no store or sync among them (the first may
    open with stores) and no component in common, run as their loads, then their configures,
    then their starts back to back. A block with nothing to gather with stays as it is."""
    conf = tasks.configured()
    blocks: list[list[Any]] = [[]]
    for s in tasks.steps:
        blocks[-1].append(s)
        if _accel_start(s, conf):
            blocks.append([])
    tail = blocks.pop()

    def head(b: list[Any]) -> int:  # the stores before its first load or configure
        return next(k for k, s in enumerate(b) if isinstance(s, Configure) and not _store(s))

    def gatherable(b: list[Any]) -> bool:
        body = b[head(b) :]
        return not any(isinstance(s, Sync) or _store(s) for s in body) and all(
            conf[a].type == "dma" for s in body if isinstance(s, Configure) for a in s.after
        )

    def comps(b: list[Any]) -> set[str]:
        return {s.component for s in b if isinstance(s, Configure) and s.type != "dma"}

    runs: list[list[list[Any]]] = []
    for b in blocks:
        last = runs[-1] if runs else None
        if (last is not None and gatherable(last[0]) and gatherable(b) and head(b) == 0
                and not comps(b) & set().union(*map(comps, last))):  # fmt: skip
            last.append(b)
        else:
            runs.append([b])
    out: list[Any] = []
    for run in runs:
        if len(run) == 1:
            out += run[0]
            continue
        out += run[0][: head(run[0])]
        bodies = [b[head(b) :] for b in run]
        loads = {t for b in bodies for s in b if isinstance(s, Configure) and s.type == "dma"
                 for t in [s.task_name]}  # fmt: skip
        out += [s for b in bodies for s in b if (isinstance(s, Configure) and s.task_name in loads)
                or (isinstance(s, Start) and set(s.tasks) <= loads)]  # fmt: skip
        out += [s for b in bodies for s in b
                if isinstance(s, Configure) and s.task_name not in loads]  # fmt: skip
        out += [s for b in bodies for s in b if _accel_start(s, conf)]
    return TaskList(tasks.name, out + tail)


def unit_firings(g: Graph, node: Node, inst: Instance) -> tuple[dict[str, Any], list[Loop]]:
    """An accelerated node's accelerator values, its firings n and its named rates, and
    its firing loops; the estimate reads the same. Raises LowerError."""
    what = f"node {node.id}"
    try:
        loops = firing_loops(g, node)
    except ValueError as e:
        raise LowerError(f"{what}: {e}") from None
    memlets = {**node.inputs, **node.outputs}
    try:  # named rates from the loops a memlet does not use, as REF and bind do
        rates = named_rates(
            {p.name: (memlets[p.name], p.rate) for p in inst.ports},
            [(lp.var, lp.count) for lp in loops],
            what,
            {
                p.name: inst.params["rows"]
                for p in inst.ports
                if (p.direction == "out" or p.name == SEED) and inst.params.get("rows", 1) > 1
            },  # a bank, its seed a beat a row
            carried_ports(node),  # a carried unit's seed and output revisit
        )
    except DfgError as e:
        raise LowerError(str(e)) from None
    out = {"n": prod(lp.count for lp in loops)} | rates
    if node.attrs.get("carry"):  # the jobs before the first revisit
        out["carry"] = carry_jobs(node, inst, loops, out, what)
    if held_seed(node):  # the jobs one load of a held seed starts
        out["seed_jobs"] = seed_jobs(node, inst, loops, out, what)
    try:  # NB (D227): a unit without a bank keeps its held inputs H firings, per task
        hold = hold_beats(inst, dict(node.inputs), loops)
    except ValueError as e:
        raise LowerError(f"{what}: {e}") from None
    return out | ({"hold": hold} if hold > 1 else {}), loops


# NB (D226): the unit takes its held seed's parts on the first job of every SEED_JOBS jobs,
# so the loads its streamer makes must split its jobs evenly.
def seed_jobs(node: Node, inst: Instance, loops: list[Loop], values: dict[str, Any],
              what: str) -> int:  # fmt: skip
    """A held seed's jobs per load: the unit's jobs over the loads its streamer makes, one per
    value of the loops it is read under (``port_loops``)."""
    rate = fold_rate(inst)
    jobs = values["n"] // (values[rate] if rate else 1)
    mine = port_loops(inst, SEED, node.inputs[SEED], loops, False, seed_fold(node), True)
    loads = prod(lp.count for lp in mine)
    if not loads or jobs % loads:
        raise LowerError(f"{what}: its held seed loads {loads} times over {jobs} jobs; a load "
                         "must start whole jobs: interchange_map the seed's loops outermost")  # fmt: skip
    return jobs // loads


def held_values(values: dict[str, Any], sb: list[int], parts: int, itemsize: int, num_slc: int,
                what: str) -> tuple[dict[str, Any], list[int]]:  # fmt: skip
    """A held seed's or a drained output's streamer values: its beat of ``sb`` elements, one
    run of whole words in L1, moved in ``parts`` parts, an innermost loop of ``parts`` steps of
    one part each (CONTRACTS, "Task list")."""
    n = int(np.prod(sb)) if sb else 1
    if len([b for b in sb if b > 1]) > 1 or (
        n > num_slc and values["spatial_strides"][0] != num_slc * itemsize
    ):
        raise LowerError(f"{what}: a beat in parts must be one run of words in L1, got "
                         f"bounds {sb} at strides {values['spatial_strides']}")  # fmt: skip
    if n % parts:
        raise LowerError(f"{what}: a beat of {n} elements does not split into {parts} parts; "
                         "hold_seed or drain_output with words that divide it")  # fmt: skip
    k = n // parts
    tb, ts = values["temporal_bounds"], values["temporal_strides"]
    if tb == [1]:  # read under no loop: the parts alone
        tb, ts = [], []
    return {**values, "temporal_bounds": [parts, *tb], "temporal_strides": [k * itemsize, *ts],
            "spatial_strides": values["spatial_strides"][:1]}, [k]  # fmt: skip


def carry_jobs(node: Node, inst: Instance, loops: list[Loop], values: dict[str, Any],
               what: str) -> int:  # fmt: skip
    """A carried unit's jobs before its output's first revisit: its jobs over the counts
    of the loops outside every one its output uses. A loop that revisits it between two it uses
    is refused: the unit would take the identity on jobs that are not a block at the start."""
    (m,) = node.outputs.values()
    used = [i for i, lp in enumerate(loops) if lp.var in m.names]
    inner = [lp.var for lp in loops[used[0] : used[-1]] if lp.var not in m.names]
    if inner:
        raise LowerError(f"{what}: its carried output {m.data} skips loop {inner[0]!r} between "
                         "loops it uses; interchange_map the strip loops outermost")  # fmt: skip
    rate = next((p.rate for p in inst.ports if p.direction == "out" and isinstance(p.rate, str)),
                None)  # fmt: skip
    jobs = values["n"] // (values[rate] if rate else 1)
    return jobs // prod(lp.count for lp in loops[: used[0]])


class _Derivation:
    """``task_list``'s state while it walks the accelerated nodes: the steps so far and, per
    container, the task that last put it in L1, the readers since, and the task that leaves it
    in its last memory. Each group of units is one pass of loads, streamers, the accelerator
    task and stores (``group``)."""

    def __init__(self, point: DesignPoint) -> None:
        g = point.graph
        self.point, self.g, self.pf, self.plan = point, g, point.platform, point.memory
        self.symbols = g.bound_symbols
        self.insts = instances(g)
        self.mode = self.pf.wait_mode
        self.beat = self.pf.l1.wide_bits // 8
        self.nodes = accelerated(g)
        self.groups = accelerators(g)
        self.group_of = {u: k for k, units in unit_groups(g).items() for u in units}
        self.linked = {k: units for k, units in unit_groups(g).items() if len(units) > 1}
        self.runs = {
            m.id: run for runs in group_runs(g).values() for run in runs for m in run.values()
        }  # a linked group's runs
        self.linked_ports = no_streamer(g)  # a link's ports and a fork's but its first
        self.last_write = {m.data: n.id for n in self.nodes for m in n.outputs.values()}
        self.steps: list[Any] = []
        self.in_l1: dict[str, str] = {}  # container -> task that last put it in L1
        self.readers: dict[str, list[str]] = {}  # container -> reader tasks since that
        self.final: dict[str, str] = {}  # container -> task that leaves it in its last memory
        self.copies = {m.data: t for t, _ in g.walk() if t.kind == "transpose"
                       for m in t.outputs.values()}  # fmt: skip
        self.kept = self.kept_by_load()  # loaded before their first write
        self.touched: dict[str, list[str]] = {}  # container -> every task on it so far
        self.takes = self.taken_over()  # container -> the earlier ones whose L1 bytes it takes

    def run(self) -> TaskList:
        done: set[str] = set()
        for n in self.nodes:
            group = self.group_of[n.attrs["instance"]]
            if n.id in done:  # a linked group's units are one task, at its first node
                continue
            members = self.linked.get(group)
            self.run_nodes = None
            if members is not None:  # one run of the group: the nodes its links join
                self.run_nodes = self.runs[n.id]
                done.update(m.id for m in self.run_nodes.values())
            self.group(n, group, members)
        for c, cont in self.g.containers.items():
            if c in self.final and not cont.transient:
                self.steps.append(Sync(self.final[c], self.mode))
        return TaskList(self.point.name, self.steps)

    def group(self, n: Any, group: str, members: list[str] | None) -> None:
        """One group's steps, at its first node ``n``: loads, streamers, the accelerator task,
        then the writes in L1 and the stores."""
        unit_nodes = [n] if members is None else [self.unit_node(u) for u in members]
        starts, unit_loops = self.firings(unit_nodes)
        for un in unit_nodes:
            self.carry_gap(un, starts[un.attrs["instance"]])
        self.loads(unit_nodes)
        own = self.streamers(unit_nodes, starts, unit_loops)
        values = {u: v | self.slot_values(un) | self.type_values(un)
                  for (u, v), un in zip(starts.items(), unit_nodes, strict=True)}  # fmt: skip
        self.accelerator(n, group, members, values, own)
        self.stores(unit_nodes, own)

    # -- helpers ----------------------------------------------------------------------------
    run_nodes: dict[str, Any] | None = None

    @staticmethod
    def as_run(values: dict[str, Any], sb: list[int], s: Any,
               what: str) -> tuple[dict[str, Any], list[int]]:  # fmt: skip
        """A task of a shared instance whose lanes run over another number of maps than
        the streamer's first task's: its lanes as a run of words, laid on the streamer's
        dimensions with nested strides as a shared mover lays a user of another shape."""
        mine = [sb[0] // s.num_slc, *sb[1:]] if sb and sb[0] % s.num_slc == 0 else None
        if mine is None or prod(sb) != prod(s.spatial_bounds) or max(s.d_out, s.d_in) > 1:
            raise LowerError(f"{what}: the memlet gives spatial bounds {sb}, streamer {s.name} "
                             f"has {list(s.spatial_bounds)}")  # fmt: skip
        try:
            strides = mover_strides(mine, values["spatial_strides"], word_bounds(s))
        except ValueError as e:
            raise LowerError(f"{what}: {e}") from None
        return {**values, "spatial_strides": strides}, list(s.spatial_bounds)

    def taken_over(self) -> dict[str, list[str]]:
        """Per container, the containers it shares no step with whose L1 bytes its own meet: a
        placement that reuses a dead container's bytes. Empty when every container has
        bytes of its own."""
        life = lifetimes(self.g)
        span: dict[str, tuple[int, int]] = {}
        for c in self.g.containers:
            lay = self.layout(c, "l1")
            if lay is None:
                continue
            elem = np.dtype(self.g.containers[c].dtype).itemsize
            lay = over(lay, padded_shape(self.g, c))
            lo, hi = lay.extent(elem)
            if self.moved(c) and lay.in_order(elem):  # the DMA writes its whole last beat
                hi = lo + moved_bytes(lay, elem, self.beat)
            span[c] = (lo, hi)
        return {c: [x for x, (xlo, xhi) in span.items()
                    if life[x][1] < life[c][0] and lo < xhi and xlo < hi]
                for c, (lo, hi) in span.items()}  # fmt: skip

    def on(self, c: str, task: str) -> list[str]:
        """Record ``task`` on ``c``; at its first, the tasks on the containers whose bytes it
        takes over, which it must wait for."""
        first = c not in self.touched
        self.touched.setdefault(c, []).append(task)
        if not first:
            return []
        return [t for x in self.takes.get(c, []) for t in self.touched.get(x, [])]

    def slot_values(self, un: Any) -> dict[str, dict[str, Any]]:
        """A unit's slots written into CSRs (``Instance.read``), in slot order: one read from a
        container ``{"from": <container>}``, one written from this task's literal
        ``{"value": <int>}``."""
        inst = self.insts[un.attrs["instance"]]
        csrs = un.attrs.get("csrs", {})
        return {k: {"value": csrs[k]} if k in csrs else {"from": un.inputs[k].data}
                for k in inst.read}  # fmt: skip

    def type_values(self, un: Any) -> dict[str, dict[str, int]]:
        """A unit's typed ports' types this task: per port with several dtypes, the
        index of its memlet's container's among them; nothing for a unit without one."""
        u, out = un.attrs["instance"], {}
        for p, m in (un.inputs | un.outputs).items():
            s = self.point.streamers.get(streamer_name(u, p))
            if s is not None and s.masked:
                out[p] = s.dtypes.index(self.g.containers[m.data].dtype)
        return {"types": out} if out else {}

    def unit_node(self, u: str) -> Any:
        """A linked unit's node in the group's run being lowered (streamers.py's
        ``group_runs``)."""
        if self.run_nodes is None or u not in self.run_nodes:
            raise LowerError(f"unit {u}: no node in this run of its group")
        return self.run_nodes[u]

    def layout(self, c: str, mem: str) -> Layout | None:
        return self.plan.layouts.get(c, {}).get(mem)

    def moved(self, c: str) -> bool:
        return self.layout(c, "l1") is not None and self.layout(c, "l2") is not None

    def outer(self, un: Any) -> list[str]:
        """The node's ports with a streamer: every port not on a link."""
        u = un.attrs["instance"]
        return [p.name for p in self.insts[u].ports
                if f"{u}.{p.name}" not in self.linked_ports]  # fmt: skip

    def dma(self, task: str, direction: str, c: str, after: list[str]) -> None:
        elem, padded = np.dtype(self.g.containers[c].dtype).itemsize, padded_shape(self.g, c)
        l1 = dma_side(over(self.layout(c, "l1"), padded), elem, self.beat)  # a tail's pads too
        l2 = {"symbol": c} | {k: v for k, v in dma_side(over(self.layout(c, "l2"), padded), elem,
                                                        self.beat).items() if k != "base"}  # fmt: skip
        if len(l1["bounds"]) != len(l2["bounds"]):  # tiles with gaps on one side
            two, one = (l1, l2) if len(l1["bounds"]) == 2 else (l2, l1)
            n = two["bounds"][1]
            one["bounds"], one["strides"] = [one["bounds"][0] // n, n], [self.beat,
                                                                         self.beat * (one["bounds"][0] // n)]  # fmt: skip
            if one["bounds"][0] != two["bounds"][0]:
                raise LowerError(f"{task}: {c}'s tiles are {two['bounds'][0]} beats on one side "
                                 f"and not on the other")  # fmt: skip
        src, dst = (l2, l1) if direction == "l2_to_l1" else (l1, l2)
        values = {"direction": direction, "src": src, "dst": dst}
        self.steps.append(Configure(task, "dma", "dma", values, after, self.mode))
        self.steps.append(Start([task]))

    def idle(self, node: str, s: Any) -> Configure:
        """Node ``node``'s task on another group's mover ``s``: every bound 0, so it never
        starts and moves nothing; every temporal stride a word (CONTRACTS, "Task list")."""
        word = self.pf.l1.width_bits // 8
        values = {"base": 0, "temporal_bounds": [0] * s.temporal_dims,
                  "temporal_strides": [word] * s.temporal_dims,
                  "spatial_strides": [0] * len(s.spatial_bounds)}  # fmt: skip
        return Configure(f"{node}_{s.name}", "streamer", s.name, values, [], self.mode)

    # NB (D192): a carried seed's reader runs ahead of the unit by its queue and slicer, and the
    # write lands behind it by the writer's queue and packer; CARRY jobs must cover both.
    def carry_gap(self, un: Any, values: dict[str, Any]) -> None:
        """A carried unit whose output is revisited: its seed must be read after the write of
        CARRY jobs before, which the reader's and the writer's queues could pass."""
        u, inst = un.attrs["instance"], self.insts[un.attrs["instance"]]
        rate = fold_rate(inst)
        jobs = values["n"] // (values[rate] if rate else 1)
        if "carry" not in values or values["carry"] >= jobs:  # no revisit in this run
            return
        (out,) = [p.name for p in inst.ports if p.direction == "out"]
        r = self.point.streamers.get(streamer_name(u, SEED))
        w = self.point.streamers.get(streamer_name(u, out))
        if r is None or w is None:
            raise LowerError(f"node {un.id}: a carried unit's seed and output need streamers of "
                             "their own; a link or a fork on them is not lowered")  # fmt: skip
        need = ((r.options.fifo_depth + 1) * r.d_in + (w.options.fifo_depth + 1) * w.d_out
                + inst.latency + 2)  # fmt: skip
        if values["carry"] < need:
            raise LowerError(
                f"node {un.id}: its output {un.outputs[out].data} is read back as its seed "
                f"{values['carry']} jobs after it is written, under the {need} its seed reader "
                "and writer may hold: more rows a strip, or a smaller streamer fifo_depth"
            )

    # -- the phases of a group ----------------------------------------------------------------

    def firings(
        self, unit_nodes: list[Any]
    ) -> tuple[dict[str, dict[str, Any]], dict[str, list[Loop]]]:
        """Each unit's accelerator values (its firings n and its named rates) and its firing
        loops."""
        starts: dict[str, dict[str, Any]] = {}
        unit_loops: dict[str, list[Loop]] = {}
        for un in unit_nodes:
            u = un.attrs["instance"]
            starts[u], unit_loops[u] = unit_firings(self.g, un, self.insts[u])
        return starts, unit_loops

    def kept_by_load(self) -> set[str]:
        """The containers with an L2 home whose first accelerator access writes part of them
        and a later read takes an element no write before it gave (a padded buffer whose
        border stays the input's zeros): loaded before that write, as an input is."""
        firsts: dict[str, str] = {}
        for n in self.nodes:
            for c in [m.data for m in n.inputs.values()] + [m.data for m in n.outputs.values()]:
                firsts.setdefault(c, "in" if c in {m.data for m in n.inputs.values()} else "out")
        read = {m.data for n in self.nodes for m in n.inputs.values()}
        candidates = {c for c, f in firsts.items() if f == "out" and c in read
                      and not self.g.containers[c].transient and self.moved(c)}  # fmt: skip
        if not candidates:
            return set()
        ctx = MemoryContext(self.g, self.pf)
        written = {c: np.zeros(ctx.shape(c), dtype=bool) for c in candidates}
        kept = set()
        for a in ctx.accesses:
            if a.container not in written:
                continue
            mask = written[a.container]
            idx = a.indices.reshape(-1, mask.ndim)
            idx = tuple(idx[(idx < mask.shape).all(axis=1)].T)  # a tail's pads aside
            if a.direction == "out":
                mask[idx] = True
            elif not mask[idx].all():
                kept.add(a.container)
        return kept

    def loads(self, unit_nodes: list[Any]) -> None:
        """A DMA into L1 for each input not there yet: a load, or the copy that makes it; and
        for a container written before it is read where the writes leave some of it
        (``kept_by_load``)."""
        for un in unit_nodes:
            for p in self.outer(un):
                if p in un.outputs and un.outputs[p].data in self.kept:
                    if un.outputs[p].data not in self.in_l1:
                        self.load(un.outputs[p].data)
                    continue
                c = un.inputs[p].data if p in un.inputs else None
                if c is not None and c not in self.in_l1 and c in self.copies:
                    self.copy(self.copies[c])
                elif c is not None and c not in self.in_l1 and self.moved(c):
                    self.load(c)

    def load(self, c: str) -> None:
        task = f"load_{c}"
        self.dma(task, "l2_to_l1", c, self.on(c, task))
        self.in_l1[c] = task

    # NB (D182): the DMA moves a transposed copy one element a burst, the source's rows read
    # across; each step of the innermost loop is one burst of an element (c.py).
    def copy(self, t: Node) -> None:
        """Node ``t``'s copy, ``transpose_<dst>``: the DMA from the source's L1 layout into the
        destination's, after what put the source in L1 (its load, loaded here if none did). Its
        loops are the destination's dimensions, the last innermost, each moving the source along
        the dimension ``perm`` maps there: one burst of an element (``size``) per step."""
        (src,), (dst,) = t.inputs.values(), t.outputs.values()
        a, b, perm = src.data, dst.data, t.attrs["perm"]
        if t.attrs["by"] != "dma":
            raise LowerError(f"{t.id}: a copy by {t.attrs['by']} has no task; use by=dma")
        if len(perm) != 2:
            raise LowerError(f"{t.id}: a copy of rank {len(perm)}; a transpose lowers at rank 2 "
                             "only for now")  # fmt: skip
        if a not in self.in_l1 and self.moved(a):
            self.load(a)
        la, lb = self.layout(a, "l1"), self.layout(b, "l1")
        for c, lay in ((a, la), (b, lb)):
            if lay is None:
                raise LowerError(f"{t.id}: container {c} has no L1 layout; the copy is L1 to L1")
            if lay.tile:
                raise LowerError(f"{t.id}: container {c} is tiled; the copy moves row-major "
                                 "elements: give it the contiguous layout")  # fmt: skip
        dims = range(len(perm) - 1, -1, -1)  # innermost first
        bounds = [lb.shape[k] for k in dims]
        values = {
            "direction": "l1_to_l1",
            "size": np.dtype(self.g.containers[a].dtype).itemsize,
            "src": {"base": la.base, "bounds": bounds,
                    "strides": [la.strides[perm[k]] for k in dims]},
            "dst": {"base": lb.base, "bounds": bounds, "strides": [lb.strides[k] for k in dims]},
        }  # fmt: skip
        task = f"transpose_{b}"
        after = [self.in_l1[a]] if a in self.in_l1 else []
        after += [t for t in (*self.on(a, task), *self.on(b, task)) if t not in after]
        self.steps.append(Configure(task, "dma", "dma", values, after, self.mode))
        self.steps.append(Start([task]))
        self.readers.setdefault(a, []).append(task)
        self.in_l1[b] = task

    def streamers(self, unit_nodes: list[Any], starts: dict[str, dict[str, Any]],
                  unit_loops: dict[str, list[Loop]]) -> dict[str, Configure]:  # fmt: skip
        """Each outer port's streamer task, by streamer, after what it needs in L1."""
        own: dict[str, Configure] = {}
        # this start's reader tasks -> (their unit's node, the addresses they visit)
        launched: dict[str, tuple[str, np.ndarray]] = {}
        for un in unit_nodes:
            u, what = un.attrs["instance"], f"node {un.id}"
            inst, loops = self.insts[u], unit_loops[u]
            memlets = {**un.inputs, **un.outputs}
            for p in self.outer(un):
                m, s = memlets[p], self.point.streamers[streamer_name(u, p)]
                lay = self.layout(m.data, "l1")
                if lay is None:
                    raise LowerError(f"{what}.{p}: container {m.data} has no L1 layout")
                hold = p == SEED and held_seed(un) > 0
                drain = p in un.outputs and drained(un) > 0
                mine = port_loops(inst, p, m, loops, p in carried_ports(un), seed_fold(un), hold)
                cl = copy_loops(self.g, un)
                # NB (D231): a typed port's task walks at its own dtype, on the widest's streamer
                dtype = self.g.containers[m.data].dtype if s.masked else s.dtype
                num_slc = slices_per_word(dtype, self.pf.l1.width_bits)
                size = np.dtype(dtype).itemsize
                syms = self.symbols  # a held seed's loops of one pass, dropped, at their value
                if hold:
                    syms = {**syms, **{lp.var: lp.begin for lp in loops if lp not in mine}}
                values, sb = memlet_values(m, mine, lay, syms, f"{what}.{p}", num_slc, cl,
                                           size)  # fmt: skip
                if hold:  # NB (D226): its beat in parts, a loop more, as the streamer's shape
                    parts = int(np.prod(sb)) // int(np.prod(s.spatial_bounds))
                    values, sb = held_values(values, sb, parts, size, num_slc, f"{what}.{p}")
                words = type_bounds(self.g, s, dtype, self.pf.l1.width_bits)
                if drain:  # NB (D237): its beat in parts of the writer's words, a loop more
                    parts = drain_load(self.g, un, inst)[1]
                    values, sb = held_values(values, sb, parts, size, num_slc, f"{what}.{p}")
                    if dtype != s.dtype:  # a narrower type's part, its words of the writer's
                        words = (-(-sb[0] // num_slc),)
                got, want = (((-(-sb[0] // num_slc), *sb[1:]), words) if dtype != s.dtype
                             else (tuple(sb), tuple(s.spatial_bounds)))  # fmt: skip
                if tuple(got) != tuple(want):
                    if s.masked:
                        raise LowerError(
                            f"{what}.{p}: the memlet gives spatial bounds {list(got)}, streamer "
                            f"{s.name} has {list(want)} at {dtype}"
                        )
                    values, sb = self.as_run(values, sb, s, f"{what}.{p}")
                if s.masked:  # its words laid on the streamer's as a run, its channels on
                    values["spatial_strides"] = mover_strides(words, values["spatial_strides"],
                                                              word_bounds(s))  # fmt: skip
                    values["channels"] = prod(words)
                if not memlet_ordered(inst.brm) and not (hold or drain):  # affine: nest's order
                    one, osb = values, sb  # with copies, the first copy's against the nest
                    flat = lay  # the order is the layout's to keep: judged row-major
                    if lay.tile:
                        flat = Layout.contiguous(lay.base, lay.shape, size)
                    if cl or lay.tile:
                        first = {**self.symbols, **{lp.var: lp.begin for lp in cl}}
                        one, osb = memlet_values(m, mine, flat, first, f"{what}.{p}", s.num_slc)
                    try:
                        want = streamer_values(inst, p, starts[u], flat,
                                               replace(s, spatial_bounds=tuple(osb)), self.pf.l1)  # fmt: skip
                    except StreamError as e:
                        raise LowerError(f"{what}.{p}: {e}") from None
                    if not np.array_equal(addresses(one, osb), addresses(want, osb)):
                        raise LowerError(
                            f"{what}.{p}: the memlet gives {values}, the BRM's nest gives {want}: "
                            "they take the elements in different orders"
                        )
                if (h := halo_of(self.g, f"{u}.{p}")) is not None:
                    values = halo_values(values, h, s.dtype, f"{what}.{p}")
                if max(s.d_out, s.d_in) > 1:  # words, on one channel
                    values, sb = packed_values(values, max(s.d_out, s.d_in)), [1, *sb[1:]]
                task = f"{un.id}_{s.name}"
                c = m.data
                if p in un.inputs:
                    after = [self.in_l1[c]] if c in self.in_l1 else []
                    self.readers.setdefault(c, []).append(task)
                    launched[task] = (un.id, addresses(values, sb))
                else:
                    readers = self.readers.pop(c, [])
                    for r in (r for r in readers if r in launched):
                        self.in_place(f"{what}.{p}", c, un.id, addresses(values, sb), r,
                                      *launched[r])  # fmt: skip
                    after = [
                        *(r for r in readers if r not in launched),
                        *([self.in_l1[c]] if c in self.in_l1 else []),
                    ]
                after += [t for t in self.on(c, task) if t not in after]
                own[s.name] = Configure(task, "streamer", s.name, values, after, self.mode)
        return own

    @staticmethod
    def in_place(what: str, c: str, node: str, writes: np.ndarray, reader: str,
                 reader_node: str, reads: np.ndarray) -> None:  # fmt: skip
        """A writer of ``c`` whose reader ``reader`` starts with it: allowed only as an
        in-place update, its own unit reading the same addresses in the same order
        (CONTRACTS, "Task list", its "Derived" part)."""
        if reader_node != node:
            raise LowerError(
                f"{what}: writes {c}, which {reader} (node {reader_node}) reads in the same "
                "start; an in-place update lowers only within one unit"
            )
        if not np.array_equal(writes, reads):
            raise LowerError(
                f"{what}: writes {c} in place of {reader}'s read, but not the same elements in "
                "the same order; an in-place update lowers only as the same subset over the "
                "same firing loops"
            )

    def accelerator(self, n: Any, group: str, members: list[str] | None,
                    starts: dict[str, dict[str, Any]], own: dict[str, Configure]) -> None:  # fmt: skip
        """Every mover of the group's accelerator, its streamer set (the set's other groups'
        idle, in an encapsulated one only), then the group's task, all started together."""
        name = n.attrs["instance"]
        movers = []
        for unit in self.groups[accelerator_of(n)]:
            for q in (q.name for q in self.insts[unit].ports):
                s = self.point.streamers.get(streamer_name(unit, q))
                if s is None:  # a port on a link
                    continue
                c = own[s.name] if s.name in own else self.idle(n.id, s)
                self.steps.append(c)
                movers.append(c.task_name)
        component = name if members is None else group
        acc_task = f"{n.id}_{component}"
        start = starts[name] if members is None else starts
        self.steps.append(Configure(acc_task, "accel", component, start, [], self.mode))
        self.steps.append(Start([*movers, acc_task]))

    def stores(self, unit_nodes: list[Any], own: dict[str, Configure]) -> None:
        """After the group, its writes land in L1; a DMA out of L1 for each container's last
        write that has an L2 home."""
        for un in unit_nodes:
            for p in self.outer(un):
                if p in un.outputs:
                    c = un.outputs[p].data
                    task = own[streamer_name(un.attrs["instance"], p)].task_name
                    self.in_l1[c] = task
                    self.final[c] = task
        for un in unit_nodes:
            for p in self.outer(un):
                c = un.outputs[p].data if p in un.outputs else None
                # NB (D232): a tail node writes its source's output, so it is that write
                writer = un.attrs.get(TAIL_OF, {}).get("node", un.id)
                if (
                    c is not None
                    and self.last_write[c] == writer
                    and self.layout(c, "l2") is not None
                ):
                    store = f"store_{c}"
                    self.on(c, store)
                    self.dma(store, "l1_to_l2", c,
                             [own[streamer_name(un.attrs["instance"], p)].task_name])  # fmt: skip
                    self.final[c] = store
