"""The task list: SNAX-LOWER's ordered list of tasks.

``TaskList`` holds the steps (``Configure``, ``Start``, ``Sync``; ``step_from_dict``) of
CONTRACTS, "Task list": which component runs which task with which values, where each is
configured and started, and what it depends on. c.py turns it into the program; waits.py places
its waits. A ``TaskList`` checks the structural rules when made, without a cluster.

``check_values(tasks, point)`` checks it against a design point (``components`` lists what can
run a task: the DMA when the platform has an L2, every streamer, every accelerated instance on
its own, every linked group), and also that an accelerator task's CSR writes fit: JOBS and every
JOB_BEATS (c.py's ``job_writes``) at most 2^``acc_csr.job_width`` - 1, and its head firings, JOBS
times every T of the group, below 2^32, SNAX-GVSoC's limit; a fork's units fire alike and no
join behind a fork waits for ever (``join_problem``); a DMA task's ``size`` divides the
beat and is whole elements of the containers it moves. A ``TaskListError`` names what fails.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from snax_forge.common import JsonFile, check_keys, plain
from snax_forge.design.platform import WAIT_MODES
from snax_forge.design.streamers import (
    forks,
    group_chains,
    groups,
    instance_nodes,
    instances,
    links,
    streamer_name,
)

if TYPE_CHECKING:
    from snax_forge.design.point import DesignPoint


class TaskListError(ValueError):
    """A task list that cannot be lowered."""


_OPTIONAL = {"configure": ("after", "wait_mode"), "sync": ("mode",)}


def _need(d: Mapping[str, Any], keys: tuple[str, ...], what: str) -> None:
    try:
        check_keys(d, ["op", *keys, *_OPTIONAL.get(what, ())], what, keys)
    except ValueError as e:
        raise TaskListError(str(e)) from e


# =============================================================================
# Steps
# =============================================================================


@dataclass
class Configure:
    """Declares task ``task_name`` on ``component`` and writes its registers here."""

    task_name: str
    type: str
    component: str
    values: dict[str, Any]
    after: list[str] = field(default_factory=list)
    wait_mode: str = "poll"
    op: ClassVar[str] = "configure"

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "task_name": self.task_name,
            "type": self.type,
            "component": self.component,
            "after": list(self.after),
            "wait_mode": self.wait_mode,
            "values": plain(self.values),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Configure:
        _need(d, ("task_name", "type", "component", "values"), "configure")
        if not isinstance(d["values"], Mapping):
            raise TaskListError(f"configure {d['task_name']!r}: values must be an object")
        return cls(
            task_name=str(d["task_name"]),
            type=str(d["type"]),
            component=str(d["component"]),
            values=dict(d["values"]),
            after=[str(a) for a in d.get("after", [])],
            wait_mode=str(d.get("wait_mode", "poll")),
        )


@dataclass
class Start:
    """Launches ``tasks`` together, after the waits they need."""

    tasks: list[str]
    op: ClassVar[str] = "start"

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.op, "tasks": list(self.tasks)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Start:
        _need(d, ("tasks",), "start")
        return cls([str(t) for t in d["tasks"]])


@dataclass
class Sync:
    """Waits here for ``task``'s component: a synchronisation point, not a barrier."""

    task: str
    mode: str = "poll"
    op: ClassVar[str] = "sync"

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.op, "task": self.task, "mode": self.mode}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Sync:
        _need(d, ("task",), "sync")
        return cls(str(d["task"]), str(d.get("mode", "poll")))


Step = Configure | Start | Sync
_STEPS: dict[str, type] = {c.op: c for c in (Configure, Start, Sync)}


def step_from_dict(d: Mapping[str, Any]) -> Step:
    op = d.get("op") if isinstance(d, Mapping) else None
    if op not in _STEPS:
        raise TaskListError(f"step {d!r}: op must be one of {list(_STEPS)}")
    return _STEPS[op].from_dict(d)


# =============================================================================
# Task list
# =============================================================================


@dataclass
class TaskList(JsonFile):
    """An ordered list of steps (CONTRACTS, "Task list"); checked when it is made."""

    name: str
    steps: list[Step] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.check()

    def check(self) -> None:
        """The structural rules of CONTRACTS, "Task list" (its "Checks" part); raises
        TaskListError."""
        configured: dict[str, Configure] = {}
        started: set[str] = set()
        pending: dict[str, str] = {}  # component -> configured, not yet started task
        for i, s in enumerate(self.steps):
            where = f"{self.name}: step {i} ({s.op})"
            if isinstance(s, Configure):
                if s.task_name in configured:
                    raise TaskListError(f"{where}: task {s.task_name!r} is configured twice")
                if s.wait_mode not in WAIT_MODES:
                    raise TaskListError(f"{where}: wait_mode must be one of {WAIT_MODES}")
                for a in s.after:
                    if a not in configured:
                        raise TaskListError(f"{where}: after {a!r} is not an earlier task")
                if s.component in pending:
                    raise TaskListError(
                        f"{where}: {s.component} is configured again before its task "
                        f"{pending[s.component]!r} has started"
                    )
                configured[s.task_name] = s
                pending[s.component] = s.task_name
            elif isinstance(s, Start):
                if not s.tasks:
                    raise TaskListError(f"{where}: no tasks")
                if len(set(s.tasks)) != len(s.tasks):
                    raise TaskListError(f"{where}: a task is listed twice")
                for t in s.tasks:
                    if t not in configured:
                        raise TaskListError(f"{where}: task {t!r} is not configured before")
                    if t in started:
                        raise TaskListError(f"{where}: task {t!r} is started twice")
                    for a in configured[t].after:
                        if a not in started:
                            raise TaskListError(
                                f"{where}: {t!r} needs {a!r}, which has not started before"
                            )
                for t in s.tasks:
                    started.add(t)
                    del pending[configured[t].component]
            elif isinstance(s, Sync):
                if s.task not in started:
                    raise TaskListError(f"{where}: task {s.task!r} is not started before")
                if s.mode not in WAIT_MODES:
                    raise TaskListError(f"{where}: mode must be one of {WAIT_MODES}")
            else:
                raise TaskListError(f"{where}: not a step: {s!r}")
        if pending:
            raise TaskListError(
                f"{self.name}: configured but never started: {list(pending.values())}"
            )

    def configured(self) -> dict[str, Configure]:
        """Every task by name."""
        return {s.task_name: s for s in self.steps if isinstance(s, Configure)}

    def of_type(self, kind: str) -> list[Configure]:
        """The tasks of one type (``dma``, ``streamer``, ``accel``), in order."""
        return [s for s in self.steps if isinstance(s, Configure) and s.type == kind]

    def accel_steps(self) -> list[Configure]:
        """The accelerator tasks, in order."""
        return self.of_type("accel")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "steps": [s.to_dict() for s in self.steps]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> TaskList:
        try:
            check_keys(d, ["name", "steps"], "task list")
        except ValueError as e:
            raise TaskListError(str(e)) from e
        if "name" not in d:
            raise TaskListError("task list needs a 'name'")
        return cls(str(d["name"]), [step_from_dict(s) for s in d.get("steps", [])])


# =============================================================================
# Values against the design point
# =============================================================================

STREAMER = ("base", "temporal_bounds", "temporal_strides", "spatial_strides")
DMA = ("direction", "src", "dst")
DMA_OPTIONAL = ("size",)  # a burst's bytes; left out, a beat (CONTRACTS, "Task list")
DMA_SIDE = {"l1": ("base", "bounds", "strides"), "l2": ("symbol", "bounds", "strides")}
DIRECTIONS = ("l2_to_l1", "l1_to_l2", "l1_to_l1")
# The side of each direction that is in L2, named by its array's symbol; the others have a base
L2_SIDE = {"l2_to_l1": "src", "l1_to_l2": "dst", "l1_to_l1": None}


def _exact(v: Any, keys: list[str] | tuple[str, ...], what: str) -> None:
    """``v`` is a mapping with exactly ``keys``."""
    check_keys(v, keys, what, keys)


def _ints(v: Any, what: str) -> list[int]:
    if not isinstance(v, (list, tuple)):
        raise TypeError(f"{what} must be a list, got {v!r}")
    return [int(x) for x in v]


def _fit(n: int, dims: int, what: str) -> None:
    if n > dims:
        raise ValueError(f"{what}: {n} loops, registers hold {dims}")


def components(point: DesignPoint) -> dict[str, str]:
    """The design point's components and their types: the DMA (with an L2), then per instance
    its streamers in port order (a port on a link has none) and the instance, or after a
    linked group's last unit the group."""
    out = {"dma": "dma"} if point.platform.l2 is not None else {}
    found = instances(point.graph)
    for group, units in groups(point.graph).items():
        for name in units:
            for p in found[name].ports:
                if streamer_name(name, p.name) in point.streamers:
                    out[streamer_name(name, p.name)] = "streamer"
            if len(units) == 1:
                out[name] = "accel"
        if len(units) > 1:
            out[group] = "accel"
    return out


def _check(s: Configure, point: DesignPoint) -> None:
    v = s.values
    if s.type == "streamer":
        shell = point.streamers[s.component]
        # NB (D231): a typed port's streamer takes its task's channels (ENABLED_CHANNEL)
        check_keys(v, [*STREAMER, "channels"] if shell.masked else STREAMER, "streamer values",
                   STREAMER)  # fmt: skip
        if shell.masked and not 1 <= int(v.get("channels", shell.num_ch)) <= shell.num_ch:
            raise ValueError(f"channels {v.get('channels')!r}; 1 to the streamer's "
                             f"{shell.num_ch}")  # fmt: skip
        tb, ts = (
            _ints(v["temporal_bounds"], "temporal_bounds"),
            _ints(v["temporal_strides"], "temporal_strides"),
        )
        ss = _ints(v["spatial_strides"], "spatial_strides")
        if len(tb) != len(ts):
            raise ValueError(f"{len(tb)} temporal bounds but {len(ts)} temporal strides")
        if len(shell.spatial_bounds) != len(ss):
            raise ValueError(
                f"{len(shell.spatial_bounds)} spatial bounds but {len(ss)} spatial strides"
            )
        _fit(len(tb), shell.temporal_dims, s.component)
        if any(b < 1 for b in tb) and any(tb):
            raise ValueError("temporal bounds must be >= 1, or all 0 (an idle mover)")
    elif s.type == "dma":
        check_keys(v, [*DMA, *DMA_OPTIONAL], "dma values", DMA)
        if v["direction"] not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}, got {v['direction']!r}")
        l2 = L2_SIDE[v["direction"]]
        bounds = {}
        for side in ("src", "dst"):
            _exact(v[side], DMA_SIDE["l2" if side == l2 else "l1"], f"{v['direction']} {side}")
            b, st = (
                _ints(v[side]["bounds"], f"{side} bounds"),
                _ints(v[side]["strides"], f"{side} strides"),
            )
            if len(b) != len(st):
                raise ValueError(f"{len(b)} bounds but {len(st)} strides")
            if any(x < 1 for x in b):
                raise ValueError("bounds must be >= 1")
            bounds[side] = b
        if bounds["src"] != bounds["dst"]:
            raise ValueError(f"src bounds {bounds['src']}, dst bounds {bounds['dst']}: both sides "
                             "move the same loops")  # fmt: skip
        if l2 is not None:
            sym = v[l2]["symbol"]
            if "l2" not in point.memory.layouts.get(sym, {}):
                raise ValueError(f"{l2} symbol {sym!r} is no container in L2")
        if "size" in v:
            _check_size(v, point)
    else:
        if not isinstance(v, Mapping):
            raise TypeError(f"accel values must be an object, got {v!r}")
        found, units = instances(point.graph), groups(point.graph).get(s.component)
        if units is not None and len(units) > 1:  # a linked group: each unit's, by unit
            if list(v) != units:
                raise ValueError(f"{s.component}: values for {list(v)}, its units are {units}")
            for u in units:
                _check_unit(f"{s.component}.{u}", v[u], found[u], point, u)
            _check_widths(s, point, units)
            return
        _check_unit(s.component, v, found[s.component], point, s.component)
        _check_widths(s, point, [s.component])


def _element(side: Mapping[str, Any], point: DesignPoint) -> int:
    """The element's bytes of the container a DMA side moves: its L2 array's (``symbol``), or
    the one whose L1 layout holds its ``base``."""
    g = point.graph
    if "symbol" in side:
        return np.dtype(g.containers[side["symbol"]].dtype).itemsize
    for c, lays in point.memory.layouts.items():
        if "l1" in lays and c in g.containers:
            elem = np.dtype(g.containers[c].dtype).itemsize
            lo, hi = lays["l1"].extent(elem)
            if lo <= int(side["base"]) < hi:
                return elem
    raise ValueError(f"base {side['base']} is in no container's L1 layout")


def _check_size(v: Mapping[str, Any], point: DesignPoint) -> None:
    """A DMA task's ``size``, a burst's bytes: it divides the L1 beat and is whole elements of
    both sides' containers."""
    size, beat = v["size"], point.platform.l1.wide_bits // 8
    if type(size) is not int or size < 1 or beat % size:
        raise ValueError(f"size {size!r} must divide the {beat}-byte beat")
    for side in ("src", "dst"):
        elem = _element(v[side], point)
        if size % elem:
            raise ValueError(f"size {size} is not whole {elem}-byte elements of the {side} side")


def _check_unit(where: str, v: Mapping[str, Any], inst: Any, point: DesignPoint,
                unit: str) -> None:  # fmt: skip
    """A unit's accelerator values: its registers (``n``, the named rates), a carried unit's
    ``carry``, a held seed's ``seed_jobs``, a holding unit's ``hold`` (its H), a typed port's
    ``types`` (the index of its task's dtype among the port's) and each slot it reads from a
    container (``Instance.read``) as ``{"from": <container>}``, a kernel's scalar argument (shape
    [1]) that lives in a memory (the core's), or as ``{"value": <int>}``, the task's literal."""
    from snax_forge.dfg.graph import SCALAR

    names = [*inst.brm.registers, *inst.read]
    if set(v) - {"carry", "seed_jobs", "hold", "types"} != set(names):  # a carried unit's jobs,
        # a held seed's jobs, a held input's H, a typed port's type
        raise ValueError(f"{where}: parameters {sorted(v)}, registers {names}")
    for p, t in v.get("types", {}).items():
        s = point.streamers.get(streamer_name(unit, p))
        if type(t) is not int or s is None or not 0 <= t < len(s.dtypes):
            raise ValueError(f"{where}: types {p}: {t!r}; the index of its task's type in its "
                             "port's dtypes")  # fmt: skip
    if "hold" in v and (type(v["hold"]) is not int or v["hold"] < 2):
        raise ValueError(f"{where}: hold {v['hold']!r}; the firings a held input keeps its "
                         "beat, at least 2")  # fmt: skip
    if "carry" in v and (type(v["carry"]) is not int or v["carry"] < 1):
        raise ValueError(f"{where}: carry {v['carry']!r}; a carried unit's jobs before its first "
                         "revisit, at least 1")  # fmt: skip
    if "seed_jobs" in v and (type(v["seed_jobs"]) is not int or v["seed_jobs"] < 1):
        raise ValueError(f"{where}: seed_jobs {v['seed_jobs']!r}; the jobs a held seed's load "
                         "starts, at least 1")  # fmt: skip
    for k in inst.read:
        src = v[k]
        if isinstance(src, Mapping) and set(src) == {"value"} and type(src["value"]) is int:
            continue  # this task's literal
        if not isinstance(src, Mapping) or set(src) != {"from"}:
            raise ValueError(f"{where}: {k} is {src!r}; a slot read from a container is "
                             "{'from': <container>}, one written from a literal "
                             "{'value': <int>}")  # fmt: skip
        c = point.graph.containers.get(src["from"])
        if c is None or SCALAR not in c.attrs:  # shape [1], read as element 0
            raise ValueError(f"{where}: {k} from {src['from']!r}, which is no kernel's scalar "
                             "argument (sdfg.scalar)")  # fmt: skip
        if not point.memory.layouts.get(src["from"]):
            raise ValueError(f"{where}: {k} from {src['from']!r}, which lives in no memory")


# The head's firings in a run stay below this (SNAX-GVSoC's SnaxGroup counts them in 32 bits)
HEAD_FIRINGS = 1 << 32


def _check_widths(s: Configure, point: DesignPoint, units: list[str]) -> None:
    """An accelerator task's CSR writes against the platform's ``acc_csr.job_width`` and its
    head firings against ``HEAD_FIRINGS`` (module doc)."""
    # gen and c import this module: theirs are imported here, not at the top
    from snax_forge.gen.accelerator import fixed_fold

    from .c import job_writes

    found, nodes = instances(point.graph), instance_nodes(point.graph)
    fixed = {u for u in units if fixed_fold(point.graph, nodes[u], found[u]) is not None}
    chains = group_chains(point.graph, units) if len(units) > 1 else None
    writes = job_writes({u: found[u] for u in units}, s.values, fixed, chains)
    width = point.platform.acc_csr.job_width
    for unit, csr, value in writes:
        if value > (1 << width) - 1:
            raise ValueError(f"{s.component}: {csr} {value} (unit {unit}) is past "
                             f"acc_csr.job_width = {width} bits, at most {(1 << width) - 1}")  # fmt: skip
    by_unit = s.values if len(units) > 1 else {units[0]: s.values}
    # NB (D189): a fork's units take each beat together, so they fire alike or the group
    # never ends (the members of the longer chain wait for the others for ever)
    for f in forks(point.graph):
        mine = [r.split(".")[0] for r in f.attrs["readers"]]
        if set(mine) <= set(units) and len({by_unit[u]["n"] for u in mine}) > 1:
            fired = ", ".join(f"{u} {by_unit[u]['n']}" for u in mine)
            raise ValueError(f"{s.component}: the fork of {f.attrs['container']} gives its beats "
                             f"to units that fire {fired} times; a fork's units fire alike "
                             "(change the nests so each reads every beat once)")  # fmt: skip
        for r, depth in f.attrs.get("buffers", {}).items():
            if r.split(".")[0] in units:
                _check_buffer(f, r, depth, units, found, by_unit, s.component, point)
    mine = [k for k in links(point.graph) if k.attrs["to"] in units]
    wrong = join_problem(
        {u: found[u].latency for u in units},
        [(k.attrs["from"], k.attrs["to"], k.attrs["depth"], k.attrs["container"]) for k in mine],
        {
            f.attrs["container"]: [r.split(".")[0] for r in f.attrs["readers"]]
            for f in forks(point.graph)
        },
    )
    if wrong:
        raise ValueError(f"{s.component}: {wrong}")
    firings = max(by_unit[u]["n"] for u in units)
    if firings >= HEAD_FIRINGS:
        raise ValueError(f"{s.component}: a unit fires {firings} times, 2^32 or more "
                         "(SNAX-GVSoC counts a run's firings in 32 bits)")  # fmt: skip


def join_problem(latency: Mapping[str, int], hops: list[tuple[str, str, int, str]],
                 forked: Mapping[str, list[str]]) -> str | None:  # fmt: skip
    """Why a group's joins never end, or None: units' ``latency``, links ``hops`` as (from, to,
    depth, container), ``forked`` each fork's container to its units. A branch into a join
    with no stage that holds a beat (every unit before it at latency 0, every link a wire, back
    to a fork's unit) gives only in the cycle the fork's beat comes; beside a branch from the
    same fork that holds one, the join waits for that one while the first holds the fork."""
    # NB (D215): the zero branch's result is its giving firing, which waits for the join, so
    # it holds its producer and the fork before the later branch's last firing
    into: dict[str, list[tuple[str, str, int, str]]] = {}
    for h in hops:
        into.setdefault(h[1], []).append(h)
    fork_of = {u: c for c, us in forked.items() for u in us}

    def zero(u: str) -> bool:  # u gives in the cycle a fork's beat comes
        if latency[u] > 0:
            return False
        if u in fork_of and not into.get(u):
            return True
        return bool(into.get(u)) and all(d == 0 and zero(a) for a, _, d, _ in into[u])

    def reached(u: str) -> set[str]:  # the forks whose beats reach u
        return ({fork_of[u]} if u in fork_of else set()).union(
            *(reached(a) for a, _, _, _ in into.get(u, [])))  # fmt: skip

    for j, ins in into.items():
        fast = [h for h in ins if h[2] == 0 and zero(h[0])]
        slow = [h for h in ins if h not in fast]
        for f in fast:
            late = [h for h in slow if reached(f[0]) & reached(h[0])]
            if late:
                return (f"{f[3]} reaches {j} in the cycle the fork's beat comes (every unit "
                        f"before it at latency 0, its links wires) and {late[0][3]} later, so the "
                        f"group never ends; link {f[3]} with a depth of 1")  # fmt: skip
    return None


def _check_buffer(fork: Any, reader: str, depth: int, units: list[str], found: Mapping[str, Any],
                  by_unit: Mapping[str, Any], component: str, point: DesignPoint) -> None:  # fmt: skip
    """A fork's buffered branch against the beats its reader waits for: the folds' T
    along its chain back to the fork's other reader."""
    from .c import fold_rate

    # NB (D196): the reader fires only once the other branch has made its held input, T beats
    # later; a buffer of fewer than T beats fills first and neither branch moves again
    into = {k.attrs["to"]: k.attrs["from"] for k in links(point.graph) if k.attrs["to"] in units}
    heads = {x.split(".")[0] for x in fork.attrs["readers"]} - {reader.split(".")[0]}
    t, w = 1, into.get(reader.split(".")[0])
    while w is not None:
        rate = fold_rate(found[w])
        t *= 1 if rate is None else by_unit[w][rate]
        w = None if w in heads else into.get(w)
    if depth < t:
        c = fork.attrs["container"]
        raise ValueError(f"{component}: the fork of {c} buffers {depth} beats for {reader}, "
                         f"which fires only after {t} beats on the other branch; link {c} "
                         f"with a depth of {t} or more (more by the chain's latency for full "
                         "rate)")  # fmt: skip


def check_values(tasks: TaskList, point: DesignPoint) -> None:
    """Every configure step against the design point (module doc); raises TaskListError."""
    comps = components(point)
    for i, s in enumerate(tasks.steps):
        if not isinstance(s, Configure):
            continue
        where = f"{tasks.name}: step {i} ({s.op})"
        if s.component not in comps:
            raise TaskListError(
                f"{where}: no component {s.component!r} (components: {list(comps)})"
            )
        if s.type != comps[s.component]:
            raise TaskListError(f"{where}: {s.component} is a {comps[s.component]}, not a {s.type}")
        try:
            _check(s, point)
        except (KeyError, TypeError, ValueError) as e:
            raise TaskListError(f"{where}: {e}") from e
