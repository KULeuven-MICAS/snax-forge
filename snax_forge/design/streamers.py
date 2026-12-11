"""The streamer shell against a bound graph.

``resolve`` builds one ``Streamer`` per outer port of every accelerated instance, in the order
the graph first uses them and the BRM's port order, as CONTRACTS, "Platform" (the streamer
shell) and "Memory plan and design point" (the design point's ``streamers``) define them; a
port on a link has none, an outer port narrower than a word is packed (an output, ``packed``)
or sliced (an input, ``sliced``), one rule (``per_word``); ``stream_lanes`` gives the
lanes a streamer moves, one for a broadcast input (``is_broadcast``); a banked unit's
input that skips the bank's rows, or a broadcast of a unit without a bank that skips its
innermost firing loops, is read once every H firings and held (``is_held``, ``hold_loops``,
``hold_beats``); a held seed (``held_seed``) is read once per value of the loops its memlet
uses, its beat in ``hold_parts`` parts of a narrower streamer, the next load's taken during the
job before it when loaded ahead (``seed_ahead``); a drained output (``drained``, ``drain_load``,
``drain_parts``) leaves through a narrower writer in parts, an innermost loop more.
``instances``, ``groups`` and ``accelerators`` read the instances off the graph and put them
into groups and accelerators; ``links``, ``linked_ports``, ``unplaced`` and ``slot_containers``
read the links, the containers with no L1 space and those read only through a slot connector;
``forks``, ``forked_ports``, ``no_streamer``, ``group_chains`` and ``jobs_csr`` read the forks:
one streamer for a fork's ports, a group's chains and each one's JOBS CSR; ``halos``,
``halo_taps``, ``halo_of`` and ``halo_held`` the halos: one streamer for a halo's taps, H beats
longer than its unit fires. Nothing here checks the pairing: check.py runs first and reports
every problem, so ``resolve`` raises on the first thing that does not fit.

Shared movers (a container marked ``hw.share_ports``, sandbox/share_ports.py):
``shared_movers`` puts, per role, each group's k-th widest port (a stable sort, unit by unit in
port order) on mover k, most temporal loops and deepest FIFO. Its spatial bounds are its most
dimensional user's, the slowest raised to its widest user's channels (``mover_bounds``); a
user of its bounds but a smaller slowest takes its first channels as they are, and a run of
words (one bound past 1) is laid on its dimensions with nested strides (``mover_strides``);
any other is ``share.shape``. ``set_channels``
gives each accelerator's channels, the sum over roles and k of the widest k-th port over its
groups, the count check.py's ``crossbar_inputs`` sums.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import prod
from typing import Any

import numpy as np

from snax_forge import expr
from snax_forge.brm import SEED, Instance, load_brm, memlet_ordered, task_nest
from snax_forge.dfg import Graph, Memlet, Node
from snax_forge.dfg.execute import carried_ports
from snax_forge.dfg.subset import map_range, parse_dim

from .platform import Platform, StreamerOptions


@dataclass(frozen=True)
class Streamer:
    """One resolved streamer of the shell."""

    name: str
    instance: str
    port: str
    write: bool
    spatial_bounds: tuple[int, ...]
    temporal_dims: int
    options: StreamerOptions
    dtype: str
    num_slc: int
    num_ch: int
    d_out: int = 1  # results per word through the output's packer, 1 for a wire
    d_in: int = 1  # pops per word through the input's slicer, 1 for a wire
    dtypes: tuple[str, ...] = ()  # a port's types over its tasks, widest first, when several

    @property
    def n_ports(self) -> int:
        return prod(self.spatial_bounds)

    @property
    def masked(self) -> bool:
        """A port of several types: a narrower task turns on its first channels."""
        return len(self.dtypes) > 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance": self.instance,
            "port": self.port,
            "write": self.write,
            "n_ports": self.n_ports,
            "spatial_bounds": list(self.spatial_bounds),
            "temporal_dims": self.temporal_dims,
            "dtype": self.dtype,
            "num_slc": self.num_slc,
            "num_ch": self.num_ch,
            "d_out": self.d_out,
            "d_in": self.d_in,
            **({"dtypes": list(self.dtypes)} if self.dtypes else {}),
            **self.options.to_dict(),
        }


def slices_per_word(dtype: str, width_bits: int) -> int:
    """num_slc: slices (elements) of ``dtype`` in one bank word of ``width_bits``, at
    least 1."""
    return max(1, width_bits // (np.dtype(dtype).itemsize * 8))


def per_word(dtype: str, lanes: int, width_bits: int) -> int:
    """A port's W-lane beats per word, either side: num_slc / W when its ``lanes`` lanes of
    ``dtype`` fill less than a word and divide num_slc, else 1 (a wire)."""
    num_slc = slices_per_word(dtype, width_bits)
    if lanes < num_slc and num_slc % lanes == 0:
        return num_slc // lanes
    return 1


def packed(dtype: str, lanes: int, write: bool, width_bits: int) -> int:
    """d_out of a port: ``per_word`` for an output (its packer), 1 for an input."""
    return per_word(dtype, lanes, width_bits) if write else 1


def sliced(dtype: str, lanes: int, write: bool, width_bits: int) -> int:
    """d_in of a port: ``per_word`` for an input (its slicer), 1 for an output."""
    return 1 if write else per_word(dtype, lanes, width_bits)


def port_dtype(graph: Graph, nodes: list[Node], port: str) -> str:
    """The one dtype ``nodes`` (one instance's) put on ``port``, through their memlets; raises
    ValueError when they differ (``connect.dtype`` reports it first)."""
    found = {graph.containers[(n.inputs | n.outputs)[port].data].dtype for n in nodes}
    if len(found) != 1:
        raise ValueError(f"port {port}: its nodes put dtypes {sorted(found)} on it")
    return found.pop()


def widest_first(dtypes: Iterable[str]) -> list[str]:
    """Distinct dtypes, widest first (a tie in width by name)."""
    return sorted(set(dtypes), key=lambda d: (-np.dtype(d).itemsize, d))


def port_types(graph: Graph, unit: str, port: str) -> list[str]:
    """The element types ``unit``'s ``port`` takes over its tasks, widest first: its nodes'
    containers there, and its tail nodes' (``tail_nodes``). One type for most ports; several
    when the unit runs nests of other types."""
    nodes = [n for n in [*accelerated(graph), *tail_nodes(graph)] if n.attrs["instance"] == unit]
    return widest_first(graph.containers[(n.inputs | n.outputs)[port].data].dtype for n in nodes
                        if port in (n.inputs | n.outputs))  # fmt: skip


def unit_dtypes(graph: Graph, node: Node) -> dict[str, str]:
    """The dtype a unit is built at on each of ``node``'s connectors: the widest any node of its
    instance puts there, so its node's own where it runs one type."""
    out = {}
    for c, m in (node.inputs | node.outputs).items():
        types = port_types(graph, node.attrs["instance"], c)
        out[c] = types[0] if types else graph.containers[m.data].dtype
    return out


def type_node(graph: Graph, unit: str, port: str, dtype: str) -> Node:
    """The first node (or tail node) of ``unit`` that puts ``dtype`` on ``port``."""
    for n in [*accelerated(graph), *tail_nodes(graph)]:
        m = (n.inputs | n.outputs).get(port)
        if (
            n.attrs["instance"] == unit
            and m is not None
            and graph.containers[m.data].dtype == dtype
        ):
            return n
    raise ValueError(f"{unit}.{port}: no node puts {dtype} on it")


TAIL = "sandbox.tail"  # on a node run on a prefix of another group's chain: what its output runs on
TAIL_OF = "tail.of"  # on a tail node: the node whose output it carries, and that output


def tail_nodes(graph: Graph) -> list[Node]:
    """per node whose output runs on through the units after a shared prefix (``TAIL``,
    ``share``'s), one node per such unit, as LOWER and the generator take it: the unit's
    first node's attrs with the identity's CSR literals, its input and output the prefix's last
    output (its memlet, not a new one), ``TAIL_OF`` naming that node and port. Its firing and
    copy loops are that output's (``firing_loops``, ``copy_loops``)."""
    out = []
    firsts = instance_nodes(graph)
    for n in accelerated(graph):
        rec = n.attrs.get(TAIL)
        if rec is None:
            continue
        m = n.outputs[rec["port"]]
        for t in rec["units"]:
            attrs = {
                k: v for k, v in firsts[t["unit"]].attrs.items() if not k.startswith("sandbox.")
            }
            attrs |= {"csrs": dict(t["csrs"]), TAIL_OF: {"node": n.id, "port": rec["port"]}}
            out.append(Node(f"{n.id}_{t['unit']}", "accelerated", {t["input"]: m},
                            {t["output"]: m}, attrs))  # fmt: skip
    return out


def _source(graph: Graph, node: Node) -> tuple[Node, str] | None:
    """A tail node's source node and output (``TAIL_OF``); None for any other node."""
    rec = node.attrs.get(TAIL_OF)
    if rec is None:
        return None
    return next(n for n, _ in graph.walk() if n.id == rec["node"]), rec["port"]


def accelerated(graph: Graph) -> list[Node]:
    """The accelerated nodes, in execution order."""
    return [n for n, _ in graph.walk() if n.kind == "accelerated"]


def instance_nodes(graph: Graph) -> dict[str, Node]:
    """The first accelerated node of each instance, in the order the graph uses them."""
    out: dict[str, Node] = {}
    for n in accelerated(graph):
        out.setdefault(n.attrs["instance"], n)
    return out


def group_of(node: Node) -> str:
    """The group a node's unit is in: its ``group`` (``link``'s), else its own, named after the
    instance."""
    return node.attrs.get("group", node.attrs["instance"])


def accelerator_of(node: Node) -> str:
    """The accelerator a node's group is in: its ``accelerator`` (``encapsulate``'s), else
    the group's own, named after it."""
    return node.attrs.get("accelerator", group_of(node))


def accelerators(graph: Graph) -> dict[str, list[str]]:
    """Every accelerator, in the order the graph first uses it, with its units (instances) in
    the graph's order; ``groups`` puts them into groups."""
    out: dict[str, list[str]] = {}
    for name, n in instance_nodes(graph).items():
        out.setdefault(accelerator_of(n), []).append(name)
    return out


def groups(graph: Graph) -> dict[str, list[str]]:
    """Every group, in the order the graph first uses it, with its units in the graph's order."""
    out: dict[str, list[str]] = {}
    for name, n in instance_nodes(graph).items():
        out.setdefault(group_of(n), []).append(name)
    return out


def links(graph: Graph) -> list[Node]:
    """The link nodes, in execution order."""
    return [n for n, _ in graph.walk() if n.kind == "link"]


def link_ends(graph: Graph, link: Node) -> tuple[str, str]:
    """A link's ``from`` and ``to`` as ``"<instance>.<port>"``: the writer's port and the
    reader's whose memlets name its container (into a halo, its first tap)."""
    a, ends = link.attrs, []
    first = {h.attrs["instance"]: h.attrs["ports"][0] for h in halos(graph)
             if h.attrs["container"] == a["container"]}  # fmt: skip
    for inst, side in ((a["from"], "outputs"), (a["to"], "inputs")):
        # the instance's node whose memlet names the container: one of several when nodes share
        # the instance, each with its own link (mvt's tmp0_prod and tmp2_prod)
        ports = {p for n in accelerated(graph) if n.attrs["instance"] == inst
                 for p, m in getattr(n, side).items() if m.data == a["container"]}  # fmt: skip
        (port,) = {first[inst]} if side == "inputs" and inst in first else ports
        ends.append(f"{inst}.{port}")
    return ends[0], ends[1]


def forks(graph: Graph) -> list[Node]:
    """The fork nodes, in execution order: each one read given to several units."""
    return [n for n, _ in graph.walk() if n.kind == "fork"]


def forked_ports(graph: Graph) -> dict[str, str]:
    """Each forked port but a fork's first, ``"<instance>.<port>"``, to the first's: the
    ports that take their beat from another's streamer and have none of their own."""
    return {r: f.attrs["readers"][0] for f in forks(graph) for r in f.attrs["readers"][1:]}


def group_chains(graph: Graph, members: list[str]) -> list[list[str]]:
    """A group's chains, each the units whose links lead to one sink, in the order of
    ``members`` (the sink last: links go forward), in the order of their sinks among them: one
    chain for a group a fork does not join; a chain with a join is a tree."""
    nxt = {k.attrs["from"]: k.attrs["to"] for k in links(graph) if k.attrs["from"] in members}

    def sink(u: str) -> str:
        while u in nxt:
            u = nxt[u]
        return u

    return [[u for u in members if sink(u) == s] for s in members if s not in nxt]


def jobs_csr(chains: list[list[str]], chain: list[str]) -> str:
    """The JOBS CSR of ``chain`` among a group's ``chains``: ``JOBS`` for a group of one,
    ``JOBS_<SINK>`` for each of several."""
    return "JOBS" if len(chains) == 1 else f"JOBS_{chain[-1].upper()}"


def group_links(graph: Graph, members: list[str]) -> list[tuple[Node, str, str]]:
    """A group's links as ``(link node, from, to)``, one per pair of ports: a group several nests
    share has a link node per nest on the same ports (mvt's tmp0_prod and tmp2_prod), one
    piece of hardware; the first in the body's order stands for them."""
    out, depth = [], {}
    for k in links(graph):
        if k.attrs["from"] in members:
            ends = link_ends(graph, k)
            if ends in depth:
                if depth[ends] != k.attrs["depth"]:
                    raise ValueError(f"links {ends[0]} -> {ends[1]}: depths {depth[ends]} and "
                                     f"{k.attrs['depth']}; nests sharing a group link alike")  # fmt: skip
                continue
            depth[ends] = k.attrs["depth"]
            out.append((k, *ends))
    return out


def group_runs(graph: Graph) -> dict[str, list[dict[str, Node]]]:
    """Each linked group's runs, in the body's order: per run its units' nodes (instance ->
    node), the nodes its links join (a writer of a link's container and its reader). A group
    whose units each have one node is one run; a group several nests share (mvt's half 2,
    ``tmp2_mult -> tmp2_prod -> sum_1`` on half 1's ``vmul`` and ``vsum``) runs once per set of
    nodes its links join; a run on a prefix of the group's chain holds its tail nodes
    for the units after it (``tail_nodes``). A run missing one of the group's units, or holding
    two nodes of one, is a ``ValueError``."""
    grouped = groups(graph)
    linked = {k: units for k, units in grouped.items() if len(units) > 1}
    group_of = {u: k for k, units in linked.items() for u in units}
    mine = [n for n in accelerated(graph) if n.attrs["instance"] in group_of]
    parent = {n.id: n.id for n in mine}

    def root(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    contained = {k.attrs["container"] for k in links(graph)}
    writer = {m.data: n.id for n in mine for m in n.outputs.values() if m.data in contained}
    for n in mine:
        for m in n.inputs.values():
            if m.data in writer:
                parent[root(n.id)] = root(writer[m.data])
    for f in forks(graph):  # a fork's readers run together
        units = {r.split(".")[0] for r in f.attrs["readers"]}
        ids = [n.id for n in mine if n.attrs["instance"] in units
               and any(m.data == f.attrs["container"] for m in n.inputs.values())]  # fmt: skip
        for x in ids[1:]:
            parent[root(x)] = root(ids[0])
    runs: dict[str, dict[str, Node]] = {}
    tails = [t for t in tail_nodes(graph) if t.attrs["instance"] in group_of]
    for n in [*mine, *tails]:  # a tail node in the run of the node it carries
        src = n.attrs.get(TAIL_OF)
        run = runs.setdefault(root(src["node"] if src else n.id), {})
        u = n.attrs["instance"]
        if u in run:
            raise ValueError(f"unit {u}: nodes {run[u].id} and {n.id} in one run "
                              f"of group {group_of[u]}; a run holds one node per unit")  # fmt: skip
        run[u] = n
    out: dict[str, list[dict[str, Node]]] = {k: [] for k in linked}
    for run in runs.values():
        group = group_of[next(iter(run))]
        missing = [u for u in linked[group] if u not in run]
        if missing:
            raise ValueError(f"group {group}: the run of "
                              f"{', '.join(m.id for m in run.values())} has no node of "
                              f"{', '.join(missing)}")  # fmt: skip
        out[group].append({u: run[u] for u in linked[group]})
    return out


def linked_ports(graph: Graph) -> set[str]:
    """Every port on a link, ``"<instance>.<port>"``: it has no streamer."""
    return {end for k in links(graph) for end in link_ends(graph, k)}


def no_streamer(graph: Graph) -> set[str]:
    """Every port without a streamer of its own: on a link, a fork's but its first (it takes
    the first's beats), or a halo's tap but its first (it takes a window of the first's)."""
    return linked_ports(graph) | set(forked_ports(graph)) | set(halo_taps(graph))


def halos(graph: Graph) -> list[Node]:
    """The halo nodes, in execution order: each one stream cut into its unit's taps."""
    return [n for n, _ in graph.walk() if n.kind == "halo"]


def halo_taps(graph: Graph) -> dict[str, str]:
    """Each halo's tap but its first, ``"<instance>.<port>"``, to its first: the ports that
    take a window of the first's stream and have no streamer of their own."""
    return {f"{h.attrs['instance']}.{p}": f"{h.attrs['instance']}.{h.attrs['ports'][0]}"
            for h in halos(graph) for p in h.attrs["ports"][1:]}  # fmt: skip


def halo_of(graph: Graph, port: str) -> Node | None:
    """The halo whose first tap is ``port`` (``"<instance>.<port>"``), None when there is
    none."""
    return next((h for h in halos(graph)
                 if f"{h.attrs['instance']}.{h.attrs['ports'][0]}" == port), None)  # fmt: skip


def halo_held(taps: int, lanes: int) -> int:
    """H, the beats a halo of ``taps`` windows over beats of ``lanes`` elements holds:
    ceil((taps - 1) / lanes). Its link loads H times a run more than its unit fires: H fill
    loads first, H flush loads of zeros last (SNAX-GVSoC's ``snax_cfg.halo_held``)."""
    return -(-(taps - 1) // lanes)


def unplaced(graph: Graph) -> set[str]:
    """The containers that get no memory: a link's and a fused nest's local value
    (``loop.local``)."""
    return {k.attrs["container"] for k in links(graph)} | {
        c for c, cont in graph.containers.items() if "loop.local" in cont.attrs
    }


def slot_connectors(node: Node) -> set[str]:
    """An accelerated node's input connectors that are no port of its BRM: slots read from
    their container (a CSR), which no streamer moves."""
    ports = {p.name for p in load_brm(node.attrs["brm"]).interface.ports}
    return {c for c in node.inputs if c not in ports}


def slot_containers(graph: Graph) -> set[str]:
    """The containers read only through slot connectors (a kernel's scalar argument the
    program writes into a CSR, ``k1: alpha[0]``): no streamer, no L1 space."""
    slot, other = set(), set()
    for n, _ in graph.walk():
        slots = slot_connectors(n) if n.kind == "accelerated" else set()
        for c, m in n.inputs.items():
            (slot if c in slots else other).add(m.data)
        other |= {m.data for m in n.outputs.values()}
    return slot - other


SHARE_PORTS = "hw.share_ports"


class ShareError(ValueError):
    """Ports that cannot share a mover (``share.shape``)."""

    code = "share.shape"


@dataclass(frozen=True)
class MoverUser:
    """A group's port on a shared mover: the group, the port's streamer (``<instance>_<port>``),
    the port as ``"<instance>.<port>"`` and its channels."""

    group: str
    streamer: str
    port: str
    num_ch: int
    bounds: tuple[int, ...] = ()  # its spatial bounds in words, fastest first


@dataclass(frozen=True)
class SharedMover:
    """A mover of a shared set (module doc): its name (``reader<k>``, ``writer<k>``), whether
    it writes, its channels, spatial bounds in words (fastest first), temporal loops and FIFO
    depth, and its users, at most one per group, in the groups' order."""

    name: str
    write: bool
    num_ch: int
    spatial_bounds: tuple[int, ...]
    temporal_dims: int
    fifo_depth: int
    users: tuple[MoverUser, ...]

    @property
    def masked(self) -> bool:
        """A user narrower than it: it has ``configurable_channel``."""
        return any(u.num_ch < self.num_ch for u in self.users)

    def user(self, streamer: str) -> MoverUser | None:
        return next((u for u in self.users if u.streamer == streamer), None)

    def strides(self, streamer: str, spatial: Sequence[int]) -> list[int]:
        """A user's spatial strides (fastest first, its own dimensions') as this mover's."""
        u = self.user(streamer)
        assert u is not None, streamer
        return mover_strides(u.bounds, spatial, self.spatial_bounds)


def _runs(bounds: Sequence[int]) -> bool:
    """Bounds of one dimension past 1: a run of words at that dimension's stride."""
    return sum(1 for b in bounds if b > 1) <= 1


def fits_on(bounds: Sequence[int], mover: Sequence[int]) -> str | None:
    """How a user of ``bounds`` sits on a mover of ``mover``: ``"same"`` (its bounds but a
    smaller slowest, its channels the mover's first as they are), ``"run"`` (laid on the
    mover's dimensions with nested strides), or None."""
    if (
        len(bounds) == len(mover)
        and tuple(bounds[:-1]) == tuple(mover[:-1])
        and bounds[-1] <= mover[-1]
    ):
        return "same"
    if _runs(bounds) and prod(bounds) <= prod(mover):
        return "run"
    return None


def mover_bounds(users: Sequence[tuple[tuple[int, ...], int]]) -> tuple[int, ...]:
    """A shared mover's spatial bounds from its users' (bounds, channels): the bounds of the
    user with most dimensions past 1 (on a tie, the widest), the slowest raised until it has as
    many channels as the widest user. Users of one shape keep it."""

    def rank(u: tuple[tuple[int, ...], int]) -> tuple[int, int]:
        return sum(1 for b in u[0] if b > 1), u[1]

    shape, _ = max(users, key=rank)
    lead = prod(shape[:-1])
    need = max(ch for _, ch in users)
    return (*shape[:-1], max(shape[-1], -(-need // lead)))


# NB (D222): a run of words on a mover of several dimensions is the mover's channels in order,
# channel i0 + B0 i1 + ... at i0 s0 + i1 s1 + ... from the base: the strides nest, s_k = t ·
# B0 ··· B_{k-1}, so channel c is c · t from the base, its c-th word, and the port mux hands
# the user its first channels in that order.
def mover_strides(bounds: Sequence[int], spatial: Sequence[int],
                  mover: Sequence[int]) -> list[int]:  # fmt: skip
    """A user's spatial strides on a mover of ``mover`` bounds: its own when it has the
    mover's dimensions, else, for a run, the run's stride nested over the mover's."""
    if len(bounds) == len(mover) and fits_on(bounds, mover) == "same":
        return list(spatial)
    if not _runs(bounds):
        raise ValueError(f"spatial bounds {list(bounds)} on a mover of {list(mover)}")
    long = [k for k, b in enumerate(bounds) if b > 1]
    t = spatial[long[0]] if long else spatial[0]
    out, step = [], t
    for b in mover:
        out.append(step)
        step *= b
    return out


# NB (D142): a bank word packs 64 / b elements little-endian, as NumPy lays them out; the
# streamer RTL and SNAX-GVSoC read them in the same order.
def word_bounds(s: Streamer) -> tuple[int, ...]:
    """A streamer's spatial bounds in words, fastest first: the fastest over num_slc (gen.lanes
    refuses a fastest bound that is not whole words), one word for a packed output or a sliced
    input."""
    s0, *rest = s.spatial_bounds
    return (1 if s.d_out > 1 or s.d_in > 1 else s0 // s.num_slc, *rest)


def shared_containers(graph: Graph) -> list[str]:
    """The containers marked ``hw.share_ports``, in the graph's order."""
    return [c for c, cont in graph.containers.items() if SHARE_PORTS in cont.attrs]


def shared_accelerators(graph: Graph) -> list[str]:
    """The accelerators whose groups share their movers (module doc), in the graph's order: a
    marked container's writer and reader in one accelerator."""
    marked = set(shared_containers(graph))
    out = []
    for n in accelerated(graph):
        for m in n.outputs.values():
            if m.data not in marked:
                continue
            readers = [r for r in accelerated(graph)
                       if any(x.data == m.data for x in r.inputs.values())]  # fmt: skip
            if any(accelerator_of(r) == accelerator_of(n) for r in readers):
                out.append(accelerator_of(n))
    return list(dict.fromkeys(out))


def shared_movers(graph: Graph, found: dict[str, Streamer]) -> dict[str, list[SharedMover]]:
    """Each shared accelerator's movers, readers first (module doc); ``found`` is ``resolve``'s
    shell. Raises ``ShareError`` on a user that does not fit."""
    accs = set(shared_accelerators(graph))
    if not accs:
        return {}
    by_group: dict[str, dict[str, list[Streamer]]] = {}
    acc_groups: dict[str, list[str]] = {}
    nodes = instance_nodes(graph)
    for unit, n in nodes.items():
        acc = accelerator_of(n)
        if acc not in accs:
            continue
        g = group_of(n)
        if g not in acc_groups.setdefault(acc, []):
            acc_groups[acc].append(g)
        mine = by_group.setdefault(g, {"read": [], "write": []})
        for s in found.values():
            if s.instance == unit:
                mine["write" if s.write else "read"].append(s)
    out: dict[str, list[SharedMover]] = {}
    for acc, names in acc_groups.items():
        movers: list[SharedMover] = []
        for role in ("read", "write"):
            ranked = {g: sorted(by_group[g][role], key=lambda s: -s.num_ch) for g in names}
            for k in range(max((len(v) for v in ranked.values()), default=0)):
                users = [(g, ranked[g][k]) for g in names if k < len(ranked[g])]
                bounds = mover_bounds([(word_bounds(s), s.num_ch) for _, s in users])
                name = f"{'writer' if role == 'write' else 'reader'}{k}"
                for _, s in users:
                    b = word_bounds(s)
                    if fits_on(b, bounds) is None:
                        raise ShareError(
                            f"accelerator {acc}'s {name}: {s.name}'s spatial bounds {list(b)} "
                            f"(in words) do not fit on the mover's {list(bounds)}: a shared "
                            "mover takes ports of its bounds but the slowest, which may be "
                            "smaller, and runs of words (one bound past 1)"
                        )
                widest = max((s for _, s in users), key=lambda s: s.num_ch)
                num_ch = widest.num_ch if bounds == word_bounds(widest) else prod(bounds)
                movers.append(SharedMover(
                    name, role == "write", num_ch, bounds, max(s.temporal_dims for _, s in users),
                    max(s.options.fifo_depth for _, s in users),
                    tuple(MoverUser(g, s.name, f"{s.instance}.{s.port}", s.num_ch, word_bounds(s))
                          for g, s in users),
                ))  # fmt: skip
        out[acc] = movers
    return out


def set_channels(graph: Graph, found: dict[str, Streamer]) -> dict[str, int]:
    """Each accelerator's streamer channels, the TCDM ports its streamer set takes: its ports'
    num_ch summed, or a shared set's movers' (module doc); raises ``ShareError`` as
    ``shared_movers``."""
    shared = shared_movers(graph, found)
    acc_of = {u: accelerator_of(n) for u, n in instance_nodes(graph).items()}
    out: dict[str, int] = {}
    for s in found.values():
        acc = acc_of[s.instance]
        if acc not in shared:
            out[acc] = out.get(acc, 0) + s.num_ch
    for acc, movers in shared.items():
        out[acc] = sum(m.num_ch for m in movers)
    return out


def instance_of(node: Node) -> Instance:
    """The node's instance, resolved against the BRM library (raises BrmError); an input
    connector named after a slot of the BRM's code, and no port, is the slot read from its
    container, and a slot in ``csrs`` one written per task from its literal: both
    ``Instance.read``; any other connector is left to the checks."""
    a = node.attrs
    brm = load_brm(a["brm"])
    ports = {p.name for p in brm.interface.ports}
    read = [c for c in node.inputs if c not in ports and c in brm.all_slots()]
    read += list(a.get("csrs", {}))
    return brm.resolve(a["implementation"], a["params"], read)


def instances(graph: Graph) -> dict[str, Instance]:
    """Every instance of the graph, resolved; raises BrmError on the first that is not."""
    return {k: instance_of(n) for k, n in instance_nodes(graph).items()}


def streamer_name(instance: str, port: str) -> str:
    return f"{instance}_{port}"


@dataclass(frozen=True)
class Loop:
    """One firing loop of an accelerated node: a temporal map around it."""

    map: str
    var: str
    begin: int
    count: int
    step: int


class LoopError(ValueError):
    """An accelerated node whose enclosing maps are not all its firing loops."""


def firing_loops(graph: Graph, node: Node) -> list[Loop]:
    """The temporal maps around ``node``, outermost first: its firing loop.

    Every map around an accelerated node must be ``temporal`` for now: a tile
    or untagged map would start a new task per iteration, which SNAX-LOWER
    does not lower yet (a tile transform and per-tile DMA come later). A tail node
    fires once per result of the output it carries: that output's loops.
    """
    if (src := _source(graph, node)) is not None:
        n, port = src
        return port_loops(instance_of(n), port, n.outputs[port], firing_loops(graph, n),
                          port in carried_ports(n), seed_fold(n))  # fmt: skip
    outer = list(next(o for n, o in graph.walk() if n is node))
    while outer and outer[-1].kind == "map" and outer[-1].attrs.get("loop.kind") == "spatial":
        outer.pop()  # its copies, not firing loops: ``copy_loops``
    symbols = graph.bound_symbols
    loops = []
    for m in outer:
        kind = m.attrs.get("loop.kind")
        if m.kind != "map" or kind != "temporal":
            raise LoopError(
                f"map {m.id} around {node.id} is {kind or 'untagged'}; only temporal maps "
                "(one task, one firing loop) are lowered for now"
            )
        r = map_range(m.attrs["range"], symbols, m.id)
        loops.append(Loop(m.id, m.attrs["var"], r.start, len(r), r.step))
    return loops


def copy_loops(graph: Graph, node: Node) -> list[Loop]:
    """The spatial maps just around ``node``, outermost first: its copies, any number
    of levels; each copy is the node's whole unit, all firing in lockstep. A tail node's are
    its source's."""
    if (src := _source(graph, node)) is not None:
        return copy_loops(graph, src[0])
    outer = list(next(o for n, o in graph.walk() if n is node))
    symbols = graph.bound_symbols
    loops: list[Loop] = []
    while outer and outer[-1].kind == "map" and outer[-1].attrs.get("loop.kind") == "spatial":
        m = outer.pop()
        r = map_range(m.attrs["range"], symbols, m.id)
        loops.insert(0, Loop(m.id, m.attrs["var"], r.start, len(r), r.step))
    return loops


def copies(graph: Graph, node: Node) -> int:
    """How many copies of ``node``'s unit there are: 1 without copy loops."""
    return prod(lp.count for lp in copy_loops(graph, node))


def port_copies(graph: Graph, node: Node, port: str) -> int:
    """The copies of ``node``'s unit whose ``port`` has a stream of its own: the copy loops its
    memlet uses (a distributed port); 1 for a port all copies share."""
    m = (node.inputs | node.outputs)[port]
    return prod(lp.count for lp in copy_loops(graph, node) if lp.var in m.names)


def _strides(graph: Graph, data: str) -> list[int]:
    """A container's row-major strides in elements, its padded shape's (dfg/pad.py)."""
    from snax_forge.dfg.pad import padded_shape

    sizes = padded_shape(graph, data)
    return [prod(sizes[k + 1 :]) for k in range(len(sizes))]


def _beat_dims(graph: Graph, node: Node, port: str, lanes: list[int]) -> list[tuple[int, int, int]]:
    """A distributed port's beat dimensions, fastest first: (element stride, bound, source), the
    source a copy level (its index in ``copy_loops``) or -1 for the lanes; a leading
    (1, 1, -2) when none is contiguous. Empty for a port without copies of its own."""
    cl = copy_loops(graph, node)
    m = (node.inputs | node.outputs)[port]
    if not any(lp.var in m.names for lp in cl):
        return []
    strides = _strides(graph, m.data)
    what = f"node {node.id}.{port}"
    dims: list[tuple[int, int, int]] = []
    ranged = [k for k, d in enumerate(m.subset) if len(parse_dim(d, what)) == 3]
    for k, d in enumerate(m.subset):
        parts = parse_dim(d, what)
        for level, lp in enumerate(cl):
            co = expr.linear(parts[0], [lp.var])[1][lp.var] if lp.var in m.names else 0
            if co:
                dims.append((abs(int(co)) * lp.step * strides[k], lp.count, level))
        if len(parts) == 3:  # NB (D220): lanes over several maps, a range each, outer first
            n = int(prod(lanes)) if len(ranged) == 1 else _range_count(graph, parts, what)
            dims.append((parts[2] * strides[k], n, _lane_source(len(ranged) - 1 - ranged.index(k))))
    used = sum(1 for d in dims if d[2] >= 0)
    if used != sum(1 for lp in cl if lp.var in m.names):
        raise ValueError(f"{what}: a copy loop indexes more than one dimension of {m.data}")
    dims = sorted((d for d in dims if d[1] > 1), key=lambda d: d[0]) or [(1, 1, -2)]
    return dims if dims[0][0] == 1 else [(1, 1, -2), *dims]


def _lane_source(j: int) -> int:
    """A beat dimension's source for the lanes: -1 for the innermost lane map's range (the only
    one but where the lanes run over several maps), -10 - j for the j-th out from it; -2 is the leading pad's."""
    return -1 if j == 0 else -10 - j


def _range_count(graph: Graph, parts: tuple[Any, ...], what: str) -> int:
    """The elements a lanes' range ``begin:end:step`` takes."""
    names = sorted(expr.names(str(parts[0])) | expr.names(str(parts[1])))
    diff = expr.linear(f"({parts[1]}) - ({parts[0]})", names)[0]
    return len(range(0, int(expr.evaluate(diff, graph.bound_symbols)), parts[2]))


def port_shape(graph: Graph, node: Node, port: str, lanes: list[int]) -> list[int]:
    """A port's spatial bounds in elements, fastest first: its lanes (``lanes``, as resolve finds
    them) and each copy loop its memlet uses, a distributed port's copies; a copy loop
    its memlet does not use is shared and adds nothing. The dimensions run by their memory
    strides, the contiguous one first; a lane of one (a broadcast, a fold's output) gives way
    to a contiguous copy, and stays first, sliced or packed along time, when there is none."""
    dims = _beat_dims(graph, node, port, lanes)
    return [b for _, b, _ in dims] if dims else list(lanes)


def beat_map(graph: Graph, node: Node, port: str, lanes: list[int]) -> tuple[list[int], int]:
    """Where a copy's lane sits in its port's beat: the beat position of lane l of the
    copy with indices (c_0, ..., c_n), outermost level first, is l * lane + sum c_i * copies[i],
    in elements of the beat ``port_shape`` gives. A level the port shares, a lane of one or a
    broadcast has stride 0; without copies of its own, (zeros, 1)."""
    cl = copy_loops(graph, node)
    dims = _beat_dims(graph, node, port, lanes)
    if not dims:
        return [0] * len(cl), 1
    pos, at, count = 1, {}, {}
    for _, b, src in dims:
        at[src], count[src] = pos, b
        pos *= b
    j = 1  # NB (D220): lanes over several maps sit in the beat as one run, the inner one first
    while _lane_source(j) in at:
        inner = _lane_source(j - 1)
        if at.get(inner, 0) * count.get(inner, 1) != at[_lane_source(j)]:
            raise ValueError(f"node {node.id}.{port}: its lanes over several maps are not one run "
                             "of its beat, inner map first")  # fmt: skip
        j += 1
    return [at.get(level, 0) for level in range(len(cl))], at.get(-1, 0)


def port_tile(graph: Graph, node: Node, port: str) -> tuple[int, ...] | None:
    """The block of ``port``'s container a beat takes, per dimension: its lanes along their
    range and each copy loop that indexes the dimension with a step of one element, times its
    count; None when the beat is not such a block (a strided range or copy)."""
    m = (node.inputs | node.outputs)[port]
    cl = copy_loops(graph, node)
    symbols = graph.bound_symbols
    what = f"node {node.id}.{port}"
    names = [lp.var for lp in cl]
    every = [*(o.attrs["var"] for o in next(o for n, o in graph.walk() if n is node)
               if o.kind == "map"), *names]  # fmt: skip
    out = []
    for d in m.subset:
        parts = parse_dim(d, what)
        try:
            co = expr.linear(parts[0], names)[1]
            n = 1
            if len(parts) == 3:
                if parts[2] != 1:
                    return None
                n = int(expr.evaluate(expr.linear(f"({parts[1]}) - ({parts[0]})", every)[0],
                                      symbols))  # fmt: skip
        except (expr.ExprError, ValueError):
            return None
        for lp in cl:
            if co[lp.var]:
                if co[lp.var] * lp.step != n:  # the copies must sit side by side
                    return None
                n *= lp.count
        out.append(n)
    return tuple(out)


def port_words(dtype: str, shape: list[int], write: bool, width_bits: int) -> tuple[int, int, int]:
    """(d_out, d_in, num_ch) of a port whose beat is ``shape`` (fastest first): its fastest
    bound packed or sliced as one port's lanes, each slower bound a channel more."""
    s0, rest = shape[0], prod(shape[1:])
    d_out, d_in = packed(dtype, s0, write, width_bits), sliced(dtype, s0, write, width_bits)
    num_slc = slices_per_word(dtype, width_bits)
    return d_out, d_in, (1 if max(d_out, d_in) > 1 else -(-s0 // num_slc)) * rest


def port_per_word(
    graph: Graph, node: Node, port: str, lanes: int, dtype: str, width_bits: int
) -> int:
    """d_out of an output ``port``, d_in of an input: its beat's fastest bound packed or sliced
    (``port_words``), so copies that fill a word with ``lanes`` lanes each need none."""
    write = port in node.outputs
    if not copy_loops(graph, node):
        return per_word(dtype, lanes, width_bits)
    d_out, d_in, _ = port_words(dtype, port_shape(graph, node, port, [lanes]), write, width_bits)
    return max(d_out, d_in)


def port_loops(inst: Instance, port: str, memlet: Memlet, loops: list[Loop],
               carried: bool = False, fold: Memlet | None = None,
               hold: bool = False) -> list[Loop]:  # fmt: skip
    """The firing loops a port's streamer runs over: all of them at rate 1 but a held input's
    bank loops; for a named rate, which moves one beat per T firings, the loops its
    memlet uses, and a seed's or a ``carried`` port's the loops that revisit it too. A seed
    folds the loops its fold's output ``fold`` (``seed_fold``) folds, its own memlet's when
    None; a ``hold`` seed (``held_seed``) is read again only down to the innermost loop of
    more than one pass its memlet uses."""
    if hold and port == SEED:  # a loop of one pass never reloads it
        k = len(loops)
        while k and (loops[k - 1].var not in memlet.names or loops[k - 1].count == 1):
            k -= 1
        return loops[:k]
    if held := hold_loops(inst, port, memlet, loops):
        return [lp for lp in loops if lp not in held]
    if inst.brm.port(port).rate == 1:
        return loops
    if carried:  # a carried seed or output: every loop but the folded ones, innermost
        k = len(loops)
        while k and loops[k - 1].var not in memlet.names:
            k -= 1
        return loops[:k]
    if port == SEED:  # every loop but the ones its rate folds (after a bank's rows): a seed is
        # read again under an outer loop it does not use (a bias per channel for every pixel)
        rows = bank_loops(inst, loops)
        k = len(loops) - len(rows)
        names = (fold or memlet).names
        while k and loops[k - 1].var not in names:
            k -= 1
        return [*loops[:k], *rows]
    return [lp for lp in loops if lp.var in memlet.names]


def seed_fold(node: Node) -> Memlet | None:
    """A seeded node's output, whose loops its seed folds; None without a seed."""
    if SEED not in node.inputs or len(node.outputs) != 1:
        return None
    return next(iter(node.outputs.values()))


HOLD_SEED = "hw.hold_seed"


def held_seed(node: Node) -> int:
    """The words a held seed's streamer moves a beat (``hold_seed``), 0 when its seed is
    read for every fold."""
    return int(node.attrs.get(HOLD_SEED, 0))


def hold_parts(words: int, hold: int) -> tuple[int, int]:
    """(num_ch, parts) of a held seed whose beat is ``words`` words, read ``hold`` words at a
    time: at most its own words, in as many parts as it takes."""
    k = min(words, hold)
    return k, -(-words // k)


def seed_load(graph: Graph, node: Node, inst: Instance) -> tuple[int, int, int]:
    """A held seed's (words, parts, loads): its beat's words, the parts a load takes and the
    loads a run makes, one per value of the loops it is read under; (0, 0, 0) unheld."""
    hold = held_seed(node)
    if not hold:
        return 0, 0, 0
    m = node.inputs[SEED]
    dtype = graph.containers[m.data].dtype
    lanes = stream_lanes(graph, node, inst, SEED)
    if copy_loops(graph, node):
        words = port_words(dtype, port_shape(graph, node, SEED, [lanes]), False, 64)[2]
    else:
        words = -(-lanes // slices_per_word(dtype, 64))
    _, parts = hold_parts(words, hold)
    mine = port_loops(inst, SEED, m, firing_loops(graph, node), False, seed_fold(node), True)
    return words, parts, prod(lp.count for lp in mine)


SEED_AHEAD = "hw.seed_ahead"
DRAIN = "hw.drain_output"


def seed_ahead(node: Node) -> bool:
    """Whether a held seed's next load is taken during the job before it (``hold_seed``'s
    ``ahead``), a second register; only a run's first load then waits for its parts."""
    return bool(node.attrs.get(SEED_AHEAD))


def drained(node: Node) -> int:
    """The words a drained output's writer moves a beat (``drain_output``), 0 when its output
    is written as it comes."""
    return int(node.attrs.get(DRAIN, 0))


def drain_load(graph: Graph, node: Node, inst: Instance) -> tuple[int, int]:
    """A drained output's (words, parts) at its node's type: its beat's words and the parts its
    writer takes, ceil(words / the drain's words); (0, 0) when not drained."""
    b = drained(node)
    if not b or len(node.outputs) != 1:
        return 0, 0
    ((p, m),) = node.outputs.items()
    dtype = graph.containers[m.data].dtype
    lanes = stream_lanes(graph, node, inst, p)
    if copy_loops(graph, node):
        words = port_words(dtype, port_shape(graph, node, p, [lanes]), True, 64)[2]
    else:
        words = -(-lanes // slices_per_word(dtype, 64))
    return words, -(-words // b)


def drain_parts(graph: Graph, unit: str, port: str, inst: Instance) -> tuple[int, ...]:
    """A drained output's parts per element type it takes, widest first (``port_types``); () when
    not drained."""
    out = []
    for dtype in port_types(graph, unit, port):
        _, parts = drain_load(graph, type_node(graph, unit, port, dtype), inst)
        if not parts:
            return ()
        out.append(parts)
    return tuple(out)


def bank_loops(inst: Instance, loops: list[Loop]) -> list[Loop]:
    """A bank's row loops: the innermost firing loops whose counts multiply to the
    unit's ``rows``; none at one row or when they do not (``bind`` refuses that bank)."""
    rows = inst.params.get("rows", 1)
    k, got = len(loops), 1
    while rows > 1 and k and got < rows:
        k -= 1
        got *= loops[k].count
    return loops[k:] if rows > 1 and got == rows else []


def is_held(inst: Instance, port: str, memlet: Memlet, loops: list[Loop]) -> bool:
    """Whether ``port`` is held, read once every H firings and kept (``hold_loops``)."""
    return bool(hold_loops(inst, port, memlet, loops))


def hold_loops(inst: Instance, port: str, memlet: Memlet, loops: list[Loop]) -> list[Loop]:
    """The firing loops a held input skips, innermost; none for one that is not held. An input
    at rate 1, not the seed, is held when its memlet uses none of a bank's row loops, or,
    of a unit without a bank whose ports all move at rate 1, when it is a broadcast (
    one element for every lane) whose memlet uses none of the innermost firing loops, their counts
    multiplying past 1."""
    p = inst.brm.port(port)
    if p.direction != "in" or p.rate != 1 or port == SEED:
        return []
    if inst.params.get("rows", 1) > 1:
        rows = bank_loops(inst, loops)
        return rows if rows and not {lp.var for lp in rows} & memlet.names else []
    if any(q.rate != 1 for q in inst.ports) or not _broadcast_memlet(inst, port, memlet):
        return []
    k = len(loops)
    while k and loops[k - 1].var not in memlet.names:
        k -= 1
    return loops[k:] if prod(lp.count for lp in loops[k:]) > 1 else []


def _broadcast_memlet(inst: Instance, port: str, memlet: Memlet) -> bool:
    """Whether ``port``'s memlet reads one element for its lanes: a port of more than one lane
    whose ranges each take one element (``stream_lanes``' one)."""
    if inst.lanes(port) == 1:
        return False
    try:  # a range of one element cancels its loop variables and needs no symbol
        return prod(memlet_spatial_bounds(memlet, {}, f"port {port}")) == 1
    except (expr.ExprError, ValueError):
        return False


def hold_beats(inst: Instance, memlets: dict[str, Memlet], loops: list[Loop]) -> int:
    """H of a unit without a bank: the firings each of its held inputs keeps a beat,
    the product of the counts of the loops they skip; 1 without one or with a bank (its rows). Raises ValueError when two held inputs skip loops of different counts."""
    if inst.params.get("rows", 1) > 1:
        return 1
    held = {p.name: prod(lp.count for lp in hold_loops(inst, p.name, memlets[p.name], loops))
            for p in inst.ports
            if p.name in memlets and is_held(inst, p.name, memlets[p.name], loops)}  # fmt: skip
    if len(set(held.values())) > 1:
        each = ", ".join(f"{p} every {h}" for p, h in held.items())
        raise ValueError(f"its held inputs would take a beat at different rates ({each} "
                         "firings); a unit holds them all for one H")  # fmt: skip
    return next(iter(held.values()), 1)


def memlet_spatial_bounds(m: Memlet, symbols: dict[str, int], what: str) -> list[int]:
    """The lanes of a bound memlet: one bound per range dimension, fastest (last) first.

    The same rule as SNAX-LOWER's ``memlet_values``: a range's length over its step.
    """
    out = []
    for dim in m.subset:
        parts = parse_dim(dim, what)
        if len(parts) == 3:
            diff = f"({parts[1]}) - ({parts[0]})"
            loop_vars = sorted(expr.names(diff) - set(symbols))  # cancel out of a range's length
            length = expr.evaluate(expr.linear(diff, loop_vars)[0], symbols)
            out.append(len(range(0, length, parts[2])))
    return out[::-1]


def stream_lanes(graph: Graph, node: Node, inst: Instance, port: str) -> int:
    """The lanes ``port``'s streamer moves a beat: a stream BRM's bound memlet's ranges, so one
    for a broadcast input, else the port's lanes."""
    if memlet_ordered(inst.brm):
        m = (node.inputs | node.outputs)[port]
        return prod(memlet_spatial_bounds(m, graph.bound_symbols, f"node {node.id}.{port}"))
    return inst.lanes(port)


def is_broadcast(graph: Graph, node: Node, inst: Instance, port: str) -> bool:
    """Whether ``port`` is a broadcast: an input, not a seed, of more than one lane whose
    streamer moves one, given to every lane (bind takes it on a lane-wise datapath only)."""
    p = inst.brm.port(port)
    return (p.direction == "in" and port != SEED and inst.lanes(port) > 1
            and stream_lanes(graph, node, inst, port) == 1)  # fmt: skip


def nest_spatial_bounds(inst: Instance, port: str) -> list[int]:
    """The spatial loops of ``port``'s nest, fastest first (as streams.py maps them).

    Evaluated for one task with every start parameter at its smallest value
    (each named rate 1, ``n`` the port's rate); spatial loops do not depend on it.
    """
    task = {r: 1 for r in inst.brm.registers}
    task["n"] = expr.evaluate(inst.brm.port(port).rate, {**inst.params, **task})
    nest = task_nest(inst, port, task)
    return [b for b, _ in reversed(nest.spatial)]


def resolve(platform: Platform, graph: Graph, insts: dict[str, Instance]) -> dict[str, Streamer]:
    """The shell for ``insts`` of ``graph`` on ``platform``, by streamer name; see the module doc."""
    out: dict[str, Streamer] = {}
    symbols = graph.bound_symbols
    nodes = [*accelerated(graph), *tail_nodes(graph)]  # a tail node writes through its unit
    linked = no_streamer(graph)
    for name, inst in insts.items():
        mine = [n for n in nodes if n.attrs["instance"] == name]
        loops = {n.id: firing_loops(graph, n) for n in mine}
        for p in inst.ports:
            if f"{name}.{p.name}" in linked:
                continue
            s = streamer_name(name, p.name)
            sb = platform.spatial_bounds(s)
            if sb is None and memlet_ordered(inst.brm) and mine:
                m = (mine[0].inputs | mine[0].outputs)[p.name]
                sb = memlet_spatial_bounds(m, symbols, f"node {mine[0].id}.{p.name}")
            if sb is None:
                sb = nest_spatial_bounds(inst, p.name)
            dims = [
                len(
                    port_loops(
                        inst,
                        p.name,
                        (n.inputs | n.outputs)[p.name],
                        loops[n.id],
                        p.name in carried_ports(n),
                        seed_fold(n),
                        held_seed(n) > 0,
                    )
                )
                for n in mine
            ]
            hold = held_seed(mine[0]) if mine and p.name == SEED else 0
            if mine and p.direction == "out" and drained(mine[0]):  # NB (D237): in parts too
                hold = drained(mine[0])
            # NB (D231): a port of several types is the widest's streamer; a narrower task turns
            # on its first channels
            types = port_types(graph, name, p.name)
            dtype = types[0] if types else port_dtype(graph, mine, p.name)
            several = tuple(types) if len(types) > 1 else ()
            num_slc = slices_per_word(dtype, platform.l1.width_bits)
            num_ch = platform.num_ch(s)
            write = p.direction == "out"
            if mine and copy_loops(graph, mine[0]):  # copies x lanes, by memory stride
                wide = type_node(graph, name, p.name, dtype) if several else mine[0]
                sb = port_shape(graph, wide, p.name, list(sb))
                d_out, d_in, words = port_words(dtype, sb, write, platform.l1.width_bits)
                if hold:  # NB (D226, D237): a held seed or a drain moves its beat in parts
                    words, _ = hold_parts(words, hold)
                    sb, dims = [words * num_slc], [d + 1 for d in dims]
                out[s] = Streamer(
                    s, name, p.name, write, tuple(sb), max([1, *dims]), platform.options(s),
                    dtype, num_slc, num_ch if num_ch is not None else words, d_out, d_in,
                    several,
                )  # fmt: skip
                continue
            if hold and prod(sb) % num_slc == 0:  # NB (D226, D237): in parts, a loop more
                k, _ = hold_parts(prod(sb) // num_slc, hold)
                sb, dims = [k * num_slc], [d + 1 for d in dims]
            d_out = packed(dtype, prod(sb), write, platform.l1.width_bits)
            d_in = sliced(dtype, prod(sb), write, platform.l1.width_bits)
            if num_ch is None and max(d_out, d_in) > 1:
                num_ch = 1
            if num_ch is None:
                if prod(sb) % num_slc:
                    raise ValueError(
                        f"streamer {s}: {prod(sb)} lanes of {dtype} are not whole words of "
                        f"num_slc = {num_slc} (connect.pack)"
                    )
                num_ch = prod(sb) // num_slc
            out[s] = Streamer(
                s, name, p.name, p.direction == "out", tuple(sb), max([1, *dims]),
                platform.options(s), dtype, num_slc, num_ch, d_out, d_in, several,
            )  # fmt: skip
    return out


def type_words(graph: Graph, node: Node, port: str, dtype: str,
               width_bits: int) -> tuple[int, ...]:  # fmt: skip
    """A port's beat in words at ``dtype`` on ``node``, fastest first: its lanes and
    copies by its container's strides (``port_shape``), the fastest over num_slc."""
    m = (node.inputs | node.outputs)[port]
    lanes = memlet_spatial_bounds(m, graph.bound_symbols, f"node {node.id}.{port}") or [1]
    sb = port_shape(graph, node, port, lanes) if copy_loops(graph, node) else [prod(lanes)]
    return (-(-sb[0] // slices_per_word(dtype, width_bits)), *sb[1:])


def type_bounds(graph: Graph, s: Streamer, dtype: str, width_bits: int) -> tuple[int, ...]:
    """A typed streamer's spatial bounds in words for its tasks of ``dtype``; the
    widest's are the streamer's (``word_bounds``)."""
    if dtype == s.dtype:
        return word_bounds(s)
    return type_words(graph, type_node(graph, s.instance, s.port, dtype), s.port, dtype,
                      width_bits)  # fmt: skip
