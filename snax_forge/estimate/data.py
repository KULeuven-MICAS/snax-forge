"""The data side of the ideal estimate (CONTRACTS, "Estimate"): per container, outer port and
tailed split.

    containers(graph) -> dict[str, ContainerData]   placement, bytes, L1 reads and writes
    ports(graph) -> dict[str, PortData]             per outer port its loops, beats and num_ch
    splits(graph) -> dict[str, SplitData]           per tailed split its W and lane use

``outer_ports`` gives the bound ports on no link. A port's beats come from the firing loops its
streamer runs over (design/streamers.py's ``port_loops``), its num_slc as the DFG viewer's
``packing``; a packed output's or a sliced input's beats are its words (its innermost loop
over d_out or d_in), a halo's stream one loop of them, a held seed's beat its parts. A link's and a local value's traffic is not
L1 traffic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from typing import Any

import numpy as np

from snax_forge import expr
from snax_forge.design.streamers import (
    TAIL_OF,
    accelerated,
    copy_loops,
    drained,
    firing_loops,
    halo_of,
    held_seed,
    hold_parts,
    instance_of,
    links,
    no_streamer,
    per_word,
    port_loops,
    port_shape,
    port_words,
    seed_fold,
    slices_per_word,
    stream_lanes,
    tail_nodes,
    unplaced,
)
from snax_forge.dfg import Graph, Node
from snax_forge.dfg.execute import carried_ports
from snax_forge.dfg.pad import padded_shape, split_factor, tailed_split
from snax_forge.dfg.subset import map_range

WORD_BITS = 64


@dataclass
class ContainerData:
    placement: str
    bytes: int
    reads: int = 0
    writes: int = 0
    depth: int | None = None  # a link's

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"placement": self.placement}
        if self.depth is not None:
            d["depth"] = self.depth
        return d | {"bytes": self.bytes, "reads": self.reads, "writes": self.writes}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ContainerData:
        return cls(d["placement"], d["bytes"], d["reads"], d["writes"], d.get("depth"))


@dataclass
class PortData:
    container: str
    loops: list[tuple[str, int]] = field(default_factory=list)
    beats: int = 0
    num_ch: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"container": self.container, "loops": [list(lp) for lp in self.loops],
                "beats": self.beats, "num_ch": self.num_ch}  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PortData:
        return cls(d["container"], [(v, c) for v, c in d["loops"]], d["beats"], d["num_ch"])


@dataclass
class SplitData:
    n: int
    w: int

    @property
    def lane_use(self) -> float:
        return self.n / (-(-self.n // self.w) * self.w)

    def to_dict(self) -> dict[str, Any]:
        return {"n": self.n, "w": self.w, "lane_use": self.lane_use}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SplitData:
        return cls(d["n"], d["w"])


def _bits(graph: Graph, c: str) -> int:
    return np.dtype(graph.containers[c].dtype).itemsize * 8


def _num_ch(graph: Graph, c: str, lanes: int) -> int:
    return -(-lanes // slices_per_word(graph.containers[c].dtype, WORD_BITS))


def outer_ports(graph: Graph) -> list[tuple[Node, str, PortData]]:
    """Every bound node's ports with a streamer (on no link, not a fork's but its first),
    each with what it moves in one task; a tail node's, after the node it carries, move its
    output through the tail's writer."""
    linked = no_streamer(graph)
    out = []
    order = accelerated(graph)
    for t in tail_nodes(graph):
        at = next(i for i, n in enumerate(order) if n.id == t.attrs[TAIL_OF]["node"])
        order.insert(at + 1, t)
    for n in order:
        inst, loops = instance_of(n), firing_loops(graph, n)
        for p in inst.ports:
            if f"{n.attrs['instance']}.{p.name}" in linked:
                continue
            m = (n.inputs | n.outputs)[p.name]
            hold = held_seed(n) if p.name == "seed" else 0
            mine = port_loops(inst, p.name, m, loops, p.name in carried_ports(n), seed_fold(n),
                              hold > 0)  # fmt: skip
            counts = [lp.count for lp in mine]
            lanes = stream_lanes(graph, n, inst, p.name)  # one for a broadcast
            dtype = graph.containers[m.data].dtype
            d = per_word(dtype, lanes, WORD_BITS)
            num_ch = _num_ch(graph, m.data, lanes)
            if copy_loops(graph, n):  # a beat over the copies, by memory stride
                shape = port_shape(graph, n, p.name, [lanes])
                d_out, d_in, num_ch = port_words(dtype, shape, p.name in n.outputs, WORD_BITS)
                d = max(d_out, d_in)
            if p.direction == "out" and drained(n):  # a drained output: a narrower writer too
                hold = drained(n)
            if hold:  # a held seed: its beat in parts of a narrower streamer
                num_ch, parts = hold_parts(num_ch, hold)
                counts.append(parts)
            if halo_of(graph, f"{n.attrs['instance']}.{p.name}") is not None:  # one loop of beats
                beats = -(-prod(counts) // d)
            else:
                if d > 1:  # words: the innermost loop of more than one push or pop over d
                    k = next((i for i in range(len(counts) - 1, -1, -1) if counts[i] > 1), None)
                    if k is not None:
                        counts[k] = -(-counts[k] // d)
                beats = prod(counts)
            out.append((n, p.name, PortData(m.data, [(lp.var, lp.count) for lp in mine],
                                            beats, num_ch)))  # fmt: skip
    return out


def containers(graph: Graph) -> dict[str, ContainerData]:
    """Every container's placement, bytes and L1 traffic (module doc)."""
    linked = {k.attrs["container"]: k.attrs["depth"] for k in links(graph)}
    out = {}
    for c, cont in graph.containers.items():
        size = prod(padded_shape(graph, c)) * np.dtype(cont.dtype).itemsize
        if c in linked:
            out[c] = ContainerData("link", size, depth=linked[c])
        else:
            out[c] = ContainerData("local" if "loop.local" in cont.attrs else "l1", size)
    off_l1 = unplaced(graph)
    for n, name, port in outer_ports(graph):
        words = port.beats * port.num_ch
        if name in n.inputs:
            out[port.container].reads += words
        else:
            out[port.container].writes += words
    symbols = graph.bound_symbols
    for n, outer in graph.walk():
        if n.kind != "tasklet":
            continue
        iterations = prod(len(map_range(m.attrs["range"], symbols, m.id)) for m in outer
                          if m.kind == "map")  # fmt: skip
        for side, memlets in (("reads", n.inputs), ("writes", n.outputs)):
            for m in memlets.values():
                if m.data not in off_l1:
                    words = -(-iterations * _bits(graph, m.data) // WORD_BITS)
                    setattr(out[m.data], side, getattr(out[m.data], side) + words)
    return out


def ports(graph: Graph) -> dict[str, PortData]:
    """Per outer port, ``<instance>.<port>``: its first node's loops, beats and num_ch."""
    out: dict[str, PortData] = {}
    for n, name, port in outer_ports(graph):
        out.setdefault(f"{n.attrs['instance']}.{name}", port)
    return out


def splits(graph: Graph) -> dict[str, SplitData]:
    """Per map with a tail, its n and W (module doc)."""
    out = {}
    for n, _ in graph.walk():
        split = tailed_split(n)
        if split is None:
            continue
        out[n.id] = SplitData(int(expr.evaluate(split["valid"], graph.bound_symbols)),
                              split_factor(n))  # fmt: skip
    return out
