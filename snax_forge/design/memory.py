"""The memory plan: where every container lives.

``plan`` gives each container a layout per memory it lives in (``lower.layout.Layout``), made by
three passes registered by name (``register_memory_pass``): residency (``default_residency``),
layout (``contiguous_layout``, ``padded_rows_layout``, ``staggered_layout``, ``tiled_layout``,
``interleaved_layout``) and placement
(``contiguous_placement``, ``reuse_placement`` over ``lifetimes``), around the pins of the ``MemorySpec``. The plan, the passes, the
pins and ``memory.json`` are CONTRACTS, "Memory plan and design point". Beyond it: a container
read only through slot connectors (a CSR's value, which the core writes) lives in L2 when the
platform has one, else in L1; a layout the DMA moves keeps its last beat to itself.

Passes read a ``MemoryContext``; its ``accesses`` (each accelerator port's element indices in
the order the port takes them, beat by beat, independent of any layout) are grouped by the node
that runs them together, for a policy that compares the bank sequences of candidate layouts
without running the model. The defaults read only shapes and sizes. Nothing here judges the
plan: the ``memory`` checks (check.py) do, ``pin_problems`` the pins and passes that name nothing.
"""

from __future__ import annotations

import difflib
import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from math import prod
from pathlib import Path
from typing import Any

import numpy as np

from snax_forge import expr
from snax_forge.common import JsonFile, plain
from snax_forge.dfg import Graph, Node
from snax_forge.dfg.pad import padded_shape
from snax_forge.dfg.subset import map_range, parse_dim
from snax_forge.lower.layout import Layout, moved_bytes, over, round_up

from .platform import Platform
from .problems import DesignError, Problem, read_json

PASS_KINDS = ("residency", "layout", "placement")
DEFAULT_PASSES = {"residency": "default", "layout": "contiguous", "placement": "contiguous"}
MEMORIES = ("l2", "l1")  # the order layouts are written in


# =============================================================================
# What the user controls: passes and pins
# =============================================================================


@dataclass(frozen=True)
class MemorySpec:
    """The passes to run and the changes (pins) made with ``--set memory.PATH=VALUE``."""

    passes: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PASSES))
    changes: dict[str, Any] = field(default_factory=dict)

    def pins(self) -> dict[tuple[str, str], int]:
        """``(container, memory) -> base`` for every pinned base."""
        out = {}
        for path, v in self.changes.items():
            parts = path.split(".")
            if len(parts) == 3 and parts[2] == "base":
                out[(parts[0], parts[1])] = v
        return out

    def with_changes(self, sets: Sequence[tuple[str, Any]]) -> MemorySpec:
        """The spec with ``sets`` applied; the shape of each path is checked here,
        what it names (containers, memories, passes) by the memory.pin check."""
        problems = []
        passes, changes = dict(self.passes), dict(self.changes)
        for path, value in sets:
            where = f"memory.{path}"
            parts = path.split(".")
            if len(parts) == 2 and parts[0] == "passes":
                if parts[1] not in PASS_KINDS:
                    problems.append(Problem("memory.pin", where, f"no pass {parts[1]!r} (passes: {list(PASS_KINDS)})"))  # fmt: skip
                elif not isinstance(value, str):
                    problems.append(Problem("memory.pin", where, f"must be a pass name, got {value!r}"))  # fmt: skip
                else:
                    passes[parts[1]] = value
                    changes.pop(path, None)
                    changes[path] = value
                continue
            if len(parts) != 3 or not all(parts):
                problems.append(
                    Problem(
                        "memory.pin", where,
                        "give <container>.<memory>.base or passes.<pass>",
                    )
                )  # fmt: skip
                continue
            if parts[2] != "base":
                problems.append(Problem("memory.pin", where, "only a base can be pinned (<container>.<memory>.base)"))  # fmt: skip
                continue
            if isinstance(value, bool) or type(value) is not int:
                problems.append(Problem("memory.pin", where, f"must be an int byte address, got {value!r}"))  # fmt: skip
                continue
            changes.pop(path, None)
            changes[path] = value
        if problems:
            raise DesignError(problems, "memory --set")
        return MemorySpec(passes, changes)

    def to_dict(self) -> dict[str, Any]:
        return {"passes": dict(self.passes), "changes": plain(self.changes)}

    @classmethod
    def from_dict(cls, d: Any) -> MemorySpec:
        """From a memory working copy or a design point's ``memory`` (its layouts ignored)."""
        if not isinstance(d, Mapping):
            raise DesignError([Problem("memory.pin", "memory", f"must be an object, got {d!r}")])
        passes = d.get("passes", DEFAULT_PASSES)
        changes = d.get("changes", {})
        if not isinstance(passes, Mapping) or not isinstance(changes, Mapping):
            raise DesignError([Problem("memory.pin", "memory", "passes and changes must be objects")])  # fmt: skip
        spec = cls(dict(DEFAULT_PASSES))
        sets = [(f"passes.{k}", v) for k, v in passes.items()] + list(changes.items())
        new = spec.with_changes(sets)
        return MemorySpec(new.passes, dict(changes))

    @classmethod
    def load(cls, path: str | Path) -> MemorySpec:
        return cls.from_dict(read_json(path, "memory.pin"))


# =============================================================================
# What passes see
# =============================================================================


@dataclass(frozen=True)
class Access:
    """One accelerator port's elements in the order it takes them."""

    node: str
    connector: str
    container: str
    instance: str
    direction: str
    indices: np.ndarray  # (beats, lanes, ndim) element indices


@dataclass
class MemoryContext:
    """The graph (symbols bound) and the platform, with what passes ask about them."""

    graph: Graph
    platform: Platform

    @property
    def symbols(self) -> dict[str, int]:
        return self.graph.bound_symbols

    @property
    def containers(self) -> list[str]:
        return list(self.graph.containers)

    def shape(self, container: str) -> tuple[int, ...]:
        c = self.graph.containers[container]
        return tuple(int(expr.evaluate(s, self.symbols)) for s in c.shape)

    @property
    def memories(self) -> list[str]:
        return ["l2", "l1"] if self.platform.l2 is not None else ["l1"]

    def word_bytes(self, mem: str) -> int:
        """A bank word's bytes: what a base aligns to."""
        cfg = self.platform.l2 if mem == "l2" else self.platform.l1
        return cfg.width_bits // 8

    def padded(self, container: str) -> tuple[int, ...]:
        """The container's shape with a tail's padding (dfg/pad.py); its shape when it
        has none."""
        return padded_shape(self.graph, container)

    def block(self, container: str, lay: Layout) -> Layout:
        """``lay`` over the container's padded shape: the block it takes in memory."""
        return over(lay, self.padded(container))

    def elem_bytes(self, container: str) -> int:
        """An element's bytes: the container's dtype itemsize (a word holds several of a
        narrower one)."""
        return np.dtype(self.graph.containers[container].dtype).itemsize

    @property
    def beat_bytes(self) -> int:
        """The DMA's wide beat: the alignment of what it moves."""
        return self.platform.l1.wide_bits // 8

    def span(self, mem: str) -> tuple[int, int]:
        """The memory's bytes, ``[start, end)``."""
        if mem == "l2":
            l2 = self.platform.l2
            return l2.base_addr, l2.base_addr + l2.size_bytes
        l1 = self.platform.l1
        return l1.base_addr, l1.base_addr + l1.size_bytes

    @cached_property
    def accesses(self) -> list[Access]:
        """Every accelerator port's element-index stream, in execution order."""
        out = []
        for node, outer in self.graph.walk():
            if node.kind != "accelerated":
                continue
            for conn, m in {**node.inputs, **node.outputs}.items():
                out.append(
                    Access(
                        node.id, conn, m.data, node.attrs["instance"],
                        "in" if conn in node.inputs else "out",
                        _stream(m.subset, outer, self.symbols),
                    )
                )  # fmt: skip
        return out

    def groups(self) -> dict[str, list[Access]]:
        """The accesses that run together: one group per accelerated node."""
        out: dict[str, list[Access]] = {}
        for a in self.accesses:
            out.setdefault(a.node, []).append(a)
        return out


def _stream(subset: list[Any], outer: tuple[Node, ...], symbols: dict[str, int]) -> np.ndarray:
    """A memlet's element indices over the maps around it, outermost first: (beats, lanes, ndim)."""
    loops = []
    for m in outer:
        if m.kind != "map":
            continue
        loops.append((m.attrs["var"], map_range(m.attrs["range"], symbols, m.id)))
    beats = []
    for values in itertools.product(*(r for _, r in loops)):
        env = {**symbols, **{v: x for (v, _), x in zip(loops, values, strict=True)}}
        axes = []
        for dim in subset:
            parts = parse_dim(dim, "subset")
            if len(parts) == 1:
                axes.append(np.array([expr.evaluate(parts[0], env)]))
            else:
                lo, hi = expr.evaluate(parts[0], env), expr.evaluate(parts[1], env)
                axes.append(np.arange(lo, hi, parts[2]))
        mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))
        beats.append(mesh)
    if not beats:
        return np.zeros((0, 0, len(subset)), dtype=np.int64)
    return np.stack(beats).astype(np.int64)


# =============================================================================
# The passes
# =============================================================================

Residency = Callable[[MemoryContext], dict[str, list[str]]]
LayoutPass = Callable[[MemoryContext, dict[str, list[str]]], dict[str, dict[str, Layout]]]
Placement = Callable[
    [MemoryContext, dict[str, dict[str, Layout]], dict[tuple[str, str], int]],
    dict[str, dict[str, int]],
]

MemoryPass = Residency | LayoutPass | Placement
MEMORY_PASSES: dict[str, dict[str, MemoryPass]] = {k: {} for k in PASS_KINDS}


def register_memory_pass(kind: str, name: str, fn: MemoryPass) -> None:
    """Add a pass of ``kind`` (residency, layout, placement) under ``name``."""
    if kind not in PASS_KINDS:
        raise ValueError(f"unknown pass kind {kind!r} ({list(PASS_KINDS)})")
    if name in MEMORY_PASSES[kind]:
        raise ValueError(f"{kind} pass {name!r} already registered")
    MEMORY_PASSES[kind][name] = fn


def default_residency(ctx: MemoryContext) -> dict[str, list[str]]:
    from .streamers import slot_containers, unplaced

    none = unplaced(ctx.graph)  # a link's and a fused nest's local value: in no memory
    core = slot_containers(ctx.graph)  # a CSR's value: the core's memory, the first
    out = {}
    for name, c in ctx.graph.containers.items():
        out[name] = ([] if name in none else ctx.memories[:1] if name in core
                     else ["l1"] if c.transient else ctx.memories)  # fmt: skip
    return out


def contiguous_layout(
    ctx: MemoryContext, residency: dict[str, list[str]]
) -> dict[str, dict[str, Layout]]:
    return {
        c: {
            m: Layout(
                0, ctx.shape(c), Layout.contiguous(0, ctx.padded(c), ctx.elem_bytes(c)).strides
            )
            for m in mems
        }
        for c, mems in residency.items()
    }


def contiguous_placement(
    ctx: MemoryContext,
    layouts: dict[str, dict[str, Layout]],
    pins: dict[tuple[str, str], int],
) -> dict[str, dict[str, int]]:
    bases: dict[str, dict[str, int]] = {c: {} for c in layouts}
    word = ctx.word_bytes("l1")
    taken: list[tuple[int, int]] = []
    for (c, m), b in pins.items():
        if m == "l1" and c in layouts and "l1" in layouts[c]:
            lo, hi = ctx.block(c, replace(layouts[c]["l1"], base=b)).extent(ctx.elem_bytes(c))
            taken.append((lo, hi))
            bases[c]["l1"] = b
    cursor = ctx.span("l1")[0]
    gapped: list[tuple[int, int]] = []  # (base, slot) of the tiles with gaps placed so far
    for c in ctx.containers:
        if "l1" not in layouts.get(c, {}) or (c, "l1") in pins:
            continue
        lay = ctx.block(c, layouts[c]["l1"])  # a tail's pads take memory too
        moved = "l2" in layouts[c]
        a = ctx.beat_bytes if moved else word
        elem = ctx.elem_bytes(c)
        ts = lay.tile_slot(elem)
        if ts is not None and ts[0] < ts[1]:  # tiles with gaps: fill another's first
            parts = lay.occupied(elem)
            free = [b + k for b, slot in gapped if slot == ts[1]
                    for k in range(ts[0], slot, ts[0])]  # fmt: skip
            for base in [*free, None]:
                if base is None:
                    base = round_up(cursor - parts[0][0], max(a, ts[1]))
                    while any(base + lo < thi and tlo < base + hi
                              for lo, hi in parts for tlo, thi in taken):  # fmt: skip
                        base += max(a, ts[1])
                    gapped.append((base, ts[1]))
                    cursor = max(cursor, base + parts[-1][1])
                    break
                if not any(base + lo < thi and tlo < base + hi
                           for lo, hi in parts for tlo, thi in taken):  # fmt: skip
                    cursor = max(cursor, base + parts[-1][1])
                    break
            bases[c]["l1"] = base
            taken += [(base + lo, base + hi) for lo, hi in parts]
            continue
        lo0, hi0 = lay.extent(elem)  # with base 0
        if moved:  # the DMA moves whole beats: keep the padding free
            hi0 = lo0 + moved_bytes(lay, elem, a)
        base = round_up(cursor - lo0, a)
        clash = True
        while clash:
            clash = False
            for tlo, thi in sorted(taken):
                if base + lo0 < thi and tlo < base + hi0:
                    base, clash = round_up(thi - lo0, a), True
        bases[c]["l1"] = base
        taken.append((base + lo0, base + hi0))
        cursor = base + hi0
    return bases


def lifetimes(graph: Graph) -> dict[str, tuple[int, int]]:
    """Per container its steps, ``(first, last)``: the accelerator tasks and DMA copies that
    touch it, numbered in the body's order, a linked group's run one step (``group_runs``). A
    container no step touches (read through a slot only) lives throughout."""
    from .streamers import group_runs

    head = {m.id: run[next(iter(run))].id for runs in group_runs(graph).values()
            for run in runs for m in run.values()}  # fmt: skip
    step: dict[str, int] = {}
    out: dict[str, tuple[int, int]] = {}
    for n, _ in graph.walk():
        if n.kind not in ("accelerated", "transpose"):
            continue
        i = step.setdefault(head.get(n.id, n.id), len(step))
        for m in n.memlets():
            lo, hi = out.get(m.data, (i, i))
            out[m.data] = (min(lo, i), max(hi, i))
    whole = (0, max(len(step) - 1, 0))
    return {c: out.get(c, whole) for c in graph.containers}


def apart(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """Two lifetimes with no step in common."""
    return a[1] < b[0] or b[1] < a[0]


def reuse_placement(
    ctx: MemoryContext,
    layouts: dict[str, dict[str, Layout]],
    pins: dict[tuple[str, str], int],
) -> dict[str, dict[str, int]]:
    """``contiguous``, but a container may take the bytes of one whose steps it shares none of
    (``lifetimes``): each, in the order of its first step, at the lowest aligned base
    clear of every container placed so far whose lifetime meets its own. A pin keeps its base
    and its bytes for the whole program. LOWER makes the first task on the bytes wait for the
    last one on their earlier container."""
    life = lifetimes(ctx.graph)
    bases: dict[str, dict[str, int]] = {c: {} for c in layouts}
    taken: list[tuple[int, int, tuple[int, int]]] = []  # (lo, hi, lifetime)
    always = (0, max(hi for _, hi in life.values()) if life else 0)
    for (c, m), b in pins.items():
        if m == "l1" and c in layouts and "l1" in layouts[c]:
            lo, hi = ctx.block(c, replace(layouts[c]["l1"], base=b)).extent(ctx.elem_bytes(c))
            taken.append((lo, hi, always))
            bases[c]["l1"] = b
    start = ctx.span("l1")[0]
    order = sorted((c for c in ctx.containers
                    if "l1" in layouts.get(c, {}) and (c, "l1") not in pins),
                   key=lambda c: life[c][0])  # fmt: skip
    for c in order:
        lay, elem = ctx.block(c, layouts[c]["l1"]), ctx.elem_bytes(c)
        moved = "l2" in layouts[c]
        a = ctx.beat_bytes if moved else ctx.word_bytes("l1")
        lo0, hi0 = lay.extent(elem)  # with base 0
        if moved:  # the DMA moves whole beats: keep the padding free
            hi0 = lo0 + moved_bytes(lay, elem, a)
        base = round_up(start - lo0, a)
        clash = True
        while clash:
            clash = False
            for tlo, thi, t in sorted(taken):
                if not apart(t, life[c]) and base + lo0 < thi and tlo < base + hi0:
                    base, clash = round_up(thi - lo0, a), True
        bases[c]["l1"] = base
        taken.append((base + lo0, base + hi0, life[c]))
    return bases


def padded_rows_layout(
    ctx: MemoryContext, residency: dict[str, list[str]]
) -> dict[str, dict[str, Layout]]:
    """``contiguous``, but every container of two or more dimensions has its rows a whole odd
    number of words apart, the smallest at least the row's: a column read by W lanes then
    falls in W distinct banks (bank count a power of two). A row is the last dimension
    longer than one, with the ones after it (an ``[H, W, 1]`` input's row is its W
    pixels): the gap then never falls inside a word a port reads whole or slices. The
    dimensions before keep row-major over the pitched rows; the pad elements are zero
    (gen/data.py), never read. In every memory the container lives in, L2 included, so the
    DMA copies one contiguous block (``lower.layout.over``)."""
    out = contiguous_layout(ctx, residency)
    for c, mems in out.items():
        padded, elem = ctx.padded(c), ctx.elem_bytes(c)
        row = max((d for d, n in enumerate(padded) if n > 1), default=0)
        if row < 1:
            continue
        for m, lay in mems.items():
            word = ctx.word_bytes(m)
            words = -(-padded[row] * elem // word)  # the row in whole words
            words += 1 - words % 2  # the smallest odd at least it
            pitched = (*padded[:row], words * word // elem, *padded[row + 1 :])
            mems[m] = Layout(0, lay.shape, Layout.contiguous(0, pitched, elem).strides)
    return out


def staggered_layout(
    ctx: MemoryContext, residency: dict[str, list[str]]
) -> dict[str, dict[str, Layout]]:
    """``contiguous``, but a container whose beats meet in a bank has its rows a whole number of
    words apart, the pitch that spreads them best: an array's 8 rows of 4 words (an int32 C
    block) then step 4 banks a row and take the 32 banks once, where ``padded_rows``' odd
    pitch steps one and leaves 4 words on a bank. A beat is a port's copies and lanes
    (``_beat_offsets``), taken from every streamed port on the container; the pitch is the
    smallest of the row's words up to a row of banks more that brings its worst beat to the
    fewest words on one bank, kept only below the contiguous layout's. Rows as ``padded_rows``
    (the last dimension longer than one), the pitch L1's, the same in L2."""
    from .streamers import accelerated, no_streamer, tail_nodes

    out = contiguous_layout(ctx, residency)
    g, banks, word = ctx.graph, ctx.platform.l1.n_banks, ctx.word_bytes("l1")
    beats: dict[str, list[np.ndarray]] = {}
    linked = no_streamer(g)
    for n in [*accelerated(g), *tail_nodes(g)]:
        for port, m in (n.inputs | n.outputs).items():
            if m.data in out and f"{n.attrs['instance']}.{port}" not in linked:
                beats.setdefault(m.data, []).append(_beat_offsets(g, n, port))
    for c, mems in out.items():
        padded, elem = ctx.padded(c), ctx.elem_bytes(c)
        row = max((d for d, k in enumerate(padded) if k > 1), default=0)
        if row < 1 or c not in beats or any(word % ctx.word_bytes(m) for m in mems):
            continue
        n_row = prod(padded[row:])  # the row's elements, the dimensions of one after it
        rw = -(-n_row * elem // word)

        def worst(p: int | None, c: str = c, n: int = n_row, e: int = elem) -> int:
            return _bank_load(beats[c], n, e, word, banks, p)

        cost, pitch = min((worst(p), p) for p in range(rw, rw + banks + 1))
        if cost >= worst(None):
            continue
        pitched = (*padded[:row], pitch * word // elem, *padded[row + 1 :])
        for m, lay in mems.items():
            mems[m] = Layout(0, lay.shape, Layout.contiguous(0, pitched, elem).strides)
    return out


def _bank_load(beats: list[np.ndarray], n_row: int, elem: int, word: int, banks: int,
               pitch: int | None) -> int:  # fmt: skip
    """The most words of one beat on a bank: each beat's element offsets (row-major, rows of
    ``n_row``) at rows ``pitch`` words apart, contiguous when None."""
    most = 1
    for offs in beats:
        q, col = offs // n_row, offs % n_row
        at = offs * elem if pitch is None else q * pitch * word + col * elem
        most = max(most, int(np.bincount(np.unique(at // word) % banks).max()))
    return most


def _beat_offsets(graph: Graph, node: Node, port: str) -> np.ndarray:
    """The element offsets one beat of ``port`` takes in its container's row-major layout: its
    copies and lanes (``_beat_dims``), or its lanes alone without copies (one for a
    broadcast)."""
    from .streamers import _beat_dims, _range_count, _strides

    m = (node.inputs | node.outputs)[port]
    what = f"node {node.id}.{port}"
    strides = _strides(graph, m.data)
    ranged = [(k, parse_dim(d, what)) for k, d in enumerate(m.subset)]
    ranged = [(k, parts) for k, parts in ranged if len(parts) == 3]
    lanes = [_range_count(graph, parts, what) for _, parts in ranged] or [1]
    try:
        dims = [(st, b) for st, b, _ in _beat_dims(graph, node, port, [prod(lanes)])]
    except ValueError:
        dims = []
    if not dims:
        dims = [(parts[2] * strides[k], n) for (k, parts), n in zip(ranged, lanes, strict=False)]
    offs = np.zeros(1, dtype=np.int64)
    for st, b in dims:
        offs = (offs[:, None] + st * np.arange(b, dtype=np.int64)[None, :]).ravel()
    return offs


def tiled_layout(
    ctx: MemoryContext, residency: dict[str, list[str]]
) -> dict[str, dict[str, Layout]]:
    """``contiguous``, but a container that every node touching it reads or writes as one block
    a beat, the same block of two or more dimensions (an array's lanes and copies,
    ``port_tile``), is stored in tiles of that block (``Layout.tiled``): GeMMX's layout,
    each beat a run of whole words. A tile's row must be whole L1 words and the padded shape
    whole tiles; a container that misses either stays contiguous. In every memory it lives in,
    so the DMA copies one block and data.h writes it tiled."""
    from .streamers import port_tile

    out = contiguous_layout(ctx, residency)
    tiles: dict[str, set[tuple[int, ...] | None]] = {}
    for node, _ in ctx.graph.walk():
        for conn, m in {**node.inputs, **node.outputs}.items():
            t = port_tile(ctx.graph, node, conn) if node.kind == "accelerated" else None
            tiles.setdefault(m.data, set()).add(t)
    word = ctx.word_bytes("l1")
    for c, ts in tiles.items():
        if len(ts) != 1 or not out.get(c):
            continue
        (t,) = ts
        padded, elem = ctx.padded(c), ctx.elem_bytes(c)
        if t is None or sum(x > 1 for x in t) < 2 or (t[-1] * elem) % word:
            continue
        if any(p % x for p, x in zip(padded, t, strict=True)):
            continue
        lay = replace(Layout.tiled(0, padded, t, elem), shape=ctx.shape(c))
        out[c] = dict.fromkeys(out[c], lay)
    return out


def interleaved_layout(
    ctx: MemoryContext, residency: dict[str, list[str]]
) -> dict[str, dict[str, Layout]]:
    """``tiled``, but the p tiled inputs a node reads together, their tiles each whole DMA
    beats, get in L1 a slot of p times the largest tile, so that placement puts input j's tiles
    in the gaps j tiles after the first's (``contiguous_placement``). When p slots fit a
    whole number of times in a row of banks, two inputs' tiles then never share a bank, whatever
    tiles a firing reads. L2 keeps the tiles packed; the DMA copies them as a 2-D copy."""
    out = tiled_layout(ctx, residency)
    beat, row = ctx.beat_bytes, ctx.word_bytes("l1") * ctx.platform.l1.n_banks
    want: dict[str, int] = {}
    for node, _ in ctx.graph.walk():
        if node.kind != "accelerated":
            continue
        ins = sorted({m.data for m in node.inputs.values()})
        sizes = {}
        for c in ins:
            lay = out.get(c, {}).get("l1")
            ts = lay.tile_slot(ctx.elem_bytes(c)) if lay is not None else None
            if ts is not None and "l2" in out[c] and not ts[0] % beat:
                sizes[c] = ts[0]
        if len(sizes) < 2:
            continue
        slot = len(sizes) * max(sizes.values())
        if row % slot:
            continue
        for c in sizes:
            want[c] = slot if want.get(c, slot) == slot else -1  # two nodes disagree: none
    for c, slot in want.items():
        if slot > 0:
            lay = out[c]["l1"]
            tiled = Layout.tiled(0, ctx.padded(c), lay.tile, ctx.elem_bytes(c), slot)
            out[c]["l1"] = replace(tiled, shape=lay.shape)
    return out


register_memory_pass("residency", "default", default_residency)
register_memory_pass("layout", "contiguous", contiguous_layout)
register_memory_pass("layout", "padded_rows", padded_rows_layout)
register_memory_pass("layout", "staggered", staggered_layout)
register_memory_pass("layout", "tiled", tiled_layout)
register_memory_pass("layout", "interleaved", interleaved_layout)
register_memory_pass("placement", "contiguous", contiguous_placement)
register_memory_pass("placement", "reuse", reuse_placement)


# =============================================================================
# The plan
# =============================================================================


@dataclass(frozen=True)
class MemoryPlan(JsonFile):
    """The passes run, the pins, and the layouts they gave: container -> memory -> Layout."""

    passes: dict[str, str]
    changes: dict[str, Any]
    layouts: dict[str, dict[str, Layout]]

    @property
    def spec(self) -> MemorySpec:
        return MemorySpec(dict(self.passes), dict(self.changes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "passes": dict(self.passes),
            "changes": plain(self.changes),
            "layouts": {
                c: {m: lay.to_dict() for m, lay in mems.items()} for c, mems in self.layouts.items()
            },
        }

    @classmethod
    def from_dict(cls, d: Any) -> MemoryPlan:
        spec = MemorySpec.from_dict(d)
        layouts = d.get("layouts", {})
        problems, out = [], {}
        if not isinstance(layouts, Mapping):
            raise DesignError([Problem("memory.layout", "memory.layouts", "must be an object")])
        for c, mems in layouts.items():
            out[c] = {}
            for m, lay in (mems or {}).items():
                try:
                    out[c][m] = Layout.from_dict(lay)
                except (TypeError, ValueError) as e:
                    problems.append(Problem("memory.layout", f"memory.layouts.{c}.{m}", str(e)))
        if problems:
            raise DesignError(problems)
        return cls(spec.passes, spec.changes, out)


def plan(ctx: MemoryContext, spec: MemorySpec) -> MemoryPlan:
    """Run the spec's passes; the plan is judged by the memory checks, not here."""
    residency = MEMORY_PASSES["residency"][spec.passes["residency"]](ctx)
    shapes = MEMORY_PASSES["layout"][spec.passes["layout"]](ctx, residency)
    pins = {k: v for k, v in spec.pins().items() if k[0] in shapes and k[1] in shapes[k[0]]}
    bases = MEMORY_PASSES["placement"][spec.passes["placement"]](ctx, shapes, pins)
    layouts = {
        c: {
            m: replace(shapes[c][m], base=bases[c][m]) if m == "l1" else shapes[c][m]
            for m in MEMORIES
            if m in shapes[c]
        }
        for c in shapes
    }  # fmt: skip
    return MemoryPlan(dict(spec.passes), dict(spec.changes), layouts)


def pin_problems(ctx: MemoryContext, spec: MemorySpec) -> list[Problem]:
    """Pins and passes that name nothing: an unknown container, memory or pass."""
    out = []
    for kind, name in spec.passes.items():
        if name not in MEMORY_PASSES[kind]:
            out.append(
                Problem(
                    "memory.pin", f"memory.passes.{kind}",
                    f"no {kind} pass {name!r} (registered: {sorted(MEMORY_PASSES[kind])})",
                )
            )  # fmt: skip
    if out:
        return out
    residency = MEMORY_PASSES["residency"][spec.passes["residency"]](ctx)
    for c, m in spec.pins():
        where = f"memory.{c}.{m}.base"
        if c not in ctx.graph.containers:
            close = difflib.get_close_matches(c, ctx.containers, n=1)
            out.append(
                Problem(
                    "memory.pin", where, f"no container {c!r} (containers: {ctx.containers})",
                    f"did you mean memory.{close[0]}.{m}.base?" if close else None,
                )
            )  # fmt: skip
        elif m not in residency.get(c, []):
            out.append(
                Problem(
                    "memory.pin", where,
                    f"{c} does not live in {m!r} (it lives in {residency.get(c, [])})",
                )
            )  # fmt: skip
        elif m != "l1":
            out.append(
                Problem(
                    "memory.pin", where,
                    f"the program's link places {c}'s {m} array, not the plan; "
                    "pin its L1 base",
                )
            )  # fmt: skip
    return out
