"""A design point -> the program's data, ``data.h``.

``arrays`` gives the containers' arrays and ``data_h`` writes the file CONTRACTS, "Generated hjson
files" describes, in the graph's container order: every container the DMA moves, and every one
the core reads to write a CSR (a slot's container, in L2 only: axpy's ``alpha``). An input is
the kernel's ``make_inputs`` at the bound size (``dfg.reference.kernel_inputs``), or uniform over
its dtype when the design point's ``data`` is ``full``; an output is
zeroed, or ``make_inputs``' value when it gives one (an in-place update, axpy's ``y``), with its
``<name>_golden`` from the reference executor (dfg/execute.py), which must give the kernel's
reference (``dfg.reference.reference_check``). Inputs and goldens are
``const``; main.c (lower/c.py) reads the arrays by name.

Refusals are ``GenError``s: a dtype that is not intN or uintN (``gen.dtype``), an L2 layout
that is not the array's contiguous elements (``gen.layout``), a graph named after no kernel, an
input ``make_inputs`` does not give, a graph whose outputs differ from the kernel's reference,
or a moved container that is neither an input nor an output (``gen.inputs``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from snax_forge.common import c_name, generated_header
from snax_forge.design.point import DesignPoint
from snax_forge.dfg.pad import pad_value, padded_shape
from snax_forge.dfg.reference import Goldens, KernelError, kernel_spec, reference_check
from snax_forge.lower.layout import l2_bytes, over

from .blocks import GenError, port_dtype

DATA_H = "data.h"
# Values per line of an array's initialiser
PER_LINE = 8


@dataclass(frozen=True)
class Array:
    """One C array of data.h: ``role`` is ``input``, ``output`` or ``golden``; ``values`` are
    the container in its ``padded`` shape (row-major, a tail's pads holding the pad value, a pitched
    row's gap zero, ``padded_rows``; tile by tile with a ``tile``), then zeros to ``len(values)``;
    ``elements`` counts the container's own, the ``shape`` it has (the valid elements, which
    the self-check compares)."""

    name: str
    container: str
    role: str
    ctype: str
    elements: int
    values: tuple[int, ...]
    align: int
    shape: tuple[int, ...] = ()
    padded: tuple[int, ...] = ()
    tile: tuple[int, ...] = ()  # stored tile by tile (a tiled layout), each row-major

    @property
    def const(self) -> bool:
        return self.role != "output"


def ctype(dtype: str, where: str) -> str:
    """The C type of an intN or uintN dtype."""
    bits, signed = port_dtype(dtype, where)
    return f"{'' if signed else 'u'}int{bits}_t"


def moved(point: DesignPoint) -> list[str]:
    """The containers the DMA moves (an L2 and an L1 layout), in the graph's order."""
    lays = point.memory.layouts
    return [c for c in point.graph.containers if {"l1", "l2"} <= set(lays.get(c, {}))]


def in_data_h(point: DesignPoint) -> list[str]:
    """data.h's containers: those the DMA moves and the slots' containers in L2 (the core
    writes them into CSRs), in the graph's order."""
    from snax_forge.design.streamers import slot_containers

    lays, core = point.memory.layouts, slot_containers(point.graph)
    return [c for c in point.graph.containers
            if c in set(moved(point)) or (c in core and "l2" in lays.get(c, {}))]  # fmt: skip


def arrays(point: DesignPoint, seed: int = 0, kernel: str | None = None,
           goldens: Goldens | None = None) -> list[Array]:  # fmt: skip
    """data.h's arrays; see the module doc. ``kernel`` names the kernel when the graph's name
    does not (the flow's ``--kernel``); ``goldens`` are the inputs and the reference executor's
    outputs when the caller has them already (the flow's ``reference_check``)."""
    graph = point.graph
    try:
        spec = kernel_spec(kernel or graph.name, "--kernel" if kernel else "the graph's name")
        if goldens is None:  # the flow's check: a graph that differs from the kernel is refused
            goldens = reference_check(spec, graph, seed, point.data)
        inputs, golden = goldens
    except KernelError as e:
        raise GenError("gen.inputs", str(e)) from None
    beat = point.platform.l2.beat_bits // 8
    out = []
    for c in in_data_h(point):
        cont = graph.containers[c]
        t = ctype(cont.dtype, f"container {c}")
        size = np.dtype(cont.dtype).itemsize
        lay, shape = point.memory.layouts[c]["l2"], padded_shape(graph, c)
        block = over(lay, shape)  # a tail's pads and a pitched row's included
        if not block.in_order(size):
            raise GenError(
                "gen.layout", f"{c}'s L2 layout {lay} is not its {size}-byte elements in order"
            )
        padded = l2_bytes(point, c) // size
        pad = (shape, pad_value(graph, c), block.shape, lay.tile)
        if c in spec.inout:  # make_inputs' value when it gives one: an in-place update
            start = inputs[c] if c in inputs else np.zeros(lay.shape, cont.dtype)
            out.append(_array(c_name(c), c, "output", t, start, padded, beat, *pad))
            out.append(_array(f"{c_name(c)}_golden", c, "golden", t, golden[c], padded, beat, *pad))
        elif c in inputs:
            out.append(_array(c_name(c), c, "input", t, inputs[c], padded, beat, *pad))
        else:
            raise GenError(
                "gen.inputs", f"{c} is moved by the DMA but is neither given by {spec.name}'s "
                "make_inputs nor one of its outputs",
            )  # fmt: skip
    return out


def _array(
    name: str, c: str, role: str, t: str, values: np.ndarray, padded: int, align: int,
    shape: tuple[int, ...] | None = None, pad: int = 0, pitched: tuple[int, ...] | None = None,
    tile: tuple[int, ...] = (),
) -> Array:  # fmt: skip
    """The array of ``values``: laid out in ``shape`` (the padded one; ``values``' own when
    None), its pads ``pad``, in rows of ``pitched`` (the layout's block, ``over``: a pitched
    row's gap zeros; ``shape`` when None), tile by tile when ``tile`` is given, then
    zeros to ``padded`` elements (whole DMA beats)."""
    values = np.asarray(values)
    shape = values.shape if shape is None else tuple(shape)
    tail = np.full(shape, pad, dtype=values.dtype)
    tail[tuple(slice(0, n) for n in values.shape)] = values
    block = np.zeros(shape if pitched is None else tuple(pitched), dtype=values.dtype)
    block[tuple(slice(0, n) for n in shape)] = tail
    rows = block.shape
    if tile:  # tile by tile, each row-major (Layout.tiled)
        split = [x for e, t in zip(block.shape, tile, strict=True) for x in (e // t, t)]
        r = len(tile)
        block = block.reshape(split).transpose([*range(0, 2 * r, 2), *range(1, 2 * r, 2)])
    flat = [int(v) for v in block.reshape(-1)]
    return Array(name, c, role, t, values.size, tuple(flat + [0] * (padded - len(flat))), align,
                 tuple(values.shape), tuple(rows), tuple(tile))  # fmt: skip


def real(a: Array) -> list[bool]:
    """Which of ``a.values`` are its container's own elements, not a tail's pads, a pitched
    row's gap or the zeros to whole beats."""
    ones = np.ones(a.shape, dtype=np.uint8)
    mask = _array(a.name, a.container, a.role, a.ctype, ones, len(a.values), a.align, None, 0,
                  a.padded, a.tile)  # fmt: skip
    return [bool(v) for v in mask.values]


def literal(v: int, t: str) -> str:
    """``v`` as a C literal of type ``t`` (the most negative int64 has none of its own)."""
    if t == "int64_t" and v == -(2**63):
        return "(-INT64_C(9223372036854775807) - 1)"
    if t == "uint64_t":
        return f"UINT64_C({v})"
    if t == "int64_t":
        return f"INT64_C({v})" if abs(v) > 2**31 - 1 else str(v)
    return str(v)


def array_text(a: Array) -> str:
    n = f"{a.elements} element{'s' if a.elements != 1 else ''}"
    what = f"// {a.container}: {a.role}, {n}, {len(a.values)} padded to beats"
    head = f"{'const ' if a.const else ''}{a.ctype} {a.name}[{len(a.values)}] "
    head += f"__attribute__((aligned({a.align})))"
    if a.role == "output" and not any(a.values):
        return f"{what}\n{head} = {{0}};\n"
    vals = [literal(v, a.ctype) for v in a.values]
    lines = [", ".join(vals[i : i + PER_LINE]) for i in range(0, len(vals), PER_LINE)]
    return f"{what}\n{head} = {{\n" + "".join(f"    {x},\n" for x in lines) + "};\n"


def data_h(point: DesignPoint, point_path: str, data: Sequence[Array] | None = None,
           seed: int = 0) -> str:  # fmt: skip
    """The text of data.h (``data`` the arrays when already made); see the module doc."""
    head = generated_header(
        point_path,
        f"main.c's data: the inputs from make_inputs (seed {seed}), the outputs zeroed and "
        "their goldens from the reference executor, each padded to whole DMA beats and "
        "aligned to one.",
    )
    data = arrays(point, seed) if data is None else data
    return head + "\n#include <stdint.h>\n\n" + "\n".join(array_text(a) for a in data)
