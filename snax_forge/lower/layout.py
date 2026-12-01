"""Buffer layout: where an operand's elements live in a memory.

A ``Layout`` is affine, like the nests it serves: ``addr(index) = base + sum_d index[d] *
strides[d]``, ``base`` a byte address, ``shape`` the extent per dimension and ``strides`` in
bytes. One form covers storage order and padding. A tiled layout stores the operand in
tiles of ``tile`` elements: ``addr = base + sum_d (index[d] // tile[d]) * strides[d] +
(index[d] % tile[d]) * tile_strides[d]``, affine in a tile's index and the index inside it. It is the memory plan's form (CONTRACTS,
"Memory plan and design point"; design/memory.py makes them); SNAX-LOWER only reads it.

``Layout.check`` holds the L1 rules streams.py needs; the design checks judge a whole plan.
``over`` gives a padded container's block, what the DMA moves and what memory it takes;
``l2_bytes`` is that block in whole DMA beats, as data.h declares it, the ELF check expects it
and the DMA's copies touch it. ``moved_bytes`` and ``dma_side`` give a DMA task's sides.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from snax_forge.common import Config
from snax_forge.dfg.pad import padded_shape

if TYPE_CHECKING:  # design imports lower.layout
    from snax_forge.design.platform import L1Config
    from snax_forge.design.point import DesignPoint


class LayoutError(ValueError):
    """A layout that does not fit the operand or the L1."""


@dataclass(frozen=True)
class Layout(Config):
    """``base`` + one byte stride per dimension, over an operand of ``shape``; tiled, the
    strides between tiles and ``tile_strides`` inside one (module doc)."""

    base: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    tile: tuple[int, ...] = ()
    tile_strides: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        for f in ("shape", "strides", "tile", "tile_strides"):
            object.__setattr__(self, f, tuple(int(x) for x in getattr(self, f)))
        if not self.shape or len(self.shape) != len(self.strides):
            raise LayoutError(f"{len(self.shape)} extents but {len(self.strides)} strides")
        if any(e < 1 for e in self.shape):
            raise LayoutError(f"extents must be >= 1, got {list(self.shape)}")
        if self.tile and not (len(self.tile) == len(self.tile_strides) == len(self.shape)):
            raise LayoutError(f"a tile {list(self.tile)} and tile strides "
                              f"{list(self.tile_strides)} need one per dimension")  # fmt: skip
        if any(t < 1 for t in self.tile):
            raise LayoutError(f"tile extents must be >= 1, got {list(self.tile)}")

    def to_dict(self) -> dict[str, Any]:
        d = {"base": self.base, "shape": list(self.shape), "strides": list(self.strides)}
        if self.tile:
            d |= {"tile": list(self.tile), "tile_strides": list(self.tile_strides)}
        return d

    @classmethod
    def tiled(cls, base: int, shape: tuple[int, ...], tile: tuple[int, ...],
              elem_bytes: int = 8, slot: int | None = None) -> Layout:  # fmt: skip
        """Tiles of ``tile`` elements, row-major inside, the tiles row-major over the grid
        ``shape / tile`` (each extent a multiple of its tile's), one every ``slot`` bytes
        (default the tile's own bytes, no gap): GeMMX's layout; with a larger slot, the gaps
        another operand's tiles can fill."""
        if any(e % t for e, t in zip(shape, tile, strict=True)):
            raise LayoutError(f"shape {list(shape)} is not whole tiles of {list(tile)}")
        inner = cls.contiguous(0, tuple(tile), elem_bytes).strides
        size = int(np.prod(tile)) * elem_bytes
        if slot is not None and slot < size:
            raise LayoutError(f"a slot of {slot} bytes is smaller than a {size}-byte tile")
        grid = tuple(e // t for e, t in zip(shape, tile, strict=True))
        outer = cls.contiguous(0, grid, slot or size).strides
        return cls(base, tuple(shape), outer, tuple(tile), inner)

    def tile_slot(self, elem_bytes: int) -> tuple[int, int, int] | None:
        """A tiled layout as ``tiled`` lays it out, gaps or not: (tile bytes, slot bytes, tile
        count); None for any other layout. A slot larger than the tile leaves a gap after
        each tile."""
        if not self.tile or any(e % t for e, t in zip(self.shape, self.tile, strict=True)):
            return None
        size = int(np.prod(self.tile)) * elem_bytes
        grid = [e // t for e, t in zip(self.shape, self.tile, strict=True)]
        slot = self.strides[-1]  # the grid is row-major over slots
        if slot < size or self != Layout.tiled(self.base, self.shape, self.tile, elem_bytes, slot):
            return None
        return size, slot, int(np.prod(grid))

    def in_order(self, elem_bytes: int) -> bool:
        """Whether its elements fill ``[base, base + size)`` one after another: row-major, or
        tiled as ``tiled`` lays them with no gap; what the DMA moves as one block."""
        if self.tile:
            return self == Layout.tiled(self.base, self.shape, self.tile, elem_bytes)
        return self == Layout.contiguous(self.base, self.shape, elem_bytes)

    def occupied(self, elem_bytes: int) -> list[tuple[int, int]]:
        """The byte ranges ``[lo, hi)`` its elements cover: one, or one a tile when tiles
        leave gaps."""
        ts = self.tile_slot(elem_bytes)
        if ts is None or ts[0] == ts[1]:
            return [self.extent(elem_bytes)]
        size, slot, n = ts
        return [(self.base + i * slot, self.base + i * slot + size) for i in range(n)]

    def parts(self) -> list[tuple[int, int, int]]:
        """Per dimension (tile extent, stride between tiles, stride inside a tile); untiled,
        (extent, 0, stride)."""
        if not self.tile:
            return [(e, 0, s) for e, s in zip(self.shape, self.strides, strict=True)]
        return list(zip(self.tile, self.strides, self.tile_strides, strict=True))

    @classmethod
    def contiguous(cls, base: int, shape: tuple[int, ...], elem_bytes: int = 8) -> Layout:
        """Row-major (last dimension fastest), no padding."""
        strides, s = [], elem_bytes
        for e in reversed(shape):
            strides.append(s)
            s *= e
        return cls(base, tuple(shape), tuple(reversed(strides)))

    def address(self, index: np.ndarray) -> np.ndarray:
        """Byte addresses of ``index`` (last axis = dimensions)."""
        idx = np.asarray(index, dtype=np.int64)
        if not self.tile:
            return self.base + idx @ np.asarray(self.strides)
        t = np.asarray(self.tile)
        return (
            self.base
            + (idx // t) @ np.asarray(self.strides)
            + (idx % t) @ np.asarray(self.tile_strides)
        )

    def span(self) -> tuple[int, int]:
        """The lowest and highest byte address of an element of the operand."""
        lo = hi = self.base
        for e, (t, outer, inner) in zip(self.shape, self.parts(), strict=True):
            for n, s in ((-(-e // t), outer), (min(e, t), inner)) if self.tile else ((e, inner),):
                lo += min(0, (n - 1) * s)
                hi += max(0, (n - 1) * s)
        return lo, hi

    def extent(self, elem_bytes: int) -> tuple[int, int]:
        """The bytes ``[lo, hi)`` the operand covers, each element ``elem_bytes`` bytes."""
        lo, hi = self.span()
        return lo, hi + elem_bytes

    def check(self, l1: L1Config, elem_bytes: int) -> None:
        """The layout fits ``l1``: its base on a word, its strides whole elements of
        ``elem_bytes`` (several may share a word), inside L1."""
        word = l1.width_bits // 8
        if self.base % word:
            raise LayoutError(f"base {self.base} must be a multiple of the {word}-byte word")
        if any(s % elem_bytes for s in (*self.strides, *self.tile_strides)):
            raise LayoutError(
                f"strides {list(self.strides)} must be multiples of the {elem_bytes}-byte element"
            )
        lo, hi = self.extent(elem_bytes)
        start = l1.base_addr
        end = start + l1.size_bytes
        if lo < start or hi > end:
            raise LayoutError(f"the operand spans bytes [{lo}, {hi}), L1 is [{start}, {end})")


def over(lay: Layout, shape: tuple[int, ...]) -> Layout:
    """``lay``'s base and strides over ``shape``: with a container's padded shape (dfg/pad.py), the
    block it takes in memory, its pads included. Each dimension after the first is
    widened to its pitch, the stride before it over its own, where the strides leave a gap
    (``padded_rows``' rows of an odd number of words, design/memory.py): the gap's elements
    are padding too, so a pitched row-major layout's block is contiguous, what the DMA moves.
    A contiguous layout's pitch is its padded shape, so its block is that shape; so is a tiled
    one's (its shape whole tiles)."""
    if lay.tile:
        return lay if tuple(shape) == lay.shape else replace(lay, shape=tuple(shape))
    ext = list(shape)
    for d in range(1, len(ext)):
        outer, inner = lay.strides[d - 1], lay.strides[d]
        if inner > 0 and outer % inner == 0 and outer // inner > ext[d]:
            ext[d] = outer // inner
    ext_t = tuple(ext)
    return lay if ext_t == lay.shape else Layout(lay.base, ext_t, lay.strides)


def round_up(x: int, a: int) -> int:
    """``x`` rounded up to a multiple of ``a``."""
    return -(-x // a) * a


def moved_bytes(lay: Layout, elem_bytes: int, beat: int) -> int:
    """The bytes the DMA moves for a layout of ``elem_bytes`` elements: its size padded to
    whole beats, e.g. 16 int32 or 64 int8 elements per 64-byte beat."""
    return round_up(int(np.prod(lay.shape)) * elem_bytes, beat)


# NB (D105): the DMA moves a container as whole beats, so L2 and L1 hold it padded to whole
# beats.
def l2_bytes(point: DesignPoint, c: str) -> int:
    """The bytes of container ``c``'s array in L2: its L2 layout over its padded shape (a
    tail's pads included) in whole DMA beats of the platform's ``l2.beat_bits``.
    gen/data.py declares the array so, run/elf.py checks its symbol and run/convert.py its
    copies against it."""
    elem = np.dtype(point.graph.containers[c].dtype).itemsize
    block = over(point.memory.layouts[c]["l2"], padded_shape(point.graph, c))
    return moved_bytes(block, elem, point.platform.l2.beat_bits // 8)


def dma_side(lay: Layout, elem_bytes: int, beat: int) -> dict[str, int | list[int]]:
    """One side of a DMA task moving a whole layout: ``base``, ``bounds``, ``strides``.

    A contiguous layout starting on a wide beat is one loop of beats; a tiled one with a gap
    after each tile (whole beats each) two loops, the tiles one ``slot`` apart. A size that is not whole beats is padded: the last beat
    also moves the bytes after the layout, up to the beat's end, which the
    memory plan keeps free in both memories. Anything else raises
    LayoutError, which the design check ``memory.align`` reports first.
    """
    ts = lay.tile_slot(elem_bytes)
    if ts is not None and ts[0] < ts[1] and not ts[0] % beat and not lay.base % beat:
        size, slot, n = ts  # NB (D219): a tile with a gap after it, one row of the 2-D copy
        return {"base": lay.base, "bounds": [size // beat, n], "strides": [beat, slot]}
    if not lay.in_order(elem_bytes) or lay.base % beat:
        raise LayoutError(f"layout {lay} is not contiguous from a {beat}-byte beat")
    return {
        "base": lay.base,
        "bounds": [moved_bytes(lay, elem_bytes, beat) // beat],
        "strides": [beat],
    }
