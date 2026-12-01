"""The tiled layout (``--set memory.passes.layout=tiled``): matmul's inner array at 16 × 24 × 32,
int8 in, int32 out. A container that every node takes as one 8 × 8 block a beat is stored in
8 × 8 tiles, each row-major (GeMMX's layout), in L2 and L1 alike: the DMA moves one block,
data.h writes it tile by tile, and each beat of the array is one tile, 8 consecutive words of
L1. gemm's C, which the axpby also reads a row at a time, stays row-major. At 64³ the
row-major beats meet 2-way (A, B) and 8-way (C) bank conflicts; the tiled ones none, though
A's and B's tiles meet in a quarter of the firings; interleaved, never."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from snax_forge.design.point import DesignPoint
from snax_forge.gen.data import arrays
from snax_forge.lower import Layout
from snax_forge.lower.derive import LowerError, addresses, memlet_values, task_list

from .helpers import designed

TILED = ["memory.passes.layout=tiled"]


@pytest.fixture(scope="module")
def point(tmp_path_factory) -> DesignPoint:
    tmp: Path = tmp_path_factory.mktemp("tiled")
    return DesignPoint.load(tmp / designed(tmp, "matmul_v4", "matmul_v4", TILED))


def test_the_array_s_operands_are_tiled(point):
    lays = {c: point.memory.layouts[c] for c in ("A", "B", "C")}
    assert {c: (m["l1"].tile, m["l1"].strides, m["l1"].tile_strides) for c, m in lays.items()} == {
        "A": ((8, 8), (256, 64), (8, 1)),  # 4 tiles of 64 B a row of tiles
        "B": ((8, 8), (192, 64), (8, 1)),
        "C": ((8, 8), (768, 256), (32, 4)),
    }  # fmt: skip
    assert all(m["l2"].tile == m["l1"].tile for m in lays.values())  # the DMA moves one block


def test_a_tiled_layout_round_trips_and_an_untiled_one_is_written_as_before():
    lay = Layout.tiled(64, (16, 24), (8, 8), 1)
    assert Layout.from_dict(lay.to_dict()) == lay
    assert lay.in_order(1)
    assert set(Layout.contiguous(0, (16, 24), 1).to_dict()) == {"base", "shape", "strides"}


def test_data_h_writes_each_tile_in_turn(point):
    a = next(x for x in arrays(point) if x.name == "A")
    lay = point.memory.layouts["A"]["l2"]
    idx = np.indices((16, 32)).reshape(2, -1).T
    values = np.array(a.values)[(lay.address(idx) - lay.base)]
    # the first 64 values are A[0:8, 0:8], row by row
    assert a.tile == (8, 8)
    first = np.array(a.values[:64]).reshape(8, 8)
    assert np.array_equal(first, values.reshape(16, 32)[:8, :8])


def test_each_beat_is_one_tile(point):
    tasks = {s.component: s.values for s in task_list(point).steps
             if getattr(s, "type", None) == "streamer"}  # fmt: skip
    for port in ("mul_a", "mul_b"):  # 8 words a beat (int8), the tile's 64 bytes in turn
        first = addresses(tasks[port], [1, 8])[0]
        assert list(np.diff(first)) == [8] * 7, port
    words = addresses(tasks["sum_out"], [4, 8])[0]  # C: 32 int32 words a beat, 256 bytes
    assert list(np.diff(words)) == [8] * 31


def test_a_beat_across_tiles_is_refused(point):
    node = next(n for n, _ in point.graph.walk() if n.id == "c_mult")
    small = Layout.tiled(0, (16, 32), (4, 8), 1)  # A's tile 4 rows, its beat 8
    from snax_forge.design.streamers import copy_loops, firing_loops

    g = point.graph
    with pytest.raises(LowerError, match="runs across the tiles of A"):
        memlet_values(node.inputs["a"], firing_loops(g, node), small, g.bound_symbols,
                      "node c_mult.a", 8, copy_loops(g, node), 1)  # fmt: skip


def test_gemm_s_c_stays_row_major(tmp_path):
    p = DesignPoint.load(tmp_path / designed(tmp_path, "gemm_v3", "gemm_v3", TILED))
    lays = p.memory.layouts
    assert (lays["A"]["l1"].tile, lays["B"]["l1"].tile, lays["C"]["l1"].tile) == ((8, 8),
                                                                                 (8, 8), ())  # fmt: skip


def test_the_program_checks_a_tiled_output_at_its_place_in_the_tiles():
    from snax_forge.gen.data import Array
    from snax_forge.lower.c import _compare

    # 12 x 16 valid in a padded 16 x 16, 8 x 8 tiles: row 11, column 13 is element 221
    c = Array("C", "C", "output", "int32_t", 192, (0,) * 256, 64, (12, 16), (16, 16), (8, 8))
    assert (
        "uint32_t i = (i0 / 8) * 128 + (i0 % 8) * 8 + (i1 / 8) * 64 + (i1 % 8) * 1;"
        in "\n".join(_compare(c))
    )
    assert int(Layout.tiled(0, (16, 16), (8, 8), 1).address(np.array([11, 13]))) == 221


@pytest.mark.parametrize(
    "layout, worst, meet",
    [("contiguous", {"mul_a": 2, "mul_b": 2, "sum_out": 8}, 64),
     ("tiled", {"mul_a": 1, "mul_b": 1, "sum_out": 1}, 128),
     ("interleaved", {"mul_a": 1, "mul_b": 1, "sum_out": 1}, 0)],
)  # fmt: skip
def test_at_64_cubed_tiles_meet_no_conflict_and_interleaved_ones_never_meet(tmp_path, layout,
                                                                             worst, meet):  # fmt: skip
    # Row-major, a beat's 8 rows lie 8 words apart (A, B: 2 words a bank) and C's 32 words 4
    # banks wide (8 a bank); a tile is consecutive words, one a bank. Tiled, A's tile is on bank
    # group k_t mod 4 and B's on n_t mod 4, so a quarter of the firings read one group twice;
    # interleaved, A's tiles are on the even groups and B's on the odd ones.
    sets = ["M=64", "N=64", "K=64", f"memory.passes.layout={layout}"]
    p = DesignPoint.load(tmp_path / designed(tmp_path, "matmul_v4", "mm64", sets))
    tasks = {s.component: s.values for s in task_list(p).steps
             if getattr(s, "type", None) == "streamer"}  # fmt: skip
    l1, got, beats = p.platform.l1, {}, {}
    for port, words in (("mul_a", [1, 8]), ("mul_b", [1, 8]), ("sum_out", [4, 8])):
        beats[port] = (
            (addresses(tasks[port], words) - l1.base_addr) // (l1.width_bits // 8)
        ) % l1.n_banks
        got[port] = int(np.bincount(beats[port][0]).max())
    assert got == worst
    both = sum(bool(set(a) & set(b)) for a, b in zip(beats["mul_a"], beats["mul_b"], strict=True))
    assert both == meet


def test_interleaved_tiles_share_one_region_and_move_by_a_2d_copy(tmp_path):
    sets = ["M=64", "N=64", "K=64", "memory.passes.layout=interleaved"]
    p = DesignPoint.load(tmp_path / designed(tmp_path, "matmul_v4", "mm64", sets))
    a, b = p.memory.layouts["A"], p.memory.layouts["B"]
    assert (a["l1"].strides, b["l1"].strides, b["l1"].base - a["l1"].base) == ((1024, 128),
                                                                               (1024, 128), 64)  # fmt: skip
    assert a["l2"].in_order(1) and p.memory.layouts["C"]["l1"].in_order(4)  # C has no partner
    load = next(s for s in task_list(p).steps if getattr(s, "task_name", "") == "load_A")
    assert (load.values["src"]["bounds"], load.values["src"]["strides"]) == ([1, 64], [64, 64])
    assert (load.values["dst"]["bounds"], load.values["dst"]["strides"]) == ([1, 64], [64, 128])


def test_tiles_smaller_than_a_dma_beat_stay_packed(tmp_path):
    # M_u = 4: A's tile is 4 x 8 int8, 32 bytes, half a beat: A and B stay as `tiled` lays them
    sets = ["M=64", "N=64", "K=64", "M_u=4", "memory.passes.layout=interleaved"]
    p = DesignPoint.load(tmp_path / designed(tmp_path, "matmul_v4", "mm64", sets))
    assert all(p.memory.layouts[c]["l1"].in_order(1) for c in ("A", "B"))
