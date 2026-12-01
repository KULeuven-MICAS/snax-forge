"""Copies in the estimate: matmul's two arrays at 16 × 24 × 32, int8 in, int32 out.
``matmul_v3`` copies `matmul_v2`'s bank `Mac` over 8 rows of C, ``matmul_v4`` a `dot_v3` over
8 × 8 outputs. The cycles count the firing loops only; a distributed port's beat spans its
copies by memory stride, a shared port's does not; a copied unit is priced per copy."""

from __future__ import annotations

from functools import cache

from snax_forge.design import Platform
from snax_forge.design.streamers import copies, instance_nodes, instances, resolve
from snax_forge.dfg import Graph
from snax_forge.estimate import Estimate, estimate
from snax_forge.estimate.data import containers
from tests.sandbox.helpers import recipe_graphs

from .helpers import SNAX_FORGE


@cache
def last(name: str) -> Graph:
    return recipe_graphs(name)[1][-1]


@cache
def est(name: str) -> Estimate:
    return estimate(last(name), Platform.load(SNAX_FORGE))


def shell(name: str) -> dict[str, tuple[tuple[int, ...], int, int]]:
    """Each streamer's spatial bounds (fastest first), channels and d_in."""
    g = last(name)
    return {n: (s.spatial_bounds, s.num_ch, s.d_in)
            for n, s in resolve(Platform.load(SNAX_FORGE), g, instances(g)).items()}  # fmt: skip


def test_the_cycles_count_the_firing_loops_only():
    # 16 * 24 * 32 multiply-adds over 8 (the column form), 8 * 8 and 8 * 8 * 8 a cycle, + fill
    assert [est(n).total_cycles for n in ("matmul_v2", "matmul_v3", "matmul_v4")] == [
        1538, 194, 25]  # fmt: skip


def test_a_unit_has_its_copies():
    g = last("matmul_v4")
    assert {u: copies(g, n) for u, n in instance_nodes(g).items()} == {"mul": 64, "sum": 64}


def test_a_distributed_beat_spans_its_copies_a_shared_one_does_not():
    # the outer array: A one element a copy, sliced over k; B one strip for all; C 8 strips
    assert shell("matmul_v3") == {"mac_a": ((1, 8), 8, 8), "mac_b": ((8,), 1, 1),
                                  "mac_out": ((8, 8), 32, 1)}  # fmt: skip
    # the inner array: B's tile runs by memory stride, its columns (the copies) in a word
    assert shell("matmul_v4") == {"mul_a": ((8, 8), 8, 1), "mul_b": ((8, 8), 8, 1),
                                  "sum_out": ((8, 8), 32, 1)}  # fmt: skip


def test_a_shared_read_is_counted_once():
    reads = {n: containers(last(n))["B"].reads for n in ("matmul_v2", "matmul_v3")}
    assert reads == {"matmul_v2": 16 * 96, "matmul_v3": 2 * 96}  # B's 96 words a row block


def test_a_copied_unit_is_priced_per_copy():
    (one,), (eight,) = (est(n).groups for n in ("matmul_v2", "matmul_v3"))
    mac, macs = one.cost.units["mac"], eight.cost.units["mac"]
    assert macs.total_um2 == 8 * mac.total_um2
    assert macs.e_fire_pj == 8 * mac.e_fire_pj


def test_a_distributed_port_s_slicers_are_priced_per_copy():
    # A one element a row, sliced 8 from a word: one slicer in the column form, one a channel
    # (a copy) in the outer array, all popping on the same firings
    (one,), (eight,) = (est(n).groups for n in ("matmul_v2", "matmul_v3"))
    sl, sls = one.cost.links["mac.a"], eight.cost.links["mac.a"]
    assert sl.datapath == sls.datapath == "FifoSlicer"
    assert sls.total_um2 == 8 * sl.total_um2
    assert sls.e_fire_pj == 8 * sl.e_fire_pj
