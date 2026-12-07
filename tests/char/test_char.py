"""The per-technology tables (snax_forge/char/): every entry against the catalogue
(``hw/chisel/blocks.json``), and the lookup rules on small tables."""

from __future__ import annotations

import pytest

from snax_forge.char import TECHS, Lookup, Table, load, lookup
from snax_forge.gen.block import STREAM_BLOCKS
from snax_forge.gen.rtl import catalogue, check_params

I64 = {"inType": "int64", "outType": "int64"}


@pytest.mark.parametrize("tech", TECHS)
def test_every_entry_is_a_catalogue_datapath_with_complete_params(tech):
    """Each entry's datapath is the catalogue's (or a stream block, FifoPacker or FifoSlicer), its params with
    each point's lanes (and depth) a valid and complete param set there, its rule known, its
    points unique, a narrow fold's slope given. A block measured before it took a seed (a Mac)
    or a bank has no seed or rows key in any entry, its unseeded one-row form; one measured
    before it took a slot, a CSR pin or a param with a default (SimdLanes' k3, d, lo, hi,
    k3Csr, stages) has no key for it, the slot unset, the pin off and the param at its default,
    which build no more hardware."""
    cat, t = catalogue(), load(tech)
    assert t.tech == tech and t.source["snax_forge"] and t.source["snax_forge_experiments"]
    assert t.flop_um2 > 0 and t.e_load_pj > t.e_ctrl_pj > 0
    for dp, entries in t.blocks.items():
        sig = STREAM_BLOCKS[dp] if dp in STREAM_BLOCKS else cat[dp]["params"]
        for key in ("seed", "rows"):
            if key in sig and not any(key in e["params"] for e in entries):
                sig = {k: v for k, v in sig.items() if k != key}
        for e in entries:
            rule = e["lanes_rule"]
            assert rule in ("copy", "interpolate", "slope", "none"), (dp, rule)
            assert (rule == "slope") == ("slope" in e), (dp, e["params"])
            keys = [(p.get("lanes"), p.get("depth")) for p in e["points"]]
            assert len(keys) == len(set(keys)), (dp, keys)
            later = {k for k, v in sig.items()
                     if k not in e["params"]
                     and (v.get("type") in ("const", "bool") or "default" in v)}  # fmt: skip
            own = {k: v for k, v in sig.items() if k not in later}
            for p in e["points"]:
                full = {**e["params"], **{k: p[k] for k in ("lanes", "depth") if k in p}}
                assert set(full) == set(own), (dp, sorted(full), sorted(own))
                check_params(dp, full, own)
                # >= 0: a LinkBuffer of depth 1 is its flops alone, no comb energy when gated
                assert p["comb_um2"] > 0 and p["e_comb_pj"] >= 0


@pytest.mark.parametrize("tech", TECHS)
def test_the_entries_params_are_unique_per_datapath(tech):
    for dp, entries in load(tech).blocks.items():
        ps = [e["params"] for e in entries]
        assert all(ps.count(p) == 1 for p in ps), dp


def _table(blocks) -> Table:
    return Table("t", 10.0, {}, 1.0, 0.002, 0.001, blocks)


def _pt(lanes, comb, e, depth=None):
    return {"lanes": lanes, **({} if depth is None else {"depth": depth}), "comb_um2": comb,
            "e_comb_pj": e}  # fmt: skip


SMALL = _table({
    "Mac": [{"params": {"inTypes": ["int64", "int64"], "accumulate": True}, "lanes_rule": "copy",
             "points": [_pt(1, 10.0, 1.0), _pt(8, 70.0, 7.5)]}],
    "TreeAccumulate": [{"params": {**I64, "op": "add"}, "lanes_rule": "interpolate",
                        "points": [_pt(2, 20.0, 2.0), _pt(4, 40.0, 3.0), _pt(8, 60.0, 5.0)]}],
    "LinkBuffer": [{"params": {"dtype": "int64"}, "lanes_rule": "copy",
                    "points": [_pt(1, 1.0, 0.1, 1), _pt(8, 9.0, 0.9, 1), _pt(1, 3.0, 0.3, 2),
                               _pt(1, 7.0, 0.7, 4)]}],
    "SerialAccumulate": [{"params": {"inType": "int8", "outType": "int32"}, "lanes_rule": "slope",
                          "slope": {"comb_um2": 2.0, "e_comb_pj": 0.25},
                          "points": [_pt(8, 50.0, 4.0)]}],
    "SimdLanes": [{"params": {"inTypes": ["int8", "int8"], "opType": "int16", "outType": "int16",
                              "op": "mul", "k": None}, "lanes_rule": "copy",
                   "points": [_pt(1, 5.0, 0.5)]}],
    "FifoPacker": [{"params": {"inLanes": 1, "laneType": "int32", "words": 1}, "lanes_rule": "none",
                    "points": [{"comb_um2": 100.0, "e_comb_pj": 0.5, "flops": 33, "load_bits": 17.0}]}],
})  # fmt: skip
MAC = {"inTypes": ["int64", "int64"], "accumulate": True}


def test_outside_the_measured_range_is_none():
    tree = {**I64, "op": "add"}
    assert lookup(SMALL, "TreeAccumulate", tree, 1) is None  # below the first lanes
    assert lookup(SMALL, "TreeAccumulate", tree, 16) is None  # above the last
    assert lookup(SMALL, "LinkBuffer", {"dtype": "int64"}, 1, 8) is None  # deeper than measured
    assert lookup(SMALL, "Mac", {**MAC, "accumulate": False}, 8) is None  # no entry
    assert lookup(SMALL, "SerialAccumulate", I64, 8) is None  # no entry at this pair
    assert lookup(SMALL, "LaneAccumulate", I64, 8) is None  # no datapath


def test_a_seeded_fold_is_priced_as_its_unseeded_entry():
    tree = {**I64, "op": "add"}
    table = _table({"TreeAccumulate": [{**SMALL.blocks["TreeAccumulate"][0],
                                        "params": {**tree, "seed": False}}]})  # fmt: skip
    seeded = lookup(table, "TreeAccumulate", {**tree, "seed": True}, 4)
    assert seeded == Lookup(40.0, 3.0, "unseeded")
    got = lookup(table, "TreeAccumulate", {**tree, "seed": True}, 6)
    assert (got.comb_um2, got.found) == (50.0, "unseeded")
    seeded_only = _table({"TreeAccumulate": [{**SMALL.blocks["TreeAccumulate"][0],
                                              "params": {**tree, "seed": True, "op": "max"}}]})  # fmt: skip
    assert lookup(seeded_only, "TreeAccumulate", {**tree, "seed": True}, 4) is None  # no unseeded


def test_a_packer_by_its_lane_type_and_d_out():
    got = lookup(SMALL, "FifoPacker", {"d_out": 2, "lanes": 1, "dtype": "int32"}, 1)
    assert got == Lookup(100.0, 0.5, "measured", 17.0)
    assert lookup(SMALL, "FifoPacker", {"d_out": 2, "lanes": 2, "dtype": "int16"}, 2) is None


def test_a_mixed_pair_at_its_own_entry_in_either_order_else_its_width_pair():
    mac = {"opType": "int32", "outType": "int32", "accumulate": True}
    table = _table({"Mac": [
        {"params": {**mac, "inTypes": ["int32", "int32"]}, "lanes_rule": "copy",
         "points": [_pt(8, 80.0, 8.0)]},
        {"params": {**mac, "inTypes": ["int8", "int32"]}, "lanes_rule": "copy",
         "points": [_pt(8, 40.0, 4.0)]}]})  # fmt: skip
    for ins in (["int8", "int32"], ["int32", "int8"]):
        assert lookup(table, "Mac", {**mac, "inTypes": ins}, 8) == Lookup(40.0, 4.0, "measured")
    got = lookup(table, "Mac", {**mac, "inTypes": ["int16", "int32"]}, 8)  # not measured
    assert got == Lookup(80.0, 8.0, "measured")  # its width pair, int32 x int32


def test_leakage_follows_the_area_rule():
    """A point's comb leakage is read by its entry's rule, as its comb area: measured, copied over
    lanes, interpolated; a flop's leakage is the table's."""
    table = load("nangate45")
    assert 0.08 < table.flop_leak_uw < 0.09
    simd = next(e for e in table.blocks["SimdLanes"] if e["lanes_rule"] == "copy")
    p = simd["points"][0]
    one = lookup(table, "SimdLanes", simd["params"], p["lanes"])
    assert one.leak_uw == p["leak_comb_uw"]
    many = lookup(table, "SimdLanes", simd["params"], 3 * p["lanes"] + 1)
    assert many.leak_uw / many.comb_um2 == pytest.approx(one.leak_uw / one.comb_um2)


def test_requant_axpbypcz_and_threshold_are_keyed_at_their_own_types_and_slots():
    """A shift keeps a sum's high bits and a clamp or compare reads all of opType, so these ops
    are not priced at their output's width; a slot or type not measured is not characterized."""
    requant = {
        "inTypes": ["int32"],
        "opType": "int32",
        "outType": "int8",
        "op": "requant",
        "streams": 1,
        "d": 1024,
        "lo": 0,
        "hi": 127,
    }
    gray = {
        "inTypes": ["uint8"] * 3,
        "opType": "uint16",
        "outType": "uint8",
        "op": "axpbypcz",
        "streams": 3,
        "k1": 77,
        "k2": 150,
        "k3": 29,
        "d": 256,
    }
    table = _table({"SimdLanes": [
        {"params": requant, "lanes_rule": "copy", "points": [_pt(1, 30.0, 0.3)]},
        {"params": gray, "lanes_rule": "copy", "points": [_pt(1, 90.0, 0.9)]}]})  # fmt: skip
    unset = {"k": None, "k1": None, "k2": None, "k3": None, "kCsr": False}
    assert lookup(table, "SimdLanes", {**requant, **unset}, 8) == Lookup(240.0, 2.4, "copy")
    assert lookup(table, "SimdLanes", {**gray, "kCsr": False}, 2) == Lookup(180.0, 1.8, "copy")
    assert lookup(table, "SimdLanes", {**requant, "d": 512}, 8) is None
    assert lookup(table, "SimdLanes", {**gray, "inTypes": ["int8"] * 3}, 2) is None


def test_a_halo_link_is_wires_priced_by_its_flops():
    """A HaloLink's taps are wires and its load a clock gate: no table entry, comb 0 at any lanes
    (not ``char.missing``); the estimate prices its flops from the catalogue, the reset inverters
    its flops have alone left out."""
    from snax_forge.estimate.cost import Block, block_cost

    halo = {"taps": 3, "lanes": 8, "dtype": "uint8"}
    for table in (SMALL, load("nangate45")):
        assert "HaloLink" not in table.blocks
        for lanes in (1, 8, 32):
            assert lookup(table, "HaloLink", {**halo, "lanes": lanes}, lanes) == Lookup(
                0.0, 0.0, "wires"
            )
    table = load("nangate45")
    bits = 64  # H = 1 beat of 8 lanes of 8 bits
    got = block_cost(table, Block("HaloLink", halo, 100), bits, 100)
    assert (got.found, got.comb_um2) == ("wires", 0.0)
    assert got.flops_um2 == pytest.approx(bits * table.flop_um2)
    assert got.e_fire_pj == pytest.approx(bits * table.e_load_pj)
    assert got.leak_uw == pytest.approx(bits * table.flop_leak_uw)


def test_the_encoders_forms_are_found_at_w8():
    """Each unit of the encoder's softmax and tails, its params as gen fills them from the bound
    programs (tests/sandbox/simd_programs.py: rowmax, iexp, recip on chisel_pipelined, qmul,
    rqadd with d from a CSR, requant with d and lo from CSRs), the sum of E and the E V Mac, is
    priced from nangate45's table at W = 8, none ``char.missing``."""
    simd = {"opType": "int32", "streams": 1}
    units = [
        ("TreeAccumulate", {"inType": "int8", "outType": "int8", "op": "max", "seed": False}),
        ("SerialAccumulate", {"inType": "int8", "outType": "int8", "op": "max", "seed": False}),
        (
            "SimdLanes",
            {
                **simd,
                "inTypes": ["int8", "int8"],
                "outType": "int16",
                "op": "iexp",
                "streams": 2,
                "k1": 11,
                "k2": 21,
                "k3": 245,
            },
        ),
        (
            "SimdLanes",
            {
                **simd,
                "inTypes": ["int32"],
                "outType": "int32",
                "op": "recip",
                "k": 2**23,
                "stages": 8,
            },
        ),
        (
            "SimdLanes",
            {
                **simd,
                "inTypes": ["int32", "int32"],
                "outType": "int8",
                "op": "qmul",
                "streams": 2,
                "d": 2**23,
                "lo": -128,
                "hi": 127,
            },
        ),
        (
            "SimdLanes",
            {
                **simd,
                "inTypes": ["int32", "int8"],
                "outType": "int8",
                "op": "rqadd",
                "streams": 2,
                "lo": -128,
                "hi": 127,
                "dCsr": True,
            },
        ),
        (
            "SimdLanes",
            {
                **simd,
                "inTypes": ["int32"],
                "outType": "int8",
                "op": "requant",
                "hi": 127,
                "dCsr": True,
                "loCsr": True,
            },
        ),
        ("TreeAccumulate", {"inType": "int16", "outType": "int32", "op": "add", "seed": False}),
        (
            "Mac",
            {
                "inTypes": ["int16", "int8"],
                "opType": "int32",
                "outType": "int32",
                "accumulate": True,
                "regOut": False,
                "seed": False,
                "rows": 1,
            },
        ),
    ]
    table = load("nangate45")
    for dp, params in units:
        got = lookup(table, dp, {**params, "lanes": 8}, 8)
        assert got is not None and got.comb_um2 > 0 and got.e_comb_pj > 0, (dp, params)
        assert got.found in ("measured", "copy", "slope"), (dp, params, got.found)
    # recip at another depth than the implementation's was not exported
    assert lookup(table, "SimdLanes", {**units[3][1], "stages": 4, "lanes": 8}, 8) is None


@pytest.mark.slow
@pytest.mark.parametrize("name", ["encoder_int_v1", "encoder_int_v2"])
def test_every_unit_of_the_encoder_recipes_is_found_at_w8(name):
    """Every unit and buffer link of the encoder's two recipes at their defaults (W = 8), its
    params as the design step reads them (``datapath_blocks``), is priced from nangate45's table,
    none ``char.missing``; the typed mul of int16 E and int8 V at its own entry, not at its width
    pair, and v2's tail requant with d, lo and hi from CSRs (the group on a prefix of the
    softmax's chain) at its own."""
    from snax_forge.char import exact_params
    from snax_forge.estimate.cycles import datapath_blocks
    from tests.sandbox.helpers import recipe_graphs

    table = load("nangate45")
    blocks = datapath_blocks(recipe_graphs(name)[1][-1])
    lanes = {b.params["lanes"] for b in blocks.values() if b.params and "lanes" in b.params}
    assert 8 in lanes
    for unit, b in blocks.items():
        p = b.params
        if b.datapath is None:
            continue
        assert p, unit
        got = lookup(table, b.datapath, p, p["lanes"], p.get("depth"))
        assert got is not None, (unit, b.datapath, p)
    simd = [b.params for b in blocks.values() if b.datapath == "SimdLanes"]
    mixed = [p for p in simd if p["op"] == "mul" and exact_params("SimdLanes", p) is not None]
    assert mixed and all(sorted(exact_params("SimdLanes", p)["inTypes"]) == ["int16", "int8"]
                         and p["outType"] == "int32" for p in mixed)  # fmt: skip
    rq = [p for p in simd if p["op"] == "requant" and p.get("hiCsr")]
    assert bool(rq) == (name == "encoder_int_v2")
    assert all(p["outType"] == "int32" and p["dCsr"] and p["loCsr"] for p in rq)
    for p in mixed + rq:
        got = lookup(table, "SimdLanes", p, p["lanes"])
        assert got.found in ("measured", "copy") and got.comb_um2 > 0, (p, got)
