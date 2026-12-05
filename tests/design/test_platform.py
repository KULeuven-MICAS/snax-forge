"""The platform file: format, round trip, --set changes, working copies, save."""

from __future__ import annotations

import json

import pytest

from snax_forge.design import DesignError, Platform, StreamerOptions
from snax_forge.design.platform import L1Config, parse

from .helpers import SMALL16, SNAX_FORGE, platform_dict

# =============================================================================
# 1. small16 and the format
# =============================================================================


def test_small16_round_trips_byte_for_byte():
    p = Platform.load(SMALL16)
    assert p.to_json() == SMALL16.read_text()
    assert Platform.from_dict(json.loads(p.to_json())) == p


def test_missing_keys_take_defaults_and_every_field_is_written():
    p = Platform.from_dict({"name": "bare"})
    assert p.l2 is None and p.default == StreamerOptions() and p.wait_mode == "poll"
    d = p.to_dict()
    assert list(d) == ["name", "base", "changes", "hjson", "accelerator_slot", "acc_csr", "l1",
                       "l2", "wait_mode", "clock_ns", "streamers"]  # fmt: skip
    assert (d["hjson"], d["accelerator_slot"], d["clock_ns"]) == (None, None, None)
    assert d["acc_csr"] == {"job_width": 32, "busy_counter_width": None} and p.acc_csr.counter == 32
    assert d["l2"] is None and d["streamers"] == {"default": StreamerOptions().to_dict()}


def test_the_clock_is_a_period_above_zero_or_null():
    assert Platform.from_dict({"name": "c", "clock_ns": 2.5}).clock_ns == 2.5
    assert Platform.from_dict({"name": "c"}).with_changes([("clock_ns", 10)]).clock_ns == 10
    for bad in (0, -1, "fast", True):
        with pytest.raises(DesignError) as e:
            Platform.from_dict({"name": "c", "clock_ns": bad})
        assert "clock_ns" in str(e.value)
        with pytest.raises(DesignError):
            Platform.from_dict({"name": "c"}).with_changes([("clock_ns", bad)])


def test_streamer_entries_round_trip_as_written():
    d = platform_dict()
    d["streamers"]["acc_out"] = {"fifo_depth": 4, "spatial_bounds": [2, 2]}
    p = Platform.from_dict(d)
    assert p.to_dict()["streamers"]["acc_out"] == {"fifo_depth": 4, "spatial_bounds": [2, 2]}
    assert p.options("acc_out").fifo_depth == 4 and p.options("acc_a").fifo_depth == 2
    assert p.spatial_bounds("acc_out") == [2, 2] and p.spatial_bounds("acc_a") is None


# =============================================================================
# 2. Loading reports every problem
# =============================================================================


def test_every_problem_is_reported_at_once():
    d = platform_dict()
    d["colour"] = "blue"  # unknown key
    d["l1"]["n_banks"] = "16"  # wrong type
    d["l2"]["size_bytes"] = 100  # rejected by L2Config: not whole beats
    d["wait_mode"] = "sleep"
    d["streamers"]["default"]["fifo_depth"] = 0
    _, found = parse(d)
    got = {(p.code, p.where) for p in found}
    assert got == {
        ("platform.keys", "platform"),
        ("platform.keys", "l1.n_banks"),
        ("platform.values", "l2"),
        ("platform.values", "wait_mode"),
        ("platform.streamer", "streamers.default"),
    }
    with pytest.raises(DesignError) as e:
        Platform.from_dict(d)
    assert len(e.value.problems) == 5 and "5 problems" in str(e.value)


@pytest.mark.parametrize(
    "entry, code, text",
    [
        ({"fifo_dpeth": 4}, "platform.keys", "unknown keys ['fifo_dpeth']"),
        ({"fifo_depth": 0}, "platform.streamer", ">= 1"),
        ({"fifo_depth": True}, "platform.keys", "must be an int"),
        ({"spatial_bounds": []}, "platform.streamer", "non-empty list"),
        ({"spatial_bounds": [4, 0]}, "platform.streamer", "non-empty list"),
        ({"num_ch": 0}, "platform.streamer", "must be an int >= 1, got 0"),
        ({"num_ch": True}, "platform.streamer", "must be an int >= 1, got True"),
        ([4], "platform.keys", "must be an object"),
    ],
)
def test_a_bad_streamer_entry_is_named(entry, code, text):
    d = platform_dict()
    d["streamers"]["acc_a"] = entry
    _, found = parse(d)
    assert [p.code for p in found] == [code] and text in found[0].message


def test_channels_in_an_entry_round_trip_and_never_in_default():
    d = platform_dict()
    d["streamers"]["acc_a"] = {"num_ch": 2}
    p = Platform.from_dict(d)
    assert p.to_dict()["streamers"]["acc_a"] == {"num_ch": 2}
    assert (p.num_ch("acc_a"), p.num_ch("acc_b")) == (2, None)
    assert p.options("acc_a") == p.default
    w = Platform.load(SMALL16).with_changes([("streamers.acc_out.num_ch", 4)])
    assert w.num_ch("acc_out") == 4
    d["streamers"]["default"]["num_ch"] = 2
    _, found = parse(d)
    assert [(p.code, p.where) for p in found] == [("platform.keys", "streamers.default")]


def test_a_platform_without_name_or_as_a_list_is_rejected():
    assert [p.where for p in parse({})[1]] == ["name"]
    assert [p.code for p in parse([1])[1]] == ["platform.keys"]


# =============================================================================
# 3. --set, working copies and save
# =============================================================================


@pytest.mark.parametrize(
    "path, value, text",
    [
        ("name", "x", "written by the tools"),
        ("changes", {}, "written by the tools"),
        ("l1.nbanks", 32, "no such field"),
        ("l1.n_banks", "32", "must be an int"),
        ("l1.n_banks.x", 1, "is a value, not a section"),
        ("streamers.acc_a", 4, "streamers.<streamer>.<option>"),
        ("streamers.acc_a.write", True, "comes from the accelerator port"),
        ("streamers.acc_a.n_ports", 8, "comes from the accelerator port"),
        ("streamers.default.spatial_bounds", [4], "unknown option"),
        ("streamers.default.num_ch", 2, "unknown option"),
        ("streamers.acc_a.num_ch", [2], "must be an int"),
        ("streamers.acc_a.fifo_dpeth", 4, "unknown option"),
        ("streamers.acc_a.spatial_bounds", 4, "must be a list"),
        ("streamers.acc-a.fifo_depth", 4, "not a streamer name"),
        ("l1..rows", 4, "not a path"),
        ("accelerator_slot", 4, "must be a string or null"),
        ("accelerator_slot.x", "a", "must be a string or null"),
    ],
)
def test_a_bad_set_is_named(path, value, text):
    with pytest.raises(DesignError) as e:
        Platform.load(SMALL16).with_changes([(path, value)])
    (p,) = e.value.problems
    assert p.code == "platform.keys" and p.where == f"platform.{path}" and text in p.message


def test_set_accelerator_slot_changes_the_generated_accelerators_name():
    """The generated accelerator's name is a platform field as any: the generator gives it to
    the source's only slot (tests/gen)."""
    w = Platform.load(SNAX_FORGE).with_changes([("accelerator_slot", "snax_forge_acc")])
    assert (w.accelerator_slot, w.hjson) == ("snax_forge_acc", "platforms/snax_forge_cluster.hjson")
    assert w.changes == {"accelerator_slot": "snax_forge_acc"} and w.base == "snax_forge"
    assert Platform.from_dict(json.loads(w.to_json())) == w
    with pytest.raises(DesignError) as e:
        Platform.load(SNAX_FORGE).with_changes([("accelerator_slot", "snax-alu")])
    assert e.value.problems[0].where == "accelerator_slot"
    assert "must be an identifier or null" in e.value.problems[0].message


def test_a_set_on_a_missing_l2_and_a_close_miss_say_what_to_do():
    no_l2 = Platform.from_dict({"name": "l1only"})
    with pytest.raises(DesignError) as e:
        no_l2.with_changes([("l2.size_bytes", 1 << 16)])
    assert "has no l2" in e.value.problems[0].message and e.value.problems[0].fix
    with pytest.raises(DesignError) as e:
        Platform.load(SMALL16).with_changes([("l1.nbanks", 32)])
    assert e.value.problems[0].fix == "did you mean l1.n_banks?"


def test_a_set_the_config_rejects_is_a_value_problem():
    with pytest.raises(DesignError) as e:
        Platform.load(SMALL16).with_changes([("l1.n_banks", 0)])
    assert e.value.codes == ["platform.values"]


def test_the_crossbar_limit_is_a_platform_value():
    """l1.max_xbar_inputs: 128 by default and in both platform files, 1 to 256 (SNAX-GVSoC's
    most); the warning l1.warn_xbar_inputs 64, from 1 to the limit."""
    assert (L1Config().max_xbar_inputs, L1Config().warn_xbar_inputs) == (128, 64)
    for path in (SMALL16, SNAX_FORGE):
        l1 = Platform.load(path).l1
        assert (l1.max_xbar_inputs, l1.warn_xbar_inputs) == (128, 64)
    assert (
        Platform.load(SMALL16).with_changes([("l1.max_xbar_inputs", 96)]).l1.max_xbar_inputs == 96
    )
    assert (
        Platform.load(SMALL16).with_changes([("l1.max_xbar_inputs", 256)]).l1.max_xbar_inputs == 256
    )
    for bad in (0, 257):
        with pytest.raises(DesignError, match="max_xbar_inputs must be 1 to 256") as e:
            Platform.load(SMALL16).with_changes([("l1.max_xbar_inputs", bad)])
        assert e.value.codes == ["platform.values"]
    with pytest.raises(DesignError, match="warn_xbar_inputs must be 1 to max_xbar_inputs"):
        Platform.load(SMALL16).with_changes([("l1.max_xbar_inputs", 32)])


@pytest.mark.parametrize(
    "path, value, code, text",
    [
        ("acc_csr.job_width", 0, "platform.values", "job_width must be 1 to 32 bits, got 0"),
        (
            "acc_csr.busy_counter_width",
            33,
            "platform.values",
            "busy_counter_width must be 1 to 32 bits",
        ),
        ("acc_csr.job_width", None, "platform.keys", "must be an int, got None"),
        ("acc_csr.busy_counter_width", True, "platform.keys", "must be an int or null, got True"),
        ("acc_csr.busy_counter_width", "8", "platform.keys", "must be an int or null, got '8'"),
    ],
)
def test_a_bad_csr_width_is_refused_by_set_and_by_load(path, value, code, text):
    with pytest.raises(DesignError, match=text):
        Platform.load(SMALL16).with_changes([(path, value)])
    d = platform_dict()
    d["acc_csr"] = {path.split(".")[1]: value}
    _, found = parse(d)
    assert [p.code for p in found] == [code] and text in found[0].message
