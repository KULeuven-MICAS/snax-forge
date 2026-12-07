"""softmax_exp_int_v1 on the generator: m held by the exp, a unit without a bank, for its row.

At N 4, M 16, W 8 (2 beats a row): accelerator.json marks exp.b broadcast and held, the exp's
HOLD_BEATS CSR (the job counter's width) is its last, the program writes HOLD_BEATS 2 after the
sum's JOB_BEATS, m's reader moves its 4 values once (one word, sliced 8), the group rule takes the
exp's ``hold_beats`` beside its held input, and the manifest lists the task's HOLD_BEATS.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from snax_forge.gen import generate
from snax_forge.gen.accelerator import Description
from snax_forge.gen.rtl import rule_graph

from .helpers import designed


@pytest.fixture(scope="module")
def generated(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("softmax_exp")
    path = designed(tmp, "softmax_exp_int_v1", "softmax_exp", ("N=4", "M=16"))
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp)
        generate(path, tmp / "gvsoc", tmp)
    return tmp / "gvsoc"


def _group(out: Path) -> dict:
    d = json.loads((out / "accelerator.json").read_text())
    return next(g for a in d["accelerators"] for g in a["groups"] if g["name"] == "softmax_exp")


def test_m_is_a_held_broadcast_and_the_exp_has_hold_beats(generated):
    exp = next(u for u in _group(generated)["units"] if u["name"] == "exp")
    assert exp["ports"]["b"] == {"port": "b", "dir": "in", "dtype": "int8", "lanes": 8, "d_in": 8,
                                 "broadcast": True, "hold": True}  # fmt: skip
    assert [(c["name"], c["width"]) for c in exp["csrs"]] == [("HOLD_BEATS", 32)]
    assert "rows" not in exp["params"]


def test_the_program_writes_hold_beats_after_the_sums_job_beats(generated):
    main = (generated / "main.c").read_text()
    writes = [line.strip() for line in main.splitlines() if "SOFTMAX_EXP_RW_" in line]
    assert writes[:3] == ["csrw_ss(SOFTMAX_EXP_RW_JOBS, 4);",
                          "csrw_ss(SOFTMAX_EXP_RW_SUM_JOB_BEATS, 2);",
                          "csrw_ss(SOFTMAX_EXP_RW_EXP_HOLD_BEATS, 2);"]  # fmt: skip
    assert "csrw_ss(SOFTMAX_EXP_T_BOUND_READER_1_0, 1);" in main  # m: one word, the 4 rows


def test_the_group_rule_takes_hold_beats_beside_the_held_input(generated):
    desc = Description.load(generated / "accelerator.json")
    acc = next(a for a in desc.accelerators if a.name == "softmax_exp")
    units, links, owner, *_ = rule_graph(acc.groups[0], acc.forks, {"exp": 2})
    exp = next(u for u in units if u["name"] == "exp")
    assert (exp["hold_beats"], exp["hold"], exp["inputs"]) == (2, [1], 2)
    assert links == [{"from": "exp", "to": "sum", "to_input": 0, "depth": 0}]
    assert owner == "sum"


def test_the_manifest_lists_hold_beats(generated):
    m = json.loads((generated / "manifest.json").read_text())
    task = next(t for t in m["tasks"] if "softmax_exp" in t["name"])
    assert task["csrs"]["EXP_HOLD_BEATS"] == 2
