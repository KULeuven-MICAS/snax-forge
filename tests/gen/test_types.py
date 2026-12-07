"""mm_tail_int_v2 on the generator: two ports of several element types and a group on a
prefix of the chain, at the check size (8 × 8 × 8).

accelerator.json gives ``mul.a`` int16 with ``dtypes`` [int16, int8] and ``requant.out`` int32
with [int32, int8], a beat map per type, and each unit's ``<PORT>_TYPE`` CSR (1 bit) after its
other CSRs; the streamer hjson marks those two movers ``configurable_channel``; the program
writes each run's types, the requant's literals or identity, and each typed mover's
``ENABLED_CHANNEL``.
"""

from __future__ import annotations

import json
from pathlib import Path

import hjson
import pytest

from snax_forge.gen import generate

from .helpers import designed

SETS = ("M=8", "K=8", "N=8", "L=8")


@pytest.fixture(scope="module")
def generated(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("mm_tail")
    path = designed(tmp, "mm_tail_int_v2", "mm_tail", SETS)
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp)
        generate(path, tmp / "gvsoc", tmp)
    return tmp / "gvsoc"


def _units(out: Path) -> dict:
    d = json.loads((out / "accelerator.json").read_text())
    (acc,) = d["accelerators"]
    (g,) = acc["groups"]
    return {u["name"]: u for u in g["units"]}


def test_the_typed_ports_and_their_csrs(generated):
    u = _units(generated)
    a, out = u["mul"]["ports"]["a"], u["requant"]["ports"]["out"]
    assert (a["dtype"], a["dtypes"], a["beats"]) == ("int16", ["int16", "int8"], [
        {"copies": [8, 0], "lane": 1}, {"copies": [8, 0], "lane": 1}])  # fmt: skip
    assert (out["dtype"], out["dtypes"]) == ("int32", ["int32", "int8"])
    assert "dtypes" not in u["mul"]["ports"]["b"]
    assert [(c["name"], c["width"]) for c in u["mul"]["csrs"]] == [("A_TYPE", 1)]
    assert [c["name"] for c in u["requant"]["csrs"]] == ["D", "LO", "HI", "OUT_TYPE"]


def test_the_typed_movers_are_configurable(generated):
    (f,) = generated.glob("*_streamer_*.hjson")
    s = hjson.loads(f.read_text())
    assert s["data_reader_params"]["configurable_channel"] == [True, False]
    assert s["data_reader_params"]["num_channel"] == [16, 8]
    assert s["data_writer_params"]["configurable_channel"] == [True]
    assert s["data_writer_params"]["num_channel"] == [32]


def test_the_program_writes_each_runs_types_literals_and_channels(generated):
    main = (generated / "main.c").read_text()
    z, u = main.split("csrw_ss(MM_RW_START, 1);")[:2]
    for line in ("csrw_ss(MM_RW_MUL_A_TYPE, 1);", "csrw_ss(MM_RW_REQUANT_OUT_TYPE, 1);",
                 "csrw_ss(MM_RW_REQUANT_D, (int32_t)(1024));",
                 "csrw_ss(MM_ENABLED_CHANNEL_READER_0, 0x000000ff);",
                 "csrw_ss(MM_ENABLED_CHANNEL_WRITER_0, 0x000000ff);"):  # fmt: skip
        assert line in z, line
    for line in ("csrw_ss(MM_RW_MUL_A_TYPE, 0);", "csrw_ss(MM_RW_REQUANT_OUT_TYPE, 0);",
                 "csrw_ss(MM_RW_REQUANT_D, (int32_t)(1));",
                 "csrw_ss(MM_ENABLED_CHANNEL_READER_0, 0x0000ffff);",
                 "csrw_ss(MM_ENABLED_CHANNEL_WRITER_0, 0xffffffff);"):  # fmt: skip
        assert line in u, line
