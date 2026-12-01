"""Copies from LOWER to accelerator.json: matmul's two arrays at 16 × 24 × 32, int8 in, int32
out. ``matmul_v4`` copies a ``dot_v3`` over 8 × 8 outputs (lanes along k), ``matmul_v3`` a bank
``Mac`` over 8 rows of C. accelerator.json (its schema, a round trip) gives each copied unit its
copy levels and each port its beat map; LOWER's streamer tasks visit, beat by beat, exactly the
elements the beat map puts in each copy's lanes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from snax_forge.design.point import DesignPoint
from snax_forge.gen import GenError, generate
from snax_forge.gen.accelerator import Description, Unit
from snax_forge.lower.derive import addresses, task_list

from .helpers import designed, validate

M, N, K = 16, 24, 32


@pytest.fixture(scope="module", params=["matmul_v4", "matmul_v3"])
def generated(request, tmp_path_factory) -> tuple[Path, str, str]:
    name = request.param
    tmp = tmp_path_factory.mktemp(name)
    path = designed(tmp, name, name)
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp)
        generate(path, tmp / "gvsoc", tmp)
    return tmp, path, name


def units(tmp: Path) -> dict[str, dict]:
    d = json.loads((tmp / "gvsoc" / "accelerator.json").read_text())
    return {u["name"]: u for a in d["accelerators"] for g in a["groups"] for u in g["units"]}


def test_accelerator_json_round_trips_and_meets_its_schema(generated):
    tmp, _, _ = generated
    d = json.loads((tmp / "gvsoc" / "accelerator.json").read_text())
    validate("accelerator", d)
    assert Description.from_dict(d).to_dict() == d


def test_each_port_has_its_beat_map(generated):
    tmp, _, name = generated
    beats = {u: (x.get("copies"), {p: v["beat"] for p, v in x["ports"].items()})
             for u, x in units(tmp).items()}  # fmt: skip
    if name == "matmul_v4":  # copies (m, n); A's lanes run along k, B's across its rows
        assert beats == {
            "mul": ([8, 8], {"a": {"copies": [8, 0], "lane": 1},
                             "b": {"copies": [0, 1], "lane": 8},
                             "out": {"copies": [64, 8], "lane": 1}}),
            "sum": ([8, 8], {"a": {"copies": [64, 8], "lane": 1},
                             "out": {"copies": [8, 1], "lane": 0}}),
        }  # fmt: skip
    else:  # copies m; A one element a row, a broadcast; B one strip for all
        assert beats == {"mac": ([8], {"a": {"copies": [1], "lane": 0},
                                       "b": {"copies": [0], "lane": 1},
                                       "out": {"copies": [8], "lane": 1}})}  # fmt: skip


def test_a_streamer_moves_what_the_beat_map_gives_each_copy(generated):
    tmp, path, name = generated
    if name != "matmul_v4":
        pytest.skip(
            "the outer array's A is one element a copy, sliced: its words are checked by "
            "the estimate's shell"
        )
    point = DesignPoint.load(tmp / path)
    tasks = {s.component: s.values for s in task_list(point).steps
             if getattr(s, "type", None) == "streamer"}  # fmt: skip
    lay = {c: point.memory.layouts[c]["l1"] for c in ("A", "B", "C")}

    def addr(c: str, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return lay[c].base + i * lay[c].strides[0] + j * lay[c].strides[1]

    u = units(tmp)
    # the first beat: m, n, k tiles at 0; copy (m_s, n_s), lane k_s
    ms, ns, ks = np.meshgrid(range(8), range(8), range(8), indexing="ij")
    for port, c, (i, j) in (("a", "A", (ms, ks)), ("b", "B", (ks, ns))):
        s = point.streamers[f"mul_{port}"]
        got = addresses(tasks[f"mul_{port}"], [b // s.num_slc if k == 0 else b
                                              for k, b in enumerate(s.spatial_bounds)])[0]  # fmt: skip
        word = np.repeat(got, s.num_slc) + np.tile(np.arange(s.num_slc), len(got))  # bytes, int8
        strides, lane = (
            u["mul"]["ports"][port]["beat"]["copies"],
            u["mul"]["ports"][port]["beat"]["lane"],
        )
        pos = ms * strides[0] + ns * strides[1] + ks * lane
        assert np.array_equal(word[pos], addr(c, i, j))


def test_a_beat_map_with_a_gap_is_refused():
    d = {"name": "mul", "brm": "simd", "datapath": "SimdLanes", "copies": [2],
         "ports": {"a": {"port": "a", "dir": "in", "dtype": "int8", "lanes": 2,
                         "beat": {"copies": [4], "lane": 1}}},
         "params": {}, "timing": {"latency": 0, "ii": 1, "span": 1}, "csrs": []}  # fmt: skip
    with pytest.raises(GenError, match="leaves gaps in the beat"):
        Unit.from_dict(d)


def test_an_output_shared_by_copies_is_refused():
    d = {"name": "mul", "brm": "simd", "datapath": "SimdLanes", "copies": [2],
         "ports": {"out": {"port": "out", "dir": "out", "dtype": "int8", "lanes": 2,
                           "beat": {"copies": [0], "lane": 1}}},
         "params": {}, "timing": {"latency": 0, "ii": 1, "span": 1}, "csrs": []}  # fmt: skip
    with pytest.raises(GenError, match="is shared by copies"):
        Unit.from_dict(d)


def test_a_copied_fold_folds_over_its_firing_loops(generated):
    """A fold's T counts the firing loops its output skips, not its copies: the inner array's
    sum folds K / 8 = 4 beats and the outer array's bank K * ROWS = 96 (both a JOB_BEATS, K a
    symbol), so JOBS * T is the unit's firings, the blocks of C or its strips."""
    tmp, path, name = generated
    u = units(tmp)
    point = DesignPoint.load(tmp / path)
    (task,) = task_list(point).accel_steps()
    if name == "matmul_v4":
        assert "T" not in u["sum"]["params"]
        assert [c["name"] for c in u["sum"]["csrs"]] == ["JOB_BEATS"]
        assert task.values["sum"]["n"] == (M // 8) * (N // 8) * (K // 8)
        assert task.values["sum"]["T"] == K // 8
    else:
        assert "T" not in u["mac"]["params"]
        assert [c["name"] for c in u["mac"]["csrs"]] == ["JOB_BEATS", "ROWS"]
        assert task.values["T"] == K * 3
