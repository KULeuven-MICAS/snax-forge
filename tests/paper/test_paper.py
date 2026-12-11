"""paper/: the sets load, and the numbers paper/README.md states come out of the estimate."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "paper_run", Path(__file__).resolve().parents[2] / "paper" / "run.py"
)
paper = importlib.util.module_from_spec(_SPEC)
sys.modules["paper_run"] = paper  # its dataclasses look their module up
_SPEC.loader.exec_module(paper)

pytestmark = pytest.mark.slow  # every point imports its kernel through DaCe


def point(name: str, pid: str):
    """The point and the set's platform, as ``row_of`` takes them."""
    platform, points = paper.load_set(name)
    return next(p for p in points if p.id == pid), platform


def test_the_sets_load_with_unique_ids_and_full_range_data():
    for name, n in (
        ("forms", 22),
        ("limits", 36),
        ("e2e", 36),
        ("gemm", 16),
        ("kws", 15),
        ("kws_grid", 48),
        ("mlp_grid", 72),
        ("ip_grid", 113),
        ("tf_grid", 15),
        ("mlp_array_grid", 57),
        ("mlp_v5_grid", 20),
    ):
        _, points = paper.load_set(name)
        assert len(points) == n
        assert all("design.data=full" in p.sets for p in points)


def test_the_estimate_gives_the_readmes_numbers():
    row = paper.row_of(*point("forms", "mvt_column"), run=False)
    assert row["status"] == "ok" and row["est_cycles"] == 1028
    assert row["static_nj"] == pytest.approx(43.41, abs=0.01)
    assert row["area_um2"] == pytest.approx(951435, rel=1e-3)
    copy = paper.row_of(*point("forms", "mvt_dma_copy"), run=False)
    assert (copy["est_cycles"], copy["est_copy_cycles"]) == (11951, 10923)
    assert copy["static_nj"] == pytest.approx(754.27, abs=0.01)


def test_the_mlps_sets_take_about_the_same_cycles_and_m1_the_least_design():
    """The README's MLP line at W = 32."""
    rows = {pid: paper.row_of(*point("e2e", pid), run=False)
            for pid in ("mlp_shared_w32", "mlp_per_layer_w32", "mlp_chain_w32")}  # fmt: skip
    assert {pid: r["est_cycles"] for pid, r in rows.items()} == {
        "mlp_shared_w32": 3154, "mlp_per_layer_w32": 3144, "mlp_chain_w32": 3081}  # fmt: skip
    design = {pid: r["area_design_um2"] for pid, r in rows.items()}
    assert design["mlp_shared_w32"] == pytest.approx(247.9e3, rel=1e-3)
    assert design["mlp_chain_w32"] == pytest.approx(270.4e3, rel=1e-3)
    assert design["mlp_per_layer_w32"] == pytest.approx(298.4e3, rel=1e-3)


def test_the_chained_image_pipeline_takes_half_the_cycles_and_less_design():
    """The README's image line at W = 32: I2's two groups against I1's four, in turn."""
    rows = {pid: paper.row_of(*point("e2e", pid), run=False)
            for pid in ("img_stage_w32", "img_chain_w32")}  # fmt: skip
    assert {pid: r["est_cycles"] for pid, r in rows.items()} == {
        "img_stage_w32": 2033, "img_chain_w32": 1019}  # fmt: skip
    assert rows["img_stage_w32"]["area_design_um2"] == pytest.approx(387.1e3, rel=1e-3)
    assert rows["img_chain_w32"]["area_design_um2"] == pytest.approx(268.6e3, rel=1e-3)


def test_the_grids_give_each_unit_its_own_width():
    """mlp_grid's M1 at W = 64 with a requant of 4 lanes and M2 at 64, 32, 8: the layers in turn,
    65536 / W1 + 32768 / W2 + 2048 / W3 and the requant's 384 values over its lanes."""
    rows = {pid: paper.row_of(*point("mlp_grid", pid), run=False)
            for pid in ("m1_w64_rq4_contiguous", "m2_64_32_8_contiguous")}  # fmt: skip
    assert {pid: r["est_cycles"] for pid, r in rows.items()} == {
        "m1_w64_rq4_contiguous": 1670, "m2_64_32_8_contiguous": 2312}  # fmt: skip
    groups = {pid: r["xbar_groups"] for pid, r in rows.items()}
    assert groups == {"m1_w64_rq4_contiguous": "layer2:18 requant2:3",
                      "m2_64_32_8_contiguous": "layer1:18 layer2:10 layer3:4"}  # fmt: skip


def test_the_estimate_does_not_see_the_layout_and_flags_the_bank_bound():
    a = paper.row_of(*point("limits", "mvt_contiguous_w8"), run=False)
    b = paper.row_of(*point("limits", "mvt_padded_w8"), run=False)
    assert a["est_cycles"] == b["est_cycles"] == 1028
    assert a["static_nj"] == pytest.approx(b["static_nj"]) == pytest.approx(309.37, abs=0.01)
    w32 = paper.row_of(*point("limits", "mvt_contiguous_w32"), run=False)
    assert (w32["est_cycles"], w32["est_bank_bound"]) == (260, 520)


def test_a_point_past_snaxs_crossbar_raises_the_limit_or_is_refused():
    p, platform = point("limits", "mvt_pipeline_padded_w32")
    row = paper.row_of(p, platform, run=False)
    assert row["status"] == "ok" and row["xbar_inputs"] == 165 and row["est_cycles"] > 0
    p.sets = [s for s in p.sets if not s.startswith("platform.l1.max_xbar_inputs")]
    row = paper.row_of(p, platform, run=False)
    assert row["status"].startswith("refused: [connect.xbar_inputs]") and "165" in row["status"]
    assert "est_cycles" not in row


def test_only_replaces_those_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "PAPER", tmp_path)
    (tmp_path / "forms.json").write_text((paper.ROOT / "paper" / "forms.json").read_text())
    data = tmp_path / "data"
    data.mkdir()
    keep = {c: "" for c in paper.COLUMNS} | {"set": "forms", "id": "mvt_column", "status": "x"}
    other = keep | {"id": "atax_column"}
    paper.write_csv(data / "forms.csv", [keep, other])
    assert paper.main(["forms", "--only", "atax_column"]) == 0
    rows = list(csv.DictReader((data / "forms.csv").open()))
    assert [r["id"] for r in rows] == ["mvt_column", "atax_column"]
    assert rows[0]["status"] == "x" and rows[1]["status"] == "ok"


def test_the_estimate_alone_keeps_the_run_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "PAPER", tmp_path)
    (tmp_path / "forms.json").write_text((paper.ROOT / "paper" / "forms.json").read_text())
    (tmp_path / "data").mkdir()
    assert paper.main(["forms", "--only", "mvt_column"]) == 0
    path = tmp_path / "data" / "forms.csv"
    rows = list(csv.DictReader(path.open()))
    paper.write_csv(path, [rows[0] | {"cycles": "1578", "passed": "True"}])
    assert paper.main(["forms", "--only", "mvt_column"]) == 0
    row = next(csv.DictReader(path.open()))
    assert (row["cycles"], row["passed"], row["est_cycles"]) == ("1578", "True", "1028")
    paper.write_csv(path, [row | {"passed": "False", "status": "flow failed: check FAILED"}])
    assert paper.main(["forms", "--only", "mvt_column"]) == 0
    row = next(csv.DictReader(path.open()))
    assert (row["passed"], row["status"]) == ("False", "flow failed: check FAILED")


def test_reuse_reads_a_finished_run_again_without_the_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "OUT", tmp_path)
    p, platform = point("forms", "mvt_column")
    for f in ("energy/energy.json", "run/profile.json"):
        (tmp_path / "forms" / "mvt_column" / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "forms" / "mvt_column" / f).write_text("{}")

    def no_flow(*args, **kwargs):
        raise AssertionError("the flow ran")

    monkeypatch.setattr(paper.subprocess, "run", no_flow)
    monkeypatch.setattr(paper, "counted", lambda out: {"run_cycles": 1, "out": out})
    row = paper.run_row(p, platform, reuse=True)
    assert row == {"run_cycles": 1, "out": tmp_path / "forms" / "mvt_column"}
    with pytest.raises(AssertionError, match="the flow ran"):
        paper.run_row(p, platform)


@pytest.mark.slow  # the inner arrays' reference checks at 64³ take about a minute each
def test_the_inner_array_at_128_beats_the_outer_one():
    """The README's matmul line: the estimate of the column form and both arrays at 64³."""
    rows = {pid: paper.row_of(*point("gemm", pid), run=False)
            for pid in ("matmul_column", "matmul_outer", "matmul_inner_128", "matmul_inner_512")}  # fmt: skip
    assert {pid: r["est_cycles"] for pid, r in rows.items()} == {
        "matmul_column": 32770, "matmul_outer": 4098, "matmul_inner_128": 2049, "matmul_inner_512": 513}  # fmt: skip
    design = {pid: r["area_design_um2"] for pid, r in rows.items()}
    assert design["matmul_outer"] == pytest.approx(393.7e3, rel=1e-3)
    assert design["matmul_inner_128"] == pytest.approx(198.8e3, rel=1e-3)
    assert rows["matmul_inner_128"]["static_nj"] == pytest.approx(475.6, abs=0.1)
    assert rows["matmul_outer"]["static_nj"] == pytest.approx(715.5, abs=0.1)


def test_keyword_spotting_takes_the_sum_of_its_layers():
    """The README's keyword-spotting line: each layer's unit alone, and the whole model, whose
    cycles are its layers' (the conv, 4 depthwise and 4 pointwise, the pool and the classifier,
    in turn), separate and on one accelerator sharing its movers."""
    rows = {pid: paper.row_of(*point("kws", pid), run=False)
            for pid in ("conv_column", "dw_taps", "pw_inner_512", "kws_separate")}  # fmt: skip
    assert all(r["status"] == "ok" for r in rows.values())
    assert {pid: r["est_cycles"] for pid, r in rows.items()} == {
        "conv_column": 5002, "dw_taps": 1001, "pw_inner_512": 1025, "kws_separate": 16509}  # fmt: skip
    assert rows["kws_separate"]["xbar_inputs"] == 102
    assert rows["kws_separate"]["xbar_groups"] == "conv:49 dw1:23 pw1:22 pool:2 fc:4"
    assert rows["kws_separate"]["area_design_um2"] == pytest.approx(997.1e3, rel=1e-3)
    shared = paper.row_of(*point("kws", "kws_shared"), run=False)
    assert (shared["est_cycles"], shared["xbar_inputs"]) == (16509, 56)
    assert shared["xbar_groups"] == "kws:54"  # four movers: 33, 9, 4 and 8 channels
    assert shared["area_design_um2"] == pytest.approx(661.0e3, rel=1e-3)


@pytest.mark.parametrize(
    "stdout, stderr, want",
    [
        ("  check     FAILED: 1800 cycles (main to forge_check); data 4715 errors (8000 words)\n",
         "note: cost.extrapolated ...\n",
         "check     FAILED: 1800 cycles (main to forge_check); data 4715 errors (8000 words)"),
        ("", "FAILED recipes/dl/ds_cnn_v1.json: gen: the graph's ...\nnote: cost.extrapolated\n",
         "FAILED recipes/dl/ds_cnn_v1.json: gen: the graph's ..."),
        ("", "design check of x: 1 problem\n[memory.pack] node n.a: ...\n    fix: ...\n",
         "[memory.pack] node n.a: ..."),
        ("", "", "no output"),
    ],
    ids=["check", "stage", "design", "none"],
)  # fmt: skip
def test_a_failed_runs_status_is_why_not_the_last_line(stdout, stderr, want):
    assert paper.failure(stdout, stderr) == want
