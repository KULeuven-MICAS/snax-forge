"""The viewer draws a forked read (fork_read) as its own edge style into each unit."""

from __future__ import annotations

from pathlib import Path

from snax_forge.viz.dfg.api import Entry, graph_view
from tests.helpers import steps


def test_the_forked_reads_of_a_are_marked():
    g = steps("bicg_v3", M=8, N=8, W=8)[-1]
    v = graph_view(Entry(g.name, Path(g.name), g, None), expanded=("matvec", "matvec_1"))
    into = {e["to"]: e["style"] for e in v["drawing"]["edges"] if e.get("data") == "A"}
    assert into["unit:mul"] == into["unit:mac"] == "fork"
    assert {e["label"] for e in v["drawing"]["edges"] if e["style"] == "fork"} == {"fork"}
    # one read of A: from q's innermost loop, which s's loops are drawn on (one box)
    reads = [(e["from"], e["to"]) for e in v["drawing"]["edges"] if e.get("data") == "A"]
    assert reads == [("A@0", "q_mult_map"), ("q_mult_map", "q_mult_map_1"),
                     ("q_mult_map_1", "unit:mul"), ("q_mult_map_1", "unit:mac")]  # fmt: skip
    # a click on s's edge lights q's hops to A as well: its edge names q's port (``via``)
    (to_mac,) = [e for e in v["drawing"]["edges"] if e.get("data") == "A" and e["to"] == "unit:mac"]
    assert to_mac["via"] == {"node": "q_mult", "port": "a"}
    (o,) = v["drawing"]["outlines"]
    assert (o["id"], o["text"], o["block"]) == ("grp:bicg_types",
                                                "group bicg_types · from matvec, matvec_1", "matvec")  # fmt: skip
    loops = {b["id"]: (b["parent"], b.get("chips")) for b in v["drawing"]["nodes"]
             if b["kind"] == "loop"}  # fmt: skip
    assert loops == {
        "q_mult_map": ("grp:bicg_types", [["sum_map", None], ["s_mult_map_1", None]]),
        "q_mult_map_1": ("grp:bicg_types", [["sum_map_1", None], ["s_mult_map", None]]),
    }


def test_a_click_on_a_fork_or_link_edge_selects_what_link_and_unlink_take():
    """atax_v4: a forked read's edges and its FIFO select the container (``link A``, ``unlink
    A``), t's link edges the link node (``unlink``)."""
    from snax_forge.sandbox import TRANSFORMS

    g = steps("atax_v4", M=4, N=8, W=4, R=2, D=4)[-1]
    v = graph_view(Entry(g.name, Path(g.name), g, None), expanded=("matvec", "matvec_1"))
    edges, boxes = v["drawing"]["edges"], {b["id"]: b for b in v["drawing"]["nodes"]}
    assert {e["sel"] for e in edges if e["style"] == "fork"} == {"A"}
    (fifo,) = [b for b in boxes.values() if b["id"].startswith("fifo:")]
    assert (fifo["text"], fifo["sel"]) == ("A · FIFO 4", "A")
    (t,) = {e["sel"] for e in edges if e["style"] == "link" and e.get("data") == "tmp1"}
    assert TRANSFORMS["unlink"].site(g, t) == {"container": "tmp1"}
    assert TRANSFORMS["unlink"].site(g, "A") == {"container": "A"}


def test_a_forked_reader_with_a_chain_of_its_own_is_drawn_on_the_first():
    """gesummv_v3: x forked into two dot chains, each a mul linked to its sum; the second
    chain's loops are drawn on the first's boxes, and the chips its own link put on its loops
    move with them (no box of their own is left)."""
    g = steps("gesummv_v3", N=16, W=8)[-1]
    v = graph_view(Entry(g.name, Path(g.name), g, None), expanded=("matvec", "matvec_1"))
    loops = {b["id"]: (b["parent"], b.get("chips")) for b in v["drawing"]["nodes"]
             if b["kind"] == "loop"}  # fmt: skip
    assert loops == {
        "tmp2_mult_map": ("grp:gesummv",
                          [["sum_map", None], ["tmp5_mult_map", None], ["sum_map_2", None]]),
        "tmp2_mult_map_1": ("grp:gesummv",
                            [["sum_map_1", None], ["tmp5_mult_map_1", None], ["sum_map_3", None]]),
        "add_map": ("grp:axpby", None),
    }  # fmt: skip
    reads = [
        (e["from"], e["to"], e["style"]) for e in v["drawing"]["edges"] if e.get("data") == "x"
    ]
    assert reads == [("x@0", "tmp2_mult_map_1", "data"), ("tmp2_mult_map_1", "unit:mul", "fork"),
                     ("tmp2_mult_map_1", "unit:mul_1", "fork")]  # fmt: skip


def test_a_join_hangs_its_reader_on_the_row_loop_and_draws_its_links():
    """gesummv_v4: both sums linked into the axpby. Open, the axpby's map (a sum read once a
    row) is a chip on the row loop, not a box of its own, and its reads are links with no slicer;
    closed, the two blocks and the link containers sit in the group's one outline."""
    g = steps("gesummv_v4", N=16, W=8)[-1]
    v = graph_view(Entry(g.name, Path(g.name), g, None), expanded=("matvec", "matvec_1"))
    boxes = {b["id"]: b for b in v["drawing"]["nodes"]}
    loops = {k: b.get("chips") for k, b in boxes.items() if b["kind"] == "loop"}
    assert loops == {
        "tmp2_mult_map": [["sum_map", None], ["add_map", None, "n_1_t"], ["tmp5_mult_map", None],
                          ["sum_map_2", None]],
        "tmp2_mult_map_1": [["sum_map_1", None], ["tmp5_mult_map_1", None], ["sum_map_3", None]],
    }  # fmt: skip
    assert not [k for k in boxes if k.startswith("slicer:")]
    # each unit says what it loops over, by the drawn loops' variables; a link its beats
    subs = {k: b.get("sub") for k, b in boxes.items() if b["kind"] in ("unit", "link")}
    assert subs == {
        "unit:mul": "per n_t, j_1_t", "unit:mul_1": "per n_t, j_1_t",
        "link:mul.out>sum.a": "a beat per n_t, j_1_t", "link:mul_1.out>sum_1.a": "a beat per n_t, j_1_t",
        "unit:sum": "per n_t · fold over j_1_t", "unit:sum_1": "per n_t · fold over j_1_t",
        "link:sum.out>axpby.a": "a beat per n_t", "link:sum_1.out>axpby.b": "a beat per n_t",
        "unit:axpby": "per n_t (n_1_t)",
    }  # fmt: skip
    into = {e["data"]: e["style"] for e in v["drawing"]["edges"] if e["to"] == "unit:axpby"}
    assert into == {"tmp1_sum": "link", "tmp3_sum": "link"}
    v = graph_view(Entry(g.name, Path(g.name), g, None))
    boxes = {b["id"]: b for b in v["drawing"]["nodes"]}
    assert not [k for k in boxes if k.startswith("slicer:")]
    assert [o["id"] for o in v["drawing"]["outlines"]] == ["grp:gesummv"]
    inside = {k for k, b in boxes.items() if b.get("parent") == "grp:gesummv"}
    assert {"matvec", "matvec_1", "tmp1_sum@1", "tmp3_sum@1", "add_map", "unit:axpby"} <= inside
    assert {e["style"] for e in v["drawing"]["edges"] if e.get("data") == "tmp1_sum"} == {"link"}
