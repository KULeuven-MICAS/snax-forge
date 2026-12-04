"""data.h: vecadd, vecmul and vsum's inputs, outputs and goldens, padded and
aligned as the memory plan's L2 layouts, and every refusal."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from snax_forge.design import DesignPoint
from snax_forge.dfg.reference import Goldens, kernel_inputs, kernel_spec
from snax_forge.gen import GenError
from snax_forge.gen import data as data_mod
from snax_forge.gen.data import arrays, literal
from snax_forge.lower.layout import Layout, moved_bytes
from tests.helpers import bound_vsum

from .helpers import bound_vecmul, point

GRAPHS = {"vecadd": None, "vecmul": bound_vecmul, "vsum": bound_vsum}


def load(tmp_path, design: str) -> DesignPoint:
    graph = GRAPHS[design]
    return DesignPoint.load(point(tmp_path, name=design, graph=graph() if graph else None))


@pytest.mark.parametrize("design", list(GRAPHS))
def test_the_golden_is_the_kernels_own_reference(tmp_path, design):
    p = load(tmp_path, design)
    spec = kernel_spec(design, "test")
    ref = {k: np.copy(v) for k, v in kernel_inputs(spec, p.graph, 0).items()}
    spec.reference(**ref)
    got = {a.name: a for a in arrays(p)}
    for c in spec.inout:
        g = got[f"{c}_golden"]
        assert np.array_equal(np.array(g.values[: g.elements]), ref[c].reshape(-1)), c
        assert got[c].role == "output" and not any(got[c].values)
    for c, v in kernel_inputs(spec, p.graph, 0).items():
        if c not in spec.inout:
            a = got[c]
            assert a.role == "input" and list(a.values[: a.elements]) == v.tolist()


@pytest.mark.parametrize("design", list(GRAPHS))
def test_full_range_data_spans_the_dtype_and_keeps_the_golden_the_kernels(tmp_path, design):
    """design.data=full: each input drawn over its whole dtype, the golden still the
    kernel's own reference on those inputs; the default keeps make_inputs' values."""
    p = load(tmp_path, design)
    full = replace(p, data="full")
    spec = kernel_spec(design, "test")
    ins = kernel_inputs(spec, p.graph, 0, "full")
    assert ins.keys() == kernel_inputs(spec, p.graph, 0).keys()
    for c, v in ins.items():
        assert v.shape == kernel_inputs(spec, p.graph, 0)[c].shape
        assert np.abs(v.astype(np.float64)).max() > 2**60, c  # int64: far past make_inputs'
    ref = {k: np.copy(v) for k, v in ins.items()}
    spec.reference(**ref)
    got = {a.name: a for a in arrays(full)}
    for c in spec.inout:
        g = got[f"{c}_golden"]
        assert np.array_equal(np.array(g.values[: g.elements]), ref[c].reshape(-1)), c
    for c, v in ins.items():
        if c not in spec.inout:
            assert list(got[c].values[: got[c].elements]) == v.tolist()
    assert "data" not in p.to_dict() and full.to_dict()["data"] == "full"


def test_full_range_data_refuses_another_choice(tmp_path):
    from snax_forge.dfg.reference import KernelError

    p = load(tmp_path, "vecadd")
    with pytest.raises(KernelError, match="neither kernel nor full"):
        kernel_inputs(kernel_spec("vecadd", "test"), p.graph, 0, "wide")


def test_literals():
    assert literal(-(2**63), "int64_t") == "(-INT64_C(9223372036854775807) - 1)"
    assert literal(2**40, "int64_t") == "INT64_C(1099511627776)"
    assert literal(-3, "int64_t") == "-3"


def test_refused_a_missing_input(tmp_path, monkeypatch):
    p = load(tmp_path, "vecadd")
    spec = kernel_spec("vecadd", "test")

    def no_b(rng, n=1024):
        return {k: v for k, v in spec.make_inputs(rng, n).items() if k != "B"}

    monkeypatch.setattr(data_mod, "kernel_spec", lambda *_: replace(spec, make_inputs=no_b))

    def goldens(s, g, seed, data):  # the reference would want B: the executor's C stands in
        return Goldens(kernel_inputs(s, g, seed, data), {"C": np.zeros(64, np.int64)})

    monkeypatch.setattr(data_mod, "reference_check", goldens)
    with pytest.raises(GenError, match=r"\[gen.inputs\] B"):
        arrays(p)


def test_refused_a_strided_layout(tmp_path):
    p = load(tmp_path, "vecadd")
    lay = p.memory.layouts["A"]["l2"]
    p.memory.layouts["A"]["l2"] = Layout(lay.base, lay.shape, (16,))
    with pytest.raises(GenError, match=r"\[gen.layout\] A's L2 layout"):
        arrays(p)


def test_real_marks_the_containers_own_elements_not_a_tails_pads_or_a_pitched_gap():
    """A 2 x 3 container in a tail's padded 2 x 4, rows pitched to 5, then zeros to 16: its
    own six elements are real, the tail's pad, the gap and the zeros not."""
    a = data_mod._array("x", "x", "golden", "int32_t", np.arange(1, 7).reshape(2, 3), 16, 64,
                        (2, 4), 9, (2, 5))  # fmt: skip
    assert a.values[:10] == (1, 2, 3, 9, 0, 4, 5, 6, 9, 0)
    assert [i for i, r in enumerate(data_mod.real(a)) if r] == [0, 1, 2, 5, 6, 7]


# =============================================================================
# Narrow containers: packed in data.h
# =============================================================================


def _packed(values: np.ndarray) -> tuple[list[int], int]:
    """``values`` as data.h's array helper pads them (whole 64-byte DMA beats), read back as
    the 64-bit little-endian words the DMA moves; and the padded length."""
    elem = values.dtype.itemsize
    padded = moved_bytes(Layout.contiguous(0, values.shape, elem), elem, 64) // elem
    t = data_mod.ctype(values.dtype.name, "x")
    a = data_mod._array("x", "x", "input", t, values, padded, 64)
    words = np.array(a.values, dtype=values.dtype).view(np.uint64)
    return [int(w) for w in words], len(a.values)
