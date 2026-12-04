"""conv2d_int, dwconv2d_int and pwconv2d_int, keyword spotting's layers: their padding, the
shifts keeping the outputs off the clamp at the model's sizes, and the imports of the window
(slow): a product nest over the window and a fold over its taps, as DaCe's matmul."""

from __future__ import annotations

import numpy as np
import pytest

from snax_forge.sdfg.loader import load
from tests.helpers import imported

LAYERS = ("conv2d_int", "dwconv2d_int", "pwconv2d_int")


def test_the_conv_input_is_tfs_same_padding_around_49_by_10():
    x = load("conv2d_int").make_inputs(np.random.default_rng(0))["x"]
    assert x.shape == (58, 12, 1) and x.dtype == np.int32
    inside = np.zeros(x.shape, bool)
    inside[4:53, 1:11] = True  # 4 rows on top, 5 below, a column each side
    assert not x[~inside].any()
    assert -128 <= x.min() and x.max() <= 127


def test_the_depthwise_input_is_padded_one_pixel_all_round():
    x = load("dwconv2d_int").make_inputs(np.random.default_rng(0))["x"]
    assert x.shape == (27, 7, 64)
    assert not x[0].any() and not x[-1].any() and not x[:, 0].any() and not x[:, -1].any()


@pytest.mark.parametrize("name", LAYERS)
def test_the_shift_keeps_the_outputs_off_the_clamp(name):
    spec = load(name)
    args = spec.make_inputs(np.random.default_rng(0))
    spec.reference(**args)
    out = args["out"]
    assert 0.4 < (out == 0).mean() < 0.6  # the relu's half
    assert (out == 127).mean() < 0.02


@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "x"),
    [
        ("dwconv2d_int", ["h + l", "w + i4", "c"]),
        ("conv2d_int", ["2 * h + i4", "2 * w + i5", "ci"]),
    ],
)
def test_the_window_imports_as_a_product_and_a_fold_over_its_taps(name, x):
    g = imported(name)
    product, fold = g.body[0], g.body[1]
    tasklet = product
    while tasklet.kind == "map":
        (tasklet,) = tasklet.body
    assert tasklet.inputs["a"].data == "x" and tasklet.inputs["a"].subset == x
    assert fold.id == "sum_map"


def test_ds_cnns_sizes_come_back_from_its_padded_buffers():
    """No argument of ds_cnn is H × W: its sizes are solved from the padded buffers' H + 2 and
    W + 2 and the classifier's N."""
    spec = load("ds_cnn")
    args = spec.make_inputs(np.random.default_rng(0), h=3, w=2, c=16, n=12)
    assert spec.bind_symbols(args) == {"H": 3, "W": 2, "C": 16, "N": 12}
