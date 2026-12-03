"""Whole models (``helpers.MODELS``), on their last graph only: keyword spotting's ``ds_cnn_v1``
at its small default (3 × 2 output pixels, 16 channels). The four depthwise layers run on one
group and the four pointwise on another (``share``), so LOWER runs each group once per layer,
in the model's order; the design checks pass, and every site refuses as its transform does."""

from __future__ import annotations

import pytest

from snax_forge.design import Design, DesignPoint, Platform, run_checks
from snax_forge.design.streamers import group_of
from snax_forge.lower import task_list
from snax_forge.lower.tasks import Configure
from snax_forge.sandbox.transforms import _accelerated
from tests.design.helpers import SNAX_FORGE

from .helpers import recipe_graphs
from .test_sites import _refusals_match

pytestmark = pytest.mark.xdist_group("recipe-ds_cnn_v1")  # recipe_graphs cached with its sweeps


def last() -> object:
    return recipe_graphs("ds_cnn_v1")[1][-1]


def test_one_group_per_layer_type_each_run_once_per_layer():
    g = last()
    assert list(dict.fromkeys(group_of(n) for n in _accelerated(g))) == [
        "conv", "dw1", "pw1", "pool", "fc"]  # fmt: skip
    d = Design(Platform.load(SNAX_FORGE), g)
    assert run_checks(d) == []
    tasks = task_list(DesignPoint.of(d, "ds_cnn_v1")).steps
    groups = ("conv", "dw1", "pw1", "pool", "fc")
    runs = [s.component for s in tasks if isinstance(s, Configure) and s.component in groups]
    assert runs == ["conv", *["dw1", "pw1"] * 4, "pool", "fc"]


def test_every_site_refuses_as_its_transform_on_the_last_graph():
    _refusals_match(last())
