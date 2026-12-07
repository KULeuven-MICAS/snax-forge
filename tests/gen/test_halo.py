"""The image pipeline's row blur through its halo, from the recipe to the generator.

At W = 1 (each row split into words, then lanes) and W = 8 at 16 x 16: accelerator.json (its
schema, a round trip) gives the row blur one input and a halo of three taps, the task list reads y as one loop of its beats
(over the words at W = 1; the link flushes its last H windows itself), the program sets no reader for the later taps, and the
estimate's row blur takes H cycles more than gray, which fires as often.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from snax_forge.design.point import DesignPoint
from snax_forge.design.streamers import halo_held
from snax_forge.estimate import estimate
from snax_forge.gen import generate
from snax_forge.gen.accelerator import Description
from snax_forge.lower.derive import task_list

from .helpers import designed, validate

SIZE = 16  # ROWS = COLS


@pytest.fixture(scope="module", params=[1, 8])
def generated(request, tmp_path_factory) -> tuple[Path, str, int]:
    w = request.param
    tmp = tmp_path_factory.mktemp(f"image_w{w}")
    path = designed(
        tmp, "gray_blur_threshold_v1", "image", [f"{k}={w}" for k in ("W_g", "W_r", "W_c", "W_t")]
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp)
        generate(path, tmp / "gvsoc", tmp)
    return tmp, path, w


def test_the_row_blur_has_one_input_and_a_halo(generated):
    tmp, _, _ = generated
    d = json.loads((tmp / "gvsoc" / "accelerator.json").read_text())
    validate("accelerator", d)
    assert Description.from_dict(d).to_dict() == d
    accs = {a["name"]: a for a in d["accelerators"]}
    groups = {g["name"]: g for a in d["accelerators"] for g in a["groups"]}
    assert accs["rowblur"]["inputs"] == ["rowblur.a"]
    assert groups["rowblur"]["halos"] == [{"name": "y", "taps": ["rowblur.a", "rowblur.b",
                                                                 "rowblur.c"]}]  # fmt: skip
    assert all("halos" not in g for k, g in groups.items() if k != "rowblur")


def test_y_is_one_stream_of_its_beats(generated):
    tmp, path, w = generated
    tl = task_list(DesignPoint.load(tmp / path))
    (step,) = [s for s in tl.steps if getattr(s, "component", None) == "rowblur_a"]
    d = 8 // w if w < 8 else 1  # pops a word at uint8
    assert step.values["temporal_bounds"] == [SIZE * SIZE // w // d]  # the link flushes H
    assert step.values["temporal_strides"] == [8]
    main = (tmp / "gvsoc" / "main.c").read_text()
    assert "ROWBLUR_BASE_PTR_READER_0_LOW" in main and "ROWBLUR_BASE_PTR_READER_1" not in main


def test_the_row_blur_takes_h_cycles_more_than_gray(generated):
    tmp, path, w = generated
    p = DesignPoint.load(tmp / path)
    e = estimate(p.graph, p.platform, schedule=p.schedule).to_dict()
    cycles = {g["name"]: g["cycles"] for g in e["groups"]}
    assert cycles["rowblur"] - cycles["gray"] == halo_held(3, w)


@pytest.fixture(scope="module")
def linked(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("image_v2")
    path = designed(tmp, "gray_blur_threshold_v2", "image_v2")
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp)
        generate(path, tmp / "gvsoc", tmp)
    return tmp


def test_i2_links_gray_into_the_row_blurs_halo(linked):
    """gray_blur_threshold_v2: y comes over a link into the halo's first tap, so the group
    reads R, G and B only; v is linked into the threshold."""
    d = json.loads((linked / "gvsoc" / "accelerator.json").read_text())
    validate("accelerator", d)
    accs = {a["name"]: a for a in d["accelerators"]}
    assert accs["rows"]["inputs"] == ["gray.a", "gray.b", "gray.c"]
    (rows,) = accs["rows"]["groups"]
    assert rows["links"] == [{"name": "y", "from": "gray.out", "to": "rowblur.a", "depth": 1}]
    assert rows["halos"] == [{"name": "y", "taps": ["rowblur.a", "rowblur.b", "rowblur.c"]}]
    (cols,) = accs["cols"]["groups"]
    assert cols["links"] == [{"name": "v", "from": "colblur.out", "to": "threshold.a",
                              "depth": 1}]  # fmt: skip
