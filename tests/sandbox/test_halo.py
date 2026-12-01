"""halo_read and unhalo_read on the row blur, ``Y[j]``, ``Y[j + 1]``, ``Y[j + 2]`` at W lanes.

Accepted when the first tap's beats follow each other over the whole run (the padded row is the
container's row): the halo node names the unit, its ports in tap order and W, the reference run
still equals NumPy, and ``unhalo_read`` gives the graph back. Refused, each naming its fix: a
row that does not run on into the next, an unbound reader, a container that is not there or
already a halo's, taps that are not one element apart. A link into a halo gives its first tap:
the image pipeline's y from gray (I2); a link into a unit reading the container on several
ports without a halo, a halo_read after the link and an unhalo_read under it are refused.
"""

from __future__ import annotations

import numpy as np
import pytest

from snax_forge.dfg import execute
from snax_forge.dfg.pad import padded_shape
from snax_forge.sandbox import TRANSFORMS, halo_read, link, unhalo_read
from snax_forge.sandbox.compose import LinkError
from snax_forge.sandbox.halo import HaloError
from tests.helpers import steps

from . import simd_programs as progs
from .test_simd_options import fused, imported

BIND = {"brm": "simd", "implementation": "chisel_tiled_spatial", "instance": "blur"}
BLUR = {"k2": 2, "d": 4}


def blur(h: int, w: int, lanes: int, prog=progs.blur_rows):
    """``prog`` at H x W, fused, split by ``lanes`` and bound to ``simd`` as ``blur``."""
    from snax_forge.sandbox import bind, split_map
    from snax_forge.sandbox.transforms import tag_map

    g, _ = fused(imported(prog, H=h, W=w))
    inner = g.body[0]
    while inner.body[0].kind == "map":
        g = tag_map(g, inner.id, "temporal")
        inner = inner.body[0]
    g = split_map(g, inner.id, lanes)
    return bind(g, node=f"{inner.id}_s", **BIND)


def numpy_blur(y: np.ndarray) -> np.ndarray:
    y = y.astype(np.uint16)
    return ((y[:, :-2] + 2 * y[:, 1:-1] + y[:, 2:]) // 4).astype(np.uint8)


def test_the_halo_names_the_unit_its_taps_and_lanes():
    g = halo_read(blur(6, 16, 8), "Y")
    (h,) = [n for n, _ in g.walk() if n.kind == "halo"]
    assert h.attrs == {"container": "Y", "instance": "blur", "ports": ["a", "b", "c"], "lanes": 8}
    # the pad lanes of Y[j + 2] run 2 past the last row: one row more after Y's end (the halo
    # flushes those windows in hardware, the reference reads them as pads)
    assert padded_shape(g, "Y") == padded_shape(blur(6, 16, 8), "Y") == (7, 16)
    y = np.random.default_rng(3).integers(0, 256, (6, 16), dtype=np.uint8)
    got = execute(g, {"Y": y, "X": np.zeros((6, 14), np.uint8)})["X"]
    assert np.array_equal(got, numpy_blur(y))
    assert unhalo_read(g, "Y").to_json() == blur(6, 16, 8).to_json()


def test_the_site_takes_the_container_or_its_reader():
    g = blur(6, 16, 8)
    (node,) = [n.id for n, _ in g.walk() if n.kind == "accelerated"]
    assert TRANSFORMS["halo_read"].site(g, "Y") == TRANSFORMS["halo_read"].site(g, node) == {
        "container": "Y"}  # fmt: skip
    g = halo_read(g, "Y")
    (h,) = [n.id for n, _ in g.walk() if n.kind == "halo"]
    assert TRANSFORMS["unhalo_read"].site(g, h) == {"container": "Y"}


@pytest.mark.parametrize(
    ("graph", "container", "code", "text"),
    [
        (lambda: blur(6, 10, 4), "Y", "halo.stream",
         "reads element 7 then 10; a halo reads one stream.*whole words"),
        (lambda: fused(imported(progs.blur_rows, H=6, W=16))[0], "Y", "halo.reader",
         "a halo cuts the read of one bound unit \\(bind it first\\)"),
        (lambda: blur(6, 16, 8), "Z", "halo.container", "no container of that name"),
        (lambda: halo_read(blur(6, 16, 8), "Y"), "Y", "halo.container",
         "already a halo's"),
        (lambda: blur(6, 8, 8, progs.blur_cols), "X", "halo.ports",
         "shifts \\[0, 8, 16\\]; a halo's 3 taps are shifted by 0 to 2 elements"),
    ],
)  # fmt: skip
def test_halo_read_refuses(graph, container, code, text):
    with pytest.raises(HaloError, match=text) as e:
        halo_read(graph(), container)
    assert e.value.code == code


def test_a_link_gives_a_halo_its_first_tap():
    """The image pipeline's y, gray's output, read by the row blur through its halo (I2)."""
    from snax_forge.design.streamers import link_ends, linked_ports

    g = steps("gray_blur_threshold_v1")[-1]
    linked = link(g, "y", 1, "rows")
    (k,) = [n for n, _ in linked.walk() if n.kind == "link"]
    assert link_ends(linked, k) == ("gray.out", "rowblur.a")
    assert {"rowblur.b", "rowblur.c"}.isdisjoint(linked_ports(linked))
    with pytest.raises(LinkError, match="reads it on \\['c', 'b', 'a'\\]; a link gives one port"):
        link(unhalo_read(g, "y"), "y", 1, "rows")
    with pytest.raises(HaloError, match="unlink it first"):
        unhalo_read(linked, "y")
    with pytest.raises(HaloError, match="unlink it, halo_read, then link it"):
        halo_read(linked, "y")
