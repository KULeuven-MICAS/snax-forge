"""One stream cut into windows: ``halo_read`` and ``unhalo_read``.

``halo_read(container)`` takes the bound unit that reads ``container`` on T >= 2 input ports
whose beats are the same but each shifted by one more element along the lanes (a stencil's
neighbours: the 1-2-1 blur's ``Y[j]``, ``Y[j + 1]``, ``Y[j + 2]``), and adds a halo node
recording the unit, its ports in tap order (shift 0 first) and its lanes W. One stream then
gives the first tap's beats, from a streamer or from a ``link`` made after this step, and a
halo link cuts each beat and the H = ceil((T - 1) / W) before it into the T taps, flushing H
beats of its own after the last (design/streamers.py's ``halo_taps``; CONTRACTS, "Recipe").
The first tap's beats must follow each other in the container (one stream over the whole run:
a row the lanes do not fill is split by a word's elements first, so its padded row is the
container's row). No memlet changes, so the reference check is unchanged.
``unhalo_read(container)`` takes the halo node off, before any link on it. The sites take the
container's name or the unit's node; a refusal is a ``HaloError`` (``halo.<rule>``) naming its
fix.
"""

from __future__ import annotations

from math import prod
from typing import Any

from snax_forge import expr
from snax_forge.brm import SEED
from snax_forge.common import CodedError, fresh
from snax_forge.dfg import Graph, Node

from .compose import beats
from .recipe import SandboxError
from .transforms import _copy, _locate, _result, register_transform


class HaloError(CodedError, SandboxError):
    """A halo the sandbox refuses; ``code`` names the rule (``halo.<rule>``)."""


def _reader(g: Graph, container: str, what: str) -> tuple[Node, list[str]]:
    """The one bound unit reading ``container`` and its ports reading it, two or more."""
    if container not in g.containers:
        raise HaloError("halo.container", f"{what}: no container of that name")
    for n, _ in g.walk():
        if n.kind in ("halo", "fork", "link") and n.attrs["container"] == container:
            fix = ("unlink it, halo_read, then link it" if n.kind == "link"
                   else "a halo reads a container no fork takes")  # fmt: skip
            raise HaloError("halo.container", f"{what}: it is already a {n.kind}'s ({n.id}); "
                            f"{fix}")  # fmt: skip
    found = [(n, [p for p, m in n.inputs.items() if m.data == container])
             for n, _ in g.walk() if any(m.data == container for m in n.inputs.values())]  # fmt: skip
    if len(found) != 1 or found[0][0].kind != "accelerated":
        raise HaloError("halo.reader", f"{what}: read by {[n.id for n, _ in found]}; a halo "
                        "cuts the read of one bound unit (bind it first)")  # fmt: skip
    node, ports = found[0]
    if len(ports) < 2 or SEED in ports:
        raise HaloError("halo.ports", f"{what}: {node.id} reads it on {ports}; a halo gives "
                        "two or more input ports, not a seed")  # fmt: skip
    return node, ports


def _flat(shape: list[int], index: tuple[int, ...]) -> int:
    """``index``'s element number in ``shape``, row-major (a last index past its row runs on
    into the next)."""
    return sum(i * prod(shape[d + 1 :]) for d, i in enumerate(index))


def _taps(g: Graph, node: Node, ports: list[str], container: str,
          what: str) -> tuple[list[str], int]:  # fmt: skip
    """The ports in tap order and the lanes W: each port's beats the first's shifted by its
    tap, 0 to T - 1 elements; the first's beats one stream, each W elements on from the one
    before."""
    shape = [int(expr.evaluate(s, g.bound_symbols)) for s in g.containers[container].shape]
    flat = {p: [[_flat(shape, i) for i in b] for b in beats(g, node, p)] for p in ports}
    first = min(ports, key=lambda p: flat[p][0][0] if flat[p] and flat[p][0] else 0)
    base = flat[first]
    lanes = len(base[0]) if base else 0
    order = {}
    for p in ports:
        shift = flat[p][0][0] - base[0][0] if flat[p] and base else None
        want = [[x + (shift or 0) for x in b] for b in base]
        if shift is None or flat[p] != want:
            raise HaloError("halo.ports", f"{what}: {node.id}.{p}'s beats are not "
                            f"{node.id}.{first}'s shifted by one offset; a halo's taps read the "
                            "same beats, each one element further along the lanes")  # fmt: skip
        order[shift] = p
    if sorted(order) != list(range(len(ports))):
        raise HaloError("halo.ports", f"{what}: {node.id} reads it at shifts {sorted(order)}; a "
                        f"halo's {len(ports)} taps are shifted by 0 to {len(ports) - 1} "
                        "elements")  # fmt: skip
    run = [x for b in base for x in b]
    if run != list(range(run[0], run[0] + len(run))):
        k = next(i for i in range(len(run) - 1) if run[i + 1] != run[i] + 1)
        raise HaloError("halo.stream", f"{what}: {node.id}.{first} reads element {run[k]} then "
                        f"{run[k + 1]}; a halo reads one stream, each beat on from the one "
                        "before over the whole run: split the row so its padded length is the "
                        "container's row (whole words), or read the rows in order")  # fmt: skip
    return [order[t] for t in range(len(ports))], lanes


def _halo_site(g: Graph, selected: str) -> dict[str, Any]:
    """A container, or the bound node reading one on several ports."""
    container = selected
    n = next((n for n, _ in g.walk() if n.id == selected), None)
    if selected not in g.containers and n is not None and n.kind == "accelerated":
        reads = [m.data for p, m in n.inputs.items() if p != SEED]
        twice = [c for c in dict.fromkeys(reads) if reads.count(c) > 1]
        container = twice[0] if twice else selected
    try:
        _reader(g, container, f"halo_read {container!r}")
    except HaloError:
        if container == selected:
            raise
        _reader(g, selected, f"halo_read {selected!r}")  # refused as halo_read refuses it
    return {"container": container}


def halo_read(g: Graph, container: str) -> Graph:
    what = f"halo_read {container!r}"
    node, ports = _reader(g, container, what)
    taps, lanes = _taps(g, node, ports, container, what)
    g = _copy(g)
    body, at, _ = _locate(g, node.id)
    ids = {n.id for n, _ in g.walk()}
    body.insert(at, Node(fresh(f"{container}_halo", ids), "halo",
                         attrs={"container": container, "instance": node.attrs["instance"],
                                "ports": taps, "lanes": lanes}))  # fmt: skip
    return _result(g)


def _unhalo_site(g: Graph, selected: str) -> dict[str, Any]:
    """A halo node, or its container."""
    for n, _ in g.walk():
        if n.kind == "halo" and selected in (n.id, n.attrs["container"]):
            return {"container": n.attrs["container"]}
    raise HaloError("halo.container", f"unhalo_read {selected!r}: no halo of that container")


def unhalo_read(g: Graph, container: str) -> Graph:
    """The inverse of halo_read: the halo node gone."""
    if _unhalo_site(g, container)["container"] != container:  # a halo node's id
        raise HaloError("halo.container", f"unhalo_read {container!r}: no halo of that container")
    if any(n.kind == "link" and n.attrs["container"] == container for n, _ in g.walk()):
        raise HaloError("halo.container", f"unhalo_read {container!r}: a link gives the halo its "
                        "beats; unlink it first")  # fmt: skip
    g = _copy(g)
    (node,) = [n for n, _ in g.walk() if n.kind == "halo" and n.attrs["container"] == container]
    body, i, _ = _locate(g, node.id)
    body.pop(i)
    return _result(g)


register_transform("halo_read", halo_read, site=_halo_site)
register_transform("unhalo_read", unhalo_read, site=_unhalo_site)
