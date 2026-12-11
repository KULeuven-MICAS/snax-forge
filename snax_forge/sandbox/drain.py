"""A drained output: a bound unit's results for a job wait in a register and leave through a
narrower writer in parts while the next job runs.

``drain_output(unit, words)`` and ``undrain_output(unit)``, as CONTRACTS, "Recipe" defines them.
The writer moves ``words`` words a beat, its parts a loop innermost (``design/streamers.py``'s
``drain_load``), so its crossbar inputs fall from the beat's words to ``words``; a job that ends
before the previous drain is out waits, and a task's last drain adds its parts. No memlet
changes, so the reference check is unchanged.
"""

from __future__ import annotations

from typing import Any

from snax_forge.design.streamers import DRAIN, forks, group_of, linked_ports
from snax_forge.dfg import Graph, Node

from .hold import _unit
from .recipe import SandboxError
from .transforms import _copy, _result, register_transform


def _drains(g: Graph, unit: str, what: str, drained: bool) -> list[Node]:
    """``unit``'s nodes: for ``drain_output`` one output written by a streamer of its own, not a
    bank's nor carried, for ``undrain_output`` a drained one."""
    nodes = [n for n, _ in g.walk() if n.kind == "accelerated" and n.attrs["instance"] == unit]
    if not nodes:
        raise SandboxError(f"{what}: no bound unit {unit!r}")
    readers = {r.split(".")[0] for f in forks(g) for r in f.attrs["readers"]}
    forked = {group_of(n) for n, _ in g.walk()
              if n.kind == "accelerated" and n.attrs["instance"] in readers}  # fmt: skip
    for n in nodes:
        if bool(n.attrs.get(DRAIN)) != drained:
            raise SandboxError(f"{what}: {unit}'s output is {'not ' if drained else ''}drained"
                               f"{' (drain_output sets it)' if drained else ' already'}")  # fmt: skip
        if drained:
            continue
        if len(n.outputs) != 1:
            raise SandboxError(f"{what}: {unit} has {len(n.outputs)} outputs; a drain is one "
                               "output's")  # fmt: skip
        if n.attrs.get("carry"):
            raise SandboxError(f"{what}: {unit}'s output is carried, read back as its seed "
                               "(uncarry_seed to drain it)")  # fmt: skip
        if (n.attrs.get("params") or {}).get("rows", 1) > 1:
            raise SandboxError(f"{what}: {unit} is a bank, its output a row a job (bind it "
                               "with rows = 1 to drain its output)")  # fmt: skip
        port = f"{unit}.{next(iter(n.outputs))}"
        if port in linked_ports(g):
            raise SandboxError(f"{what}: {unit}'s output goes over a link, not a writer (drain "
                               "the chain's last unit)")  # fmt: skip
        if group_of(n) in forked:
            raise SandboxError(f"{what}: {unit}'s group is joined by a fork, its chains' "
                               "outputs written together (unfork_read first)")  # fmt: skip
    return nodes


def drain_output(g: Graph, unit: str, words: int) -> Graph:
    """``unit``'s output drained, written ``words`` words a beat (the module doc); ``unit``
    may name a bound node, which drains its unit's output."""
    unit = _unit(g, unit, "drain_output")
    what = f"drain_output {unit!r}"
    if type(words) is not int or words < 1:
        raise SandboxError(f"{what}: words {words!r} must be a positive int")
    _drains(g, unit, what, False)
    g = _copy(g)
    for n in _drains(g, unit, what, False):
        n.attrs[DRAIN] = words
    return _result(g)


def undrain_output(g: Graph, unit: str) -> Graph:
    """The inverse of drain_output: the output written as it comes again."""
    unit = _unit(g, unit, "undrain_output")
    what = f"undrain_output {unit!r}"
    _drains(g, unit, what, True)
    g = _copy(g)
    for n in _drains(g, unit, what, True):
        del n.attrs[DRAIN]
    return _result(g)


def _drain_site(g: Graph, selected: str) -> dict[str, Any]:
    unit = _unit(g, selected, "drain_output")
    _drains(g, unit, f"drain_output {unit!r}", False)
    return {"unit": unit, "words": 1}


def _undrain_site(g: Graph, selected: str) -> dict[str, Any]:
    unit = _unit(g, selected, "undrain_output")
    _drains(g, unit, f"undrain_output {unit!r}", True)
    return {"unit": unit}


register_transform("drain_output", drain_output, ints=("words",), site=_drain_site)
register_transform("undrain_output", undrain_output, site=_undrain_site)
