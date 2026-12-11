"""A held seed: a bound unit's seed read once per value of the loops its memlet uses, into a
register of the seed's beat that starts every fold, its beat in parts of a narrower streamer.

``hold_seed(unit, words, ahead)`` and ``unhold_seed(unit)``, as CONTRACTS, "Recipe" defines them.
A bias b[co] seeds z[p, co] for every pixel p, so its lanes are the same for every fold: held, its
streamer reads it once per load (``design/streamers.py``'s ``seed_load``) in parts of ``words``
words a beat, and its crossbar inputs fall from the beat's words to ``words``; ``ahead`` 1 takes
the next load's parts during the job before it, so only a run's first load waits. No memlet
changes, so the reference check is unchanged.
"""

from __future__ import annotations

from typing import Any

from snax_forge.brm import SEED
from snax_forge.design.streamers import HOLD_SEED, SEED_AHEAD, linked_ports
from snax_forge.dfg import Graph, Node

from .recipe import SandboxError
from .transforms import _copy, _result, register_transform


def _unit(g: Graph, selected: str, transform: str) -> str:
    """A unit's name, or the instance of the bound node ``selected``; refused as ``transform``
    refuses a name that is no bound unit."""
    for n, _ in g.walk():
        if n.kind == "accelerated" and selected in (n.id, n.attrs["instance"]):
            return n.attrs["instance"]
    raise SandboxError(f"{transform} {selected!r}: no bound unit {selected!r}")


def _check(g: Graph, unit: str, what: str, held: bool) -> list[Node]:
    """``unit``'s nodes: for ``hold_seed`` a seed read from a container, neither carried nor a
    bank's (both read every visit), for ``unhold_seed`` a held one."""
    nodes = [n for n, _ in g.walk() if n.kind == "accelerated" and n.attrs["instance"] == unit]
    if not nodes:
        raise SandboxError(f"{what}: no bound unit {unit!r}")
    for n in nodes:
        if bool(n.attrs.get(HOLD_SEED)) != held:
            raise SandboxError(f"{what}: {unit}'s seed is {'not ' if held else ''}held"
                               f"{' (hold_seed sets it)' if held else ' already'}")  # fmt: skip
        if held:
            continue
        if SEED not in n.inputs:
            raise SandboxError(f"{what}: {unit} has no seed (fuse_seed its fold first)")
        if n.attrs.get("carry"):
            raise SandboxError(f"{what}: {unit}'s seed is carried, its own last output, so it "
                               "changes every visit (uncarry_seed to hold a constant seed)")  # fmt: skip
        if (n.attrs.get("params") or {}).get("rows", 1) > 1:
            raise SandboxError(f"{what}: {unit} is a bank, its seed read a row a firing "
                               "(bind it with rows = 1 to hold its seed)")  # fmt: skip
    if f"{unit}.{SEED}" in linked_ports(g):
        raise SandboxError(f"{what}: {unit}'s seed comes over a link, not a streamer")
    return nodes


def hold_seed(g: Graph, unit: str, words: int, ahead: int = 0) -> Graph:
    """``unit``'s seed held, read ``words`` words a beat, the next load during the job before it
    when ``ahead`` is 1 (the module doc); ``unit`` may name a bound node, which holds its unit's
    seed."""
    unit = _unit(g, unit, "hold_seed")
    what = f"hold_seed {unit!r}"
    if type(words) is not int or words < 1:
        raise SandboxError(f"{what}: words {words!r} must be a positive int")
    if ahead not in (0, 1) or type(ahead) is not int:
        raise SandboxError(f"{what}: ahead {ahead!r} must be 0 (load before the job) or 1 "
                           "(load during the job before)")  # fmt: skip
    _check(g, unit, what, False)
    g = _copy(g)
    for n in _check(g, unit, what, False):
        n.attrs[HOLD_SEED] = words
        if ahead:
            n.attrs[SEED_AHEAD] = 1
    return _result(g)


def unhold_seed(g: Graph, unit: str) -> Graph:
    """The inverse of hold_seed: the seed read for every fold again."""
    unit = _unit(g, unit, "unhold_seed")
    what = f"unhold_seed {unit!r}"
    _check(g, unit, what, True)
    g = _copy(g)
    for n in _check(g, unit, what, True):
        del n.attrs[HOLD_SEED]
        n.attrs.pop(SEED_AHEAD, None)
    return _result(g)


def _site(g: Graph, selected: str) -> dict[str, Any]:
    unit = _unit(g, selected, "hold_seed")
    _check(g, unit, f"hold_seed {unit!r}", False)
    return {"unit": unit, "words": 1}


def _unsite(g: Graph, selected: str) -> dict[str, Any]:
    unit = _unit(g, selected, "unhold_seed")
    _check(g, unit, f"unhold_seed {unit!r}", True)
    return {"unit": unit}


register_transform("hold_seed", hold_seed, ints=("words", "ahead"), site=_site)
register_transform("unhold_seed", unhold_seed, site=_unsite)
