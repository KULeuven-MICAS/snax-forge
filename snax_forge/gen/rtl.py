"""A design point -> its accelerator's RTL, from ``accelerator.json``.

``accelerator_spec`` and ``write_accelerator`` give the description (accelerator.py, the same
bytes gen-gvsoc writes) checked against the datapath catalogue ``hw/chisel/blocks.json``;
``elaborate`` and ``elaborate_all`` run ``Emit --spec`` on it, one java call for all, on the
cached classpath (``classpath_file``); ``main`` is ``pixi run gen-rtl``. The files and the
checks are CONTRACTS, "Accelerator RTL spec". Python resolves and checks; Scala only constructs.

Per unit the checks run in order: the params by its fill rule, its live ports and pins
(``live``), its ports, its timing; then each buffer's ``LinkBuffer`` params. The fill rule's
keys: ``inputs.dtype``, ``outputs.dtype``, ``inputs.lanes``, ``inputs.count``, ``unit.opType``,
``unit.params.<name>`` (None where unset; a param with a ``default`` left out),
``unit.scalars.<slot>`` (a flag with a ``default`` left out where the unit has no such scalar),
``unit.ports.seed`` and a
link's (``LINK_RULES``): a buffer's ``link.depth``, a halo link's ``link.taps``, and their
ends' ``link.lanes``, ``link.dtype``. ``vectors`` and ``write_fixture`` write
the Chisel specs' ``vectors.json``: per outer port its elements as its streamer moves them (lane
i of beat t is element t * lanes + i, modulo their count; a port that streams its data.h array in
order keeps the array; a copied unit's port its streamer's beats in order, each its channels'
words' elements, from the task list's addresses), an output's ``pads`` (the places that are no
element of it, which a spec skips), and per task its CSR values and expected counter, from
the control unit's rule (``counter``) or, for a linked group, snax-gvsoc's group rule
(``group_counter``; ``estimate.submodule`` without the submodule).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from snax_forge import expr
from snax_forge.brm import SEED
from snax_forge.common import c_name, cwd_relative, repo_root, to_json
from snax_forge.design.streamers import halo_held, instance_nodes, stream_lanes, streamer_name
from snax_forge.estimate.cycles import group_cycles
from snax_forge.lower.c import bank_rows, job_values, job_writes
from snax_forge.lower.derive import addresses, task_list

from .accelerator import ACCELERATOR_JSON, Description, Group, Halo, Link, Unit, units
from .blocks import GenError
from .data import arrays, real
from .gvsoc import ROOT, cli, load_point, out_dir

OUT = ROOT / "out" / "rtl"
CATALOGUE = repo_root() / "hw" / "chisel" / "blocks.json"
VECTORS_JSON = "vectors.json"


# =============================================================================
# The checks against the catalogue
# =============================================================================


def catalogue() -> dict[str, Any]:
    """The datapath catalogue, ``hw/chisel/blocks.json``."""
    return json.loads(CATALOGUE.read_text())


def _ports(unit: Unit, direction: str) -> list[Any]:
    return [p for p in unit.ports.values() if p.dir == direction]


def _input_dtypes(unit: Unit, kind: str) -> Any:
    """The inputs' dtypes for a ``dtypes`` param, else the first input's; a seed is no
    operand (``unit.ports.seed`` says it is there)."""
    dtypes = [p.dtype for k, p in unit.ports.items() if p.dir == "in" and k != SEED]
    return dtypes if kind == "dtypes" else dtypes[0]


# The catalogue's fill rules (module doc): rule -> its value for a unit, given the param's type;
# ``unit.params.<key>`` is the unit's param of that name, an ``int`` the unit lacks its min, a
# param with a ``default`` the unit lacks left out (``narrowMul``, ``stages``, as a block leaves it)
FILL_RULES: dict[str, Callable[[Unit, str], Any]] = {
    "inputs.dtype": _input_dtypes,
    "outputs.dtype": lambda u, kind: _ports(u, "out")[0].dtype,
    "inputs.lanes": lambda u, kind: _ports(u, "in")[0].lanes,
    "inputs.count": lambda u, kind: len(_ports(u, "in")),
    "unit.opType": lambda u, kind: u.op_type,
    "unit.ports.seed": lambda u, kind: SEED in u.ports,
}
PARAMS_RULE = "unit.params."
SCALARS_RULE = "unit.scalars."  # whether the unit reads that slot from its CSR (a bool)
CONST_EXACT = 2**53  # a ``const`` param reaches Emit as a JSON number: a double, exact within it


def fill(acc: Description | None, unit: Unit, sig: Mapping[str, Any]) -> dict[str, Any]:
    """The datapath's params of ``unit`` by the catalogue's fill rule (``FILL_RULES``)."""
    out = {}
    for name, rule in sig["fill"].items():
        if rule in FILL_RULES:
            out[name] = FILL_RULES[rule](unit, sig["params"][name]["type"])
        elif rule.startswith(PARAMS_RULE):  # an int the unit lacks: its min (a Mac's rows 1)
            key, t = rule.removeprefix(PARAMS_RULE), sig["params"][name]
            if key in unit.params or "default" not in t:
                out[name] = unit.params.get(key, t.get("min") if t["type"] == "int" else None)
        elif rule.startswith(SCALARS_RULE):
            there = rule.removeprefix(SCALARS_RULE) in unit.scalars
            if there or "default" not in sig["params"][name]:  # a flag left out where false
                out[name] = there
        else:
            raise GenError(
                "gen.catalogue", f"{unit.datapath}.{name}: the fill rule {rule!r} is unknown"
            )
    return out


def at_min(params: Mapping[str, Any], sig: Mapping[str, Any]) -> dict[str, Any]:
    """``params`` with each ``int`` the datapath fills from ``unit.params`` and ``params`` leaves
    out at its min, as ``fill`` gives a unit without it (a ``Mac``'s ``rows`` 1; gen-block and
    ``Emit --block``, ``Datapath.complete``)."""
    return {**{name: sig["params"][name]["min"] for name, rule in sig["fill"].items()
               if rule.startswith(PARAMS_RULE) and sig["params"][name]["type"] == "int"
               and "default" not in sig["params"][name]},
            **params}  # fmt: skip


def with_defaults(params: Mapping[str, Any], sig: Mapping[str, Any]) -> dict[str, Any]:
    """``params`` with each catalogue param it leaves out at its ``default`` (``stages`` 0): what
    a latency, a span and ``flops`` read."""
    return {**{k: t["default"] for k, t in sig["params"].items() if "default" in t}, **params}


def link_params(acc: Description, link: Link, sig: Mapping[str, Any]) -> dict[str, Any]:
    """A buffer's params by the catalogue's fill rule: its depth, and its ends' lanes and dtype
    (equal at both ends, a reader's check)."""
    unit, port = link.from_.split(".", 1)
    end = next(u for g in acc.groups for u in g.units if u.name == unit).ports[port]
    return buffer_params(link.depth, end.lanes, end.dtype, sig)


# The fill rules of a link's datapath (``LinkBuffer``, ``HaloLink``): its depth or taps, and its
# ends' lanes and dtype
LINK_RULES = ("link.depth", "link.taps", "link.lanes", "link.dtype")


def _link_fill(datapath: str, have: Mapping[str, Any], sig: Mapping[str, Any]) -> dict[str, Any]:
    """A link's datapath's params by its fill rule from ``have`` (rule -> value)."""
    out = {}
    for name, rule in sig["fill"].items():
        if rule not in have:
            raise GenError("gen.catalogue", f"{datapath}.{name}: the fill rule {rule!r} is unknown "
                           f"(a link's are {', '.join(have)})")  # fmt: skip
        out[name] = have[rule]
    return out


def buffer_params(depth: int, lanes: int, dtype: str, sig: Mapping[str, Any]) -> dict[str, Any]:
    """A ``LinkBuffer``'s params by its fill rule from a link's depth and its ends' lanes and
    dtype."""
    return _link_fill("LinkBuffer", {"link.depth": depth, "link.lanes": lanes,
                                     "link.dtype": dtype}, sig)  # fmt: skip


def halo_params(taps: int, lanes: int, dtype: str, sig: Mapping[str, Any]) -> dict[str, Any]:
    """A ``HaloLink``'s params by its fill rule from a halo link's taps and its ends' lanes and
    dtype."""
    return _link_fill("HaloLink", {"link.taps": taps, "link.lanes": lanes, "link.dtype": dtype},
                      sig)  # fmt: skip


def live(entries: Any, params: Mapping[str, Any]) -> dict[str, Any]:
    """The catalogue's ``ports`` (name -> dir) or ``pins`` (a list) whose ``when`` holds on
    ``params`` (CONTRACTS, "Accelerator RTL spec"): ports as name -> ``in`` / ``out``, pins as
    name -> None."""
    items = entries.items() if isinstance(entries, Mapping) else ((p, p) for p in entries)
    out = {}
    for key, e in items:
        when = e.get("when", {}) if isinstance(e, Mapping) else {}
        if all(_holds(params.get(k), v) if k in params else False for k, v in when.items()):
            if isinstance(entries, Mapping):
                out[key] = e["dir"] if isinstance(e, Mapping) else e
            else:
                out[e["name"] if isinstance(e, Mapping) else e] = None
    return out


def _holds(x: Any, v: Any) -> bool:
    """A ``when`` match: ``x`` equal to ``v``, one of ``v``'s values when it is a list (a signed
    ``opType``), or with ``v`` ``{"min": m}`` an int of at least m (a ``Mac``'s ``row`` pin at
    ``rows`` 2 or more)."""
    if isinstance(v, Mapping) and set(v) == {"min"}:
        return type(x) is int and x >= v["min"]
    if isinstance(v, list):
        return x in v
    return x == v


def value(v: int | str, params: Mapping[str, Any]) -> int:
    """A catalogue latency, span or ``flops``: an int, or an ``expr.py`` expression over the
    params (a bool as 0 or 1, a dtype param by its name for ``width``)."""
    if isinstance(v, int):
        return v
    env = {k: int(x) if isinstance(x, (bool, int)) else x for k, x in params.items()
           if isinstance(x, (bool, int, str))}  # fmt: skip
    return expr.evaluate(v, env)


def flops(datapath: str, params: Mapping[str, Any], cat: Mapping[str, Any]) -> int:
    """A catalogue datapath's register bits on its params (each left out at its default): its
    ``flops``, or with ``cases`` the first whose ``when`` holds, else its ``default`` (recip's
    divider; the block cost model prices a register as its bits)."""
    full = with_defaults(params, cat[datapath])
    f = cat[datapath]["flops"]
    if isinstance(f, Mapping):
        f = next((c["flops"] for c in f["cases"]
                  if all(k in full and _holds(full[k], v) for k, v in c["when"].items())),
                 f["default"])  # fmt: skip
    return value(f, full)


def check_params(datapath: str, params: Mapping[str, Any], sig: Mapping[str, Any]) -> None:
    """``params`` (``fill``'s) against the datapath's catalogue params ``sig``; a param with a
    ``default`` may be absent."""
    for k, t in sig.items():
        if k not in params and "default" in t:
            continue
        v, what = params[k], f"{datapath}.{k}"
        if t["type"] == "int":
            if type(v) is not int or v < t["min"]:
                raise GenError("gen.params", f"{what}: {v!r} is not an int of at least {t['min']}")
        elif t["type"] == "bool":
            if type(v) is not bool:
                raise GenError("gen.params", f"{what}: {v!r} is not a bool")
        elif t["type"] == "const":  # an integer, or null: unset (SimdLanes' k)
            if v is not None and type(v) is not int:
                raise GenError("gen.params", f"{what}: {v!r} is not an integer or null")
            if v is not None and abs(v) > CONST_EXACT:
                raise GenError("gen.params", f"{what}: {v} reaches Emit as a JSON number, exact "
                               f"within ±2^53 only (Datapaths.const)")  # fmt: skip
        elif t["type"] in ("dtype", "dtypes", "op"):
            vs = v if t["type"] == "dtypes" else [v]
            if not isinstance(vs, list) or not vs or not set(vs) <= set(t["values"]):
                raise GenError("gen.params", f"{what}: {v!r} must be among {list(t['values'])}")
        else:
            raise GenError("gen.params", f"{what}: the catalogue's type {t['type']!r} is unknown")


def check_unit(acc: Description, unit: Unit, cat: Mapping[str, Any]) -> None:
    """One unit against the catalogue; see the module doc."""
    if unit.datapath not in cat:
        raise GenError("gen.catalogue", f"unit {unit.name}: datapath {unit.datapath!r} is not in "
                       f"the catalogue {sorted(cat)}")  # fmt: skip
    held = [b for b, p in unit.ports.items() if p.seed_parts]
    if held:  # SNAX-GVSoC takes a held seed, the Chisel not yet
        raise GenError("gen.hold_seed", f"unit {unit.name}: seed {held[0]} is held (hold_seed), "
                       "which the Chisel does not build yet; unhold_seed for the RTL")  # fmt: skip
    sig = cat[unit.datapath]
    params = fill(acc, unit, sig)
    check_params(unit.datapath, params, sig["params"])
    ports = live(sig["ports"], params)
    used = [p.port for p in unit.ports.values()]
    if sorted(used) != sorted(ports):
        raise GenError("gen.port_map", f"unit {unit.name}: ports onto {used}; {unit.datapath}'s "
                       f"are {list(ports)} here, each once")  # fmt: skip
    for brm, p in unit.ports.items():
        if p.dir != ports[p.port]:
            raise GenError("gen.port_map", f"unit {unit.name}: BRM port {brm} ({p.dir}) onto "
                           f"{p.port} ({ports[p.port]})")  # fmt: skip
    pins = live(sig["pins"], params)
    for s in unit.scalars:
        if s not in pins:
            raise GenError("gen.port_map", f"unit {unit.name}: scalar {s} is no pin of "
                           f"{unit.datapath} here ({list(pins)})")  # fmt: skip
    full = with_defaults(params, sig)
    latency, span = value(sig["latency"], full), value(sig["span"], full)
    if (unit.latency, unit.ii, unit.span) != (latency, 1, span):
        raise GenError("gen.timing", f"unit {unit.name}: latency {unit.latency}, ii {unit.ii}, "
                       f"span {unit.span}; {unit.datapath} here is latency {latency}, ii 1, "
                       f"span {span}")  # fmt: skip


def check_link(acc: Description, link: Link, cat: Mapping[str, Any]) -> None:
    """A link of depth >= 1 against the catalogue's ``LinkBuffer``; a wire is no datapath."""
    if link.depth == 0:
        return
    if "LinkBuffer" not in cat:
        raise GenError("gen.catalogue", f"link {link.name}: no LinkBuffer in the catalogue")
    sig = cat["LinkBuffer"]
    check_params("LinkBuffer", link_params(acc, link, sig), sig["params"])


def check_halo(acc: Description, halo: Halo, cat: Mapping[str, Any]) -> None:
    """A halo link against the catalogue's ``HaloLink``: its taps, and its first tap's lanes
    and dtype."""
    if "HaloLink" not in cat:
        raise GenError("gen.catalogue", f"halo {halo.name}: no HaloLink in the catalogue")
    unit, port = halo.taps[0].split(".", 1)
    end = next(u for g in acc.groups for u in g.units if u.name == unit).ports[port]
    sig = cat["HaloLink"]
    check_params("HaloLink", halo_params(len(halo.taps), end.lanes, end.dtype, sig),
                 sig["params"])  # fmt: skip


def accelerator_spec(design_point: str | Path, root: str | Path | None = None,
                     cat: Mapping[str, Any] | None = None) -> Description:  # fmt: skip
    """The design point's ``accelerator.json`` (accelerator.py), checked against the catalogue; a
    design whose groups share their movers is taken as any other, its movers and port mux
    checked by accelerator.py (``gen.share``) and built by Emit (``<tag>_<set>_port_mux``)."""
    _, _, acc = load_point(design_point, ROOT if root is None else Path(root))
    cat = catalogue() if cat is None else cat
    for g in acc.groups:
        for u in g.units:
            check_unit(acc, u, cat)
        for k in g.links:
            check_link(acc, k, cat)
        for h in g.halos:
            check_halo(acc, h, cat)
    return acc


def write_accelerator(design_point: str | Path, out_dir: str | Path,
                      root: str | Path | None = None) -> Description:  # fmt: skip
    """Write ``accelerator.json`` to ``out_dir``, checked; the same bytes as gen-gvsoc's."""
    acc = accelerator_spec(design_point, root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / ACCELERATOR_JSON).write_text(acc.to_json())
    return acc


# =============================================================================
# The fixtures: vectors.json
# =============================================================================


def counter(unit: Unit, n: int) -> tuple[int, str]:
    """The counter a task of ``n`` firings gives with an always-ready streamer, and the working;
    a sliced input shows its first word the cycle after the first busy cycle takes it."""
    shell = ("The group's BUSY_COUNTER is reset by the accepted start and counts each busy cycle; busy "
             "rises the cycle after the start")  # fmt: skip
    s = 1 if any(p.d_in > 1 for p in unit.ports.values()) else 0
    first = 1 + s
    sliced = (" A sliced input takes its first word in busy cycle 1 and shows it the next, so the "
              "first firing is in busy cycle 2.") if s else ""  # fmt: skip
    if unit.latency == 0:  # lockstep
        every = f"busy cycle from busy cycle {first}" if s else "busy cycle"
        return n + s, (
            f"{shell}. L 0, II 1, inputs always valid and the output always ready: a firing every "
            f"{every}, the {n}th the run's last: {n + s} busy cycles" + (f".{sliced}" if s else "")
        )
    last = (n - 1) * unit.ii + first
    busy = last + unit.latency
    return busy, (
        f"{shell}. L {unit.latency}, II {unit.ii}, inputs always valid and the output always ready: "
        f"firing k (from 0) in busy cycle {first} + {unit.ii} * k, the last ({n - 1}) in {last}, its "
        f"result pushed {unit.latency} later, the run's last cycle (a sum before it leaves while the "
        f"next input is taken): {busy} busy cycles" + (f".{sliced}" if s else "")
    )


def rule_graph(group: Group, forked: list[list[str]] = (),
               holds: Mapping[str, int] | None = None) -> tuple[
        list[dict[str, Any]], list[dict[str, Any]], str | list[str], list[list[tuple[str, int]]],
        list[dict[str, Any]], list[dict[str, Any]]]:  # fmt: skip
    """``group`` as snax_group_rule's GroupRule takes it: per unit its name, L, II, span and
    outer inputs (its ``in`` ports no link or fork link feeds); per link ``{from, to,
    to_input, depth}``, ``to_input`` the fed port's place among its unit's ``in`` ports,
    ``hold`` into a held port; the unit owning the outer output (the one with an
    ``out`` port no link takes), with several chains each in unit order; the forks
    (``forked``, the accelerator's) as ``(unit, outer input)``, and their buffered branches as
    ``{fork, to, to_input, depth}``; the halos as ``{to, input, held}``, the place of the first
    tap among its unit's outer inputs (or ``"link"`` when a link feeds it) and H, its later taps
    no outer inputs. A banked unit adds its ``rows`` and its held inputs' places, ``hold``; a
    unit without a bank with held inputs its H from ``holds`` (by unit, the task's HOLD_BEATS),
    ``hold_beats``, and their places."""
    buffered = {k.to: k.depth for k in group.fork_links}
    taps = {x for h in group.halos for x in h.taps[1:]}  # windows of the first tap's beats
    fed = {link.to for link in group.links} | set(buffered) | taps
    taken = {link.from_ for link in group.links}

    def ins(u: Unit) -> list[str]:
        return [name for name, p in u.ports.items() if p.dir == "in"]

    units = [{"name": u.name, "L": u.latency, "ii": u.ii, "span": u.span,
              "inputs": sum(f"{u.name}.{p}" not in fed for p in ins(u)),
              "d_in": [u.ports[p].d_in for p in ins(u) if f"{u.name}.{p}" not in fed]}
             | rule_bank(u, [p for p in ins(u) if f"{u.name}.{p}" not in fed],
                         (holds or {}).get(u.name, 1))
             for u in group.units]  # fmt: skip
    by_name = {u.name: u for u in group.units}
    links = []
    for link in group.links:
        src = link.from_.split(".", 1)[0]
        dst, port = link.to.split(".", 1)
        links.append({"from": src, "to": dst, "to_input": ins(by_name[dst]).index(port),
                      "depth": link.depth}
                     | ({"hold": True} if by_name[dst].ports[port].hold else {}))  # fmt: skip
    owners = [u.name for u in group.units
              for name, p in u.ports.items() if p.dir == "out" and f"{u.name}.{name}" not in taken]  # fmt: skip
    rule_forks, branches = [], []
    for f in forked:
        mine, bufs = [], [x for x in f if x in buffered]
        for x in f:
            u, port = x.split(".", 1)
            if u in by_name and x not in buffered:
                outer = [q for q in ins(by_name[u]) if f"{u}.{q}" not in fed]
                mine.append((u, outer.index(port)))
        if len(mine) + len(bufs) > 1:
            for x in bufs:
                u, port = x.split(".", 1)
                branches.append({"fork": len(rule_forks), "to": u,
                                 "to_input": ins(by_name[u]).index(port), "depth": buffered[x]})  # fmt: skip
            rule_forks.append(mine)
    owner = owners[0] if len(owners) == 1 else owners
    halos = []
    for h in group.halos:
        u, first = h.taps[0].split(".", 1)
        outer = [q for q in ins(by_name[u]) if f"{u}.{q}" not in fed]
        halos.append({"to": u, "input": "link" if h.taps[0] in fed else outer.index(first),
                      "held": halo_held(len(h.taps), by_name[u].ports[first].lanes)})  # fmt: skip
    return units, links, owner, rule_forks, branches, halos


def rule_bank(u: Unit, outer: list[str], hold: int = 1) -> dict[str, Any]:
    """A unit's ``rows`` (a bank's), ``hold_beats`` (``hold``, a unit's H without a bank)
    and ``hold`` (its held inputs' places among ``outer``) as the group rule takes them;
    nothing for a unit that holds nothing."""
    rows = u.params.get("rows", 1)
    held = [i for i, p in enumerate(outer) if u.ports[p].hold]
    return (({"rows": rows} if rows > 1 else {})
            | ({"hold_beats": hold} if held and rows == 1 else {})
            | ({"hold": held} if held else {}))  # fmt: skip


def group_counter(group: Group, jobs: int | list[int], beats: Mapping[str, int],
                  forked: list[list[str]] = (),
                  holds: Mapping[str, int] | None = None) -> tuple[int, str]:  # fmt: skip
    """The counter of a linked group's task with an always-ready streamer, from the group rule
    (snax-gvsoc's snax_group_rule.py, estimate/cycles.py's ``group_cycles``) stepped with every
    input
    valid and the output ready, and the working: JOBS ``jobs``, each unit's T its JOB_BEATS
    (``beats``, by unit) or its fixed T (``params.T``, else 1). BUSY_COUNTER counts the busy cycles,
    E - s: the rule starts the run in cycle 0. A run that does not end is ``gen.counter``.
    ``holds``, each holding unit's HOLD_BEATS."""
    units, links, owner, forks, branches, halos = rule_graph(group, forked, holds)
    ts = [beats.get(u.name, u.params.get("T", 1)) for u in group.units]
    if 0 in (jobs if isinstance(jobs, list) else [jobs]) or 0 in ts:
        return (
            0,
            "The group's BUSY_COUNTER counts its busy cycles: JOBS or a T 0 is the empty run, none",
        )
    end = group_cycles(units, links, owner, jobs, ts, forks, branches, halos)
    if end is None:
        raise GenError("gen.counter", f"group {group.name}: the rule does not end")
    t = ", ".join(f"{u.name} {x}" for u, x in zip(group.units, ts, strict=True))
    return end, (
        f"The group's BUSY_COUNTER counts its busy cycles. The group rule (snax-gvsoc's "
        f"snax_group_rule.py) stepped with inputs always valid and the output always ready, "
        f"JOBS {jobs}, T {t}: E - s = {end}"
    )


def stream_index(point: Any, streams: Mapping[str, Any], unit: str, port: str,
                 container: str) -> np.ndarray:  # fmt: skip
    """A port's elements as its streamer moves them, (beats, elements a beat): beat t its
    channels' words in channel order, each word its elements from the low one, each the index
    into the container's data.h array, at the addresses the task list's streamer visits (its L1
    layout is data.h's)."""
    s = point.streamers[streamer_name(unit, port)]
    words = [-(-b // s.num_slc) if k == 0 else b for k, b in enumerate(s.spatial_bounds)]
    at = addresses(streams[s.name], words)
    lay = point.memory.layouts[container]["l1"]
    size = 64 // s.num_slc // 8
    return ((at[:, :, None] - lay.base) // size + np.arange(s.num_slc)).reshape(len(at), -1)


def copied_beats(point: Any, streams: Mapping[str, Any], unit: str, port: str, container: str,
                 values: list[int]) -> dict[str, Any]:  # fmt: skip
    """A copied unit's port's beats as its streamer moves them (``stream_index``), the elements
    read from ``values``, the container's data.h array; ``lanes`` the elements a beat,
    ``beats`` its beats."""
    index = stream_index(point, streams, unit, port, container)
    return {"lanes": int(index.shape[1]), "beats": int(index.shape[0]),
            "values": [values[i] for i in index.flatten().tolist()]}  # fmt: skip


def in_stream_order(values: list[int], index: np.ndarray) -> list[int]:
    """``values`` (a data.h array) as a port streams it (``index``, ``stream_index``'s), or
    the array as it is when that is the same, the specs taking it modulo its size."""
    flat = index.flatten().tolist()
    mine = [values[i] for i in flat]
    return values if mine == [values[k % len(values)] for k in range(len(flat))] else mine


def pad_places(real: list[bool], index: np.ndarray) -> list[int]:
    """The places in a port's stream (``index``) that are no element of its container: a pad
    copy's output landing in a tail's padding, which the hardware writes and data.h's golden
    leaves 0."""
    return [k for k, i in enumerate(index.flatten().tolist()) if not real[i]]


def vectors(design_point: str | Path, root: str | Path | None = None) -> dict:
    """``vectors.json``: the data and tasks the Chisel specs drive the wrapper with; see the
    module doc."""
    shown, point, acc = load_point(design_point, ROOT if root is None else Path(root))
    tasks = task_list(point).accel_steps()
    if len(tasks) != 1:
        raise GenError("gen.tasks", f"{len(tasks)} accelerator tasks; vectors.json has one")
    (task,) = tasks
    found = {u: inst for mine in units(point).values() for u, inst in mine.items()}
    (group,) = acc.groups
    linked = len(group.units) > 1
    data = {a.name: a for a in arrays(point)}
    streams = {s.component: s.values for s in task_list(point).steps
               if getattr(s, "type", None) == "streamer"}  # fmt: skip
    ports = []
    for end in [*acc.readers, *acc.outputs]:  # a fork's by its reader's port
        name, port = end.split(".", 1)
        inst, node = found[name], instance_nodes(point.graph)[name]
        values = task.values[name] if linked else task.values
        (p,) = (x for x in inst.ports if x.name == port)
        c = (node.inputs if p.direction == "in" else node.outputs)[p.name].data
        array = c_name(c) if p.direction == "in" else f"{c_name(c)}_golden"
        rate = 1 if p.rate == 1 else values[p.rate]
        beats, rows = values["n"] // rate, bank_rows(inst)
        if rows > 1:  # NB (D191): a bank gives ROWS results a job and, seeded, takes
            # ROWS seed beats; its held input, a pop a row
            held = next(u for u in group.units if u.name == name).ports[port].hold
            per_row = p.direction == "out" or p.name == SEED
            beats = beats * rows if per_row else beats // rows if held else beats
        elif "hold" in values and next(u for u in group.units if u.name == name).ports[port].hold:
            beats //= values["hold"]  # NB (D227): a held input, a pop every H firings
        unit = next(u for u in group.units if u.name == name)
        index = stream_index(point, streams, name, p.name, c)
        pads = pad_places(real(data[array]), index) if p.direction == "out" else []
        if unit.copies:  # NB (D217): the streamer's beats, by its addresses
            ports.append(
                {
                    "port": p.name,
                    "array": array,
                    **copied_beats(point, streams, name, p.name, c, data[array].values),
                    **({"pads": pads} if pads else {}),
                }
            )
            continue
        ports.append({"port": p.name, "array": array,
                      "lanes": stream_lanes(point.graph, node, inst, p.name), "beats": beats,
                      "values": in_stream_order(list(data[array].values), index),
                      **({"pads": pads} if pads else {})})  # fmt: skip
    if linked:
        chains = group.chains()
        writes = job_writes(found, task.values, acc.fixed_folds, chains)
        # several chains, or a name two units have: a unit's CSR by unit, as the program names
        # it (MAC_JOB_BEATS)
        names = [k for _, k, _ in writes]
        csrs = {(k if k.startswith("JOBS") or (len(chains) == 1 and names.count(k) == 1)
                 else f"{u.upper()}_{k}"): v for u, k, v in writes}  # fmt: skip
        n = task.values[group.units[0].name]["n"]
        beats = {u: v for u, k, v in writes if k == "JOB_BEATS"}
        holds = {u: v for u, k, v in writes if k == "HOLD_BEATS"}
        jobs = [v for _, k, v in writes if k.startswith("JOBS")]
        value, working = group_counter(group, jobs[0] if len(jobs) == 1 else jobs, beats,
                                       acc.forks, holds)  # fmt: skip
    else:
        csrs = job_values(found[task.component], task.values)
        n = task.values["n"]
        value, working = counter(group.units[0], n)
    return {
        "design_point": shown,
        "ports": ports,
        "tasks": [{"name": task.task_name, "csrs": csrs, "firings": n, "counter": value,
                   "working": working}],
    }  # fmt: skip


def write_fixture(design_point: str | Path, out_dir: str | Path,
                  root: str | Path | None = None) -> list[str]:  # fmt: skip
    """A fixture of hw/chisel's specs in ``out_dir``: ``vectors.json`` for a design of one
    accelerator task, nothing for several; the files written."""
    out = Path(out_dir)
    _, point, _ = load_point(design_point, ROOT if root is None else Path(root))
    if len(task_list(point).accel_steps()) != 1:
        return []
    out.mkdir(parents=True, exist_ok=True)
    (out / VECTORS_JSON).write_text(to_json(vectors(design_point, root)))
    return [VECTORS_JSON]


# =============================================================================
# The command line
# =============================================================================

CHISEL = ROOT / "hw" / "chisel"
EMITTED_JSON = "emitted.json"


def classpath_env() -> str:
    """What decides the classpath's jar paths in this environment: the Coursier cache directory
    (``COURSIER_CACHE``, else ``$XDG_CACHE_HOME/coursier``, else ``~/.cache/coursier``) and the
    ``java`` that runs Emit, its real path; snax-forge's image and the host differ in both."""
    coursier = os.environ.get("COURSIER_CACHE") or str(
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "coursier"
    )
    java = shutil.which("java")
    return f"coursier={coursier}\njava={os.path.realpath(java) if java else 'java'}\n"


def classpath_file(env: str | None = None) -> Path:
    """This environment's cached classpath, ``hw/chisel/target/emit-classpath-<hash>.txt``, the
    hash 8 hex digits of ``classpath_env()``, so the image's and the host's never overwrite each
    other (an old ``emit-classpath.txt`` is ignored)."""
    h = hashlib.sha256((classpath_env() if env is None else env).encode()).hexdigest()[:8]
    return CHISEL / "target" / f"emit-classpath-{h}.txt"


def _there(entry: str) -> bool:
    """A classpath entry exists and can be checked; one that cannot (another environment's
    ``/root/...``: a PermissionError, not readable, not there) counts as gone."""
    try:
        return Path(entry).exists()
    except OSError:
        return False


def _newest_source() -> float:
    """The newest mtime of ``build.sbt`` and the files under ``hw/chisel/src/main/``."""
    files = [
        CHISEL / "build.sbt",
        *(f for f in (CHISEL / "src" / "main").rglob("*") if f.is_file()),
    ]
    return max(f.stat().st_mtime for f in files)


def emit_classpath(refresh: bool = False) -> str:
    """hw/chisel's runtime classpath, from this environment's ``classpath_file()`` unless
    ``refresh``, the file is missing, a source is newer than it or an entry is gone (``_there``);
    else compiled and exported by sbt and written there. sbt's output is shown
    only when it fails."""
    cached = classpath_file()
    if not refresh and cached.is_file() and cached.stat().st_mtime >= _newest_source():
        cp = cached.read_text().strip()
        if cp and all(_there(p) for p in cp.split(":")):  # a cleared jar cache: refresh
            return cp
    cmd = ["sbt", "-batch", "compile", "export Runtime/fullClasspath"]
    done = subprocess.run(cmd, cwd=CHISEL, capture_output=True, text=True, check=False)
    found = [x.strip() for x in done.stdout.splitlines() if ".jar" in x and not x.startswith("[")]
    if done.returncode != 0 or not found:
        sys.stderr.write(done.stdout[-4000:] + done.stderr[-4000:])
        raise GenError("gen.elaborate", f"sbt compile in {CHISEL} failed (exit {done.returncode})")
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(found[-1] + "\n")
    return found[-1]


def elaborate_all(pairs: list[tuple[Path, Path]]) -> list[list[Path]]:
    """``Emit --spec`` on each ``(spec_json, out_dir)`` (an ``accelerator.json`` into ``sv/`` and
    ``emitted.json``), in one java call on the cached classpath; per pair the files
    ``emitted.json`` lists, each checked to exist (firtool's failures do not always reach the
    exit status), and the listing."""
    args = [
        a
        for spec, out in pairs
        for a in ("--spec", str(spec.resolve()), "--out", str(out.resolve()))
    ]
    cmd = ["java", "-cp", emit_classpath(), "snax.forge.Emit", *args]
    done = subprocess.run(cmd, cwd=CHISEL, check=False)
    return [listed(out, f"Emit --spec {spec}", done.returncode) for spec, out in pairs]


def listed(out: Path, what: str, code: int) -> list[Path]:
    """The files ``out/emitted.json`` lists, each checked to exist (firtool's failures do not
    always reach the exit status), and the listing; ``gen.elaborate`` naming ``what`` when the
    call (exit ``code``) failed or a file is missing."""
    listing = out / EMITTED_JSON
    if code != 0 or not listing.is_file():
        raise GenError("gen.elaborate", f"{what} failed (exit {code})")
    files = [out / f for f in json.loads(listing.read_text())["files"]]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise GenError("gen.elaborate", f"{listing} lists files that were not written: {missing}")
    return [*files, listing]


def warm_emit() -> None:
    """Emit ready for parallel calls: its classpath (``emit_classpath``), and firtool, which
    Chisel extracts into a shared cache on its first use and which two first uses at once fail
    on: one small elaboration (a parked catalogue block) into a scratch folder."""
    cp = emit_classpath()
    with tempfile.TemporaryDirectory() as scratch:
        cmd = ["java", "-cp", cp, "snax.forge.Emit", "--out", scratch, "FifoSlicer"]
        subprocess.run(cmd, cwd=CHISEL, check=False, capture_output=True)


def elaborate(spec_json: Path, out_dir: Path) -> list[Path]:
    """``elaborate_all`` on one ``accelerator.json``."""
    return elaborate_all([(spec_json, out_dir)])[0]


def main(argv: list[str] | None = None) -> int:
    """``python -m snax_forge.gen.rtl DESIGN_POINT [OUT_DIR] [--fixture DIR]`` (pixi
    ``gen-rtl``): ``accelerator.json`` into ``OUT_DIR`` (default ``out/rtl/<design>/``), then the
    accelerator through ``Emit --spec`` into its ``sv/`` with ``emitted.json``; with
    ``--fixture``, a fixture of hw/chisel's specs (its ``vectors.json``) into ``DIR`` instead
    (``write_fixture``, no elaboration). The flow does not call it. Exit 0 when written, 1 when
    refused."""
    ap = argparse.ArgumentParser(prog="python -m snax_forge.gen.rtl")
    ap.add_argument("design_point", type=Path, help="a design_point.json (the design step's)")
    ap.add_argument("out_dir", type=Path, nargs="?", help="output directory (out/rtl/<design>)")
    ap.add_argument("--fixture", type=Path, help="write a fixture of the Chisel specs here")
    args = ap.parse_args(argv)

    def write() -> int:
        if args.fixture is not None:
            for f in write_fixture(args.design_point, args.fixture):
                print(f"wrote {cwd_relative(args.fixture / f)}")
            return 0
        out = out_dir(args.out_dir, OUT, args.design_point)
        acc = write_accelerator(args.design_point, out)
        datapaths = ", ".join(u.datapath for g in acc.groups for u in g.units)
        print(f"wrote {cwd_relative(out / ACCELERATOR_JSON)}: {acc.tag}_shell_wrapper, {datapaths}")
        for f in elaborate(out / ACCELERATOR_JSON, out):
            print(f"wrote {cwd_relative(f)}")
        return 0

    return cli(write)


if __name__ == "__main__":
    sys.exit(main())
