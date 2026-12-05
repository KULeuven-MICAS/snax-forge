"""The register bits of a group's control unit, from its description alone.

``ctrl_registers(units, links, owner, fixed, job_width)`` lists the registers of
``<tag>_<group>_ctrl`` that firtool keeps by their ``suggestName`` (``declared=True``: every one
``GroupRule.scala`` and ``GroupCtrl.scala`` declare), and ``ctrl_bits`` sums them (CONTRACTS,
"Estimate"). The description is the one ``cycles.py``'s ``group_cycles`` steps; ``fixed`` gives
per unit its T when fixed at design time, None when a JOB_BEATS CSR sets it. A count of T is
⌈log₂ T⌉ bits for a fixed T, ``job_width`` for one from a JOB_BEATS. Per group ``busy`` and
``done``; per unit its job-beats counters, ``jobs_counter`` (none when the unit borrows),
``row`` (a bank's), ``hold_count`` (a holding unit's without a bank, ``job_width``), ``gap`` (at II > 1), ``v`` (max(L, 1) bits, dropped at L 0) and ``lane`` (at span > 1); per link
``occupancy`` and two slots (dropped for a wire and a depth-1 buffer), and per fork link the
same, ``<fork's first unit>_<to>_fork_*``; per halo its unit's ``halo_fill`` (⌈log₂(H + 1)⌉) and
its source's count in the unit's own digits, ``halo_*`` (a unit feeding a halo over a wire does
not borrow). ``accelerator_registers``
reads each group's description from an ``accelerator.json``, and ``registers_json`` gives the
text of ``ctrl_registers.json``, which ``util/ctrl_regs.py --json`` writes beside the RTL
fixtures and hw/chisel's ``CtrlRegistersSpec`` compares with the emitted RTL.
``packer_bits`` gives a packed output's ``FifoPacker`` registers, ``slicer_bits`` a sliced
input's ``FifoSlicer``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any


def _log2_ceil(x: int) -> int:
    """Chisel's ``log2Ceil``: 0 for 1, else ⌈log₂ x⌉."""
    return max(x - 1, 0).bit_length()


def packer_bits(d_out: int, lanes: int, dtype: str) -> int:
    """A ``FifoPacker``'s register bits: d_out - 1 held pushes of ``lanes`` lanes of ``dtype``
    and its slice count, ⌈log₂ d_out⌉ bits."""
    width = int(dtype.lstrip("uint") or 0)
    return (d_out - 1) * lanes * width + _log2_ceil(d_out)


def slicer_bits(d_in: int) -> int:
    """A ``FifoSlicer``'s register bits at one word in: the held word, its pop count,
    ⌈log₂ d_in⌉ bits, and its full flag."""
    return 64 + _log2_ceil(d_in) + 1


def ctrl_registers(units: Sequence[Mapping[str, Any]], links: Sequence[Mapping[str, Any]],
                   owner: str, fixed: Mapping[str, int | None],
                   job_width: int, declared: bool = False,
                   fork_links: Sequence[Mapping[str, Any]] = (),
                   halos: Sequence[Mapping[str, Any]] = ()) -> list[tuple[str, int]]:  # fmt: skip
    """The registers of the group's control unit firtool keeps with their bits, in the module
    doc's order; ``declared`` every one the description declares, the dropped ones too;
    ``fork_links`` each ``{from, to, depth}``, its fork's first unit and its consumer; ``halos``
    each ``{to, input, held}`` (``input`` ``"link"`` when its in-edge feeds it)."""
    succ = {e["from"]: e["to"] for e in links}

    def after(k: str) -> list[str]:
        out = []
        while k in succ:
            k = succ[k]
            out.append(k)
        return out

    def count(t: int | None) -> int:
        return job_width if t is None else _log2_ceil(t)

    by_name = {u["name"]: u for u in units}
    halo_of = {h["to"]: h for h in halos}
    regs = [("busy", 1)]
    for u in units:
        k, t = u["name"], fixed[u["name"]]
        # NB (D211): a wire into a halo is taken on the halo's load, not its unit's firing
        borrows = u["L"] == 0 and any(
            e["from"] == k
            and e["depth"] == 0
            and not (e["to"] in halo_of and halo_of[e["to"]]["input"] == "link")
            for e in links
        )
        if t != 1:
            regs.append((f"{k}_job_beats_counter", count(t)))
        if u.get("rows", 1) > 1:  # a bank's row, the beat mod ROWS
            regs.append((f"{k}_row", _log2_ceil(u["rows"])))
        if u.get("hold_beats"):  # NB (D225): its firings mod HOLD_BEATS, a counter of its own
            regs.append((f"{k}_hold_count", job_width))
        if not borrows:
            regs += [(f"{k}_{j}_job_beats_counter", count(fixed[j])) for j in after(k)
                     if fixed[j] != 1]  # fmt: skip
            regs.append((f"{k}_jobs_counter", job_width))
        if u["ii"] > 1:
            regs.append((f"{k}_gap", _log2_ceil(u["ii"] + 1)))
        if u["L"] or declared:
            regs.append((f"{k}_v", max(u["L"], 1)))
        if u["span"] > 1:
            regs.append((f"{k}_lane", _log2_ceil(u["span"])))
        if k in halo_of:  # its fill count, then its source's pops in the unit's own digits
            regs.append((f"{k}_halo_fill", _log2_ceil(halo_of[k]["held"] + 1)))
            if t != 1:
                regs.append((f"{k}_halo_job_beats_counter", count(t)))
            regs += [(f"{k}_halo_{j}_job_beats_counter", count(fixed[j])) for j in after(k)
                     if fixed[j] != 1]  # fmt: skip
            regs.append((f"{k}_halo_jobs_counter", job_width))
    for e in links:
        name = f"{by_name[e['from']]['name']}_{by_name[e['to']]['name']}"
        regs.append((f"{name}_occupancy", _log2_ceil(e["depth"] + 1)))
        if e["depth"] > 1 or declared:
            regs += [(f"{name}_{s}", _log2_ceil(max(e["depth"], 2))) for s in ("wslot", "rslot")]
    for e in fork_links:  # NB (D196): a fork link's ring, as a link's
        name = f"{e['from']}_{e['to']}_fork"
        regs.append((f"{name}_occupancy", _log2_ceil(e["depth"] + 1)))
        if e["depth"] > 1 or declared:
            regs += [(f"{name}_{s}", _log2_ceil(max(e["depth"], 2))) for s in ("wslot", "rslot")]
    regs.append(("done", 1))
    return [(n, b) for n, b in regs if b]


def ctrl_bits(units: Sequence[Mapping[str, Any]], links: Sequence[Mapping[str, Any]], owner: str,
              fixed: Mapping[str, int | None], job_width: int,
              fork_links: Sequence[Mapping[str, Any]] = (),
              halos: Sequence[Mapping[str, Any]] = ()) -> int:  # fmt: skip
    """The register bits of the group's control unit firtool keeps (``ctrl_registers``
    summed)."""
    return sum(b for _, b in ctrl_registers(units, links, owner, fixed, job_width,
                                            fork_links=fork_links, halos=halos))  # fmt: skip


# =============================================================================
# Against the emitted RTL (hw/chisel's CtrlRegistersSpec)
# =============================================================================


def accelerator_registers(accelerator: Mapping[str, Any]) -> dict[str, list[tuple[str, int]]]:
    """Per group of an ``accelerator.json``, its control unit ``<tag>_<group>_ctrl`` and
    ``ctrl_registers`` on the group as the RTL reads it (hw/chisel's ``AccCtrl.desc``): each
    unit's timing, its T None with a JOB_BEATS CSR, else its ``params.T`` (1 without one), the
    links by unit, and ``job_width`` the JOBS CSR's width (the first chain's)."""
    out = {}
    for acc in accelerator["accelerators"]:
        for g in acc["groups"]:
            units = [{"name": u["name"], "L": u["timing"]["latency"], "ii": u["timing"]["ii"],
                      "span": u["timing"]["span"], "rows": u["params"].get("rows", 1)}
                     | ({"hold_beats": True} if any(c["name"] == "HOLD_BEATS" for c in u["csrs"])
                        else {})
                     for u in g["units"]]  # fmt: skip
            links = [{"from": e["from"].split(".")[0], "to": e["to"].split(".")[0],
                      "depth": e["depth"]} for e in g["links"]]  # fmt: skip
            fixed = {u["name"]: None if any(c["name"] == "JOB_BEATS" for c in u["csrs"])
                     else u.get("params", {}).get("T", 1) for u in g["units"]}  # fmt: skip
            owner = next(u["name"] for u in units if u["name"] not in {e["from"] for e in links})
            job_width = next(c["width"] for c in g["csrs"] if c["name"].startswith("JOBS"))
            forks = [x for x in acc["inputs"] if isinstance(x, list)]
            fork_links = [{"from": next(f[0] for f in forks if e["to"] in f).split(".")[0],
                           "to": e["to"].split(".")[0], "depth": e["depth"]}
                          for e in g.get("fork_links", [])]  # fmt: skip
            linked = {e["to"] for e in g["links"]}
            halos = [{"to": h["taps"][0].split(".")[0], "held": -(-(len(h["taps"]) - 1) // next(
                u["ports"][h["taps"][0].split(".")[1]]["lanes"] for u in g["units"]
                if u["name"] == h["taps"][0].split(".")[0])),
                      "input": "link" if h["taps"][0] in linked else 0}
                     for h in g.get("halos", [])]  # fmt: skip
            regs = ctrl_registers(units, links, owner, fixed, job_width, fork_links=fork_links,
                                  halos=halos)  # fmt: skip
            out[f"{accelerator['tag']}_{g['name']}_ctrl"] = regs
    return out


def registers_json(registers: Mapping[str, Mapping[str, Sequence[tuple[str, int]]]]) -> str:
    """Per fixture its ``accelerator_registers``, as ``ctrl_registers.json``'s text: a control
    unit per line, its registers as ``[name, bits]`` pairs in ``ctrl_registers``' order."""
    lines = ["{"]
    for i, (fixture, units) in enumerate(registers.items()):
        lines.append(f"  {json.dumps(fixture)}: {{")
        for j, (module, regs) in enumerate(units.items()):
            comma = "," if j < len(units) - 1 else ""
            lines.append(f"    {json.dumps(module)}: {json.dumps([list(r) for r in regs])}{comma}")
        lines.append("  }" + ("," if i < len(registers) - 1 else ""))
    return "\n".join([*lines, "}"]) + "\n"
