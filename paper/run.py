"""The paper's data: a set of design points through the tool, into one CSV.

    pixi run paper SET [--run] [-j N] [--only ID ...]

``SET`` names ``paper/<set>.json``: a platform, ``--set``s for every point, and the points, each
a recipe with its own ``--set``s and the labels the figures use. Every point gets the design
step and the ideal estimate in this process (its cycles, and area and energy by part,
CONTRACTS "Estimate" and "Cost model"). With ``--run`` each point also runs through ``pixi run
flow --energy`` (``-j`` at once, into ``out/paper/<set>/<id>/``), adding the run's program window
in the quiet build (``cycles``; the default build's ``default_cycles`` beside) and its dynamic
energy by part (CONTRACTS, "Profile and trace"). The rows go to ``paper/data/<set>.csv``
in the set's order (with ``--only``, those points' rows replaced in the file as it is); a point
that fails keeps its row with the reason in ``status``, and the exit code is 1 if a point of
this call failed. Without ``--run`` a row keeps its run columns from the file while its recipe
and sets are unchanged. The background lines (the leakage of the design, the core and the rest,
and the idle floor) are taken over the program window, the run's ``cycles``, at the platform's
clock with its factors (``clock_ns``); ``total_nj`` is the whole cluster's, the dynamic
energy by ``k_dyn_design`` and the background lines, and ``static_total_nj`` the estimate's.
``run_cycles``, ``run_dynamic_nj`` and ``run_total_nj`` are the same over the run side alone, the
configuration and run windows (D235), what the paper's workload figures count; ``run_cycles``
leaves out ``run_hidden_cycles``, the configuration the default build writes while the run
before it goes. ``--reuse`` reads a point's finished run in ``out/paper/<set>/<id>/`` again
instead of running it, for a change in how a run is counted.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snax_forge.design import DesignError, DesignPoint, load, run_checks
from snax_forge.design.check import xbar_by_accelerator, xbar_inputs
from snax_forge.dfg import DfgError
from snax_forge.dfg.import_sdfg import import_kernel
from snax_forge.estimate import estimate
from snax_forge.estimate.cost import FIXED, PARTS
from snax_forge.flow.__main__ import setting
from snax_forge.flow.energy import BACKGROUND, EnergyRun, background_of
from snax_forge.flow.run import split_sets
from snax_forge.sandbox import Recipe, SandboxError, apply_recipe

PAPER = ROOT / "paper"
OUT = ROOT / "out" / "paper"
LABELS = ("set", "id", "kernel", "branch", "label", "row", "layout", "W", "banks", "schedule",
          "recipe", "sets")  # fmt: skip
STATIC = ("est_cycles", "est_accelerator_cycles", "est_copy_cycles", "est_bank_bound", "xbar_inputs",
          "xbar_groups",
          *(f"static_{p}_nj" for p in PARTS), "static_nj", "clock_ns", "k_dyn_design",
          *(f"area_{p}_um2" for p in (*PARTS, *FIXED)), "area_um2", "area_design_um2",
          "leak_uw", *(f"leak_{p}_uw" for p in (*PARTS, *FIXED)), "static_leak_nj",
          "static_fixed_leak_nj", "static_idle_nj", "static_total_nj")  # fmt: skip
RUN = ("cycles", "default_cycles", *(f"dynamic_{p}_nj" for p in PARTS), "dynamic_nj",
       *(f"{b}_nj" for b in BACKGROUND), "total_nj", "run_cycles", "run_dynamic_nj",
       "run_total_nj", "run_hidden_cycles", "passed")  # fmt: skip
COLUMNS = (*LABELS, *STATIC, *RUN, "status")


@dataclass
class Point:
    """One point of a set: its labels, its recipe and every ``--set`` (the set's, then its
    own)."""

    set: str
    id: str
    recipe: Path
    sets: list[str]
    labels: dict[str, Any] = field(default_factory=dict)
    check: bool | str = True  # the sandbox's step checks (a set's "check": "last" or false)


def load_set(name: str) -> tuple[Path, list[Point]]:
    """``paper/<name>.json``: its platform and points."""
    d = json.loads((PAPER / f"{name}.json").read_text())
    common = list(d.get("sets", []))
    points = []
    for p in d["points"]:
        labels = {k: v for k, v in p.items() if k not in ("id", "recipe", "sets")}
        points.append(Point(d["name"], p["id"], ROOT / p["recipe"], common + list(p["sets"]),
                            labels, d.get("check", True)))  # fmt: skip
    ids = [p.id for p in points]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"paper/{name}.json: an id is used twice")
    return ROOT / d["platform"], points


def static_row(point: Point, platform: Path) -> dict[str, Any]:
    """The design point's ideal estimate: cycles, and area and energy by part."""
    by = split_sets([setting(s) for s in point.sets])
    recipe = Recipe.load(point.recipe).with_params(dict(by["recipe"]))
    graph = import_kernel(recipe.kernel, recipe.dtypes, recipe.types)
    last = apply_recipe(recipe, graph, check=point.check)[-1].graph
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bound.snaxdfg"
        last.save(path)
        design = load(path, platform, by["platform"], None, by["memory"], by["design"])
        problems = run_checks(design)
        if problems:
            raise DesignError(problems, f"{point.id}: design check")
        dp = DesignPoint.of(design, recipe.name)
        counted = xbar_inputs(design)
        per = xbar_by_accelerator(design) or {}
    found = estimate(dp.graph, dp.platform, schedule=dp.schedule)
    est, cost = found.to_dict(), found.to_dict()["cost"]
    clock = cost["clock"]
    row = {"est_cycles": est["total_cycles"], "est_accelerator_cycles": est["accelerator_cycles"],
           "est_copy_cycles": est["copy_cycles"], "static_nj": cost["dynamic"],
           "clock_ns": clock["ns"], "k_dyn_design": clock["k"]["dyn_design"],
           "static_fixed_leak_nj": cost["leakage"]["fixed_energy"],
           "static_idle_nj": cost["idle"] * clock["k"]["dyn_fixed"],
           "static_total_nj": cost["energy"],
           "est_bank_bound": max((g["bank_bound"] or 0 for g in est["groups"]), default=0),
           "area_um2": cost["area"], "area_design_um2": cost["area_design"],
           "leak_uw": cost["leakage"]["power"], "static_leak_nj": cost["leakage"]["energy"],
           "xbar_inputs": sum(counted) if counted else 0,
           "xbar_groups": " ".join(f"{a}:{n}" for a, n in per.items()),
           "_background": background_of(found)}  # fmt: skip
    for p in PARTS:
        row[f"static_{p}_nj"] = cost["parts"][p]["energy"]
        row[f"area_{p}_um2"] = cost["parts"][p]["area"]
        row[f"leak_{p}_uw"] = cost["parts"][p]["leak"]
    for p in FIXED:
        row[f"area_{p}_um2"] = cost["fixed"][p]["area"]
        row[f"leak_{p}_uw"] = cost["fixed"][p]["leak"]
    return row


def run_row(point: Point, platform: Path, reuse: bool = False) -> dict[str, Any]:
    """The flow with ``--energy``: the window and the dynamic energy by part; with ``reuse`` a
    finished run in the point's folder is read again instead."""
    out = OUT / point.set / point.id
    if (
        reuse
        and (out / "energy" / "energy.json").is_file()
        and (out / "run" / "profile.json").is_file()
    ):
        return counted(out)
    cmd = [sys.executable, "-m", "snax_forge.flow", str(point.recipe), "--platform",
           str(platform), "--name", point.id, "--out", str(out), "--energy"]  # fmt: skip
    for s in point.sets:
        cmd += ["--set", s]
    if point.check is not True:  # "last" or false: the flow's goldens check the last graph
        cmd += ["--check", "last"]
    done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    if done.returncode:
        return {
            "passed": False,
            "status": f"flow failed: {failure(done.stdout, done.stderr)[:200]}",
        }
    return counted(out)


def counted(out: Path) -> dict[str, Any]:
    """A finished run's row: its program window, its run side and their dynamic energy."""
    profile = json.loads((out / "run" / "profile.json").read_text())
    energy = EnergyRun.from_dict(json.loads((out / "energy" / "energy.json").read_text()))
    # NB (D224): the quiet build's program windows, as the gate level counts them; the default
    # build's cycles (DMA overlapping compute) beside
    row = {"cycles": energy.program_cycles, "default_cycles": profile["total_cycles"],
           "passed": True, "dynamic_nj": sum(energy.program[p] for p in PARTS)}  # fmt: skip
    for p in PARTS:
        row[f"dynamic_{p}_nj"] = energy.program[p]
    if energy.run_side is not None:  # NB (D235): the configuration and run windows alone
        row |= {"run_cycles": energy.run_side_cycles,
                "run_dynamic_nj": sum(energy.run_side[p] for p in PARTS),
                "run_hidden_cycles": energy.hidden_config}  # fmt: skip
    return row


def failure(stdout: str, stderr: str) -> str:
    """The line that says why the flow failed, not its last (a note can come after): the
    check's line of a run that failed it, else the ``FAILED`` or first design problem on stderr,
    else stderr's last line."""
    for line in stdout.splitlines():
        if line.strip().startswith("check") and "FAILED" in line:
            return line.strip()
    for line in stderr.splitlines():
        if line.startswith(("FAILED ", "[")):
            return line.strip()
    lines = (stderr or stdout).strip().splitlines()
    return lines[-1] if lines else "no output"


def row_of(point: Point, platform: Path, run: bool, reuse: bool = False) -> dict[str, Any]:
    """One CSV row; a failing stage is the row's ``status``, never an exception."""
    row: dict[str, Any] = {"set": point.set, "id": point.id, "recipe":
                           str(point.recipe.relative_to(ROOT)), "sets": " ".join(point.sets)}  # fmt: skip
    row |= {k: v for k, v in point.labels.items() if k in LABELS}
    try:
        row |= static_row(point, platform)
        row["status"] = "ok"
    except DesignError as e:
        row["status"] = "refused: " + "; ".join(str(p).splitlines()[0] for p in e.problems)[:300]
        return row
    except (DfgError, SandboxError, OSError, ValueError) as e:
        row["status"] = f"refused: {str(e).splitlines()[0][:300]}"
        return row
    if run:
        row |= run_row(point, platform, reuse)
        row.setdefault("status", "ok")
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """The rows, numbers rounded so a rerun with the same numbers gives the same file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pixi run paper")
    ap.add_argument("set", help="a point set: paper/<set>.json")
    ap.add_argument("--run", action="store_true", help="also run each point on SNAX-GVSoC")
    ap.add_argument("-j", type=int, default=4, help="flows at a time with --run (default 4)")
    ap.add_argument("--only", nargs="+", metavar="ID", help="these points only")
    ap.add_argument(
        "--reuse",
        action="store_true",
        help="with --run, read a point's finished run in out/paper again instead",
    )
    args = ap.parse_args(argv)
    platform, points = load_set(args.set)
    if args.only:
        unknown = set(args.only) - {p.id for p in points}
        if unknown:
            ap.error(f"no such point in paper/{args.set}.json: {', '.join(sorted(unknown))}")
        points = [p for p in points if p.id in args.only]
    with ThreadPoolExecutor(max_workers=args.j if args.run else 1) as pool:
        rows = list(pool.map(lambda p: row_of(p, platform, args.run, args.reuse), points))
    failed = sum(r.get("status") != "ok" for r in rows)
    out = PAPER / "data" / f"{args.set}.csv"
    old = list(csv.DictReader(out.open())) if out.is_file() else []
    if not args.run:  # a row's run columns stay while its recipe and sets are the same
        was = {r["id"]: r for r in old}
        for r in rows:
            o = was.get(r["id"])
            if o and (o["recipe"], o["sets"]) == (r["recipe"], r["sets"]) and r["status"] == "ok":
                r |= {k: o[k] for k in RUN if o.get(k, "") != ""}
                if o["status"].startswith("flow failed"):  # the run's failure stays too
                    r["status"] = o["status"]
    if args.only and old:  # the other points' rows stay as they were
        new = {r["id"]: r for r in rows}
        rows = [new.pop(r["id"], r) for r in old] + list(new.values())
    for r in rows:  # the background over the program window, the cycles the row counts
        b = r.get("_background")
        if b is not None and r.get("cycles", "") != "":
            r |= {f"{k}_nj": v for k, v in b.over(int(r["cycles"])).items()}
            if r.get("dynamic_nj", "") != "":
                r["total_nj"] = (float(r["dynamic_nj"]) * b.k["dyn_design"]
                                 + sum(r[f"{k}_nj"] for k in BACKGROUND))  # fmt: skip
            if r.get("run_dynamic_nj", "") != "":  # the whole cluster over the run side
                r["run_total_nj"] = (float(r["run_dynamic_nj"]) * b.k["dyn_design"]
                                     + sum(b.over(int(r["run_cycles"])).values()))  # fmt: skip
    write_csv(out, rows)
    bad = [r for r in rows if r.get("status") != "ok"]
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"{shown}: {len(rows)} points, {len(bad)} not ok")
    for r in bad:
        print(f"  {r['id']}: {r['status']}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
