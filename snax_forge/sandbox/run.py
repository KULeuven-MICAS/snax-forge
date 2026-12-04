"""Running a recipe: every step applied, written and checked.

``apply_recipe(recipe, graph)`` binds the recipe's symbols in the input graph (step 0,
``input``), then applies the steps in order. After every step (``checked_step``) the reference
executor runs the new graph and the input graph on the same seeded inputs (``random_inputs``,
random integers of each container's dtype and shape), and every non-transient container must
come out equal, else a ``StepError`` stops the recipe there. A step that fixes an input
(``bake_scalar``) is checked against the graph before it with that input at the value, which
the later steps keep. That the input graph computes what the kernel does is ``pixi run
check-dfg``'s check.

The result is one ``Result`` per step; ``write_steps`` writes them as
``<i>_<transform>.snaxdfg`` with the recipe as ``recipe.json``, each step loadable on its own.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from snax_forge import expr
from snax_forge.dfg import DfgError, Graph, execute
from snax_forge.dfg.execute import bind_symbols
from snax_forge.expr import ExprError

from .recipe import Recipe, SandboxError
from .transforms import TRANSFORMS


@dataclass
class Result:
    index: int
    transform: str
    graph: Graph

    @property
    def file_name(self) -> str:
        return f"{self.index}_{self.transform}.snaxdfg"


def bind_recipe_symbols(recipe: Recipe, g: Graph) -> Graph:
    """``g`` with the recipe's symbol values; a symbol already bound must agree."""
    values = recipe.bound_symbols()
    unknown = sorted(set(values) - set(g.symbols))
    if unknown:
        raise SandboxError(f"{recipe.name}: the graph has no symbol {unknown[0]!r}")
    symbols = dict(g.symbols)
    for s, v in values.items():
        if symbols[s] is not None and symbols[s] != v:
            raise SandboxError(f"{recipe.name}: {s} is bound to {symbols[s]} already, not {v}")
        symbols[s] = v
    d = g.to_dict()
    d["symbols"] = symbols
    return Graph.from_dict(d)


def step_params(recipe: Recipe, index: int) -> tuple[str, dict[str, Any]]:
    """A step's transform and its params, int params evaluated over the recipe params."""
    step = recipe.steps[index]
    what = f"{recipe.name} step {index + 1} ({step.transform})"
    if step.transform not in TRANSFORMS:
        raise SandboxError(f"{what}: unknown transform (registered: {sorted(TRANSFORMS)})")
    spec = TRANSFORMS[step.transform]
    params = {
        k: recipe.value(v, f"{what}.params.{k}") if k in spec.ints else v
        for k, v in step.params.items()
    }
    if step.transform == "apply_recipe" and isinstance(params.get("params"), dict):
        # a sub-recipe's params: ints, or expressions over this recipe's params (blocks.py)
        params["params"] = {k: recipe.value(v, f"{what}.params.params.{k}")
                            for k, v in params["params"].items()}  # fmt: skip
    if step.transform == "bind" and isinstance(params.get("params"), dict):
        # a BRM param over this recipe's params (a bank's rows R); a str param stays as given
        params["params"] = {
            k: recipe.value(v, f"{what}.params.params.{k}") if _over_params(recipe, v) else v
            for k, v in params["params"].items()
        }
    if spec.params is not None:  # params a signature cannot name (interchange_map's with)
        if set(params) != set(spec.params):
            raise SandboxError(f"{what}: takes {list(spec.params)}, got {sorted(params)}")
        return step.transform, params
    try:
        inspect.signature(spec.fn).bind(None, **params)
    except TypeError as e:
        raise SandboxError(f"{what}: {e}") from None
    return step.transform, params


def _over_params(recipe: Recipe, v: Any) -> bool:
    """``v`` is an int expression whose names are all the recipe's params."""
    if type(v) is int:
        return False
    try:
        return bool(expr.names(v)) and expr.names(v) <= set(recipe.params)
    except (ExprError, TypeError):
        return False


def random_inputs(g: Graph, seed: int) -> dict[str, np.ndarray]:
    """Seeded integers for every non-transient container, at the graph's bound sizes."""
    rng = np.random.default_rng(seed)
    env = g.bound_symbols
    out = {}
    for name, c in g.containers.items():
        if c.transient:
            continue
        shape = tuple(expr.evaluate(s, env) for s in c.shape)
        out[name] = rng.integers(-1000, 1000, size=shape).astype(c.dtype)
    return out


class StepError(SandboxError):
    """A step that failed: its transform refused (``cause`` the refusal, its ``code`` if it has
    one) or the reference check failed (``cause`` None)."""

    def __init__(self, message: str, cause: Exception | None = None) -> None:
        super().__init__(message)
        self.cause = cause


def reference(g: Graph, seed: int, what: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The seeded inputs of a graph with its symbols bound, and what it computes on them."""
    try:
        inputs = random_inputs(g, seed)
        bind_symbols(g, inputs)
        return inputs, execute(g, inputs)
    except (DfgError, KeyError) as e:
        raise SandboxError(f"{what}: the input graph does not run: {e}") from None


def checked_step(g: Graph, name: str, params: dict[str, Any], inputs: dict[str, np.ndarray],
                 want: dict[str, Any], what: str) -> Graph:  # fmt: skip
    """Transform ``name`` on ``g``, then the reference check: every non-transient container
    equal to ``want`` on ``inputs``; a StepError named ``what`` otherwise. A transform that
    fixes inputs (``TransformSpec.fixes``, ``bake_scalar``'s value) is checked against ``g``
    itself on ``inputs`` with those fixed, and, once it passes, ``inputs`` and ``want`` keep
    them (in place), so the steps after it are checked at the value."""
    spec = TRANSFORMS[name]
    try:
        fixed = spec.fixes(g, **params) if spec.fixes is not None else {}
        step_inputs, step_want = inputs, want
        if fixed:
            step_inputs = inputs | fixed
            step_want = execute(g, step_inputs)
        g = spec.fn(g, **params)
        # a baked container is gone from the graph, its value kept in the inputs
        got = execute(g, {k: v for k, v in step_inputs.items() if k in g.containers})
    except (SandboxError, DfgError) as e:
        raise StepError(f"{what}: {e}", e) from None
    for k, c in g.containers.items():
        if not c.transient and not np.array_equal(got[k], step_want[k]):
            raise StepError(f"{what}: the reference check fails, {k!r} differs")
    if fixed:
        inputs.update(fixed)
        want.update(step_want)
    return g


def apply_recipe(recipe: Recipe, graph: Graph, seed: int = 0,
                 check: bool | str = True) -> list[Result]:  # fmt: skip
    """Every step's graph, from the input with its symbols bound; each one checked, or with
    ``check="last"`` only the last against the input (one reference run, for a size whose run
    a step takes long), or none with False."""
    g = bind_recipe_symbols(recipe, graph)
    inputs, want = reference(g, seed, recipe.name) if check else ({}, {})
    results = [Result(0, "input", g)]
    for i in range(len(recipe.steps)):
        name, params = step_params(recipe, i)
        what = f"{recipe.name} step {i + 1} ({name})"
        if check is True:
            g = checked_step(g, name, params, inputs, want, what)
        else:
            try:
                g = TRANSFORMS[name].fn(g, **params)
            except (SandboxError, DfgError) as e:
                raise StepError(f"{what}: {e}", e) from None
        results.append(Result(i + 1, name, g))
    if check == "last":
        got = execute(g, {k: v for k, v in inputs.items() if k in g.containers})
        for k, c in g.containers.items():
            if not c.transient and not np.array_equal(got[k], want[k]):
                raise StepError(f"{recipe.name}: the last step's graph differs from the input on "
                                f"the reference check, {k!r} (check every step to find which)")  # fmt: skip
    return results


def write_steps(recipe: Recipe, results: list[Result], out: Path) -> list[Path]:
    """Every step's graph and the recipe that made them, in ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.snaxdfg"):
        old.unlink()
    recipe.save(out / "recipe.json")
    paths = []
    for r in results:
        r.graph.save(out / r.file_name)
        paths.append(out / r.file_name)
    return paths
