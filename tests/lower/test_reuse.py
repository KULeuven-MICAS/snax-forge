"""LOWER on a plan that reuses a dead container's bytes, and a shared unit whose tasks
lay their lanes over different numbers of maps."""

from __future__ import annotations

from snax_forge.design import DesignPoint, MemorySpec
from snax_forge.design.memory import lifetimes
from snax_forge.lower import task_list
from tests.design.test_memory import REUSE, mlp


def test_the_first_task_on_reused_bytes_waits_for_the_tasks_on_their_dead_container():
    d, problems = mlp(REUSE)
    assert problems == []
    tl = task_list(DesignPoint.of(d, "mlp_int_v1"))
    conf = {s.task_name: s for s in tl.steps if s.op == "configure"}
    life, lays, ctx = lifetimes(d.graph), d.memory.layouts, d.context()
    span = {
        c: ctx.block(c, m["l1"]).extent(ctx.elem_bytes(c)) for c, m in lays.items() if "l1" in m
    }
    pairs = [(old, new) for old in span for new in span
             if life[old][1] < life[new][0] and span[old][0] < span[new][1]
             and span[new][0] < span[old][1]]  # fmt: skip
    assert pairs
    order = [s.task_name for s in tl.steps if s.op == "configure"]
    for old, new in pairs:
        first = min((t for t in conf if t in order and _touches(conf[t], new, d)), key=order.index)
        assert set(conf[first].after) & {t for t in conf if _touches(conf[t], old, d)}, (old, new)


def test_without_reuse_the_task_list_is_as_before():
    """The contiguous plan gives no container another's bytes, so no wait is added."""
    d, _ = mlp(MemorySpec())
    d2, _ = mlp(REUSE)
    a = task_list(DesignPoint.of(d, "mlp_int_v1"))
    b = task_list(DesignPoint.of(d2, "mlp_int_v1"))
    assert [s.task_name for s in a.steps if s.op == "configure"] == [
        s.task_name for s in b.steps if s.op == "configure"]  # fmt: skip
    extra = sum(len(sb.after) - len(sa.after) for sa, sb in zip(a.steps, b.steps, strict=True)
                if sa.op == "configure")  # fmt: skip
    assert extra > 0


def _touches(conf, c: str, d) -> bool:
    """Whether a configure's task moves container ``c``: a DMA named after it, or a streamer
    task of a node with ``c`` on that port."""
    if conf.type == "dma":
        return conf.task_name.endswith(f"_{c}")
    if conf.type != "streamer":
        return False
    port = conf.component.rsplit("_", 1)[1]
    for n, _ in d.graph.walk():
        if n.kind == "accelerated" and conf.task_name == f"{n.id}_{conf.component}":
            m = {**n.inputs, **n.outputs}.get(port)
            return m is not None and m.data == c
    return False


def test_a_shared_unit_s_task_with_lanes_over_one_map_is_laid_as_a_run_on_two():
    """One requant unit of 16 lanes: the head-major task's are 2 rows × 8 columns of a head
    (``lane_maps`` 2), the plain one's 16 in a row. The streamer takes the first's bounds [8,
    2]; the second's 8 words run on them with nested strides, word c at 8 c bytes."""
    from snax_forge.design import Design, Platform, run_checks
    from snax_forge.sandbox import bind, split_map
    from snax_forge.sandbox.share import share
    from snax_forge.sandbox.transforms import interchange_map, tag_map
    from tests.design.helpers import SNAX_FORGE
    from tests.sandbox import simd_programs as progs
    from tests.sandbox.test_simd_options import BIND, imported

    g = imported(progs.heads_and_rows, L=4, N=32, M=32)
    head, plain = g.body
    row, col = head.body[0], head.body[0].body[0]
    g = tag_map(g, head.id, "temporal")
    g = split_map(split_map(g, row.id, 2), col.id, 8)
    g = interchange_map(g, f"{row.id}_s", **{"with": col.id})
    t1, t2 = (n.id for n, _ in g.walk() if n.kind == "tasklet")
    g = bind(g, **(BIND | {"node": t1, "instance": "rq", "lane_maps": 2, "csr": ["d"]}))
    g = bind(split_map(g, plain.id, 16), **(BIND | {"node": t2, "instance": "rq2", "csr": ["d"]}))
    g = share(g, "rq2", **{"with": "rq"})
    d = Design(Platform.load(SNAX_FORGE), g)
    assert run_checks(d) == []
    point = DesignPoint.of(d, "heads_and_rows")
    assert list(point.streamers["rq_a"].spatial_bounds) == [8, 2]
    conf = {s.task_name: s for s in task_list(point).steps if s.op == "configure"}
    assert conf[f"{t1}_rq_a"].values["spatial_strides"] == [8, 128]
    assert conf[f"{t2}_rq_a"].values["spatial_strides"] == [8, 32]
