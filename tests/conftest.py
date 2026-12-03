"""Test session setup: the markers ``gvsoc`` (the full flow on SNAX-GVSoC: skipped where
out/snax-gvsoc/install is missing, run by CI's gvsoc job with ``-m gvsoc``) and ``slow`` (DaCe
builds and compiles, and the largest generated design: run by default, left out by
``pytest -m "not slow"`` for a quick local run); the shards CI splits the tests into
(``TEST_SHARD``, below); and the fixtures more than one package takes: ``roots``, an editor
session's three folders under the test's tmp_path."""

import os
import zlib

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "gvsoc: the full flow on SNAX-GVSoC, needs the GVSoC install in out/snax-gvsoc"
    )
    config.addinivalue_line(
        "markers", "slow: DaCe builds and compiles, the largest design; -m 'not slow' leaves them"
    )


def _shard_key(item: pytest.Item) -> str:
    """What stays on one shard: an xdist group (a recipe's sweeps, which build its graphs once),
    else the test alone (xdist spreads a module over its workers anyway)."""
    group = item.get_closest_marker("xdist_group")
    return f"group:{group.args[0]}" if group and group.args else item.nodeid


@pytest.hookimpl(trylast=True)  # after the packages' hooks have set the xdist groups
def pytest_collection_modifyitems(config, items):
    """With ``TEST_SHARD=i/n`` (CI's matrix) only shard i of n runs: each test or xdist group
    goes to shard crc32(key) mod n, the same on every machine; unset, everything runs."""
    shard = os.environ.get("TEST_SHARD")
    if not shard:
        return
    i, n = (int(x) for x in shard.split("/"))
    if not 0 <= i < n:
        raise pytest.UsageError(f"TEST_SHARD={shard}: want i/n with 0 <= i < n")
    keep, drop = [], []
    for item in items:
        (keep if zlib.crc32(_shard_key(item).encode()) % n == i else drop).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
    items[:] = keep


@pytest.fixture
def roots(tmp_path):
    from snax_forge.sandbox.session import Roots

    return Roots(tmp_path / "sessions", tmp_path / "recipes", tmp_path / "sandbox")
