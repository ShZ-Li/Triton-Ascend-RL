# Copyright (c) 2026 Harbin Institute of Technology.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the pre-warmed eval process pool (plan follow-up 1).

The pool keeps the accelerator out of the expensive part of a task's life.
Measured on Ascend910B3: `import torch` costs 7.5s and needs no device, yet
eval.py allocates a card before spawning, so every task holds one throughout.

A pooled worker has already paid that import when it is handed a card. This is
sound because visibility can be set late: a process that has imported torch but
not touched a device still honours ASCEND_RT_VISIBLE_DEVICES set afterwards
(verified on hardware, see docs/ascend_env_facts.md).
"""
import asyncio
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layers.worker_pool import EvalWorkerPool, WorkerHandle  # noqa: E402


# Stands in for eval_template --serve: announce readiness, then block on stdin.
FAKE_WORKER = [
    sys.executable, "-u", "-c",
    "import sys; print('__WORKER_READY__', flush=True); "
    "line = sys.stdin.readline(); print('===JSON_START==='); "
    "print('{\"echo\": ' + (line.strip() or 'null') + '}'); print('===JSON_END===')",
]

CRASHING_WORKER = [sys.executable, "-u", "-c", "import sys; sys.exit(3)"]

# Never announces readiness: stands in for a worker whose import is still running.
SLOW_WORKER = [sys.executable, "-u", "-c", "import time; time.sleep(120)"]


async def _pool(size=2, command=None):
    pool = EvalWorkerPool(size=size, spawn_command=command or FAKE_WORKER)
    await pool.start()
    return pool


@pytest.mark.asyncio
async def test_pool_prewarms_up_to_size():
    """Workers must exist before a task arrives, not be spawned on demand."""
    pool = await _pool(size=3)
    try:
        await pool.wait_until_ready(timeout=30)
        assert pool.ready_count() == 3
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_acquire_returns_a_ready_worker():
    pool = await _pool()
    try:
        await pool.wait_until_ready(timeout=30)
        worker = await pool.acquire(timeout=10)
        assert isinstance(worker, WorkerHandle)
        assert worker.is_alive()
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_pool_refills_in_the_background():
    """A worker is single-use; its replacement must be spawned without the next
    task waiting for the import."""
    pool = await _pool(size=2)
    try:
        await pool.wait_until_ready(timeout=30)
        worker = await pool.acquire(timeout=10)
        await pool.retire(worker)
        await pool.wait_until_ready(timeout=30)
        assert pool.ready_count() == 2
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_retire_kills_the_process():
    """Evaluated code may leak memory or hang, so a worker never serves twice."""
    pool = await _pool()
    try:
        await pool.wait_until_ready(timeout=30)
        worker = await pool.acquire(timeout=10)
        await pool.retire(worker)
        for _ in range(100):
            if not worker.is_alive():
                break
            await asyncio.sleep(0.05)
        assert not worker.is_alive()
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_acquire_waits_for_the_refill_instead_of_failing():
    """Draining the pool is normal under load; the caller should get the
    replacement rather than an error."""
    pool = await _pool(size=1)
    try:
        await pool.wait_until_ready(timeout=30)
        first = await pool.acquire(timeout=10)
        assert first is not None
        second = await pool.acquire(timeout=30)
        assert second is not None and second is not first
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_acquire_times_out_while_warmup_is_still_running():
    """If every worker is still importing, acquire must time out rather than
    block forever - the caller then spawns directly."""
    pool = EvalWorkerPool(size=1, spawn_command=SLOW_WORKER)
    await pool.start()
    try:
        with pytest.raises(asyncio.TimeoutError):
            await pool.acquire(timeout=1)
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_disabled_pool_returns_none():
    """size=0 turns pooling off; callers fall back to spawning directly, which
    is what the CUDA path does until deferred visibility is verified there."""
    pool = await _pool(size=0)
    try:
        await pool.wait_until_ready(timeout=5)
        assert pool.ready_count() == 0
        assert await pool.acquire(timeout=0.5) is None
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_worker_that_dies_during_warmup_does_not_wedge_the_pool():
    """A broken interpreter or missing dependency must surface as an unfilled
    pool, not as a hang: callers then fall back to direct spawn."""
    pool = EvalWorkerPool(size=2, spawn_command=CRASHING_WORKER)
    await pool.start()
    try:
        await pool.wait_until_ready(timeout=5)
        assert pool.ready_count() == 0
        assert await pool.acquire(timeout=0.5) is None
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_worker_round_trip_carries_the_task_payload():
    """Task parameters go in over stdin; the result comes back on stdout."""
    pool = await _pool()
    try:
        await pool.wait_until_ready(timeout=30)
        worker = await pool.acquire(timeout=10)
        stdout, stderr, rc = await worker.run_task({"gpu_id": "3"}, timeout=30)
        assert '"echo"' in stdout
        assert '"gpu_id": "3"' in stdout
        assert rc == 0
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_shutdown_terminates_every_worker():
    pool = await _pool(size=2)
    await pool.wait_until_ready(timeout=30)
    workers = list(pool._ready)
    await pool.shutdown()
    for _ in range(100):
        if not any(w.is_alive() for w in workers):
            break
        await asyncio.sleep(0.05)
    assert not any(w.is_alive() for w in workers)


def test_the_card_is_taken_before_the_worker():
    """Order matters for capacity, not correctness.

    Worker-first kept a worker's startup out of the hold, but it parks a warm
    worker in every wait for a card, and under load that wait is the queue.
    Stress run R17 queued hundreds of tasks for cards at 2.5x the ceiling,
    each holding a worker, and 526 of 1273 tasks found the pool empty and
    spawned on their card. Card-first once measured 18.34s of occupancy, but
    that came from waiting for a worker while holding the card; the worker is
    now taken without waiting, so that cost does not come back.
    """
    import ast

    source = (PROJECT_ROOT / "layers" / "eval.py").read_text()
    tree = ast.parse(source)

    execute = next(n for n in ast.walk(tree)
                   if isinstance(n, ast.AsyncFunctionDef) and n.name == "execute_task")
    body = ast.get_source_segment(source, execute) or ""

    allocate_at = body.index("take_card_or_shed")
    acquire_at = body.index("take_warm_worker")
    assert allocate_at < acquire_at, \
        "the card must be taken before the warm worker"


@pytest.mark.asyncio
@pytest.mark.asyncio
async def test_workers_start_in_the_given_directory(monkeypatch, tmp_path):
    """Eval subprocesses must not inherit a cwd on a network mount.

    They inherit the server's cwd, which is wherever the service was started -
    the repo, on the shared filesystem here. CANN and torch resolve paths against it, and
    the cost is real: worker execution dropped from 4.62s to 3.57s per task
    (-23%) once the workers were given a local directory instead.
    """
    seen = {}

    async def fake_exec(*args, **kwargs):
        seen["cwd"] = kwargs.get("cwd")
        raise RuntimeError("stop here; only the cwd is under test")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    pool = EvalWorkerPool(size=1, spawn_command=["true"], workdir=str(tmp_path))
    await pool.start()
    # start() returns before the fills settle.
    await pool.wait_until_ready(timeout=5)
    assert seen["cwd"] == str(tmp_path)


@pytest.mark.asyncio
async def test_a_transient_spawn_failure_does_not_pin_the_pool_at_zero(tmp_path):
    """_refill runs only on a successful acquire or a retire, so a pool that
    reaches zero has nothing left to restart it. One bad spawn then costs every
    later task the 15.4s prologue the pool exists to avoid - run R12 served
    72 tasks in 257s without handing out a single warm worker, every
    acquire_worker stage reading 0.00s because acquire returned None at once.
    """
    marker = tmp_path / "spawned_once"
    flaky = [
        sys.executable, "-u", "-c",
        f"import pathlib, sys; m = pathlib.Path({str(marker)!r});\n"
        "sys.exit(3) if not m.exists() and (m.write_text('x') or True) else None;\n"
        "print('__WORKER_READY__', flush=True); sys.stdin.readline()",
    ]
    pool = EvalWorkerPool(size=1, spawn_command=flaky)
    await pool.start()
    try:
        await pool.wait_until_ready(timeout=5)
        assert pool.ready_count() == 0, "the first spawn is supposed to fail"
        worker = await pool.acquire(timeout=20)
        assert worker is not None, "the pool never tried again"
    finally:
        await pool.shutdown()


def test_the_pool_follows_the_cards_unless_told_otherwise():
    """With the card taken first the pool drains at the rate cards finish, so
    its size scales with them. An explicit size, 0 included, is kept."""
    from layers.worker_pool import WARM_WORKERS_PER_CARD, warm_pool_size
    assert warm_pool_size(None, cards=8) == 8 * WARM_WORKERS_PER_CARD
    assert warm_pool_size(5, cards=8) == 5
    assert warm_pool_size(0, cards=8) == 0
