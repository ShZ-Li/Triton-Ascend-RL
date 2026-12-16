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

"""Pre-warmed eval worker processes.

A task's expensive prologue does not need an accelerator. Measured on
Ascend910B3: `import torch` (with torch_npu auto-loading) costs ~7.5s and
completes fine in a process with no visible device, yet the scheduler allocates
a card *before* spawning the eval subprocess -- so every task holds a card
through that import, plus 4-16s of kernel compilation.

This pool keeps a few processes that have already paid the import and are
parked on stdin, having never touched a device. When a task arrives the
scheduler hands one a card: the worker sets its visibility variable, binds, and
runs. Verified on hardware that visibility set after `import torch` but before
any device call still isolates the process to one card.

Workers are single-use. Evaluated code is LLM-generated - it leaks, hangs and
crashes - so a worker is killed after one task and replaced in the background,
which preserves the per-task isolation of the original design.
"""

import asyncio
import json
import logging
import os
from typing import List, Optional

logger = logging.getLogger(__name__)

READY_MARKER = "__WORKER_READY__"

# How long a SIGKILL is given to take effect. A process blocked in a device
# driver call does not die until the call returns, so this expiring is a real
# outcome and not a formality.
REAP_TIMEOUT_S = 10.0


async def kill_and_reap(process, timeout: float = REAP_TIMEOUT_S) -> bool:
    """SIGKILL a process and wait for it. True when it is confirmed gone.

    The return value is the point. Evaluated code holds a card, and the caller
    may only return that card to the pool once the process that owned it has
    actually exited - "we sent a signal" is not that. Both eval paths (a pooled
    worker and a directly spawned subprocess) reap through here, so the two
    cannot drift apart on what counts as dead.
    """
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass  # exited between the check and the signal
    try:
        await asyncio.wait_for(process.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        logger.error(f"pid {getattr(process, 'pid', '?')} survived SIGKILL for "
                     f"{timeout:.0f}s; it still owns whatever it was given")
        return False
    return True


class WorkerHandle:
    """One pre-warmed process, parked before it has touched a device."""

    def __init__(self, process: asyncio.subprocess.Process):
        self.process = process
        self._stdout_task: Optional[asyncio.Task] = None

    @property
    def returncode(self) -> Optional[int]:
        return self.process.returncode

    def is_alive(self) -> bool:
        return self.process.returncode is None

    async def run_task(self, payload: dict, timeout: float):
        """Send the task over stdin and collect the finished output.

        Returns (stdout, stderr, returncode). The worker exits when done; the
        caller retires it either way.
        """
        assert self.process.stdin is not None
        self.process.stdin.write((json.dumps(payload) + "\n").encode())
        await self.process.stdin.drain()

        stdout, stderr = await asyncio.wait_for(
            self.process.communicate(), timeout=timeout)
        return stdout.decode(), stderr.decode(), self.process.returncode

    def kill(self):
        if self.is_alive():
            try:
                self.process.kill()
            except ProcessLookupError:
                pass

    async def kill_and_reap(self, timeout: float = REAP_TIMEOUT_S) -> bool:
        """Kill and wait. False when the process outlived the budget."""
        return await kill_and_reap(self.process, timeout=timeout)


# Warm workers per card when no size is given. With the card taken first the
# pool drains at the rate cards finish - 8 cards at a ~4.4s hold is ~1.8 a
# second - and each refill costs a ~7.5s import, so about 14 spawns are in
# flight at saturation. Three per card leaves room for imports slowed by the
# compile pool competing for the same cores. If "no warm worker" warnings
# persist at saturation, measure the refill time under load and raise this.
WARM_WORKERS_PER_CARD = 3


def warm_pool_size(requested: Optional[int], cards: int) -> int:
    """The pool size to run: as requested, else WARM_WORKERS_PER_CARD per card."""
    return requested if requested is not None else WARM_WORKERS_PER_CARD * cards


class EvalWorkerPool:
    """Keeps *size* workers warm, refilling in the background.

    size=0 disables pooling: acquire() returns None and callers spawn directly.
    """

    def __init__(self, size: int, spawn_command: List[str],
                 env: Optional[dict] = None, warmup_timeout: float = 300.0,
                 workdir: Optional[str] = None):
        self.size = size
        self.spawn_command = spawn_command
        self.env = env
        self.warmup_timeout = warmup_timeout
        # Workers inherit the server's cwd otherwise, which is wherever the
        # service happened to be started - on a network mount that costs a
        # FUSE round-trip per path lookup. Measured: 4.62s of worker execution
        # per task from a shared-filesystem cwd against 3.57s from a local one.
        self.workdir = workdir

        self._ready: List[WorkerHandle] = []
        self._filling: set = set()
        self._lock = asyncio.Lock()
        self._closed = False

    # -- lifecycle ----------------------------------------------------------

    async def start(self):
        """Begin warming workers. Returns immediately; use wait_until_ready."""
        if self.size <= 0:
            logger.info("Eval worker pool disabled (size=0)")
            return
        self._refill()

    def ready_count(self) -> int:
        return len(self._ready)

    async def wait_until_ready(self, timeout: float = 60.0):
        """Wait for the pool to fill, or for the fills to have all settled.

        A worker that dies during warmup does not block: the pool simply stays
        short and callers fall back to direct spawn.
        """
        if self.size <= 0:
            return
        deadline = asyncio.get_event_loop().time() + timeout
        while asyncio.get_event_loop().time() < deadline:
            if len(self._ready) >= self.size:
                return
            if not self._filling:
                # nothing in flight and still short: warmup is failing
                return
            await asyncio.sleep(0.05)

    async def shutdown(self):
        self._closed = True
        for task in list(self._filling):
            task.cancel()
        if self._filling:
            await asyncio.gather(*list(self._filling), return_exceptions=True)
        workers, self._ready = list(self._ready), []
        await asyncio.gather(*[w.kill_and_reap() for w in workers],
                             return_exceptions=True)

    # -- task path ----------------------------------------------------------

    async def acquire(self, timeout: float = 30.0) -> Optional[WorkerHandle]:
        """Take a warm worker, or None when pooling is off / unavailable.

        Raises asyncio.TimeoutError when the pool is enabled and healthy but
        momentarily drained, so the caller can wait rather than silently
        losing the optimisation.
        """
        if self.size <= 0 or self._closed:
            return None

        deadline = asyncio.get_event_loop().time() + timeout
        retried_after_drain = False
        while True:
            async with self._lock:
                if self._ready:
                    worker = self._ready.pop()
                    self._refill()
                    return worker
                if not self._filling:
                    if retried_after_drain:
                        # Spawning is failing, not merely slow. Say so: the
                        # caller falls back to spawning on the card, and that
                        # costs the 15.4s prologue this pool exists to remove.
                        logger.error(
                            "Eval worker pool is empty and cannot refill; every "
                            "task now pays its torch import while holding a card")
                        return None
                    # _refill runs only on a successful acquire or a retire, so
                    # a pool that reached zero has nothing left to restart it.
                    # Without this one retry a single failed spawn ends pooling
                    # for the life of the process - run R12 served 72 tasks
                    # in 257s without handing out one warm worker.
                    self._refill()
                    retried_after_drain = True
            if asyncio.get_event_loop().time() >= deadline:
                raise asyncio.TimeoutError("no warm eval worker available")
            await asyncio.sleep(0.05)

    async def retire(self, worker: WorkerHandle) -> bool:
        """Kill a used worker and start its replacement.

        Returns whether the worker is confirmed gone. A false here means the
        card it was running on cannot be handed to anyone yet.
        """
        reaped = await worker.kill_and_reap()
        if not self._closed:
            self._refill()
        return reaped

    # -- internals ----------------------------------------------------------

    def _refill(self):
        """Top the pool up to size, spawning in the background."""
        if self._closed:
            return
        shortfall = self.size - len(self._ready) - len(self._filling)
        for _ in range(max(0, shortfall)):
            task = asyncio.create_task(self._spawn_one())
            self._filling.add(task)
            task.add_done_callback(self._filling.discard)

    async def _spawn_one(self):
        try:
            env = dict(os.environ)
            if self.env:
                env.update(self.env)
            # No visibility variable is set here on purpose: the worker must
            # stay device-agnostic until it is given a card.
            process = await asyncio.create_subprocess_exec(
                *self.spawn_command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=self.workdir,
            )
            worker = WorkerHandle(process)

            ready = await self._await_ready(process)
            if not ready:
                worker.kill()
                # Without the worker's own stderr this line names a symptom and
                # nothing else, which is all run R12 left behind.
                detail = ""
                if process.stderr is not None:
                    try:
                        detail = (await asyncio.wait_for(
                            process.stderr.read(2000), timeout=5.0)
                        ).decode(errors="replace").strip()
                    except (asyncio.TimeoutError, Exception):
                        detail = "<stderr unavailable>"
                logger.warning(f"Eval worker failed to warm up; pool stays "
                               f"short. stderr: {detail[-500:]}")
                return

            if self._closed:
                worker.kill()
                return
            async with self._lock:
                self._ready.append(worker)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"Failed to spawn eval worker: {type(e).__name__}: {e}")

    async def _await_ready(self, process) -> bool:
        """Wait for the worker's readiness marker on stdout."""
        assert process.stdout is not None
        try:
            while True:
                line = await asyncio.wait_for(process.stdout.readline(),
                                              timeout=self.warmup_timeout)
                if not line:
                    return False  # process exited before signalling
                if READY_MARKER in line.decode(errors="replace"):
                    return True
        except (asyncio.TimeoutError, Exception):
            return False
