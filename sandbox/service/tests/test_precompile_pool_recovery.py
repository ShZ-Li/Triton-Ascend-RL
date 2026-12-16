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

"""A dead compile worker must not disable precompilation for the whole process.

ProcessPoolExecutor is permanently unusable once any child dies abruptly: every
later submit raises BrokenProcessPool. CPUCCPool built its executor once, so a
single worker death stopped all precompilation, pushed every kernel onto the
device to compile, and blew the admission queue past the RL reward's 300s
deadline. Two sandboxes died that way under run R6 and run R7, and the
second one broke again within an hour of being restarted - so restarting is not
the fix, replacing the executor is.
"""
import asyncio
import sys
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layers.precompile import CPUCCPool  # noqa: E402


class _StubBackend:
    name = "ascend"
    visible_devices_env = "ASCEND_RT_VISIBLE_DEVICES"

    def resolve_arch(self, gpu_arch):
        return "ascend910b"


class _StubExecutor:
    def __init__(self):
        self.shutdown_called = False

    def shutdown(self, wait=True):
        self.shutdown_called = True


def _pool(raising):
    """A CPUCCPool whose executor raises `raising`, with no processes spawned."""
    p = object.__new__(CPUCCPool)
    p.backend = _StubBackend()
    p.max_workers = 2
    p.max_jobs = 2
    p.gpu_arch = "ascend910b"
    p.pool = _StubExecutor()
    p.stats = {"total": 0, "active": 0, "success": 0, "failed": 0}

    class _Loop:
        def run_in_executor(self, pool, fn, *args):
            async def _fail():
                raise raising
            return _fail()

    asyncio.get_event_loop = lambda: _Loop()  # noqa: E731
    return p


def _compile(p):
    return asyncio.run(p.compile("class Model: pass", "/tmp/nowhere"))


def test_a_broken_pool_is_replaced():
    p = _pool(BrokenProcessPool("A child process terminated abruptly"))
    first = p.pool
    try:
        _compile(p)
    except BrokenProcessPool:
        pass
    assert p.pool is not first, (
        "the executor was left broken, so every later precompilation fails too")
    assert first.shutdown_called, "the broken executor was leaked"


def test_the_failing_task_still_fails():
    """Replacing the pool is not a retry: this submission is lost, loudly."""
    p = _pool(BrokenProcessPool("A child process terminated abruptly"))
    raised = False
    try:
        _compile(p)
    except BrokenProcessPool:
        raised = True
    assert raised, "a broken pool must not be reported as a successful compile"
    assert p.stats["failed"] == 1


def test_an_ordinary_compile_error_leaves_the_pool_alone():
    """A kernel that does not compile says nothing about the executor's health."""
    p = _pool(RuntimeError("bishengir-compile returned 1"))
    first = p.pool
    try:
        _compile(p)
    except RuntimeError:
        pass
    assert p.pool is first
    assert not first.shutdown_called


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {name}\n      {e}")
    print(f"\n{failures} failing")
    sys.exit(1 if failures else 0)
