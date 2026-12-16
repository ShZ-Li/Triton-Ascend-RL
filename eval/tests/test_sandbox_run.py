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

"""Bounded fan-out over the sandbox."""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.sandbox_run import gather_bounded  # noqa: E402


def test_results_keep_input_order():
    async def work(x):
        await asyncio.sleep(0.01 * (5 - x))  # finish in reverse
        return x * 2
    assert asyncio.run(gather_bounded([0, 1, 2, 3, 4], work, 5)) == [0, 2, 4, 6, 8]


def test_concurrency_is_capped():
    """One card per task: exceeding the device count only deepens the queue."""
    live = 0
    peak = 0

    async def work(x):
        nonlocal live, peak
        live += 1
        peak = max(peak, live)
        await asyncio.sleep(0.01)
        live -= 1
        return x

    asyncio.run(gather_bounded(list(range(20)), work, 3))
    assert peak <= 3, f"ran {peak} at once with a cap of 3"


def test_progress_counts_completions():
    seen = []

    async def work(x):
        await asyncio.sleep(0.01 * (3 - x))
        return x

    asyncio.run(gather_bounded([0, 1, 2], work, 3,
                               progress=lambda d, t, i, r: seen.append((d, t))))
    assert seen == [(1, 3), (2, 3), (3, 3)], seen


def test_an_empty_batch_is_fine():
    async def work(x):
        raise AssertionError("should not be called")
    assert asyncio.run(gather_bounded([], work, 4)) == []


def test_zero_concurrency_is_refused():
    async def work(x):
        return x
    for bad in (0, -1):
        try:
            asyncio.run(gather_bounded([1], work, bad))
        except ValueError:
            continue
        raise AssertionError(f"concurrency={bad} was accepted")
# -- the address has to be reachable before a few hundred tasks are sent --------


def test_a_reachable_address_passes():
    """A server that accepts the connection is all this claims to check."""
    import socket
    from adapters.sandbox_run import require_reachable
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        require_reachable(f"tcp://127.0.0.1:{port}", timeout=2)
    finally:
        listener.close()


def test_an_unreachable_address_is_refused_before_the_run_starts():
    """The pod changed IP and sandbox_addr.txt kept the old one. The server
    was healthy and idle; every task waited out its 1200s deadline and was
    recorded as a failed kernel. Twenty-five minutes bought nineteen verdicts,
    all of them wrong, and nothing in them said the address was stale.
    """
    from adapters.sandbox_run import require_reachable
    import socket
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
        try:
            require_reachable(f"tcp://127.0.0.1:{port}", timeout=1)
        except SystemExit as e:
            assert "127.0.0.1" in str(e), e
        else:
            raise AssertionError("an unreachable sandbox did not stop the run")


def test_a_malformed_address_says_so():
    from adapters.sandbox_run import require_reachable
    try:
        require_reachable("192.0.2.1:20111", timeout=1)
    except SystemExit as e:
        assert "tcp://" in str(e), e
    else:
        raise AssertionError("an address with no scheme was accepted")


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
