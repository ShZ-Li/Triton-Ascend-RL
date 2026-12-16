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

"""Feed the sandbox without burying it.

Both passes over the benchmark - screening the references, then judging generated
kernels - submit a few hundred tasks to a service with one card per task. The
scheduler hands out exactly one device at a time, so going wider than the device
count adds queue depth, not throughput, and a task that waits past the deadline
is work the sandbox paid for and nobody reads.
"""
import asyncio
import socket
import sys
from typing import Awaitable, Callable, List, Optional, Sequence, TypeVar

T = TypeVar("T")
R = TypeVar("R")

DEVICE_COUNT = 8


async def gather_bounded(items: Sequence[T],
                         work: Callable[[T], Awaitable[R]],
                         concurrency: int,
                         progress: Optional[Callable[[int, int, T, R], None]] = None
                         ) -> List[R]:
    """Run `work` over `items`, at most `concurrency` at a time, results in order.

    `progress` is called as each result lands, with the number finished so far -
    completion order, not submission order.
    """
    if concurrency < 1:
        raise ValueError(f"concurrency must be at least 1, got {concurrency}")
    sem = asyncio.Semaphore(concurrency)
    done = 0
    total = len(items)

    async def run(item: T) -> R:
        nonlocal done
        async with sem:
            result = await work(item)
        done += 1
        if progress is not None:
            progress(done, total, item, result)
        return result

    return list(await asyncio.gather(*[run(item) for item in items]))


def require_reachable(addr: str, timeout: float = 5.0) -> None:
    """Stop now if nothing is listening at `addr`.

    The sandbox address is published to a file, and a pod that changes IP
    leaves that file pointing at nothing. The server stays healthy and idle
    while every task waits out its deadline and is recorded as a failed kernel:
    twenty-five minutes of that produced nineteen verdicts, all wrong, and
    none of them mentioned the address. One connect answers the question the
    whole run depends on.
    """
    if not addr.startswith("tcp://"):
        raise SystemExit(f"sandbox address must start with tcp://, got {addr!r}")
    host, _, port = addr[len("tcp://"):].rpartition(":")
    sock = socket.socket()
    sock.settimeout(timeout)
    try:
        sock.connect((host, int(port)))
    except OSError as e:
        raise SystemExit(
            f"sandbox at {addr} is not accepting connections ({type(e).__name__}). "
            f"The published address goes stale when the pod changes IP - "
            f"check the host's own address against it before rerunning.")
    finally:
        sock.close()
