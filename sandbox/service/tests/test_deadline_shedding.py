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

"""Under overload the sandbox must drop stale work, not grind through it.

Run R13 spent ten hours at full device utilisation and zero goodput: the
reward client gave up after 300s while the sandbox ran every queued task to
completion in arrival order, so the tail of each batch got its card long after
nobody was reading the answer, and each such run delayed the next live task by
its whole hold.

The deadline travels with the task, so a card is handed back rather than burned
once the client's patience is spent. Nothing is refused while the client is
still waiting: the sandbox runs every request someone will read.
"""
import asyncio
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layers.eval import take_card_or_shed  # noqa: E402


class _Clock:
    """A monotonic clock the test advances by hand."""

    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


class _Scheduler:
    """Records what it was asked for and how the card came back."""

    def __init__(self, card="NPU_0", advance=0.0, clock=None):
        self.card = card
        self.advance = advance
        self.clock = clock
        self.timeouts = []
        self.released = []

    async def allocate_device(self, timeout=None):
        self.timeouts.append(timeout)
        if self.clock is not None:
            self.clock.now += self.advance
        return self.card

    async def release_device(self, canonical_id):
        self.released.append(canonical_id)


@pytest.mark.asyncio
async def test_a_client_with_no_deadline_waits_until_a_card_comes():
    """No deadline means the client waits for its answer, so the sandbox does
    too - however long it has already been queued."""
    clock = _Clock()
    sched = _Scheduler()
    card = await take_card_or_shed(sched, None, clock() - 5_000, clock=clock)
    assert card == "NPU_0"
    assert sched.timeouts == [None]
    assert sched.released == []


@pytest.mark.asyncio
async def test_a_card_is_never_asked_for_once_the_budget_is_spent():
    """The cheapest shed is the one that never reaches the device queue."""
    clock = _Clock()
    sched = _Scheduler()
    card = await take_card_or_shed(sched, 300.0, clock() - 400.0, clock=clock)
    assert card is None
    assert sched.timeouts == []


@pytest.mark.asyncio
async def test_the_wait_is_bounded_by_what_is_left_of_the_budget():
    """600s was hardcoded, so a 300s client waited twice its own timeout."""
    clock = _Clock()
    sched = _Scheduler()
    await take_card_or_shed(sched, 300.0, clock() - 100.0, clock=clock)
    assert sched.timeouts == [200.0]


@pytest.mark.asyncio
async def test_a_long_deadline_is_waited_in_full():
    """A 600s ceiling once sat under the client's deadline: regression run
    R19 declared 3600s and the sandbox dropped 103 tasks after 600s in the
    card queue, each reported as a deadline that had not passed."""
    clock = _Clock()
    sched = _Scheduler()
    await take_card_or_shed(sched, 3_600.0, clock(), clock=clock)
    assert sched.timeouts == [3_600.0]


@pytest.mark.asyncio
async def test_a_card_won_after_the_client_left_goes_straight_back():
    """A whole hold given back to the next live task."""
    clock = _Clock()
    sched = _Scheduler(advance=250.0, clock=clock)
    card = await take_card_or_shed(sched, 300.0, clock() - 100.0, clock=clock)
    assert card is None
    assert sched.released == ["NPU_0"], "the card must return to the pool"


@pytest.mark.asyncio
async def test_a_live_task_still_gets_its_card():
    clock = _Clock()
    sched = _Scheduler(advance=10.0, clock=clock)
    card = await take_card_or_shed(sched, 300.0, clock() - 100.0, clock=clock)
    assert card == "NPU_0"
    assert sched.released == []


@pytest.mark.asyncio
async def test_an_empty_pool_is_reported_as_no_card():
    clock = _Clock()
    sched = _Scheduler(card=None)
    card = await take_card_or_shed(sched, 300.0, clock(), clock=clock)
    assert card is None
    assert sched.released == []


@pytest.mark.asyncio
async def test_a_task_with_budget_left_joins_the_queue_however_long_it_is():
    """No forecast decides for the client. A task that still has budget waits
    for a card; it is dropped only once its client has actually given up."""
    clock = _Clock()
    sched = _Scheduler()
    card = await take_card_or_shed(sched, 300.0, clock() - 299.0, clock=clock)
    assert card == "NPU_0"
    assert sched.timeouts == [pytest.approx(1.0)]


class _Pool:
    """A worker pool that answers acquire() however the test needs."""

    def __init__(self, worker=None, raises=None, size=1):
        self.worker = worker
        self.raises = raises
        self.size = size
        self.timeouts = []

    async def acquire(self, timeout=None):
        self.timeouts.append(timeout)
        if self.raises is not None:
            raise self.raises
        return self.worker


@pytest.mark.asyncio
async def test_a_warm_worker_is_used_when_the_pool_has_one():
    from layers.eval import take_warm_worker
    sentinel = object()
    assert await take_warm_worker(_Pool(worker=sentinel), "t1") is sentinel


@pytest.mark.asyncio
async def test_a_pool_that_returns_none_is_reported_not_mistaken_for_success(caplog):
    """acquire() returns None when it cannot refill, and eval.py only guarded
    against TimeoutError - so the STAGE line read 0.00s as though a worker had
    been handed over, and every task silently paid the prologue on its card."""
    from layers.eval import take_warm_worker
    with caplog.at_level("WARNING"):
        assert await take_warm_worker(_Pool(worker=None), "t2") is None
    assert any("no warm worker" in r.message for r in caplog.records), caplog.text


@pytest.mark.asyncio
async def test_a_drained_pool_times_out_without_escaping(caplog):
    from layers.eval import take_warm_worker
    with caplog.at_level("WARNING"):
        assert await take_warm_worker(_Pool(raises=asyncio.TimeoutError()), "t3") is None
    assert any("no warm worker" in r.message for r in caplog.records), caplog.text


@pytest.mark.asyncio
async def test_pooling_switched_off_needs_no_warning(caplog):
    """The server builds a pool even at --warm-workers 0, so a size check is
    what separates a deliberate configuration from a broken pool. Without it
    every task logs a warning about a pool nobody asked for."""
    from layers.eval import take_warm_worker
    with caplog.at_level("WARNING"):
        assert await take_warm_worker(None, "t4") is None
        assert await take_warm_worker(_Pool(worker=None, size=0), "t5") is None
    assert not caplog.records, caplog.text


@pytest.mark.asyncio
async def test_a_warm_worker_is_never_waited_for():
    """The card is taken first, so any wait here would sit inside the hold. A
    task that finds the pool empty spawns at once instead."""
    from layers.eval import take_warm_worker
    pool = _Pool(worker=None)
    await take_warm_worker(pool, "t6")
    assert pool.timeouts == [0]
