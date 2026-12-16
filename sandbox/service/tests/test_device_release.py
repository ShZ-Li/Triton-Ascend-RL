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

"""A card goes back to the pool only when the task that held it is gone.

Killing a worker is not the same as reaping it, and reaping it with a bounded
wait is not the same as succeeding. A process stuck in a driver call does not
die on SIGKILL until the call returns, so the ten-second reap can come back
empty while the process still owns the card. Releasing it then hands the next
task a device with gigabytes on it that nobody can account for - the 44 GiB
"held by something outside this process" that run R8 recorded.

So the reap reports whether it worked, and a card whose holder is still alive is
quarantined rather than released: kept out of the pool, reclaimed in the
background once the process really dies, and dropped for good if it never does.
"""
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layers.eval import settle_device  # noqa: E402
from layers.worker_pool import kill_and_reap  # noqa: E402
from fake_scheduler import make_scheduler  # noqa: E402


class _Process:
    """A subprocess that dies after `dies_after` calls to wait(), or never."""

    def __init__(self, dies_after=0, alive=True):
        self.returncode = None if alive else 0
        self.dies_after = dies_after
        self.kills = 0
        self.waits = 0

    def kill(self):
        self.kills += 1

    async def wait(self):
        self.waits += 1
        if self.dies_after is None:
            await asyncio.sleep(3600)  # never dies; the caller must time out
        await asyncio.sleep(0)
        self.returncode = 0
        return 0


class _MissingProcess(_Process):
    def kill(self):
        raise ProcessLookupError("already gone")


class _Scheduler:
    def __init__(self):
        self.released = []
        self.quarantined = []
        self.dropped = []

    async def release_device(self, canonical_id):
        self.released.append(canonical_id)

    def quarantine_device(self, canonical_id, reason):
        self.quarantined.append((canonical_id, reason))

    def drop_device(self, canonical_id, reason):
        self.dropped.append((canonical_id, reason))


# -- the reap reports what happened --------------------------------------------

def test_a_process_that_dies_is_reaped():
    assert asyncio.run(kill_and_reap(_Process(), timeout=1)) is True


def test_a_process_that_will_not_die_is_not_reaped():
    """The ten-second budget expiring is a fact the caller has to see."""
    assert asyncio.run(kill_and_reap(_Process(dies_after=None), timeout=0.05)) is False


def test_an_already_reaped_process_is_not_a_failure():
    proc = _Process(alive=False)
    assert asyncio.run(kill_and_reap(proc, timeout=1)) is True
    assert proc.kills == 0, "killed a process that had already exited"


def test_a_process_that_vanished_between_check_and_kill_is_fine():
    assert asyncio.run(kill_and_reap(_MissingProcess(), timeout=1)) is True


# -- where the card goes -------------------------------------------------------

def test_a_card_whose_holder_is_gone_goes_straight_back():
    sched = _Scheduler()
    asyncio.run(settle_device(sched, "NPU_3", None))
    assert sched.released == ["NPU_3"]
    assert sched.quarantined == []


def test_a_card_with_a_live_holder_is_not_released():
    sched = _Scheduler()
    proc = _Process(dies_after=None)
    asyncio.run(settle_device(sched, "NPU_3", proc, reclaim_timeout=0.05))
    assert sched.released == [], "released a card the previous task still owns"
    assert [c for c, _ in sched.quarantined] == ["NPU_3"]


def test_the_quarantine_reason_names_the_process():
    sched = _Scheduler()
    proc = _Process(dies_after=None)
    proc.pid = 4242
    asyncio.run(settle_device(sched, "NPU_3", proc, reclaim_timeout=0.05))
    assert "4242" in sched.quarantined[0][1]


def test_a_quarantined_card_comes_back_once_the_process_dies():
    """Quarantine is not a death sentence: the card returns when it is free."""
    async def scenario():
        sched = _Scheduler()
        await settle_device(sched, "NPU_3", _Process(), reclaim_timeout=1)
        # The reclaim runs in the background; let it finish.
        await asyncio.sleep(0.05)
        return sched

    sched = asyncio.run(scenario())
    assert sched.released == ["NPU_3"]
    assert sched.dropped == []


def test_a_card_whose_holder_never_dies_is_dropped_not_returned():
    async def scenario():
        sched = _Scheduler()
        await settle_device(sched, "NPU_3", _Process(dies_after=None),
                            reclaim_timeout=0.05)
        await asyncio.sleep(0.2)
        return sched

    sched = asyncio.run(scenario())
    assert sched.released == [], "a card with an undead holder must never return"
    assert [c for c, _ in sched.dropped] == ["NPU_3"]


# -- what the scheduler does with a quarantined card ---------------------------


def test_a_quarantined_card_is_not_handed_out(monkeypatch):
    async def scenario():
        sched = make_scheduler(monkeypatch)
        sched.quarantine_device("NPU_0", "holder still alive")
        # Only the other card is left; a second request must find nothing.
        assert await sched.allocate_device(timeout=0.05) == "NPU_1"
        return await sched.allocate_device(timeout=0.05)

    assert asyncio.run(scenario()) is None, "handed out a quarantined card"


def test_releasing_a_quarantined_card_puts_it_back(monkeypatch):
    async def scenario():
        sched = make_scheduler(monkeypatch, device_ids=("0",))
        await sched.allocate_device(timeout=0.05)
        sched.quarantine_device("NPU_0", "holder still alive")
        await sched.release_device("NPU_0")
        return sched.quarantined, await sched.allocate_device(timeout=0.05)

    quarantined, allocated = asyncio.run(scenario())
    assert quarantined == {}, "the card came back but still reads as faulted"
    assert allocated == "NPU_0"


def test_a_dropped_card_can_never_be_released(monkeypatch):
    """The background reclaim gave up on it; letting it back in is the bug."""
    async def scenario():
        sched = make_scheduler(monkeypatch, device_ids=("0",))
        sched.drop_device("NPU_0", "never died")
        try:
            await sched.release_device("NPU_0")
        except ValueError:
            return True
        return False

    assert asyncio.run(scenario()) is True


def test_the_status_report_names_the_faulted_cards(monkeypatch):
    """An operator has to be able to see that the pool is short and why."""
    sched = make_scheduler(monkeypatch)
    sched.quarantine_device("NPU_0", "pid 4242 survived SIGKILL")
    sched.drop_device("NPU_1", "pid 99 never died")
    report = sched.get_status_report()["gpu_status"]
    assert report["quarantined_devices"] == 2
    assert report["dropped_devices"] == 1
    faults = {d["canonical_id"]: d["fault"] for d in report["device_details"]}
    assert "4242" in faults["NPU_0"]


# -- one process per card ------------------------------------------------------

def test_a_live_worker_is_not_raced_by_a_second_process():
    """Falling back to a direct spawn is only safe once the worker is gone.

    The worker was handed the card. If it fails without reporting and is still
    running, spawning a replacement onto the same device puts two processes on
    it - and the memory of whichever one is not being watched then belongs to
    nobody.
    """
    from layers.eval import EvaluationConfig, _run_evaluation

    class _Files:
        def get_eval_script_path(self):
            return "/nonexistent/eval_template.py"

    class _Worker:
        def __init__(self):
            self.process = _Process()

        def is_alive(self):
            return True

        async def run_task(self, payload, timeout):
            raise RuntimeError("worker blew up without answering")

    result, undead = asyncio.run(_run_evaluation(
        task_files=_Files(), device_id="0", config=EvaluationConfig(),
        task_id="t", worker=_Worker(), worker_pool=None))
    assert "without releasing the device" in result["error"], result
    assert undead is None, "the worker is retired by the caller, not here"


def test_settling_without_a_card_does_nothing():
    """Allocation can fail before a card is ever held."""
    sched = _Scheduler()
    asyncio.run(settle_device(sched, None, None))
    assert (sched.released, sched.quarantined, sched.dropped) == ([], [], [])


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
        except Exception as e:
            failures += 1
            print(f"ERROR {name}\n      {type(e).__name__}: {e}")
    print(f"\n{failures} failing")
    sys.exit(1 if failures else 0)
