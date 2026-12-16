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

"""A task must not start on a card the previous task has not finished vacating.

Killing a worker and reaping it does not mean the driver has taken its memory
back - that happens asynchronously. The scheduler returns the card to its pool as
soon as the process is gone, so the next task can bind a device that still holds
gigabytes it cannot see: a fresh process reporting `0 bytes already allocated` on
a card with 41 MiB free. Twelve KernelBench problems were recorded as
unsupported that way before the pattern was recognised.

Waiting here, where the process already owns the card and has torch_npu, turns a
misleading out-of-memory into a statement about the device.
"""
import sys

from eval_template_stubs import import_eval_template  # noqa: E402

eval_template = import_eval_template()

wait_for_drained_device = eval_template.wait_for_drained_device
device_state_metadata = eval_template.device_state_metadata
TOTAL = 60.96 * 2**30


class _Backend:
    """Reports the free memory from a scripted sequence, one reading per call."""

    def __init__(self, readings):
        self.readings = list(readings)
        self.calls = 0

    def memory_info(self, device):
        self.calls += 1
        free = self.readings[min(self.calls - 1, len(self.readings) - 1)]
        return free, TOTAL


def _clock():
    t = {"now": 0.0}

    def sleep(seconds):
        t["now"] += seconds

    def now():
        return t["now"]
    return sleep, now, t


def test_a_drained_card_is_not_waited_on():
    backend = _Backend([TOTAL * 0.99])
    sleep, now, t = _clock()
    wait_for_drained_device(backend, "npu:0", timeout=60, sleep=sleep, now=now)
    assert backend.calls == 1
    assert t["now"] == 0.0, "waited on a card that was already free"


def test_it_waits_for_the_previous_task_to_be_reclaimed():
    """41 MiB free, then the driver hands the rest back."""
    backend = _Backend([41 * 2**20, 41 * 2**20, TOTAL * 0.99])
    sleep, now, t = _clock()
    wait_for_drained_device(backend, "npu:0", timeout=60, sleep=sleep, now=now)
    assert backend.calls == 3
    assert t["now"] > 0


def test_a_card_that_never_drains_runs_anyway():
    """Run R8: raising here turned eight passing problems into hard failures.

    Whether an allocation fits is the allocator's call. A 6 GiB tensor has been
    refused on a card reporting 16 GiB free - a contiguity problem that waiting
    cannot fix and that a free-memory threshold cannot see.
    """
    backend = _Backend([41 * 2**20])
    sleep, now, _ = _clock()
    fraction = wait_for_drained_device(backend, "npu:0", timeout=5,
                                       sleep=sleep, now=now)
    assert fraction < 0.01, fraction


def test_a_card_about_to_run_a_task_is_not_waited_on():
    """Measured over all 200 KernelBench references, one task per card:
    the free fraction at task start is 0.9871 at worst, 0.9943 typically.

    The old threshold was 0.6, calibrated against cards "in service" showing
    43-45 GiB free - but that band was eight tasks sharing card 0, not a card
    in normal use. With the binding fixed there is no such band, so the
    threshold can sit just under the real floor instead of 24 GiB below it.
    """
    for observed in (0.9871, 0.9893, 0.9943):
        backend = _Backend([TOTAL * observed])
        sleep, now, t = _clock()
        wait_for_drained_device(backend, "npu:0", timeout=60, sleep=sleep, now=now)
        assert backend.calls == 1, f"waited on a card at {observed}"
        assert t["now"] == 0.0


def test_a_card_still_holding_the_previous_task_is_waited_on():
    """43 GiB free used to be called normal. One task per card, it is not."""
    backend = _Backend([43.22 * 2**30])
    sleep, now, t = _clock()
    wait_for_drained_device(backend, "npu:0", timeout=5, sleep=sleep, now=now)
    assert backend.calls > 1, "did not wait on a card missing 17 GiB"


def test_it_gives_up_rather_than_waiting_forever():
    backend = _Backend([0])
    sleep, now, t = _clock()
    wait_for_drained_device(backend, "npu:0", timeout=5, sleep=sleep, now=now)
    assert t["now"] <= 6, f"waited {t['now']}s against a 5s budget"


# -- the reading has to reach the caller ---------------------------------------


def test_the_free_fraction_is_reported():
    """What the check saw is the only way to tell a bad kernel from a bad card.

    A task that fails on a card someone else is still holding fails with an
    allocation error, and an allocation error reads exactly like a kernel that
    asks for too much. The verdict is the same either way unless the reading
    travels with it.
    """
    meta = device_state_metadata(0.9421)
    assert meta["device_free_fraction"] == 0.9421


def test_a_drained_card_says_so():
    assert device_state_metadata(0.99)["device_drained"] is True


def test_a_card_that_never_drained_says_so():
    """This is the flag a caller retries on rather than scoring."""
    assert device_state_metadata(0.0007)["device_drained"] is False


def test_a_backend_without_the_query_does_not_block_the_task():
    """CUDA paths and older stacks may not expose it; the check is best effort."""
    class _NoQuery:
        pass
    wait_for_drained_device(_NoQuery(), "cuda:0", timeout=5, sleep=lambda s: None,
                            now=lambda: 0.0)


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
