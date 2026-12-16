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

"""Goodput accounting for the open-loop overload benchmark.

The three outcomes are not interchangeable. `shed` means the sandbox refused to
spend a card on an answer nobody would read; `abandoned` means it spent one
anyway and the client had already gone. A run whose abandoned count is high is
the failure run R13 hit, whatever its utilisation says.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ascend_bench.overload import ABANDONED, ANSWERED, SHED, classify  # noqa: E402


def test_a_reply_inside_the_deadline_is_goodput():
    assert classify({"success": True}, 12.0, 300.0) == ANSWERED


def test_a_failed_kernel_is_still_goodput():
    """A wrong answer delivered on time is a working reward channel."""
    assert classify({"success": False, "error": "compile"}, 12.0, 300.0) == ANSWERED


def test_the_sandbox_saying_it_dropped_the_task_is_a_shed():
    assert classify({"success": False, "expired": True}, 305.0, 300.0) == SHED


def test_no_reply_at_all_is_abandoned():
    assert classify(None, 300.0, 300.0) == ABANDONED


def test_a_reply_that_arrives_after_the_deadline_is_abandoned():
    """The card was spent; nobody read the answer."""
    assert classify({"success": True}, 412.0, 300.0) == ABANDONED


def test_card_time_past_the_deadline_counts_only_runs_that_finished_late():
    """The old figure charged the median hold to every abandoned request, but
    most abandoned requests never reached a card - 444 of 566 in run R16 -
    so it reported 2011.8 card-seconds of waste where far fewer were spent."""
    from datetime import datetime, timedelta
    from types import SimpleNamespace

    from ascend_bench.overload import card_seconds_past_deadline

    t0 = datetime(2026, 9, 11, 12, 0, 0)

    def ran(queued_s, held_s):
        start = t0 + timedelta(seconds=queued_s)
        return SimpleNamespace(created_at=t0, started_at=start,
                               completed_at=start + timedelta(seconds=held_s))

    tasks = [
        ran(10, 4),     # answered in time
        ran(298, 4),    # held a card, finished at 302s: late
        SimpleNamespace(created_at=t0, started_at=None,  # shed, never held a card
                        completed_at=t0 + timedelta(seconds=300)),
    ]
    assert card_seconds_past_deadline(tasks, deadline=300.0) == 4.0


def test_goodput_counts_answers_over_the_time_they_kept_arriving():
    """Under overload answers keep landing for up to a deadline after offering
    stops. Dividing by the offered window alone reported 152.7/min for run
    R18's 2.5x step, whose steady rate was 105.4."""
    from ascend_bench.overload import answered_per_minute

    began = 1000.0
    outcomes = [
        (ANSWERED, 10.0, began + 50.0),    # settles 60s in
        (ANSWERED, 100.0, began + 20.0),   # settles 120s in, during the drain
        (SHED, 1.0, began + 30.0),
    ]
    assert answered_per_minute(outcomes, began) == 1.0
