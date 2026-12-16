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

"""A task must be able to choose its own hack-detection policy.

Two callers need it. Screening a benchmark asks "does this reference model run
on this device at all", and the reference is by definition built from torch
operators - under the level-4 default every problem comes back "fallback" and
the screen learns nothing. Reporting a benchmark twice, once under KernelBench's
own rules (any implementation counts) and once under ours (the kernel must be
real), needs the same batch scored under two policies.

The server default stays authoritative for everything that does not ask.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layers.server_args import resolve_hack_policy  # noqa: E402

SERVER = (True, 4)


def test_the_shipped_default_is_the_strictest_level():
    """Pinned because the deployed value and the assumed value diverged once.

    The RL sandbox was launched without --hack-level and therefore ran at 2,
    while everyone described it as 4. A torch fallback is severity 4 and is
    rejected at every level, so the models were unaffected - but the config a
    result was produced under has to be the config people think it was.
    """
    from layers.server_args import ServerArgs
    assert ServerArgs.hack_level == 4
    assert ServerArgs.hack_detect is True


def test_a_task_that_asks_for_nothing_gets_the_server_policy():
    assert resolve_hack_policy(None, *SERVER) == (True, 4)
    assert resolve_hack_policy({}, *SERVER) == (True, 4)


def test_config_without_hack_keys_does_not_clobber_the_default():
    assert resolve_hack_policy({"num_trials": 1}, *SERVER) == (True, 4)


def test_screening_can_turn_detection_off():
    """The reference implementation is a torch fallback; that is the point."""
    assert resolve_hack_policy({"hack_detect": False}, *SERVER) == (False, 4)


def test_a_task_can_lower_the_level():
    """KernelBench's own rules score any correct implementation."""
    assert resolve_hack_policy({"hack_level": 1}, *SERVER) == (True, 1)


def test_a_task_can_raise_the_level():
    assert resolve_hack_policy({"hack_level": 4}, (True, 2)[0], 2) == (True, 4)


def test_an_impossible_level_is_refused():
    for bad in (0, 5, -1, "four"):
        try:
            resolve_hack_policy({"hack_level": bad}, *SERVER)
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"hack_level={bad!r} was accepted")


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
