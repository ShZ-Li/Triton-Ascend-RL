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

"""A failure on a card that never drained is not a verdict about the kernel.

The sandbox now reports what the drain check saw. Both passes over the
benchmark read it the same way, from one place: a task that failed while the
previous task's memory was still on the card says nothing about the operator or
the generated kernel, and recording it as "unsupported" or "incorrect" is how
twelve problems were once filed against torch_npu for a scheduling bug.

Verdicts from a sandbox that predates the reading are treated as clean, so the
old behaviour is what you get until the server is redeployed.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.device_state import DIRTY_PREFIX, device_state, note_dirty  # noqa: E402


def _result(drained=None, fraction=None):
    meta = {}
    if drained is not None:
        meta["device_drained"] = drained
    if fraction is not None:
        meta["device_free_fraction"] = fraction
    return {"success": False, "error": "NPU out of memory", "metadata": meta}


def test_a_drained_card_is_clean():
    assert device_state(_result(drained=True, fraction=0.99)) == (True, 0.99)


def test_a_card_that_never_drained_is_reported():
    assert device_state(_result(drained=False, fraction=0.0007)) == (False, 0.0007)


def test_a_sandbox_without_the_reading_counts_as_clean():
    """Until the server is redeployed there is nothing to read, and guessing
    dirty would throw away every verdict."""
    assert device_state({"success": True}) == (True, None)
    assert device_state({"success": True, "metadata": {}}) == (True, None)


def test_a_missing_reply_is_not_a_dirty_card():
    """A transport failure has no metadata and is its own problem."""
    assert device_state({}) == (True, None)


def test_the_error_says_the_card_was_dirty():
    reason = note_dirty("NPU out of memory", _result(drained=False, fraction=0.0007))
    assert reason.startswith(DIRTY_PREFIX)
    assert "NPU out of memory" in reason
    assert "0.0007" in reason or "0.07%" in reason


def test_a_clean_failure_keeps_its_message_untouched():
    reason = note_dirty("aclnnGroupNorm not implemented", _result(drained=True))
    assert reason == "aclnnGroupNorm not implemented"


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
