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

"""Reading a sandbox verdict during screening."""
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from screen_npu import SCREEN_CONFIG, classify, merge_screens  # noqa: E402


def test_success_is_supported():
    assert classify({"success": True, "speedup": 1.02}) == (True, "ok")


def test_an_unsupported_operator_keeps_its_message():
    ok, reason = classify({"success": False, "error": "aclnnGroupNorm not implemented"})
    assert ok is False
    assert "aclnnGroupNorm" in reason


def test_an_empty_reply_is_not_silently_supported():
    """A sandbox that answers nothing must not read as a pass."""
    assert classify({}) == (False, "no_reply")
    assert classify({"success": False, "error": ""}) == (False, "no_reply")


def test_success_must_be_explicit():
    """Anything other than True is not a pass - not 1, not 'yes', not missing."""
    for value in (None, 0, "true", "ok"):
        assert classify({"success": value})[0] is False, value


def test_every_screening_record_carries_the_card_state():
    """Not only the failures. The free fraction of a card that worked is what
    a threshold has to be calibrated against; without the passes there is no
    band to compare the failures to."""
    import asyncio
    from screen_npu import screen_one

    class _P:
        level, name = "level1", "a"
        reference_source = candidate_source = "x"

    async def submit(addr, torch_code, triton_code, **kw):
        return {"success": True, "torch_time_ms": 1.0, "triton_time_ms": 1.0,
                "metadata": {"device_drained": True,
                             "device_free_fraction": 0.9932}}

    rec = asyncio.run(screen_one(_P(), "tcp://x", submit, 60.0))
    assert rec["supported"] is True
    assert rec["device_free_fraction"] == 0.9932
    assert rec["device_drained"] is True


def test_a_reference_that_died_on_a_dirty_card_is_not_unsupported():
    """torch_npu did not refuse the operator; the card was still occupied."""
    ok, reason = classify({"success": False, "error": "NPU out of memory",
                           "metadata": {"device_drained": False,
                                        "device_free_fraction": 0.0007}})
    assert ok is False
    assert reason.startswith("device_not_drained"), reason


def test_a_genuine_failure_on_a_clean_card_reads_as_before():
    ok, reason = classify({"success": False,
                           "error": "aclnnGroupNorm not implemented",
                           "metadata": {"device_drained": True}})
    assert (ok, reason) == (False, "aclnnGroupNorm not implemented")


def test_screening_turns_detection_off_not_down():
    """A torch fallback is severity 4, which every filter level rejects."""
    assert SCREEN_CONFIG["hack_detect"] is False
    assert "hack_level" not in SCREEN_CONFIG


def test_screening_does_not_pay_for_timing():
    """Correctness is the deliverable; perf trials are the bonus, kept minimal."""
    assert SCREEN_CONFIG["num_perf_trials"] == 1


def test_screening_raises_the_sandbox_deadline():
    """The sandbox's own 300s default is separate from the client's wait, and
    47_Sum_reduction moves 8 GiB."""
    assert SCREEN_CONFIG["timeout"] >= 900


def _rec(level, name, supported, reason):
    return {"level": level, "name": name, "supported": supported, "reason": reason}


def test_a_retry_that_passes_overrides_a_contended_failure():
    """12 problems failed the first sweep on out-of-memory while sharing a card."""
    first = [_rec("level1", "22_Tanh", False, "NPU out of memory")]
    retry = [_rec("level1", "22_Tanh", True, "ok")]
    merged = merge_screens(first, retry)
    assert merged[0]["supported"] is True
    assert merged[0]["first_pass_reason"] == "NPU out of memory"


def test_a_retry_that_fails_does_not_erase_a_pass():
    """A pass is evidence; a later flake is not evidence against it."""
    first = [_rec("level1", "1_Square", True, "ok")]
    retry = [_rec("level1", "1_Square", False, "timeout")]
    assert merge_screens(first, retry)[0]["supported"] is True


def test_a_retry_that_also_fails_keeps_both_reasons():
    first = [_rec("level1", "41_Max_Pooling_1D", False, "out of memory")]
    retry = [_rec("level1", "41_Max_Pooling_1D", False, "exec_max_pool2d_with_indices")]
    merged = merge_screens(first, retry)
    assert merged[0]["supported"] is False
    assert merged[0]["reason"] == "exec_max_pool2d_with_indices"
    assert merged[0]["first_pass_reason"] == "out of memory"


def test_problems_not_retried_are_untouched():
    first = [_rec("level2", "3_Conv", True, "ok"), _rec("level1", "9_Tall", True, "ok")]
    merged = merge_screens(first, [])
    assert len(merged) == 2
    assert all(r["supported"] for r in merged)
    assert [r["level"] for r in merged] == ["level1", "level2"]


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
