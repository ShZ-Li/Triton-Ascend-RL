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

"""Recording a sandbox verdict for a generated kernel."""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate import EVAL_CONFIG, judge_one, to_record  # noqa: E402


class _Problem:
    reference_source = "class Model: pass"


PROBLEMS = {("level1", "a"): _Problem()}


def _candidate(answer="```python\nclass ModelNew: pass\n```"):
    return {"level": "level1", "name": "a", "sample": 0, "answer": answer}


def _extract(text):
    import re
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return max(blocks, key=len).strip() + "\n" if blocks else None


def _judge(result=None, raises=None, answer=None):
    async def submit(addr, torch_code, triton_code, **kw):
        if raises is not None:
            raise raises
        return result
    cand = _candidate(answer) if answer is not None else _candidate()
    return asyncio.run(judge_one(cand, PROBLEMS, _extract, submit,
                                 "tcp://x", dict(EVAL_CONFIG), 60.0))


def test_the_strict_pass_only_revisits_what_already_passed():
    """The strict policy is a superset of the lenient one's rejections.

    A candidate the sandbox judged incorrect under KernelBench's rules will be
    judged incorrect under ours too - same kernel, same inputs, and hack
    detection only adds a way to fail. So the second pass has one question to
    answer, about the candidates that passed the first: was that a real Triton
    kernel or a torch fallback? Re-judging the other 183 costs a full recompile
    each and cannot change an answer.
    """
    from evaluate import needs_strict_pass

    first_pass = [
        {"level": "level1", "name": "a", "sample": 0, "success": True},
        {"level": "level1", "name": "b", "sample": 0, "success": False},
        {"level": "level2", "name": "c", "sample": 1, "success": True},
    ]
    candidates = [
        {"level": "level1", "name": "a", "sample": 0, "answer": "x"},
        {"level": "level1", "name": "b", "sample": 0, "answer": "y"},
        {"level": "level2", "name": "c", "sample": 1, "answer": "z"},
    ]
    kept = needs_strict_pass(candidates, first_pass)
    assert [(c["level"], c["name"]) for c in kept] == [("level1", "a"), ("level2", "c")]


def test_a_candidate_with_no_first_pass_verdict_is_still_judged():
    """A hole in the first pass must not silently drop the candidate."""
    from evaluate import needs_strict_pass

    kept = needs_strict_pass(
        [{"level": "level1", "name": "a", "sample": 0, "answer": "x"}], [])
    assert len(kept) == 1


def test_samples_are_matched_individually():
    """Two samples of one problem can disagree; the passing one is the one to
    re-judge."""
    from evaluate import needs_strict_pass

    kept = needs_strict_pass(
        [{"level": "level1", "name": "a", "sample": 0, "answer": "x"},
         {"level": "level1", "name": "a", "sample": 1, "answer": "y"}],
        [{"level": "level1", "name": "a", "sample": 0, "success": False},
         {"level": "level1", "name": "a", "sample": 1, "success": True}])
    assert [c["sample"] for c in kept] == [1]


def test_a_failure_on_a_dirty_card_is_marked_as_one():
    """The kernel is not what failed, so the verdict must not read as if it was."""
    rec = _judge({"success": False, "error": "NPU out of memory",
                  "metadata": {"device_drained": False,
                               "device_free_fraction": 0.0007}})
    assert rec["device_drained"] is False
    assert rec["error"].startswith("device_not_drained")


def test_a_clean_verdict_records_the_card_as_clean():
    rec = _judge({"success": True, "speedup": 1.5,
                  "metadata": {"device_drained": True,
                               "device_free_fraction": 0.99}})
    assert rec["device_drained"] is True
    assert rec["device_free_fraction"] == 0.99


def test_an_older_sandbox_still_produces_verdicts():
    """No reading means no claim; the run behaves exactly as it did before."""
    rec = _judge({"success": True, "speedup": 1.5})
    assert rec["device_drained"] is True
    assert rec["device_free_fraction"] is None


def test_a_correct_kernel_keeps_its_speedup():
    rec = _judge({"success": True, "speedup": 2.5, "torch_time_ms": 5.0, "triton_time_ms": 2.0})
    assert rec["success"] is True
    assert rec["speedup"] == 2.5


def test_an_answer_with_no_code_is_a_failure_not_a_crash():
    rec = _judge(answer="I would use torch.nn.Conv2d for this.")
    assert rec["success"] is False
    assert "no python block" in rec["error"]


def test_a_missing_speedup_becomes_zero_not_none():
    """score.py compares speedups numerically; None would raise there instead."""
    rec = _judge({"success": True})
    assert rec["speedup"] == 0.0
    assert rec["success"] is True


def test_success_must_be_explicit():
    for value in (None, 1, "true"):
        assert _judge({"success": value})["success"] is False, value


def test_a_transport_failure_is_recorded_not_raised():
    rec = _judge(raises=ConnectionError("sandbox unreachable"))
    assert rec["success"] is False
    assert "ConnectionError" in rec["error"]


def test_a_timeout_is_recorded():
    rec = _judge(raises=asyncio.TimeoutError())
    assert rec["success"] is False
    assert "gave up" in rec["error"]


def test_the_identity_of_the_candidate_survives():
    rec = _judge({"success": True})
    assert (rec["level"], rec["name"], rec["sample"]) == ("level1", "a", 0)


def test_long_errors_are_truncated_but_not_emptied():
    rec = to_record(_candidate(), {"success": False, "error": "x" * 5000}, 1.0)
    assert 0 < len(rec["error"]) <= 400


def test_the_sandbox_deadline_is_raised_above_its_default():
    assert EVAL_CONFIG["timeout"] >= 900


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


def test_the_on_card_time_travels_with_the_verdict():
    """Throughput is read off the verdicts, so the time a kernel spent in its
    eval process has to be kept; a kernel that never reached a card has none."""
    ran = _judge({"success": True, "eval_timings": {"total_s": 1.7}})
    assert ran["eval_total_s"] == 1.7
    assert _judge({"success": False, "error": "x"})["eval_total_s"] is None


def test_timing_is_skipped_only_when_asked():
    """A correct kernel is otherwise run six more times - three warmups and three
    timed calls - for a speedup a correctness check does not need."""
    from evaluate import request_config
    assert "skip_perf" not in request_config(hack_detect="on", skip_perf=False)
    assert request_config(hack_detect="on", skip_perf=True)["skip_perf"] is True


def test_hack_detection_off_still_reaches_the_sandbox():
    from evaluate import request_config
    assert request_config(hack_detect="off", skip_perf=False)["hack_detect"] is False
    assert "hack_detect" not in request_config(hack_detect="on", skip_perf=False)
