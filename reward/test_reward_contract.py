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

"""Pin down the shape of what compute_score returns, with no sandbox involved.

verl treats every key besides "score" as a validation metric, and it is strict in two
ways that a printed smoke test does not catch:

  agent_loop.py:1079    np.array([info[key] for info in reward_extra_infos])
      -> indexes each key directly, so every return path must carry the same keys.

  metric_utils.py:983   if not var_vals or isinstance(var_vals[0], str): continue
      -> only strings are skipped. A numeric key holding None reaches np.mean and
         raises "unsupported operand type(s) for /: 'NoneType' and 'int'", which is
         exactly how run R1 died after 43 validation samples.

So: identical key sets everywhere, and numeric fields that are never None.
"""
import asyncio
import os
import sys
import types

import pytest

# The contract under test is pure bookkeeping; stub the transport so this runs
# anywhere, including a laptop with no pyzmq.
for name in ("zmq", "zmq.asyncio"):
    if name not in sys.modules:
        mod = types.ModuleType(name)
        mod.DEALER = 5
        mod.LINGER = 17
        mod.Context = object
        sys.modules[name] = mod
sys.modules["zmq"].asyncio = sys.modules["zmq.asyncio"]

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sandbox_reward  # noqa: E402
from sandbox_reward import compute_score  # noqa: E402

SOLUTION = "```python\nimport triton\n@triton.jit\ndef k(): pass\n```"

# Every verdict the sandbox can hand back, including the sparse failure replies that
# carry no timing keys at all.
SANDBOX_REPLIES = {
    "correct_with_perf": {"success": True, "speedup": 1.8,
                          "torch_time_ms": 3.6, "triton_time_ms": 2.0},
    "correct_no_perf": {"success": True},
    "fallback": {"success": False, "error": "Hack/fallback detected: severity 4"},
    "wrong": {"success": False, "error": "Output mismatch at index 0"},
    "compile_fail": {"success": False, "error": "bishengir-compile returned 1"},
    "empty_reply": {},
    # The sandbox handing a card back rather than spending it on an answer this
    # call had already stopped waiting for.
    "expired": {"success": False, "expired": True,
                "error": "client deadline passed after 640s queued in the sandbox"},
}


def _run(reply=None, solution=SOLUTION, raises=None, sandbox_addr=None):
    async def fake_submit(*args, **kwargs):
        if raises is not None:
            raise raises
        return reply

    # Put the real one back: left swapped, every later test that exercises the
    # wire format ran this fake and saw no request at all.
    original = sandbox_reward._submit
    sandbox_reward._submit = fake_submit
    try:
        kwargs = {"sandbox_addr": sandbox_addr} if sandbox_addr else {}
        return asyncio.run(compute_score(
            data_source="ascend_triton", solution_str=solution,
            ground_truth="class Model: pass", **kwargs))
    finally:
        sandbox_reward._submit = original


def collect_all_paths():
    """One result per distinct code path through compute_score."""
    results = {name: _run(reply) for name, reply in SANDBOX_REPLIES.items()}
    results["no_code"] = _run(solution="just prose, no fenced block")
    results["timeout"] = _run(raises=asyncio.TimeoutError())
    results["transport_error"] = _run(raises=ConnectionError("sandbox unreachable"))
    return results


def test_all_paths_share_one_key_set():
    results = collect_all_paths()
    key_sets = {name: frozenset(r) for name, r in results.items()}
    distinct = set(key_sets.values())
    assert len(distinct) == 1, (
        "verl indexes reward_extra_info by the first sample's keys, so a path with a "
        f"different key set raises KeyError. Got: { {k: sorted(v) for k, v in key_sets.items()} }")


def test_numeric_fields_are_never_none():
    results = collect_all_paths()
    offenders = {
        name: [k for k, v in r.items() if not isinstance(v, str) and not isinstance(v, (int, float))]
        for name, r in results.items()
    }
    offenders = {k: v for k, v in offenders.items() if v}
    assert not offenders, (
        "np.mean over a column containing None raises TypeError during validation. "
        f"Non-numeric, non-string values: {offenders}")


def test_score_bands_are_ordered():
    r = collect_all_paths()
    assert r["correct_with_perf"]["score"] > r["correct_no_perf"]["score"] >= 1.0
    assert r["wrong"]["score"] > r["fallback"]["score"] > r["no_code"]["score"]
    assert r["correct_no_perf"]["score"] > r["compile_fail"]["score"] > r["fallback"]["score"]


def _reset_breaker():
    sandbox_reward._recent_outcomes.clear()
    sandbox_reward._tripped = None


@pytest.fixture(autouse=True)
def fresh_breaker():
    # The breaker is module state and latches once tripped; a test that trips
    # it would otherwise fail every test after it.
    _reset_breaker()


def _raises_runtime(fn):
    try:
        fn()
    except RuntimeError:
        return True
    return False


def test_dead_sandbox_is_caught():
    """A sandbox that stops answering must not look like a converged policy.

    Run R6 trained five steps on a constant 0.1: the sandbox had wedged, every
    rollout timed out, and a timeout scores the same as a kernel that genuinely
    failed to compile. critic/score/max was pinned at exactly SCORE_COMPILE_FAIL
    for five steps before the step-40 validation exposed it.
    """
    window = sandbox_reward.TRANSPORT_FAILURE_WINDOW
    tripped = False
    for _ in range(window * 2):
        if _raises_runtime(lambda: _run(raises=asyncio.TimeoutError())):
            tripped = True
            break
    assert tripped, f"an all-timeout channel must trip within {window * 2} calls"


def test_a_tail_burst_must_not_trip_it():
    """256 rollouts share one reward actor, so the tail of a batch times out together.

    Run R7 hit 47 consecutive timeouts against a sandbox that was completing a
    task every 1-3 seconds: a cold Triton cache made the queue outrun the 300s
    deadline for the last rollouts of the step. Under that concurrency a run of
    failures says nothing about the channel - only their share of the window does.
    """
    window = sandbox_reward.TRANSPORT_FAILURE_WINDOW
    burst = int(window * 0.4)
    for _ in range(window - burst):
        _run(SANDBOX_REPLIES["correct_with_perf"])
    for i in range(burst):
        assert not _raises_runtime(lambda: _run(raises=asyncio.TimeoutError())), (
            f"tripped after {i + 1} of {burst} tail timeouts in a window that is "
            f"mostly successful")


def test_a_recovered_sandbox_clears_the_window():
    """After the queue drains, a fresh burst of timeouts must be judged on its own."""
    window = sandbox_reward.TRANSPORT_FAILURE_WINDOW
    for _ in range(window - 1):
        _run(raises=asyncio.TimeoutError())
    for _ in range(window):
        _run(SANDBOX_REPLIES["correct_with_perf"])
    for _ in range(int(window * 0.5)):
        assert not _raises_runtime(lambda: _run(raises=asyncio.TimeoutError()))


def test_a_tripped_breaker_stays_tripped():
    """Run R13 tripped at step 26, yet steps 27-28, 31-33 and 39-40 trained on a
    constant 0.1: answers trickling in pulled the window back under the ratio and
    timeouts went back to scoring. Once tripped, no call may score again - verl
    only stops when a whole batch has no trajectories."""
    with pytest.raises(RuntimeError, match="sandbox unreachable"):
        for _ in range(sandbox_reward.TRANSPORT_FAILURE_WINDOW * 2):
            _run(raises=asyncio.TimeoutError())

    calls = []

    async def counting_submit(*args, **kwargs):
        calls.append(args)
        return SANDBOX_REPLIES["correct_with_perf"]

    original = sandbox_reward._submit
    sandbox_reward._submit = counting_submit
    try:
        for _ in range(sandbox_reward.TRANSPORT_FAILURE_WINDOW):
            with pytest.raises(RuntimeError, match="sandbox unreachable"):
                asyncio.run(compute_score(
                    data_source="ascend_triton", solution_str=SOLUTION,
                    ground_truth="class Model: pass"))
    finally:
        sandbox_reward._submit = original
    assert not calls, "a tripped breaker must not keep loading the sandbox"


def test_genuine_compile_failures_never_trip_it():
    """A model emitting garbage kernels is a training signal, not a broken sandbox."""
    for _ in range(sandbox_reward.TRANSPORT_FAILURE_WINDOW * 3):
        r = _run(SANDBOX_REPLIES["compile_fail"])
        assert r["score"] == sandbox_reward.SCORE_COMPILE_FAIL


def test_the_message_names_the_address_actually_used():
    """Run R7's message said 127.0.0.1 because it printed the module default."""
    addr = "tcp://192.0.2.1:20111"
    msg = ""
    for _ in range(sandbox_reward.TRANSPORT_FAILURE_WINDOW * 2):
        try:
            _run(raises=asyncio.TimeoutError(), sandbox_addr=addr)
        except RuntimeError as e:
            msg = str(e)
            break
    assert addr in msg, f"message must name the sandbox it actually called: {msg!r}"


def test_speed_bonus_is_capped():
    huge = _run({"success": True, "speedup": 500.0,
                 "torch_time_ms": 1000.0, "triton_time_ms": 2.0})
    assert huge["score"] <= 1.5, "an outlier speedup must not outweigh several correct kernels"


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


def test_a_shed_task_is_not_reported_as_a_failed_kernel():
    """The sandbox never ran it, so it says nothing about the policy."""
    out = _run(SANDBOX_REPLIES["expired"])
    assert out["verdict"] == "expired", out["verdict"]


def test_sustained_shedding_trips_the_breaker():
    """Ten hours at 100% utilisation and zero goodput went unnoticed because a
    shed task scored exactly like a kernel that failed to compile."""
    with pytest.raises(RuntimeError, match="sandbox unreachable"):
        for _ in range(sandbox_reward.TRANSPORT_FAILURE_WINDOW * 2):
            _run(SANDBOX_REPLIES["expired"])


def test_genuine_compile_failures_still_never_trip_it_alongside_sheds():
    for _ in range(400):
        _run(SANDBOX_REPLIES["compile_fail"])


def test_the_client_declares_the_deadline_it_will_actually_wait():
    """The server cannot hand a card back early unless the request says when
    the caller stops caring."""
    sent = {}

    async def capturing_submit(torch_code, triton_code, addr, timeout,
                               num_trials):
        sent["timeout"] = timeout
        return {"success": True, "speedup": 1.0}

    original = sandbox_reward._submit
    sandbox_reward._submit = capturing_submit
    try:
        asyncio.run(compute_score(
            data_source="ascend_triton", solution_str=SOLUTION,
            ground_truth="class Model: pass", timeout=123.0))
    finally:
        sandbox_reward._submit = original
    assert sent["timeout"] == 123.0


def test_a_correct_kernel_gets_600s_by_default():
    """Regression run R21 judged kernels correct whose single call took
    160-490s; a 300s limit scored those as compile failures."""
    import inspect

    default = inspect.signature(compute_score).parameters["timeout"].default
    assert default == 600.0


def test_the_sandbox_is_asked_for_correctness_only():
    """The reward scores correctness; a speedup below 1 earns nothing. Timing a
    correct kernel runs it six more times - regression run R20 lost twelve
    correct kernels to the task limit that way - so the request skips it."""
    import json as _json

    sent = {}

    class _Sock:
        def setsockopt(self, *args):
            pass

        def connect(self, addr):
            pass

        async def send(self, data):
            sent.update(_json.loads(data))

        async def recv(self):
            return _json.dumps({"result": {"success": True}}).encode()

        def close(self):
            pass

    class _Ctx:
        def socket(self, kind):
            return _Sock()

    async def fake_ctx():
        return _Ctx()

    original = sandbox_reward._get_ctx
    sandbox_reward._get_ctx = fake_ctx
    try:
        asyncio.run(sandbox_reward._submit(
            "class Model: pass", "class ModelNew: pass", "tcp://x:1", 5.0, 1))
    finally:
        sandbox_reward._get_ctx = original
    task = sent["task_data"]
    assert task["config"]["skip_perf"] is True
    assert "num_perf_trials" not in task["config"]
    # The sandbox's own task limit defaults to 300s; left unset, it would kill a
    # correct kernel this call was still willing to wait for.
    assert task["config"]["timeout"] == 5
    # The sandbox can only hand a card back for an answer this call has stopped
    # waiting for if the request says when that is.
    assert task["deadline_s"] == 5.0
