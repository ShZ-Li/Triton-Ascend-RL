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

"""Reward for Triton kernel generation, scored by running the kernel on real NPUs.

verl detects a coroutine `compute_score` and awaits it directly instead of pushing it
to a thread pool, so each rollout is scored the moment it finishes generating rather
than after the whole batch. That overlap matters here: one kernel takes ~20s of card
time to verify, and a batch of 80 would otherwise add minutes of dead time per step.

Wire it up with:

    reward.custom_reward_function.path=/path/to/sandbox_reward.py
    reward.custom_reward_function.name=compute_score
    reward.custom_reward_function.reward_kwargs.sandbox_addr=tcp://<host>:20111
"""
import asyncio
import json
import os
import re
from collections import deque
from typing import Any, Optional

import zmq
import zmq.asyncio

# One context per process; a context per request spawns IO threads and measures the
# client's own overhead rather than the sandbox's.
_CTX: Optional[zmq.asyncio.Context] = None
_CTX_LOCK = asyncio.Lock()

DEFAULT_ADDR = os.environ.get("SANDBOX_ADDR", "tcp://127.0.0.1:20111")
# Regression run R21 judged kernels correct whose single call took 160-490s.
DEFAULT_TIMEOUT = float(os.environ.get("SANDBOX_TIMEOUT", "600"))

# Scores are shaped so that the ordering is unambiguous: anything that runs and is
# correct outranks anything that does not, and speed only differentiates within the
# correct set. A model that games speed by returning wrong results cannot win.
SCORE_NO_CODE = 0.0        # no python block at all
SCORE_REJECTED = 0.05      # fell back to torch ops, or no @triton.jit
SCORE_COMPILE_FAIL = 0.1   # real attempt, did not compile
SCORE_WRONG = 0.2          # compiled and ran, wrong numbers
SCORE_CORRECT = 1.0        # correct; speedup adds on top

# A sandbox that stops answering is invisible in the numbers: a timeout and a kernel
# that genuinely failed to compile both score SCORE_COMPILE_FAIL, so a dead channel
# reads as a policy that has converged on bad kernels. Run R6 trained five steps
# on a constant 0.1 - critic/score/max pinned at exactly 0.1 - before the step-40
# validation exposed it.
#
# What is measured is the share of recent calls that failed in transport, not a run of
# them: every rollout in a step goes through one reward actor, so the tail of a batch
# times out in a block. Run R7 saw 47 timeouts in a row from a sandbox that was
# finishing a task every 1-3 seconds, purely because a cold Triton cache pushed the
# queue past the deadline. A dead channel fails ~100% of a window; a slow one does not.
TRANSPORT_FAILURE_WINDOW = 128
TRANSPORT_FAILURE_TRIP_RATIO = 0.98
_recent_outcomes: deque = deque(maxlen=TRANSPORT_FAILURE_WINDOW)

# The raise cannot stop the trainer by itself: verl marks the group failed, and
# the run stops only once a whole batch is left with no trajectories (so
# trainer.v1.sampler.sync_refill_failed_groups must stay off). Every later call
# has to raise too - run R13 tripped at step 26, then answers trickling in
# pulled the window back under the ratio and seven more steps trained on 0.1.
_tripped: Optional[str] = None


def _note_transport_failure(detail: str, addr: str) -> None:
    global _tripped
    _recent_outcomes.append(True)
    if len(_recent_outcomes) < TRANSPORT_FAILURE_WINDOW:
        return
    failed = sum(_recent_outcomes)
    if failed / TRANSPORT_FAILURE_WINDOW < TRANSPORT_FAILURE_TRIP_RATIO:
        return
    _tripped = (
        f"sandbox unreachable at {addr}: {failed} of the last "
        f"{TRANSPORT_FAILURE_WINDOW} calls failed in transport (last: {detail}). "
        f"Every rollout is scoring {SCORE_COMPILE_FAIL}, so the run would train on a "
        f"constant reward. Restart the sandbox and resume from the last checkpoint.")
    raise RuntimeError(_tripped)


def _note_sandbox_answered() -> None:
    _recent_outcomes.append(False)


def extract_code(text: str) -> Optional[str]:
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    if not blocks:
        return None
    return max(blocks, key=len).strip() + "\n"


async def _get_ctx() -> zmq.asyncio.Context:
    global _CTX
    async with _CTX_LOCK:
        if _CTX is None:
            _CTX = zmq.asyncio.Context()
    return _CTX


async def _submit(torch_code: str, triton_code: str, addr: str,
                  timeout: float, num_trials: int) -> dict:
    """Send one (reference, candidate) pair to the sandbox and await its verdict."""
    ctx = await _get_ctx()
    sock = ctx.socket(zmq.DEALER)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(addr)
    try:
        await sock.send(json.dumps({
            "type": "submit_task",
            "task_data": {
                "torch_code": torch_code,
                "triton_code": triton_code,
                "torch_class": "Model",
                "triton_class": "ModelNew",
                # Correctness only. Timing a correct kernel runs it six more times
                # for a speedup that earns nothing below 1, and a slow correct
                # kernel then hits the task limit and scores as a failure.
                # The task limit is the sandbox's own; left unset it stays at
                # 300s and kills a kernel this call is still waiting for.
                "config": {"num_trials": num_trials, "skip_perf": True,
                           "timeout": int(timeout)},
                # The sandbox hands a card back rather than spend it on an
                # answer this call has already stopped waiting for. It can only
                # do that if the request says when that is.
                "deadline_s": timeout,
            },
        }).encode())
        raw = await asyncio.wait_for(sock.recv(), timeout=timeout)
        return json.loads(raw.decode()).get("result", {})
    finally:
        sock.close()


def _score_from_result(result: dict) -> tuple[float, str]:
    if result.get("success") is True:
        speedup = result.get("speedup") or 0.0
        # Correctness dominates; speed adds a bounded bonus so a 100x outlier cannot
        # outweigh several correct-but-slow kernels.
        bonus = min(0.5, max(0.0, speedup - 1.0) * 0.1) if speedup else 0.0
        return SCORE_CORRECT + bonus, "correct"
    error = (result.get("error") or "").lower()
    if "hack/fallback detected" in error:
        return SCORE_REJECTED, "fallback"
    if "output mismatch" in error or "correctness" in error and "exception" not in error:
        return SCORE_WRONG, "wrong"
    if error:
        return SCORE_COMPILE_FAIL, "compile_fail"
    return SCORE_COMPILE_FAIL, "unknown"


def _result(score: float, verdict: str, sandbox: Optional[dict] = None) -> dict:
    """Build the reward dict. Every path must go through here.

    verl indexes reward_extra_info by the first sample's key set and averages every
    column whose first value is not a string, so a path that omits a key raises
    KeyError and a numeric column holding None raises TypeError in validation.
    Failed kernels therefore report 0.0 timings rather than None.
    """
    sandbox = sandbox or {}
    return {
        "score": score,
        "verdict": verdict,
        "speedup": float(sandbox.get("speedup") or 0.0),
        "torch_time_ms": float(sandbox.get("torch_time_ms") or 0.0),
        "triton_time_ms": float(sandbox.get("triton_time_ms") or 0.0),
    }


async def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[dict] = None,
    sandbox_addr: str = DEFAULT_ADDR,
    timeout: float = DEFAULT_TIMEOUT,
    num_trials: int = 1,
    **kwargs: Any,
) -> dict:
    """Score one generated kernel.

    `ground_truth` carries the reference PyTorch module - the sandbox needs it to
    build the reference model and compare outputs.
    """
    # Before anything that could score: a no-code rollout scoring 0.0 would still
    # leave the batch a trajectory to train on.
    if _tripped is not None:
        raise RuntimeError(_tripped)
    code = extract_code(solution_str)
    if code is None:
        return _result(SCORE_NO_CODE, "no_code")

    try:
        result = await _submit(ground_truth, code, sandbox_addr,
                               timeout, num_trials)
    except asyncio.TimeoutError:
        # One kernel that hangs the sandbox is still a real attempt, so it scores
        # rather than raising; a run of them means the sandbox itself is gone.
        _note_transport_failure("timeout", sandbox_addr)
        return _result(SCORE_COMPILE_FAIL, "timeout")
    except Exception as e:
        _note_transport_failure(type(e).__name__, sandbox_addr)
        return _result(SCORE_COMPILE_FAIL, f"sandbox_error:{type(e).__name__}")

    if result.get("expired"):
        # The sandbox dropped the task without running it, so this says nothing
        # about the kernel. Scoring it like a compile failure is what hid run
        # R13's ten hours of zero goodput: score/max sat at exactly 0.1 and
        # read as a policy that had converged on bad kernels.
        _note_transport_failure("expired", sandbox_addr)
        return _result(SCORE_COMPILE_FAIL, "expired", result)

    _note_sandbox_answered()
    score, verdict = _score_from_result(result)
    return _result(score, verdict, result)
