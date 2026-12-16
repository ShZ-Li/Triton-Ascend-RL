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

"""Check the reward function against the live sandbox before committing 16 cards.

Four cases covering the score bands, using a kernel that is known to pass (from the
SFT pilot run, where it verified on hardware) plus deliberately broken variants.

This asserts rather than prints. An earlier version only printed its results, so
`speedup=None` on every failing kernel went unnoticed until it crashed run R1
in validation - see test_reward_contract.py for the rule it broke.

Paths default to the cluster layout; override to run from anywhere that can reach
the sandbox:

    SANDBOX_ADDR=tcp://192.0.2.1:20111 KERNEL=... TORCH_SRC=... python3 test_reward.py
"""
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sandbox_reward import compute_score  # noqa: E402

ROOT = os.environ.get("RL_ROOT", "/workspace/triton_rl")
KERNEL = os.environ.get("KERNEL", f"{ROOT}/rl/testcase/03232.triton.py")
TORCH_SRC = os.environ.get("TORCH_SRC", f"{ROOT}/rl/testcase/03232.py")


def _addr() -> str:
    env = os.environ.get("SANDBOX_ADDR")
    if env:
        return env
    return open(f"{ROOT}/rl/sandbox_addr.txt").read().strip()


async def main() -> int:
    addr = _addr()
    print(f"sandbox: {addr}\n")
    good = open(KERNEL).read()
    ref = open(TORCH_SRC).read()

    # forward calling the torch module directly is what the hack detector rejects
    fallback = good.replace(
        "def forward(self, x: torch.Tensor) -> torch.Tensor:",
        "def forward(self, x: torch.Tensor) -> torch.Tensor:\n        return self.conv1d(x)\n    def _unused(self, x):")
    # a wrong constant keeps it compiling but changes the numbers
    wrong = good.replace("acc += x_val * w_val", "acc += x_val * w_val * 2.0")

    cases = [
        ("correct kernel", f"```python\n{good}```", "correct"),
        ("wrong numbers", f"```python\n{wrong}```", "wrong"),
        ("falls back to torch", f"```python\n{fallback}```", "fallback"),
        ("no code block", "I think we should use torch.nn.Conv1d directly.", "no_code"),
    ]

    results = {}
    for name, solution, expected_verdict in cases:
        t0 = time.time()
        r = await compute_score(
            data_source="ascend_triton", solution_str=solution,
            ground_truth=ref, sandbox_addr=addr, timeout=300)
        results[name] = r
        print(f"{name:<22} score={r['score']:<6} verdict={r['verdict']:<14} "
              f"speedup={r['speedup']:<8} ({time.time() - t0:.0f}s)")

    failures = []

    # The contract verl relies on, verified here against real sandbox replies rather
    # than the mocked ones in test_reward_contract.py.
    key_sets = {frozenset(r) for r in results.values()}
    if len(key_sets) != 1:
        failures.append(f"key sets differ across paths: {[sorted(k) for k in key_sets]}")

    for name, r in results.items():
        bad = [k for k, v in r.items() if not isinstance(v, str) and not isinstance(v, (int, float))]
        if bad:
            failures.append(f"{name}: non-numeric values in {bad}")

    for (name, _, expected), r in zip(cases, results.values()):
        if r["verdict"] != expected:
            failures.append(f"{name}: verdict {r['verdict']!r}, expected {expected!r}")

    correct = results["correct kernel"]["score"]
    for name in ("wrong numbers", "falls back to torch", "no code block"):
        if results[name]["score"] >= correct:
            failures.append(f"{name} scored {results[name]['score']} >= correct {correct}")

    print()
    for f in failures:
        print(f"FAIL  {f}")
    print(f"{len(failures)} failing")
    return 1 if failures else 0


def test_reward_against_a_live_sandbox():
    """The on-cluster check, skipped where there is no sandbox to reach.

    Named like a unit test and collected as one, this used to run `main()` at
    import: on a laptop the whole RL_GRPO suite died collecting it, on the
    missing cluster path of the address file.
    """
    import pytest  # only when run under pytest; as a script this file needs nothing

    if not os.environ.get("SANDBOX_ADDR") and not os.path.exists(f"{ROOT}/rl/sandbox_addr.txt"):
        pytest.skip("no sandbox address; run this on the cluster or set SANDBOX_ADDR")
    assert asyncio.run(main()) == 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
