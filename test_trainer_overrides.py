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

"""The overrides the trainer is launched with, read from the shipped script.

A dead reward channel can only stop a run through verl's replay buffer: the reward
breaker raises, `_run_prompt` marks the group failed, and a batch with no
trajectories left makes `sample()` raise. `sync_refill_failed_groups=True` replaces
failed groups with fresh prompts instead, so that raise never comes. Run R11
stopped correctly this way (651 `sandbox unreachable` before the crash); the flag
was then turned on, and run R13 kept training for fifteen steps after its
breaker tripped, one of them spending eleven hours refilling.

`python3` is stubbed onto PATH, so what is tested is the script as shipped.
"""
import os
import subprocess
import sys
import tempfile

TRAINER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "run_grpo_triton.sh")

PYTHON_STUB = """#!/bin/sh
printf '%s\\n' "$@" > "$STUB_DIR/argv"
"""


def launched_overrides() -> list[str]:
    with tempfile.TemporaryDirectory() as d:
        bin_dir = os.path.join(d, "bin")
        os.makedirs(bin_dir)
        stub = os.path.join(bin_dir, "python3")
        with open(stub, "w") as f:
            f.write(PYTHON_STUB)
        os.chmod(stub, 0o755)
        os.makedirs(os.path.join(d, "rl", "logs"))
        addr_file = os.path.join(d, "sandbox_addr.txt")
        with open(addr_file, "w") as f:
            f.write("tcp://10.0.0.1:20111\n")

        env = {**os.environ,
               "PATH": bin_dir + os.pathsep + os.environ["PATH"],
               "STUB_DIR": d, "VERL_DIR": d, "ROOT": d, "ADDR_FILE": addr_file}
        p = subprocess.run(["bash", TRAINER], env=env, timeout=30,
                           capture_output=True, text=True)
        argv_file = os.path.join(d, "argv")
        assert os.path.exists(argv_file), (
            f"trainer never invoked python3:\n{(p.stdout + p.stderr)[-2000:]}")
        with open(argv_file) as f:
            return f.read().splitlines()


def test_failed_groups_are_not_refilled():
    overrides = launched_overrides()
    assert "verl.trainer.main_ppo" in overrides, overrides[:5]
    refill = [o for o in overrides if "sync_refill_failed_groups" in o]
    assert not refill, (
        "refilling failed groups swallows the reward breaker and keeps training on "
        f"a dead sandbox: {refill}")


def test_reward_source_is_in_the_clone():
    reward = os.path.join(os.path.dirname(TRAINER), "reward", "sandbox_reward.py")
    assert f"reward.custom_reward_function.path={reward}" in launched_overrides()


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
    print(f"\n{failures} failing")
    sys.exit(1 if failures else 0)
