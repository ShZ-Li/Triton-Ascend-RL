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

"""The launcher must refuse to train against a half-formed Ray cluster.

Run R5 lost 16 cards for 30 minutes to this: the master container restarted,
its worker never rejoined, the wait loop ran out, and the launcher started
training anyway. verl then failed with "Total available GPUs 8.0 is less than
total desired GPUs 16" - which reads like a scheduler problem and is not one.

The launcher is exercised for real with `ray`, `ip` and `hostname` stubbed onto
PATH, so what is tested is the shipped script rather than a transcription of it.
"""
import os
import subprocess
import sys
import tempfile

LAUNCHER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "launch_grpo_multinode.sh")

RAY_STUB = """#!/bin/sh
# `ray status` reports the cluster the test asked for; everything else succeeds.
[ "$1" = "status" ] && echo " 0.0/$(cat "$STUB_DIR/npu") NPU"
exit 0
"""

TRAINER_STUB = """#!/bin/sh
echo launched > "$STUB_DIR/launched"
"""


def run_master(npu_total: str) -> tuple[int, bool, str]:
    """Run the rank-0 branch against a cluster advertising `npu_total` NPUs."""
    with tempfile.TemporaryDirectory() as d:
        bin_dir = os.path.join(d, "bin")
        os.makedirs(bin_dir)
        for name, body in (("ray", RAY_STUB),
                           ("hostname", "#!/bin/sh\necho 10.0.0.1\n"),
                           ("ip", "#!/bin/sh\necho 'dev eth0'\n")):
            path = os.path.join(bin_dir, name)
            with open(path, "w") as f:
                f.write(body)
            os.chmod(path, 0o755)
        trainer = os.path.join(d, "run_grpo_triton.sh")
        with open(trainer, "w") as f:
            f.write(TRAINER_STUB)
        os.chmod(trainer, 0o755)
        with open(os.path.join(d, "npu"), "w") as f:
            f.write(npu_total)

        env = {**os.environ,
               "PATH": bin_dir + os.pathsep + os.environ["PATH"],
               "STUB_DIR": d, "VERL_DIR": d, "RL": d,
               "RANK": "0", "WORLD_SIZE": "2", "NPUS_PER_NODE": "8",
               # Keep the gate's logic, drop its 20 minutes of waiting.
               "RAY_WAIT_TRIES": "2", "RAY_WAIT_SLEEP": "0"}
        try:
            p = subprocess.run(["bash", LAUNCHER], env=env, timeout=30,
                               capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            raise AssertionError(
                "launcher ignored RAY_WAIT_TRIES/RAY_WAIT_SLEEP and was still waiting "
                "after 30s; the gate is not exercisable")
        return p.returncode, os.path.exists(os.path.join(d, "launched")), p.stdout + p.stderr


def test_half_formed_cluster_is_refused():
    """8 of 16 cards: the exact state the restarted master found itself in."""
    code, launched, out = run_master("8.0")
    assert not launched, "trainer was launched against half a cluster"
    assert code != 0, f"launcher exited 0 on a half-formed cluster:\n{out[-2000:]}"


def test_complete_cluster_starts_training():
    code, launched, out = run_master("16.0")
    assert launched, f"trainer was not launched on a complete cluster:\n{out[-2000:]}"
    assert code == 0, f"launcher exited {code} on a complete cluster:\n{out[-2000:]}"


def test_gate_reports_what_it_saw():
    _, _, out = run_master("8.0")
    assert "1/2" in out, f"failure message does not say how many nodes joined:\n{out[-2000:]}"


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
