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

"""Merging RL checkpoints into HF models, run against the shipped script.

The previous merge script lived only on the cluster with the checkpoint tree and
the steps written into it, so benchmarking a new run meant hand-editing an
unversioned file. What it has to get right: name each output after the run and
the step, never overwrite a merged model, and stop at the first failed merge
rather than hand a half-written directory to generation.

`python3` is stubbed onto PATH, so what is tested is the script as shipped.
"""
import os
import subprocess
import sys
import tempfile

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "merge_rl_ckpt.sh")

# Records each merge and writes the config.json a real merge would leave behind.
# A step listed in FAIL_STEPS exits 1 without writing anything.
PYTHON_STUB = """#!/bin/sh
echo "$@" >> "$STUB_DIR/calls"
target=""
while [ $# -gt 0 ]; do
  [ "$1" = "--target_dir" ] && target="$2"
  shift
done
for s in $FAIL_STEPS; do
  case "$target" in *-step$s) exit 1;; esac
done
mkdir -p "$target" && echo {} > "$target/config.json"
"""


def run(env_overrides: dict, merged=()) -> tuple[int, list[str], str, str]:
    with tempfile.TemporaryDirectory() as d:
        bin_dir = os.path.join(d, "bin")
        os.makedirs(bin_dir)
        with open(os.path.join(bin_dir, "python3"), "w") as f:
            f.write(PYTHON_STUB)
        os.chmod(os.path.join(bin_dir, "python3"), 0o755)
        verl = os.path.join(d, "verl")
        os.makedirs(verl)
        ckpt = os.path.join(d, "rl", "checkpoints_x")
        for step in (10, 20, 30):
            os.makedirs(os.path.join(ckpt, f"global_step_{step}", "actor"))
        for name in merged:
            os.makedirs(os.path.join(d, "models", name))
            open(os.path.join(d, "models", name, "config.json"), "w").close()

        env = {**os.environ,
               "PATH": bin_dir + os.pathsep + os.environ["PATH"],
               "STUB_DIR": d, "ROOT": d, "VERL_DIR": verl, "FAIL_STEPS": "",
               "CKPT": ckpt, "STEPS": "10 20", "NAME": "rl_x"}
        env.update(env_overrides)
        for k in [k for k, v in env.items() if v is None]:
            del env[k]
        p = subprocess.run(["bash", SCRIPT], env=env, timeout=30,
                           capture_output=True, text=True)
        calls_file = os.path.join(d, "calls")
        calls = open(calls_file).read().splitlines() if os.path.exists(calls_file) else []
        return p.returncode, calls, p.stdout + p.stderr, ckpt


def test_each_step_is_merged_into_a_model_named_after_the_run():
    code, calls, out, ckpt = run({})
    assert code == 0, out
    assert len(calls) == 2, calls
    for call, step in zip(calls, (10, 20)):
        assert "-m verl.model_merger merge --backend fsdp" in call, call
        assert f"--local_dir {ckpt}/global_step_{step}/actor" in call, call
        assert call.endswith(f"/models/rl_x-step{step}"), call


def test_a_merged_model_is_never_merged_again():
    code, calls, out, _ = run({}, merged=("rl_x-step10",))
    assert code == 0, out
    assert len(calls) == 1 and calls[0].endswith("rl_x-step20"), calls


def test_a_failed_merge_stops_the_script():
    code, calls, out, _ = run({"STEPS": "10 20 30", "FAIL_STEPS": "20"})
    assert code != 0, f"a failed merge exited 0:\n{out}"
    assert len(calls) == 2, f"kept merging after step 20 failed: {calls}"


def test_a_step_that_was_never_saved_is_refused():
    code, calls, out, _ = run({"STEPS": "10 40"})
    assert code != 0, out
    assert not calls, f"merged before checking every step exists: {calls}"


def test_the_run_must_be_named():
    for missing in ("CKPT", "STEPS", "NAME"):
        code, calls, out, _ = run({missing: None})
        assert code != 0 and not calls, f"ran without {missing}:\n{out}"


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
