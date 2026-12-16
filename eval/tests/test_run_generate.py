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

"""Launching a generation run on the image that carries vLLM.

generate.py needs vLLM, which the sandbox image does not have, so a benchmark
run happens in the trainer image. What it must not do is quietly destroy the
evidence of an earlier run: candidates files are named per model and each is the
only record of what that model wrote.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "run_generate.sh"


def run(dry=True, **env):
    with tempfile.TemporaryDirectory() as tmp:
        base = {"WORKDIR": tmp, "DRY_RUN": "1" if dry else "0"}
        for name, value in list(env.items()):
            if name == "existing_out":
                out = Path(tmp) / value
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text("{}\n")
                del env[name]
        proc = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True,
                              env={**os.environ, **base, **env})
        return proc.stdout + proc.stderr, proc.returncode


def test_it_refuses_to_run_without_a_model():
    out, code = run(OUT="results/candidates_x.jsonl")
    assert code != 0 and "MODEL" in out, out


def test_it_refuses_to_run_without_an_output_name():
    """Defaulting the name is how one model's candidates land on another's."""
    out, code = run(MODEL="/models/foo")
    assert code != 0 and "OUT" in out, out


def test_it_refuses_to_overwrite_an_existing_candidates_file():
    out, code = run(MODEL="/models/foo", OUT="results/candidates_x.jsonl",
                    existing_out="results/candidates_x.jsonl")
    assert code != 0, out
    assert "candidates_x.jsonl" in out, out


def test_it_passes_the_model_and_output_through():
    out, code = run(MODEL="/models/sft_v2-iter171", OUT="results/candidates_sftv2.jsonl")
    assert code == 0, out
    assert "/models/sft_v2-iter171" in out and "results/candidates_sftv2.jsonl" in out, out


def test_the_job_names_the_prompt_it_reads():
    """Which template a benchmark run used is stated in the launch line, rather
    than left to a default baked into generate.py that no one running a
    benchmark sees."""
    out, code = run(MODEL="/m", OUT="results/c.jsonl")
    assert code == 0, out
    assert "--prompt" in out, "the job does not say which prompt it reads: " + out
    assert "training_prompt.md" in out, out


def test_the_tensor_parallel_size_is_overridable():
    """Four cards is what a generation job asks for; training uses other splits."""
    out, code = run(MODEL="/m", OUT="results/c.jsonl", TP="2")
    assert code == 0 and "--tensor-parallel 2" in out, out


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
            print(f"FAIL  {name}\n      {str(e)[:300]}")
        except Exception as e:
            failures += 1
            print(f"ERROR {name}\n      {type(e).__name__}: {e}")
    print(f"\n{failures} failing")
    sys.exit(1 if failures else 0)
