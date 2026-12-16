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

"""Judging one model's candidates, on a box that can reach the sandbox.

The lenient pass and the score are what every run is reported from; the strict
rerun is behind STRICT=1 because hack detection is a static read of the text and
re-executing a few hundred kernels for it buys nothing.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "run_evaluate.sh"


def run(tag=None, **env):
    with tempfile.TemporaryDirectory() as tmp:
        results = Path(tmp) / "results"
        results.mkdir(parents=True)
        if env.pop("with_candidates", True) and tag:
            (results / f"candidates_{tag}.jsonl").write_text("{}\n")
        base = {"WORKDIR": tmp, "DRY_RUN": "1"}
        argv = ["bash", str(SCRIPT)] + ([tag] if tag else [])
        proc = subprocess.run(argv, capture_output=True, text=True,
                              env={**os.environ, **base, **env})
        return proc.stdout + proc.stderr, proc.returncode


def test_it_refuses_to_run_without_a_tag():
    out, code = run()
    assert code != 0 and "usage" in out.lower(), out


def test_it_refuses_a_tag_with_no_candidates_file():
    """The tag is how a run is named; a typo would otherwise judge nothing and
    write an empty score under the name of a model that was never measured."""
    out, code = run("step80", with_candidates=False)
    assert code != 0, out
    assert "candidates_step80.jsonl" in out, out


def test_it_judges_and_scores_the_tag_it_was_given():
    out, code = run("step80")
    assert code == 0, out
    assert "--candidates results/candidates_step80.jsonl" in out, out
    assert "--out results/verdicts_kb_step80.json" in out, out
    assert "results/score_kb_step80.json" in out, out


def test_the_strict_rerun_is_off_by_default():
    """It recompiles every passing kernel for a verdict already in the text."""
    out, code = run("step80")
    assert code == 0 and "verdicts_strict" not in out, out


def test_strict_asks_for_the_second_pass_over_what_passed():
    out, code = run("step80", STRICT="1")
    assert code == 0, out
    assert "--only-passed-in results/verdicts_kb_step80.json" in out, out
    assert "--out results/verdicts_strict_step80.json" in out, out


def test_the_concurrency_is_the_one_card_per_task_setting():
    """README: concurrency 8 is one task per card, which is what the scheduler
    hands out. A run at 16 was sharing cards and failing the big movers."""
    out, _ = run("step80")
    assert "--concurrency 8" in out, out


def test_both_passes_measure_correctness_without_timing():
    out, code = run("step80", STRICT="1")
    assert code == 0
    assert out.count("--skip-perf") == 2
    assert "--hack-detect off" in out


def test_failed_judgement_never_scores_old_verdicts():
    with tempfile.TemporaryDirectory() as tmp:
        _check_failure(Path(tmp))


def _check_failure(tmp_path):
    stub = tmp_path / "python3"
    stub.write_text("#!/bin/sh\nexit 17\n")
    stub.chmod(0o755)
    out, code = run("step80", DRY_RUN="0", PATH=f"{tmp_path}:{os.environ['PATH']}")
    assert code == 17 and "score.py" not in out


def test_the_published_score_example_runs_without_hardware():
    root = SCRIPT.parents[1]
    proc = subprocess.run([sys.executable, "eval/score.py", "--baseline",
                           "examples/baseline.json", "--verdicts", "examples/verdicts.json"],
                          cwd=root, text=True, capture_output=True, check=True)
    assert "0.500" in proc.stdout and "level1" in proc.stdout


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
